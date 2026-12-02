//! Apple MetalFX temporal upscaling.
//!
//! The camera renders at a fraction of its output resolution, jittered, and MetalFX's temporal scaler reconstructs the
//! full-resolution, anti-aliased image from the frame's color, depth and motion vectors (as DLSS Super Resolution does
//! on NVIDIA hardware). Requires Apple silicon (macOS 13 / iOS 16 or later) and the Metal backend; elsewhere, or when
//! the scaler cannot be made, the camera renders at full resolution without it.
//!
//! # Usage
//! 1. Enable Bevy's `metalfx` feature.
//! 2. Add [`MetalFxSuperResolution`] to a 3D camera. It replaces TAA: do not add `TemporalAntiAliasing` too.
//! 3. Check `Option<Res<MetalFxSupported>>` to know whether it runs.
#![allow(
    unsafe_code,
    reason = "MetalFX is reached through its Objective-C API and wgpu's Metal HAL objects"
)]

use bevy_app::{App, Plugin};
use bevy_camera::{Camera3d, CameraMainTextureUsages, Hdr, MainPassResolutionOverride};
use bevy_core_pipeline::{
    prepass::{DepthPrepass, MotionVectorPrepass, ViewPrepassTextures},
    schedule::{Core3d, Core3dSystems},
};
use bevy_diagnostic::FrameCount;
use bevy_ecs::prelude::*;
use bevy_math::{UVec2, Vec2, Vec4Swizzles};
use bevy_reflect::Reflect;
use bevy_render::{
    camera::{MipBias, TemporalJitter},
    render_resource::{TextureFormat, TextureUsages},
    renderer::{RenderContext, RenderDevice, ViewQuery},
    sync_world::RenderEntity,
    view::{prepare_view_targets, ExtractedView, ViewTarget},
    ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
};
use core::ffi::c_void;
use core::ptr::NonNull;
use tracing::{info, warn};
use wgpu::hal::api::Metal;

unsafe extern "C" {
    fn bevy_metalfx_create(
        device: *const c_void,
        ow: u32,
        oh: u32,
        color_format: u32,
        depth_format: u32,
        motion_format: u32,
        output_format: u32,
        scales: *mut f32,
        why: *mut i32,
    ) -> *mut c_void;
    fn bevy_metalfx_release(scaler: *mut c_void);
    fn bevy_metalfx_encode(
        scaler: *mut c_void,
        command: *const c_void,
        color: *const c_void,
        depth: *const c_void,
        motion: *const c_void,
        output: *const c_void,
        reset: bool,
        iw: u32,
        ih: u32,
        jx: f32,
        jy: f32,
        mx: f32,
        my: f32,
    );
}

/// Camera component: render at `render_scale` of the output resolution and upscale with MetalFX.
#[derive(Component, Reflect, Clone, Copy, Debug)]
#[reflect(Component)]
#[require(TemporalJitter, MipBias, DepthPrepass, MotionVectorPrepass, Hdr)]
pub struct MetalFxSuperResolution {
    /// The rendered resolution over the output's, per axis (`0.5`: a quarter of the pixels). Clamped to what the
    /// device's scaler supports (typically 0.5 to 1).
    pub render_scale: f32,
    /// Set to true to drop the scaler's history (camera cuts); turned back to false after the frame.
    pub reset: bool,
}

impl Default for MetalFxSuperResolution {
    fn default() -> Self {
        Self {
            render_scale: 2.0 / 3.0,
            reset: false,
        }
    }
}

/// Present when MetalFX's temporal scaler is available on this device.
#[derive(Resource, Clone, Copy)]
pub struct MetalFxSupported;

struct Scaler(NonNull<c_void>);
// SAFETY: a retained Objective-C object; only the render world's systems touch it, one at a time.
unsafe impl Send for Scaler {}
unsafe impl Sync for Scaler {}
impl Drop for Scaler {
    fn drop(&mut self) {
        // SAFETY: made by bevy_metalfx_create, released once.
        unsafe { bevy_metalfx_release(self.0.as_ptr()) };
    }
}

/// The scaler of a view, made for its output size.
#[derive(Component)]
pub struct MetalFxContext {
    scaler: Scaler,
    output: UVec2,
    /// The supported upscale range, output / input.
    scales: [f32; 2],
    /// Whether the scaler has no history yet (made since the last frame it ran).
    fresh: core::sync::atomic::AtomicBool,
}

/// Adds MetalFX temporal upscaling ([`MetalFxSuperResolution`]).
#[derive(Default)]
pub struct MetalFxPlugin;

impl Plugin for MetalFxPlugin {
    fn build(&self, app: &mut App) {
        app.register_type::<MetalFxSuperResolution>();
    }

    fn finish(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        let is_metal = {
            let device = render_app.world().resource::<RenderDevice>().wgpu_device();
            // SAFETY: only checks the backend; the guard is dropped at once.
            unsafe { device.as_hal::<Metal>() }.is_some()
        };
        if !is_metal {
            info!("MetalFX needs the Metal backend: not available");
            return;
        }
        app.insert_resource(MetalFxSupported);
        app.sub_app_mut(RenderApp)
            .add_systems(ExtractSchedule, extract_metalfx)
            .add_systems(
                Render,
                prepare_metalfx
                    .in_set(RenderSystems::PrepareViews)
                    .before(prepare_view_targets),
            )
            .add_systems(
                Core3d,
                metalfx_super_resolution.in_set(Core3dSystems::EarlyPostProcess),
            );
    }
}

fn extract_metalfx(
    mut commands: Commands,
    mut main_world: ResMut<MainWorld>,
    cleanup: Query<Has<MetalFxSuperResolution>>,
) {
    let mut cameras = main_world.query_filtered::<(
        RenderEntity,
        &bevy_camera::Camera,
        &bevy_camera::Projection,
        Option<&mut MetalFxSuperResolution>,
    ), With<Hdr>>();
    for (entity, camera, projection, mut mfx) in cameras.iter_mut(&mut main_world) {
        let Ok(mut entity_commands) = commands.get_entity(entity) else {
            continue;
        };
        if let Some(mfx) = mfx.as_deref_mut()
            && camera.is_active
            && projection.is_perspective()
        {
            entity_commands.insert(*mfx);
            mfx.reset = false;
        } else if cleanup.get(entity) == Ok(true) {
            entity_commands.remove::<(
                MetalFxSuperResolution,
                MetalFxContext,
                MainPassResolutionOverride,
            )>();
        }
    }
}

/// The `MTLPixelFormat` of a wgpu format, for the formats a view's textures use.
fn mtl_pixel_format(format: TextureFormat) -> Option<u32> {
    Some(match format {
        TextureFormat::Rgba16Float => 115,
        TextureFormat::Rg16Float => 65,
        TextureFormat::Depth32Float => 252,
        TextureFormat::R32Float => 55,
        TextureFormat::Rgba8Unorm => 70,
        TextureFormat::Rgba8UnormSrgb => 71,
        TextureFormat::Bgra8Unorm => 80,
        TextureFormat::Bgra8UnormSrgb => 81,
        TextureFormat::Rg11b10Ufloat => 92,
        TextureFormat::Rgb10a2Unorm => 90,
        _ => return None,
    })
}

/// The `i`th point (from 1) of the Halton sequence in `base`.
fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

fn prepare_metalfx(
    mut commands: Commands,
    mut views: Query<(
        Entity,
        &ExtractedView,
        &MetalFxSuperResolution,
        &mut Camera3d,
        &mut CameraMainTextureUsages,
        &mut TemporalJitter,
        &mut MipBias,
        Option<&mut MetalFxContext>,
    )>,
    device: Res<RenderDevice>,
    frame_count: Res<FrameCount>,
    mut warned: Local<bool>,
) {
    for (entity, view, mfx, mut camera_3d, mut main_usages, mut jitter, mut mip_bias, context) in
        &mut views
    {
        // The scaler writes the view's next main texture and reads its depth.
        main_usages.0 |= TextureUsages::STORAGE_BINDING;
        let mut depth_usages = TextureUsages::from(camera_3d.depth_texture_usages);
        depth_usages |= TextureUsages::TEXTURE_BINDING;
        camera_3d.depth_texture_usages = depth_usages.into();

        let output = view.viewport.zw();
        let mut context = context;
        if context.as_ref().is_none_or(|c| c.output != output) {
            let (Some(color), Some(depth), Some(motion)) = (
                mtl_pixel_format(view.target_format),
                mtl_pixel_format(TextureFormat::Depth32Float),
                mtl_pixel_format(TextureFormat::Rg16Float),
            ) else {
                continue;
            };
            let mut scales = [1.0f32, 1.0];
            let mut why = 0i32;
            // SAFETY: the device's raw MTLDevice, used while the guard lives; the scaler retains it.
            let raw = unsafe { device.wgpu_device().as_hal::<Metal>() }.and_then(|hal| {
                let ptr = core::ptr::from_ref(&**hal.raw_device()).cast::<c_void>();
                NonNull::new(unsafe {
                    bevy_metalfx_create(
                        ptr,
                        output.x,
                        output.y,
                        color,
                        depth,
                        motion,
                        color,
                        scales.as_mut_ptr(),
                        &mut why,
                    )
                })
            });
            let Some(raw) = raw else {
                if !*warned {
                    warn!("MetalFX temporal scaler unavailable (reason {why}): rendering at full resolution");
                    *warned = true;
                }
                commands
                    .entity(entity)
                    .remove::<MainPassResolutionOverride>();
                continue;
            };
            commands.entity(entity).insert(MetalFxContext {
                scaler: Scaler(raw),
                output,
                scales,
                fresh: core::sync::atomic::AtomicBool::new(true),
            });
            // (Inserted with commands: this frame renders at full size; the next one upscales.)
            continue;
        }
        let context = context.as_deref_mut().unwrap();
        // The input, within what the scaler takes (scales are output / input).
        let scale = mfx
            .render_scale
            .clamp(1.0 / context.scales[1], 1.0 / context.scales[0].max(1.0));
        let render = (output.as_vec2() * scale).ceil().as_uvec2().max(UVec2::ONE);
        // A Halton (2, 3) jitter with ~8 samples per output pixel.
        let phases = (8.0 / (scale * scale)).ceil() as u32;
        let i = frame_count.0 % phases + 1;
        jitter.offset = Vec2::new(halton(i, 2), halton(i, 3)) - 0.5;
        mip_bias.0 = scale.log2();
        commands
            .entity(entity)
            .insert(MainPassResolutionOverride(render));
    }
}

fn metalfx_super_resolution(
    view: ViewQuery<(
        &MetalFxSuperResolution,
        &MetalFxContext,
        &MainPassResolutionOverride,
        &TemporalJitter,
        &ViewTarget,
        &ViewPrepassTextures,
    )>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (mfx, context, resolution, jitter, view_target, prepass) = view.into_inner();
    let (Some(depth), Some(motion)) = (&prepass.depth, &prepass.motion_vectors) else {
        return;
    };
    let target = view_target.post_process_write();
    let raw = |texture: &wgpu::Texture| -> Option<*const c_void> {
        // SAFETY: a Metal texture's raw handle; MetalFX retains what it is given.
        let hal = unsafe { texture.as_hal::<Metal>() }?;
        Some(core::ptr::from_ref(hal.raw_handle()).cast::<c_void>())
    };
    let (Some(color), Some(depth), Some(motion), Some(output)) = (
        raw(target.source_texture),
        raw(&depth.texture.texture),
        raw(&motion.texture.texture),
        raw(target.destination_texture),
    ) else {
        return;
    };
    let render = resolution.0;
    let reset = mfx.reset
        || context
            .fresh
            .swap(false, core::sync::atomic::Ordering::Relaxed);
    let scaler = context.scaler.0.as_ptr();

    // MetalFX encodes into a Metal command buffer of its own, submitted in order between the encoder that drew its
    // inputs and the one that reads its output (RenderContext::add_command_buffer flushes the current encoder first).
    let mut encoder =
        device
            .wgpu_device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("metalfx_super_resolution"),
            });
    // SAFETY: the encoder's raw MTLCommandBuffer, only encoded into while the closure runs.
    unsafe {
        encoder.as_hal_mut::<Metal, _, _>(|hal| {
            let Some(command) = hal.and_then(|h| h.raw_command_buffer()) else {
                return;
            };
            bevy_metalfx_encode(
                scaler,
                core::ptr::from_ref(command).cast(),
                color,
                depth,
                motion,
                output,
                reset,
                render.x,
                render.y,
                // MetalFX's jitter is the projected image's shift: opposite to the sample's.
                -jitter.offset.x,
                -jitter.offset.y,
                // Bevy's motion vectors are UV offsets from the previous frame to this one; MetalFX takes input pixels
                // from this frame to the previous one.
                -(render.x as f32),
                -(render.y as f32),
            );
        });
    }
    ctx.add_command_buffer(encoder.finish());
}
