#![cfg_attr(docsrs, feature(doc_cfg))]
#![doc(
    html_logo_url = "https://bevy.org/assets/icon.png",
    html_favicon_url = "https://bevy.org/assets/icon.png"
)]

//! VR in the browser: a WebXR `immersive-vr` session drawn by Bevy with WebGPU.
//!
//! The browser gives each frame of the headset a WebGPU texture per eye (the
//! [WebXR/WebGPU binding](https://immersive-web.github.io/WebXR-WebGPU-Binding/), `XRGPUBinding`):
//! Quest Browser (Chromium 156+), Safari on Apple Vision Pro, Chrome with `WebXR/WebGPU Bindings` on.
//! This crate puts one camera per eye ([`XrEye`]) on those textures, with the eye's pose and its own
//! (off-centre) projection ([`XrProjection`]), and draws the app's world into them.
//!
//! - [`WebXrPlugin`] asks the browser for an XR-compatible GPU (it must be in place before the renderer
//!   starts: add it with the default plugins) and keeps the eye cameras in step with the headset.
//! - The page asks for the session (`navigator.xr.requestSession('immersive-vr', { requiredFeatures: ['webgpu'] })`,
//!   from a click) and hands it over with [`start`], with the reference space the eyes are given in.
//! - Each headset frame first calls the page's hook ([`set_frame_hook`]: input, locomotion, scene changes; it may
//!   move the reference space with [`set_reference_space`]), then runs one update of the app, which draws both eyes.
//!   Updates that a headset frame did not start draw no eye: the headset's textures only exist during its frame.
//! - Add your look to the eyes when they are made: an observer of `Add` on [`XrEye`] (HDR, tonemapping,
//!   environment light, fog…). [`XrOrigin`]: when one exists, the eyes are its children, so moving it moves the
//!   person in the world.
//!
//! Elsewhere than the web the crate builds but does nothing.

extern crate alloc;

use alloc::vec::Vec;

use bevy_app::{App, First, Plugin};
use bevy_camera::{Camera, Camera3d, CameraProjection, ManualTextureViewHandle, Projection, RenderTarget, SubCameraView, Viewport};
use bevy_ecs::prelude::*;
use bevy_math::{Mat4, Quat, UVec2, Vec3, Vec3A, Vec4};
use bevy_render::texture::ManualTextureViews;
use bevy_transform::components::Transform;

#[cfg(target_arch = "wasm32")]
mod web;
#[cfg(target_arch = "wasm32")]
pub use web::{prepare_adapter, running, set_frame_hook, set_reference_space, start, stop, supported};

/// Manual texture view handles of the eyes: this one and the next few.
pub const FIRST_VIEW_HANDLE: u32 = 0x5852_0000;
/// The eyes draw after the app's own cameras.
pub const EYE_ORDER: isize = 1000;

/// Draw the app in a WebXR headset (see the crate docs).
#[derive(Default)]
pub struct WebXrPlugin;

impl Plugin for WebXrPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(target_arch = "wasm32")]
        prepare_adapter();
        app.init_resource::<WebXr>().add_systems(First, apply_frame);
        #[cfg(target_arch = "wasm32")]
        app.add_systems(bevy_app::Startup, web::keep_waker);
    }

    fn finish(&self, app: &mut App) {
        #[cfg(target_arch = "wasm32")]
        if let Some(device) = app.world().get_resource::<bevy_render::renderer::RenderDevice>() {
            web::keep_device(device);
        }
        #[cfg(not(target_arch = "wasm32"))]
        let _ = app;
    }
}

/// Which eye a view is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum XrEyeSide {
    /// the left eye
    Left,
    /// the right eye
    Right,
    /// a single view (a phone or a mono display)
    #[default]
    None,
}

/// A camera drawing one of the headset's views. Made by the plugin on the first frame of a session.
#[derive(Component, Clone, Copy, Debug)]
#[require(Camera3d)]
pub struct XrEye {
    /// the view's place in the frame's list of views
    pub index: u32,
    /// the eye it is for
    pub side: XrEyeSide,
}

/// The person's place in the world: the eyes are its children. Without one, the eyes stand in the reference space.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct XrOrigin;

/// One view of the headset's frame.
#[derive(Clone, Debug)]
pub struct XrViewInfo {
    /// the eye it is for
    pub side: XrEyeSide,
    /// where the eye is, in the reference space
    pub transform: Transform,
    /// its projection
    pub projection: XrProjection,
    /// the part of the target the view fills, in pixels from the top left
    pub viewport: (UVec2, UVec2),
    /// the target's whole size
    pub target_size: UVec2,
}

/// The state of the session, and the frame this update draws.
#[derive(Resource, Default, Debug)]
pub struct WebXr {
    /// a session is going on
    pub running: bool,
    /// this update was started by a headset frame: its views (the eyes draw them)
    pub frame: Option<Vec<XrViewInfo>>,
    /// headset frames drawn in this session
    pub frames: u64,
    /// headset frames whose update came too late (another frame arrived first)
    pub missed: u64,
}

/// A view's projection as the headset gives it: off-centre (each eye looks a little outwards), as the tangents of
/// its four half-angles, drawn with Bevy's reverse-Z infinite perspective.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct XrProjection {
    /// tangent of the angle to the left edge (negative)
    pub left: f32,
    /// tangent of the angle to the right edge
    pub right: f32,
    /// tangent of the angle to the bottom edge (negative)
    pub down: f32,
    /// tangent of the angle to the top edge
    pub up: f32,
    /// the near plane (m)
    pub near: f32,
    /// the far plane the headset asked for (m): culling and shadows use it, the depth buffer has none
    pub far: f32,
}

impl Default for XrProjection {
    fn default() -> Self {
        Self { left: -1.0, right: 1.0, down: -1.0, up: 1.0, near: 0.05, far: 1000.0 }
    }
}

impl XrProjection {
    /// From a WebXR view's `projectionMatrix` (column-major; a WebGPU session's clip depth runs 0 to 1).
    pub fn from_webxr(m: &[f32; 16]) -> Self {
        let (p00, p11, p20, p21, p22, p32) = (m[0], m[5], m[8], m[9], m[10], m[14]);
        let near = if p22.abs() > 1e-6 { p32 / p22 } else { 0.05 };
        let far = if (p22 + 1.0).abs() > 1e-6 { p32 / (p22 + 1.0) } else { f32::INFINITY };
        Self {
            left: (p20 - 1.0) / p00,
            right: (p20 + 1.0) / p00,
            down: (p21 - 1.0) / p11,
            up: (p21 + 1.0) / p11,
            near: near.abs().max(1e-4),
            far: if far.is_finite() && far > 0.0 { far } else { 1000.0 },
        }
    }
}

impl CameraProjection for XrProjection {
    fn get_clip_from_view(&self) -> Mat4 {
        let (w, h) = (self.right - self.left, self.up - self.down);
        Mat4::from_cols(
            Vec4::new(2.0 / w, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 2.0 / h, 0.0, 0.0),
            Vec4::new((self.right + self.left) / w, (self.up + self.down) / h, 0.0, -1.0),
            Vec4::new(0.0, 0.0, self.near, 0.0),
        )
    }

    fn get_clip_from_view_for_sub(&self, _sub_view: &SubCameraView) -> Mat4 {
        self.get_clip_from_view()
    }

    fn update(&mut self, _width: f32, _height: f32) {}

    fn far(&self) -> f32 {
        self.far
    }

    fn get_frustum_corners(&self, z_near: f32, z_far: f32) -> [Vec3A; 8] {
        let (a, b) = (z_near.abs(), z_far.abs());
        let (l, r, d, u) = (self.left, self.right, self.down, self.up);
        [
            Vec3A::new(r * a, d * a, z_near),
            Vec3A::new(r * a, u * a, z_near),
            Vec3A::new(l * a, u * a, z_near),
            Vec3A::new(l * a, d * a, z_near),
            Vec3A::new(r * b, d * b, z_far),
            Vec3A::new(r * b, u * b, z_far),
            Vec3A::new(l * b, u * b, z_far),
            Vec3A::new(l * b, d * b, z_far),
        ]
    }
}

/// A view as the page read it during the headset's frame.
pub(crate) struct RawView {
    pub side: XrEyeSide,
    /// which target it draws into: views of one texture layer share a target
    pub target: u32,
    pub size: UVec2,
    pub viewport: (UVec2, UVec2),
    pub pos: Vec3,
    pub rot: Quat,
    pub proj: [f32; 16],
}

/// Puts the headset's frame (if this update has one) on the eyes; otherwise the eyes draw nothing.
fn apply_frame(
    mut commands: Commands,
    mut xr: ResMut<WebXr>,
    mut views: ResMut<ManualTextureViews>,
    device: Option<Res<bevy_render::renderer::RenderDevice>>,
    mut eyes: Query<(Entity, &XrEye, &mut Camera, &mut RenderTarget, &mut Transform, &mut Projection)>,
    origin: Query<Entity, With<XrOrigin>>,
) {
    #[cfg(target_arch = "wasm32")]
    let raw = web::take_frame(device.as_deref(), &mut views);
    #[cfg(not(target_arch = "wasm32"))]
    let raw: Option<Vec<RawView>> = {
        let _ = (&device, &mut views);
        None
    };
    #[cfg(target_arch = "wasm32")]
    {
        if raw.is_some() {
            web::count_frame();
        }
        let (running, frames, missed) = web::counts();
        xr.running = running;
        xr.frames = frames;
        xr.missed = missed;
    }

    let Some(raw) = raw else {
        xr.frame = None;
        for (e, _, mut cam, ..) in &mut eyes {
            if cam.is_active {
                cam.is_active = false;
            }
            if !xr.running {
                commands.entity(e).despawn();
            }
        }
        if !xr.running {
            views.retain(|h, _| !is_eye_handle(*h));
        }
        return;
    };

    let mut seen = alloc::vec![false; raw.len()];
    for (_, eye, mut cam, mut target, mut t, mut proj) in &mut eyes {
        let Some(v) = raw.get(eye.index as usize) else {
            cam.is_active = false;
            continue;
        };
        seen[eye.index as usize] = true;
        cam.is_active = true;
        let want = RenderTarget::TextureView(ManualTextureViewHandle(FIRST_VIEW_HANDLE + v.target));
        if !matches!(*target, RenderTarget::TextureView(h) if h.0 == FIRST_VIEW_HANDLE + v.target) {
            *target = want;
        }
        if cam.viewport.as_ref().is_none_or(|c| c.physical_position != v.viewport.0 || c.physical_size != v.viewport.1) {
            cam.viewport = Some(Viewport { physical_position: v.viewport.0, physical_size: v.viewport.1, ..Default::default() });
        }
        t.translation = v.pos;
        t.rotation = v.rot;
        let p = XrProjection::from_webxr(&v.proj);
        match proj.as_mut() {
            Projection::Custom(c) if c.get::<XrProjection>().is_some() => {
                if let Some(cur) = c.get_mut::<XrProjection>()
                    && *cur != p
                {
                    *cur = p;
                }
            }
            other => *other = Projection::custom(p),
        }
    }
    // views with no eye yet: their cameras draw from the next frame on
    let parent = origin.iter().next();
    for (i, v) in raw.iter().enumerate() {
        if seen[i] {
            continue;
        }
        let mut e = commands.spawn((
            XrEye { index: i as u32, side: v.side },
            Camera { order: EYE_ORDER + i as isize, is_active: false, ..Default::default() },
            RenderTarget::TextureView(ManualTextureViewHandle(FIRST_VIEW_HANDLE + v.target)),
            Projection::custom(XrProjection::from_webxr(&v.proj)),
            Transform::from_translation(v.pos).with_rotation(v.rot),
        ));
        if let Some(p) = parent {
            e.insert(ChildOf(p));
        }
    }
    xr.frame = Some(
        raw.iter()
            .map(|v| XrViewInfo {
                side: v.side,
                transform: Transform::from_translation(v.pos).with_rotation(v.rot),
                projection: XrProjection::from_webxr(&v.proj),
                viewport: v.viewport,
                target_size: v.size,
            })
            .collect(),
    );
}

fn is_eye_handle(h: ManualTextureViewHandle) -> bool {
    (FIRST_VIEW_HANDLE..FIRST_VIEW_HANDLE + 16).contains(&h.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A WebGPU-style ([0, 1] depth) off-centre projection comes back with the same frustum, reverse-Z.
    #[test]
    fn projection_round_trip() {
        let (l, r, d, u, n, f) = (-1.1f32, 0.9f32, -1.2f32, 0.8f32, 0.1f32, 100.0f32);
        let (ln, rn, dn, un) = (l * n, r * n, d * n, u * n);
        // WebGPU (zero-to-one) perspective from the near-plane bounds, column-major
        let m = [
            2.0 * n / (rn - ln), 0.0, 0.0, 0.0,
            0.0, 2.0 * n / (un - dn), 0.0, 0.0,
            (rn + ln) / (rn - ln), (un + dn) / (un - dn), f / (n - f), -1.0,
            0.0, 0.0, n * f / (n - f), 0.0,
        ];
        let p = XrProjection::from_webxr(&m);
        for (a, b) in [(p.left, l), (p.right, r), (p.down, d), (p.up, u), (p.near, n)] {
            assert!((a - b).abs() < 1e-4, "{a} != {b}");
        }
        assert!((p.far - f).abs() < 0.05);
        // the corners of the frustum land on the edges of clip space, the near plane at depth 1
        let c = p.get_clip_from_view();
        for (x, y) in [(r, u), (l, d), (r, d), (l, u)] {
            let v = c * Vec4::new(x * 2.0, y * 2.0, -2.0, 1.0);
            let ndc = v / v.w;
            assert!((ndc.x.abs() - 1.0).abs() < 1e-4 && (ndc.y.abs() - 1.0).abs() < 1e-4, "{ndc}");
        }
        let near = c * Vec4::new(0.0, 0.0, -n, 1.0);
        assert!((near.z / near.w - 1.0).abs() < 1e-5);
    }
}
