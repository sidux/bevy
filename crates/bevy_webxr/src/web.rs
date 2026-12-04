//! The browser's side: the session, the WebGPU layer, the frame loop, and the headset's textures.
//!
//! Everything runs on the page's one thread. The headset's frame callback reads the views and their textures, and
//! wakes the app; the app's update runs right after the callback returns (winit's wake is a microtask, which the
//! browser runs before the frame ends), so it still draws into the frame's textures.

use alloc::{boxed::Box, string::String, vec::Vec};
use core::cell::RefCell;

use bevy_camera::ManualTextureViewHandle;
use bevy_ecs::system::Res;
use bevy_log::{error, warn};
use bevy_math::{Quat, UVec2, Vec3};
use bevy_render::{renderer::RenderDevice, texture::ManualTextureView, texture::ManualTextureViews};
use bevy_winit::{EventLoopProxyWrapper, WinitUserEvent};
use js_sys::{Array, Function, Object, Reflect};
use wasm_bindgen::{prelude::*, JsCast};

use crate::{RawView, XrEyeSide, FIRST_VIEW_HANDLE};

#[derive(Default)]
struct Live {
    /// the renderer's `GPUDevice`
    device: Option<JsValue>,
    waker: Option<Box<dyn Fn()>>,
    session: Option<JsValue>,
    binding: Option<JsValue>,
    layer: Option<JsValue>,
    space: Option<JsValue>,
    hook: Option<Function>,
    /// the frame callback, kept alive while the session runs
    on_frame: Option<Closure<dyn FnMut(f64, JsValue)>>,
    on_end: Option<Closure<dyn FnMut(JsValue)>>,
    running: bool,
    pending: Option<Frame>,
    frames: u64,
    missed: u64,
}

struct Frame {
    views: Vec<RawView>,
    /// one per target: the texture, its layer, size and format
    targets: Vec<(JsValue, u32, [u32; 3], String, u32)>,
}

thread_local! {
    static LIVE: RefCell<Live> = RefCell::new(Live::default());
}

fn get(o: &JsValue, k: &str) -> JsValue {
    Reflect::get(o, &JsValue::from_str(k)).unwrap_or(JsValue::UNDEFINED)
}
fn num(o: &JsValue, k: &str) -> f64 {
    get(o, k).as_f64().unwrap_or(0.0)
}
fn call(o: &JsValue, method: &str, args: &[&JsValue]) -> Result<JsValue, JsValue> {
    let f: Function = get(o, method).dyn_into().map_err(|_| JsValue::from_str(&alloc::format!("{method} is not a function")))?;
    let a = Array::new();
    for x in args {
        a.push(x);
    }
    f.apply(o, &a)
}
fn absent(v: &JsValue) -> bool {
    v.is_null() || v.is_undefined()
}

/// Ask the browser for a GPU that can draw for a headset (`xrCompatible`). The renderer asks for its adapter right
/// after the plugins are built, so this must run before then: [`WebXrPlugin`](crate::WebXrPlugin) calls it when it
/// is added. Where no XR-compatible adapter exists (no headset), the renderer gets the usual one.
pub fn prepare_adapter() {
    let g = js_sys::global();
    let nav = get(&g, "navigator");
    let gpu = get(&nav, "gpu");
    if absent(&gpu) || absent(&get(&nav, "xr")) || get(&gpu, "__bevyWebXr").is_truthy() {
        return;
    }
    let Ok(orig) = get(&gpu, "requestAdapter").dyn_into::<Function>() else { return };
    let gpu2 = gpu.clone();
    let wrap = Closure::<dyn Fn(JsValue) -> JsValue>::new(move |opts: JsValue| {
        let o = Object::new();
        if opts.is_object() {
            Object::assign(&o, opts.unchecked_ref());
        }
        let _ = Reflect::set(&o, &"xrCompatible".into(), &JsValue::TRUE);
        let Ok(p) = orig.call1(&gpu2, &o) else { return orig.call1(&gpu2, &opts).unwrap_or(JsValue::NULL) };
        let (orig2, gpu3) = (orig.clone(), gpu2.clone());
        let again = Closure::once_into_js(move |a: JsValue| if absent(&a) { orig2.call1(&gpu3, &opts).unwrap_or(JsValue::NULL) } else { a });
        call(&p, "then", &[&again]).unwrap_or(p)
    });
    let _ = Reflect::set(&gpu, &"requestAdapter".into(), &wrap.into_js_value());
    let _ = Reflect::set(&gpu, &"__bevyWebXr".into(), &JsValue::TRUE);
}

pub(crate) fn keep_device(device: &RenderDevice) {
    let d: Option<JsValue> = device.wgpu_device().as_webgpu().map(|d| d.clone().into());
    if d.is_none() {
        warn!("bevy_webxr: the renderer is not on WebGPU: no headset drawing");
    }
    LIVE.with(|l| l.borrow_mut().device = d);
}

pub(crate) fn keep_waker(proxy: Option<Res<EventLoopProxyWrapper>>) {
    let Some(p) = proxy else { return };
    let p = (**p).clone();
    LIVE.with(|l| l.borrow_mut().waker = Some(Box::new(move || { let _ = p.send_event(WinitUserEvent::WakeUp); })));
}

/// Can this page draw a headset with Bevy: WebXR with the WebGPU binding, and the renderer on WebGPU.
pub fn supported() -> bool {
    !absent(&get(&js_sys::global(), "XRGPUBinding")) && LIVE.with(|l| l.borrow().device.is_some())
}

/// A session is going on.
pub fn running() -> bool {
    LIVE.with(|l| l.borrow().running)
}

/// Draw `session` (an `immersive-vr` session made with the `webgpu` feature) from the eyes' poses in `space`.
/// `scale` is the layer's resolution against the headset's own (1 = native; less is faster).
pub fn start(session: JsValue, space: JsValue, scale: f64) -> Result<(), JsValue> {
    let device = LIVE.with(|l| l.borrow().device.clone()).ok_or_else(|| JsValue::from_str("the renderer is not on WebGPU"))?;
    if running() {
        return Err("a session is already running".into());
    }
    let ctor: Function = get(&js_sys::global(), "XRGPUBinding").dyn_into().map_err(|_| JsValue::from_str("this browser has no XRGPUBinding"))?;
    let binding = Reflect::construct(&ctor, &Array::of2(&session, &device))?;
    let format = call(&binding, "getPreferredColorFormat", &[])?;
    let init = Object::new();
    Reflect::set(&init, &"colorFormat".into(), &format)?;
    if scale > 0.0 && (scale - 1.0).abs() > 1e-3 {
        Reflect::set(&init, &"scaleFactor".into(), &JsValue::from_f64(scale))?;
    }
    let layer = call(&binding, "createProjectionLayer", &[&init])?;
    let state = Object::new();
    Reflect::set(&state, &"layers".into(), &Array::of1(&layer))?;
    call(&session, "updateRenderState", &[&state])?;

    let on_frame = Closure::<dyn FnMut(f64, JsValue)>::new(on_frame);
    let on_end = Closure::<dyn FnMut(JsValue)>::new(|_| end());
    call(&session, "addEventListener", &[&"end".into(), on_end.as_ref()])?;
    call(&session, "requestAnimationFrame", &[on_frame.as_ref()])?;
    LIVE.with(|l| {
        let mut l = l.borrow_mut();
        l.session = Some(session);
        l.binding = Some(binding);
        l.layer = Some(layer);
        l.space = Some(space);
        l.on_frame = Some(on_frame);
        l.on_end = Some(on_end);
        l.running = true;
        l.frames = 0;
        l.missed = 0;
    });
    Ok(())
}

/// End the session (the eyes go when it has ended).
pub fn stop() {
    let s = LIVE.with(|l| l.borrow().session.clone());
    if let Some(s) = s {
        let _ = call(&s, "end", &[]);
    }
}

/// The reference space the eyes are given in, from now on (an offset space moves or turns the person).
pub fn set_reference_space(space: JsValue) {
    LIVE.with(|l| l.borrow_mut().space = Some(space));
}

/// `hook(time, frame)` runs at the start of every headset frame, before the app updates; `None` removes it.
pub fn set_frame_hook(hook: Option<Function>) {
    LIVE.with(|l| l.borrow_mut().hook = hook);
}

fn end() {
    let waker = LIVE.with(|l| {
        let mut l = l.borrow_mut();
        let keep = (l.device.take(), l.waker.take(), l.hook.take());
        let frames = l.frames;
        let missed = l.missed;
        // the closures are dropped after this callback (this one is still running): leak-free since `end` is their last use
        let old = core::mem::take(&mut *l);
        *l = Live { device: keep.0, waker: keep.1, hook: keep.2, frames, missed, ..Default::default() };
        drop_later(old);
        l.waker.is_some()
    });
    if waker {
        wake();
    }
}

/// Drop the session's closures once the callback running now (one of them) has returned.
fn drop_later(old: Live) {
    let cell = RefCell::new(Some(old));
    let f = Closure::once_into_js(move || drop(cell.borrow_mut().take()));
    let _ = call(&js_sys::global(), "setTimeout", &[&f, &JsValue::from_f64(0.0)]);
}

fn wake() {
    LIVE.with(|l| {
        if let Some(w) = l.borrow().waker.as_ref() {
            w();
        }
    });
}

fn on_frame(time: f64, frame: JsValue) {
    let Some((session, hook, cb)) = LIVE.with(|l| {
        let l = l.borrow();
        if !l.running {
            return None;
        }
        let cb: JsValue = l.on_frame.as_ref()?.as_ref().clone();
        Some((l.session.clone()?, l.hook.clone(), cb))
    }) else {
        return;
    };
    let _ = call(&session, "requestAnimationFrame", &[&cb]);
    if let Some(h) = hook
        && let Err(e) = h.call2(&JsValue::NULL, &JsValue::from_f64(time), &frame)
    {
        error!("bevy_webxr: the frame hook failed: {e:?}");
    }
    match read_frame(&frame) {
        Ok(Some(f)) => {
            LIVE.with(|l| {
                let mut l = l.borrow_mut();
                if l.pending.replace(f).is_some() {
                    l.missed += 1;
                }
            });
            wake();
        }
        Ok(None) => {}
        Err(e) => error!("bevy_webxr: reading the frame failed: {e:?}"),
    }
}

fn read_frame(frame: &JsValue) -> Result<Option<Frame>, JsValue> {
    let (binding, layer, space) = LIVE.with(|l| {
        let l = l.borrow();
        (l.binding.clone(), l.layer.clone(), l.space.clone())
    });
    let (Some(binding), Some(layer), Some(space)) = (binding, layer, space) else { return Ok(None) };
    let pose = call(frame, "getViewerPose", &[&space])?;
    if absent(&pose) {
        return Ok(None);
    }
    let list: Array = get(&pose, "views").dyn_into()?;
    let mut out = Frame { views: Vec::new(), targets: Vec::new() };
    for view in list.iter() {
        let sub = call(&binding, "getViewSubImage", &[&layer, &view])?;
        let tex = get(&sub, "colorTexture");
        let desc = call(&sub, "getViewDescriptor", &[])?;
        let layer_ix = num(&desc, "baseArrayLayer") as u32;
        let size = [num(&tex, "width") as u32, num(&tex, "height") as u32, (num(&tex, "depthOrArrayLayers") as u32).max(1)];
        let target = match out.targets.iter().position(|t| Object::is(&t.0, &tex) && t.1 == layer_ix) {
            Some(i) => i,
            None => {
                let format = get(&tex, "format").as_string().unwrap_or_default();
                out.targets.push((tex.clone(), layer_ix, size, format, num(&tex, "usage") as u32));
                out.targets.len() - 1
            }
        };
        let vp = get(&sub, "viewport");
        let tr = get(&view, "transform");
        let (p, q) = (get(&tr, "position"), get(&tr, "orientation"));
        let m: js_sys::Float32Array = get(&view, "projectionMatrix").dyn_into()?;
        let mut proj = [0f32; 16];
        m.copy_to(&mut proj);
        out.views.push(RawView {
            side: match get(&view, "eye").as_string().as_deref() {
                Some("left") => XrEyeSide::Left,
                Some("right") => XrEyeSide::Right,
                _ => XrEyeSide::None,
            },
            target: target as u32,
            size: UVec2::new(size[0], size[1]),
            viewport: (
                UVec2::new(num(&vp, "x").max(0.0) as u32, num(&vp, "y").max(0.0) as u32),
                UVec2::new(num(&vp, "width").max(1.0) as u32, num(&vp, "height").max(1.0) as u32),
            ),
            pos: Vec3::new(num(&p, "x") as f32, num(&p, "y") as f32, num(&p, "z") as f32),
            rot: Quat::from_xyzw(num(&q, "x") as f32, num(&q, "y") as f32, num(&q, "z") as f32, num(&q, "w") as f32).normalize(),
            proj,
        });
    }
    Ok(Some(out))
}

fn format_of(s: &str) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as F;
    Some(match s {
        "rgba8unorm" => F::Rgba8Unorm,
        "rgba8unorm-srgb" => F::Rgba8UnormSrgb,
        "bgra8unorm" => F::Bgra8Unorm,
        "bgra8unorm-srgb" => F::Bgra8UnormSrgb,
        "rgba16float" => F::Rgba16Float,
        _ => return None,
    })
}

/// This update's headset frame, if a frame started it: its textures become the eyes' targets.
pub(crate) fn take_frame(device: Option<&RenderDevice>, views: &mut ManualTextureViews) -> Option<Vec<RawView>> {
    let f = LIVE.with(|l| l.borrow_mut().pending.take())?;
    let device = device?.wgpu_device();
    for (i, (tex, layer, size, format, usage)) in f.targets.iter().enumerate() {
        let Some(format) = format_of(format) else {
            warn!("bevy_webxr: the headset's texture format {format} is not supported");
            return None;
        };
        let desc = wgpu::TextureDescriptor {
            label: Some("webxr layer"),
            size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: size[2] },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::from_bits_truncate(*usage),
            view_formats: &[],
        };
        let texture = device.create_texture_from_webgpu_handle(tex.clone().unchecked_into(), &desc, None);
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("webxr eye"),
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: *layer,
            array_layer_count: Some(1),
            ..Default::default()
        });
        // the layer holds sRGB in a format that does not encode it: Bevy's last blit encodes it
        views.insert(
            ManualTextureViewHandle(FIRST_VIEW_HANDLE + i as u32),
            ManualTextureView::new(view.into(), UVec2::new(size[0], size[1]), format, true),
        );
    }
    Some(f.views)
}

pub(crate) fn counts() -> (bool, u64, u64) {
    LIVE.with(|l| {
        let l = l.borrow();
        (l.running, l.frames, l.missed)
    })
}

pub(crate) fn count_frame() {
    LIVE.with(|l| l.borrow_mut().frames += 1);
}
