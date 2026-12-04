use bevy_camera::ManualTextureViewHandle;
use bevy_ecs::resource::Resource;
use bevy_extract_macros::ExtractResource;
use bevy_math::UVec2;
use bevy_platform::collections::HashMap;
use wgpu::TextureFormat;

use crate::{render_resource::TextureView, RenderApp};

/// A manually managed [`TextureView`] for use as a [`bevy_camera::RenderTarget`].
#[derive(Debug, Clone)]
pub struct ManualTextureView {
    pub texture_view: TextureView,
    pub size: UVec2,
    pub view_format: TextureFormat,
    /// The target holds sRGB-encoded colour in a format that does not encode it (`Rgba8Unorm`, `Bgra8Unorm`):
    /// the final blit encodes it. WebXR layers are such targets: their textures have no sRGB view.
    pub encode_srgb: bool,
}

impl ManualTextureView {
    pub fn with_default_format(texture_view: TextureView, size: UVec2) -> Self {
        Self {
            texture_view,
            size,
            view_format: TextureFormat::Rgba8UnormSrgb,
            encode_srgb: false,
        }
    }

    /// A view of `view_format`. A non-sRGB 8-bit format that the consumer reads as sRGB (an XR compositor's
    /// layer, a canvas) is encoded by the final blit; any other format gets linear colour, as before.
    pub fn new(texture_view: TextureView, size: UVec2, view_format: TextureFormat, srgb_data: bool) -> Self {
        let encode_srgb = srgb_data
            && matches!(view_format, TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm);
        Self {
            texture_view,
            size,
            view_format,
            encode_srgb,
        }
    }
}

/// Resource that stores manually managed [`ManualTextureView`]s for use as a [`RenderTarget`](bevy_camera::RenderTarget).
/// This type dereferences to a `HashMap<ManualTextureViewHandle, ManualTextureView>`.
/// To add a new texture view, pick a new [`ManualTextureViewHandle`] and insert it into the map.
/// Then, to render to the view, set a [`Camera`](bevy_camera::Camera)s `target` to `RenderTarget::TextureView(handle)`.
/// ```ignore
/// # use bevy_ecs::prelude::*;
/// # let mut world = World::default();
/// # world.insert_resource(ManualTextureViews::default());
/// # let texture_view = todo!();
/// let manual_views = world.resource_mut::<ManualTextureViews>();
/// let manual_view = ManualTextureView::with_default_format(texture_view, UVec2::new(1024, 1024));
///
/// // Choose an unused handle value; it's likely only you are inserting manual views.
/// const MANUAL_VIEW_HANDLE: ManualTextureViewHandle = ManualTextureViewHandle::new(42);
/// manual_views.insert(MANUAL_VIEW_HANDLE, manual_view);
///
/// // Now you can spawn a Camera that renders to the manual view:
/// # use bevy_camera::{Camera, RenderTarget};
/// world.spawn(Camera {
///     target: RenderTarget::TextureView(MANUAL_VIEW_HANDLE),
///     ..Default::default()
/// });
/// ```
/// Bevy will then use the `ManualTextureViews` resource to find your texture view and render to it.
#[derive(Default, Clone, Resource, ExtractResource)]
#[extract_app(RenderApp)]
pub struct ManualTextureViews(HashMap<ManualTextureViewHandle, ManualTextureView>);

impl core::ops::Deref for ManualTextureViews {
    type Target = HashMap<ManualTextureViewHandle, ManualTextureView>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl core::ops::DerefMut for ManualTextureViews {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
