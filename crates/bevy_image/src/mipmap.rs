//! Mipmap generation on the CPU for uncompressed 8-bit images.

use crate::Image;
use wgpu_types::{TextureDimension, TextureFormat};

impl Image {
    /// Fills in a full mip chain for a 2D image that has only its base level: each level a 2x2 box
    /// filter of the one above (edge pixels repeated where a size is odd), down to 1x1.
    ///
    /// Images whose samplers ask for mipmap filtering need this: without lower levels the GPU
    /// samples the full-resolution texture at any distance, which aliases (distant surfaces
    /// sparkle) and misses the texture cache.
    ///
    /// sRGB formats are averaged in linear space; alpha always is. Supported formats:
    /// `R8Unorm`, `Rg8Unorm`, `Rgba8Unorm`, `Rgba8UnormSrgb`, `Bgra8Unorm`, `Bgra8UnormSrgb`.
    /// Returns `false` and leaves the image unchanged for anything else (block-compressed or float
    /// formats, 3D textures, array layers, images that already have mips or have no data).
    pub fn generate_mipmaps(&mut self) -> bool {
        let desc = &self.texture_descriptor;
        let channels = match desc.format {
            TextureFormat::R8Unorm => 1,
            TextureFormat::Rg8Unorm => 2,
            TextureFormat::Rgba8Unorm
            | TextureFormat::Rgba8UnormSrgb
            | TextureFormat::Bgra8Unorm
            | TextureFormat::Bgra8UnormSrgb => 4,
            _ => return false,
        };
        let (width, height) = (desc.size.width, desc.size.height);
        if desc.dimension != TextureDimension::D2
            || desc.size.depth_or_array_layers != 1
            || desc.mip_level_count != 1
            || (width <= 1 && height <= 1)
        {
            return false;
        }
        let Some(base) = self.data.as_ref() else {
            return false;
        };
        if base.len() != (width * height) as usize * channels {
            return false;
        }
        let srgb = desc.format.is_srgb();
        // Colour channels of sRGB formats are averaged in linear light; alpha (channel 3) never.
        let linear_channel = |c: usize| srgb && c < 3;
        let to_linear: [f32; 256] = core::array::from_fn(|v| srgb_to_linear(v as f32 / 255.0));
        // Back to sRGB bytes without a `powf` per texel (most of the time on the web): the linear value halfway between
        // each pair of neighbouring bytes, searched. The same byte as rounding the exact conversion.
        let to_srgb: [f32; 255] = core::array::from_fn(|i| srgb_to_linear((i as f32 + 0.5) / 255.0));

        let levels = 32 - width.max(height).leading_zeros();
        let mut data = Vec::with_capacity(base.len() * 4 / 3 + channels * levels as usize);
        data.extend_from_slice(base);
        let (mut src_start, mut w, mut h) = (0, width, height);
        for _ in 1..levels {
            let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
            let dst_start = data.len();
            data.resize(dst_start + (nw * nh) as usize * channels, 0);
            let (src, dst) = data.split_at_mut(dst_start);
            let src = &src[src_start..];
            let texel = |x: u32, y: u32, c: usize| {
                let v = src[(y.min(h - 1) * w + x.min(w - 1)) as usize * channels + c];
                if linear_channel(c) { to_linear[v as usize] } else { v as f32 / 255.0 }
            };
            for y in 0..nh {
                for x in 0..nw {
                    for c in 0..channels {
                        let (x0, y0) = (x * 2, y * 2);
                        let sum = texel(x0, y0, c)
                            + texel(x0 + 1, y0, c)
                            + texel(x0, y0 + 1, c)
                            + texel(x0 + 1, y0 + 1, c);
                        let v = sum / 4.0;
                        dst[(y * nw + x) as usize * channels + c] = if linear_channel(c) {
                            to_srgb.partition_point(|&t| t <= v) as u8
                        } else {
                            (v * 255.0 + 0.5) as u8
                        };
                    }
                }
            }
            (src_start, w, h) = (dst_start, nw, nh);
        }
        self.data = Some(data);
        self.texture_descriptor.mip_level_count = levels;
        true
    }
}

fn srgb_to_linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        bevy_math::ops::powf((v + 0.055) / 1.055, 2.4)
    }
}

#[cfg(test)]
mod tests {
    use crate::Image;
    use bevy_asset::RenderAssetUsages;
    use wgpu_types::{Extent3d, TextureDimension, TextureFormat};

    fn image(width: u32, height: u32, format: TextureFormat, data: Vec<u8>) -> Image {
        Image::new(
            Extent3d { width, height, depth_or_array_layers: 1 },
            TextureDimension::D2,
            data,
            format,
            RenderAssetUsages::default(),
        )
    }

    #[test]
    fn full_chain_box_filtered() {
        // 4x2 linear RGBA: left half black, right half white.
        let mut px = Vec::new();
        for _y in 0..2 {
            for x in 0..4 {
                let v = if x < 2 { 0 } else { 255 };
                px.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let mut img = image(4, 2, TextureFormat::Rgba8Unorm, px);
        assert!(img.generate_mipmaps());
        assert_eq!(img.texture_descriptor.mip_level_count, 3);
        let data = img.data.as_ref().unwrap();
        // 4x2 + 2x1 + 1x1 texels.
        assert_eq!(data.len(), (8 + 2 + 1) * 4);
        assert_eq!(&data[32..40], &[0, 0, 0, 255, 255, 255, 255, 255]);
        assert_eq!(&data[40..44], &[128, 128, 128, 255]);
        // Already mipmapped: unchanged.
        assert!(!img.generate_mipmaps());
    }

    #[test]
    fn srgb_averages_in_linear_light() {
        let mut img = image(2, 1, TextureFormat::Rgba8UnormSrgb, vec![0, 0, 0, 0, 255, 255, 255, 255]);
        assert!(img.generate_mipmaps());
        let last = &img.data.as_ref().unwrap()[8..12];
        // Linear 0.5 is sRGB ~188, not 128; alpha is averaged as is.
        assert_eq!(last, &[188, 188, 188, 128]);
    }

    #[test]
    fn srgb_bytes_match_the_exact_conversion() {
        // pairs of sRGB bytes averaged: the table gives what rounding the exact conversion gives
        let exact = |v: f32| {
            let s = if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * bevy_math::ops::powf(v, 1.0 / 2.4) - 0.055 };
            (s * 255.0 + 0.5) as u8
        };
        for a in 0..=255u8 {
            for b in (0..=255u8).step_by(7) {
                let mut img = image(2, 1, TextureFormat::Rgba8UnormSrgb, vec![a, a, a, 255, b, b, b, 255]);
                assert!(img.generate_mipmaps());
                let mean = (super::srgb_to_linear(a as f32 / 255.0) + super::srgb_to_linear(b as f32 / 255.0)) / 2.0;
                let got = img.data.as_ref().unwrap()[8];
                assert!(got.abs_diff(exact(mean)) <= 1, "{a} {b}: {got} vs {}", exact(mean));
            }
        }
    }

    #[test]
    fn odd_sizes_and_unsupported_formats() {
        let mut img = image(3, 3, TextureFormat::R8Unorm, vec![100; 9]);
        assert!(img.generate_mipmaps());
        assert_eq!(img.texture_descriptor.mip_level_count, 2);
        assert_eq!(img.data.as_ref().unwrap().len(), 9 + 1);
        let mut img = image(2, 2, TextureFormat::Rgba16Float, vec![0; 32]);
        assert!(!img.generate_mipmaps());
    }
}
