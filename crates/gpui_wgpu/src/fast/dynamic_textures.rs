//! GPU-written textures sampled directly by the ordinary sprite pipeline.
//!
//! The context owns the lookup table; the producer owns each entry through
//! `WgpuDynamicTexture`. No GPU objects enter GPUI's process-wide upload
//! backend, so browser handles stay on their browser thread too.

use std::{collections::HashMap, sync::Arc};

use anyhow::{Context as _, Result};
use gpui::{Bounds, DevicePixels, DynamicTexture, DynamicTextureId, Pixels, Point, Size, Window};
use parking_lot::Mutex;

use crate::WgpuContext;

#[derive(Clone, Default)]
pub(crate) struct TextureStore(
    Arc<Mutex<HashMap<DynamicTextureId, (wgpu::Texture, wgpu::TextureView)>>>,
);

impl TextureStore {
    pub(crate) fn view(&self, id: DynamicTextureId) -> Option<wgpu::TextureView> {
        self.0.lock().get(&id).map(|(_, view)| view.clone())
    }

    pub(crate) fn texture(&self, id: DynamicTextureId) -> Option<wgpu::Texture> {
        self.0.lock().get(&id).map(|(texture, _)| texture.clone())
    }
}

/// An owned render target that GPUI samples without an upload or transfer copy.
///
/// Allocate it from the context drawing the window. Dropping it frees its
/// entry and retires its sprite id, so later sprite lookups skip it.
/// Notify the view when removing content, as for other view state changes.
/// A different context cannot resolve its id, even on the same adapter.
///
/// Check the creating context's `device_lost()` when handling device loss,
/// even if contents change rarely. Drop its targets promptly, before replacing
/// the context: each owner retains a context clone and its device. Recreate
/// targets from the replacement context and render their contents again.
/// `render` refuses a lost device; `paint` can still succeed for a stale owner,
/// but the replacement context skips its sprite and displays no texture.
pub struct WgpuDynamicTexture {
    pub(crate) context: WgpuContext,
    pub(crate) texture: DynamicTexture,
    pub(crate) size: Size<DevicePixels>,
    detached: bool,
}

impl WgpuContext {
    /// Whether this context runs on a software rasterizer (llvmpipe, SwiftShader, WARP)
    /// rather than a hardware GPU.
    pub fn is_software_adapter(&self) -> bool {
        self.adapter.get_info().device_type == wgpu::DeviceType::Cpu
    }

    /// Allocates a GPU-written dynamic texture on this context's device.
    ///
    /// The view uses `color_texture_format()` and `RENDER_ATTACHMENT |
    /// TEXTURE_BINDING | COPY_DST | COPY_SRC` (for `copy_from_textures` and
    /// `read_back`). There is no initial pixel upload. Render new contents
    /// with `WgpuDynamicTexture::render`, then paint with its `paint` method.
    pub fn create_dynamic_texture(&self, size: Size<DevicePixels>) -> Result<WgpuDynamicTexture> {
        anyhow::ensure!(!self.device_lost(), "dynamic texture device is lost");
        let limit = self.device.limits().max_texture_dimension_2d;
        anyhow::ensure!(
            size.width.0 > 0
                && size.height.0 > 0
                && size.width.0 as u32 <= limit
                && size.height.0 as u32 <= limit,
            "dynamic texture size must be positive and within the device's {limit} pixel limit"
        );
        let target = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("dynamic_texture"),
            size: wgpu::Extent3d {
                width: size.width.0 as u32,
                height: size.height.0 as u32,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.color_texture_format(),
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let texture = DynamicTexture::new_gpu(size)?;
        let view = target.create_view(&Default::default());
        self.fast_dynamic_textures
            .0
            .lock()
            .insert(texture.id(), (target, view));
        Ok(WgpuDynamicTexture {
            context: self.clone(),
            texture,
            size,
            detached: false,
        })
    }

    /// Wraps an already-allocated texture on this context's device (such as an imported dmabuf
    /// from [`WgpuContext::import_dmabuf`]) as a [`WgpuDynamicTexture`] sampled directly by
    /// GPUI's sprite pipeline.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub(crate) fn wrap_external_dynamic_texture(
        &self,
        target: wgpu::Texture,
    ) -> Result<WgpuDynamicTexture> {
        anyhow::ensure!(!self.device_lost(), "dynamic texture device is lost");
        let size = Size {
            width: DevicePixels(target.width() as i32),
            height: DevicePixels(target.height() as i32),
        };
        let texture = DynamicTexture::new_gpu(size)?;
        let view = target.create_view(&Default::default());
        self.fast_dynamic_textures
            .0
            .lock()
            .insert(texture.id(), (target, view));
        Ok(WgpuDynamicTexture {
            context: self.clone(),
            texture,
            size,
            detached: false,
        })
    }
}

impl WgpuDynamicTexture {
    /// Writes new contents and refreshes the window only after success.
    ///
    /// Submit the producer's commands on the creating context's queue before
    /// returning. GPUI's later submission samples the same texture; queue
    /// ordering makes a CPU wait or transfer copy unnecessary. Do not submit
    /// partial writes and then return an error. Call only when contents change.
    /// Outside paint, success requests a redraw. During paint it updates the
    /// current frame without scheduling another frame.
    /// Only this window is refreshed; notify other windows displaying the
    /// target so they redraw its new contents too.
    pub fn render<T>(
        &self,
        window: &mut Window,
        render: impl FnOnce(&wgpu::TextureView) -> Result<T>,
    ) -> Result<T> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "dynamic texture device is lost"
        );
        let view = self
            .context
            .fast_dynamic_textures
            .view(self.texture.id())
            .ok_or_else(|| anyhow::anyhow!("dynamic texture was removed"))?;
        let result = render(&view)?;
        window.refresh_dynamic_texture(self.texture)?;
        Ok(result)
    }

    /// Uploads BGRA8 CPU pixels directly into a sub-rectangle of this texture via `queue.write_texture`,
    /// avoiding full-frame sprite atlas allocations and clones. `bytes` starts at the top-left pixel
    /// of the region and has `bytes_per_row` bytes between consecutive rows.
    ///
    /// Call [`Self::refresh`] from the window after finishing uploads for the frame so GPUI samples
    /// the updated contents.
    pub fn write_region(
        &self,
        origin: Point<DevicePixels>,
        size: Size<DevicePixels>,
        bytes: &[u8],
        bytes_per_row: u32,
    ) -> Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "dynamic texture device is lost"
        );
        anyhow::ensure!(
            origin.x.0 >= 0 && origin.y.0 >= 0 && size.width.0 > 0 && size.height.0 > 0,
            "dynamic texture region must have non-negative origin and positive size"
        );
        let x = origin.x.0 as u32;
        let y = origin.y.0 as u32;
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        let tex_width = self.size.width.0 as u32;
        let tex_height = self.size.height.0 as u32;
        anyhow::ensure!(
            x.saturating_add(width) <= tex_width && y.saturating_add(height) <= tex_height,
            "dynamic texture region ({x},{y} {width}x{height}) exceeds texture size ({tex_width}x{tex_height})"
        );
        let row_bytes = width as usize * 4;
        anyhow::ensure!(
            bytes_per_row as usize >= row_bytes,
            "bytes_per_row ({bytes_per_row}) is smaller than region row width ({row_bytes})"
        );
        let required = (height as usize - 1) * bytes_per_row as usize + row_bytes;
        anyhow::ensure!(
            bytes.len() >= required,
            "pixel slice ({} bytes) is smaller than required region ({required} bytes)",
            bytes.len()
        );
        let target = self
            .context
            .fast_dynamic_textures
            .texture(self.texture.id())
            .context("dynamic texture was removed")?;
        self.context.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &target,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &bytes[..required],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Paints with the window's current clipping, opacity and painter order.
    /// Call during paint in a window using the creating context.
    pub fn paint(&self, window: &mut Window, bounds: Bounds<Pixels>) -> Result<()> {
        window.paint_dynamic_texture(bounds, self.texture)
    }

    /// [`Self::paint`] with rounded corners.
    pub fn paint_with_corners(
        &self,
        window: &mut Window,
        bounds: Bounds<Pixels>,
        corner_radii: gpui::Corners<Pixels>,
    ) -> Result<()> {
        window.paint_dynamic_texture_with_corners(bounds, self.texture, corner_radii)
    }

    /// Detaches this texture from GPUI's lookup table and dynamic-texture metadata synchronously
    /// on the calling thread, returning the underlying `(wgpu::Texture, wgpu::TextureView)` so
    /// GPU resource destruction can happen off-thread after synchronization completes.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub(crate) fn detach(mut self) -> Option<(wgpu::Texture, wgpu::TextureView)> {
        self.detached = true;
        let removed = self
            .context
            .fast_dynamic_textures
            .0
            .lock()
            .remove(&self.texture.id());
        self.texture.remove();
        removed
    }
}

impl Drop for WgpuDynamicTexture {
    fn drop(&mut self) {
        if self.detached {
            return;
        }
        let removed = self
            .context
            .fast_dynamic_textures
            .0
            .lock()
            .remove(&self.texture.id());
        self.texture.remove();
        drop(removed);
    }
}

#[cfg(all(test, feature = "test-support", not(target_family = "wasm")))]
mod tests;
