//! External textures: frames another GPU client drew (a browser engine's
//! compositor, a video decoder) shown through a [`WgpuDynamicTexture`] without
//! a round trip through CPU memory.
//!
//! - [`WgpuContext::current`] hands a producer the context this thread's
//!   windows draw with, so it imports into the same device GPUI samples from.
//! - On Linux (Vulkan), [`WgpuContext::import_dmabuf`] wraps a single-plane
//!   dmabuf as a `wgpu::Texture` (wgpu-hal's `texture_from_dmabuf_fd` plus
//!   `create_texture_from_hal`), and [`WgpuDynamicTexture::copy_from_textures`]
//!   copies it in on the GPU. The device asks for
//!   `VULKAN_EXTERNAL_MEMORY_DMA_BUF` whenever the adapter offers it: the
//!   feature only unlocks the import call, since wgpu-hal enables the
//!   underlying extensions whenever the driver has them.
//!
//! The copy, rather than sampling the import directly, lets the producer
//! reuse its buffer as soon as the copy finished (`wait: true`), and keeps the
//! sprite pipeline's single texture format.

use std::{
    cell::RefCell,
    rc::{Rc, Weak},
};

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, Point, Size, Window};

use crate::{GpuContext, WgpuContext, WgpuDynamicTexture};

thread_local! {
    /// The shared context of the windows created on this thread (the platform
    /// shares one per client and replaces its contents on device recovery).
    static CURRENT: RefCell<Option<Weak<RefCell<Option<WgpuContext>>>>> =
        const { RefCell::new(None) };
}

/// Called by every renderer that draws with a shared context.
#[cfg_attr(target_family = "wasm", allow(dead_code))]
pub(crate) fn register_gpu_context(context: &GpuContext) {
    CURRENT.with(|current| *current.borrow_mut() = Some(Rc::downgrade(context)));
}

/// Device features external textures use, when the adapter has them.
pub(crate) fn optional_device_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    if adapter.get_info().backend == wgpu::Backend::Vulkan {
        return adapter.features() & wgpu::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF;
    }
    let _ = adapter;
    wgpu::Features::empty()
}

/// External dmabuf textures arrive in `VK_IMAGE_LAYOUT_GENERAL`; in wgpu-hal's
/// Vulkan layout derivation, combining `COPY_SRC | RESOURCE` maps to `GENERAL`
/// without triggering a `VK_IMAGE_LAYOUT_UNDEFINED` discard transition.
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub(crate) const EXTERNAL_TEXTURE_STATE: wgpu::TextureUses =
    wgpu::TextureUses::COPY_SRC.union(wgpu::TextureUses::RESOURCE);

/// A single-plane dmabuf to import with [`WgpuContext::import_dmabuf`].
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
#[derive(Debug)]
pub struct DmabufImport<'a> {
    /// The plane's file descriptor. It is duplicated; the caller keeps it.
    pub fd: std::os::fd::BorrowedFd<'a>,
    pub width: u32,
    pub height: u32,
    /// `Bgra8Unorm` for DRM `ARGB8888`/`XRGB8888`, `Rgba8Unorm` for `ABGR8888`.
    pub format: wgpu::TextureFormat,
    /// The DRM format modifier (`0` is linear).
    pub modifier: u64,
    /// Bytes per row of the plane.
    pub stride: u32,
    /// Byte offset of the plane in the buffer.
    pub offset: u64,
}

impl WgpuContext {
    /// The context the windows on this thread draw with, if a window was
    /// created here. It follows device recovery: call it again after a loss
    /// instead of keeping the returned clone.
    pub fn current() -> Option<WgpuContext> {
        CURRENT.with(|current| {
            let shared = current.borrow().as_ref()?.upgrade()?;
            let context = shared.try_borrow().ok()?.clone();
            context.filter(|context| !context.device_lost())
        })
    }

    /// Whether [`Self::import_dmabuf`] can work on this device.
    pub fn supports_dmabuf_import(&self) -> bool {
        cfg!(any(target_os = "linux", target_os = "freebsd"))
            && self
                .device
                .features()
                .contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_DMA_BUF)
    }

    /// The DRM render node (`major`, `minor`) of this device's GPU, when the
    /// driver reports it (`VK_EXT_physical_device_drm`); `/dev/dri/renderD<minor>`
    /// on Linux. Producers allocate their buffers there so imports stay on one GPU.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub fn drm_render_node(&self) -> Option<(u32, u32)> {
        use ash::vk;
        // SAFETY: the hal device is only read, and outlives this call.
        let hal_device = unsafe { self.device.as_hal::<wgpu::hal::api::Vulkan>() }?;
        let instance = hal_device.shared_instance().raw_instance();
        let physical_device = hal_device.raw_physical_device();
        // SAFETY: a valid physical device of this instance.
        let extensions =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }.ok()?;
        let has_drm = extensions.iter().any(|extension| {
            extension.extension_name_as_c_str().ok() == Some(ash::ext::physical_device_drm::NAME)
        });
        if !has_drm {
            return None;
        }
        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut drm);
        // SAFETY: the extension is present, so the chained struct is understood.
        unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
        (drm.has_render != 0).then(|| (drm.render_major as u32, drm.render_minor as u32))
    }

    /// Wraps a dmabuf as a texture usable as a copy source on this device.
    ///
    /// The texture holds its own reference to the buffer's memory (the fd is
    /// duplicated); its contents are whatever the producer last wrote, so copy
    /// out of it before the producer reuses the buffer.
    ///
    /// # Safety
    ///
    /// The buffer must hold a `width` x `height` image of `format` laid out as
    /// `modifier`, `stride` and `offset` describe, and the producer's writes
    /// must be finished (or fenced) before this device reads it.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub unsafe fn import_dmabuf(&self, import: &DmabufImport<'_>) -> Result<wgpu::Texture> {
        anyhow::ensure!(
            self.supports_dmabuf_import(),
            "this device cannot import dmabufs"
        );
        anyhow::ensure!(
            import.width > 0 && import.height > 0,
            "dmabuf size must be positive"
        );
        let fd = import
            .fd
            .try_clone_to_owned()
            .context("duplicating dmabuf fd")?;
        let size = wgpu::Extent3d {
            width: import.width,
            height: import.height,
            depth_or_array_layers: 1,
        };
        let hal_descriptor = wgpu::hal::TextureDescriptor {
            label: Some("external_dmabuf"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: import.format,
            usage: EXTERNAL_TEXTURE_STATE,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
        };
        let hal_texture = {
            // SAFETY: only used for this call; the hal device outlives it.
            let hal_device = unsafe { self.device.as_hal::<wgpu::hal::api::Vulkan>() }
                .context("the device is not Vulkan")?;
            // SAFETY: the caller guarantees the layout; the feature was checked above.
            unsafe {
                hal_device.texture_from_dmabuf_fd(
                    fd,
                    &hal_descriptor,
                    import.modifier,
                    import.stride as u64,
                    import.offset,
                )
            }
            .map_err(|error| anyhow::anyhow!("importing dmabuf: {error}"))?
        };
        // SAFETY: made on this device from `hal_descriptor`; its memory holds the
        // producer's pixels in GENERAL layout (external queue family), so start
        // wgpu's tracker in `EXTERNAL_TEXTURE_STATE` (GENERAL) rather than
        // `UNINITIALIZED` (UNDEFINED, which may discard contents on NVIDIA).
        Ok(unsafe {
            self.device
                .create_texture_from_hal::<wgpu::hal::api::Vulkan>(
                    hal_texture,
                    &wgpu::TextureDescriptor {
                        label: Some("external_dmabuf"),
                        size,
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: import.format,
                        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                    },
                    EXTERNAL_TEXTURE_STATE,
                    true,
                )
        })
    }

    /// Reads a 4-byte-per-pixel texture back to CPU memory, tightly packed,
    /// top row first. Blocks until the GPU finished. For startup probes and
    /// diagnostics, not per-frame use. The texture needs `COPY_SRC`.
    pub fn read_texture(&self, texture: &wgpu::Texture) -> Result<Vec<u8>> {
        anyhow::ensure!(
            texture.format().block_copy_size(None) == Some(4),
            "read_texture supports 4-byte formats only"
        );
        let (width, height) = (texture.width(), texture.height());
        let row = width * 4;
        let padded_row = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("external_texture_readback"),
            size: padded_row as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("external_texture_readback"),
            });
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(height),
                },
            },
            texture.size(),
        );
        let submission = self.queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(2)),
            })
            .map_err(|error| anyhow::anyhow!("waiting for readback: {error}"))?;
        let mapped = slice
            .get_mapped_range()
            .map_err(|error| anyhow::anyhow!("mapping readback: {error}"))?;
        let mut pixels = Vec::with_capacity((row * height) as usize);
        for y in 0..height as usize {
            let start = y * padded_row as usize;
            pixels.extend_from_slice(&mapped[start..start + row as usize]);
        }
        drop(mapped);
        buffer.unmap();
        Ok(pixels)
    }
}

impl WgpuDynamicTexture {
    /// The texture's size in device pixels.
    pub fn size(&self) -> Size<DevicePixels> {
        self.size
    }

    /// The texture's format (the context's `color_texture_format()`).
    pub fn format(&self) -> wgpu::TextureFormat {
        self.context.color_texture_format()
    }

    /// Copies each source (same format, `COPY_SRC`) into this texture with its
    /// top-left at the given point, in order, on the GPU, and submits once,
    /// without a window: for producers whose frames arrive outside paint (a
    /// page, then a popup drawn over it). Parts outside the texture are cut
    /// off. With `wait`, blocks until the copies finished, for producers that
    /// reuse a source as soon as this returns.
    ///
    /// Windows are not refreshed: call [`Self::refresh`] from the window, or
    /// notify the view, so the next frame samples the new contents.
    pub fn copy_from_textures(
        &self,
        sources: &[(&wgpu::Texture, Point<DevicePixels>)],
        wait: bool,
    ) -> Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "dynamic texture device is lost"
        );
        let target = self
            .context
            .fast_dynamic_textures
            .texture(self.texture.id())
            .context("dynamic texture was removed")?;
        let mut encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("external_texture_copy"),
                });
        for (source, origin) in sources {
            anyhow::ensure!(
                source.format() == self.format(),
                "source format {:?} differs from the dynamic texture's {:?}",
                source.format(),
                self.format()
            );
            let (x, y) = (origin.x.0, origin.y.0);
            let source_x = (-x).max(0) as u32;
            let source_y = (-y).max(0) as u32;
            let target_x = x.max(0) as u32;
            let target_y = y.max(0) as u32;
            let width = source
                .width()
                .saturating_sub(source_x)
                .min(target.width().saturating_sub(target_x));
            let height = source
                .height()
                .saturating_sub(source_y)
                .min(target.height().saturating_sub(target_y));
            if width == 0 || height == 0 {
                continue;
            }
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: source,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: source_x,
                        y: source_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &target,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: target_x,
                        y: target_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }
        let submission = self.context.queue.submit([encoder.finish()]);
        if wait {
            self.context
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(std::time::Duration::from_millis(500)),
                })
                .map_err(|error| anyhow::anyhow!("waiting for the copy: {error}"))?;
        }
        Ok(())
    }

    /// Like [`Self::copy_from_textures`], but transfers Vulkan external queue
    /// family ownership (`VK_QUEUE_FAMILY_FOREIGN_EXT` or `VK_QUEUE_FAMILY_EXTERNAL`)
    /// around the copy and returns each source to `GENERAL` layout in a single
    /// queue submission. Use this for textures imported with
    /// [`WgpuContext::import_dmabuf`].
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    pub fn copy_from_external_textures(
        &self,
        sources: &[(&wgpu::Texture, Point<DevicePixels>)],
        wait: bool,
    ) -> Result<()> {
        use ash::vk;

        if sources.is_empty() {
            return Ok(());
        }
        anyhow::ensure!(
            !self.context.device_lost(),
            "dynamic texture device is lost"
        );
        let target = self
            .context
            .fast_dynamic_textures
            .texture(self.texture.id())
            .context("dynamic texture was removed")?;

        let vulkan_ownership = unsafe {
            self.context
                .device
                .as_hal::<wgpu::hal::api::Vulkan>()
                .and_then(|hal_device| {
                    let external_queue_family = if hal_device
                        .enabled_device_extensions()
                        .contains(&ash::ext::queue_family_foreign::NAME)
                    {
                        vk::QUEUE_FAMILY_FOREIGN_EXT
                    } else {
                        vk::QUEUE_FAMILY_EXTERNAL
                    };
                    let mut images = Vec::with_capacity(sources.len());
                    for (source, _) in sources {
                        let hal_texture = source.as_hal::<wgpu::hal::api::Vulkan>()?;
                        images.push(hal_texture.raw_handle());
                    }
                    Some((
                        hal_device.raw_device().clone(),
                        hal_device.queue_family_index(),
                        external_queue_family,
                        images,
                    ))
                })
        };

        let mut copy_encoder =
            self.context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("external_texture_copy"),
                });
        for (source, origin) in sources {
            anyhow::ensure!(
                source.format() == self.format(),
                "source format {:?} differs from the dynamic texture's {:?}",
                source.format(),
                self.format()
            );
            let (x, y) = (origin.x.0, origin.y.0);
            let source_x = (-x).max(0) as u32;
            let source_y = (-y).max(0) as u32;
            let target_x = x.max(0) as u32;
            let target_y = y.max(0) as u32;
            let width = source
                .width()
                .saturating_sub(source_x)
                .min(target.width().saturating_sub(target_x));
            let height = source
                .height()
                .saturating_sub(source_y)
                .min(target.height().saturating_sub(target_y));
            if width == 0 || height == 0 {
                continue;
            }
            copy_encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: source,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: source_x,
                        y: source_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &target,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: target_x,
                        y: target_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
        }

        let submission = if let Some((raw_device, local_family, external_family, images)) =
            vulkan_ownership
        {
            copy_encoder.transition_resources(
                std::iter::empty(),
                sources.iter().map(|(source, _)| wgpu::TextureTransition {
                    texture: *source,
                    selector: None,
                    state: EXTERNAL_TEXTURE_STATE,
                }),
            );
            let acquire = external_ownership_barrier(
                &self.context.device,
                &raw_device,
                &images,
                external_family,
                local_family,
                true,
            )?;
            let release = external_ownership_barrier(
                &self.context.device,
                &raw_device,
                &images,
                local_family,
                external_family,
                false,
            )?;
            self.context
                .queue
                .submit([acquire, copy_encoder.finish(), release])
        } else {
            self.context.queue.submit([copy_encoder.finish()])
        };

        if wait {
            self.context
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission),
                    timeout: Some(std::time::Duration::from_millis(500)),
                })
                .map_err(|error| anyhow::anyhow!("waiting for the copy: {error}"))?;
        }
        Ok(())
    }

    /// Reads the contents back (see [`WgpuContext::read_texture`]): for
    /// pictures of what the texture shows, not per-frame use.
    pub fn read_back(&self) -> Result<Vec<u8>> {
        let texture = self
            .context
            .fast_dynamic_textures
            .texture(self.texture.id())
            .context("dynamic texture was removed")?;
        self.context.read_texture(&texture)
    }

    /// Marks the contents written after [`Self::copy_from_textures`]: what
    /// `render` does after its closure. Outside paint it requests a redraw.
    pub fn refresh(&self, window: &mut Window) -> Result<()> {
        window.refresh_dynamic_texture(self.texture)
    }
}

/// Acquires `acquire_tex` from Vulkan external/foreign queue family ownership for sampling by
/// GPUI's graphics queue, and optionally transitions `release_tex` back to `GENERAL` and releases
/// it to the external/foreign queue family, all in one non-blocking queue submission.
#[cfg(any(target_os = "linux", target_os = "freebsd"))]
pub(crate) fn acquire_and_release_external_textures(
    context: &WgpuContext,
    acquire_tex: &wgpu::Texture,
    release_tex: Option<&wgpu::Texture>,
) -> Result<Option<wgpu::SubmissionIndex>> {
    use ash::vk;

    let vulkan_info = unsafe {
        context
            .device
            .as_hal::<wgpu::hal::api::Vulkan>()
            .and_then(|hal_device| {
                let external_family = if hal_device
                    .enabled_device_extensions()
                    .contains(&ash::ext::queue_family_foreign::NAME)
                {
                    vk::QUEUE_FAMILY_FOREIGN_EXT
                } else {
                    vk::QUEUE_FAMILY_EXTERNAL
                };
                let acquire_img = acquire_tex.as_hal::<wgpu::hal::api::Vulkan>()?.raw_handle();
                let release_img = match release_tex {
                    Some(tex) => Some(tex.as_hal::<wgpu::hal::api::Vulkan>()?.raw_handle()),
                    None => None,
                };
                Some((
                    hal_device.raw_device().clone(),
                    hal_device.queue_family_index(),
                    external_family,
                    acquire_img,
                    release_img,
                ))
            })
    };
    let Some((raw_device, local_family, external_family, acquire_img, release_img)) = vulkan_info
    else {
        return Ok(None);
    };

    let mut buffers = Vec::with_capacity(3);
    if let (Some(tex), Some(release_img)) = (release_tex, release_img) {
        let mut transition_enc =
            context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("external_ring_release_transition"),
                });
        transition_enc.transition_resources(
            std::iter::empty(),
            std::iter::once(wgpu::TextureTransition {
                texture: tex,
                selector: None,
                state: EXTERNAL_TEXTURE_STATE,
            }),
        );
        buffers.push(transition_enc.finish());

        let mut release_enc =
            context
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("external_ring_release_barrier"),
                });
        let barrier = vk::ImageMemoryBarrier::default()
            .image(release_img)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_queue_family_index(local_family)
            .dst_queue_family_index(external_family)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::empty());
        unsafe {
            release_enc.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|hal_encoder| {
                let hal_encoder =
                    hal_encoder.context("recording Vulkan external ring release barrier")?;
                raw_device.cmd_pipeline_barrier(
                    hal_encoder.raw_handle(),
                    vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    std::slice::from_ref(&barrier),
                );
                Ok::<_, anyhow::Error>(())
            })?;
        }
        buffers.push(release_enc.finish());
    }

    let mut acquire_enc = context
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("external_ring_acquire_barrier"),
        });
    let barrier = vk::ImageMemoryBarrier::default()
        .image(acquire_img)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
        .src_queue_family_index(external_family)
        .dst_queue_family_index(local_family)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_access_mask(vk::AccessFlags::empty())
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ);
    unsafe {
        acquire_enc.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|hal_encoder| {
            let hal_encoder =
                hal_encoder.context("recording Vulkan external ring acquire barrier")?;
            raw_device.cmd_pipeline_barrier(
                hal_encoder.raw_handle(),
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                std::slice::from_ref(&barrier),
            );
            Ok::<_, anyhow::Error>(())
        })?;
    }
    buffers.push(acquire_enc.finish());

    let sub = context.queue.submit(buffers);
    Ok(Some(sub))
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
fn external_ownership_barrier(
    device: &wgpu::Device,
    raw_device: &ash::Device,
    images: &[ash::vk::Image],
    from_queue_family: u32,
    to_queue_family: u32,
    acquire: bool,
) -> Result<wgpu::CommandBuffer> {
    use ash::vk;

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some(if acquire {
            "external_dmabuf_acquire"
        } else {
            "external_dmabuf_release"
        }),
    });
    let barriers: Vec<vk::ImageMemoryBarrier<'_>> = images
        .iter()
        .map(|&image| {
            vk::ImageMemoryBarrier::default()
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_queue_family_index(from_queue_family)
                .dst_queue_family_index(to_queue_family)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(if acquire {
                    vk::AccessFlags::empty()
                } else {
                    vk::AccessFlags::TRANSFER_READ
                })
                .dst_access_mask(if acquire {
                    vk::AccessFlags::TRANSFER_READ
                } else {
                    vk::AccessFlags::empty()
                })
        })
        .collect();
    // Leave layout in GENERAL so wgpu's tracker stays in sync with `EXTERNAL_TEXTURE_STATE`.
    unsafe {
        encoder.as_hal_mut::<wgpu::hal::api::Vulkan, _, _>(|hal_encoder| {
            let hal_encoder = hal_encoder.context("recording Vulkan external ownership barrier")?;
            raw_device.cmd_pipeline_barrier(
                hal_encoder.raw_handle(),
                if acquire {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                } else {
                    vk::PipelineStageFlags::TRANSFER
                },
                if acquire {
                    vk::PipelineStageFlags::TRANSFER
                } else {
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE
                },
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &barriers,
            );
            Ok::<_, anyhow::Error>(())
        })?;
    }
    Ok(encoder.finish())
}
