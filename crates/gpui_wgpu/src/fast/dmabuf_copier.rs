//! Dedicated Vulkan DMA transfer engine for Linux external dmabuf frames.
//!
//! Copies Chromium's `OnAcceleratedPaint` dmabufs into a triple-buffered ring
//! of GPU-resident VRAM textures on a secondary Vulkan device's hardware
//! transfer queue (`VK_QUEUE_TRANSFER_BIT` when available) with explicit
//! `SYNC_FILE` semaphores (`VK_KHR_external_semaphore_fd`). This keeps dmabuf
//! copies completely off GPUI's 3D graphics queue and eliminates CPU waits
//! inside `OnAcceleratedPaint` when the caller attaches the returned
//! `SYNC_FILE` read fence to the source dmabuf (`DMA_BUF_IOCTL_IMPORT_SYNC_FILE`).

use std::collections::VecDeque;
use std::ffi::CStr;
use std::os::fd::{AsFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use ash::vk;
use gpui::{Bounds, Corners, Pixels, Window};
use parking_lot::{Condvar, Mutex};

use crate::fast::external_texture::{DmabufImport, acquire_and_release_external_textures};
use crate::{WgpuContext, WgpuDynamicTexture};

const RING_SLOTS: usize = 3;
const MAX_CACHED_SOURCES: usize = 6;
const FENCE_WAIT_NS: u64 = 500_000_000;
const MAX_PENDING_TEARDOWNS: usize = 32;
const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Cache key identifying a pooled Chromium dmabuf by kernel inode and layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmabufSourceKey {
    pub dev: u64,
    pub ino: u64,
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
    pub modifier: u64,
    pub stride: u32,
    pub offset: u64,
}

/// Shared secondary Vulkan device dedicated to external dmabuf DMA copies.
struct CopierDevice {
    device: ash::Device,
    external_memory_fd: ash::khr::external_memory_fd::Device,
    external_semaphore_fd: ash::khr::external_semaphore_fd::Device,
    drm_modifier_ext: ash::ext::image_drm_format_modifier::Device,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    queue: Mutex<vk::Queue>,
    queue_family: u32,
    external_queue_family: u32,
    supports_sync_file_export: bool,
    supports_sync_file_import: bool,
    bgra_export_modifiers: Vec<u64>,
    rgba_export_modifiers: Vec<u64>,
    /// Keeps GPUI's `VkInstance` alive until after `CopierDevice::drop` calls `vkDestroyDevice`
    /// (Rust runs `Drop::drop` before dropping fields).
    _instance: wgpu::Instance,
}

// SAFETY: Vulkan device handles are thread-safe when queue submissions are
// serialized through `self.queue` and per-ring command pools/buffers stay owned
// by their ring.
unsafe impl Send for CopierDevice {}
unsafe impl Sync for CopierDevice {}

impl Drop for CopierDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_device(None);
        }
    }
}

static SHARED_COPIER: Mutex<Option<(usize, Arc<CopierDevice>)>> = Mutex::new(None);

fn shared_copier(context: &WgpuContext) -> Result<Arc<CopierDevice>> {
    let device_key = Arc::as_ptr(&context.device) as usize;
    let mut guard = SHARED_COPIER.lock();
    if let Some((key, copier)) = guard.as_ref()
        && *key == device_key
    {
        return Ok(Arc::clone(copier));
    }
    let copier = Arc::new(CopierDevice::new(context)?);
    *guard = Some((device_key, Arc::clone(&copier)));
    Ok(copier)
}

impl CopierDevice {
    fn new(context: &WgpuContext) -> Result<Self> {
        let (instance, physical_device) = unsafe {
            let hal_device = context
                .device
                .as_hal::<wgpu::hal::api::Vulkan>()
                .context("GPUI device is not Vulkan")?;
            (
                hal_device.shared_instance().raw_instance().clone(),
                hal_device.raw_physical_device(),
            )
        };

        let extensions = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .context("enumerating Vulkan device extensions for dmabuf copier")?;
        let has_ext = |name: &CStr| {
            extensions
                .iter()
                .any(|ext| ext.extension_name_as_c_str().ok() == Some(name))
        };

        let required = [
            ash::khr::external_memory_fd::NAME,
            ash::ext::external_memory_dma_buf::NAME,
            ash::ext::image_drm_format_modifier::NAME,
            ash::khr::external_semaphore_fd::NAME,
        ];
        for name in required {
            anyhow::ensure!(
                has_ext(name),
                "Vulkan device lacks {} for async dmabuf transfer",
                name.to_string_lossy()
            );
        }

        let has_foreign = has_ext(ash::ext::queue_family_foreign::NAME);
        let mut enabled_extensions: Vec<*const std::ffi::c_char> =
            required.iter().map(|name| name.as_ptr()).collect();
        if has_foreign {
            enabled_extensions.push(ash::ext::queue_family_foreign::NAME.as_ptr());
        }

        // Check SYNC_FILE external semaphore import/export capabilities.
        let sem_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        let mut sem_props = vk::ExternalSemaphoreProperties::default();
        unsafe {
            instance.get_physical_device_external_semaphore_properties(
                physical_device,
                &sem_info,
                &mut sem_props,
            );
        }
        let supports_sync_file_export = sem_props
            .external_semaphore_features
            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE);
        let supports_sync_file_import = sem_props
            .external_semaphore_features
            .contains(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE);

        // Prefer a dedicated TRANSFER-only queue with (1,1,1) image copy granularity so copies run
        // on the GPU's independent DMA copy engine without competing with GPUI's 3D graphics queue.
        let queue_families =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let granularity_ok = |props: &vk::QueueFamilyProperties| {
            let g = props.min_image_transfer_granularity;
            g.width <= 1 && g.height <= 1
        };
        let queue_family = queue_families
            .iter()
            .enumerate()
            .find(|(_, props)| {
                props.queue_count > 0
                    && props.queue_flags.contains(vk::QueueFlags::TRANSFER)
                    && !props.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    && !props.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && granularity_ok(props)
            })
            .or_else(|| {
                queue_families.iter().enumerate().find(|(_, props)| {
                    props.queue_count > 0
                        && props.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                        && granularity_ok(props)
                })
            })
            .map(|(index, _)| index as u32)
            .context("no suitable Vulkan transfer queue family")?;

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&enabled_extensions);
        let device = unsafe { instance.create_device(physical_device, &create_info, None) }
            .context("creating dedicated Vulkan dmabuf copy device")?;
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };

        let external_memory_fd = ash::khr::external_memory_fd::Device::new(&instance, &device);
        let external_semaphore_fd =
            ash::khr::external_semaphore_fd::Device::new(&instance, &device);
        let drm_modifier_ext =
            ash::ext::image_drm_format_modifier::Device::new(&instance, &device);

        let bgra_export_modifiers =
            query_export_modifiers(&instance, physical_device, vk::Format::B8G8R8A8_UNORM);
        let rgba_export_modifiers =
            query_export_modifiers(&instance, physical_device, vk::Format::R8G8B8A8_UNORM);

        Ok(Self {
            device,
            external_memory_fd,
            external_semaphore_fd,
            drm_modifier_ext,
            memory_properties,
            queue: Mutex::new(queue),
            queue_family,
            external_queue_family: if has_foreign {
                vk::QUEUE_FAMILY_FOREIGN_EXT
            } else {
                vk::QUEUE_FAMILY_EXTERNAL
            },
            supports_sync_file_export,
            supports_sync_file_import,
            bgra_export_modifiers,
            rgba_export_modifiers,
            _instance: context.instance.clone(),
        })
    }

    fn find_memory_type(
        &self,
        type_bits: u32,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        for pass in 0..2 {
            for i in 0..self.memory_properties.memory_type_count {
                if (type_bits & (1 << i)) == 0 {
                    continue;
                }
                let flags = self.memory_properties.memory_types[i as usize].property_flags;
                if pass == 0 && !flags.contains(preferred) {
                    continue;
                }
                return Some(i);
            }
        }
        None
    }

    fn export_modifiers(&self, format: wgpu::TextureFormat) -> Result<&[u64]> {
        match format {
            wgpu::TextureFormat::Bgra8Unorm => Ok(&self.bgra_export_modifiers),
            wgpu::TextureFormat::Rgba8Unorm => Ok(&self.rgba_export_modifiers),
            other => bail!("unsupported dmabuf ring format {other:?}"),
        }
    }
}

/// Queries single-plane DRM modifiers that support transfer and sampling for `format`,
/// placing driver-tiled (non-linear) modifiers ahead of linear (`0`) for optimal VRAM layout.
fn query_export_modifiers(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
) -> Vec<u64> {
    let required_features = vk::FormatFeatureFlags::TRANSFER_DST
        | vk::FormatFeatureFlags::TRANSFER_SRC
        | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    let mut mod_list = vk::DrmFormatModifierPropertiesListEXT::default();
    let mut fmt_props = vk::FormatProperties2::default().push_next(&mut mod_list);
    unsafe {
        instance.get_physical_device_format_properties2(physical_device, format, &mut fmt_props);
    }
    let count = mod_list.drm_format_modifier_count as usize;
    if count == 0 {
        return vec![0];
    }
    let mut entries = vec![vk::DrmFormatModifierPropertiesEXT::default(); count];
    let mut mod_list =
        vk::DrmFormatModifierPropertiesListEXT::default().drm_format_modifier_properties(&mut entries);
    let mut fmt_props = vk::FormatProperties2::default().push_next(&mut mod_list);
    unsafe {
        instance.get_physical_device_format_properties2(physical_device, format, &mut fmt_props);
    }
    let mut tiled = Vec::new();
    let mut has_linear = false;
    for entry in entries {
        if entry.drm_format_modifier_plane_count != 1 {
            continue;
        }
        if !entry
            .drm_format_modifier_tiling_features
            .contains(required_features)
        {
            continue;
        }
        if entry.drm_format_modifier == 0 {
            has_linear = true;
        } else {
            tiled.push(entry.drm_format_modifier);
        }
    }
    if has_linear {
        tiled.push(0);
    }
    if tiled.is_empty() {
        tiled.push(0);
    }
    tiled
}

fn vk_format(format: wgpu::TextureFormat) -> Result<vk::Format> {
    match format {
        wgpu::TextureFormat::Bgra8Unorm => Ok(vk::Format::B8G8R8A8_UNORM),
        wgpu::TextureFormat::Rgba8Unorm => Ok(vk::Format::R8G8B8A8_UNORM),
        other => bail!("unsupported dmabuf format {other:?}"),
    }
}

struct CachedSource {
    image: vk::Image,
    memory: vk::DeviceMemory,
}

struct RingSlot {
    image: vk::Image,
    memory: vk::DeviceMemory,
    gpui_texture: WgpuDynamicTexture,
    cmd_buf: vk::CommandBuffer,
    copy_fence: vk::Fence,
    wait_sem: vk::Semaphore,
    signal_sem: vk::Semaphore,
    initialized: bool,
    copy_in_flight: bool,
    gpui_acquired: bool,
    gpui_release_sub: Option<wgpu::SubmissionIndex>,
}

/// Triple-buffered GPU dmabuf transfer ring for one windowless page target.
pub struct DmabufRing {
    context: WgpuContext,
    copier: Arc<CopierDevice>,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    cmd_pool: vk::CommandPool,
    slots: Vec<RingSlot>,
    front: Option<usize>,
    pending: Option<usize>,
    next_slot: usize,
    source_cache: Vec<(DmabufSourceKey, CachedSource)>,
    ephemeral_sources: Vec<CachedSource>,
}

// SAFETY: `DmabufRing` owns its Vulkan command pool and per-slot command buffers exclusively,
// and all `vkQueueSubmit` calls synchronize on `CopierDevice::queue`.
unsafe impl Send for DmabufRing {}

impl WgpuContext {
    /// Creates a triple-buffered dedicated-queue dmabuf transfer ring of `width` x `height`
    /// textures in `format` shared with this GPUI context.
    pub fn create_dmabuf_ring(
        &self,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Result<DmabufRing> {
        anyhow::ensure!(!self.device_lost(), "GPUI device is lost");
        anyhow::ensure!(width > 0 && height > 0, "dmabuf ring size must be positive");
        anyhow::ensure!(
            self.supports_dmabuf_import(),
            "GPUI device does not support dmabuf import"
        );
        let copier = shared_copier(self)?;
        DmabufRing::new(self.clone(), copier, width, height, format)
    }
}

impl DmabufRing {
    fn new(
        context: WgpuContext,
        copier: Arc<CopierDevice>,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> Result<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(copier.queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { copier.device.create_command_pool(&pool_info, None) }
            .context("creating dmabuf copy command pool")?;

        let mut ring = Self {
            context,
            copier,
            width,
            height,
            format,
            cmd_pool,
            slots: Vec::with_capacity(RING_SLOTS),
            front: None,
            pending: None,
            next_slot: 0,
            source_cache: Vec::new(),
            ephemeral_sources: Vec::new(),
        };

        for _ in 0..RING_SLOTS {
            let slot = ring.create_slot()?;
            ring.slots.push(slot);
        }
        Ok(ring)
    }

    fn create_slot(&self) -> Result<RingSlot> {
        let vk_fmt = vk_format(self.format)?;
        let all_modifiers = self.copier.export_modifiers(self.format)?;
        let tiled_only: Vec<u64> = all_modifiers.iter().copied().filter(|&m| m != 0).collect();

        // Try optimal tiled modifiers first so VRAM stays compressed/tiled; fall back to linear.
        let modifier_attempts: [&[u64]; 2] = if tiled_only.is_empty() {
            [all_modifiers, &[]]
        } else {
            [&tiled_only, &[0]]
        };

        let mut created = None;
        let mut last_err = None;
        for modifiers in modifier_attempts {
            if modifiers.is_empty() {
                continue;
            }
            match self.create_export_image(vk_fmt, modifiers) {
                Ok(result) => {
                    created = Some(result);
                    break;
                }
                Err(error) => last_err = Some(error),
            }
        }
        let (image, memory, dmabuf_fd, modifier, stride, offset) = created.ok_or_else(|| {
            last_err.unwrap_or_else(|| anyhow::anyhow!("failed to allocate exportable dmabuf slot"))
        })?;

        let gpui_texture = match (|| -> Result<WgpuDynamicTexture> {
            let import = DmabufImport {
                fd: dmabuf_fd.as_fd(),
                width: self.width,
                height: self.height,
                format: self.format,
                modifier,
                stride,
                offset,
            };
            // SAFETY: `dmabuf_fd` was just exported from `image` with the queried modifier/layout.
            let imported = unsafe { self.context.import_dmabuf(&import) }?;
            self.context.wrap_external_dynamic_texture(imported)
        })() {
            Ok(texture) => texture,
            Err(error) => {
                unsafe {
                    self.copier.device.destroy_image(image, None);
                    self.copier.device.free_memory(memory, None);
                }
                return Err(error);
            }
        };

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buf = unsafe { self.copier.device.allocate_command_buffers(&alloc_info) }
            .context("allocating dmabuf copy command buffer")?[0];

        let fence_info = vk::FenceCreateInfo::default();
        let copy_fence = unsafe { self.copier.device.create_fence(&fence_info, None) }
            .context("creating dmabuf copy fence")?;

        let wait_sem = unsafe {
            self.copier
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .context("creating dmabuf wait semaphore")?;

        let mut export_sem_info = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        let mut sig_info = vk::SemaphoreCreateInfo::default();
        if self.copier.supports_sync_file_export {
            sig_info = sig_info.push_next(&mut export_sem_info);
        }
        let signal_sem = unsafe { self.copier.device.create_semaphore(&sig_info, None) }
            .context("creating dmabuf signal semaphore")?;

        Ok(RingSlot {
            image,
            memory,
            gpui_texture,
            cmd_buf,
            copy_fence,
            wait_sem,
            signal_sem,
            initialized: false,
            copy_in_flight: false,
            gpui_acquired: false,
            gpui_release_sub: None,
        })
    }

    fn create_export_image(
        &self,
        vk_fmt: vk::Format,
        modifiers: &[u64],
    ) -> Result<(vk::Image, vk::DeviceMemory, OwnedFd, u64, u32, u64)> {
        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut mod_list_info =
            vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(modifiers);
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_fmt)
            .extent(vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(
                vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::SAMPLED,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info)
            .push_next(&mut mod_list_info);

        let image = unsafe { self.copier.device.create_image(&img_info, None) }
            .context("creating exportable dmabuf image")?;

        let mem_req = unsafe { self.copier.device.get_image_memory_requirements(image) };
        let Some(mem_type) = self
            .copier
            .find_memory_type(mem_req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        else {
            unsafe { self.copier.device.destroy_image(image, None) };
            bail!("no compatible VRAM memory type for exportable dmabuf image");
        };

        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated_alloc = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_req.size)
            .memory_type_index(mem_type)
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated_alloc);

        let memory = match unsafe { self.copier.device.allocate_memory(&alloc_info, None) } {
            Ok(memory) => memory,
            Err(error) => {
                unsafe { self.copier.device.destroy_image(image, None) };
                return Err(anyhow::anyhow!("allocating exportable dmabuf memory: {error}"));
            }
        };

        if let Err(error) = unsafe { self.copier.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.copier.device.destroy_image(image, None);
                self.copier.device.free_memory(memory, None);
            }
            return Err(anyhow::anyhow!("binding exportable dmabuf memory: {error}"));
        }

        let mut mod_props = vk::ImageDrmFormatModifierPropertiesEXT::default();
        if let Err(error) = unsafe {
            self.copier
                .drm_modifier_ext
                .get_image_drm_format_modifier_properties(image, &mut mod_props)
        } {
            unsafe {
                self.copier.device.destroy_image(image, None);
                self.copier.device.free_memory(memory, None);
            }
            return Err(anyhow::anyhow!("querying exported dmabuf modifier: {error}"));
        }

        let layout = unsafe {
            self.copier.device.get_image_subresource_layout(
                image,
                vk::ImageSubresource {
                    aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT,
                    mip_level: 0,
                    array_layer: 0,
                },
            )
        };

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let raw_fd = match unsafe { self.copier.external_memory_fd.get_memory_fd(&fd_info) } {
            Ok(fd) => fd,
            Err(error) => {
                unsafe {
                    self.copier.device.destroy_image(image, None);
                    self.copier.device.free_memory(memory, None);
                }
                return Err(anyhow::anyhow!("exporting dmabuf fd: {error}"));
            }
        };
        // SAFETY: `get_memory_fd` returned a newly owned file descriptor.
        let dmabuf_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        Ok((
            image,
            memory,
            dmabuf_fd,
            mod_props.drm_format_modifier,
            layout.row_pitch as u32,
            layout.offset,
        ))
    }

    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn supports_sync_file_export(&self) -> bool {
        self.copier.supports_sync_file_export
    }

    pub fn supports_sync_file_import(&self) -> bool {
        self.copier.supports_sync_file_import
    }

    pub fn clear_source_cache(&mut self) {
        self.wait_all_copies();
        for (_, src) in self.source_cache.drain(..) {
            unsafe {
                self.copier.device.destroy_image(src.image, None);
                self.copier.device.free_memory(src.memory, None);
            }
        }
        for src in self.ephemeral_sources.drain(..) {
            unsafe {
                self.copier.device.destroy_image(src.image, None);
                self.copier.device.free_memory(src.memory, None);
            }
        }
    }

    fn wait_all_copies(&mut self) {
        for slot in &mut self.slots {
            if slot.copy_in_flight {
                let _ = unsafe {
                    self.copier
                        .device
                        .wait_for_fences(&[slot.copy_fence], true, FENCE_WAIT_NS)
                };
                slot.copy_in_flight = false;
            }
        }
    }

    fn import_source(&self, import: &DmabufImport<'_>) -> Result<CachedSource> {
        let vk_fmt = vk_format(import.format)?;
        let mut ext_img_info = vk::ExternalMemoryImageCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let plane_layout = vk::SubresourceLayout {
            offset: import.offset,
            row_pitch: import.stride as u64,
            size: 0,
            array_pitch: 0,
            depth_pitch: 0,
        };
        let mut mod_info = vk::ImageDrmFormatModifierExplicitCreateInfoEXT::default()
            .drm_format_modifier(import.modifier)
            .plane_layouts(std::slice::from_ref(&plane_layout));
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk_fmt)
            .extent(vk::Extent3D {
                width: import.width,
                height: import.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut ext_img_info)
            .push_next(&mut mod_info);

        let image = unsafe { self.copier.device.create_image(&img_info, None) }
            .context("creating Vulkan image for incoming dmabuf")?;

        let dup_fd = match import.fd.try_clone_to_owned() {
            Ok(fd) => fd,
            Err(error) => {
                unsafe { self.copier.device.destroy_image(image, None) };
                return Err(error).context("duplicating incoming dmabuf fd");
            }
        };
        let raw_fd = dup_fd.into_raw_fd();

        let mem_req = unsafe { self.copier.device.get_image_memory_requirements(image) };
        let mut fd_props = vk::MemoryFdPropertiesKHR::default();
        if let Err(error) = unsafe {
            self.copier
                .external_memory_fd
                .get_memory_fd_properties(
                    vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                    raw_fd,
                    &mut fd_props,
                )
        } {
            unsafe {
                drop(OwnedFd::from_raw_fd(raw_fd));
                self.copier.device.destroy_image(image, None);
            }
            return Err(anyhow::anyhow!("querying dmabuf memory fd properties: {error}"));
        }

        let Some(mem_type) = self.copier.find_memory_type(
            mem_req.memory_type_bits & fd_props.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
        ) else {
            unsafe {
                drop(OwnedFd::from_raw_fd(raw_fd));
                self.copier.device.destroy_image(image, None);
            }
            bail!("no compatible Vulkan memory type for incoming dmabuf");
        };

        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let mut import_mem = vk::ImportMemoryFdInfoKHR::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT)
            .fd(raw_fd);
        let alloc_info = vk::MemoryAllocateInfo::default()
            .allocation_size(mem_req.size)
            .memory_type_index(mem_type)
            .push_next(&mut import_mem)
            .push_next(&mut dedicated);

        let memory = match unsafe { self.copier.device.allocate_memory(&alloc_info, None) } {
            Ok(memory) => memory,
            Err(error) => {
                // On allocate_memory failure Vulkan did not consume `raw_fd`.
                unsafe {
                    drop(OwnedFd::from_raw_fd(raw_fd));
                    self.copier.device.destroy_image(image, None);
                }
                return Err(anyhow::anyhow!("importing dmabuf memory: {error}"));
            }
        };

        if let Err(error) = unsafe { self.copier.device.bind_image_memory(image, memory, 0) } {
            unsafe {
                self.copier.device.destroy_image(image, None);
                self.copier.device.free_memory(memory, None);
            }
            return Err(anyhow::anyhow!("binding imported dmabuf memory: {error}"));
        }

        Ok(CachedSource { image, memory })
    }

    /// Submits an asynchronous GPU-to-GPU copy of `import` into the next free ring slot on the
    /// dedicated transfer queue. Returns `(source_cache_hit, optional_signal_sync_file_fd)`.
    ///
    /// # Safety
    ///
    /// `import` must describe a valid dmabuf readable on this GPU, and if `wait_sync_fd` is
    /// `None`, the producer's writes must already be complete.
    pub unsafe fn copy_from_dmabuf(
        &mut self,
        cache_key: Option<DmabufSourceKey>,
        import: &DmabufImport<'_>,
        wait_sync_fd: Option<OwnedFd>,
    ) -> Result<(bool, Option<OwnedFd>)> {
        anyhow::ensure!(!self.context.device_lost(), "GPUI device is lost");
        anyhow::ensure!(
            import.format == self.format,
            "incoming dmabuf format {:?} differs from ring format {:?}",
            import.format,
            self.format
        );

        let (cache_hit, src_image) = if let Some(key) = cache_key {
            if let Some(pos) = self.source_cache.iter().position(|(k, _)| *k == key) {
                let entry = self.source_cache.remove(pos);
                let image = entry.1.image;
                self.source_cache.push(entry);
                (true, image)
            } else {
                let imported = self.import_source(import)?;
                let image = imported.image;
                if self.source_cache.len() >= MAX_CACHED_SOURCES {
                    self.wait_all_copies();
                    let (_, evicted) = self.source_cache.remove(0);
                    unsafe {
                        self.copier.device.destroy_image(evicted.image, None);
                        self.copier.device.free_memory(evicted.memory, None);
                    }
                }
                self.source_cache.push((key, imported));
                (false, image)
            }
        } else {
            let imported = self.import_source(import)?;
            let image = imported.image;
            self.ephemeral_sources.push(imported);
            (false, image)
        };

        // Pick a slot GPUI is not currently sampling, preferring one that is not pending either.
        let dst_idx = (0..self.slots.len())
            .map(|offset| (self.next_slot + offset) % self.slots.len())
            .find(|&idx| Some(idx) != self.front && Some(idx) != self.pending)
            .or_else(|| {
                (0..self.slots.len())
                    .map(|offset| (self.next_slot + offset) % self.slots.len())
                    .find(|&idx| Some(idx) != self.front)
            })
            .unwrap_or(0);
        self.next_slot = (dst_idx + 1) % self.slots.len();

        let slot = &mut self.slots[dst_idx];
        if slot.copy_in_flight {
            unsafe {
                self.copier
                    .device
                    .wait_for_fences(&[slot.copy_fence], true, FENCE_WAIT_NS)
            }
            .map_err(|error| anyhow::anyhow!("waiting for previous ring slot copy: {error}"))?;
            slot.copy_in_flight = false;
        }
        if let Some(release_sub) = slot.gpui_release_sub.take() {
            self.context
                .device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(release_sub),
                    timeout: Some(std::time::Duration::from_millis(500)),
                })
                .map_err(|error| anyhow::anyhow!("waiting for GPUI texture release: {error}"))?;
        }

        unsafe { self.copier.device.reset_fences(&[slot.copy_fence]) }
            .map_err(|error| anyhow::anyhow!("resetting copy fence: {error}"))?;
        unsafe {
            self.copier
                .device
                .reset_command_buffer(slot.cmd_buf, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|error| anyhow::anyhow!("resetting copy command buffer: {error}"))?;

        let mut wait_sems = [vk::Semaphore::null(); 1];
        let mut wait_stages = [vk::PipelineStageFlags::TRANSFER; 1];
        let mut wait_count = 0usize;
        if let Some(fd) = wait_sync_fd
            && self.copier.supports_sync_file_import
        {
            let raw_fd = fd.into_raw_fd();
            let import_sem = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(slot.wait_sem)
                .flags(vk::SemaphoreImportFlags::TEMPORARY)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                .fd(raw_fd);
            match unsafe {
                self.copier
                    .external_semaphore_fd
                    .import_semaphore_fd(&import_sem)
            } {
                Ok(()) => {
                    wait_sems[0] = slot.wait_sem;
                    wait_stages[0] = vk::PipelineStageFlags::TRANSFER;
                    wait_count = 1;
                }
                Err(_) => {
                    unsafe { drop(OwnedFd::from_raw_fd(raw_fd)) };
                }
            }
        }

        let copy_w = import.width.min(self.width);
        let copy_h = import.height.min(self.height);
        let subresource_range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let subresource_layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.copier
                .device
                .begin_command_buffer(slot.cmd_buf, &begin_info)
        }
        .map_err(|error| anyhow::anyhow!("beginning dmabuf copy command buffer: {error}"))?;

        let dst_pre_barrier = if slot.initialized {
            vk::ImageMemoryBarrier::default()
                .image(slot.image)
                .subresource_range(subresource_range)
                .src_queue_family_index(self.copier.external_queue_family)
                .dst_queue_family_index(self.copier.queue_family)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        } else {
            vk::ImageMemoryBarrier::default()
                .image(slot.image)
                .subresource_range(subresource_range)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        };
        let pre_barriers = [
            vk::ImageMemoryBarrier::default()
                .image(src_image)
                .subresource_range(subresource_range)
                .src_queue_family_index(self.copier.external_queue_family)
                .dst_queue_family_index(self.copier.queue_family)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::empty())
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
            dst_pre_barrier,
        ];
        unsafe {
            self.copier.device.cmd_pipeline_barrier(
                slot.cmd_buf,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pre_barriers,
            );
        }

        let region = vk::ImageCopy {
            src_subresource: subresource_layers,
            src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            dst_subresource: subresource_layers,
            dst_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
            extent: vk::Extent3D {
                width: copy_w,
                height: copy_h,
                depth: 1,
            },
        };
        unsafe {
            self.copier.device.cmd_copy_image(
                slot.cmd_buf,
                src_image,
                vk::ImageLayout::GENERAL,
                slot.image,
                vk::ImageLayout::GENERAL,
                std::slice::from_ref(&region),
            );
        }

        let post_barriers = [
            vk::ImageMemoryBarrier::default()
                .image(src_image)
                .subresource_range(subresource_range)
                .src_queue_family_index(self.copier.queue_family)
                .dst_queue_family_index(self.copier.external_queue_family)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_READ)
                .dst_access_mask(vk::AccessFlags::empty()),
            vk::ImageMemoryBarrier::default()
                .image(slot.image)
                .subresource_range(subresource_range)
                .src_queue_family_index(self.copier.queue_family)
                .dst_queue_family_index(self.copier.external_queue_family)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::empty()),
        ];
        unsafe {
            self.copier.device.cmd_pipeline_barrier(
                slot.cmd_buf,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &post_barriers,
            );
            self.copier.device.end_command_buffer(slot.cmd_buf)
        }
        .map_err(|error| anyhow::anyhow!("ending dmabuf copy command buffer: {error}"))?;

        let cmd_bufs = [slot.cmd_buf];
        let sig_sems = [slot.signal_sem];
        let mut submit_info = vk::SubmitInfo::default().command_buffers(&cmd_bufs);
        if wait_count > 0 {
            submit_info = submit_info
                .wait_semaphores(&wait_sems[..wait_count])
                .wait_dst_stage_mask(&wait_stages[..wait_count]);
        }
        if self.copier.supports_sync_file_export {
            submit_info = submit_info.signal_semaphores(&sig_sems);
        }

        {
            let queue = self.copier.queue.lock();
            unsafe {
                self.copier
                    .device
                    .queue_submit(*queue, &[submit_info], slot.copy_fence)
            }
            .map_err(|error| anyhow::anyhow!("submitting dmabuf copy: {error}"))?;
        }

        slot.initialized = true;
        slot.copy_in_flight = true;
        self.pending = Some(dst_idx);

        let signal_fd = if self.copier.supports_sync_file_export {
            let get_fd = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(slot.signal_sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            match unsafe {
                self.copier
                    .external_semaphore_fd
                    .get_semaphore_fd(&get_fd)
            } {
                Ok(fd) if fd >= 0 => Some(unsafe { OwnedFd::from_raw_fd(fd) }),
                _ => None,
            }
        } else {
            None
        };

        // Clean up any ephemeral (uncached) source after waiting for its copy.
        if cache_key.is_none() {
            self.wait_pending_copy()?;
            for src in self.ephemeral_sources.drain(..) {
                unsafe {
                    self.copier.device.destroy_image(src.image, None);
                    self.copier.device.free_memory(src.memory, None);
                }
            }
        }

        Ok((cache_hit, signal_fd))
    }

    /// Blocks until the latest pending DMA copy has completed on the GPU.
    pub fn wait_pending_copy(&mut self) -> Result<()> {
        let Some(idx) = self.pending else {
            return Ok(());
        };
        let slot = &mut self.slots[idx];
        if slot.copy_in_flight {
            unsafe {
                self.copier
                    .device
                    .wait_for_fences(&[slot.copy_fence], true, FENCE_WAIT_NS)
            }
            .map_err(|error| anyhow::anyhow!("waiting for dmabuf copy fence: {error}"))?;
            slot.copy_in_flight = false;
        }
        Ok(())
    }

    /// Promotes any pending slot to `front` (waiting for its DMA copy if still in flight,
    /// acquiring it on GPUI's Vulkan queue, and releasing the previous front slot).
    fn promote_pending(&mut self) -> Result<bool> {
        let Some(new_front) = self.pending.take() else {
            return Ok(false);
        };
        let slot = &mut self.slots[new_front];
        if slot.copy_in_flight {
            unsafe {
                self.copier
                    .device
                    .wait_for_fences(&[slot.copy_fence], true, FENCE_WAIT_NS)
            }
            .map_err(|error| anyhow::anyhow!("waiting for dmabuf copy before paint: {error}"))?;
            slot.copy_in_flight = false;
        }

        let old_front = self.front.filter(|&old| old != new_front);
        let release_tex = old_front
            .filter(|&old| self.slots[old].gpui_acquired)
            .and_then(|old| {
                self.context
                    .fast_dynamic_textures
                    .texture(self.slots[old].gpui_texture.texture.id())
            });
        let acquire_tex = self
            .context
            .fast_dynamic_textures
            .texture(self.slots[new_front].gpui_texture.texture.id())
            .context("ring dynamic texture was removed")?;

        let sub = acquire_and_release_external_textures(
            &self.context,
            &acquire_tex,
            release_tex.as_ref(),
        )?;
        if let Some(old) = old_front
            && release_tex.is_some()
        {
            self.slots[old].gpui_acquired = false;
            self.slots[old].gpui_release_sub = sub;
        }
        self.slots[new_front].gpui_acquired = true;
        self.front = Some(new_front);
        Ok(true)
    }

    /// Draws the latest frame into `window`.
    pub fn paint(
        &mut self,
        window: &mut Window,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
    ) -> Result<bool> {
        let swapped = self.promote_pending()?;
        let Some(front) = self.front else {
            return Ok(false);
        };
        let texture = &self.slots[front].gpui_texture;
        if swapped {
            texture.refresh(window)?;
        }
        texture.paint_with_corners(window, bounds, corner_radii)?;
        Ok(true)
    }

    /// Reads the latest frame back to CPU memory (diagnostics, startup visibility check, and page
    /// screenshots).
    pub fn read_back(&mut self) -> Result<Vec<u8>> {
        let _ = self.promote_pending()?;
        let Some(front) = self.front else {
            bail!("no frame in dmabuf ring to read back");
        };
        self.slots[front].gpui_texture.read_back()
    }
}

struct RetiredSlot {
    image: vk::Image,
    memory: vk::DeviceMemory,
    wgpu_texture: Option<(wgpu::Texture, wgpu::TextureView)>,
    copy_fence: vk::Fence,
    wait_sem: vk::Semaphore,
    signal_sem: vk::Semaphore,
    copy_in_flight: bool,
    gpui_acquired: bool,
    gpui_release_sub: Option<wgpu::SubmissionIndex>,
}

struct RetiredRing {
    /// Declared before `context` so `CopierDevice` drops before `WgpuContext` if this is the last
    /// reference; `CopierDevice` also keeps `wgpu::Instance` alive until after `vkDestroyDevice`.
    copier: Arc<CopierDevice>,
    context: WgpuContext,
    cmd_pool: vk::CommandPool,
    slots: Vec<RetiredSlot>,
    sources: Vec<CachedSource>,
}

// SAFETY: `RetiredRing` exclusively owns its Vulkan command pool, fences, semaphores, images,
// and device memory; GPUI's `DynamicTexture` handles were already detached synchronously on the
// dropping thread, and `CopierDevice` + `WgpuContext` + `wgpu::Texture` are `Send`.
unsafe impl Send for RetiredRing {}

impl RetiredRing {
    fn teardown(mut self) {
        for slot in &mut self.slots {
            if slot.copy_in_flight {
                let _ = unsafe {
                    self.copier
                        .device
                        .wait_for_fences(&[slot.copy_fence], true, FENCE_WAIT_NS)
                };
                slot.copy_in_flight = false;
            }
        }
        let mut any_gpui_acquired = false;
        for slot in &mut self.slots {
            if slot.gpui_acquired {
                any_gpui_acquired = true;
            }
            if let Some(release_sub) = slot.gpui_release_sub.take() {
                let _ = self.context.device.poll(wgpu::PollType::Wait {
                    submission_index: Some(release_sub),
                    timeout: Some(Duration::from_millis(200)),
                });
            }
        }
        if any_gpui_acquired {
            let _ = self.context.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(Duration::from_millis(200)),
            });
        }
        for src in self.sources.drain(..) {
            unsafe {
                self.copier.device.destroy_image(src.image, None);
                self.copier.device.free_memory(src.memory, None);
            }
        }
        for slot in self.slots.drain(..) {
            // Release GPUI's imported wgpu::Texture/TextureView before destroying the exporting
            // Vulkan image and memory on the copier device.
            drop(slot.wgpu_texture);
            unsafe {
                self.copier.device.destroy_fence(slot.copy_fence, None);
                self.copier.device.destroy_semaphore(slot.wait_sem, None);
                self.copier.device.destroy_semaphore(slot.signal_sem, None);
                self.copier.device.destroy_image(slot.image, None);
                self.copier.device.free_memory(slot.memory, None);
            }
        }
        unsafe {
            self.copier.device.destroy_command_pool(self.cmd_pool, None);
        }
    }
}

struct TeardownState {
    queue: VecDeque<RetiredRing>,
    shutting_down: bool,
    worker_exited: bool,
}

struct TeardownWorker {
    state: Arc<(Mutex<TeardownState>, Condvar)>,
}

impl TeardownWorker {
    fn spawn() -> Option<Self> {
        let state = Arc::new((
            Mutex::new(TeardownState {
                queue: VecDeque::new(),
                shutting_down: false,
                worker_exited: false,
            }),
            Condvar::new(),
        ));
        let worker_state = Arc::clone(&state);
        std::thread::Builder::new()
            .name("gpui-dmabuf-teardown".into())
            .spawn(move || {
                let (lock, cvar) = &*worker_state;
                loop {
                    let job = {
                        let mut guard = lock.lock();
                        loop {
                            if let Some(job) = guard.queue.pop_front() {
                                break Some(job);
                            }
                            if guard.shutting_down {
                                guard.worker_exited = true;
                                cvar.notify_all();
                                break None;
                            }
                            cvar.wait(&mut guard);
                        }
                    };
                    let Some(job) = job else {
                        break;
                    };
                    job.teardown();
                }
            })
            .ok()?;
        Some(Self { state })
    }
}

static TEARDOWN_SHUTTING_DOWN: AtomicBool = AtomicBool::new(false);
static TEARDOWN_WORKER: OnceLock<Option<TeardownWorker>> = OnceLock::new();

fn enqueue_ring_teardown(retired: RetiredRing) {
    if TEARDOWN_SHUTTING_DOWN.load(Ordering::Acquire) {
        retired.teardown();
        return;
    }
    let Some(worker) = TEARDOWN_WORKER.get_or_init(TeardownWorker::spawn).as_ref() else {
        retired.teardown();
        return;
    };
    let (lock, cvar) = &*worker.state;
    let inline = {
        let mut guard = lock.lock();
        if TEARDOWN_SHUTTING_DOWN.load(Ordering::Acquire) {
            guard.shutting_down = true;
            cvar.notify_all();
            Some(retired)
        } else if guard.shutting_down || guard.queue.len() >= MAX_PENDING_TEARDOWNS {
            Some(retired)
        } else {
            guard.queue.push_back(retired);
            cvar.notify_one();
            None
        }
    };
    if let Some(retired) = inline {
        retired.teardown();
    }
}

/// Drains all pending off-thread `DmabufRing` Vulkan teardowns and stops the teardown worker
/// thread before process exit so background `vkWaitForFences` / `vkDestroy*` calls never race
/// with Vulkan ICD / driver teardown. Subsequent drops tear down inline.
pub fn shutdown_dmabuf_teardown() {
    TEARDOWN_SHUTTING_DOWN.store(true, Ordering::Release);
    let mut worker_finished = true;
    if let Some(Some(worker)) = TEARDOWN_WORKER.get() {
        let (lock, cvar) = &*worker.state;
        let deadline = Instant::now() + SHUTDOWN_DRAIN_TIMEOUT;
        let mut guard = lock.lock();
        guard.shutting_down = true;
        cvar.notify_all();
        while !guard.worker_exited {
            if cvar.wait_until(&mut guard, deadline).timed_out() {
                worker_finished = false;
                break;
            }
        }
    }
    if worker_finished {
        let copier = SHARED_COPIER.lock().take();
        drop(copier);
    }
}

impl Drop for DmabufRing {
    fn drop(&mut self) {
        if self.slots.is_empty()
            && self.source_cache.is_empty()
            && self.ephemeral_sources.is_empty()
        {
            unsafe {
                self.copier.device.destroy_command_pool(self.cmd_pool, None);
            }
            return;
        }
        // Detach GPUI sprite/dynamic-texture handles synchronously on the dropping thread so GPUI
        // never samples a retired slot, then offload the blocking Vulkan fence waits, wgpu device
        // polls, and `vkDestroy*` calls to the bounded background teardown worker.
        let slots = self
            .slots
            .drain(..)
            .map(|slot| RetiredSlot {
                image: slot.image,
                memory: slot.memory,
                wgpu_texture: slot.gpui_texture.detach(),
                copy_fence: slot.copy_fence,
                wait_sem: slot.wait_sem,
                signal_sem: slot.signal_sem,
                copy_in_flight: slot.copy_in_flight,
                gpui_acquired: slot.gpui_acquired,
                gpui_release_sub: slot.gpui_release_sub,
            })
            .collect();
        let mut sources =
            Vec::with_capacity(self.source_cache.len() + self.ephemeral_sources.len());
        sources.extend(self.source_cache.drain(..).map(|(_, src)| src));
        sources.extend(self.ephemeral_sources.drain(..));
        enqueue_ring_teardown(RetiredRing {
            copier: Arc::clone(&self.copier),
            context: self.context.clone(),
            cmd_pool: self.cmd_pool,
            slots,
            sources,
        });
    }
}
