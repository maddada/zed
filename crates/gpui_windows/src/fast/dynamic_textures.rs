//! Dynamic textures for the Direct3D 11 renderer.
//!
//! Each texture is its own `ID3D11Texture2D` outside the sprite atlas, found by
//! [`DirectXAtlas::get_texture_view`](crate::DirectXAtlas) before it consults
//! the atlas, so every draw path (frames, layer tiles, rounded clips) samples it
//! like any polychrome sprite.
//!
//! Two kinds live here. CPU uploads arrive through
//! [`gpui::DynamicTexturePlatform`] and go into the texture with
//! `UpdateSubresource` on the immediate context, which the driver orders
//! against frames already submitted. GPU-written textures are owned by a
//! [`DirectXDynamicTexture`], which a producer fills on the GPU, for example
//! from another process's shared texture
//! ([`DirectXDynamicTexture::copy_from_shared_handle`]).
//!
//! Every renderer in the process draws with the same device. A texture belongs
//! to the device that was current when it was made: after device recovery its
//! lookups fail (the sprite is skipped) until its owner makes it again.

use std::{
    collections::HashMap,
    ffi::c_void,
    sync::{Arc, LazyLock},
};

use anyhow::{Context as _, Result};
use gpui::{
    Bounds, Corners, DevicePixels, DynamicTexture, DynamicTextureId, DynamicTexturePlatform,
    Pixels, Size, Window, set_dynamic_texture_platform,
};
use parking_lot::Mutex;
use windows::{
    Win32::{
        Foundation::HANDLE,
        Graphics::{
            Direct3D11::*,
            Dxgi::{
                Common::*, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_SOFTWARE, IDXGIAdapter1,
                IDXGIDevice,
            },
        },
    },
    core::Interface,
};

/// Direct3D 11's largest 2D texture side.
const MAX_TEXTURE_SIDE: i32 = 16384;

struct Entry {
    device: usize,
    format: DXGI_FORMAT,
    texture: ID3D11Texture2D,
    view: [Option<ID3D11ShaderResourceView>; 1],
}

#[derive(Default)]
struct Store {
    device: Option<(ID3D11Device, ID3D11DeviceContext)>,
    textures: HashMap<DynamicTextureId, Entry>,
}

impl Store {
    fn device_key(&self) -> Option<usize> {
        self.device.as_ref().map(|(device, _)| device_key(device))
    }

    fn current(&self) -> Result<(&ID3D11Device, &ID3D11DeviceContext)> {
        self.device
            .as_ref()
            .map(|(device, context)| (device, context))
            .context("GPUI has no Direct3D 11 device yet")
    }

    /// The entry for `id`, if it was made on the current device.
    fn current_entry(&self, id: DynamicTextureId) -> Option<&Entry> {
        let key = self.device_key()?;
        self.textures.get(&id).filter(|entry| entry.device == key)
    }
}

static STORE: LazyLock<Mutex<Store>> = LazyLock::new(Default::default);

fn device_key(device: &ID3D11Device) -> usize {
    device.as_raw() as usize
}

/// Makes `device` the one dynamic textures are made on and looked up for, and
/// installs the CPU upload backend the first time. Called whenever a renderer
/// gets its devices, at creation and after device recovery.
pub(crate) fn set_device(device: &ID3D11Device, context: &ID3D11DeviceContext) {
    let mut store = STORE.lock();
    let key = device_key(device);
    if store.device_key() != Some(key) {
        // The old device's textures are gone with it; their owners make them again.
        store.textures.retain(|_, entry| entry.device == key);
        store.device = Some((device.clone(), context.clone()));
    }
    drop(store);
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| set_dynamic_texture_platform(Arc::new(CpuUploads)));
}

/// The view a dynamic texture's sprites sample, when `id` is a live texture of
/// the current device.
pub(crate) fn view(id: DynamicTextureId) -> Option<[Option<ID3D11ShaderResourceView>; 1]> {
    STORE
        .lock()
        .current_entry(id)
        .map(|entry| entry.view.clone())
}

fn create_texture(
    device: &ID3D11Device,
    size: Size<DevicePixels>,
    format: DXGI_FORMAT,
    initial: Option<&[u8]>,
) -> Result<(ID3D11Texture2D, [Option<ID3D11ShaderResourceView>; 1])> {
    anyhow::ensure!(
        size.width.0 > 0
            && size.height.0 > 0
            && size.width.0 <= MAX_TEXTURE_SIDE
            && size.height.0 <= MAX_TEXTURE_SIDE,
        "dynamic texture size must be positive and at most {MAX_TEXTURE_SIDE} pixels"
    );
    let desc = D3D11_TEXTURE2D_DESC {
        Width: size.width.0 as u32,
        Height: size.height.0 as u32,
        MipLevels: 1,
        ArraySize: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let data = initial.map(|bytes| D3D11_SUBRESOURCE_DATA {
        pSysMem: bytes.as_ptr().cast(),
        SysMemPitch: size.width.0 as u32 * 4,
        SysMemSlicePitch: 0,
    });
    let mut texture = None;
    unsafe {
        device.CreateTexture2D(
            &desc,
            data.as_ref().map(|data| data as *const _),
            Some(&mut texture),
        )?
    };
    let texture = texture.context("creating a dynamic texture")?;
    let mut view = None;
    unsafe { device.CreateShaderResourceView(&texture, None, Some(&mut view))? };
    Ok((texture, [view]))
}

/// GPUI's [`DynamicTexturePlatform`]: CPU uploads into textures of the current device.
struct CpuUploads;

impl DynamicTexturePlatform for CpuUploads {
    fn create_texture(
        &self,
        id: DynamicTextureId,
        size: Size<DevicePixels>,
        bytes: &[u8],
    ) -> Result<()> {
        let mut store = STORE.lock();
        let (device, _) = store.current()?;
        let device = device.clone();
        let (texture, view) =
            create_texture(&device, size, DXGI_FORMAT_B8G8R8A8_UNORM, Some(bytes))?;
        store.textures.insert(
            id,
            Entry {
                device: device_key(&device),
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                texture,
                view,
            },
        );
        Ok(())
    }

    fn update_texture(
        &self,
        id: DynamicTextureId,
        bounds: Bounds<DevicePixels>,
        bytes: &[u8],
    ) -> Result<()> {
        let store = STORE.lock();
        let (_, context) = store.current()?;
        // A texture of a lost device fails here, so its owner makes a new one.
        let entry = store
            .current_entry(id)
            .context("the dynamic texture belongs to another device")?;
        unsafe {
            context.UpdateSubresource(
                &entry.texture,
                0,
                Some(&D3D11_BOX {
                    left: bounds.left().0 as u32,
                    top: bounds.top().0 as u32,
                    front: 0,
                    right: bounds.right().0 as u32,
                    bottom: bounds.bottom().0 as u32,
                    back: 1,
                }),
                bytes.as_ptr().cast(),
                bounds.size.width.0 as u32 * 4,
                0,
            );
        }
        Ok(())
    }

    fn remove_texture(&self, id: DynamicTextureId) {
        STORE.lock().textures.remove(&id);
    }
}

fn current_adapter_desc(device: &ID3D11Device) -> Result<DXGI_ADAPTER_DESC1> {
    unsafe {
        device
            .cast::<IDXGIDevice>()?
            .GetAdapter()?
            .cast::<IDXGIAdapter1>()?
            .GetDesc1()
            .context("reading GPUI's adapter")
    }
}

/// The DXGI adapter LUID (`HighPart`, `LowPart`) of GPUI's current Direct3D 11
/// device, for pinning another process's GPU (such as Chromium's
/// `--use-adapter-luid`) to the same adapter. `None` until a window made
/// GPUI's device.
pub fn adapter_luid() -> Option<(i32, u32)> {
    let device = STORE.lock().device.as_ref()?.0.clone();
    let desc = current_adapter_desc(&device).ok()?;
    Some((desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart))
}

/// Whether GPUI's current Direct3D 11 device runs on a software DXGI adapter
/// (`DXGI_ADAPTER_FLAG_SOFTWARE`, e.g. WARP / Microsoft Basic Render Driver).
/// `None` until a window made GPUI's device.
pub fn is_software_adapter() -> Option<bool> {
    let device = STORE.lock().device.as_ref()?.0.clone();
    let desc = current_adapter_desc(&device).ok()?;
    Some((desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0)
}

/// Whether textures another process shares by NT handle can be opened on
/// GPUI's device: it supports `ID3D11Device1` on a hardware DXGI adapter.
/// Callers sharing textures from another process (such as Chromium) must pin
/// that process to [`adapter_luid`] so both sides use the same GPU on
/// dual-GPU systems. `None` until a window made GPUI's device.
pub fn shared_textures_supported() -> Option<Result<()>> {
    let device = STORE.lock().device.as_ref()?.0.clone();
    Some(check_shared_textures(&device))
}

fn check_shared_textures(device: &ID3D11Device) -> Result<()> {
    device
        .cast::<ID3D11Device1>()
        .context("GPUI's Direct3D 11 device has no ID3D11Device1")?;
    let desc = current_adapter_desc(device)?;
    anyhow::ensure!(
        (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) == 0,
        "GPUI draws on software adapter {}",
        adapter_name(&desc.Description)
    );
    Ok(())
}

fn adapter_name(description: &[u16]) -> String {
    String::from_utf16_lossy(description)
        .trim_matches(char::from(0))
        .to_string()
}

/// A dynamic texture written on the GPU by its owner and sampled by GPUI's
/// sprite pipeline without an upload.
///
/// Make it on the main thread once a window exists. After device recovery
/// [`Self::is_current`] turns false: drop it and make a new one.
pub struct DirectXDynamicTexture {
    texture: DynamicTexture,
    size: Size<DevicePixels>,
    device: usize,
}

impl DirectXDynamicTexture {
    /// Allocates a BGRA texture of `size` on GPUI's current device.
    pub fn new(size: Size<DevicePixels>) -> Result<Self> {
        let mut store = STORE.lock();
        let (device, _) = store.current()?;
        let device = device.clone();
        let (texture, view) = create_texture(&device, size, DXGI_FORMAT_B8G8R8A8_UNORM, None)?;
        let handle = DynamicTexture::new_gpu(size)?;
        store.textures.insert(
            handle.id(),
            Entry {
                device: device_key(&device),
                format: DXGI_FORMAT_B8G8R8A8_UNORM,
                texture,
                view,
            },
        );
        Ok(Self {
            texture: handle,
            size,
            device: device_key(&device),
        })
    }

    /// Takes over a BGRA texture of `size` that was made on `device`.
    pub(crate) fn adopt(
        device: &ID3D11Device,
        size: Size<DevicePixels>,
        texture: ID3D11Texture2D,
        view: Option<ID3D11ShaderResourceView>,
    ) -> Result<Self> {
        let handle = DynamicTexture::new_gpu(size)?;
        let entry = Entry {
            device: device_key(device),
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            texture,
            view: [view],
        };
        STORE.lock().textures.insert(handle.id(), entry);
        Ok(Self {
            texture: handle,
            size,
            device: device_key(device),
        })
    }

    pub(crate) fn handle(&self) -> DynamicTexture {
        self.texture
    }

    /// GPUI's device and the texture on it, while both are still there.
    pub(crate) fn on_device(&self) -> Result<(ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D)> {
        let store = STORE.lock();
        let (device, context) = store.current()?;
        let entry = store
            .current_entry(self.texture.id())
            .context("the dynamic texture belongs to another device")?;
        Ok((device.clone(), context.clone(), entry.texture.clone()))
    }

    pub fn size(&self) -> Size<DevicePixels> {
        self.size
    }

    /// Whether the texture still lives on the device GPUI draws with.
    pub fn is_current(&self) -> bool {
        let store = STORE.lock();
        store.device_key() == Some(self.device) && store.textures.contains_key(&self.texture.id())
    }

    /// Copies `source` (in the shared texture's pixels) into this texture's
    /// top-left corner and submits the copy, so the producer may reuse its
    /// texture once this returns.
    ///
    /// # Safety
    ///
    /// `handle` must be an NT handle to a 2D texture created with
    /// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, valid for the whole call, whose
    /// producer finished drawing into it.
    pub unsafe fn copy_from_shared_handle(
        &self,
        handle: *mut c_void,
        source: Bounds<DevicePixels>,
    ) -> Result<()> {
        let mut store = STORE.lock();
        anyhow::ensure!(
            store.device_key() == Some(self.device),
            "the dynamic texture belongs to another device"
        );
        let (device, context) = store.current()?;
        let (device, context) = (device.clone(), context.clone());
        let shared: ID3D11Texture2D = unsafe {
            device
                .cast::<ID3D11Device1>()?
                .OpenSharedResource1(HANDLE(handle))
                .context("opening the shared texture")?
        };
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { shared.GetDesc(&mut desc) };
        anyhow::ensure!(
            source.origin.x.0 >= 0
                && source.origin.y.0 >= 0
                && source.size.width == self.size.width
                && source.size.height == self.size.height
                && (source.right().0 as u32) <= desc.Width
                && (source.bottom().0 as u32) <= desc.Height,
            "the shared texture's {}x{} region does not fit this {}x{} texture",
            source.size.width.0,
            source.size.height.0,
            self.size.width.0,
            self.size.height.0
        );
        let entry = store
            .textures
            .get_mut(&self.texture.id())
            .context("the dynamic texture was removed")?;
        // A copy needs the same format; RGBA and BGRA both sample as RGBA in the shader.
        if entry.format != desc.Format {
            let (texture, view) = create_texture(&device, self.size, desc.Format, None)?;
            entry.format = desc.Format;
            entry.texture = texture;
            entry.view = view;
        }
        unsafe {
            context.CopySubresourceRegion(
                &entry.texture,
                0,
                0,
                0,
                0,
                &shared,
                0,
                Some(&D3D11_BOX {
                    left: source.left().0 as u32,
                    top: source.top().0 as u32,
                    front: 0,
                    right: source.right().0 as u32,
                    bottom: source.bottom().0 as u32,
                    back: 1,
                }),
            );
            // The producer takes its texture back when the caller returns; the copy must
            // already be on the GPU's queue by then.
            context.Flush();
        }
        Ok(())
    }

    /// Records new contents: the next frame draws them (see
    /// [`Window::refresh_dynamic_texture`]).
    pub fn refresh(&self, window: &mut Window) -> Result<()> {
        window.refresh_dynamic_texture(self.texture)
    }

    pub fn paint_with_corners(
        &self,
        window: &mut Window,
        bounds: Bounds<Pixels>,
        corner_radii: Corners<Pixels>,
    ) -> Result<()> {
        window.paint_dynamic_texture_with_corners(bounds, self.texture, corner_radii)
    }

    /// The texture's pixels as tightly packed BGRA rows, top row first.
    pub fn read_back(&self) -> Result<Vec<u8>> {
        let store = STORE.lock();
        let (device, context) = store.current()?;
        let entry = store
            .current_entry(self.texture.id())
            .context("the dynamic texture belongs to another device")?;
        let (width, height) = (self.size.width.0 as u32, self.size.height.0 as u32);
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: entry.format,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        let mut staging = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut staging))? };
        let staging = staging.context("creating a staging texture")?;
        let row = width as usize * 4;
        let mut pixels = Vec::with_capacity(row * height as usize);
        unsafe {
            // Not the smaller levels of itself that a group's texture has.
            context.CopySubresourceRegion(&staging, 0, 0, 0, 0, &entry.texture, 0, None);
            let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
            context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
            for y in 0..height as usize {
                let source = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                pixels.extend_from_slice(std::slice::from_raw_parts(source, row));
            }
            context.Unmap(&staging, 0);
        }
        if entry.format == DXGI_FORMAT_R8G8B8A8_UNORM {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        Ok(pixels)
    }
}

impl Drop for DirectXDynamicTexture {
    fn drop(&mut self) {
        STORE.lock().textures.remove(&self.texture.id());
        self.texture.remove();
    }
}
