//! Painted groups drawn into textures of their own (`gpui::GroupPicture`), as a scroll layer's
//! tiles are: with the frame's pipelines, a viewport the size of the texture, and globals whose
//! gamma and contrast are the frame's own.
//!
//! It happens between frames, on the immediate context. The next frame binds its own target,
//! viewport and globals and uploads its own instances, as it does after the tiles.

use std::{rc::Rc, slice};

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, DynamicTexture, Rgba, Scene, Size, size};
use windows::Win32::Graphics::{
    Direct3D11::{
        D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE, D3D11_RESOURCE_MISC_GENERATE_MIPS,
        D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, D3D11_VIEWPORT, ID3D11Device,
        ID3D11ShaderResourceView, ID3D11Texture2D,
    },
    Dxgi::Common::DXGI_SAMPLE_DESC,
};

use crate::directx_renderer::{DirectXRenderPipelines, RENDER_TARGET_FORMAT};
use crate::fast::dynamic_textures::DirectXDynamicTexture;
use crate::fast::frame::{FrameState, Target, draw_scene, upload};
use crate::fast::layers::raster::{clear_color, unbind_textures};
use crate::fast::layers::tile_cache::create_globals;
use crate::{DirectXRenderer, fast::device_recovery};

/// Enough for a group shown at a 32nd of its size.
const LEVELS: u32 = 6;

pub(crate) struct GroupTexture {
    texture: DirectXDynamicTexture,
    levels: u32,
}

/// Draws `scene`, which starts at (0, 0), over `background` into a new texture of `size`.
pub(crate) fn draw(
    renderer: &mut DirectXRenderer,
    scene: &Scene,
    size: Size<DevicePixels>,
    background: Rgba,
) -> Result<GroupTexture> {
    anyhow::ensure!(
        !renderer.skip_draws && device_recovery::can_draw(renderer),
        "the window has no graphics device to draw a group with"
    );
    let devices = renderer.devices.as_ref().context("devices missing")?;
    let (device, device_context) = (&devices.device, &devices.device_context);
    let target = Target {
        device,
        device_context,
        atlas: &renderer.atlas,
        globals: &renderer.globals,
        paths: None,
    };
    let (pipelines, frame) = (&mut renderer.pipelines, &mut renderer.fast_frame);
    let (texture, view, levels) = draw_texture(&target, pipelines, frame, scene, size, background)?;
    let texture = DirectXDynamicTexture::adopt(device, size, texture, view)?;
    Ok(GroupTexture { texture, levels })
}

/// [`draw`] with the parts of the renderer in `target`. Also returns how many levels there are.
pub(crate) fn draw_texture(
    target: &Target,
    pipelines: &mut DirectXRenderPipelines,
    frame: &mut FrameState,
    scene: &Scene,
    size: Size<DevicePixels>,
    background: Rgba,
) -> Result<(ID3D11Texture2D, Option<ID3D11ShaderResourceView>, u32)> {
    let (device, context) = (target.device, target.device_context);
    let (width, height) = (size.width.0 as u32, size.height.0 as u32);
    let levels = LEVELS.min(width.min(height).ilog2() + 1);
    let (texture, view) = create_texture(device, size, levels, true)?;
    let mut render_target = None;
    unsafe { device.CreateRenderTargetView(&texture, None, Some(&mut render_target))? };
    let globals = create_globals(device, width, height)?;
    let path_image = (!scene.paths.is_empty())
        .then(|| frame.rounded_masks.path_image(device, (width, height)))
        .transpose()?;
    let paths = path_image.as_ref();
    let target = Target {
        paths: paths.map(|image| image.targets(&render_target)),
        ..*target
    };
    unbind_textures(&target, frame);
    unsafe {
        context.OMSetRenderTargets(Some(slice::from_ref(&render_target)), None);
        context.RSSetViewports(Some(&[D3D11_VIEWPORT {
            TopLeftX: 0.,
            TopLeftY: 0.,
            Width: width as f32,
            Height: height as f32,
            MinDepth: 0.,
            MaxDepth: 1.,
        }]));
        context.ClearRenderTargetView(
            render_target.as_ref().context("group target missing")?,
            &clear_color(background),
        );
        context.VSSetConstantBuffers(0, Some(slice::from_ref(&globals)));
        context.PSSetConstantBuffers(0, Some(slice::from_ref(&globals)));
        context.VSSetConstantBuffers(
            1,
            Some(slice::from_ref(&target.globals.batch_params_buffer)),
        );
    }
    let drawn = upload(&target, pipelines, scene)
        .and_then(|()| draw_scene(&target, pipelines, frame, scene));
    // They are the size of a pane, and the next one is seldom the same.
    frame.rounded_masks.drop_path_images();
    unsafe { context.OMSetRenderTargets(None, None) };
    drawn?;
    unsafe { context.GenerateMips(view.as_ref().context("group view missing")?) };
    Ok((texture, view, levels))
}

impl gpui::GroupTexture for GroupTexture {
    fn texture(&self) -> DynamicTexture {
        self.texture.handle()
    }

    fn is_current(&self) -> bool {
        self.texture.is_current()
    }

    fn halvings_left(&self) -> u32 {
        self.levels.saturating_sub(2)
    }

    fn halved(&self, halvings: u32) -> Result<Rc<dyn gpui::GroupTexture>> {
        anyhow::ensure!(
            halvings < self.levels,
            "a group's texture has no such level"
        );
        let (device, context, source) = self.texture.on_device()?;
        let side = |side: DevicePixels| DevicePixels((side.0 >> halvings).max(1));
        let whole = self.texture.size();
        let size = size(side(whole.width), side(whole.height));
        let levels = self.levels - halvings;
        let (texture, view) = create_texture(&device, size, levels, false)?;
        for level in 0..levels {
            unsafe {
                context.CopySubresourceRegion(
                    &texture,
                    level,
                    0,
                    0,
                    0,
                    &source,
                    level + halvings,
                    None,
                );
            }
        }
        let texture = DirectXDynamicTexture::adopt(&device, size, texture, view)?;
        Ok(Rc::new(GroupTexture { texture, levels }))
    }

    fn read_back(&self) -> Result<Vec<u8>> {
        self.texture.read_back()
    }
}

/// A texture with smaller levels of itself, which can be drawn into and make them if `drawn_into`.
fn create_texture(
    device: &ID3D11Device,
    size: Size<DevicePixels>,
    levels: u32,
    drawn_into: bool,
) -> Result<(ID3D11Texture2D, Option<ID3D11ShaderResourceView>)> {
    let (bind, misc) = match drawn_into {
        true => (
            D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_RENDER_TARGET.0,
            D3D11_RESOURCE_MISC_GENERATE_MIPS.0,
        ),
        false => (D3D11_BIND_SHADER_RESOURCE.0, 0),
    };
    let desc = D3D11_TEXTURE2D_DESC {
        Width: size.width.0 as u32,
        Height: size.height.0 as u32,
        MipLevels: levels,
        ArraySize: 1,
        Format: RENDER_TARGET_FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: bind as u32,
        CPUAccessFlags: 0,
        MiscFlags: misc as u32,
    };
    let mut texture = None;
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
    let texture = texture.context("creating a group's texture")?;
    let mut view = None;
    unsafe { device.CreateShaderResourceView(&texture, None, Some(&mut view))? };
    Ok((texture, view))
}
