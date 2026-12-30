//! Painted groups drawn into textures of their own (`gpui::GroupPicture`), with the code and the
//! pipelines that draw a frame, but a frame state apart: the window's knows nothing of it, and so
//! keeps its scroll layer tiles, its cached bind groups and what it uploaded last.
//!
//! It is submitted at once, between the window's frames.

use std::rc::Rc;

use anyhow::{Context as _, Result};
use gpui::{DevicePixels, DynamicTexture, Rgba, Scene, Size};

use crate::fast::frame::{FrameHost, FrameState, FrameTarget, record_into};
use crate::fast::layers::raster::clear_color;
use crate::fast::layers::tile_cache::{TileGlobals, create_globals};
use crate::wgpu_renderer::WgpuRendererCore;
use crate::{WgpuContext, WgpuDynamicTexture, WgpuRenderer};

/// Enough for a group shown at a 32nd of its size.
const LEVELS: u32 = 6;

pub struct WgpuGroupTexture(WgpuDynamicTexture);

impl WgpuRenderer {
    /// Draws `scene`, which starts at (0, 0), over `background` into a new texture of `size`, for
    /// [`gpui::Window::draw_group`].
    pub fn draw_group(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        background: Rgba,
    ) -> Result<WgpuGroupTexture> {
        anyhow::ensure!(!self.device_lost(), "the graphics device is lost");
        let context = self.context.as_ref().context("no graphics context")?;
        let context = context.borrow().clone().context("no graphics context")?;
        let core = self.core_mut().context("the window has no renderer")?;
        draw(core, &context, scene, size, background)
    }
}

/// Draws `scene`, which starts at (0, 0), over `background` into a new texture of `size`.
pub(crate) fn draw(
    core: &mut WgpuRendererCore,
    context: &WgpuContext,
    scene: &Scene,
    size: Size<DevicePixels>,
    background: Rgba,
) -> Result<WgpuGroupTexture> {
    let sides = [size.width.0 as u32, size.height.0 as u32];
    let limit = context.device.limits().max_texture_dimension_2d;
    anyhow::ensure!(
        sides.iter().all(|side| (1..=limit).contains(side)),
        "a group of {sides:?} has no texture"
    );
    let levels = LEVELS.min(sides[0].min(sides[1]).ilog2() + 1);
    let texture = create_texture(&context.device, core.target_format, sides, levels);
    let views: Vec<_> = (0..levels)
        .map(|level| level_view(&texture, level))
        .collect();

    // What was laid out for the group just now may have glyphs that no frame has drawn yet.
    core.atlas.before_frame();
    let globals = create_globals(&FrameHost::target(core)?, sides);
    let mut host = GroupHost {
        core,
        state: FrameState::default(),
        globals,
        size: sides,
        paths: None,
        msaa: None,
    };
    record_into(&mut host, scene, &views[0], clear_color(background))?;
    halve(host.core, &views);
    Ok(WgpuGroupTexture(
        context.wrap_external_dynamic_texture(texture)?,
    ))
}

/// The window's renderer with another viewport.
struct GroupHost<'a> {
    core: &'a mut WgpuRendererCore,
    state: FrameState,
    globals: TileGlobals,
    size: [u32; 2],
    paths: Option<wgpu::TextureView>,
    msaa: Option<wgpu::TextureView>,
}

impl FrameHost for GroupHost<'_> {
    fn frame_state(&mut self) -> &mut FrameState {
        &mut self.state
    }

    fn instance_data_alignment(&self) -> u64 {
        FrameHost::instance_data_alignment(&*self.core)
    }

    fn reserve_instance_data(&mut self, size: u64) -> Result<()> {
        FrameHost::reserve_instance_data(&mut *self.core, size)
    }

    fn reserve_path_targets(&mut self) {
        let core = &*self.core;
        let (device, format) = (&core.resources.device, core.target_format);
        let [width, height] = self.size;
        let samples = core.rendering_params.path_sample_count;
        let paths = WgpuRendererCore::create_path_intermediate(device, format, width, height);
        let msaa = WgpuRendererCore::create_msaa_if_needed(device, format, width, height, samples);
        self.paths = Some(paths.1);
        self.msaa = msaa.map(|(_, view)| view);
    }

    fn target(&self) -> Result<FrameTarget<'_>> {
        Ok(FrameTarget {
            globals_bind_group: &self.globals.globals,
            path_globals_bind_group: &self.globals.path_globals,
            path_intermediate_view: self.paths.as_ref(),
            path_msaa_view: self.msaa.as_ref(),
            ..FrameHost::target(&*self.core)?
        })
    }

    fn write_instance_texture(&self, offset: u64, data: &[u8]) {
        FrameHost::write_instance_texture(&*self.core, offset, data);
    }
}

impl gpui::GroupTexture for WgpuGroupTexture {
    fn texture(&self) -> DynamicTexture {
        self.0.texture
    }

    fn is_current(&self) -> bool {
        !self.0.context.device_lost()
    }

    fn halvings_left(&self) -> u32 {
        self.source()
            .map_or(0, |texture| texture.mip_level_count().saturating_sub(2))
    }

    fn halved(&self, halvings: u32) -> Result<Rc<dyn gpui::GroupTexture>> {
        let context = &self.0.context;
        anyhow::ensure!(!context.device_lost(), "the graphics device is lost");
        let source = self.source().context("the group's texture was removed")?;
        anyhow::ensure!(
            halvings < source.mip_level_count(),
            "a group's texture has no such level"
        );
        let sides = [source.width(), source.height()].map(|side| (side >> halvings).max(1));
        let levels = source.mip_level_count() - halvings;
        let texture = create_texture(&context.device, source.format(), sides, levels);
        let mut encoder = context.device.create_command_encoder(&Default::default());
        for level in 0..levels {
            let at = |texture, mip_level| wgpu::TexelCopyTextureInfo {
                texture,
                mip_level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            };
            encoder.copy_texture_to_texture(
                at(&source, level + halvings),
                at(&texture, level),
                wgpu::Extent3d {
                    width: (sides[0] >> level).max(1),
                    height: (sides[1] >> level).max(1),
                    depth_or_array_layers: 1,
                },
            );
        }
        context.queue.submit([encoder.finish()]);
        let texture = context.wrap_external_dynamic_texture(texture)?;
        Ok(Rc::new(WgpuGroupTexture(texture)))
    }

    fn read_back(&self) -> Result<Vec<u8>> {
        anyhow::ensure!(!self.0.context.device_lost(), "the graphics device is lost");
        let source = self.source().context("the group's texture was removed")?;
        let mut pixels = self.0.context.read_texture(&source)?;
        if source.format() == wgpu::TextureFormat::Rgba8Unorm {
            for pixel in pixels.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        Ok(pixels)
    }
}

impl WgpuGroupTexture {
    fn source(&self) -> Option<wgpu::Texture> {
        let store: &WgpuContext = &self.0.context;
        store.fast_dynamic_textures.texture(self.0.texture.id())
    }
}

fn create_texture(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    [width, height]: [u32; 2],
    levels: u32,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("group_texture"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

fn level_view(texture: &wgpu::Texture, level: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: level,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

/// Draws a texture at half its size, which wgpu does not do itself.
pub(crate) struct Halving {
    pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
}

const HALVING_SHADER: &str = "
@group(0) @binding(0) var whole: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;

struct Corner {
    @builtin(position) position: vec4<f32>,
    @location(0) at: vec2<f32>,
}

@vertex
fn corner(@builtin(vertex_index) index: u32) -> Corner {
    let at = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u));
    return Corner(vec4<f32>(at * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0), at);
}

@fragment
fn halve(corner: Corner) -> @location(0) vec4<f32> {
    return textureSampleLevel(whole, linear, corner.at, 0.0);
}
";

impl Halving {
    fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        format: wgpu::TextureFormat,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("group_halving"),
            source: wgpu::ShaderSource::Wgsl(HALVING_SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("group_halving"),
            bind_group_layouts: &[Some(layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("group_halving"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("corner"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("halve"),
                targets: &[Some(format.into())],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("group_halving"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self { pipeline, sampler }
    }
}

/// Draws every level after the first from the one before it.
fn halve(core: &mut WgpuRendererCore, levels: &[wgpu::TextureView]) {
    let resources = &core.resources;
    let (device, layout) = (&resources.device, &resources.bind_group_layouts.texture);
    let halving = core
        .fast_frame
        .halving
        .get_or_insert_with(|| Halving::new(device, layout, core.target_format));
    let mut encoder = device.create_command_encoder(&Default::default());
    for pair in levels.windows(2) {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("group_halving"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&pair[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&halving.sampler),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("group_halving"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &pair[1],
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            ..Default::default()
        });
        pass.set_pipeline(&halving.pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    resources.queue.submit([encoder.finish()]);
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::WgpuHeadlessRenderer;
    use gpui::{
        Bounds, ContentMask, GroupTexture as _, Hsla, Path, PlatformHeadlessRenderer as _, Quad,
        ScaledPixels, hsla, point, px, rgba, size,
    };

    fn quad(x: f32, y: f32, width: f32, height: f32, color: u32) -> Quad {
        let bounds = Bounds::new(point(x, y), size(width, height)).map(ScaledPixels);
        Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: Hsla::from(rgba(color)).into(),
            ..Default::default()
        }
    }

    /// Red on the left and blue on the right, with a white path over both.
    fn scene() -> Scene {
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0., 0., 100., 128., 0xff0000ff));
        scene.insert_primitive(quad(100., 0., 100., 128., 0x0000ffff));
        let mut path = Path::new(point(px(20.), px(40.)));
        path.line_to(point(px(180.), px(40.)));
        path.line_to(point(px(180.), px(90.)));
        path.line_to(point(px(20.), px(90.)));
        path.color = hsla(0., 0., 1., 1.).into();
        path.content_mask = ContentMask {
            bounds: Bounds::new(point(px(0.), px(0.)), size(px(200.), px(128.))),
        };
        scene.insert_primitive(path.scale(1.));
        scene.finish();
        scene
    }

    fn assert_pixels(texture: &WgpuGroupTexture, halvings: u32) {
        let source = texture.source().expect("the texture is there");
        let bytes = texture.0.context.read_texture(&source).expect("read back");
        let pixel = |x: u32, y: u32| {
            let at = ((y >> halvings) * source.width() + (x >> halvings)) as usize * 4;
            [bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]
        };
        let bgra = source.format() == wgpu::TextureFormat::Bgra8Unorm;
        let (red, blue) = match bgra {
            true => ([0, 0, 255, 255], [255, 0, 0, 255]),
            false => ([255, 0, 0, 255], [0, 0, 255, 255]),
        };
        assert_eq!(pixel(8, 8), red);
        assert_eq!(pixel(190, 120), blue);
        assert_eq!(pixel(100, 64), [255; 4], "the path");
        // Nothing was painted past the quads.
        assert_eq!(pixel(8, 140), [0, 0, 0, 255], "the background");
    }

    #[test]
    fn a_group_is_drawn_whole_and_halved() {
        let (context, _) = WgpuContext::new_headless().expect("GPU required");
        let mut renderer = WgpuHeadlessRenderer::new().unwrap();
        let sides = size(DevicePixels(200), DevicePixels(160));
        let (scene, black) = (scene(), rgba(0x000000ff));
        let before = renderer.render_scene_to_image(&scene, sides).unwrap();

        let texture = draw(&mut renderer.core, &context, &scene, sides, black).unwrap();
        assert_pixels(&texture, 0);
        assert_eq!(texture.halvings_left(), 4);
        let halved = texture.halved(2).unwrap();
        assert_eq!(halved.halvings_left(), 2);
        assert!(halved.is_current());
        let pixels = halved.read_back().unwrap();
        assert_eq!(pixels.len(), 50 * 40 * 4);
        assert_eq!(pixels[..4], [0, 0, 255, 255], "red, as BGRA");
        assert_eq!(pixels[30 * 50 * 4 - 4..][..4], [255, 0, 0, 255], "blue");

        // The renderer draws its own frames as before.
        let after = renderer.render_scene_to_image(&scene, sides).unwrap();
        assert_eq!(before, after);
    }
}
