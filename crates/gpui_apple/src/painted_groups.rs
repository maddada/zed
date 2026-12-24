//! Textures for gpui's painted groups (`gpui::PaintedGroup`): each is rasterized when its scene is
//! new, and drawn into the frame as one quad with a scale, an opacity and rounded corners.
//!
//! Like the scroll layer tiles, they are rasterized in a command buffer of their own, committed
//! before the frame's, so the frame's render pass is never interrupted. Their scenes are encoded
//! by what encodes a frame's, so their content comes out as it does there.

use crate::{
    fast::rounded_clip,
    metal_renderer::{
        InstanceBufferWriter, MetalRenderer, PointF, SurfaceTextures, write_instances,
    },
};
use anyhow::{Context as _, Result};
use block2::RcBlock;
use gpui::{
    Bounds, ContentMask, Corners, DevicePixels, PaintEffect, PaintedGroupPlacement, ScaledPixels,
    Scene, Size, point, size,
};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLBlitCommandEncoder, MTLClearColor, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLDevice, MTLPixelFormat, MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPipelineState,
    MTLStorageMode, MTLTexture, MTLTextureDescriptor, MTLTextureUsage,
};
use std::{cell::Cell, collections::HashMap, ptr, sync::Arc};

/// Texture sides are rounded up to this, so a group that grows a little keeps its texture.
const SIDE_STEP: i32 = 256;
/// Enough for a group drawn at an eighth of its size.
const MIP_LEVELS: usize = 4;
/// How many frames the texture of a group that is still held outlives its last use.
const KEEP_FRAMES: u64 = 240;

pub(crate) struct PaintedGroups {
    pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    targets: HashMap<u64, Target>,
    frame: u64,
}

struct Target {
    texture: Retained<ProtocolObject<dyn MTLTexture>>,
    size: Size<DevicePixels>,
    /// What the texture shows, or will once the passes planned for this frame are encoded.
    scene: Option<Arc<Scene>>,
    /// Whether it shows it by now.
    drawn: bool,
    mipmapped: bool,
    last_used: u64,
}

#[repr(C)]
pub(crate) enum PaintedGroupInputIndex {
    Vertices = 0,
    Group = 1,
    ViewportSize = 2,
    Texture = 3,
}

#[repr(C)]
pub struct PaintedGroupSprite {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub clip: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    /// The part of the texture the content fills.
    pub extent: PointF,
    pub opacity: f32,
    pub pad: f32,
}

impl PaintedGroups {
    pub(crate) fn new(pipeline: Retained<ProtocolObject<dyn MTLRenderPipelineState>>) -> Self {
        Self {
            pipeline,
            targets: HashMap::new(),
            frame: 0,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.targets.clear();
    }

    /// The target for a group's content, made or replaced when it is missing or a bad fit.
    fn target(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        id: u64,
        content: Size<ScaledPixels>,
    ) -> Result<&mut Target> {
        let side = |side: ScaledPixels| {
            let steps = (side.0 / SIDE_STEP as f32).ceil().max(1.);
            DevicePixels(steps as i32 * SIDE_STEP)
        };
        let wanted = size(side(content.width), side(content.height));
        let fits = |target: &Target| {
            let one = |has: DevicePixels, wants: DevicePixels| has >= wants && has.0 <= wants.0 * 2;
            one(target.size.width, wanted.width) && one(target.size.height, wanted.height)
        };
        if !self.targets.get(&id).is_some_and(fits) {
            let target = Target {
                texture: new_texture(device, wanted)?,
                size: wanted,
                scene: None,
                drawn: false,
                mipmapped: false,
                last_used: 0,
            };
            self.targets.insert(id, target);
        }
        self.targets.get_mut(&id).context("missing group target")
    }
}

/// A texture to bring up to date.
struct Pass {
    id: u64,
    /// The content to draw into it, unless it only lacks its smaller levels.
    scene: Option<Arc<Scene>>,
}

/// Rasterizes the groups `scene` shows whose texture is missing or old, and frees the textures of
/// those nothing shows any more.
pub(crate) fn rasterize(renderer: &mut MetalRenderer, scene: &Scene) {
    let groups = &mut renderer.painted_groups;
    if groups.targets.is_empty() && !shows_groups(scene) {
        return;
    }
    groups.frame += 1;
    let mut passes = Vec::new();
    let mut open = Vec::new();
    groups.plan(&renderer.device, scene, &mut open, &mut passes);
    let frame = groups.frame;
    groups.targets.retain(|_, target| {
        let held = target
            .scene
            .as_ref()
            .is_some_and(|scene| Arc::strong_count(scene) > 1);
        target.last_used == frame || (held && target.last_used + KEEP_FRAMES >= frame)
    });
    if !passes.is_empty()
        && let Err(error) = encode(renderer, &passes)
    {
        log::error!("failed to rasterize painted groups: {error:#}");
        renderer.painted_groups.clear();
    }
}

/// The scenes drawn as a part of `scene` that can show groups of their own: what its shader effects
/// are run over, and what its rounded clips clip.
fn parts(scene: &Scene) -> impl Iterator<Item = &Scene> {
    let effects = scene.effects.iter();
    let effects = effects
        .filter(|effect| effect.placement.is_none())
        .map(|effect| &*effect.scene);
    let layers = scene.layers.frames.iter();
    effects.chain(
        layers
            .filter(|layer| layer.tile_size == 0)
            .filter_map(|layer| layer.content.scene()),
    )
}

fn shows_groups(scene: &Scene) -> bool {
    scene
        .effects
        .iter()
        .any(|effect| effect.placement.is_some())
        || parts(scene).any(shows_groups)
}

impl PaintedGroups {
    /// Marks the groups `scene` shows as used, and adds a pass for each whose texture is not what
    /// it should be, after those of the groups it holds itself. `open` are the groups `scene` is
    /// in.
    fn plan(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        scene: &Scene,
        open: &mut Vec<u64>,
        passes: &mut Vec<Pass>,
    ) {
        for part in parts(scene) {
            self.plan(device, part, open, passes);
        }
        for effect in &scene.effects {
            let id = effect.effect.id;
            let Some(placement) = &effect.placement else {
                continue;
            };
            if open.contains(&id) {
                log::debug!("painted group {id} is painted into itself, where it is left out");
                continue;
            }
            let frame = self.frame;
            let target = match self.target(device, id, placement.content) {
                Ok(target) => target,
                Err(error) => {
                    log::error!("no texture for a painted group: {error:#}");
                    continue;
                }
            };
            target.last_used = frame;
            let current = target
                .scene
                .as_ref()
                .is_some_and(|scene| Arc::ptr_eq(scene, &effect.scene));
            let mipmapped = is_reduced(placement) && !(current && target.mipmapped);
            if current && !mipmapped {
                continue;
            }
            target.mipmapped = mipmapped;
            if current {
                passes.push(Pass { id, scene: None });
                continue;
            }
            target.scene = Some(effect.scene.clone());
            target.drawn = false;
            open.push(id);
            self.plan(device, &effect.scene, open, passes);
            open.pop();
            let scene = Some(effect.scene.clone());
            passes.push(Pass { id, scene });
        }
    }
}

fn is_reduced(placement: &PaintedGroupPlacement) -> bool {
    placement.bounds.size.width.0 < placement.content.width.0 * 0.99
}

fn encode(renderer: &mut MetalRenderer, passes: &[Pass]) -> Result<()> {
    let mut writer = InstanceBufferWriter::new(
        &renderer.device,
        &renderer.instance_buffer_pool,
        renderer.is_unified_memory,
    )?;
    let commands = renderer
        .command_queue
        .commandBuffer()
        .context("creating command buffer")?;
    crate::fast::dynamic_textures::encode_uploads(&commands);
    let mut surfaces = Vec::new();
    // Paths are rasterized through textures of the size of what they are drawn into, which the
    // renderer keeps for the window. The groups borrow their place, and pass theirs on to one
    // another.
    let window_path_texture = renderer.path_intermediate_texture.take();
    let window_msaa_texture = renderer.path_intermediate_msaa_texture.take();
    let mut result = Ok(());
    for pass in passes {
        result = encode_pass(renderer, pass, &mut writer, &commands, &mut surfaces);
        if result.is_err() {
            break;
        }
    }
    renderer.path_intermediate_texture = window_path_texture;
    renderer.path_intermediate_msaa_texture = window_msaa_texture;
    let resources = Cell::new(Some((writer.finish(), surfaces)));
    let pool = renderer.instance_buffer_pool.clone();
    let done = RcBlock::new(
        move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            if let Some((instances, _surfaces)) = resources.take() {
                pool.lock().release(instances);
            }
        },
    );
    // SAFETY: Metal copies the block and runs it once when these passes are complete. It owns the
    // resources they read and returns the buffer through the pool's mutex.
    unsafe {
        commands.addCompletedHandler(RcBlock::as_ptr(&done));
    }
    commands.commit();
    result
}

fn encode_pass(
    renderer: &mut MetalRenderer,
    pass: &Pass,
    writer: &mut InstanceBufferWriter,
    commands: &ProtocolObject<dyn MTLCommandBuffer>,
    surfaces: &mut SurfaceTextures,
) -> Result<()> {
    let Some(target) = renderer.painted_groups.targets.get(&pass.id) else {
        return Ok(());
    };
    let (texture, size, mipmapped) = (target.texture.clone(), target.size, target.mipmapped);
    if let Some(scene) = &pass.scene {
        let clear = MTLClearColor {
            red: 0.,
            green: 0.,
            blue: 0.,
            alpha: 0.,
        };
        if rounded_clip::draws_paths(scene) {
            renderer.update_path_intermediate_textures(size)?;
        }
        if rounded_clip::has_groups(scene) {
            rounded_clip::draw_scene(
                renderer, scene, writer, &texture, size, commands, clear, surfaces,
            )?;
        } else {
            let bindings = write_instances(scene, writer)?;
            let paths = renderer.window_path_textures();
            renderer.encode_scene(
                scene, &bindings, writer, commands, &texture, size, clear, &paths, surfaces,
            )?;
        }
    }
    if mipmapped && let Some(blit) = commands.blitCommandEncoder() {
        blit.generateMipmapsForTexture(&texture);
        blit.endEncoding();
    }
    if let Some(target) = renderer.painted_groups.targets.get_mut(&pass.id) {
        target.drawn = true;
    }
    Ok(())
}

/// Draws a rasterized group into the pass `encoder` has open. One that is not rasterized yet, as it
/// is where that pass draws the group itself, is left out.
pub(crate) fn composite(
    renderer: &MetalRenderer,
    effect: &PaintEffect,
    placement: &PaintedGroupPlacement,
    writer: &mut InstanceBufferWriter,
    viewport_size: Size<DevicePixels>,
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
) -> Result<()> {
    let groups = &renderer.painted_groups;
    let target = groups.targets.get(&effect.effect.id);
    let Some(target) = target.filter(|target| target.drawn) else {
        return Ok(());
    };
    let sprite = writer.write(&[PaintedGroupSprite {
        bounds: placement.bounds,
        content_mask: effect.content_mask,
        clip: placement.clip,
        corner_radii: placement.corner_radii,
        extent: point(
            placement.content.width.0 / target.size.width.0 as f32,
            placement.content.height.0 / target.size.height.0 as f32,
        ),
        opacity: placement.opacity,
        pad: 0.,
    }])?;
    encoder.setRenderPipelineState(&groups.pipeline);
    // SAFETY: Six unit vertices draw the one sprite written at this aligned binding, which
    // `writer.finish` publishes before submission; the viewport is copied from a live value and
    // Metal retains the texture.
    unsafe {
        encoder.setVertexBuffer_offset_atIndex(
            Some(&renderer.unit_vertices),
            0,
            PaintedGroupInputIndex::Vertices as usize,
        );
        let group = PaintedGroupInputIndex::Group as usize;
        encoder.setVertexBuffer_offset_atIndex(Some(&sprite.buffer), sprite.offset, group);
        encoder.setFragmentBuffer_offset_atIndex(Some(&sprite.buffer), sprite.offset, group);
        encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(&viewport_size).cast(),
            size_of_val(&viewport_size),
            PaintedGroupInputIndex::ViewportSize as usize,
        );
        encoder.setFragmentTexture_atIndex(
            Some(&target.texture),
            PaintedGroupInputIndex::Texture as usize,
        );
        encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 6);
    }
    Ok(())
}

fn new_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    size: Size<DevicePixels>,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let descriptor = MTLTextureDescriptor::new();
    // SAFETY: The sides are at least SIDE_STEP, which has more than MIP_LEVELS levels.
    unsafe {
        descriptor.setWidth(size.width.0 as usize);
        descriptor.setHeight(size.height.0 as usize);
        descriptor.setMipmapLevelCount(MIP_LEVELS);
    }
    descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    descriptor.setStorageMode(MTLStorageMode::Private);
    descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
    device
        .newTextureWithDescriptor(&descriptor)
        .context("allocating a painted group's texture")
}
