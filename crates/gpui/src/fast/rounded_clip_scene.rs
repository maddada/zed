//! Transport rounded clip groups through the existing renderer layer graph.
//! No public primitive or ContentMask layout changes. Texture ids in
//! 0xF1000000.. identify clip groups, not atlas sprites or scroll tiles. Such a
//! group's LayerFrame has tile_size=0 and contains its drawable scene plus
//! a geometry LayerFrame (key u32::MAX). Horizontal radii are on the group
//! sprite and vertical radii occupy that frame's background RGBA, in
//! TL/TR/BR/BL order. This frame is metadata and is never composited.
//! Renderers evaluate the independent padding edges in colour fragments;
//! rounded groups do not allocate intermediate render targets.

use std::mem;

use crate::fast::rounded_clip::{ClipOperation, Shape};
use crate::{
    AtlasTextureId, AtlasTextureKind, AtlasTile, ContentMask, LayerContent, LayerFrame, LayerKey,
    PolychromeSprite, Rgba, Scene, TileId, scene::PaintOperation,
};

const CLIP_TEXTURE_BASE: u32 = 0xF100_0000;
const GEOMETRY_KEY: LayerKey = LayerKey(u32::MAX);

/// Materialize private paint scopes as existing, renderer-readable layer
/// objects. Preserve the original operation stream for retained paint ranges.
pub(crate) fn compile(scene: &mut Scene) {
    if scene.fast_rounded_clip.scopes.is_empty() || scene.fast_rounded_clip.compiled {
        return;
    }
    let operations = mem::take(&mut scene.paint_operations);
    let layers: Vec<LayerFrame> = scene
        .layers
        .frames
        .iter()
        .filter(|frame| frame.tile_size != 0)
        .cloned()
        .collect();
    let new_scene = || {
        let mut scene = Scene::default();
        scene.layers.frames = layers.clone();
        scene
    };
    let mut stack = vec![new_scene()];
    let mut shapes = Vec::new();
    let mut redundant = Vec::new();
    #[cfg(target_os = "macos")]
    let mut narrowed = Narrowed::default();
    for operation in &operations {
        #[cfg(target_os = "macos")]
        if narrowed.take(operation, shapes.len(), stack.last_mut().unwrap()) {
            continue;
        }
        match operation {
            #[cfg(target_os = "macos")]
            PaintOperation::FastRoundedClip(ClipOperation::Narrow(_)) => {
                unreachable!("taken by `Narrowed`")
            }
            PaintOperation::FastRoundedClip(ClipOperation::Begin(shape)) => {
                let already_active = shapes.contains(shape);
                redundant.push(already_active);
                shapes.push(*shape);
                if !already_active {
                    stack.push(new_scene());
                }
            }
            PaintOperation::FastRoundedClip(ClipOperation::End) => {
                let shape = shapes.pop().expect("balanced rounded clips");
                if redundant.pop().expect("rounded clip ownership") {
                    continue;
                }
                let mut child = stack.pop().expect("rounded clip scene");
                if child.is_empty() {
                    continue;
                }
                child.layers.frames.push(geometry(shape));
                child.finish();
                let parent = stack.last_mut().expect("parent rounded clip scene");
                let key = LayerKey(0x0100_0000 + parent.layers.frames.len() as u32);
                parent.layers.frames.push(LayerFrame {
                    key,
                    generation: 0,
                    background: Rgba::default(),
                    tile_size: 0,
                    content: LayerContent::from(child),
                    dirty_tiles: Vec::new(),
                });
                parent.insert_primitive(PolychromeSprite {
                    order: 0,
                    pad: 0,
                    grayscale: false.into(),
                    opacity: 1.,
                    bounds: shape.bounds,
                    content_mask: ContentMask {
                        bounds: shape.bounds,
                    },
                    corner_radii: shape.radii.map(|radius| radius.width),
                    tile: AtlasTile {
                        texture_id: AtlasTextureId {
                            index: CLIP_TEXTURE_BASE + key.0 - 0x0100_0000,
                            kind: AtlasTextureKind::Polychrome,
                        },
                        tile_id: TileId(0),
                        padding: 0,
                        bounds: Default::default(),
                    },
                });
            }
            PaintOperation::Primitive(primitive) => stack
                .last_mut()
                .unwrap()
                .insert_primitive(primitive.clone()),
            PaintOperation::StartLayer(bounds) => stack.last_mut().unwrap().push_layer(*bounds),
            PaintOperation::EndLayer => stack.last_mut().unwrap().pop_layer(),
            #[cfg(target_os = "macos")]
            PaintOperation::StartEffect {
                effect,
                bounds,
                content_mask,
            } => stack
                .last_mut()
                .unwrap()
                .push_effect(effect.clone(), *bounds, *content_mask),
            #[cfg(target_os = "macos")]
            PaintOperation::EndEffect => stack.last_mut().unwrap().pop_effect(),
        }
    }
    assert!(
        shapes.is_empty() && stack.len() == 1,
        "balanced rounded clips"
    );
    let mut compiled = stack.pop().unwrap();
    compiled.paint_operations = operations;
    compiled.fast_rounded_clip = mem::take(&mut scene.fast_rounded_clip);
    compiled.fast_rounded_clip.compiled = true;
    compiled.sort_scratch = mem::take(&mut scene.sort_scratch);
    *scene = compiled;
}

/// The `ClipOperation::Narrow` scopes open while compiling, innermost last.
#[cfg(target_os = "macos")]
#[derive(Default)]
struct Narrowed(Vec<NarrowScope>);

#[cfg(target_os = "macos")]
struct NarrowScope {
    /// The rectangle, inside those of the scopes around it.
    bounds: crate::Bounds<crate::ScaledPixels>,
    /// How many rounded clips were open when it began, which tells its `End` from theirs.
    clips: usize,
    /// How many shader effects are open that began in it. What they capture is left whole, as a
    /// shader can show any of it anywhere; what it shows is narrowed.
    effects: usize,
}

#[cfg(target_os = "macos")]
impl Narrowed {
    /// Draws `operation` into `scene` if a scope changes how it is drawn, returning whether that
    /// was so. `clips` is how many rounded clips are open.
    fn take(&mut self, operation: &PaintOperation, clips: usize, scene: &mut Scene) -> bool {
        if let PaintOperation::FastRoundedClip(ClipOperation::Narrow(bounds)) = operation {
            let bounds = match self.0.last() {
                Some(outer) => bounds.intersect(&outer.bounds),
                None => *bounds,
            };
            self.0.push(NarrowScope {
                bounds,
                clips,
                effects: 0,
            });
            return true;
        }
        let Some(scope) = self.0.last_mut() else {
            return false;
        };
        match operation {
            PaintOperation::FastRoundedClip(ClipOperation::End) if scope.clips == clips => {
                self.0.pop();
            }
            PaintOperation::EndEffect => {
                scope.effects = scope.effects.saturating_sub(1);
                return false;
            }
            PaintOperation::Primitive(_) | PaintOperation::StartLayer(_) if scope.effects > 0 => {
                return false;
            }
            PaintOperation::Primitive(primitive) => {
                let mut primitive = primitive.clone();
                let viewports = crate::fast::layers::paint::Viewports {
                    snapped: scope.bounds,
                    exact: scope.bounds,
                };
                crate::fast::layers::paint::clip_primitive(&mut primitive, viewports);
                scene.insert_primitive(primitive);
            }
            PaintOperation::StartLayer(bounds) => {
                scene.push_layer(bounds.intersect(&scope.bounds));
            }
            PaintOperation::StartEffect {
                effect,
                bounds,
                content_mask,
            } => {
                let content_mask = ContentMask {
                    bounds: content_mask.bounds.intersect(&scope.bounds),
                };
                scene.push_effect(effect.clone(), *bounds, content_mask);
                scope.effects += 1;
            }
            PaintOperation::FastRoundedClip(_) | PaintOperation::EndLayer => return false,
        }
        true
    }
}

fn geometry(shape: Shape) -> LayerFrame {
    let r = shape.radii;
    LayerFrame {
        key: GEOMETRY_KEY,
        generation: 0,
        // Private analytic geometry: horizontal radii are on the group sprite;
        // this non-composited frame carries the corresponding vertical radii.
        background: Rgba {
            r: r.top_left.height.0,
            g: r.top_right.height.0,
            b: r.bottom_right.height.0,
            a: r.bottom_left.height.0,
        },
        tile_size: 0,
        content: Scene::default().into(),
        dirty_tiles: Vec::new(),
    }
}
