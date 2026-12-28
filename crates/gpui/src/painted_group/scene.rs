//! The scene a group is rasterized from, built out of another scene's paint operations.

use crate::{
    Bounds, ContentMask, Point, Quad, ScaledPixels, Scene,
    fast::{
        layers::{
            paint::{Viewports, draw_into_scene},
            scene::{LayerFrame, decode_layer_tile, translate_primitive},
        },
        rounded_clip,
    },
    scene::{PaintOperation, Primitive},
};
use std::ops::Range;

/// What the operations `range` of `source` draw, moved by `delta`.
///
/// Scroll layers come out as plain content, at the offset they show: their tiles belong to a layer
/// that scrolls on, or is dropped with its view, while a group has to go on showing this.
pub(super) fn moved_scene(
    source: &Scene,
    range: Range<usize>,
    delta: Point<ScaledPixels>,
) -> Scene {
    let moved = |bounds: Bounds<ScaledPixels>| Bounds {
        origin: bounds.origin + delta,
        size: bounds.size,
    };
    let mut scene = Scene::default();
    let mut operations = source.paint_operations[range].iter();
    while let Some(operation) = operations.next() {
        match operation {
            PaintOperation::Primitive(primitive) => {
                scene.insert_primitive(translate_primitive(primitive, delta))
            }
            PaintOperation::StartLayer(bounds) => {
                let tiles = operations.as_slice().first();
                if let Some(tile) = tiles.and_then(|tile| LayerTile::new(source, tile)) {
                    tile.draw_layer(&mut scene, delta);
                    operations
                        .by_ref()
                        .find(|operation| matches!(operation, PaintOperation::EndLayer));
                } else {
                    scene.push_layer(moved(*bounds));
                }
            }
            PaintOperation::EndLayer => scene.pop_layer(),
            PaintOperation::FastRoundedClip(clip) => {
                rounded_clip::record(&mut scene, clip.translated(delta))
            }
            #[cfg(target_os = "macos")]
            PaintOperation::StartEffect {
                effect,
                bounds,
                content_mask,
            } => {
                let content_mask = ContentMask {
                    bounds: moved(content_mask.bounds),
                };
                scene.push_effect(effect.clone(), moved(*bounds), content_mask);
            }
            #[cfg(target_os = "macos")]
            PaintOperation::EndEffect => scene.pop_effect(),
        }
    }
    scene.finish();
    scene
}

/// A tile of a scroll layer, as `layers::paint::insert_tile_quads` puts it in a scene: a run of
/// them, between a `StartLayer` and an `EndLayer` of their own, shows the layer.
struct LayerTile<'a> {
    layer: &'a LayerFrame,
    /// How far the layer's content is moved to where it shows.
    translation: Point<ScaledPixels>,
    viewport: Bounds<ScaledPixels>,
}

impl<'a> LayerTile<'a> {
    fn new(source: &'a Scene, operation: &PaintOperation) -> Option<Self> {
        let PaintOperation::Primitive(Primitive::PolychromeSprite(sprite)) = operation else {
            return None;
        };
        let (key, tile) = decode_layer_tile(sprite.tile.texture_id, sprite.tile.tile_id)?;
        let layer = source.layers.frames.iter().find(|layer| layer.key == key)?;
        Some(Self {
            layer,
            translation: sprite.bounds.origin - layer.tile_bounds(tile).origin,
            viewport: sprite.content_mask.bounds,
        })
    }

    /// Draws the whole layer, moved by `delta`.
    fn draw_layer(&self, scene: &mut Scene, delta: Point<ScaledPixels>) {
        let viewport = Bounds {
            origin: self.viewport.origin + delta,
            size: self.viewport.size,
        };
        // The tiles are opaque.
        scene.insert_primitive(Quad {
            bounds: viewport,
            content_mask: ContentMask { bounds: viewport },
            background: crate::Hsla::from(self.layer.background).into(),
            ..Default::default()
        });
        let shown = Bounds {
            origin: self.viewport.origin - self.translation,
            size: self.viewport.size,
        };
        let viewports = Viewports {
            snapped: viewport,
            exact: viewport,
        };
        draw_into_scene(
            scene,
            self.layer.content.operations_over(shown),
            self.translation + delta,
            viewports,
        );
    }
}
