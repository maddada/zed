//! Painted content kept as a texture, to be placed again with a scale, an opacity and round
//! corners.
//!
//! Only the Metal renderer has these textures. Elsewhere a group is drawn again from what was
//! painted into it, at its own size and as opaque as it was recorded: see [`Window::paint_group`].
//! That still leaves out laying its content out and painting it, which is what costs the time.
//!
//! Elements have no transform, and a surface has neither an opacity nor rounded corners. A group
//! has all three for anything it holds, and moving one costs a single textured quad: its content
//! is neither laid out, painted nor rasterized again until it is recorded again.
//!
//! There are three ways to make one, from cheapest to dearest:
//!
//! - [`Window::capture_view`] copies what a view drew on the frame on screen. Nothing is laid out
//!   or painted. For a view that is live and is about to move.
//! - [`Window::record_group`] runs paint calls into it.
//! - [`Window::record_element`] lays out, prepaints and paints an element for it alone. For
//!   content that is not on screen, or changed since.
//!
//! [`pictured`] is the element that draws a view so that it can be captured whole, and stands in
//! for it while its picture shows.

mod live;
mod record;
mod scene;
pub(crate) mod states;

pub use live::*;

use crate::{
    App, AtlasTextureId, Bounds, ContentMask, Corners, Pixels, PlatformAtlas, Point, ScaledPixels,
    Scene, Size, TileId, Window,
    fast::retained::PaintStatus,
    scene::{PaintOperation, Primitive},
};
#[cfg(target_os = "macos")]
use crate::{PaintEffect, ShaderEffect};
use std::{cell::Cell, mem, rc::Rc, sync::Arc};

/// A picture of something painted. Cheap to clone.
///
/// Its texture is made by the first frame that shows it and again when a frame needs it after it
/// was freed, which happens on the first frame drawn once the last clone is dropped, after 240
/// frames that did not show it, and while the window is hidden. A picture made from elements also
/// keeps their element states while it is held: see [`Window::capture_view`].
#[derive(Clone)]
pub struct PaintedGroup {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    id: u64,
    size: Size<Pixels>,
    /// The size of its content.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    content: Size<ScaledPixels>,
    scene: Arc<Scene>,
    atlas: Arc<dyn PlatformAtlas>,
    /// The images in the scene, which are the only tiles that are freed one by one.
    images: Arc<[(AtlasTextureId, TileId)]>,
    /// `PlatformAtlas::times_freed` when the images were last seen to be there.
    atlas_freed: Cell<u64>,
    _states: Option<Rc<states::HeldStates>>,
}

impl PaintedGroup {
    /// The size it was recorded at, to the device pixel.
    pub fn size(&self) -> Size<Pixels> {
        self.size
    }

    #[doc(hidden)]
    pub fn try_swap(&self) -> usize {
        self.atlas.try_swap(&self.images)
    }

    /// Whether it still shows what was painted into it. If not, record it again or draw its content
    /// live: do not paint it.
    ///
    /// Without a texture of its own a group reads its images and glyphs from the window's atlas in
    /// every frame. Once one of its images is dropped, or the graphics device is lost, something
    /// else can stand in their place. With the Metal renderer that can only happen when its texture
    /// is made again, but this does not tell the two apart.
    pub fn is_whole(&self) -> bool {
        let (before, now) = (self.atlas_freed.get(), self.atlas.times_freed());
        if before == now {
            return true;
        }
        let whole = !self.atlas.freed_since(before, &self.images);
        if whole {
            self.atlas_freed.set(now);
        }
        whole
    }
}

/// What Metal allows for the side of a texture.
const MAX_SIDE: f32 = 16_384.;

/// Where and how [`Window::paint_group`] shows a group.
#[derive(Clone, Copy, Debug)]
pub struct GroupPlacement {
    /// The group's top left corner. Rounded to device pixels at a scale of 1, so text keeps the
    /// pixels it was rasterized with.
    pub origin: Point<Pixels>,
    /// Applied around the top left corner.
    pub scale: f32,
    /// 0 to 1.
    pub opacity: f32,
    /// The part of the window it may show in.
    pub clip: Bounds<Pixels>,
    /// The rounding of `clip`.
    pub corner_radii: Corners<Pixels>,
}

/// A [`GroupPlacement`] in device pixels, for the renderer.
#[derive(Clone, Copy, Debug)]
#[allow(missing_docs)]
pub struct PaintedGroupPlacement {
    pub bounds: Bounds<ScaledPixels>,
    pub clip: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub opacity: f32,
    /// The size the content was recorded at.
    pub content: Size<ScaledPixels>,
}

impl Window {
    /// Records what `f` paints, with (0, 0) as the group's top left corner. Cut off at `size`.
    ///
    /// `id` names the texture it is kept in, and stays the same when the content is recorded
    /// again. Anything a frame can hold can be painted into it: paths, rounded clips, scroll
    /// layers, shader effects, surfaces and other groups. A group painted into itself is left
    /// out, and so is what lies more than 16384 device pixels from the top left corner.
    ///
    /// Only what `f` paints is caught. What it registers besides (mouse listeners, input
    /// handlers, cursor styles) goes to the frame, at the coordinates `f` used, so record elements
    /// with [`Window::record_element`]. Only call this while painting.
    pub fn record_group(
        &mut self,
        id: u64,
        size: Size<Pixels>,
        cx: &mut App,
        f: impl FnOnce(&mut Window, &mut App),
    ) -> PaintedGroup {
        let is_painted = |window: &Window| -> Vec<bool> {
            let records = window.next_frame.retained.records.iter();
            records
                .map(|record| matches!(record.paint, PaintStatus::Painted { .. }))
                .collect()
        };
        let painted_before = is_painted(self);

        let outer = mem::take(&mut self.next_frame.scene);
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), size),
        };
        let masks = mem::replace(&mut self.content_mask_stack, vec![mask]);
        let opacity = mem::replace(&mut self.element_opacity, 1.);
        f(self, cx);
        self.element_opacity = opacity;
        self.content_mask_stack = masks;
        let mut scene = mem::replace(&mut self.next_frame.scene, outer);

        // A view painted by `f` was painted into the group's scene. The next frame must not look
        // for it in this frame's.
        let records = self.next_frame.retained.records.iter_mut();
        for (record, painted_before) in records.zip(painted_before) {
            if !painted_before && matches!(record.paint, PaintStatus::Painted { .. }) {
                record.paint = PaintStatus::Unpainted;
            }
        }

        if scene.layers.frames.is_empty() {
            scene.finish();
        } else {
            scene = scene::moved_scene(&scene, 0..scene.len(), Point::default());
        }
        let bounds = Bounds::new(Point::default(), size);
        self.painted_group(id, bounds, scene, self.next_frame.atlas_freed, None)
    }

    /// The group `id` of what `scene` draws, which would be at `bounds` drawn live.
    fn painted_group(
        &self,
        id: u64,
        bounds: Bounds<Pixels>,
        scene: Scene,
        atlas_freed: u64,
        states: Option<Rc<states::HeldStates>>,
    ) -> PaintedGroup {
        // The sides it had live, which its place rounds.
        let content = self.snap_bounds(bounds).size;
        let content = content.map(|side| side.min(ScaledPixels(MAX_SIDE)));
        let images = scene
            .paint_operations
            .iter()
            .filter_map(|operation| match operation {
                PaintOperation::Primitive(Primitive::PolychromeSprite(sprite)) => {
                    Some((sprite.tile.texture_id, sprite.tile.tile_id))
                }
                _ => None,
            })
            .collect();
        #[allow(clippy::arc_with_non_send_sync)]
        let scene = Arc::new(scene);
        PaintedGroup {
            id,
            size: content.map(|side| Pixels(side.0 / self.scale_factor())),
            content,
            scene,
            atlas: self.sprite_atlas.clone(),
            images,
            atlas_freed: Cell::new(atlas_freed),
            _states: states,
        }
    }

    /// Shows a recorded group at the current z-index, clipped to the current content mask. Only
    /// call this while painting.
    ///
    /// At a scale and an opacity of 1 it is what its content would be, painted there: the same
    /// pixels, up to 2 in 255 where translucent pieces overlap without anything opaque of the
    /// group's own under them, because they are blended with each other first. Paint an opaque
    /// background into the group to have them exact. Images drawn at another size than their own
    /// can be 1 in 255 off, as they are when they move by a fraction of their pixels.
    ///
    /// Without the Metal renderer's textures it shows at its own size, fully opaque and with square
    /// corners, whatever `at` asks for, and it is exactly what its content would be, painted there.
    #[cfg(not(target_os = "macos"))]
    pub fn paint_group(&mut self, group: &PaintedGroup, at: GroupPlacement) {
        let size = Size::default();
        let origin = self.snap_bounds(Bounds::new(at.origin, size)).origin;
        let clip = ContentMask {
            bounds: at.clip.intersect(&Bounds::new(at.origin, group.size)),
        };
        self.with_content_mask(Some(clip), |window| {
            crate::fast::layers::paint::draw_into_frame(
                window,
                group.scene.paint_operations.iter(),
                origin,
            );
        });
    }

    /// Shows a recorded group at the current z-index, clipped to the current content mask. Only
    /// call this while painting.
    ///
    /// At a scale and an opacity of 1 it is what its content would be, painted there: the same
    /// pixels, up to 2 in 255 where translucent pieces overlap without anything opaque of the
    /// group's own under them, because they are blended with each other first. Paint an opaque
    /// background into the group to have them exact. Images drawn at another size than their own
    /// can be 1 in 255 off, as they are when they move by a fraction of their pixels.
    #[cfg(target_os = "macos")]
    pub fn paint_group(&mut self, group: &PaintedGroup, at: GroupPlacement) {
        let factor = self.scale_factor();
        let origin = if at.scale == 1. {
            self.snap_bounds(Bounds::new(at.origin, Size::default()))
                .origin
        } else {
            at.origin.scale(factor)
        };
        let bounds = Bounds::new(origin, group.size.scale(factor * at.scale));
        let clip = self.snap_bounds(at.clip);
        let mask = self.snapped_content_mask();
        self.next_frame.scene.insert_primitive(PaintEffect {
            order: 0,
            bounds: bounds.intersect(&clip),
            content_mask: mask,
            effect: ShaderEffect {
                id: group.id,
                shaders: Arc::default(),
                uniforms: Arc::default(),
            },
            scene: group.scene.clone(),
            placement: Some(PaintedGroupPlacement {
                bounds,
                clip,
                corner_radii: at.corner_radii.scale(factor),
                opacity: at.opacity * self.element_opacity,
                content: group.content,
            }),
        });
    }
}

/// Whether `inner` is inside `outer`.
fn holds(outer: &Bounds<Pixels>, inner: &Bounds<Pixels>) -> bool {
    outer.left() <= inner.left()
        && outer.top() <= inner.top()
        && outer.right() >= inner.right()
        && outer.bottom() >= inner.bottom()
}
