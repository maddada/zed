//! Small paths, smoothed together in one small texture.
//!
//! A path is rasterized into a multisampled texture, resolved, and laid over the
//! frame from there. As large as the frame, that texture is cleared, resolved
//! and allocated in full for the few pixels of a progress ring, and paths drawn
//! at different depths take turns with it, each turn ending the main pass. On a
//! graphics card at rest a turn takes longer than all the rest of the frame.
//!
//! Path batches that fit are given a place of their own in one texture of
//! [`SIDE`] pixels instead, wherever in the frame and at whatever depth they
//! are, and are rasterized into it in one pass before any other. A batch is
//! moved there by a whole number of pixels, so it is smoothed as it would have
//! been in the frame. What doesn't fit takes the frame-sized texture as before,
//! which is allocated once something needs it.

use std::ops::Range;

use gpui::{Bounds, Point, ScaledPixels, point};

use crate::wgpu_renderer::PathRasterizationVertex;

/// The width and height of the texture small paths share, in device pixels.
pub(crate) const SIDE: u32 = 512;

/// The room left around a batch. See `PATH_BATCH_MARGIN`.
const MARGIN: f32 = 2.;

/// Where the frame's small path batches are placed, in rows from the top.
#[derive(Default)]
pub(crate) struct SmallPaths {
    vertices: Vec<PathRasterizationVertex>,
    next: Point<f32>,
    row_height: f32,
}

impl SmallPaths {
    /// How far to move what lies within `bounds` for it to have a place of its
    /// own in the texture, or `None` if there is no room for it.
    pub(crate) fn place(&mut self, bounds: &Bounds<ScaledPixels>) -> Option<Point<ScaledPixels>> {
        let side = SIDE as f32;
        let (left, top) = (bounds.origin.x.0.floor(), bounds.origin.y.0.floor());
        let width = (bounds.origin.x.0 + bounds.size.width.0).ceil() - left + 2. * MARGIN;
        let height = (bounds.origin.y.0 + bounds.size.height.0).ceil() - top + 2. * MARGIN;
        // Written so that a bound that is not a number is refused.
        if !(width <= side && height <= side) {
            return None;
        }
        let (mut next, mut row_height) = (self.next, self.row_height);
        if next.x + width > side {
            next = point(0., next.y + row_height);
            row_height = 0.;
        }
        if next.y + height > side {
            return None;
        }
        self.next = point(next.x + width, next.y);
        self.row_height = row_height.max(height);
        Some(point(
            ScaledPixels(next.x + MARGIN - left),
            ScaledPixels(next.y + MARGIN - top),
        ))
    }

    pub(crate) fn push(&mut self, vertex: PathRasterizationVertex) {
        self.vertices.push(vertex);
    }

    /// Adds the vertices of every batch placed to the frame's `vertices`, and
    /// returns where they are.
    pub(crate) fn finish(self, vertices: &mut Vec<PathRasterizationVertex>) -> Range<u32> {
        let first = vertices.len() as u32;
        vertices.extend(self.vertices);
        first..vertices.len() as u32
    }
}

/// The part of the texture, from 0 to 1, that holds `bounds` moved by `shift`.
pub(crate) fn source(
    bounds: &Bounds<ScaledPixels>,
    shift: Point<ScaledPixels>,
) -> Bounds<ScaledPixels> {
    let scale = 1. / SIDE as f32;
    Bounds {
        origin: (bounds.origin + shift).map(|at| ScaledPixels(at.0 * scale)),
        size: bounds.size.map(|side| ScaledPixels(side.0 * scale)),
    }
}
