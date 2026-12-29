//! Taking a picture of a view off the frame on screen.

use super::{PaintedGroup, holds, record::opposite, scene::moved_scene};
#[cfg(not(target_os = "macos"))]
use crate::Pixels;
use crate::{
    AnyView, Window,
    fast::{retained::PaintStatus, splice::view_entity},
};

impl Window {
    /// Takes a picture of `view` off the last drawn frame, as it was on screen then, hover styles
    /// included. Nothing is laid out, painted or rasterized for it, so it costs far less than
    /// drawing the view once, and the frame that shows it need not draw the view at all.
    ///
    /// The view has to have been drawn by `pictured` (or [`crate::Entity::cached`]), which keeps
    /// track of what each view painted, whether or not view retention is on. `None` if the last
    /// frame did not draw it, cut a part of it off, or drew it translucent: use
    /// [`Window::record_element`] then.
    ///
    /// Left out is what the view painted outside its own bounds, such as a shadow around it, and
    /// what it deferred, such as an open menu, as those are drawn over the whole window.
    ///
    /// Hold the picture until the view has been drawn live again. While it is held, so are the
    /// view's element states (scroll offsets, parsed text), which a frame that does not draw the
    /// view would drop, and the view has them back when it is drawn next. This can be called at
    /// any time, also between frames.
    pub fn capture_view(&mut self, id: u64, view: &AnyView) -> Option<PaintedGroup> {
        self.capture(id, view, false)
    }

    /// The same for a view that may be cut off, with how wide a strip of it is missing in the
    /// picture where most of it is: what does not show is not there.
    #[cfg(not(target_os = "macos"))]
    pub fn capture_shown(&mut self, id: u64, view: &AnyView) -> Option<(PaintedGroup, Pixels)> {
        let entity = view.entity_id();
        let records = &self.rendered_frame.retained.records;
        let missing = records.iter().find_map(|record| {
            let context = &record.context;
            let (shown, whole) = (&context.content_mask.bounds, &context.bounds);
            (view_entity(&record.id) == Some(entity)).then(|| {
                (shown.left() - whole.left())
                    .max(shown.top() - whole.top())
                    .max(whole.right() - shown.right())
                    .max(whole.bottom() - shown.bottom())
                    .max(Pixels::ZERO)
            })
        })?;
        Some((self.capture(id, view, true)?, missing))
    }

    fn capture(&mut self, id: u64, view: &AnyView, cut_off: bool) -> Option<PaintedGroup> {
        let entity = view.entity_id();
        let frame = &self.rendered_frame;
        let record = frame.retained.records.iter().find(|record| {
            view_entity(&record.id) == Some(entity)
                && matches!(record.paint, PaintStatus::Painted { .. })
        })?;
        let context = &record.context;
        let whole = holds(&context.content_mask.bounds, &context.bounds);
        if context.opacity != 1. || !(whole || cut_off) {
            return None;
        }

        let bounds = context.bounds;
        let painted = &record.paint_range;
        let operations = painted.start.scene_index..painted.end.scene_index;
        let prepainted = &record.prepaint_range;
        let accessed = &frame.accessed_element_states;
        let mut states = record
            .layout
            .as_ref()
            .map(|layout| layout.element_states.clone())
            .unwrap_or_default();
        for range in [
            prepainted.start.accessed_element_states_index
                ..prepainted.end.accessed_element_states_index,
            painted.start.accessed_element_states_index..painted.end.accessed_element_states_index,
        ] {
            states.extend_from_slice(&accessed[range]);
        }

        let origin = self.snap_bounds(bounds).origin;
        let scene = moved_scene(&frame.scene, operations, opposite(origin));
        let states = self.pictured_states.hold(states);
        Some(self.painted_group(id, bounds, scene, Some(states)))
    }
}
