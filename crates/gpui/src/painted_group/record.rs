//! Drawing an element for a group alone, out of the frame being drawn.

use super::{PaintedGroup, scene::moved_scene};
use crate::{
    AnyElement, App, Bounds, ContentMask, Pixels, Point, ScaledPixels, Window,
    key_dispatch::DispatchTree,
    point,
    window::{DrawPhase, Frame},
};
use std::mem;

impl Window {
    /// Draws `element` into a group: requests its layout, prepaints and paints it, at the size of
    /// `bounds`, off screen.
    ///
    /// `bounds` is where it would be drawn live. The window only shows the group where it is
    /// painted, but the element sees these bounds, so what it remembers of them holds once it is
    /// live there. The pixels are the live ones too: drawn anywhere else, text can land on another
    /// part of a device pixel, and the edges of arcs in paths are cut into other triangles.
    ///
    /// Nothing the element registers reaches the frame: hitboxes, tooltips, mouse and key
    /// listeners, input handlers, cursor styles, focus, tab stops, accessibility nodes. Something
    /// it defers, a popover say, is painted into the group on top of it. Its element states are
    /// shared with the live element of the same global id, whose first live frame takes them over,
    /// and are kept while the group is held. A view is drawn anew, never from the last frame.
    ///
    /// This costs a full layout and paint. When the element is a view that is on screen, use
    /// [`Window::capture_view`]. Only call this while prepainting, at the place in the element
    /// tree the live element has, and not for a view that is live in the same frame.
    pub fn record_element(
        &mut self,
        id: u64,
        bounds: Bounds<Pixels>,
        mut element: AnyElement,
        cx: &mut App,
    ) -> PaintedGroup {
        self.invalidator.debug_assert_prepaint();

        let frame = Frame::new(DispatchTree::new(cx.keymap.clone(), cx.actions.clone()));
        let outer = mem::replace(&mut self.next_frame, frame);
        let mut outer = OuterFrame {
            frame: outer,
            ids: self.element_id_stack.clone(),
            text_styles: self.text_style_stack.clone(),
            masks: mem::replace(&mut self.content_mask_stack, vec![ContentMask { bounds }]),
            offsets: mem::take(&mut self.element_offset_stack),
            opacity: mem::replace(&mut self.element_opacity, 1.),
            autoscroll: self.requested_autoscroll.take(),
            frosted: mem::take(&mut self.frosted_regions),
            a11y: self.a11y.suspend(),
            layer: self.fast_layers.painting.take(),
            // Drawing a view from the last frame would take its listeners out of it, and a scroll
            // layer would be painted at the wrong place for the live one.
            refreshing: mem::replace(&mut self.refreshing, true),
            retention: mem::replace(&mut self.retained_state.view_retention, false),
            visible: self.retained_state.visible.take(),
            subtrees: mem::take(&mut self.retained_state.subtree_stack),
            hovers: self.retained_state.hover_dependencies.len(),
        };
        mem::swap(
            &mut self.next_frame.element_states,
            &mut outer.frame.element_states,
        );

        element.prepaint_as_root(bounds.origin, bounds.size.into(), self, cx);
        self.element_id_stack.clear();
        self.prepaint_deferred_draws(cx);

        self.invalidator.set_phase(DrawPhase::Paint);
        self.element_id_stack.clone_from(&outer.ids);
        self.text_style_stack.clone_from(&outer.text_styles);
        element.paint(self, cx);
        self.element_id_stack.clear();
        self.paint_deferred_draws(cx);
        self.invalidator.set_phase(DrawPhase::Prepaint);

        let origin = self.snap_bounds(bounds).origin;
        let frame = outer.restore(self);
        let scene = moved_scene(&frame.scene, 0..frame.scene.len(), opposite(origin));
        self.next_frame.element_states = frame.element_states;
        let states = &frame.accessed_element_states;
        self.next_frame
            .accessed_element_states
            .extend(states.iter().cloned());
        let states = self.pictured_states.hold(frame.accessed_element_states);
        self.painted_group(id, bounds, scene, self.next_frame.atlas_freed, Some(states))
    }
}

/// What the window holds of the frame being drawn while an element is recorded out of it.
struct OuterFrame {
    frame: Frame,
    ids: crate::window::ElementIdStack,
    text_styles: crate::fast::text_style::TextStyleStack,
    masks: Vec<ContentMask<Pixels>>,
    offsets: Vec<Point<Pixels>>,
    opacity: f32,
    autoscroll: Option<Bounds<Pixels>>,
    frosted: Vec<(Bounds<Pixels>, Pixels)>,
    a11y: bool,
    layer: Option<crate::fast::layers::paint::Painting>,
    refreshing: bool,
    retention: bool,
    visible: Option<Bounds<Pixels>>,
    subtrees: Vec<crate::GlobalElementId>,
    hovers: usize,
}

impl OuterFrame {
    /// Puts everything back, returning the frame the element was drawn into.
    fn restore(self, window: &mut Window) -> Frame {
        window.element_id_stack = self.ids;
        window.text_style_stack = self.text_styles;
        window.content_mask_stack = self.masks;
        window.element_offset_stack = self.offsets;
        window.element_opacity = self.opacity;
        window.requested_autoscroll = self.autoscroll;
        window.frosted_regions = self.frosted;
        window.a11y.resume(self.a11y);
        window.fast_layers.painting = self.layer;
        window.refreshing = self.refreshing;
        window.take_hover_reads();
        let retained = &mut window.retained_state;
        retained.view_retention = self.retention;
        retained.visible = self.visible;
        retained.subtree_stack = self.subtrees;
        retained.hover_dependencies.truncate(self.hovers);
        mem::replace(&mut window.next_frame, self.frame)
    }
}

pub(super) fn opposite(origin: Point<ScaledPixels>) -> Point<ScaledPixels> {
    point(ScaledPixels(-origin.x.0), ScaledPixels(-origin.y.0))
}
