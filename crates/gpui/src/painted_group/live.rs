//! A view that takes turns with a picture of itself: drawn so that a picture of it can be taken
//! off the frame on screen, and standing in for it while its picture shows.

use super::{PaintedGroup, holds, record::opposite, scene::moved_scene};
use crate::{
    AnyElement, AnyView, App, Bounds, ContentMask, Element, ElementId, EntityId, GlobalElementId,
    InspectorElementId, IntoElement, LayoutId, Pixels, Style, StyleRefinement, Styled, Window,
    fast::{
        retained::{PaintStatus, clip_hitboxes_to_visible},
        rounded_clip::{self, ClipOperation},
        splice::view_entity,
    },
};
use std::mem;

impl Window {
    /// Takes a picture of `view` off the last drawn frame, as it was on screen then, hover styles
    /// included. Nothing is laid out, painted or rasterized for it, so it costs far less than
    /// drawing the view once, and the frame that shows it need not draw the view at all.
    ///
    /// The view has to have been drawn by [`pictured`] (or [`crate::Entity::cached`]), which keeps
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
        let entity = view.entity_id();
        let frame = &self.rendered_frame;
        let record = frame.retained.records.iter().find(|record| {
            view_entity(&record.id) == Some(entity)
                && matches!(record.paint, PaintStatus::Painted { .. })
        })?;
        let context = &record.context;
        if context.opacity != 1. || !holds(&context.content_mask.bounds, &context.bounds) {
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
        let atlas_freed = frame.atlas_freed;
        let states = self.pictured_states.hold(states);
        Some(self.painted_group(id, bounds, scene, atlas_freed, Some(states)))
    }
}

/// Draws `view`, filling the space the element is given, so that [`Window::capture_view`] can take
/// a picture of all of it.
///
/// The view is cached as by [`crate::AnyView::cached`]. Where its surroundings cut a part of it
/// off, that part is painted too, although it does not show, does not take input and is dropped
/// before it reaches the renderer: its picture would miss it otherwise. A view that is not cut off
/// is drawn as if it were a plain child.
pub fn pictured(view: impl Into<AnyView>) -> Pictured {
    Pictured {
        view: view.into(),
        parked: false,
        child: None,
    }
}

/// See [`pictured`].
pub struct Pictured {
    view: AnyView,
    parked: bool,
    child: Option<AnyElement>,
}

impl Pictured {
    /// Whether to draw nothing, because a picture of the view shows instead.
    ///
    /// The view is not laid out or painted, and has no hitboxes, tab stops or accessibility nodes.
    /// If it held the focus, it keeps it: keys go on reaching it, and its text input stays with the
    /// input method. Draw the element parked, rather than leaving it out, for that alone.
    pub fn parked(mut self, parked: bool) -> Self {
        self.parked = parked;
        self
    }
}

/// What [`Pictured`] did as it was prepainted, for its paint to go along with.
#[doc(hidden)]
pub enum PicturedPrepaint {
    /// Drew the view, as if it were a plain child.
    Whole,
    /// Drew the view, which only shows in these bounds.
    CutOff(Bounds<Pixels>),
    /// Drew nothing. Whether the view keeps the focus.
    Parked { focused: bool },
}

impl IntoElement for Pictured {
    type Element = Self;

    fn into_element(self) -> Self::Element {
        self
    }
}

impl Element for Pictured {
    type RequestLayoutState = ();
    type PrepaintState = PicturedPrepaint;

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        let full = StyleRefinement::default().size_full();
        if self.parked {
            let mut style = Style::default();
            refineable::Refineable::refine(&mut style, &full);
            return (window.request_layout(style, None, cx), ());
        }
        let mut child = self.view.clone().cached(full).into_any_element();
        let layout = child.request_layout(window, cx);
        self.child = Some(child);
        (layout, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) -> Self::PrepaintState {
        let Some(child) = &mut self.child else {
            let focused = keep_focus(window, self.view.entity_id());
            return PicturedPrepaint::Parked { focused };
        };
        let shown = window.content_mask().bounds;
        if holds(&shown, &bounds) {
            child.prepaint(window, cx);
            return PicturedPrepaint::Whole;
        }
        let visible = window.retained_state.visible;
        let visible = visible.map_or(shown, |visible| visible.intersect(&shown));
        let visible = window.retained_state.visible.replace(visible);
        let hitboxes = window.next_frame.hitboxes.len();
        with_whole_mask(window, shown, bounds, |window| {
            child.prepaint(window, cx);
        });
        clip_hitboxes_to_visible(window, hitboxes);
        window.retained_state.visible = visible;
        PicturedPrepaint::CutOff(shown)
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        if let PicturedPrepaint::Parked { focused: true } = prepaint {
            keep_input_handler(window);
        }
        let Some(child) = &mut self.child else {
            return;
        };
        let PicturedPrepaint::CutOff(shown) = *prepaint else {
            child.paint(window, cx);
            return;
        };
        // What the edge of the window cuts off needs no narrowing.
        let viewport = Bounds::new(Default::default(), window.viewport_size);
        let narrowed = !holds(&shown, &shown.union(&bounds).intersect(&viewport));
        if narrowed {
            let narrow = ClipOperation::Narrow(window.snapped_content_mask().bounds);
            rounded_clip::record(&mut window.next_frame.scene, narrow);
        }
        with_whole_mask(window, shown, bounds, |window| child.paint(window, cx));
        if narrowed {
            rounded_clip::record(&mut window.next_frame.scene, ClipOperation::End);
        }
    }
}

/// Calls `f` with a content mask that holds all of `bounds` besides `shown`.
fn with_whole_mask(
    window: &mut Window,
    shown: Bounds<Pixels>,
    bounds: Bounds<Pixels>,
    f: impl FnOnce(&mut Window),
) {
    let bounds = shown.union(&bounds);
    window.content_mask_stack.push(ContentMask { bounds });
    f(window);
    window.content_mask_stack.pop();
}

/// Carries what the keyboard needs over from the last frame, if the focus is in the view `entity`
/// there: the dispatch nodes from the view in to the focus, with their listeners. Returns whether
/// it is.
fn keep_focus(window: &mut Window, entity: EntityId) -> bool {
    let Some(focus) = window.focus else {
        return false;
    };
    let last = &mut window.rendered_frame.dispatch_tree;
    let mut path = Vec::new();
    let mut node = last.focusable_node_id(focus);
    loop {
        let Some(id) = node else {
            return false;
        };
        path.push(id);
        let node_ref = last.node(id);
        if node_ref.view_id == Some(entity) {
            break;
        }
        node = node_ref.parent;
    }

    let tree = &mut window.next_frame.dispatch_tree;
    for id in path.iter().rev() {
        let kept = &mut last.nodes[id.0];
        let id = tree.push_node();
        let node = &mut tree.nodes[id.0];
        node.key_listeners = mem::take(&mut kept.key_listeners);
        node.action_listeners = mem::take(&mut kept.action_listeners);
        node.modifiers_changed_listeners = mem::take(&mut kept.modifiers_changed_listeners);
        if let Some(context) = &kept.context {
            tree.set_key_context(context.clone());
        }
        if let Some(focus) = kept.focus_id {
            tree.set_focus_id(focus);
        }
        if let Some(view) = kept.view_id {
            tree.set_view_id(view);
        }
    }
    for _ in &path {
        tree.pop_node();
    }
    window.next_frame.focus = Some(focus);
    true
}

/// Carries the focused text input's handler over from the last frame.
fn keep_input_handler(window: &mut Window) {
    let kept = window.rendered_frame.input_handlers.iter_mut().rev();
    let kept = kept
        .filter(|handler| {
            handler
                .as_ref()
                .is_some_and(|handler| handler.focus_id() == window.focus)
        })
        .find_map(|handler| handler.take());
    if kept.is_some() {
        window.next_frame.input_handlers.push(kept);
    }
}
