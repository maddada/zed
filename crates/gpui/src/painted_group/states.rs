//! The element states of a view shown as a picture.
//!
//! A frame drops the element states no element asked for, and a view shown as a picture has no
//! elements: drawn live again it would start over, with scroll offsets, parsed text and running
//! animations gone. They are set aside with its picture instead, for as long as it is held.

use crate::{GlobalElementId, Window, window::ElementStateBox};
use collections::FxHashMap;
use std::{any::TypeId, cell::RefCell, rc::Rc};

type StateKey = (GlobalElementId, TypeId);

/// What a picture's view left. Held by the [`PaintedGroup`](super::PaintedGroup) and the window.
pub(crate) struct HeldStates {
    keys: Vec<StateKey>,
    states: RefCell<FxHashMap<StateKey, ElementStateBox>>,
}

/// The states held for every picture of a window.
#[derive(Default)]
pub(crate) struct PicturedStates(Vec<Rc<HeldStates>>);

impl PicturedStates {
    /// Keeps the states `keys` name from the first frame that does not use them.
    pub(super) fn hold(&mut self, keys: Vec<StateKey>) -> Rc<HeldStates> {
        let held = Rc::new(HeldStates {
            keys,
            states: RefCell::default(),
        });
        self.0.push(held.clone());
        held
    }

    /// Gives a held state back to an element that asks for it.
    pub(crate) fn take(&self, key: &StateKey) -> Option<ElementStateBox> {
        self.0
            .iter()
            .find_map(|held| held.states.borrow_mut().remove(key))
    }
}

/// Sets aside what the frame just drawn left unused of the pictures' states, and forgets those of
/// the pictures dropped before it: a view drawn live in it has taken its own back by now.
pub(crate) fn finish_frame(window: &mut Window) {
    let pictured = &mut window.pictured_states.0;
    if pictured.is_empty() {
        return;
    }
    pictured.retain(|held| Rc::strong_count(held) > 1);
    let unused = &mut window.rendered_frame.element_states;
    // The newest first, as it is the one to outlive the others when a view is pictured again.
    for held in pictured.iter().rev() {
        if unused.is_empty() {
            break;
        }
        let mut states = held.states.borrow_mut();
        for key in &held.keys {
            if let Some((key, state)) = unused.remove_entry(key) {
                states.insert(key, state);
            }
        }
    }
}
