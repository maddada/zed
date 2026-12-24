//! The cursor of the last frame, for an element that wants to keep it.

use crate::{CursorStyle, Window};

impl Window {
    /// The cursor the last frame asks for where the pointer is. Only meaningful until the frame
    /// being drawn is prepainted.
    pub fn last_cursor_style(&self) -> CursorStyle {
        self.rendered_frame.cursor_style(self).unwrap_or_default()
    }
}
