use collections::HashMap;
use gpui::{
    KeybindingKeystroke, Keystroke, PlatformKeyboardLayout, PlatformKeyboardMapper, SharedString,
};
#[cfg(any(feature = "wayland", feature = "x11"))]
use xkbcommon::xkb;

#[derive(Clone)]
pub(crate) struct LinuxKeyboardLayout {
    name: SharedString,
}

impl PlatformKeyboardLayout for LinuxKeyboardLayout {
    fn id(&self) -> &str {
        &self.name
    }

    fn name(&self) -> &str {
        &self.name
    }
}

impl LinuxKeyboardLayout {
    pub(crate) fn new(name: SharedString) -> Self {
        Self { name }
    }
}

/// Turns a binding on Shift and a digit or symbol into the keystroke pressing it makes, which has
/// the symbol Shift types and no Shift: `ctrl-shift-2` is `ctrl-@` on a US keyboard.
#[derive(Default)]
pub(crate) struct LinuxKeyboardMapper {
    shifted: HashMap<String, String>,
}

impl LinuxKeyboardMapper {
    #[cfg(any(feature = "wayland", feature = "x11"))]
    pub(crate) fn new(state: &xkb::State) -> Self {
        let keymap = state.get_keymap();
        let layout = state.serialize_layout(xkb::STATE_LAYOUT_EFFECTIVE);
        let mut shifted = HashMap::default();
        for code in keymap.min_keycode().raw()..=keymap.max_keycode().raw() {
            let symbol = |level| {
                let symbols = keymap.key_get_syms_by_level(xkb::Keycode::new(code), layout, level);
                let [symbol] = symbols else {
                    return None;
                };
                // The number pad has the same digits without Shift.
                let symbol = Some(symbol).filter(|symbol| !symbol.is_keypad_key())?;
                symbol.key_char().filter(char::is_ascii_graphic)
            };
            if let (Some(plain), Some(shift)) = (symbol(0), symbol(1))
                && !plain.is_ascii_alphabetic()
                && !shift.is_ascii_alphabetic()
            {
                shifted
                    .entry(plain.to_string())
                    .or_insert_with(|| shift.to_string());
            }
        }
        Self { shifted }
    }
}

impl PlatformKeyboardMapper for LinuxKeyboardMapper {
    fn map_key_equivalent(&self, mut keystroke: Keystroke, _: bool) -> KeybindingKeystroke {
        if keystroke.modifiers.shift
            && let Some(shifted) = self.shifted.get(&keystroke.key)
        {
            keystroke.key.clone_from(shifted);
            keystroke.modifiers.shift = false;
        }
        KeybindingKeystroke::from_keystroke(keystroke)
    }

    fn get_key_equivalents(&self) -> Option<&HashMap<char, char>> {
        None
    }
}
