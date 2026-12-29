use anyhow::{Context as _, anyhow};
use ashpd::WindowIdentifier;
use calloop::{
    LoopHandle, RegistrationToken,
    generic::{FdWrapper, Generic},
};
use collections::HashMap;
use core::str;
use gpui::{Capslock, ClipboardReadError, GraphicalEnvironment, Task};
use gpui_util::ResultExt as _;
use http_client::Url;
use log::Level;
use smallvec::SmallVec;
use std::{
    cell::{RefCell, RefMut},
    collections::{BTreeMap, HashSet},
    ops::Deref,
    path::PathBuf,
    rc::{Rc, Weak},
    time::{Duration, Instant},
};

use x11rb::{
    connection::{Connection, RequestConnection},
    cursor,
    errors::ConnectionError,
    protocol::randr::ConnectionExt as _,
    protocol::xinput::ConnectionExt,
    protocol::xkb::ConnectionExt as _,
    protocol::xproto::{
        AtomEnum, ChangeWindowAttributesAux, ClientMessageData, ClientMessageEvent,
        ConnectionExt as _, EventMask, Visibility,
    },
    protocol::{Event, dri3, randr, render, xinput, xkb, xproto},
    resource_manager::Database,
    wrapper::ConnectionExt as _,
    xcb_ffi::XCBConnection,
};
use xim::{AttributeName, Client, InputStyle, x11rb::X11rbClient};
use xkbc::x11::ffi::{XKB_X11_MIN_MAJOR_XKB_VERSION, XKB_X11_MIN_MINOR_XKB_VERSION};
use xkbcommon::xkb::{self as xkbc, STATE_LAYOUT_EFFECTIVE};

use super::{
    ButtonOrScroll, ScrollDirection, X11Display, X11WindowStatePtr, XcbAtoms, XimCallbackEvent,
    XimHandler, button_or_scroll_from_event_detail, check_reply,
    clipboard::{self, Clipboard},
    get_reply, get_valuator_axis_index, handle_connection_error, modifiers_from_state,
    pressed_button_from_mask, xcb_flush,
};

use crate::linux::{
    DEFAULT_CURSOR_ICON_NAME, capslock_from_xkb, cursor_style_to_icon_names, get_xkb_compose_state,
    is_within_click_distance, keystroke_from_xkb, keystroke_underlying_dead_key,
    log_cursor_icon_warning, modifiers_from_xkb, new_xkb_context, open_uri_internal,
    platform::{DOUBLE_CLICK_INTERVAL, SCROLL_LINES},
    reveal_path_internal,
    xdg_desktop_portal::{Event as XDPEvent, XDPEventSource},
};
use crate::linux::{
    LinuxCommon, LinuxKeyboardLayout, X11Window, keyboard::LinuxKeyboardMapper,
    modifiers_from_xinput_info,
};

use gpui::{
    AnyWindowHandle, Bounds, ClipboardItem, CursorStyle, FileDropEvent, FrameRequestSource,
    Keystroke, Modifiers, ModifiersChangedEvent, MouseButton, Pixels, PlatformDisplay,
    PlatformFrameSignal, PlatformInput, PlatformKeyboardLayout, PlatformWindow, Point,
    RequestFrameOptions, ScrollDelta, Size, TouchEvent, TouchId, TouchPhase, WindowButtonLayout,
    WindowParams, WindowVisibility, point, px,
};
use gpui_wgpu::{CompositorGpuHint, GpuContext};

/// Value for DeviceId parameters which selects all devices.
pub(crate) const XINPUT_ALL_DEVICES: xinput::DeviceId = 0;

/// Value for DeviceId parameters which selects all device groups. Events that
/// occur within the group are emitted by the group itself.
///
/// In XInput 2's interface, these are referred to as "master devices", but that
/// terminology is both archaic and unclear.
pub(crate) const XINPUT_ALL_DEVICE_GROUPS: xinput::DeviceId = 1;

const GPUI_X11_SCALE_FACTOR_ENV: &str = "GPUI_X11_SCALE_FACTOR";

pub(crate) struct WindowRef {
    window: X11WindowStatePtr,
    refresh_state: Option<RefreshState>,
    last_visibility: Visibility,
    is_mapped: bool,
}

impl WindowRef {
    pub fn handle(&self) -> AnyWindowHandle {
        self.window.state.borrow().handle
    }

    /// Whether the X server is presenting this window. Compositing window
    /// managers rarely report `FULLY_OBSCURED`, so under them this is the
    /// mapped state alone.
    fn visibility(&self) -> WindowVisibility {
        if self.is_mapped && !matches!(self.last_visibility, Visibility::FULLY_OBSCURED) {
            WindowVisibility::Visible
        } else {
            WindowVisibility::Hidden
        }
    }
}

impl Deref for WindowRef {
    type Target = X11WindowStatePtr;

    fn deref(&self) -> &Self::Target {
        &self.window
    }
}

enum RefreshState {
    Hidden {
        refresh_rate: Duration,
    },
    PeriodicRefresh {
        refresh_rate: Duration,
        event_loop_token: RegistrationToken,
        last_checked: Instant,
    },
}

#[derive(Debug)]
#[non_exhaustive]
pub enum EventHandlerError {
    XCBConnectionError(ConnectionError),
    XIMClientError(xim::ClientError),
}

impl std::error::Error for EventHandlerError {}

impl std::fmt::Display for EventHandlerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EventHandlerError::XCBConnectionError(err) => err.fmt(f),
            EventHandlerError::XIMClientError(err) => err.fmt(f),
        }
    }
}

impl From<ConnectionError> for EventHandlerError {
    fn from(err: ConnectionError) -> Self {
        EventHandlerError::XCBConnectionError(err)
    }
}

impl From<xim::ClientError> for EventHandlerError {
    fn from(err: xim::ClientError) -> Self {
        EventHandlerError::XIMClientError(err)
    }
}

#[derive(Debug, Default)]
pub struct Xdnd {
    other_window: xproto::Window,
    drag_type: u32,
    retrieved: bool,
    position: Point<Pixels>,
}

#[derive(Debug)]
struct PointerDeviceState {
    horizontal: ScrollAxisState,
    vertical: ScrollAxisState,
    /// True when the XInput1 device type is `TOUCHPAD` (Xorg libinput/synaptics).
    is_touchpad: bool,
    /// True for XWayland's unified `xwayland-pointer` device, where touchpads and mice share one
    /// slave pointer and touchpads are distinguished by fractional valuator steps.
    is_xwayland_pointer: bool,
    /// Last time an `xwayland-pointer` emitted a fractional scroll step, keeping a touchpad
    /// gesture precise even if an individual frame happens to land on a whole increment.
    recent_fractional_scroll: Option<Instant>,
    /// When two fingers last scrolled on a touchpad, until they lift.
    fingers_scrolled: Option<Instant>,
}

/// Nothing for this long after the last of a two-finger scroll ends it: the end got lost, or it was
/// a wheel with fine steps, which looks the same behind XWayland and never says that it stopped.
/// Fingers that only rested start a new scroll when they go on.
const FINGERS_LOST: Duration = Duration::from_millis(250);

#[derive(Debug, Default)]
struct ScrollAxisState {
    /// Valuator number for looking up this axis's scroll value.
    valuator_number: Option<u16>,
    /// Raw valuator delta representing one scroll detent (`increment` from XI2 ScrollClass).
    increment: f32,
    /// Conversion factor from scroll units to lines.
    multiplier: f32,
    /// Last scroll value for calculating scroll delta.
    ///
    /// This gets set to `None` whenever it might be invalid - when devices change or when window focus changes.
    /// The logic errs on the side of invalidating this, since the consequence is just skipping the delta of one scroll event.
    /// The consequence of not invalidating it can be large invalid deltas, which are much more user visible.
    scroll_value: Option<f32>,
}

#[derive(Default)]
struct X11TouchState {
    next_id: u64,
    active: HashMap<(xinput::DeviceId, u32), ActiveX11Touch>,
}

struct ActiveX11Touch {
    touch_id: TouchId,
    window_id: xproto::Window,
    window: X11WindowStatePtr,
    last_position: Point<Pixels>,
}

impl X11TouchState {
    fn start(
        &mut self,
        key: (xinput::DeviceId, u32),
        window_id: xproto::Window,
        window: X11WindowStatePtr,
        position: Point<Pixels>,
    ) -> (TouchId, Option<(X11WindowStatePtr, TouchEvent)>) {
        let stale = self.active.remove(&key).map(|contact| {
            (
                contact.window,
                TouchEvent {
                    id: contact.touch_id,
                    phase: TouchPhase::Cancelled,
                    position: contact.last_position,
                    predicted_position: None,
                    force: None,
                    timestamp: None,
                },
            )
        });
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let touch_id = TouchId(self.next_id);
        self.active.insert(
            key,
            ActiveX11Touch {
                touch_id,
                window_id,
                window,
                last_position: position,
            },
        );
        (touch_id, stale)
    }

    fn drop_window(&mut self, closed_window: xproto::Window) {
        self.active
            .retain(|_, contact| contact.window_id != closed_window);
    }
}

pub struct X11ClientState {
    /// A weak pointer to this state, for event-loop callbacks registered by its methods.
    this: X11ClientStatePtr,
    pub(crate) loop_handle: LoopHandle<'static, ()>,
    /// Long-lived sources this client registered on the loop, removed when its
    /// [`X11Connection`] drops.
    registrations: Vec<RegistrationToken>,
    /// The environment this connection was made in, without its activation token.
    graphical_environment: GraphicalEnvironment,

    pub(crate) last_click: Instant,
    pub(crate) last_mouse_button: Option<MouseButton>,
    pub(crate) last_location: Point<Pixels>,
    pub(crate) current_count: usize,
    pub(crate) pinch_scale: f32,

    pub(crate) gpu_context: GpuContext,
    pub(crate) compositor_gpu: Option<CompositorGpuHint>,

    pub(crate) scale_factor: f32,

    xkb_context: xkbc::Context,
    pub(crate) xcb_connection: Rc<XCBConnection>,
    xkb_device_id: i32,
    client_side_decorations_supported: bool,
    pub(crate) x_root_index: usize,
    pub(crate) resource_database: Database,
    pub(crate) atoms: XcbAtoms,
    pub(crate) windows: HashMap<xproto::Window, WindowRef>,
    keyboard_focus_windows: HashMap<xproto::Window, xproto::Window>,
    pub(crate) mouse_focused_window: Option<xproto::Window>,
    pub(crate) keyboard_focused_window: Option<xproto::Window>,
    pub(crate) xkb: xkbc::State,
    keyboard_layout: LinuxKeyboardLayout,
    pub(crate) ximc: Option<X11rbClient<Rc<XCBConnection>>>,
    pub(crate) xim_handler: Option<XimHandler>,
    /// The caret the input method was last given: the window and its spot in device pixels.
    pub(crate) xim_spot: Option<(xproto::Window, i16, i16)>,
    pub modifiers: Modifiers,
    pub capslock: Capslock,
    // TODO: Can the other updates to `modifiers` be removed so that this is unnecessary?
    // capslock logic was done analog to modifiers
    pub last_modifiers_changed_event: Modifiers,
    pub last_capslock_changed_event: Capslock,

    pub(crate) compose_state: Option<xkbc::compose::State>,
    pub(crate) pre_edit_text: Option<String>,
    pub(crate) composing: bool,
    pub(crate) pre_key_char_down: Option<Keystroke>,
    pub(crate) cursor_handle: cursor::Handle,
    cursor_settings: X11CursorSettings,
    pub(crate) cursor_styles: HashMap<xproto::Window, CursorStyle>,
    pub(crate) cursor_cache: HashMap<CursorStyle, Option<xproto::Cursor>>,
    pub(crate) invisible_cursor_cache: Option<xproto::Cursor>,
    pub(crate) cursor_hidden_window: Option<xproto::Window>,

    pointer_device_states: BTreeMap<xinput::DeviceId, PointerDeviceState>,

    pub(crate) supports_xinput_touch: bool,
    pub(crate) supports_xinput_gestures: bool,
    touch: X11TouchState,

    pub(crate) common: Rc<RefCell<LinuxCommon>>,
    pub(crate) clipboard: Clipboard,
    pub(crate) xdnd_state: Xdnd,
}

#[derive(Clone)]
pub struct X11ClientStatePtr(pub Weak<RefCell<X11ClientState>>);

impl X11ClientStatePtr {
    pub fn get_client(&self) -> Option<X11Client> {
        self.0.upgrade().map(X11Client)
    }

    pub fn drop_window(&self, x_window: u32) {
        let Some(client) = self.get_client() else {
            return;
        };
        let mut state = client.0.borrow_mut();

        state
            .keyboard_focus_windows
            .retain(|_, parent| *parent != x_window);
        if let Some(window_ref) = state.windows.remove(&x_window)
            && let Some(RefreshState::PeriodicRefresh {
                event_loop_token, ..
            }) = window_ref.refresh_state
        {
            state.loop_handle.remove(event_loop_token);
        }
        if state.mouse_focused_window == Some(x_window) {
            state.mouse_focused_window = None;
        }
        if state.keyboard_focused_window == Some(x_window) {
            state.keyboard_focused_window = None;
        }
        if state.cursor_hidden_window == Some(x_window) {
            state.cursor_hidden_window = None;
        }
        state.cursor_styles.remove(&x_window);
        state.touch.drop_window(x_window);
    }

    pub fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let Some(client) = self.get_client() else {
            return;
        };
        let mut state = client.0.borrow_mut();
        if state.ximc.is_none() {
            return;
        }
        if !crate::fast::xim::is_handshake_complete(state.xim_handler.as_ref()) {
            return;
        }
        let scaled_bounds = bounds.scale(state.scale_factor);
        let spot = xim::Point {
            x: u32::from(scaled_bounds.origin.x + scaled_bounds.size.width) as i16,
            y: u32::from(scaled_bounds.origin.y + scaled_bounds.size.height) as i16,
        };
        let Some(xim_window) = state.xim_handler.as_ref().map(|h| h.window) else {
            return;
        };
        let told = Some((xim_window, spot.x, spot.y));
        if state.xim_spot == told {
            return;
        }
        state.xim_spot = told;

        let Some(mut ximc) = state.ximc.take() else {
            log::error!("bug: xim connection not set");
            return;
        };
        let Some(xim_handler) = state.xim_handler.take() else {
            log::error!("bug: xim handler not set");
            state.ximc = Some(ximc);
            return;
        };
        let ic_attributes = ximc
            .build_ic_attributes()
            .push(
                xim::AttributeName::InputStyle,
                xim::InputStyle::PREEDIT_CALLBACKS,
            )
            .push(xim::AttributeName::ClientWindow, xim_handler.window)
            .push(xim::AttributeName::FocusWindow, xim_handler.window)
            .nested_list(xim::AttributeName::PreeditAttributes, |b| {
                b.push(xim::AttributeName::SpotLocation, spot);
            })
            .build();
        let _ = ximc
            .set_ic_values(xim_handler.im_id, xim_handler.ic_id, ic_attributes)
            .log_err();
        state.ximc = Some(ximc);
        state.xim_handler = Some(xim_handler);
    }
}

/// A connection to an X server.
///
/// Not `Clone`: dropping it removes the connection's event-loop sources and forgets its windows.
/// The X connection itself closes once the last [`X11Client`] handle is gone.
pub(crate) struct X11Connection(X11Client);

impl std::ops::Deref for X11Connection {
    type Target = X11Client;

    fn deref(&self) -> &X11Client {
        &self.0
    }
}

impl Drop for X11Connection {
    fn drop(&mut self) {
        let mut state = self.0.0.borrow_mut();
        state.common.borrow_mut().after_runnable = None;
        for token in std::mem::take(&mut state.registrations) {
            state.loop_handle.remove(token);
        }
        let refresh_tokens = state
            .windows
            .values_mut()
            .filter_map(|window| match window.refresh_state.take() {
                Some(RefreshState::PeriodicRefresh {
                    event_loop_token, ..
                }) => Some(event_loop_token),
                _ => None,
            })
            .collect::<Vec<_>>();
        for token in refresh_tokens {
            state.loop_handle.remove(token);
        }
        let windows = std::mem::take(&mut state.windows);
        drop(state);
        drop(windows);
    }
}

impl X11Connection {
    /// Connects to the X server `environment` names and registers its event sources on
    /// `handle`.
    ///
    /// Dropping the connection removes those sources, leaving the loop and `common` usable
    /// without X11.
    pub(crate) fn attach(
        handle: LoopHandle<'static, ()>,
        common: Rc<RefCell<LinuxCommon>>,
        environment: &GraphicalEnvironment,
    ) -> anyhow::Result<Self> {
        let display = environment
            .x11_display
            .as_ref()
            .filter(|display| !display.is_empty())
            .context("DISPLAY is not set")?
            .to_str()
            .context("DISPLAY is not valid UTF-8")?;
        let display_name =
            std::ffi::CString::new(display).context("X display name contains a NUL byte")?;
        let (xcb_connection, x_root_index) = XCBConnection::connect(Some(&display_name))
            .with_context(|| format!("failed to connect to X server {display:?}"))?;
        xcb_connection.prefetch_extension_information(xkb::X11_EXTENSION_NAME)?;
        xcb_connection.prefetch_extension_information(randr::X11_EXTENSION_NAME)?;
        xcb_connection.prefetch_extension_information(render::X11_EXTENSION_NAME)?;
        xcb_connection.prefetch_extension_information(xinput::X11_EXTENSION_NAME)?;

        // Announce to X server that XInput up to 2.4 is supported.
        // Version 2.4 is needed for gesture events (GesturePinchBegin/Update/End).
        // The server responds with the highest version it supports; if < 2.4,
        // we must not request gesture event masks in XISelectEvents.
        let xinput_version = get_reply(
            || "XInput XiQueryVersion failed",
            xcb_connection.xinput_xi_query_version(2, 4),
        )?;
        anyhow::ensure!(
            xinput_version.major_version >= 2,
            "XInput version >= 2 required."
        );
        let supports_xinput_touch = xinput_version.major_version > 2
            || (xinput_version.major_version == 2 && xinput_version.minor_version >= 2);
        let supports_xinput_gestures = xinput_version.major_version > 2
            || (xinput_version.major_version == 2 && xinput_version.minor_version >= 4);
        log::info!(
            "XInput version: {}.{}, touch support: {}, gesture support: {}",
            xinput_version.major_version,
            xinput_version.minor_version,
            supports_xinput_touch,
            supports_xinput_gestures,
        );

        let pointer_device_states =
            current_pointer_device_states(&xcb_connection, &BTreeMap::new()).unwrap_or_default();

        let atoms = XcbAtoms::new(&xcb_connection)
            .context("Failed to get XCB atoms")?
            .reply()
            .context("Failed to get XCB atoms")?;

        let root = xcb_connection.setup().roots[0].root;
        let compositor_present = check_compositor_present(&xcb_connection, root);
        let gtk_frame_extents_supported =
            check_gtk_frame_extents_supported(&xcb_connection, &atoms, root);
        let client_side_decorations_supported = compositor_present && gtk_frame_extents_supported;
        log::info!(
            "x11: compositor present: {}, gtk_frame_extents_supported: {}",
            compositor_present,
            gtk_frame_extents_supported
        );

        let xkb = get_reply(
            || "Failed to initialize XKB extension",
            xcb_connection
                .xkb_use_extension(XKB_X11_MIN_MAJOR_XKB_VERSION, XKB_X11_MIN_MINOR_XKB_VERSION),
        )?;
        anyhow::ensure!(xkb.supported, "X server does not support XKB");

        let events = xkb::EventType::STATE_NOTIFY
            | xkb::EventType::MAP_NOTIFY
            | xkb::EventType::NEW_KEYBOARD_NOTIFY;
        let map_notify_parts = xkb::MapPart::KEY_TYPES
            | xkb::MapPart::KEY_SYMS
            | xkb::MapPart::MODIFIER_MAP
            | xkb::MapPart::EXPLICIT_COMPONENTS
            | xkb::MapPart::KEY_ACTIONS
            | xkb::MapPart::KEY_BEHAVIORS
            | xkb::MapPart::VIRTUAL_MODS
            | xkb::MapPart::VIRTUAL_MOD_MAP;
        check_reply(
            || "Failed to select XKB events",
            xcb_connection.xkb_select_events(
                xkb::ID::USE_CORE_KBD.into(),
                0u8.into(),
                events,
                map_notify_parts,
                map_notify_parts,
                &xkb::SelectEventsAux::new(),
            ),
        )?;

        let xkb_context = new_xkb_context()?;
        let xkb_device_id = xkbc::x11::get_core_keyboard_device_id(&xcb_connection);
        let xkb_state = xkb_state_from_device(&xkb_context, &xcb_connection, xkb_device_id)
            .context("Failed to read the X11 keyboard map")?;
        let compose_state = get_xkb_compose_state(&xkb_context);
        let layout_idx = xkb_state.serialize_layout(STATE_LAYOUT_EFFECTIVE);
        let layout_name = xkb_state
            .get_keymap()
            .layout_get_name(layout_idx)
            .to_string();
        let keyboard_layout = LinuxKeyboardLayout::new(layout_name.into());

        let resource_database = x11rb::resource_manager::new_from_default(&xcb_connection)
            .context("Failed to create resource database")?;
        let scale_factor = get_scale_factor(&xcb_connection, &resource_database, x_root_index);
        let cursor_handle = cursor::Handle::new(&xcb_connection, x_root_index, &resource_database)
            .context("Failed to initialize cursor theme handler")?
            .reply()
            .context("Failed to initialize cursor theme handler")?;
        let cursor_settings = X11CursorSettings::read(
            &resource_database,
            &xcb_connection.setup().roots[x_root_index],
        );

        let clipboard = Clipboard::new(display).context("Failed to initialize clipboard")?;

        let screen = &xcb_connection.setup().roots[x_root_index];
        let compositor_gpu = detect_compositor_gpu(&xcb_connection, screen);

        let xcb_connection = Rc::new(xcb_connection);

        let ximc = X11rbClient::init(Rc::clone(&xcb_connection), x_root_index, None).ok();
        let xim_handler = if ximc.is_some() {
            Some(XimHandler::new())
        } else {
            None
        };

        let background_executor = common.borrow().background_executor.clone();
        let connection = X11Connection(X11Client(Rc::new_cyclic(|this| {
            RefCell::new(X11ClientState {
                this: X11ClientStatePtr(this.clone()),
                registrations: Vec::new(),
                graphical_environment: GraphicalEnvironment {
                    activation_token: None,
                    ..environment.clone()
                },
                modifiers: Modifiers::default(),
                capslock: Capslock::default(),
                last_modifiers_changed_event: Modifiers::default(),
                last_capslock_changed_event: Capslock::default(),
                loop_handle: handle.clone(),
                common,
                last_click: Instant::now(),
                last_mouse_button: None,
                last_location: Point::new(px(0.0), px(0.0)),
                current_count: 0,
                pinch_scale: 1.0,
                gpu_context: Rc::new(RefCell::new(None)),
                compositor_gpu,
                scale_factor,

                xkb_context,
                xcb_connection,
                xkb_device_id,
                client_side_decorations_supported,
                x_root_index,
                resource_database,
                atoms,
                windows: HashMap::default(),
                keyboard_focus_windows: HashMap::default(),
                mouse_focused_window: None,
                keyboard_focused_window: None,
                xkb: xkb_state,
                keyboard_layout,
                ximc,
                xim_handler,
                xim_spot: None,

                compose_state,
                pre_edit_text: None,
                pre_key_char_down: None,
                composing: false,

                cursor_handle,
                cursor_settings,
                cursor_styles: HashMap::default(),
                cursor_cache: HashMap::default(),
                cursor_hidden_window: None,
                invisible_cursor_cache: None,

                pointer_device_states,

                supports_xinput_touch,
                supports_xinput_gestures,
                touch: X11TouchState::default(),

                clipboard,
                xdnd_state: Xdnd::default(),
            })
        })));
        // From here on, `Drop` removes whatever was registered if a later step fails.
        connection.register_sources(&handle, background_executor)?;
        let xcb_connection = connection.0.0.borrow().xcb_connection.clone();
        xcb_flush(&xcb_connection);
        CURRENT_X11_CLIENT.with(|current| {
            *current.borrow_mut() = connection.0.0.borrow().this.clone().0;
        });
        Ok(connection)
    }
}

thread_local! {
    /// The X11 client of this (the main) thread, for [`set_x11_scale_factor`].
    static CURRENT_X11_CLIENT: RefCell<Weak<RefCell<X11ClientState>>> = RefCell::new(Weak::new());
}

/// Moves the running X11 client to a new UI scale: every open window keeps its size in device
/// pixels and is laid out again at `scale_factor`, and windows opened later use it too. Returns
/// whether an X11 client was running on this thread to take it. Call it on the main thread.
///
/// The scale is otherwise read once when the client starts (`GPUI_X11_SCALE_FACTOR`, XSETTINGS,
/// `Xft.dpi`), and X11 has no per-window scale event, so an app that follows the desktop's scale
/// (a monitor with another scale, a new primary monitor) watches for the change itself and
/// passes the new scale here.
pub fn set_x11_scale_factor(scale_factor: f32) -> bool {
    if !valid_scale_factor(scale_factor) {
        return false;
    }
    let Some(client) = CURRENT_X11_CLIENT.with(|current| current.borrow().upgrade()) else {
        return false;
    };
    let windows = {
        let mut state = client.borrow_mut();
        if (state.scale_factor - scale_factor).abs() < f32::EPSILON {
            return true;
        }
        log::info!(
            "X11 scale factor changed from {} to {}",
            state.scale_factor,
            scale_factor
        );
        state.scale_factor = scale_factor;
        state.reload_cursors_if_desktop_changed();
        state
            .windows
            .values()
            .map(|window_ref| window_ref.window.clone())
            .collect::<Vec<_>>()
    };
    for window in windows {
        window.set_scale_factor(scale_factor);
    }
    true
}

/// The cursor theme and size x11rb's `cursor::Handle` loads cursors at, read the way it reads
/// them (`XCURSOR_THEME`, then `Xcursor.theme`; `XCURSOR_SIZE`, then `Xcursor.size`, then
/// `Xft.dpi`, then the screen's size), so the client can tell when the desktop changed them.
#[derive(Clone, Debug, PartialEq, Eq)]
struct X11CursorSettings {
    theme: Option<String>,
    size: u32,
}

impl X11CursorSettings {
    fn read(resource_database: &Database, screen: &xproto::Screen) -> Self {
        Self::from_sources(
            std::env::var("XCURSOR_THEME").ok(),
            std::env::var("XCURSOR_SIZE").ok(),
            resource_database,
            screen.width_in_pixels.min(screen.height_in_pixels),
        )
    }

    fn from_sources(
        theme_variable: Option<String>,
        size_variable: Option<String>,
        resource_database: &Database,
        shorter_screen_side: u16,
    ) -> Self {
        let theme = theme_variable.or_else(|| {
            resource_database
                .get_string("Xcursor.theme", "")
                .map(str::to_string)
        });
        let positive_resource = |name: &str| {
            resource_database
                .get_value::<u32>(name, "")
                .ok()
                .flatten()
                .filter(|value| *value > 0)
        };
        let size = size_variable
            .and_then(|size| size.parse().ok())
            .or_else(|| positive_resource("Xcursor.size"))
            .or_else(|| positive_resource("Xft.dpi").map(|dpi| dpi * 16 / 72))
            .unwrap_or(u32::from(shorter_screen_side / 48));
        Self { theme, size }
    }
}

#[derive(Clone)]
pub(crate) struct X11Client(pub(crate) Rc<RefCell<X11ClientState>>);

impl X11Client {
    fn register_sources(
        &self,
        handle: &LoopHandle<'static, ()>,
        background_executor: gpui::BackgroundExecutor,
    ) -> anyhow::Result<()> {
        let this = self.0.borrow().this.clone();
        let xcb_connection = self.0.borrow().xcb_connection.clone();

        // Safety: Safe if xcb::Connection always returns a valid fd
        let fd = unsafe { FdWrapper::new(Rc::clone(&xcb_connection)) };
        let token = handle
            .insert_source(
                Generic::new_with_error::<EventHandlerError>(
                    fd,
                    calloop::Interest::READ,
                    calloop::Mode::Level,
                ),
                {
                    let this = this.clone();
                    let xcb_connection = xcb_connection.clone();
                    move |_readiness, _, _| {
                        if let Some(client) = this.get_client() {
                            client.process_x11_events(&xcb_connection)?;
                        }
                        Ok(calloop::PostAction::Continue)
                    }
                },
            )
            .map_err(|err| anyhow!("Failed to initialize X11 event source: {err:?}"))?;
        self.0.borrow_mut().registrations.push(token);

        // The desktop's colour scheme before the first window opens, so it is not drawn Light first
        // (`initial_window_appearance`).
        if let Some(appearance) =
            crate::linux::xdg_desktop_portal::initial_window_appearance(Duration::from_millis(500))
        {
            self.with_common(|common| common.appearance = appearance);
        }

        let token = handle
            .insert_source(XDPEventSource::new(&background_executor), {
                let this = this.clone();
                move |event, _, _| {
                    let Some(client) = this.get_client() else {
                        return;
                    };
                    match event {
                        XDPEvent::WindowAppearance(appearance) => {
                            client.with_common(|common| common.appearance = appearance);
                            for window in client.0.borrow_mut().windows.values_mut() {
                                window.window.set_appearance(appearance);
                            }
                        }
                        XDPEvent::ButtonLayout(layout_str) => {
                            let layout = WindowButtonLayout::parse(&layout_str)
                                .log_err()
                                .unwrap_or_else(WindowButtonLayout::linux_default);
                            client.with_common(|common| common.button_layout = layout);
                            for window in client.0.borrow_mut().windows.values_mut() {
                                window.window.set_button_layout();
                            }
                        }
                        XDPEvent::CursorTheme(_) | XDPEvent::CursorSize(_) => {
                            // noop, X11 manages this for us.
                        }
                    }
                }
            })
            .map_err(|err| anyhow!("Failed to initialize XDP event source: {err:?}"))?;
        self.0.borrow_mut().registrations.push(token);

        // Runnables' requests can read events into xcb's queue, where they don't wake the loop.
        let common = self.0.borrow().common.clone();
        common.borrow_mut().after_runnable = Some(Rc::new(move || {
            if let Some(client) = this.get_client() {
                client.process_x11_events(&xcb_connection).log_err();
            }
        }));
        Ok(())
    }

    pub(crate) fn has_windows(&self) -> bool {
        !self.0.borrow().windows.is_empty()
    }

    pub(crate) fn graphical_environment(&self) -> GraphicalEnvironment {
        self.0.borrow().graphical_environment.clone()
    }

    pub fn process_x11_events(
        &self,
        xcb_connection: &XCBConnection,
    ) -> Result<(), EventHandlerError> {
        loop {
            let mut events = Vec::new();
            let mut windows_to_refresh = HashSet::new();

            let mut last_key_release = None;

            // event handlers for new keyboard / remapping refresh the state without using event
            // details, this deduplicates them.
            let mut last_keymap_change_event: Option<Event> = None;

            loop {
                match xcb_connection.poll_for_event() {
                    Ok(Some(event)) => {
                        match event {
                            Event::Expose(expose_event) => {
                                windows_to_refresh.insert(expose_event.window);
                            }
                            Event::KeyRelease(_) => {
                                if let Some(last_keymap_change_event) =
                                    last_keymap_change_event.take()
                                {
                                    if let Some(last_key_release) = last_key_release.take() {
                                        events.push(last_key_release);
                                    }
                                    events.push(last_keymap_change_event);
                                }

                                // Two keys let go in one read (Ctrl+C): the earlier release is no
                                // key repeat, and without it that key stays down.
                                if let Some(earlier_release) = last_key_release.replace(event) {
                                    events.push(earlier_release);
                                }
                            }
                            Event::KeyPress(key_press) => {
                                if let Some(last_keymap_change_event) =
                                    last_keymap_change_event.take()
                                {
                                    if let Some(last_key_release) = last_key_release.take() {
                                        events.push(last_key_release);
                                    }
                                    events.push(last_keymap_change_event);
                                }

                                if let Some(Event::KeyRelease(key_release)) =
                                    last_key_release.take()
                                {
                                    // We ignore that last KeyRelease if it's too close to this KeyPress,
                                    // suggesting that it's auto-generated by X11 as a key-repeat event.
                                    if key_release.detail != key_press.detail
                                        || key_press.time.saturating_sub(key_release.time) > 20
                                    {
                                        events.push(Event::KeyRelease(key_release));
                                    }
                                }
                                events.push(Event::KeyPress(key_press));
                            }
                            Event::XkbNewKeyboardNotify(_) | Event::XkbMapNotify(_) => {
                                if let Some(release_event) = last_key_release.take() {
                                    events.push(release_event);
                                }
                                last_keymap_change_event = Some(event);
                            }
                            _ => {
                                if let Some(release_event) = last_key_release.take() {
                                    events.push(release_event);
                                }
                                events.push(event);
                            }
                        }
                    }
                    Ok(None) => {
                        break;
                    }
                    Err(err @ ConnectionError::IoError(..)) => {
                        return Err(EventHandlerError::from(err));
                    }
                    Err(err) => {
                        let err = handle_connection_error(err);
                        log::warn!("error while polling for X11 events: {err:?}");
                        break;
                    }
                }
            }

            if let Some(release_event) = last_key_release.take() {
                events.push(release_event);
            }
            if let Some(keymap_change_event) = last_keymap_change_event.take() {
                events.push(keymap_change_event);
            }

            if events.is_empty() && windows_to_refresh.is_empty() {
                break;
            }

            for event in events.into_iter() {
                let mut state = self.0.borrow_mut();
                if !state.has_xim() {
                    drop(state);
                    self.handle_event(event);
                    continue;
                }

                let Some((mut ximc, mut xim_handler)) = state.take_xim() else {
                    continue;
                };
                let xim_connected = xim_handler.connected;
                drop(state);

                let xim_filtered = ximc.filter_event(&event, &mut xim_handler);
                let xim_callback_event = xim_handler.last_callback_event.take();

                let mut state = self.0.borrow_mut();
                state.restore_xim(ximc, xim_handler);
                drop(state);

                if let Some(event) = xim_callback_event {
                    self.handle_xim_callback_event(event);
                }

                match xim_filtered {
                    Ok(handled) => {
                        if handled {
                            continue;
                        }
                        if xim_connected {
                            self.xim_handle_event(event);
                        } else {
                            self.handle_event(event);
                        }
                    }
                    Err(err) => {
                        // this might happen when xim server crashes on one of the events
                        // we do lose 1-2 keys when crash happens since there is no reliable way to get that info
                        // luckily, x11 sends us window not found error when xim server crashes upon further key press
                        // hence we fall back to handle_event
                        log::error!("XIMClientError: {}", err);
                        let mut state = self.0.borrow_mut();
                        state.take_xim();
                        drop(state);
                        self.handle_event(event);
                    }
                }
            }

            for x_window in windows_to_refresh {
                let window = self
                    .0
                    .borrow()
                    .windows
                    .get(&x_window)
                    .and_then(|window| window.is_mapped.then(|| window.window.clone()));
                if let Some(window) = window {
                    window.refresh(RequestFrameOptions {
                        require_presentation: true,
                        force_render: false,
                        signal_at: None,
                        signal_source: FrameRequestSource::NativeCallback,
                    });
                }
            }
        }
        Ok(())
    }

    pub fn enable_ime(&self) {
        let mut state = self.0.borrow_mut();
        if !state.has_xim() {
            return;
        }
        if !crate::fast::xim::is_handshake_complete(state.xim_handler.as_ref()) {
            return;
        }

        let Some((mut ximc, xim_handler)) = state.take_xim() else {
            return;
        };
        state.xim_spot = None;
        let mut ic_attributes = ximc
            .build_ic_attributes()
            .push(AttributeName::InputStyle, InputStyle::PREEDIT_CALLBACKS)
            .push(AttributeName::ClientWindow, xim_handler.window)
            .push(AttributeName::FocusWindow, xim_handler.window);

        let window_id = state.keyboard_focused_window;
        drop(state);
        if let Some(window_id) = window_id {
            let Some(window) = self.get_window(window_id) else {
                log::error!("Failed to get window for IME positioning");
                let mut state = self.0.borrow_mut();
                state.ximc = Some(ximc);
                state.xim_handler = Some(xim_handler);
                return;
            };
            if let Some(scaled_area) = window.get_ime_area() {
                ic_attributes =
                    ic_attributes.nested_list(xim::AttributeName::PreeditAttributes, |b| {
                        b.push(
                            xim::AttributeName::SpotLocation,
                            xim::Point {
                                x: u32::from(scaled_area.origin.x + scaled_area.size.width) as i16,
                                y: u32::from(scaled_area.origin.y + scaled_area.size.height) as i16,
                            },
                        );
                    });
            }
        }
        ximc.create_ic(xim_handler.im_id, ic_attributes.build())
            .ok();
        let mut state = self.0.borrow_mut();
        state.restore_xim(ximc, xim_handler);
    }

    pub fn reset_ime(&self) {
        let mut state = self.0.borrow_mut();
        state.composing = false;
        if !crate::fast::xim::is_handshake_complete(state.xim_handler.as_ref()) {
            return;
        }
        if let Some(mut ximc) = state.ximc.take() {
            if let Some(xim_handler) = state.xim_handler.as_ref() {
                ximc.reset_ic(xim_handler.im_id, xim_handler.ic_id).ok();
            } else {
                log::error!("bug: xim handler not set in reset_ime");
            }
            state.ximc = Some(ximc);
        }
    }

    pub(crate) fn get_window(&self, win: xproto::Window) -> Option<X11WindowStatePtr> {
        let state = self.0.borrow();
        let win = state
            .keyboard_focus_windows
            .get(&win)
            .copied()
            .unwrap_or(win);
        state
            .windows
            .get(&win)
            .map(|window_reference| window_reference.window.clone())
            .or_else(|| crate::fast::composition::x11::input_window(win))
    }

    fn handle_event(&self, event: Event) -> Option<()> {
        match event {
            Event::UnmapNotify(event) => {
                let mut state = self.0.borrow_mut();
                if let Some(window_ref) = state.windows.get_mut(&event.window) {
                    window_ref.is_mapped = false;
                }
                handle_visibility_changed(state, event.window);
            }
            Event::MapNotify(event) => {
                let mapped = {
                    let mut state = self.0.borrow_mut();
                    let mapped = state.windows.get_mut(&event.window).map(|window_ref| {
                        window_ref.is_mapped = true;
                        window_ref.window.clone()
                    });
                    handle_visibility_changed(state, event.window);
                    mapped
                };
                if let Some(window) = mapped {
                    window.focus_override_redirect_after_map();
                }
            }
            Event::VisibilityNotify(event) => {
                let mut state = self.0.borrow_mut();
                if let Some(window_ref) = state.windows.get_mut(&event.window) {
                    window_ref.last_visibility = event.state;
                }
                handle_visibility_changed(state, event.window);
            }
            Event::ClientMessage(event) => {
                let window = self.get_window(event.window)?;
                let [atom, arg1, arg2, arg3, arg4] = event.data.as_data32();
                let delete_window_atom = self.0.borrow().atoms.WM_DELETE_WINDOW;

                if atom == delete_window_atom {
                    if window.should_close() {
                        // window "x" button clicked by user
                        // Rest of the close logic is handled in drop_window()
                        window.close();
                    }
                    return Some(());
                }

                let mut state = self.0.borrow_mut();
                if atom == state.atoms._NET_WM_SYNC_REQUEST {
                    window.state.borrow_mut().last_sync_counter =
                        Some(x11rb::protocol::sync::Int64 {
                            lo: arg2,
                            hi: arg3 as i32,
                        })
                }

                if event.type_ == state.atoms.XdndEnter {
                    state.xdnd_state.other_window = atom;
                    if (arg1 & 0x1) == 0x1 {
                        state.xdnd_state.drag_type = xdnd_get_supported_atom(
                            &state.xcb_connection,
                            &state.atoms,
                            state.xdnd_state.other_window,
                        );
                    } else {
                        state.xdnd_state.drag_type =
                            xdnd_preferred_atom([arg2, arg3, arg4], &state.atoms);
                    }
                } else if event.type_ == state.atoms.XdndLeave {
                    let position = state.xdnd_state.position;
                    drop(state);
                    window
                        .handle_input(PlatformInput::FileDrop(FileDropEvent::Pending { position }));
                    window.handle_input(PlatformInput::FileDrop(FileDropEvent::Exited {}));
                    self.0.borrow_mut().xdnd_state = Xdnd::default();
                } else if event.type_ == state.atoms.XdndPosition {
                    // The pointer's root position is in the message (XDND: x in the high 16 bits
                    // of data.l[2], y in the low). Asking the X server where its pointer is went
                    // wrong under XWayland: for a drag from a Wayland app the compositor drives
                    // the drag and the X pointer stays where it was, so the drop landed on
                    // whatever was under that stale point and nothing took it.
                    let root = state.xcb_connection.setup().roots[state.x_root_index].root;
                    if let Ok(translated) = get_reply(
                        || "Failed to translate drag and drop position",
                        state.xcb_connection.translate_coordinates(
                            root,
                            event.window,
                            (arg2 >> 16) as i16,
                            (arg2 & 0xffff) as i16,
                        ),
                    ) {
                        // Device pixels, like the pointer events above, which divide the same way.
                        state.xdnd_state.position = Point::new(
                            px(translated.dst_x as f32 / state.scale_factor),
                            px(translated.dst_y as f32 / state.scale_factor),
                        );
                    }
                    if !state.xdnd_state.retrieved {
                        check_reply(
                            || "Failed to convert selection for drag and drop",
                            state.xcb_connection.convert_selection(
                                event.window,
                                state.atoms.XdndSelection,
                                state.xdnd_state.drag_type,
                                state.atoms.XDND_DATA,
                                arg3,
                            ),
                        )
                        .log_err();
                    }
                    xdnd_send_status(
                        &state.xcb_connection,
                        &state.atoms,
                        event.window,
                        state.xdnd_state.other_window,
                    );
                    let position = state.xdnd_state.position;
                    drop(state);
                    window
                        .handle_input(PlatformInput::FileDrop(FileDropEvent::Pending { position }));
                } else if event.type_ == state.atoms.XdndDrop {
                    xdnd_send_finished(
                        &state.xcb_connection,
                        &state.atoms,
                        event.window,
                        state.xdnd_state.other_window,
                    );
                    let position = state.xdnd_state.position;
                    drop(state);
                    window
                        .handle_input(PlatformInput::FileDrop(FileDropEvent::Submit { position }));
                    self.0.borrow_mut().xdnd_state = Xdnd::default();
                }
            }
            Event::SelectionNotify(event) => {
                let window = self.get_window(event.requestor)?;
                let state = self.0.borrow_mut();
                let reply = get_reply(
                    || "Failed to get XDND_DATA",
                    state.xcb_connection.get_property(
                        false,
                        event.requestor,
                        state.atoms.XDND_DATA,
                        AtomEnum::ANY,
                        0,
                        // In 32-bit units: room for thousands of paths, where 1024 cut a drop at 4 KB.
                        XDND_DATA_MAX_LONGS,
                    ),
                )
                .log_err();
                let Some(reply) = reply else {
                    return Some(());
                };
                if let Ok(file_list) = str::from_utf8(&reply.value) {
                    let paths = xdnd_dropped_paths(file_list);
                    let input = PlatformInput::FileDrop(FileDropEvent::Entered {
                        position: state.xdnd_state.position,
                        paths: gpui::ExternalPaths(paths),
                    });
                    drop(state);
                    window.handle_input(input);
                    self.0.borrow_mut().xdnd_state.retrieved = true;
                }
            }
            Event::ConfigureNotify(event) => {
                let bounds = Bounds {
                    origin: Point {
                        x: event.x.into(),
                        y: event.y.into(),
                    },
                    size: Size {
                        width: event.width.into(),
                        height: event.height.into(),
                    },
                };
                let window = self.get_window(event.window)?;
                window
                    .set_bounds(bounds)
                    .context("X11: Failed to set window bounds")
                    .log_err();
                self.0.borrow_mut().recheck_refresh_loop(event.window);
            }
            Event::PropertyNotify(event) => {
                let window = self.get_window(event.window)?;
                window
                    .property_notify(event)
                    .context("X11: Failed to handle property notify")
                    .log_err();
            }
            Event::FocusIn(event) => {
                let window = self.get_window(event.event)?;
                // CDXC:FocusRouting 2026-09-18 WHY:
                // Chromium can focus the parent en route to its own child; redirecting this notification to GPUI's keyboard child steals focus back from chat.
                // Only explicit GPUI activation and chrome-input handoffs may request keyboard focus.
                window.set_active(true);
                if event.event == window.x_window && event.mode != xproto::NotifyMode::GRAB {
                    window.focus_keyboard_window_after_activation(event.detail);
                }
                let mut state = self.0.borrow_mut();
                state.keyboard_focused_window = Some(window.x_window);
                if let Some(handler) = state.xim_handler.as_mut() {
                    handler.window = event.event;
                }
                drop(state);
                self.enable_ime();
            }
            Event::FocusOut(event) => {
                // CDXC:FocusRouting 2026-09-18 WHY:
                // A child focus window keeps embedded clients from receiving GPUI's keys merely because the pointer is over them; moving focus into a child does not deactivate the toplevel or its input method.
                // SEE-ALSO: window.rs owns the keyboard-focus child and selects its input events.
                if event.detail == xproto::NotifyDetail::INFERIOR {
                    return Some(());
                }
                let window = self.get_window(event.event)?;
                // The keyboard child losing focus to a sibling Chromium window is not app deactivation.
                // A real departure also sends FocusOut to the toplevel; using the child's event here re-fires chrome-input focus listeners during internal handoffs.
                if event.event == window.x_window {
                    window.set_active(false);
                }
                let mut state = self.0.borrow_mut();
                // Set last scroll values to `None` so that a large delta isn't created if scrolling is done outside the window (the valuator is global)
                reset_all_pointer_device_scroll_positions(&mut state.pointer_device_states);
                state.keyboard_focused_window = None;
                if let Some(compose_state) = state.compose_state.as_mut() {
                    compose_state.reset();
                }
                state.pre_edit_text.take();
                state.restore_cursor_after_hide();
                drop(state);
                self.reset_ime();
                window.handle_ime_delete();
            }
            Event::XkbNewKeyboardNotify(_) | Event::XkbMapNotify(_) => {
                let mut state = self.0.borrow_mut();
                // An X server that is going away (Xwayland aborting under its compositor) sends
                // a keymap change and then fails the keymap request; keep the old keymap so the
                // event loop goes on to see the closed connection and quit.
                let xkb_state = match xkb_state_from_device(
                    &state.xkb_context,
                    &state.xcb_connection,
                    state.xkb_device_id,
                ) {
                    Ok(xkb_state) => xkb_state,
                    Err(error) => {
                        log::warn!("keeping the previous X11 keyboard map: {error:#}");
                        return None;
                    }
                };
                state.xkb = xkb_state;
                drop(state);
                self.handle_keyboard_layout_change();
            }
            Event::XkbStateNotify(event) => {
                let mut state = self.0.borrow_mut();
                let old_layout = state.xkb.serialize_layout(STATE_LAYOUT_EFFECTIVE);
                let new_layout = u32::from(event.group);
                state.xkb.update_mask(
                    event.base_mods.into(),
                    event.latched_mods.into(),
                    event.locked_mods.into(),
                    event.base_group as u32,
                    event.latched_group as u32,
                    event.locked_group.into(),
                );
                let modifiers = modifiers_from_xkb(&state.xkb);
                let capslock = capslock_from_xkb(&state.xkb);
                if state.last_modifiers_changed_event == modifiers
                    && state.last_capslock_changed_event == capslock
                {
                    drop(state);
                } else {
                    let focused_window_id = state.keyboard_focused_window?;
                    state.modifiers = modifiers;
                    state.last_modifiers_changed_event = modifiers;
                    state.capslock = capslock;
                    state.last_capslock_changed_event = capslock;
                    drop(state);

                    let focused_window = self.get_window(focused_window_id)?;
                    focused_window.handle_input(PlatformInput::ModifiersChanged(
                        ModifiersChangedEvent {
                            modifiers,
                            capslock,
                        },
                    ));
                }

                if new_layout != old_layout {
                    self.handle_keyboard_layout_change();
                }
            }
            Event::KeyPress(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();

                let modifiers = modifiers_from_state(event.state);
                state.modifiers = modifiers;
                state.pre_key_char_down.take();
                let key_event_state = xkb_state_for_key_event(&state.xkb, event.state);

                let keystroke = {
                    let code = event.detail.into();
                    let mut keystroke = keystroke_from_xkb(&key_event_state, modifiers, code);
                    let keysym = key_event_state.key_get_one_sym(code);

                    if keysym.is_modifier_key() {
                        return Some(());
                    }

                    let mut still_composing = false;
                    if let Some(mut compose_state) = state.compose_state.take() {
                        compose_state.feed(keysym);
                        match compose_state.status() {
                            xkbc::Status::Composed => {
                                let had_pre_edit = state.pre_edit_text.take().is_some();
                                keystroke.key_char = compose_state.utf8();
                                if let Some(keysym) = compose_state.keysym() {
                                    keystroke.key = xkbc::keysym_get_name(keysym);
                                }
                                // CDXC:PlatformSupport 2026-10-18 SEE-ALSO: the Wayland compose path in wayland/client.rs closes the dead key's preedit before the composed KeyDown for the same reason (GitHub issue #256).
                                if had_pre_edit {
                                    drop(state);
                                    window.handle_ime_delete();
                                    state = self.0.borrow_mut();
                                }
                            }
                            xkbc::Status::Composing => {
                                still_composing = true;
                                keystroke.key_char = None;
                                state.pre_edit_text = compose_state
                                    .utf8()
                                    .or(keystroke_underlying_dead_key(keysym));
                                let pre_edit =
                                    state.pre_edit_text.clone().unwrap_or(String::default());
                                drop(state);
                                window.handle_ime_preedit(pre_edit);
                                state = self.0.borrow_mut();
                            }
                            xkbc::Status::Cancelled => {
                                let pre_edit = state.pre_edit_text.take();
                                compose_state.feed(keysym);
                                still_composing = compose_state.status() == xkbc::Status::Composing;
                                let new_pre_edit = if still_composing {
                                    compose_state
                                        .utf8()
                                        .or(keystroke_underlying_dead_key(keysym))
                                } else {
                                    keystroke_underlying_dead_key(keysym)
                                };
                                state.pre_edit_text = new_pre_edit.clone();
                                drop(state);
                                if let Some(pre_edit) = pre_edit {
                                    window.handle_ime_commit(pre_edit);
                                }
                                if let Some(current_key) = new_pre_edit {
                                    window.handle_ime_preedit(current_key);
                                }
                                state = self.0.borrow_mut();
                            }
                            _ => {}
                        }
                        state.compose_state = Some(compose_state);
                    }
                    if still_composing {
                        return Some(());
                    }
                    keystroke
                };
                drop(state);
                window.handle_input(PlatformInput::KeyDown(gpui::KeyDownEvent {
                    keystroke,
                    is_held: false,
                    prefer_character_input: false,
                }));
            }
            Event::KeyRelease(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();

                let modifiers = modifiers_from_state(event.state);
                state.modifiers = modifiers;
                let key_event_state = xkb_state_for_key_event(&state.xkb, event.state);

                let keystroke = {
                    let code = event.detail.into();
                    let keystroke = keystroke_from_xkb(&key_event_state, modifiers, code);
                    let keysym = key_event_state.key_get_one_sym(code);

                    if keysym.is_modifier_key() {
                        return Some(());
                    }

                    keystroke
                };
                drop(state);
                window.handle_input(PlatformInput::KeyUp(gpui::KeyUpEvent { keystroke }));
            }
            Event::XinputButtonPress(event) => {
                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))?;
                let mut state = self.0.borrow_mut();
                if state.supports_xinput_touch
                    && event
                        .flags
                        .contains(xinput::PointerEventFlags::POINTER_EMULATED)
                {
                    return Some(());
                }

                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;

                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                let position = crate::fast::composition::x11::pointer_position(
                    event.event,
                    position,
                    state.scale_factor,
                );

                if state.composing && state.ximc.is_some() {
                    drop(state);
                    self.reset_ime();
                    window.handle_ime_unmark();
                    state = self.0.borrow_mut();
                } else if let Some(text) = state.pre_edit_text.take() {
                    if let Some(compose_state) = state.compose_state.as_mut() {
                        compose_state.reset();
                    }
                    drop(state);
                    window.handle_ime_commit(text);
                    state = self.0.borrow_mut();
                }
                match button_or_scroll_from_event_detail(event.detail) {
                    Some(ButtonOrScroll::Button(button)) => {
                        let click_elapsed = state.last_click.elapsed();
                        if click_elapsed < DOUBLE_CLICK_INTERVAL
                            && state
                                .last_mouse_button
                                .is_some_and(|prev_button| prev_button == button)
                            && is_within_click_distance(state.last_location, position)
                        {
                            state.current_count += 1;
                        } else {
                            state.current_count = 1;
                        }

                        state.last_click = Instant::now();
                        state.last_mouse_button = Some(button);
                        state.last_location = position;
                        let current_count = state.current_count;

                        drop(state);
                        window.handle_input(PlatformInput::MouseDown(gpui::MouseDownEvent {
                            button,
                            position,
                            modifiers,
                            click_count: current_count,
                            first_mouse: false,
                        }));
                    }
                    Some(ButtonOrScroll::Scroll(direction)) => {
                        drop(state);
                        // Emulated scroll button presses are sent simultaneously with smooth scrolling XinputMotion events.
                        // Since handling those events does the scrolling, they are skipped here.
                        if !event
                            .flags
                            .contains(xinput::PointerEventFlags::POINTER_EMULATED)
                        {
                            let scroll_delta = match direction {
                                ScrollDirection::Up => Point::new(0.0, SCROLL_LINES),
                                ScrollDirection::Down => Point::new(0.0, -SCROLL_LINES),
                                ScrollDirection::Left => Point::new(SCROLL_LINES, 0.0),
                                ScrollDirection::Right => Point::new(-SCROLL_LINES, 0.0),
                            };
                            window.handle_input(PlatformInput::Scroll(make_scroll_wheel_event(
                                position,
                                scroll_delta,
                                modifiers,
                                false,
                                TouchPhase::Moved,
                            )));
                        }
                    }
                    None => {
                        log::error!("Unknown x11 button: {}", event.detail);
                    }
                }
            }
            Event::XinputButtonRelease(event) => {
                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))?;
                if self.0.borrow().supports_xinput_touch
                    && event
                        .flags
                        .contains(xinput::PointerEventFlags::POINTER_EMULATED)
                {
                    return Some(());
                }
                #[cfg(target_os = "linux")]
                if event.detail == 1 {
                    window.end_client_move();
                }
                let mut state = self.0.borrow_mut();
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;

                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                let position = crate::fast::composition::x11::pointer_position(
                    event.event,
                    position,
                    state.scale_factor,
                );
                match button_or_scroll_from_event_detail(event.detail) {
                    Some(ButtonOrScroll::Button(button)) => {
                        let click_count = state.current_count;
                        drop(state);
                        window.handle_input(PlatformInput::MouseUp(gpui::MouseUpEvent {
                            button,
                            position,
                            modifiers,
                            click_count,
                        }));
                    }
                    Some(ButtonOrScroll::Scroll(_)) => {}
                    None => {}
                }
            }
            Event::XinputMotion(event) => {
                crate::fast::event_age::event_came(event.time);
                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))?;
                if self.0.borrow().supports_xinput_touch
                    && event
                        .flags
                        .contains(xinput::PointerEventFlags::POINTER_EMULATED)
                {
                    return Some(());
                }
                // A move the window does itself (x11/window.rs `start_client_move`) takes the motion
                // until the left button is up; a release it never saw ends it here.
                #[cfg(target_os = "linux")]
                if pressed_button_from_mask(event.button_mask[0]) == Some(MouseButton::Left) {
                    if window.continue_client_move(event.root_x >> 16, event.root_y >> 16) {
                        return Some(());
                    }
                } else {
                    window.end_client_move();
                }
                let mut state = self.0.borrow_mut();
                state.restore_cursor_after_hide();
                if window.is_blocked() {
                    // We want to set the cursor to the default arrow
                    // when the window is blocked
                    let style = CursorStyle::Arrow;

                    let current_style = state
                        .cursor_styles
                        .get(&window.x_window)
                        .unwrap_or(&CursorStyle::Arrow);
                    if *current_style != style
                        && let Some(cursor) = state.get_cursor_icon(style)
                    {
                        state.cursor_styles.insert(window.x_window, style);
                        check_reply(
                            || "Failed to set cursor style",
                            state.xcb_connection.change_window_attributes(
                                window.x_window,
                                &ChangeWindowAttributesAux {
                                    cursor: Some(cursor),
                                    ..Default::default()
                                },
                            ),
                        )
                        .log_err();
                        state.xcb_connection.flush().log_err();
                    };
                }
                let pressed_button = pressed_button_from_mask(event.button_mask[0]);
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                let position = crate::fast::composition::x11::pointer_position(
                    event.event,
                    position,
                    state.scale_factor,
                );
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                drop(state);

                if event.valuator_mask[0] & 3 != 0 {
                    window.handle_input(PlatformInput::MouseMove(gpui::MouseMoveEvent {
                        position,
                        pressed_button,
                        modifiers,
                    }));
                }

                state = self.0.borrow_mut();
                if let Some(pointer) = state.pointer_device_states.get_mut(&event.sourceid) {
                    let scroll = get_scroll_delta_and_update_state(pointer, &event);
                    let touch_phase = finger_scroll_phase(pointer, scroll);
                    if touch_phase == TouchPhase::Started {
                        state.end_finger_scroll_when_quiet(event.sourceid, event.event, position);
                    }
                    drop(state);
                    if let Some((scroll_delta, precise)) = scroll {
                        window.handle_input(PlatformInput::Scroll(make_scroll_wheel_event(
                            position,
                            scroll_delta,
                            modifiers,
                            precise || touch_phase == TouchPhase::Ended,
                            touch_phase,
                        )));
                    } else if touch_phase == TouchPhase::Ended {
                        window.handle_input(PlatformInput::Scroll(make_scroll_wheel_event(
                            position,
                            Point::default(),
                            modifiers,
                            true,
                            touch_phase,
                        )));
                    }
                }
            }
            Event::XinputEnter(event) if event.mode == xinput::NotifyMode::NORMAL => {
                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))?;
                window.set_hovered(true);
                let mut state = self.0.borrow_mut();
                state.mouse_focused_window = Some(
                    crate::fast::composition::x11::pointer_window_id(event.event),
                );
                state.restore_cursor_after_hide();
            }
            Event::XinputLeave(event) if event.mode == xinput::NotifyMode::NORMAL => {
                crate::fast::event_age::event_came(event.time);
                let mut state = self.0.borrow_mut();

                // Set last scroll values to `None` so that a large delta isn't created if scrolling is done outside the window (the valuator is global)
                reset_all_pointer_device_scroll_positions(&mut state.pointer_device_states);
                let mut fingers_scrolled = false;
                for pointer in state.pointer_device_states.values_mut() {
                    fingers_scrolled |= pointer.fingers_scrolled.take().is_some();
                }
                state.mouse_focused_window = None;
                let pressed_button = pressed_button_from_mask(event.buttons[0]);
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                let position = crate::fast::composition::x11::pointer_position(
                    event.event,
                    position,
                    state.scale_factor,
                );
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                drop(state);

                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))?;
                if fingers_scrolled {
                    window.handle_input(PlatformInput::Scroll(make_scroll_wheel_event(
                        position,
                        Point::default(),
                        modifiers,
                        true,
                        TouchPhase::Ended,
                    )));
                }
                window.handle_input(PlatformInput::MouseExited(gpui::MouseExitEvent {
                    pressed_button,
                    position,
                    modifiers,
                }));
                window.set_hovered(false);
            }
            Event::XinputHierarchy(event) => {
                let mut state = self.0.borrow_mut();
                // Temporarily use `state.pointer_device_states` to only store pointers that still have valid scroll values.
                // Any change to a device invalidates its scroll values.
                for info in event.infos {
                    if is_pointer_device(info.type_) {
                        state.pointer_device_states.remove(&info.deviceid);
                    }
                }
                if let Some(pointer_device_states) = current_pointer_device_states(
                    &state.xcb_connection,
                    &state.pointer_device_states,
                ) {
                    state.pointer_device_states = pointer_device_states;
                }
            }
            Event::XinputDeviceChanged(event) => {
                let mut state = self.0.borrow_mut();
                if let Some(pointer) = state.pointer_device_states.get_mut(&event.sourceid) {
                    reset_pointer_device_scroll_positions(pointer);
                }
            }
            Event::XinputTouchBegin(event) => {
                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))?;
                let mut state = self.0.borrow_mut();
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                let position = crate::fast::composition::x11::pointer_position(
                    event.event,
                    position,
                    state.scale_factor,
                );
                let (touch_id, stale) = state.touch.start(
                    (event.sourceid, event.detail),
                    window.x_window,
                    window.clone(),
                    position,
                );
                drop(state);
                if let Some((stale_window, stale_touch)) = stale {
                    stale_window.handle_input(PlatformInput::Touch(stale_touch));
                }
                window.handle_input(PlatformInput::Touch(TouchEvent {
                    id: touch_id,
                    phase: TouchPhase::Started,
                    position,
                    predicted_position: None,
                    force: None,
                    timestamp: None,
                }));
            }
            Event::XinputTouchUpdate(event) => {
                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))?;
                let mut state = self.0.borrow_mut();
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                let position = crate::fast::composition::x11::pointer_position(
                    event.event,
                    position,
                    state.scale_factor,
                );
                let Some(contact) = state.touch.active.get_mut(&(event.sourceid, event.detail))
                else {
                    return Some(());
                };
                contact.last_position = position;
                let touch_id = contact.touch_id;
                drop(state);
                window.handle_input(PlatformInput::Touch(TouchEvent {
                    id: touch_id,
                    phase: TouchPhase::Moved,
                    position,
                    predicted_position: None,
                    force: None,
                    timestamp: None,
                }));
            }
            Event::XinputTouchEnd(event) => {
                let mut state = self.0.borrow_mut();
                let Some(contact) = state.touch.active.remove(&(event.sourceid, event.detail))
                else {
                    return Some(());
                };
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                let position = crate::fast::composition::x11::pointer_position(
                    event.event,
                    position,
                    state.scale_factor,
                );
                let window_alive = state.windows.contains_key(&contact.window_id);
                drop(state);
                let window = self
                    .get_window(event.event)
                    .or_else(|| crate::fast::composition::x11::pointer_window(event.event))
                    .or_else(|| window_alive.then_some(contact.window))?;
                window.handle_input(PlatformInput::Touch(TouchEvent {
                    id: contact.touch_id,
                    phase: TouchPhase::Ended,
                    position,
                    predicted_position: None,
                    force: None,
                    timestamp: None,
                }));
            }
            Event::XinputGesturePinchBegin(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                state.pinch_scale = 1.0;
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                drop(state);
                window.handle_input(PlatformInput::Pinch(gpui::PinchEvent {
                    position,
                    delta: 0.0,
                    modifiers,
                    phase: gpui::TouchPhase::Started,
                }));
            }
            Event::XinputGesturePinchUpdate(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                // scale is in FP16.16 format: divide by 65536 to get the float value
                let new_absolute_scale = event.scale as f32 / 65536.0;
                let previous_scale = state.pinch_scale;
                let zoom_delta = new_absolute_scale - previous_scale;
                state.pinch_scale = new_absolute_scale;
                drop(state);
                window.handle_input(PlatformInput::Pinch(gpui::PinchEvent {
                    position,
                    delta: zoom_delta,
                    modifiers,
                    phase: gpui::TouchPhase::Moved,
                }));
            }
            Event::XinputGesturePinchEnd(event) => {
                let window = self.get_window(event.event)?;
                let mut state = self.0.borrow_mut();
                state.pinch_scale = 1.0;
                let modifiers = modifiers_from_xinput_info(event.mods);
                state.modifiers = modifiers;
                let position = point(
                    px(event.event_x as f32 / u16::MAX as f32 / state.scale_factor),
                    px(event.event_y as f32 / u16::MAX as f32 / state.scale_factor),
                );
                drop(state);
                window.handle_input(PlatformInput::Pinch(gpui::PinchEvent {
                    position,
                    delta: 0.0,
                    modifiers,
                    phase: gpui::TouchPhase::Ended,
                }));
            }
            _ => {}
        };

        Some(())
    }

    fn handle_xim_callback_event(&self, event: XimCallbackEvent) {
        match event {
            XimCallbackEvent::XimXEvent(event) => {
                self.handle_event(event);
            }
            XimCallbackEvent::XimCommitEvent(window, text) => {
                self.xim_handle_commit(window, text);
            }
            XimCallbackEvent::XimPreeditEvent(window, text) => {
                self.xim_handle_preedit(window, text);
            }
        };
    }

    /// Tells the input method where the text caret is, when it moved since it was last told.
    ///
    /// An input method that composes in its own window (fcitx5 unless its "on the spot" style is
    /// on) never calls `xim_handle_preedit`, and only the terminal calls
    /// `invalidate_character_coordinates`, so every other text field left the spot at the window's
    /// origin and the suggestion list opened there. Asked right before a key is forwarded, any
    /// field that answers `bounds_for_range` gets its list beside the text.
    fn update_xim_spot(&self, x_window: xproto::Window) {
        if self.0.borrow().composing {
            return;
        }
        let Some(area) = self
            .get_window(x_window)
            .and_then(|window| window.get_ime_area())
        else {
            return;
        };
        let spot = xim::Point {
            x: u32::from(area.origin.x + area.size.width) as i16,
            y: u32::from(area.origin.y + area.size.height) as i16,
        };
        let mut state = self.0.borrow_mut();
        let told = Some((x_window, spot.x, spot.y));
        if state.xim_spot == told {
            return;
        }
        let Some((mut ximc, xim_handler)) = state.take_xim() else {
            return;
        };
        state.xim_spot = told;
        let ic_attributes = ximc
            .build_ic_attributes()
            .push(AttributeName::InputStyle, InputStyle::PREEDIT_CALLBACKS)
            .push(AttributeName::ClientWindow, x_window)
            .push(AttributeName::FocusWindow, x_window)
            .nested_list(AttributeName::PreeditAttributes, |b| {
                b.push(AttributeName::SpotLocation, spot);
            })
            .build();
        ximc.set_ic_values(xim_handler.im_id, xim_handler.ic_id, ic_attributes)
            .log_err();
        state.restore_xim(ximc, xim_handler);
    }

    fn xim_handle_event(&self, event: Event) -> Option<()> {
        if let Event::KeyPress(event) = &event {
            self.update_xim_spot(event.event);
        }
        match event {
            Event::KeyPress(event) | Event::KeyRelease(event) => {
                let mut state = self.0.borrow_mut();
                state.pre_key_char_down = Some(keystroke_from_xkb(
                    &state.xkb,
                    state.modifiers,
                    event.detail.into(),
                ));
                let (mut ximc, mut xim_handler) = state.take_xim()?;
                drop(state);
                xim_handler.window = event.event;
                ximc.forward_event(
                    xim_handler.im_id,
                    xim_handler.ic_id,
                    xim::ForwardEventFlag::empty(),
                    &event,
                )
                .context("X11: Failed to forward XIM event")
                .log_err();
                let mut state = self.0.borrow_mut();
                state.restore_xim(ximc, xim_handler);
                drop(state);
            }
            event => {
                self.handle_event(event);
            }
        }
        Some(())
    }

    fn xim_handle_commit(&self, window: xproto::Window, text: String) -> Option<()> {
        let Some(window) = self.get_window(window) else {
            log::error!("bug: Failed to get window for XIM commit");
            return None;
        };
        let mut state = self.0.borrow_mut();
        state.composing = false;
        drop(state);
        window.handle_ime_commit(text);
        Some(())
    }

    fn xim_handle_preedit(&self, window: xproto::Window, text: String) -> Option<()> {
        let Some(window) = self.get_window(window) else {
            log::error!("bug: Failed to get window for XIM preedit");
            return None;
        };

        let mut state = self.0.borrow_mut();
        let (mut ximc, xim_handler) = state.take_xim()?;
        state.xim_spot = None;
        state.composing = !text.is_empty();
        drop(state);
        window.handle_ime_preedit(text);

        if let Some(scaled_area) = window.get_ime_area() {
            let ic_attributes = ximc
                .build_ic_attributes()
                .push(
                    xim::AttributeName::InputStyle,
                    xim::InputStyle::PREEDIT_CALLBACKS,
                )
                .push(xim::AttributeName::ClientWindow, xim_handler.window)
                .push(xim::AttributeName::FocusWindow, xim_handler.window)
                .nested_list(xim::AttributeName::PreeditAttributes, |b| {
                    b.push(
                        xim::AttributeName::SpotLocation,
                        xim::Point {
                            x: u32::from(scaled_area.origin.x + scaled_area.size.width) as i16,
                            y: u32::from(scaled_area.origin.y + scaled_area.size.height) as i16,
                        },
                    );
                })
                .build();
            ximc.set_ic_values(xim_handler.im_id, xim_handler.ic_id, ic_attributes)
                .ok();
        }
        let mut state = self.0.borrow_mut();
        state.restore_xim(ximc, xim_handler);
        drop(state);
        Some(())
    }

    fn handle_keyboard_layout_change(&self) {
        let mut state = self.0.borrow_mut();
        let layout_idx = state.xkb.serialize_layout(STATE_LAYOUT_EFFECTIVE);
        let keymap = state.xkb.get_keymap();
        let layout_name = keymap.layout_get_name(layout_idx);
        if layout_name != state.keyboard_layout.name() {
            state.keyboard_layout = LinuxKeyboardLayout::new(layout_name.to_string().into());
            let callback = state
                .common
                .borrow_mut()
                .callbacks
                .keyboard_layout_change
                .take();
            if let Some(mut callback) = callback {
                drop(state);
                callback();
                state = self.0.borrow_mut();
                state.common.borrow_mut().callbacks.keyboard_layout_change = Some(callback);
            }
        }
    }
}

impl X11Client {
    pub(crate) fn compositor_name(&self) -> &'static str {
        "X11"
    }

    pub(crate) fn with_common<R>(&self, f: impl FnOnce(&mut LinuxCommon) -> R) -> R {
        let common = self.0.borrow().common.clone();
        f(&mut common.borrow_mut())
    }

    pub(crate) fn keyboard_layout(&self) -> Box<dyn PlatformKeyboardLayout> {
        let state = self.0.borrow();
        Box::new(state.keyboard_layout.clone())
    }

    pub(crate) fn keyboard_mapper(&self) -> LinuxKeyboardMapper {
        LinuxKeyboardMapper::new(&self.0.borrow().xkb)
    }

    pub(crate) fn displays(&self) -> Vec<Rc<dyn PlatformDisplay>> {
        let state = self.0.borrow();
        let setup = state.xcb_connection.setup();
        setup
            .roots
            .iter()
            .enumerate()
            .filter_map(|(root_id, _)| {
                Some(Rc::new(
                    X11Display::new(&state.xcb_connection, state.scale_factor, root_id).ok()?,
                ) as Rc<dyn PlatformDisplay>)
            })
            .collect()
    }

    pub(crate) fn primary_display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        let state = self.0.borrow();
        X11Display::new(
            &state.xcb_connection,
            state.scale_factor,
            state.x_root_index,
        )
        .log_err()
        .map(|display| Rc::new(display) as Rc<dyn PlatformDisplay>)
    }

    #[cfg(feature = "screen-capture")]
    pub(crate) fn is_screen_capture_supported(&self) -> bool {
        true
    }

    #[cfg(feature = "screen-capture")]
    pub(crate) fn screen_capture_sources(
        &self,
    ) -> futures::channel::oneshot::Receiver<anyhow::Result<Vec<Rc<dyn gpui::ScreenCaptureSource>>>>
    {
        let foreground_executor = self.0.borrow().common.borrow().foreground_executor.clone();
        gpui::scap_screen_capture::scap_screen_sources(&foreground_executor)
    }

    pub(crate) fn open_window(
        &self,
        handle: AnyWindowHandle,
        params: WindowParams,
    ) -> anyhow::Result<Box<dyn PlatformWindow>> {
        let mut state = self.0.borrow_mut();
        #[cfg(target_os = "linux")]
        let explicit_parent = params.x11_parent;
        #[cfg(not(target_os = "linux"))]
        let explicit_parent: Option<AnyWindowHandle> = None;
        // CDXC:PlatformSupport 2026-09-24 WHY:
        // Deferred dialogs and hidden pickers must retain their owner even when a CEF child or a closing menu has keyboard focus, so an explicit owner is never swapped for the focused window.
        // CDXC:PlatformSupport 2026-11-14 WHY:
        // An owner that closed before the window opened (a deferred open, a menu opened from a window that went away) failed the whole open, and Ghostex showed "X11 transient owner is no longer open" as a failed card in the chat. Such a window now opens with no owner, which is what the request would have got with none; it still never borrows the focused window. Supersedes the 2026-09-24 note's "a stale explicit owner is an error".
        let parent_window = if let Some(parent) = explicit_parent {
            let owner = state
                .windows
                .values()
                .find(|window| window.handle().window_id() == parent.window_id())
                .map(|window| window.window.clone());
            if owner.is_none() {
                log::warn!("x11: a window's owner closed before it opened; opening it without one");
            }
            owner
        } else {
            state
                .keyboard_focused_window
                .and_then(|focused_window| state.windows.get(&focused_window))
                .map(|w| w.window.clone())
        };
        let x_window = state
            .xcb_connection
            .generate_id()
            .context("X11: Failed to generate window ID")?;

        let xcb_connection = state.xcb_connection.clone();
        let client_side_decorations_supported = state.client_side_decorations_supported;
        let x_root_index = state.x_root_index;
        let atoms = state.atoms;
        let scale_factor = state.scale_factor;
        let appearance = state.common.borrow().appearance;
        let compositor_gpu = state.compositor_gpu.take();
        let supports_xinput_touch = state.supports_xinput_touch;
        let supports_xinput_gestures = state.supports_xinput_gestures;
        let is_bgr = state
            .resource_database
            .get_string("Xft.rgba", "Xft.Rgba")
            .is_some_and(|v| v.eq_ignore_ascii_case("bgr"));
        let window = X11Window::new(
            handle,
            X11ClientStatePtr(Rc::downgrade(&self.0)),
            state.common.borrow().foreground_executor.clone(),
            state.gpu_context.clone(),
            compositor_gpu,
            params,
            &xcb_connection,
            client_side_decorations_supported,
            x_root_index,
            x_window,
            &atoms,
            scale_factor,
            appearance,
            parent_window,
            supports_xinput_touch,
            supports_xinput_gestures,
            is_bgr,
        )?;
        check_reply(
            || "Failed to set XdndAware property",
            state.xcb_connection.change_property32(
                xproto::PropMode::REPLACE,
                x_window,
                state.atoms.XdndAware,
                xproto::AtomEnum::ATOM,
                &[5],
            ),
        )
        .log_err();
        xcb_flush(&state.xcb_connection);

        let window_ref = WindowRef {
            window: window.0.clone(),
            refresh_state: None,
            last_visibility: Visibility::UNOBSCURED,
            is_mapped: false,
        };

        state
            .keyboard_focus_windows
            .insert(window.0.state.borrow().keyboard_focus_window, x_window);
        state.windows.insert(x_window, window_ref);
        Ok(Box::new(window))
    }

    pub(crate) fn set_cursor_style(&self, style: CursorStyle) {
        let mut state = self.0.borrow_mut();
        let Some(focused_window) = state.mouse_focused_window else {
            return;
        };
        let current_style = state
            .cursor_styles
            .get(&focused_window)
            .unwrap_or(&CursorStyle::Arrow);

        let window = state
            .mouse_focused_window
            .and_then(|w| state.windows.get(&w));

        let should_change = *current_style != style
            && (window.is_none() || window.is_some_and(|w| !w.is_blocked()));

        if !should_change {
            return;
        }

        state.cursor_styles.insert(focused_window, style);

        // Don't clobber the invisible cursor; restore reads back from `cursor_styles`.
        if state.cursor_hidden_window == Some(focused_window) {
            return;
        }

        let Some(cursor) = state.get_cursor_icon(style) else {
            return;
        };

        check_reply(
            || "Failed to set cursor style",
            state.xcb_connection.change_window_attributes(
                focused_window,
                &ChangeWindowAttributesAux {
                    cursor: Some(cursor),
                    ..Default::default()
                },
            ),
        )
        .log_err();
        state.xcb_connection.flush().log_err();
    }

    pub(crate) fn hide_cursor_until_mouse_moves(&self) {
        self.0.borrow_mut().hide_cursor_until_mouse_moves();
    }

    pub(crate) fn is_cursor_visible(&self) -> bool {
        self.0.borrow().cursor_hidden_window.is_none()
    }

    pub(crate) fn open_uri(&self, uri: &str) {
        open_uri_internal(
            self.with_common(|c| c.background_executor.clone()),
            uri,
            None,
            self.graphical_environment(),
        );
    }

    pub(crate) fn reveal_path(&self, path: PathBuf) {
        reveal_path_internal(
            self.with_common(|c| c.background_executor.clone()),
            path,
            None,
            self.graphical_environment(),
        );
    }

    pub(crate) fn write_to_primary(&self, item: gpui::ClipboardItem) {
        let state = self.0.borrow_mut();
        state
            .clipboard
            .set_item(
                &item,
                clipboard::ClipboardKind::Primary,
                clipboard::WaitConfig::None,
            )
            .context("X11 Failed to write to clipboard (primary)")
            .log_with_level(log::Level::Debug);
    }

    pub(crate) fn write_to_clipboard(&self, item: gpui::ClipboardItem) {
        let state = self.0.borrow();
        state
            .clipboard
            .set_item(
                &item,
                clipboard::ClipboardKind::Clipboard,
                clipboard::WaitConfig::None,
            )
            .context("X11: Failed to write to clipboard (clipboard)")
            .log_with_level(log::Level::Debug);
    }

    pub(crate) fn read_from_primary(&self) -> Option<gpui::ClipboardItem> {
        let state = self.0.borrow();
        state
            .clipboard
            .get_any(clipboard::ClipboardKind::Primary)
            .context("X11: Failed to read from clipboard (primary)")
            .log_with_level(log::Level::Debug)
    }

    pub(crate) fn read_from_primary_async(
        &self,
    ) -> Task<Result<Option<ClipboardItem>, ClipboardReadError>> {
        let state = self.0.borrow();
        let reader = state.clipboard.reader();
        let background = state.common.borrow().background_executor.clone();
        background.spawn(async move {
            Ok(reader
                .get_any(clipboard::ClipboardKind::Primary)
                .context("X11: Failed to read from clipboard (primary)")
                .log_with_level(log::Level::Debug))
        })
    }

    pub(crate) fn read_from_clipboard(&self) -> Option<gpui::ClipboardItem> {
        let state = self.0.borrow();
        state
            .clipboard
            .get_any(clipboard::ClipboardKind::Clipboard)
            .context("X11: Failed to read from clipboard (clipboard)")
            .log_with_level(log::Level::Debug)
    }

    pub(crate) fn read_from_clipboard_async(
        &self,
    ) -> Task<Result<Option<ClipboardItem>, ClipboardReadError>> {
        let state = self.0.borrow();
        let reader = state.clipboard.reader();
        let background = state.common.borrow().background_executor.clone();
        background.spawn(async move {
            Ok(reader
                .get_any(clipboard::ClipboardKind::Clipboard)
                .context("X11: Failed to read from clipboard (clipboard)")
                .log_with_level(log::Level::Debug))
        })
    }

    pub(crate) fn active_window(&self) -> Option<AnyWindowHandle> {
        let state = self.0.borrow();
        state.keyboard_focused_window.and_then(|focused_window| {
            state
                .windows
                .get(&focused_window)
                .map(|window| window.handle())
        })
    }

    pub(crate) fn window_stack(&self) -> Option<Vec<AnyWindowHandle>> {
        let state = self.0.borrow();
        let root = state.xcb_connection.setup().roots[state.x_root_index].root;

        let reply = state
            .xcb_connection
            .get_property(
                false,
                root,
                state.atoms._NET_CLIENT_LIST_STACKING,
                xproto::AtomEnum::WINDOW,
                0,
                u32::MAX,
            )
            .ok()?
            .reply()
            .ok()?;

        let window_ids = reply
            .value
            .chunks_exact(4)
            .filter_map(|chunk| chunk.try_into().ok().map(u32::from_ne_bytes))
            .collect::<Vec<xproto::Window>>();

        let mut handles = Vec::new();

        // We need to reverse, since _NET_CLIENT_LIST_STACKING has
        // a back-to-front order.
        // See: https://specifications.freedesktop.org/wm-spec/1.3/ar01s03.html
        for window_ref in window_ids
            .iter()
            .rev()
            .filter_map(|&win| state.windows.get(&win))
        {
            handles.push(window_ref.handle());
        }

        Some(handles)
    }

    pub(crate) fn window_identifier(
        &self,
    ) -> impl Future<Output = Option<WindowIdentifier>> + Send + 'static {
        let state = self.0.borrow();
        state
            .keyboard_focused_window
            .and_then(|focused_window| state.windows.get(&focused_window))
            .map(|window| window.window.x_window as u64)
            .map(|x_window| std::future::ready(Some(WindowIdentifier::from_xid(x_window))))
            .unwrap_or(std::future::ready(None))
    }
}

impl X11ClientState {
    fn has_xim(&self) -> bool {
        self.ximc.is_some() && self.xim_handler.is_some()
    }

    fn take_xim(&mut self) -> Option<(X11rbClient<Rc<XCBConnection>>, XimHandler)> {
        let ximc = self
            .ximc
            .take()
            .ok_or(anyhow!("bug: XIM connection not set"))
            .log_err()?;
        if let Some(xim_handler) = self.xim_handler.take() {
            Some((ximc, xim_handler))
        } else {
            self.ximc = Some(ximc);
            log::error!("bug: XIM handler not set");
            None
        }
    }

    fn restore_xim(&mut self, ximc: X11rbClient<Rc<XCBConnection>>, xim_handler: XimHandler) {
        self.ximc = Some(ximc);
        self.xim_handler = Some(xim_handler);
    }

    fn update_refresh_loop(&mut self, x_window: xproto::Window) {
        let Some(window_ref) = self.windows.get_mut(&x_window) else {
            return;
        };
        let is_visible = window_ref.visibility().is_visible();
        match (is_visible, window_ref.refresh_state.take()) {
            (false, refresh_state @ Some(RefreshState::Hidden { .. }))
            | (false, refresh_state @ None)
            | (true, refresh_state @ Some(RefreshState::PeriodicRefresh { .. })) => {
                window_ref.refresh_state = refresh_state;
            }
            (
                false,
                Some(RefreshState::PeriodicRefresh {
                    refresh_rate,
                    event_loop_token,
                    ..
                }),
            ) => {
                self.loop_handle.remove(event_loop_token);
                window_ref.refresh_state = Some(RefreshState::Hidden { refresh_rate });
            }
            (true, Some(RefreshState::Hidden { refresh_rate })) => {
                let refresh_rate =
                    query_window_refresh_rate(&self.xcb_connection, self.x_root_index, x_window)
                        .unwrap_or(refresh_rate);
                let event_loop_token = self.start_refresh_loop(x_window, refresh_rate);
                let Some(window_ref) = self.windows.get_mut(&x_window) else {
                    return;
                };
                window_ref.refresh_state = Some(RefreshState::PeriodicRefresh {
                    refresh_rate,
                    event_loop_token,
                    last_checked: Instant::now(),
                });
            }
            (true, None) => {
                let refresh_rate =
                    query_window_refresh_rate(&self.xcb_connection, self.x_root_index, x_window)
                        .unwrap_or_else(|| {
                            log::error!(
                                "Failed to get screen mode info from xrandr, \
                                defaulting to 60hz refresh rate."
                            );
                            Duration::from_micros(1_000_000 / 60)
                        });

                let event_loop_token = self.start_refresh_loop(x_window, refresh_rate);
                let Some(window_ref) = self.windows.get_mut(&x_window) else {
                    return;
                };
                window_ref.refresh_state = Some(RefreshState::PeriodicRefresh {
                    refresh_rate,
                    event_loop_token,
                    last_checked: Instant::now(),
                });
            }
        }
    }

    fn recheck_refresh_loop(&mut self, x_window: xproto::Window) {
        let current = match self
            .windows
            .get_mut(&x_window)
            .and_then(|window_ref| window_ref.refresh_state.as_mut())
        {
            Some(RefreshState::PeriodicRefresh {
                refresh_rate,
                last_checked,
                ..
            }) => {
                if last_checked.elapsed() < Duration::from_secs(1) {
                    return;
                }
                *last_checked = Instant::now();
                *refresh_rate
            }
            _ => return,
        };
        let Some(new_rate) =
            query_window_refresh_rate(&self.xcb_connection, self.x_root_index, x_window)
        else {
            return;
        };
        if current.abs_diff(new_rate) < Duration::from_micros(200) {
            return;
        }
        let Some(window_ref) = self.windows.get_mut(&x_window) else {
            return;
        };
        if let Some(RefreshState::PeriodicRefresh {
            event_loop_token, ..
        }) = window_ref.refresh_state.take()
        {
            self.loop_handle.remove(event_loop_token);
        }
        let event_loop_token = self.start_refresh_loop(x_window, new_rate);
        if let Some(window_ref) = self.windows.get_mut(&x_window) {
            window_ref.refresh_state = Some(RefreshState::PeriodicRefresh {
                refresh_rate: new_rate,
                event_loop_token,
                last_checked: Instant::now(),
            });
        }
    }

    fn end_finger_scroll_when_quiet(
        &self,
        device: xinput::DeviceId,
        x_window: xproto::Window,
        position: Point<Pixels>,
    ) {
        let this = self.this.clone();
        self.loop_handle
            .insert_source(
                calloop::timer::Timer::from_duration(FINGERS_LOST),
                move |_, (), _| {
                    let Some(client) = this.get_client() else {
                        return calloop::timer::TimeoutAction::Drop;
                    };
                    // While a frame took long, the fingers' next events may have been waiting.
                    let xcb_connection = client.0.borrow().xcb_connection.clone();
                    client.process_x11_events(&xcb_connection).log_err();

                    let mut state = client.0.borrow_mut();
                    let modifiers = state.modifiers;
                    let Some(pointer) = state.pointer_device_states.get_mut(&device) else {
                        return calloop::timer::TimeoutAction::Drop;
                    };
                    let Some(last) = pointer.fingers_scrolled else {
                        return calloop::timer::TimeoutAction::Drop;
                    };
                    if last.elapsed() < FINGERS_LOST {
                        return calloop::timer::TimeoutAction::ToInstant(last + FINGERS_LOST);
                    }
                    pointer.fingers_scrolled = None;
                    drop(state);
                    if let Some(window) = client
                        .get_window(x_window)
                        .or_else(|| crate::fast::composition::x11::pointer_window(x_window))
                    {
                        window.handle_input(PlatformInput::Scroll(make_scroll_wheel_event(
                            position,
                            Point::default(),
                            modifiers,
                            true,
                            TouchPhase::Ended,
                        )));
                    }
                    calloop::timer::TimeoutAction::Drop
                },
            )
            .map_err(|err| anyhow!("Failed to initialize finger scroll timer: {err:?}"))
            .log_err();
    }

    #[must_use]
    fn start_refresh_loop(
        &self,
        x_window: xproto::Window,
        refresh_rate: Duration,
    ) -> RegistrationToken {
        self.loop_handle
            .insert_source(calloop::timer::Timer::immediate(), {
                let this = self.this.clone();
                move |mut instant, (), _| {
                    let Some(client) = this.get_client() else {
                        return calloop::timer::TimeoutAction::Drop;
                    };
                    let xcb_connection = {
                        let mut state = client.0.borrow_mut();
                        let xcb_connection = state.xcb_connection.clone();
                        if let Some(window) = state.windows.get_mut(&x_window) {
                            let window = window.window.clone();
                            drop(state);
                            window.refresh(RequestFrameOptions {
                                require_presentation: false,
                                force_render: false,
                                signal_at: PlatformFrameSignal::capture(|| instant),
                                signal_source: FrameRequestSource::LocalSchedule,
                            });
                        }
                        xcb_connection
                    };
                    client.process_x11_events(&xcb_connection).log_err();

                    // Take into account that some frames have been skipped
                    let now = Instant::now();
                    while instant < now {
                        instant += refresh_rate;
                    }
                    calloop::timer::TimeoutAction::ToInstant(instant)
                }
            })
            .expect("Failed to initialize window refresh timer")
    }

    fn get_cursor_icon(&mut self, style: CursorStyle) -> Option<xproto::Cursor> {
        if let Some(cursor) = self.cursor_cache.get(&style) {
            return *cursor;
        }

        let result = 'outer: {
            let mut errors = String::new();
            let cursor_icon_names = cursor_style_to_icon_names(style);
            for cursor_icon_name in cursor_icon_names {
                match self
                    .cursor_handle
                    .load_cursor(&self.xcb_connection, cursor_icon_name)
                {
                    Ok(loaded_cursor) => {
                        if loaded_cursor != x11rb::NONE {
                            break 'outer Ok(loaded_cursor);
                        }
                    }
                    Err(err) => {
                        errors.push_str(&err.to_string());
                        errors.push('\n');
                    }
                }
            }
            if errors.is_empty() {
                Err(anyhow!(
                    "errors while loading cursor icons {:?}:\n{}",
                    cursor_icon_names,
                    errors
                ))
            } else {
                Err(anyhow!("did not find cursor icons {:?}", cursor_icon_names))
            }
        };

        let cursor = match result {
            Ok(cursor) => Some(cursor),
            Err(err) => {
                match self
                    .cursor_handle
                    .load_cursor(&self.xcb_connection, DEFAULT_CURSOR_ICON_NAME)
                {
                    Ok(default) => {
                        log_cursor_icon_warning(err.context(format!(
                            "X11: error loading cursor icon, falling back on default icon '{}'",
                            DEFAULT_CURSOR_ICON_NAME
                        )));
                        Some(default)
                    }
                    Err(default_err) => {
                        log_cursor_icon_warning(err.context(default_err).context(format!(
                            "X11: error loading default cursor fallback '{}'",
                            DEFAULT_CURSOR_ICON_NAME
                        )));
                        None
                    }
                }
            }
        };

        self.cursor_cache.insert(style, cursor);
        cursor
    }

    /// Loads the cursors again when the desktop's cursor theme or size changed since they were
    /// loaded. x11rb's cursor handle reads both once, so after a live scale change
    /// (`set_x11_scale_factor`) every cursor kept the size of the launch scale: a GNOME session
    /// that started on a 200% screen kept a 48px pointer on its 100% screen, where the desktop had
    /// rewritten `Xcursor.size` and `Xft.dpi` to 24px and 96. The cursors now match what a
    /// launch at the new scale would load.
    fn reload_cursors_if_desktop_changed(&mut self) {
        let resource_database =
            match x11rb::resource_manager::new_from_default(&*self.xcb_connection) {
                Ok(resource_database) => resource_database,
                Err(error) => {
                    log::warn!("X11: could not read the resource database again: {error}");
                    return;
                }
            };
        let Some(screen) = self.xcb_connection.setup().roots.get(self.x_root_index) else {
            return;
        };
        let settings = X11CursorSettings::read(&resource_database, screen);
        self.resource_database = resource_database;
        if settings == self.cursor_settings {
            return;
        }
        let Some(cursor_handle) = cursor::Handle::new(
            &*self.xcb_connection,
            self.x_root_index,
            &self.resource_database,
        )
        .map_err(anyhow::Error::from)
        .and_then(|cookie| cookie.reply().map_err(anyhow::Error::from))
        .context("X11: failed to reload the cursor theme")
        .log_err() else {
            return;
        };
        log::info!(
            "X11 cursor size changed from {} to {} (theme {:?})",
            self.cursor_settings.size,
            settings.size,
            settings.theme
        );
        self.cursor_handle = cursor_handle;
        self.cursor_settings = settings;

        let mut stale_cursors = self
            .cursor_cache
            .drain()
            .filter_map(|(_, cursor)| cursor)
            .collect::<Vec<_>>();
        let styled_windows = self
            .cursor_styles
            .iter()
            .map(|(x_window, style)| (*x_window, *style))
            .collect::<Vec<_>>();
        for (x_window, style) in styled_windows {
            // The hidden window gets its cursor back from the new cache when the mouse moves.
            if self.cursor_hidden_window == Some(x_window) {
                continue;
            }
            let Some(cursor) = self.get_cursor_icon(style) else {
                continue;
            };
            check_reply(
                || "Failed to set the reloaded cursor",
                self.xcb_connection.change_window_attributes(
                    x_window,
                    &ChangeWindowAttributesAux {
                        cursor: Some(cursor),
                        ..Default::default()
                    },
                ),
            )
            .log_err();
        }
        // A window still showing an old cursor keeps it alive on the server until it changes.
        stale_cursors.sort_unstable();
        stale_cursors.dedup();
        for cursor in stale_cursors {
            self.xcb_connection
                .free_cursor(cursor)
                .map(|cookie| cookie.ignore_error())
                .log_err();
        }
        self.xcb_connection.flush().log_err();
    }

    fn get_or_create_invisible_cursor(&mut self) -> Option<xproto::Cursor> {
        if let Some(cursor) = self.invisible_cursor_cache {
            return Some(cursor);
        }
        let cursor = create_invisible_cursor(&self.xcb_connection)
            .context("X11: error while creating invisible cursor")
            .log_err()?;
        self.invisible_cursor_cache = Some(cursor);
        Some(cursor)
    }

    fn hide_cursor_until_mouse_moves(&mut self) {
        if self.cursor_hidden_window.is_some() {
            return;
        }
        let Some(focused_window) = self.mouse_focused_window else {
            // No window to apply the per-window invisible cursor to.
            return;
        };
        let Some(invisible_cursor) = self.get_or_create_invisible_cursor() else {
            return;
        };
        check_reply(
            || "Failed to hide cursor",
            self.xcb_connection.change_window_attributes(
                focused_window,
                &ChangeWindowAttributesAux {
                    cursor: Some(invisible_cursor),
                    ..Default::default()
                },
            ),
        )
        .log_err();
        self.xcb_connection.flush().log_err();
        self.cursor_hidden_window = Some(focused_window);
    }

    fn restore_cursor_after_hide(&mut self) {
        let Some(hidden_window) = self.cursor_hidden_window.take() else {
            return;
        };
        let style = self
            .cursor_styles
            .get(&hidden_window)
            .copied()
            .unwrap_or(CursorStyle::Arrow);
        let Some(cursor) = self.get_cursor_icon(style) else {
            log::warn!(
                "X11: no cursor icon available to restore {:?} after hide; cursor may stay invisible",
                style
            );
            return;
        };
        check_reply(
            || "Failed to restore cursor style after hide",
            self.xcb_connection.change_window_attributes(
                hidden_window,
                &ChangeWindowAttributesAux {
                    cursor: Some(cursor),
                    ..Default::default()
                },
            ),
        )
        .log_err();
        self.xcb_connection.flush().log_err();
    }
}

// Adapted from:
// https://docs.rs/winit/0.29.11/src/winit/platform_impl/linux/x11/monitor.rs.html#103-111
pub fn mode_refresh_rate(mode: &randr::ModeInfo) -> Duration {
    if mode.dot_clock == 0 || mode.htotal == 0 || mode.vtotal == 0 {
        return Duration::from_millis(16);
    }

    let frame = f64::from(mode.htotal) * f64::from(mode.vtotal);
    let seconds = frame / f64::from(mode.dot_clock);
    if !seconds.is_finite() || seconds <= 0.0 {
        return Duration::from_millis(16);
    }
    let duration = Duration::from_secs_f64(seconds);
    log::info!(
        "Refreshing every {:.2}ms ({:.1}Hz)",
        seconds * 1_000.0,
        1.0 / seconds
    );
    duration
}

/// Returns the refresh interval of the active XRandR CRTC containing `x_window`'s centre,
/// falling back to the first active CRTC when window coordinates are outside every CRTC.
fn query_window_refresh_rate(
    xcb_connection: &XCBConnection,
    x_root_index: usize,
    x_window: xproto::Window,
) -> Option<Duration> {
    let root = xcb_connection.setup().roots.get(x_root_index)?.root;
    let screen_resources = get_reply(
        || "Failed to get screen resources",
        xcb_connection.randr_get_screen_resources_current(root),
    )
    .log_err()?;

    let centre = xcb_connection
        .get_geometry(x_window)
        .ok()
        .and_then(|cookie| cookie.reply().ok())
        .and_then(|geometry| {
            let origin = xcb_connection
                .translate_coordinates(x_window, root, 0, 0)
                .ok()?
                .reply()
                .ok()?;
            Some((
                i32::from(origin.dst_x) + i32::from(geometry.width) / 2,
                i32::from(origin.dst_y) + i32::from(geometry.height) / 2,
            ))
        });

    let mut first_active = None;
    for crtc in &screen_resources.crtcs {
        let Some(crtc_info) = xcb_connection
            .randr_get_crtc_info(*crtc, screen_resources.config_timestamp)
            .ok()
            .and_then(|cookie| cookie.reply().ok())
        else {
            continue;
        };
        if crtc_info.mode == 0 {
            continue;
        }
        let Some(mode_info) = screen_resources
            .modes
            .iter()
            .find(|mode| mode.id == crtc_info.mode)
        else {
            continue;
        };
        let interval = mode_refresh_rate(mode_info);
        first_active.get_or_insert(interval);
        if let Some((centre_x, centre_y)) = centre {
            let inside_x = (i32::from(crtc_info.x)
                ..i32::from(crtc_info.x) + i32::from(crtc_info.width))
                .contains(&centre_x);
            let inside_y = (i32::from(crtc_info.y)
                ..i32::from(crtc_info.y) + i32::from(crtc_info.height))
                .contains(&centre_y);
            if inside_x && inside_y {
                return Some(interval);
            }
        }
    }
    first_active
}

/// Applies a mapped/obscured change to the refresh loop and reports the
/// resulting visibility to the window. Consumes the client borrow because the
/// visibility callback re-enters GPUI.
fn handle_visibility_changed(mut state: RefMut<'_, X11ClientState>, x_window: xproto::Window) {
    state.update_refresh_loop(x_window);
    let Some(window_ref) = state.windows.get(&x_window) else {
        return;
    };
    let visibility = window_ref.visibility();
    let window = window_ref.window.clone();
    drop(state);
    window.set_visibility(visibility);
}

fn fp3232_to_f32(value: xinput::Fp3232) -> f32 {
    value.integral as f32 + value.frac as f32 / u32::MAX as f32
}

fn detect_compositor_gpu(
    xcb_connection: &XCBConnection,
    screen: &xproto::Screen,
) -> Option<CompositorGpuHint> {
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::MetadataExt;

    xcb_connection
        .extension_information(dri3::X11_EXTENSION_NAME)
        .ok()??;

    let reply = dri3::open(xcb_connection, screen.root, 0)
        .ok()?
        .reply()
        .ok()?;
    let fd = reply.device_fd;

    let path = format!("/proc/self/fd/{}", fd.as_raw_fd());
    let metadata = std::fs::metadata(&path).ok()?;

    crate::linux::compositor_gpu_hint_from_dev_t(metadata.rdev())
}

fn check_compositor_present(xcb_connection: &XCBConnection, root: xproto::Window) -> bool {
    // Method 1: Check for _NET_WM_CM_S{root}
    let atom_name = format!("_NET_WM_CM_S{}", root);
    let atom1 = get_reply(
        || format!("Failed to intern {atom_name}"),
        xcb_connection.intern_atom(false, atom_name.as_bytes()),
    );
    let method1 = match atom1.log_with_level(Level::Debug) {
        Some(reply) if reply.atom != x11rb::NONE => {
            let atom = reply.atom;
            get_reply(
                || format!("Failed to get {atom_name} owner"),
                xcb_connection.get_selection_owner(atom),
            )
            .map(|reply| reply.owner != 0)
            .log_with_level(Level::Debug)
            .unwrap_or(false)
        }
        _ => false,
    };

    // Method 2: Check for _NET_WM_CM_OWNER
    let atom_name = "_NET_WM_CM_OWNER";
    let atom2 = get_reply(
        || format!("Failed to intern {atom_name}"),
        xcb_connection.intern_atom(false, atom_name.as_bytes()),
    );
    let method2 = match atom2.log_with_level(Level::Debug) {
        Some(reply) if reply.atom != x11rb::NONE => {
            let atom = reply.atom;
            get_reply(
                || format!("Failed to get {atom_name}"),
                xcb_connection.get_property(false, root, atom, xproto::AtomEnum::WINDOW, 0, 1),
            )
            .map(|reply| reply.value_len > 0)
            .unwrap_or(false)
        }
        _ => return false,
    };

    // Method 3: Check for _NET_SUPPORTING_WM_CHECK
    let atom_name = "_NET_SUPPORTING_WM_CHECK";
    let atom3 = get_reply(
        || format!("Failed to intern {atom_name}"),
        xcb_connection.intern_atom(false, atom_name.as_bytes()),
    );
    let method3 = match atom3.log_with_level(Level::Debug) {
        Some(reply) if reply.atom != x11rb::NONE => {
            let atom = reply.atom;
            get_reply(
                || format!("Failed to get {atom_name}"),
                xcb_connection.get_property(false, root, atom, xproto::AtomEnum::WINDOW, 0, 1),
            )
            .map(|reply| reply.value_len > 0)
            .unwrap_or(false)
        }
        _ => return false,
    };

    log::debug!(
        "Compositor detection: _NET_WM_CM_S?={}, _NET_WM_CM_OWNER={}, _NET_SUPPORTING_WM_CHECK={}",
        method1,
        method2,
        method3
    );

    method1 || method2 || method3
}

fn check_gtk_frame_extents_supported(
    xcb_connection: &XCBConnection,
    atoms: &XcbAtoms,
    root: xproto::Window,
) -> bool {
    let Some(supported_atoms) = get_reply(
        || "Failed to get _NET_SUPPORTED",
        xcb_connection.get_property(
            false,
            root,
            atoms._NET_SUPPORTED,
            xproto::AtomEnum::ATOM,
            0,
            1024,
        ),
    )
    .log_with_level(Level::Debug) else {
        return false;
    };

    let supported_atom_ids: Vec<u32> = supported_atoms
        .value
        .chunks_exact(4)
        .filter_map(|chunk| chunk.try_into().ok().map(u32::from_ne_bytes))
        .collect();

    supported_atom_ids.contains(&atoms._GTK_FRAME_EXTENTS)
}

const XDND_DATA_MAX_LONGS: u32 = 1 << 20;

/// The drag types GPUI reads, best first: `text/uri-list` names files exactly, the text types
/// only by convention.
fn xdnd_supported_atoms_by_preference(atoms: &XcbAtoms) -> [u32; 6] {
    [
        atoms.TextUriList,
        atoms.TEXT_PLAIN_UTF8,
        atoms.UTF8_STRING,
        atoms.TEXT_PLAIN,
        atoms.STRING,
        atoms.TEXT,
    ]
}

/// The type to ask the source for, by GPUI's preference rather than the source's order: file
/// managers (Nautilus) list a plain-text type before `text/uri-list`, and asking for that one
/// returned bare paths that no longer parsed as URLs, so every drop came in empty.
fn xdnd_preferred_atom(offered: impl IntoIterator<Item = u32>, atoms: &XcbAtoms) -> u32 {
    let offered: SmallVec<[u32; 8]> = offered.into_iter().collect();
    xdnd_supported_atoms_by_preference(atoms)
        .into_iter()
        .find(|atom| *atom != 0 && offered.contains(atom))
        .unwrap_or(0)
}

/// The files a drop names: `file://` URIs (`text/uri-list`, comments skipped) or, from a source
/// that only offers text, absolute paths one per line.
fn xdnd_dropped_paths(file_list: &str) -> SmallVec<[PathBuf; 2]> {
    file_list
        .lines()
        .map(|line| {
            line.trim_matches(|character: char| character.is_whitespace() || character == '\0')
        })
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .filter_map(|line| {
            if line.starts_with('/') {
                return Some(PathBuf::from(line));
            }
            let url = Url::parse(line).log_err()?;
            match url.to_file_path() {
                Ok(path) => Some(path),
                Err(()) => {
                    log::error!("Failed turn {url:?} into a file path");
                    None
                }
            }
        })
        .collect()
}

fn xdnd_get_supported_atom(
    xcb_connection: &XCBConnection,
    supported_atoms: &XcbAtoms,
    target: xproto::Window,
) -> u32 {
    if let Some(reply) = get_reply(
        || "Failed to get XDnD supported atoms",
        xcb_connection.get_property(
            false,
            target,
            supported_atoms.XdndTypeList,
            AtomEnum::ANY,
            0,
            1024,
        ),
    )
    .log_with_level(Level::Warn)
        && let Some(atoms) = reply.value32()
    {
        return xdnd_preferred_atom(atoms, supported_atoms);
    }
    0
}

fn xdnd_send_finished(
    xcb_connection: &XCBConnection,
    atoms: &XcbAtoms,
    source: xproto::Window,
    target: xproto::Window,
) {
    let message = ClientMessageEvent {
        format: 32,
        window: target,
        type_: atoms.XdndFinished,
        data: ClientMessageData::from([source, 1, atoms.XdndActionCopy, 0, 0]),
        sequence: 0,
        response_type: xproto::CLIENT_MESSAGE_EVENT,
    };
    check_reply(
        || "Failed to send XDnD finished event",
        xcb_connection.send_event(false, target, EventMask::default(), message),
    )
    .log_err();
    xcb_connection.flush().log_err();
}

/// Accepts the drop as a copy whatever the source proposed: answering with its own action could
/// tell a file manager that Shift-dragged a file to move it, and the source then deletes the
/// original. XdndFinished reports the same copy.
fn xdnd_send_status(
    xcb_connection: &XCBConnection,
    atoms: &XcbAtoms,
    source: xproto::Window,
    target: xproto::Window,
) {
    let message = ClientMessageEvent {
        format: 32,
        window: target,
        type_: atoms.XdndStatus,
        data: ClientMessageData::from([source, 1, 0, 0, atoms.XdndActionCopy]),
        sequence: 0,
        response_type: xproto::CLIENT_MESSAGE_EVENT,
    };
    check_reply(
        || "Failed to send XDnD status event",
        xcb_connection.send_event(false, target, EventMask::default(), message),
    )
    .log_err();
    xcb_connection.flush().log_err();
}

/// Devices with XI1 type `TOUCHPAD` (matching Chromium's `DeviceDataManagerX11::UpdateDeviceList`).
fn query_touchpad_device_ids(xcb_connection: &XCBConnection) -> HashSet<xinput::DeviceId> {
    let touchpad_atom = xcb_connection
        .intern_atom(true, b"TOUCHPAD")
        .ok()
        .and_then(|cookie| cookie.reply().ok())
        .map(|reply| reply.atom)
        .filter(|atom| *atom != 0);
    let Some(touchpad_atom) = touchpad_atom else {
        return HashSet::new();
    };
    let Some(reply) = xcb_connection
        .xinput_list_input_devices()
        .ok()
        .and_then(|cookie| cookie.reply().ok())
    else {
        return HashSet::new();
    };
    reply
        .devices
        .into_iter()
        .filter(|device| device.device_type == touchpad_atom)
        .map(|device| u16::from(device.device_id))
        .collect()
}

/// Recomputes `pointer_device_states` by querying all pointer devices.
/// When a device is present in `scroll_values_to_preserve`, its value for `ScrollAxisState.scroll_value` is used.
fn current_pointer_device_states(
    xcb_connection: &XCBConnection,
    scroll_values_to_preserve: &BTreeMap<xinput::DeviceId, PointerDeviceState>,
) -> Option<BTreeMap<xinput::DeviceId, PointerDeviceState>> {
    let devices_query_result = get_reply(
        || "Failed to query XInput devices",
        xcb_connection.xinput_xi_query_device(XINPUT_ALL_DEVICES),
    )
    .log_err()?;
    let touchpads = query_touchpad_device_ids(xcb_connection);

    let mut pointer_device_states = BTreeMap::new();
    pointer_device_states.extend(
        devices_query_result
            .infos
            .iter()
            .filter(|info| is_pointer_device(info.type_))
            .filter_map(|info| {
                let scroll_data = info
                    .classes
                    .iter()
                    .filter_map(|class| class.data.as_scroll())
                    .copied()
                    .rev()
                    .collect::<Vec<_>>();
                let old_state = scroll_values_to_preserve.get(&info.deviceid);
                let old_horizontal = old_state.map(|state| &state.horizontal);
                let old_vertical = old_state.map(|state| &state.vertical);
                let horizontal = scroll_data
                    .iter()
                    .find(|data| data.scroll_type == xinput::ScrollType::HORIZONTAL)
                    .map(|data| scroll_data_to_axis_state(data, old_horizontal));
                let vertical = scroll_data
                    .iter()
                    .find(|data| data.scroll_type == xinput::ScrollType::VERTICAL)
                    .map(|data| scroll_data_to_axis_state(data, old_vertical));
                if horizontal.is_none() && vertical.is_none() {
                    None
                } else {
                    Some((
                        info.deviceid,
                        PointerDeviceState {
                            horizontal: horizontal.unwrap_or_else(Default::default),
                            vertical: vertical.unwrap_or_else(Default::default),
                            is_touchpad: touchpads.contains(&info.deviceid),
                            // Scrolls come from the relative one where the compositor has relative
                            // motion, which is nearly every one.
                            is_xwayland_pointer: info.name.starts_with(b"xwayland-pointer")
                                || info.name.starts_with(b"xwayland-relative-pointer"),
                            recent_fractional_scroll: old_state
                                .and_then(|state| state.recent_fractional_scroll),
                            fingers_scrolled: old_state.and_then(|state| state.fingers_scrolled),
                        },
                    ))
                }
            }),
    );
    if pointer_device_states.is_empty() {
        log::error!("Found no xinput mouse pointers.");
    }
    Some(pointer_device_states)
}

/// Returns true if the device is a pointer device. Does not include pointer device groups.
fn is_pointer_device(type_: xinput::DeviceType) -> bool {
    type_ == xinput::DeviceType::SLAVE_POINTER
}

fn scroll_data_to_axis_state(
    data: &xinput::DeviceClassDataScroll,
    old_axis_state_with_valid_scroll_value: Option<&ScrollAxisState>,
) -> ScrollAxisState {
    let increment = fp3232_to_f32(data.increment);
    ScrollAxisState {
        valuator_number: Some(data.number),
        increment,
        multiplier: SCROLL_LINES / increment,
        scroll_value: old_axis_state_with_valid_scroll_value.and_then(|state| state.scroll_value),
    }
}

fn reset_all_pointer_device_scroll_positions(
    pointer_device_states: &mut BTreeMap<xinput::DeviceId, PointerDeviceState>,
) {
    pointer_device_states
        .iter_mut()
        .for_each(|(_, device_state)| reset_pointer_device_scroll_positions(device_state));
}

fn reset_pointer_device_scroll_positions(pointer: &mut PointerDeviceState) {
    pointer.horizontal.scroll_value = None;
    pointer.vertical.scroll_value = None;
    pointer.recent_fractional_scroll = None;
}

/// Where two fingers on a touchpad are in their scroll, by what a motion event said of it. Drivers
/// say that they lifted with a scroll of nothing.
fn finger_scroll_phase(
    pointer: &mut PointerDeviceState,
    scroll: Option<(Point<f32>, bool)>,
) -> TouchPhase {
    let now = Instant::now();
    let since = |last: Instant| now.saturating_duration_since(last);
    match (scroll, pointer.fingers_scrolled) {
        (Some((delta, _)), Some(_)) if delta == Point::default() => {
            pointer.fingers_scrolled = None;
            TouchPhase::Ended
        }
        (None, Some(last)) if since(last) > FINGERS_LOST => {
            pointer.fingers_scrolled = None;
            TouchPhase::Ended
        }
        (Some((delta, true)), last) if delta != Point::default() => {
            pointer.fingers_scrolled = Some(now);
            match last {
                Some(_) => TouchPhase::Moved,
                None => TouchPhase::Started,
            }
        }
        _ => TouchPhase::Moved,
    }
}

/// Returns the scroll delta (in lines) and whether it came from a pixel-precise touchpad gesture,
/// or `None` if no scroll data is present.
fn get_scroll_delta_and_update_state(
    pointer: &mut PointerDeviceState,
    event: &xinput::MotionEvent,
) -> Option<(Point<f32>, bool)> {
    let (delta_x, frac_x) = get_axis_scroll_delta_and_update_state(event, &mut pointer.horizontal);
    let (delta_y, frac_y) = get_axis_scroll_delta_and_update_state(event, &mut pointer.vertical);
    if delta_x.is_some() || delta_y.is_some() {
        let precise = if pointer.is_touchpad {
            true
        } else if pointer.is_xwayland_pointer {
            let now = Instant::now();
            if frac_x || frac_y {
                pointer.recent_fractional_scroll = Some(now);
                true
            } else {
                pointer.recent_fractional_scroll.is_some_and(|last| {
                    now.saturating_duration_since(last) < Duration::from_millis(250)
                })
            }
        } else {
            false
        };
        Some((
            Point::new(delta_x.unwrap_or(0.0), delta_y.unwrap_or(0.0)),
            precise,
        ))
    } else {
        None
    }
}

/// Returns `(delta_lines, is_fractional_step)` for one scroll axis.
fn get_axis_scroll_delta_and_update_state(
    event: &xinput::MotionEvent,
    axis: &mut ScrollAxisState,
) -> (Option<f32>, bool) {
    let Some(valuator_number) = axis.valuator_number else {
        return (None, false);
    };
    let Some(axis_index) = get_valuator_axis_index(&event.valuator_mask, valuator_number) else {
        return (None, false);
    };
    if let Some(axis_value) = event.axisvalues.get(axis_index) {
        let new_scroll = fp3232_to_f32(*axis_value);
        let raw_delta = axis.scroll_value.map(|old_scroll| old_scroll - new_scroll);
        axis.scroll_value = Some(new_scroll);
        let Some(raw_delta) = raw_delta else {
            return (None, false);
        };
        let is_fractional = if axis.increment.abs() > f32::EPSILON && raw_delta.abs() > f32::EPSILON
        {
            let ticks = raw_delta / axis.increment;
            ticks.abs() < 0.98 || (ticks - ticks.round()).abs() > 0.02
        } else {
            false
        };
        (Some(raw_delta * axis.multiplier), is_fractional)
    } else {
        log::error!("Encountered invalid XInput valuator_mask, scrolling may not work properly.");
        (None, false)
    }
}

fn make_scroll_wheel_event(
    position: Point<Pixels>,
    scroll_delta: Point<f32>,
    modifiers: Modifiers,
    precise: bool,
    touch_phase: TouchPhase,
) -> gpui::ScrollEvent {
    // When shift is held down, vertical scrolling turns into horizontal scrolling.
    let delta = if modifiers.shift {
        Point {
            x: scroll_delta.y,
            y: 0.0,
        }
    } else {
        scroll_delta
    };
    // 20 DIPs per line matches GPUI's standard list line height so native GPUI views keep the same
    // touchpad scroll speed while embedded Chromium receives exact pixel deltas with no mouse-wheel
    // stepping animation.
    const SCROLL_PIXELS_PER_LINE: f32 = 20.0;
    let delta = if precise {
        ScrollDelta::Pixels(Point {
            x: px(delta.x * SCROLL_PIXELS_PER_LINE),
            y: px(delta.y * SCROLL_PIXELS_PER_LINE),
        })
    } else {
        ScrollDelta::Lines(delta)
    };
    gpui::ScrollEvent {
        position,
        delta,
        modifiers,
        touch_phase,
        source: gpui::ScrollSource::Pointer,
    }
}

fn create_invisible_cursor(
    connection: &XCBConnection,
) -> anyhow::Result<crate::linux::x11::client::xproto::Cursor> {
    let empty_pixmap = connection.generate_id()?;
    let root = connection.setup().roots[0].root;
    connection.create_pixmap(1, empty_pixmap, root, 1, 1)?;

    let cursor = connection.generate_id()?;
    connection.create_cursor(cursor, empty_pixmap, empty_pixmap, 0, 0, 0, 0, 0, 0, 0, 0)?;

    connection.free_pixmap(empty_pixmap)?;

    xcb_flush(connection);
    Ok(cursor)
}

enum DpiMode {
    Randr,
    Scale(f32),
    NotSet,
}

fn get_scale_factor(
    connection: &XCBConnection,
    resource_database: &Database,
    screen_index: usize,
) -> f32 {
    let env_dpi = std::env::var(GPUI_X11_SCALE_FACTOR_ENV)
        .ok()
        .map(|var| {
            if var.to_lowercase() == "randr" {
                DpiMode::Randr
            } else if let Ok(scale) = var.parse::<f32>() {
                if valid_scale_factor(scale) {
                    DpiMode::Scale(scale)
                } else {
                    panic!(
                        "`{}` must be a positive normal number or `randr`. Got `{}`",
                        GPUI_X11_SCALE_FACTOR_ENV, var
                    );
                }
            } else if var.is_empty() {
                DpiMode::NotSet
            } else {
                panic!(
                    "`{}` must be a positive number or `randr`. Got `{}`",
                    GPUI_X11_SCALE_FACTOR_ENV, var
                );
            }
        })
        .unwrap_or(DpiMode::NotSet);

    match env_dpi {
        DpiMode::Scale(scale) => {
            log::info!(
                "Using scale factor from {}: {}",
                GPUI_X11_SCALE_FACTOR_ENV,
                scale
            );
            return scale;
        }
        DpiMode::Randr => {
            if let Some(scale) = get_randr_scale_factor(connection, screen_index) {
                log::info!(
                    "Using RandR scale factor from {}=randr: {}",
                    GPUI_X11_SCALE_FACTOR_ENV,
                    scale
                );
                return scale;
            }
            log::warn!("Failed to calculate RandR scale factor, falling back to default");
            return 1.0;
        }
        DpiMode::NotSet => {}
    }

    if let Some(scale) = crate::fast::x11_scale::xsettings_scale(connection, screen_index) {
        return scale;
    }

    if let Some(dpi) = resource_database
        .get_value::<f32>("Xft.dpi", "Xft.dpi")
        .ok()
        .flatten()
    {
        let scale = dpi / 96.0; // base dpi
        log::info!("Using scale factor from Xft.dpi: {}", scale);
        return scale;
    }

    if let Some(scale) = crate::fast::x11_scale::gdk_scale() {
        return scale;
    }

    if let Some(scale) = get_randr_scale_factor(connection, screen_index) {
        log::info!("Using RandR scale factor: {}", scale);
        return scale;
    }

    log::info!("Using default scale factor: 1.0");
    1.0
}

fn get_randr_scale_factor(connection: &XCBConnection, screen_index: usize) -> Option<f32> {
    let root = connection.setup().roots.get(screen_index)?.root;

    let version_cookie = connection.randr_query_version(1, 6).ok()?;
    let version_reply = version_cookie.reply().ok()?;
    if version_reply.major_version < 1
        || (version_reply.major_version == 1 && version_reply.minor_version < 5)
    {
        return legacy_get_randr_scale_factor(connection, root); // for randr <1.5
    }

    let monitors_cookie = connection.randr_get_monitors(root, true).ok()?; // true for active only
    let monitors_reply = monitors_cookie.reply().ok()?;

    let mut fallback_scale: Option<f32> = None;
    for monitor in monitors_reply.monitors {
        if monitor.width_in_millimeters == 0 || monitor.height_in_millimeters == 0 {
            continue;
        }
        let scale_factor = get_dpi_factor(
            (monitor.width as u32, monitor.height as u32),
            (
                monitor.width_in_millimeters as u64,
                monitor.height_in_millimeters as u64,
            ),
        );
        if monitor.primary {
            return Some(scale_factor);
        } else if fallback_scale.is_none() {
            fallback_scale = Some(scale_factor);
        }
    }

    fallback_scale
}

fn legacy_get_randr_scale_factor(connection: &XCBConnection, root: u32) -> Option<f32> {
    let primary_cookie = connection.randr_get_output_primary(root).ok()?;
    let primary_reply = primary_cookie.reply().ok()?;
    let primary_output = primary_reply.output;

    let primary_output_cookie = connection
        .randr_get_output_info(primary_output, x11rb::CURRENT_TIME)
        .ok()?;
    let primary_output_info = primary_output_cookie.reply().ok()?;

    // try primary
    if primary_output_info.connection == randr::Connection::CONNECTED
        && primary_output_info.mm_width > 0
        && primary_output_info.mm_height > 0
        && primary_output_info.crtc != 0
    {
        let crtc_cookie = connection
            .randr_get_crtc_info(primary_output_info.crtc, x11rb::CURRENT_TIME)
            .ok()?;
        let crtc_info = crtc_cookie.reply().ok()?;

        if crtc_info.width > 0 && crtc_info.height > 0 {
            let scale_factor = get_dpi_factor(
                (crtc_info.width as u32, crtc_info.height as u32),
                (
                    primary_output_info.mm_width as u64,
                    primary_output_info.mm_height as u64,
                ),
            );
            return Some(scale_factor);
        }
    }

    // fallback: full scan
    let resources_cookie = connection.randr_get_screen_resources_current(root).ok()?;
    let screen_resources = resources_cookie.reply().ok()?;

    let mut crtc_cookies = Vec::with_capacity(screen_resources.crtcs.len());
    for &crtc in &screen_resources.crtcs {
        if let Ok(cookie) = connection.randr_get_crtc_info(crtc, x11rb::CURRENT_TIME) {
            crtc_cookies.push((crtc, cookie));
        }
    }

    let mut crtc_infos: HashMap<randr::Crtc, randr::GetCrtcInfoReply> = HashMap::default();
    let mut valid_outputs: HashSet<randr::Output> = HashSet::new();
    for (crtc, cookie) in crtc_cookies {
        if let Ok(reply) = cookie.reply()
            && reply.width > 0
            && reply.height > 0
            && !reply.outputs.is_empty()
        {
            crtc_infos.insert(crtc, reply.clone());
            valid_outputs.extend(&reply.outputs);
        }
    }

    if valid_outputs.is_empty() {
        return None;
    }

    let mut output_cookies = Vec::with_capacity(valid_outputs.len());
    for &output in &valid_outputs {
        if let Ok(cookie) = connection.randr_get_output_info(output, x11rb::CURRENT_TIME) {
            output_cookies.push((output, cookie));
        }
    }
    let mut output_infos: HashMap<randr::Output, randr::GetOutputInfoReply> = HashMap::default();
    for (output, cookie) in output_cookies {
        if let Ok(reply) = cookie.reply() {
            output_infos.insert(output, reply);
        }
    }

    let mut fallback_scale: Option<f32> = None;
    for crtc_info in crtc_infos.values() {
        for &output in &crtc_info.outputs {
            if let Some(output_info) = output_infos.get(&output) {
                if output_info.connection != randr::Connection::CONNECTED {
                    continue;
                }

                if output_info.mm_width == 0 || output_info.mm_height == 0 {
                    continue;
                }

                let scale_factor = get_dpi_factor(
                    (crtc_info.width as u32, crtc_info.height as u32),
                    (output_info.mm_width as u64, output_info.mm_height as u64),
                );

                if output != primary_output && fallback_scale.is_none() {
                    fallback_scale = Some(scale_factor);
                }
            }
        }
    }

    fallback_scale
}

fn get_dpi_factor((width_px, height_px): (u32, u32), (width_mm, height_mm): (u64, u64)) -> f32 {
    let ppmm = ((width_px as f64 * height_px as f64) / (width_mm as f64 * height_mm as f64)).sqrt(); // pixels per mm

    const MM_PER_INCH: f64 = 25.4;
    const BASE_DPI: f64 = 96.0;
    const QUANTIZE_STEP: f64 = 12.0; // e.g. 1.25 = 15/12, 1.5 = 18/12, 1.75 = 21/12, 2.0 = 24/12
    const MIN_SCALE: f64 = 1.0;
    const MAX_SCALE: f64 = 20.0;

    let dpi_factor =
        ((ppmm * (QUANTIZE_STEP * MM_PER_INCH / BASE_DPI)).round() / QUANTIZE_STEP).max(MIN_SCALE);

    let validated_factor = if dpi_factor <= MAX_SCALE {
        dpi_factor
    } else {
        MIN_SCALE
    };

    if valid_scale_factor(validated_factor as f32) {
        validated_factor as f32
    } else {
        log::warn!(
            "Calculated DPI factor {} is invalid, using 1.0",
            validated_factor
        );
        1.0
    }
}

#[inline]
fn valid_scale_factor(scale_factor: f32) -> bool {
    scale_factor.is_sign_positive() && scale_factor.is_normal()
}

#[inline]
/// Reads the keyboard map of an X11 keyboard device into a new xkb state.
///
/// libxkbcommon-x11 returns null when the X server fails the request, and the `xkbcommon`
/// wrappers don't check for it: building a state from a null keymap dereferences it.
fn xkb_state_from_device(
    context: &xkbc::Context,
    connection: &XCBConnection,
    device_id: i32,
) -> anyhow::Result<xkbc::State> {
    anyhow::ensure!(device_id >= 0, "the X server reported no core keyboard");
    let keymap = xkbc::x11::keymap_new_from_device(
        context,
        connection,
        device_id,
        xkbc::KEYMAP_COMPILE_NO_FLAGS,
    );
    anyhow::ensure!(
        !keymap.get_raw_ptr().is_null(),
        "the X server did not return the keyboard map of device {device_id}"
    );
    let state = xkbc::x11::state_new_from_device(&keymap, connection, device_id);
    anyhow::ensure!(
        !state.get_raw_ptr().is_null(),
        "the X server did not return the keyboard state of device {device_id}"
    );
    Ok(state)
}

fn xkb_state_for_key_event(xkb: &xkbc::State, event_state: xproto::KeyButMask) -> xkbc::State {
    let keymap = xkb.get_keymap();
    let mut key_event_state = xkbc::State::new(&keymap);

    let latched_modifiers = xkb.serialize_mods(xkbc::STATE_MODS_LATCHED);
    let locked_modifiers = xkb.serialize_mods(xkbc::STATE_MODS_LOCKED);
    let active_modifier_mask: xkbc::ModMask = u16::from(
        event_state
            & (xproto::KeyButMask::SHIFT
                | xproto::KeyButMask::LOCK
                | xproto::KeyButMask::CONTROL
                | xproto::KeyButMask::MOD1
                | xproto::KeyButMask::MOD2
                | xproto::KeyButMask::MOD3
                | xproto::KeyButMask::MOD4
                | xproto::KeyButMask::MOD5),
    )
    .into();
    let depressed_modifiers = active_modifier_mask & !(latched_modifiers | locked_modifiers);

    key_event_state.update_mask(
        depressed_modifiers,
        latched_modifiers,
        locked_modifiers,
        xkb.serialize_layout(xkbc::STATE_LAYOUT_DEPRESSED),
        xkb.serialize_layout(xkbc::STATE_LAYOUT_LATCHED),
        xkb.serialize_layout(xkbc::STATE_LAYOUT_LOCKED),
    );

    key_event_state
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cursor_settings(
        theme_variable: Option<&str>,
        size_variable: Option<&str>,
        resources: &str,
    ) -> X11CursorSettings {
        X11CursorSettings::from_sources(
            theme_variable.map(str::to_string),
            size_variable.map(str::to_string),
            &Database::new_from_data(resources.as_bytes()),
            1080,
        )
    }

    #[test]
    fn cursor_size_follows_the_desktop_resources_like_x11rb() {
        // GNOME on a 200% screen, then the same session after moving to its 100% screen.
        let launch = cursor_settings(
            None,
            None,
            "Xcursor.size: 48\nXcursor.theme: Yaru\nXft.dpi: 192\n",
        );
        let moved = cursor_settings(
            None,
            None,
            "Xcursor.size: 24\nXcursor.theme: Yaru\nXft.dpi: 96\n",
        );
        assert_eq!(launch.size, 48);
        assert_eq!(launch.theme.as_deref(), Some("Yaru"));
        assert_eq!(moved.size, 24);
        assert_ne!(launch, moved);

        // Without `Xcursor.size` the size comes from `Xft.dpi`, as x11rb picks it.
        assert_eq!(cursor_settings(None, None, "Xft.dpi: 192\n").size, 42);
        assert_eq!(cursor_settings(None, None, "Xft.dpi: 96\n").size, 21);
        // Nothing announced: the shorter screen side / 48.
        assert_eq!(cursor_settings(None, None, "").size, 22);
    }

    #[test]
    fn cursor_variables_win_and_keep_the_cursor_when_only_the_scale_changes() {
        let launch = cursor_settings(
            Some("Bibata"),
            Some("24"),
            "Xcursor.size: 48\nXft.dpi: 192\n",
        );
        assert_eq!(launch.size, 24);
        assert_eq!(launch.theme.as_deref(), Some("Bibata"));
        // A desktop that fixes the size in the environment (Hyprland's `XCURSOR_SIZE`) keeps it
        // when the scale changes, so the cursors are not loaded again.
        assert_eq!(
            launch,
            cursor_settings(
                Some("Bibata"),
                Some("24"),
                "Xcursor.size: 24\nXft.dpi: 96\n"
            )
        );
        // An unreadable `XCURSOR_SIZE` falls through to the resources, as in x11rb.
        assert_eq!(
            cursor_settings(None, Some("big"), "Xcursor.size: 32\n").size,
            32
        );
    }

    #[test]
    fn xdnd_drops_name_files_as_uris_or_plain_paths() {
        let uri_list = "file:///home/u/My%20File.txt\r\n# comment\r\nfile:///tmp/b.png\r\n\0";
        assert_eq!(
            xdnd_dropped_paths(uri_list).into_vec(),
            vec![
                PathBuf::from("/home/u/My File.txt"),
                PathBuf::from("/tmp/b.png")
            ]
        );
        // Nautilus's plain-text flavor: bare absolute paths.
        assert_eq!(
            xdnd_dropped_paths("/home/u/dnd/dnd-test.txt\n").into_vec(),
            vec![PathBuf::from("/home/u/dnd/dnd-test.txt")]
        );
        assert!(xdnd_dropped_paths("just some text").is_empty());
    }

    fn test_keymap(layouts: &str) -> xkbc::Keymap {
        test_keymap_with_variant(layouts, "")
    }

    fn test_keymap_with_variant(layouts: &str, variant: &str) -> xkbc::Keymap {
        // These fixtures compile layout names from local files, unlike server keymaps.
        let context = xkbc::Context::new(xkbc::CONTEXT_NO_FLAGS);
        assert!(!context.get_raw_ptr().is_null());
        xkbc::Keymap::new_from_names(
            &context,
            "",
            "pc105",
            layouts,
            variant,
            None,
            xkbc::COMPILE_NO_FLAGS,
        )
        .expect("test keymap should compile")
    }

    // Returns a state where the second layout is active via a temporary
    // mechanism (holding a key down or one-shot), not a permanent toggle.
    fn state_with_non_locked_layout(keymap: &xkbc::Keymap) -> xkbc::State {
        let mut depressed_layout_state = xkbc::State::new(keymap);
        depressed_layout_state.update_mask(0, 0, 0, 1, 0, 0);
        if depressed_layout_state.serialize_layout(STATE_LAYOUT_EFFECTIVE) == 1 {
            return depressed_layout_state;
        }

        let mut latched_layout_state = xkbc::State::new(keymap);
        latched_layout_state.update_mask(0, 0, 0, 0, 1, 0);
        if latched_layout_state.serialize_layout(STATE_LAYOUT_EFFECTIVE) == 1 {
            return latched_layout_state;
        }

        panic!("test keymap should support a non-locked secondary layout");
    }

    #[test]
    fn key_event_state_uses_event_modifiers_without_mutating_server_state() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);
        // The "9" key on a US keyboard.
        let keycode = keymap
            .key_by_name("AE09")
            .expect("test key should exist in the keymap");

        // Simulate pressing Shift+9 (which should produce "(").
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::SHIFT);
        let keystroke = keystroke_from_xkb(
            &key_event_state,
            modifiers_from_state(xproto::KeyButMask::SHIFT),
            keycode,
        );

        // Assert Shift+9 produces "(" on US layout.
        assert_eq!(keystroke.key, "(");
        assert_eq!(keystroke.key_char.as_deref(), Some("("));
        // Assert the long-lived server state was not mutated by the key event.
        assert_eq!(server_state.key_get_utf8(keycode), "9");
    }

    #[test]
    fn key_event_state_ignores_pointer_button_bits() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);
        // The "9" key on a US keyboard.
        let keycode = keymap
            .key_by_name("AE09")
            .expect("test key should exist in the keymap");

        // Simulate Shift held down.
        let shifted_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::SHIFT);
        // Simulate Shift held down while also clicking the left mouse button.
        let shifted_with_button_state = xkb_state_for_key_event(
            &server_state,
            xproto::KeyButMask::SHIFT | xproto::KeyButMask::BUTTON1,
        );

        // Assert the mouse button has no effect on modifier state.
        assert_eq!(
            shifted_with_button_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE),
            shifted_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE)
        );
        // Assert both cases produce the same character.
        assert_eq!(
            shifted_with_button_state.key_get_utf8(keycode),
            shifted_state.key_get_utf8(keycode)
        );
    }

    #[test]
    fn key_event_state_preserves_non_locked_layout_components() {
        // US + Russian dual-layout keyboard.
        let keymap = test_keymap("us,ru");
        // Simulate the Russian layout being active via a temporary layout
        // switch (holding a key), not a permanent toggle.
        let server_state = state_with_non_locked_layout(&keymap);
        // The "Q" key position, which produces a Cyrillic character in Russian layout.
        let keycode = keymap
            .key_by_name("AD01")
            .expect("test key should exist in the keymap");

        let expected_text = server_state.key_get_utf8(keycode);
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert the temporary layout switch is preserved.
        assert_eq!(
            key_event_state.serialize_layout(STATE_LAYOUT_EFFECTIVE),
            server_state.serialize_layout(STATE_LAYOUT_EFFECTIVE)
        );
        // Assert the key produces the same character as expected from the
        // Russian layout.
        assert_eq!(key_event_state.key_get_utf8(keycode), expected_text);
    }

    // https://github.com/zed-industries/zed/issues/14282
    #[test]
    fn capslock_toggle_produces_uppercase() {
        let keymap = test_keymap("us");
        let mut server_state = xkbc::State::new(&keymap);
        // The "A" key position on a US keyboard.
        let keycode = keymap
            .key_by_name("AC01")
            .expect("'a' key should exist in the keymap");

        // Simulate the user having toggled CapsLock on (it's now permanently
        // active until pressed again).
        let lock_mod = u16::from(xproto::KeyButMask::LOCK) as xkbc::ModMask;
        server_state.update_mask(0, 0, lock_mod, 0, 0, 0);

        // Simulate pressing the "a" key while CapsLock is on.
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::LOCK);

        // Assert CapsLock is treated as a toggle (locked), not as a held key
        // (depressed). This distinction matters because XKB only applies
        // capitalization when CapsLock is in the "locked" state.
        assert_eq!(
            key_event_state.serialize_mods(xkbc::STATE_MODS_LOCKED) & lock_mod,
            lock_mod,
        );
        // Assert typing "a" with CapsLock on produces "A".
        assert_eq!(key_event_state.key_get_utf8(keycode), "A");
    }

    // https://github.com/zed-industries/zed/issues/14282
    #[test]
    fn neo2_level3_via_capslock_produces_ellipsis() {
        // Neo 2 is a German keyboard layout that repurposes CapsLock as a
        // "level 3" modifier key for accessing additional characters.
        let keymap = test_keymap_with_variant("de", "neo");
        let server_state = xkbc::State::new(&keymap);
        // The key in the "Q" position, which produces "x" on Neo 2 base layer.
        let keycode = keymap
            .key_by_name("AD01")
            .expect("test key should exist in the keymap");

        // Simulate holding CapsLock, which in Neo 2 activates the "level 3"
        // layer (mapped to the Mod5 modifier internally).
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::MOD5);

        // Assert holding CapsLock + pressing the "x" key produces "..."
        // (ellipsis), which is the level 3 character on that key in Neo 2.
        assert_eq!(key_event_state.key_get_utf8(keycode), "\u{2026}");
    }

    // https://github.com/zed-industries/zed/issues/14282
    #[test]
    fn neo2_latched_mod5_preserved() {
        // Neo 2 also supports "latching" the level 3 modifier (via Caps+Tab),
        // which activates it for only the next keypress and then deactivates.
        let keymap = test_keymap_with_variant("de", "neo");
        let mut server_state = xkbc::State::new(&keymap);
        let keycode = keymap
            .key_by_name("AD01")
            .expect("test key should exist in the keymap");

        // Simulate the level 3 modifier being latched (one-shot active).
        let mod5 = u16::from(xproto::KeyButMask::MOD5) as xkbc::ModMask;
        server_state.update_mask(0, mod5, 0, 0, 0, 0);

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::MOD5);

        // Assert the modifier stays classified as "latched" (one-shot) rather
        // than being reclassified as "depressed" (held down). This matters
        // because latched modifiers auto-deactivate after one keypress.
        assert_eq!(
            key_event_state.serialize_mods(xkbc::STATE_MODS_LATCHED) & mod5,
            mod5,
        );
        // Assert the latched level 3 still produces the ellipsis character.
        assert_eq!(key_event_state.key_get_utf8(keycode), "\u{2026}");
    }

    // https://github.com/zed-industries/zed/pull/31193
    #[test]
    fn german_layout_correct_key_resolution() {
        // Standard German keyboard layout.
        let keymap = test_keymap("de");
        let server_state = xkbc::State::new(&keymap);
        // The "7" key on the number row.
        let keycode = keymap
            .key_by_name("AE07")
            .expect("'7' key should exist in the keymap");

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert pressing the "7" key on a German layout produces "7".
        assert_eq!(key_event_state.key_get_utf8(keycode), "7");
    }

    // https://github.com/zed-industries/zed/issues/26468
    // https://github.com/zed-industries/zed/issues/16667
    #[test]
    fn space_works_with_cyrillic_layout_active() {
        // US + Russian dual-layout keyboard.
        let keymap = test_keymap("us,ru");
        let mut server_state = xkbc::State::new(&keymap);
        let space = keymap
            .key_by_name("SPCE")
            .expect("space key should exist in the keymap");

        // Simulate the user having switched to the Russian layout
        // (e.g. via a keyboard shortcut like Super+Space).
        server_state.update_mask(0, 0, 0, 0, 0, 1);

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert the Russian layout is still active after constructing the
        // key event state (not accidentally reset to US).
        assert_eq!(key_event_state.serialize_layout(STATE_LAYOUT_EFFECTIVE), 1);
        // Assert pressing space while on the Russian layout still types a space.
        assert_eq!(key_event_state.key_get_utf8(space), " ");
    }

    // https://github.com/zed-industries/zed/issues/40678
    #[test]
    fn macro_shift_bracket_produces_brace() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);
        // The "]" key on a US keyboard.
        let bracket = keymap
            .key_by_name("AD12")
            .expect("']' key should exist in the keymap");

        // Simulate a keyboard macro (e.g. from a ZMK/QMK firmware keyboard)
        // that sends Shift + "]" very rapidly. The modifier state notification
        // for Shift hasn't reached us yet, so the server state has no
        // modifiers. But the key event itself carries the correct Shift state.
        assert_eq!(server_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE), 0);
        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::SHIFT);

        // Assert Shift+"]" produces "}" even when the Shift notification
        // arrived late.
        assert_eq!(key_event_state.key_get_utf8(bracket), "}");
    }

    // https://github.com/zed-industries/zed/issues/49329
    #[test]
    fn sequential_key_events_do_not_corrupt_state() {
        let keymap = test_keymap("us");
        let server_state = xkbc::State::new(&keymap);

        // Simulate typing "a s d" with spaces in between, all without any
        // modifier keys held.
        let keys: &[(&str, &str)] = &[
            ("AC01", "a"),
            ("SPCE", " "),
            ("AC02", "s"),
            ("SPCE", " "),
            ("AC03", "d"),
        ];

        for &(key_name, expected_utf8) in keys {
            let keycode = keymap
                .key_by_name(key_name)
                .expect("test key should exist in the keymap");

            let key_event_state =
                xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

            // Assert each key in the sequence produces the expected character
            // (no dropped or garbled input from state corruption).
            assert_eq!(
                key_event_state.key_get_utf8(keycode),
                expected_utf8,
                "key {key_name} should produce {expected_utf8:?}",
            );
        }

        // Assert the server state is completely untouched after processing
        // all key events.
        assert_eq!(server_state.serialize_mods(xkbc::STATE_MODS_EFFECTIVE), 0);
        assert_eq!(server_state.serialize_layout(STATE_LAYOUT_EFFECTIVE), 0);
    }

    // https://github.com/zed-industries/zed/issues/26468
    #[test]
    fn space_works_with_czech_layout_active() {
        // US + Czech dual-layout keyboard.
        let keymap = test_keymap("us,cz");
        let mut server_state = xkbc::State::new(&keymap);
        let space = keymap
            .key_by_name("SPCE")
            .expect("space key should exist in the keymap");

        // Simulate the user having switched to the Czech layout.
        server_state.update_mask(0, 0, 0, 0, 0, 1);

        let key_event_state = xkb_state_for_key_event(&server_state, xproto::KeyButMask::default());

        // Assert pressing space while on the Czech layout still types a space.
        assert_eq!(key_event_state.key_get_utf8(space), " ");
    }
}
