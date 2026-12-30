use anyhow::{Context as _, anyhow};
use x11rb::connection::RequestConnection;

use crate::linux::X11ClientStatePtr;
use gpui::{
    AnyWindowHandle, Bounds, Decorations, DevicePixels, ForegroundExecutor, GpuSpecs, GroupTexture,
    Modifiers, Pixels, PlatformAtlas, PlatformDisplay, PlatformInput, PlatformInputHandler,
    PlatformWindow, Point, PromptButton, PromptLevel, RequestFrameOptions, ResizeEdge, Rgba,
    ScaledPixels, Scene, Size, Tiling, WindowAppearance, WindowBackgroundAppearance, WindowBounds,
    WindowControlArea, WindowDecorations, WindowKind, WindowParams, WindowVisibility,
    popup::PopupNotSupportedError, px,
};
use gpui_wgpu::{CompositorGpuHint, WgpuRenderer, WgpuSurfaceConfig};

use collections::FxHashSet;
use gpui_util::{ResultExt, maybe};
use raw_window_handle as rwh;
use x11rb::{
    connection::Connection,
    cookie::{Cookie, VoidCookie},
    errors::ConnectionError,
    properties::{WmHints, WmSizeHints},
    protocol::{
        sync,
        xinput::{self, ConnectionExt as _},
        xproto::{self, ClientMessageEvent, ConnectionExt, TranslateCoordinatesReply},
    },
    wrapper::ConnectionExt as _,
    xcb_ffi::XCBConnection,
};

use std::{
    cell::RefCell, ffi::c_void, fmt::Display, num::NonZeroU32, ptr::NonNull, rc::Rc, sync::Arc,
};

use super::{X11Display, XINPUT_ALL_DEVICE_GROUPS, XINPUT_ALL_DEVICES};

x11rb::atom_manager! {
    pub XcbAtoms: AtomsCookie {
        XdndAware,
        XdndStatus,
        XdndEnter,
        XdndLeave,
        XdndPosition,
        XdndSelection,
        XdndDrop,
        XdndFinished,
        XdndTypeList,
        XdndActionCopy,
        TextUriList: b"text/uri-list",
        UTF8_STRING,
        TEXT,
        STRING,
        TEXT_PLAIN_UTF8: b"text/plain;charset=utf-8",
        TEXT_PLAIN: b"text/plain",
        XDND_DATA,
        WM_PROTOCOLS,
        WM_DELETE_WINDOW,
        WM_CHANGE_STATE,
        WM_TRANSIENT_FOR,
        _GPUI_KEYBOARD_FOCUS_WINDOW,
        _NET_WM_PID,
        _NET_WM_NAME,
        _NET_WM_ICON,
        _NET_WM_STATE,
        _NET_WM_STATE_MAXIMIZED_VERT,
        _NET_WM_STATE_MAXIMIZED_HORZ,
        _NET_WM_STATE_FULLSCREEN,
        _NET_WM_STATE_HIDDEN,
        _NET_WM_STATE_FOCUSED,
        _NET_ACTIVE_WINDOW,
        _NET_WM_SYNC_REQUEST,
        _NET_WM_SYNC_REQUEST_COUNTER,
        _NET_WM_BYPASS_COMPOSITOR,
        _KDE_NET_WM_BLUR_BEHIND_REGION,
        _NET_WM_MOVERESIZE,
        _NET_WM_WINDOW_TYPE,
        _NET_WM_WINDOW_TYPE_TOOLBAR,
        _NET_WM_WINDOW_TYPE_DIALOG,
        _NET_WM_STATE_MODAL,
        _NET_WM_SYNC,
        _NET_SUPPORTED,
        _MOTIF_WM_HINTS,
        _GTK_SHOW_WINDOW_MENU,
        _GTK_FRAME_EXTENTS,
        _GTK_EDGE_CONSTRAINTS,
        _NET_CLIENT_LIST_STACKING,
    }
}

fn query_render_extent(
    xcb: &Rc<XCBConnection>,
    x_window: xproto::Window,
) -> anyhow::Result<Size<DevicePixels>> {
    let reply = get_reply(|| "X11 GetGeometry failed.", xcb.get_geometry(x_window))?;
    Ok(Size {
        width: DevicePixels(reply.width as i32),
        height: DevicePixels(reply.height as i32),
    })
}

fn resize_edge_to_moveresize(edge: ResizeEdge) -> u32 {
    match edge {
        ResizeEdge::TopLeft => 0,
        ResizeEdge::Top => 1,
        ResizeEdge::TopRight => 2,
        ResizeEdge::Right => 3,
        ResizeEdge::BottomRight => 4,
        ResizeEdge::Bottom => 5,
        ResizeEdge::BottomLeft => 6,
        ResizeEdge::Left => 7,
    }
}

#[derive(Debug)]
struct EdgeConstraints {
    top_tiled: bool,
    #[allow(dead_code)]
    top_resizable: bool,

    right_tiled: bool,
    #[allow(dead_code)]
    right_resizable: bool,

    bottom_tiled: bool,
    #[allow(dead_code)]
    bottom_resizable: bool,

    left_tiled: bool,
    #[allow(dead_code)]
    left_resizable: bool,
}

impl EdgeConstraints {
    fn from_atom(atom: u32) -> Self {
        EdgeConstraints {
            top_tiled: (atom & (1 << 0)) != 0,
            top_resizable: (atom & (1 << 1)) != 0,
            right_tiled: (atom & (1 << 2)) != 0,
            right_resizable: (atom & (1 << 3)) != 0,
            bottom_tiled: (atom & (1 << 4)) != 0,
            bottom_resizable: (atom & (1 << 5)) != 0,
            left_tiled: (atom & (1 << 6)) != 0,
            left_resizable: (atom & (1 << 7)) != 0,
        }
    }

    fn to_tiling(&self) -> Tiling {
        Tiling {
            top: self.top_tiled,
            right: self.right_tiled,
            bottom: self.bottom_tiled,
            left: self.left_tiled,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct Visual {
    id: xproto::Visualid,
    colormap: u32,
    depth: u8,
}

struct VisualSet {
    inherit: Visual,
    opaque: Option<Visual>,
    transparent: Option<Visual>,
    root: u32,
    black_pixel: u32,
}

fn find_visuals(xcb: &XCBConnection, screen_index: usize) -> VisualSet {
    let screen = &xcb.setup().roots[screen_index];
    let mut set = VisualSet {
        inherit: Visual {
            id: screen.root_visual,
            colormap: screen.default_colormap,
            depth: screen.root_depth,
        },
        opaque: None,
        transparent: None,
        root: screen.root,
        black_pixel: screen.black_pixel,
    };

    for depth_info in screen.allowed_depths.iter() {
        for visual_type in depth_info.visuals.iter() {
            let visual = Visual {
                id: visual_type.visual_id,
                colormap: 0,
                depth: depth_info.depth,
            };
            log::debug!(
                "Visual id: {}, class: {:?}, depth: {}, bits_per_value: {}, masks: 0x{:x} 0x{:x} 0x{:x}",
                visual_type.visual_id,
                visual_type.class,
                depth_info.depth,
                visual_type.bits_per_rgb_value,
                visual_type.red_mask,
                visual_type.green_mask,
                visual_type.blue_mask,
            );

            if (
                visual_type.red_mask,
                visual_type.green_mask,
                visual_type.blue_mask,
            ) != (0xFF0000, 0xFF00, 0xFF)
            {
                continue;
            }
            let color_mask = visual_type.red_mask | visual_type.green_mask | visual_type.blue_mask;
            let alpha_mask = color_mask as usize ^ ((1usize << depth_info.depth) - 1);

            if alpha_mask == 0 {
                if set.opaque.is_none() {
                    set.opaque = Some(visual);
                }
            } else {
                if set.transparent.is_none() {
                    set.transparent = Some(visual);
                }
            }
        }
    }

    set
}

#[derive(Debug, Clone, Copy)]
struct RawWindow {
    connection: *mut c_void,
    screen_id: usize,
    window_id: u32,
    visual_id: u32,
}

// Safety: The raw pointers in RawWindow point to X11 connection
// which is valid for the window's lifetime. These are used only for
// passing to wgpu which needs Send+Sync for surface creation.
unsafe impl Send for RawWindow {}
unsafe impl Sync for RawWindow {}

#[derive(Default)]
pub struct Callbacks {
    request_frame: Option<Box<dyn FnMut(RequestFrameOptions)>>,
    input: Option<Box<dyn FnMut(PlatformInput) -> gpui::DispatchEventResult>>,
    active_status_change: Option<Box<dyn FnMut(bool)>>,
    visibility_change: Option<Box<dyn FnMut(WindowVisibility)>>,
    hovered_status_change: Option<Box<dyn FnMut(bool)>>,
    resize: Option<Box<dyn FnMut(Size<Pixels>, f32)>>,
    moved: Option<Box<dyn FnMut()>>,
    should_close: Option<Box<dyn FnMut() -> bool>>,
    close: Option<Box<dyn FnOnce()>>,
    appearance_changed: Option<Box<dyn FnMut()>>,
    button_layout_changed: Option<Box<dyn FnMut()>>,
}

pub struct X11WindowState {
    pub(crate) keyboard_focus_window: xproto::Window,
    /// `activate` asked the WM for focus while the window did not have it; the keyboard-focus child
    /// takes focus when the WM grants it.
    activation_focus_pending: bool,
    /// An override-redirect pop-up opened with `focus` and an `x11_parent`, which takes the keyboard
    /// itself once mapped (`focus_override_redirect_after_map`).
    focus_on_map: bool,
    parent: Option<X11WindowStatePtr>,
    #[cfg(target_os = "linux")]
    explicit_owner: Option<X11WindowStatePtr>,
    fixed_size: bool,
    /// The device-pixel frame the app placed a window at whose geometry the app owns, or that such a
    /// window was moved to since (`keep_moved_frame`), and until when a window manager's change to it
    /// is undone (`hold_app_frame`).
    #[cfg(target_os = "linux")]
    app_frame: Option<Bounds<i32>>,
    #[cfg(target_os = "linux")]
    app_frame_held_until: Option<std::time::Instant>,
    #[cfg(target_os = "linux")]
    app_frame_restores: u8,
    /// Not override-redirect, so the user can move it with the window manager.
    #[cfg(target_os = "linux")]
    app_frame_follows: bool,
    /// A window move the app is doing itself because the window manager ignores
    /// `_NET_WM_MOVERESIZE` (`start_client_move`).
    #[cfg(target_os = "linux")]
    client_move: Option<ClientMove>,
    #[cfg(target_os = "linux")]
    owned_children: FxHashSet<xproto::Window>,
    children: FxHashSet<xproto::Window>,
    client: X11ClientStatePtr,
    executor: ForegroundExecutor,
    atoms: XcbAtoms,
    x_root_window: xproto::Window,
    x_screen_index: usize,
    visual_id: u32,
    pub(crate) counter_id: sync::Counter,
    pub(crate) last_sync_counter: Option<sync::Int64>,
    bounds: Bounds<Pixels>,
    scale_factor: f32,
    /// Taken when the window is dropped. Its GPU objects use the X connection, so they mustn't
    /// outlive the window, which a display mode switch relies on.
    pub(crate) renderer: Option<WgpuRenderer>,
    pub(crate) fast_composition: crate::fast::composition::x11::Composition,
    glass: crate::linux::glass::Glass,
    display: Rc<dyn PlatformDisplay>,
    input_handler: Option<PlatformInputHandler>,
    appearance: WindowAppearance,
    background_appearance: WindowBackgroundAppearance,
    maximized_vertical: bool,
    maximized_horizontal: bool,
    /// What Hyprland says about the window that its X11 properties don't carry.
    hyprland: HyprlandWindowState,
    hidden: bool,
    active: bool,
    /// Owned by the client's `WindowRef`, which combines the mapped state with
    /// `VisibilityNotify`; this is the last value it reported.
    visibility: WindowVisibility,
    hovered: bool,
    force_render_after_recovery: bool,
    fullscreen: bool,
    client_side_decorations_supported: bool,
    decorations: WindowDecorations,
    edge_constraints: Option<EdgeConstraints>,
    pub handle: AnyWindowHandle,
    last_insets: [u32; 4],
    accesskit_adapter: Option<accesskit_unix::Adapter>,
}

impl X11WindowState {
    fn is_transparent(&self) -> bool {
        self.background_appearance != WindowBackgroundAppearance::Opaque
    }

    fn update_transparency(&mut self) {
        let is_transparent = self.is_transparent();
        if let Some(renderer) = &mut self.renderer {
            renderer.update_transparency(is_transparent);
        }
    }
}

#[derive(Clone)]
pub(crate) struct X11WindowStatePtr {
    pub state: Rc<RefCell<X11WindowState>>,
    pub(crate) callbacks: Rc<RefCell<Callbacks>>,
    pub(crate) xcb: Rc<XCBConnection>,
    pub(crate) x_window: xproto::Window,
}

impl rwh::HasWindowHandle for RawWindow {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let Some(non_zero) = NonZeroU32::new(self.window_id) else {
            log::error!("RawWindow.window_id zero when getting window handle.");
            return Err(rwh::HandleError::Unavailable);
        };
        let mut handle = rwh::XcbWindowHandle::new(non_zero);
        handle.visual_id = NonZeroU32::new(self.visual_id);
        Ok(unsafe { rwh::WindowHandle::borrow_raw(handle.into()) })
    }
}
impl rwh::HasDisplayHandle for RawWindow {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        let Some(non_zero) = NonNull::new(self.connection) else {
            log::error!("Null RawWindow.connection when getting display handle.");
            return Err(rwh::HandleError::Unavailable);
        };
        let handle = rwh::XcbDisplayHandle::new(Some(non_zero), self.screen_id as i32);
        Ok(unsafe { rwh::DisplayHandle::borrow_raw(handle.into()) })
    }
}

impl rwh::HasWindowHandle for X11Window {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let Some(non_zero) = NonZeroU32::new(self.0.x_window) else {
            return Err(rwh::HandleError::Unavailable);
        };
        let handle = rwh::XcbWindowHandle::new(non_zero);
        Ok(unsafe { rwh::WindowHandle::borrow_raw(handle.into()) })
    }
}

impl rwh::HasDisplayHandle for X11Window {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        let connection =
            as_raw_xcb_connection::AsRawXcbConnection::as_raw_xcb_connection(&*self.0.xcb)
                as *mut _;
        let Some(non_zero) = NonNull::new(connection) else {
            return Err(rwh::HandleError::Unavailable);
        };
        let screen_id = {
            let state = self.0.state.borrow();
            u64::from(state.display.id()) as i32
        };
        let handle = rwh::XcbDisplayHandle::new(Some(non_zero), screen_id);
        Ok(unsafe { rwh::DisplayHandle::borrow_raw(handle.into()) })
    }
}

pub(crate) fn xcb_flush(xcb: &XCBConnection) {
    xcb.flush()
        .map_err(handle_connection_error)
        .context("X11 flush failed")
        .log_err();
}

pub(crate) fn check_reply<E, F, C>(
    failure_context: F,
    result: Result<VoidCookie<'_, C>, ConnectionError>,
) -> anyhow::Result<()>
where
    E: Display + Send + Sync + 'static,
    F: FnOnce() -> E,
    C: RequestConnection,
{
    result
        .map_err(handle_connection_error)
        .and_then(|response| response.check().map_err(|reply_error| anyhow!(reply_error)))
        .with_context(failure_context)
}

pub(crate) fn get_reply<E, F, C, O>(
    failure_context: F,
    result: Result<Cookie<'_, C, O>, ConnectionError>,
) -> anyhow::Result<O>
where
    E: Display + Send + Sync + 'static,
    F: FnOnce() -> E,
    C: RequestConnection,
    O: x11rb::x11_utils::TryParse,
{
    result
        .map_err(handle_connection_error)
        .and_then(|response| response.reply().map_err(|reply_error| anyhow!(reply_error)))
        .with_context(failure_context)
}

/// Sets or clears the ICCCM WM_HINTS urgency flag, preserving the other hints.
///
/// Clearing when the flag isn't set is skipped: writing it back would create a
/// WM_HINTS property on windows that never requested attention, and would add an
/// X round trip to every window state change.
fn set_wm_hints_urgency(xcb: &XCBConnection, x_window: xproto::Window, urgent: bool) {
    let mut hints = WmHints::new();
    match WmHints::get(xcb, x_window) {
        Ok(cookie) => match cookie.reply() {
            Ok(Some(existing_hints)) => hints = existing_hints,
            Ok(None) => {}
            Err(error) => {
                log::debug!("failed to read X11 WM_HINTS before setting urgency: {error}")
            }
        },
        Err(error) => {
            log::debug!("failed to request X11 WM_HINTS before setting urgency: {error}")
        }
    }

    if !urgent && !hints.urgent {
        return;
    }

    hints.urgent = urgent;
    check_reply(
        || "X11 ChangeProperty for WM_HINTS urgency failed.",
        hints.set(xcb, x_window),
    )
    .log_err();
    xcb_flush(xcb);
}

/// Convert X11 connection errors to `anyhow::Error` and panic for unrecoverable errors.
pub(crate) fn handle_connection_error(err: ConnectionError) -> anyhow::Error {
    match err {
        ConnectionError::UnknownError => anyhow!("X11 connection: Unknown error"),
        ConnectionError::UnsupportedExtension => anyhow!("X11 connection: Unsupported extension"),
        ConnectionError::MaximumRequestLengthExceeded => {
            anyhow!("X11 connection: Maximum request length exceeded")
        }
        ConnectionError::FdPassingFailed => {
            panic!("X11 connection: File descriptor passing failed")
        }
        ConnectionError::ParseError(parse_error) => {
            anyhow!(parse_error).context("Parse error in X11 response")
        }
        ConnectionError::InsufficientMemory => panic!("X11 connection: Insufficient memory"),
        ConnectionError::IoError(err) => anyhow!(err).context("X11 connection: IOError"),
        _ => anyhow!(err),
    }
}

impl X11WindowState {
    pub fn new(
        handle: AnyWindowHandle,
        client: X11ClientStatePtr,
        executor: ForegroundExecutor,
        gpu_context: gpui_wgpu::GpuContext,
        compositor_gpu: Option<CompositorGpuHint>,
        params: WindowParams,
        xcb: &Rc<XCBConnection>,
        client_side_decorations_supported: bool,
        x_main_screen_index: usize,
        x_window: xproto::Window,
        atoms: &XcbAtoms,
        scale_factor: f32,
        appearance: WindowAppearance,
        parent_window: Option<X11WindowStatePtr>,
        supports_xinput_touch: bool,
        supports_xinput_gestures: bool,
        is_bgr: bool,
    ) -> anyhow::Result<Self> {
        // Native popups are not implemented on X11 yet. Rejecting lets callers fall back to
        // gpui's in-window popovers.
        if let WindowKind::AnchoredPopup(_) = params.kind {
            return Err(PopupNotSupportedError.into());
        }

        let x_screen_index = params
            .display_id
            .map_or(x_main_screen_index, |did| u64::from(did) as usize);

        let visual_set = find_visuals(xcb, x_screen_index);

        let visual = match visual_set.transparent {
            Some(visual) => visual,
            None => {
                log::warn!("Unable to find a transparent visual",);
                visual_set.inherit
            }
        };
        log::info!("Using {:?}", visual);

        let colormap = if visual.colormap != 0 {
            visual.colormap
        } else {
            let id = xcb.generate_id()?;
            log::info!("Creating colormap {}", id);
            check_reply(
                || format!("X11 CreateColormap failed. id: {}", id),
                xcb.create_colormap(xproto::ColormapAlloc::NONE, id, visual_set.root, visual.id),
            )?;
            id
        };

        let win_aux = xproto::CreateWindowAux::new()
            // https://stackoverflow.com/questions/43218127/x11-xlib-xcb-creating-a-window-requires-border-pixel-if-specifying-colormap-wh
            .border_pixel(visual_set.black_pixel)
            .colormap(colormap)
            .override_redirect((params.kind == WindowKind::PopUp) as u32)
            .event_mask(
                xproto::EventMask::EXPOSURE
                    | xproto::EventMask::STRUCTURE_NOTIFY
                    | xproto::EventMask::FOCUS_CHANGE
                    | xproto::EventMask::KEY_PRESS
                    | xproto::EventMask::KEY_RELEASE
                    | xproto::EventMask::PROPERTY_CHANGE
                    | xproto::EventMask::VISIBILITY_CHANGE,
            );

        let mut bounds = params.bounds.to_device_pixels(scale_factor);
        if bounds.size.width.0 == 0 || bounds.size.height.0 == 0 {
            log::warn!(
                "Window bounds contain a zero value. height={}, width={}. Falling back to defaults.",
                bounds.size.height.0,
                bounds.size.width.0
            );
            bounds.size.width = 800.into();
            bounds.size.height = 600.into();
        }

        check_reply(
            || {
                format!(
                    "X11 CreateWindow failed. depth: {}, x_window: {}, visual_set.root: {}, bounds.origin.x.0: {}, bounds.origin.y.0: {}, bounds.size.width.0: {}, bounds.size.height.0: {}",
                    visual.depth,
                    x_window,
                    visual_set.root,
                    bounds.origin.x.0,
                    bounds.origin.y.0,
                    bounds.size.width.0,
                    bounds.size.height.0
                )
            },
            // CDXC:PlatformSupport 2026-09-29 WHY:
            // KWin keeps the position a window is created at (with the user-specified position hint below it no longer re-centers it), so the 2px nudge upstream added at creation moved every restored window 2px right on each launch. The nudge stays only in the default-position fallback after the geometry check.
            xcb.create_window(
                visual.depth,
                x_window,
                visual_set.root,
                bounds.origin.x.0 as i16,
                bounds.origin.y.0 as i16,
                bounds.size.width.0 as u16,
                bounds.size.height.0 as u16,
                0,
                xproto::WindowClass::INPUT_OUTPUT,
                visual.id,
                &win_aux,
            ),
        )?;

        // Collect errors during setup, so that window can be destroyed on failure.
        let setup_result = maybe!({
            // CDXC:FocusRouting 2026-09-18 WHY:
            // Focusing the toplevel lets X11 send keys to embedded Chromium under the pointer; a leaf focus window prevents that redirection.
            // GPUI must select and dispatch keys on the leaf itself because keyboard events do not propagate above the X focus window.
            // SEE-ALSO: client.rs maps this child to its owning window; Ghostex's apps/desktop/src/cef/linux_x11.rs reads the property for native handoffs.
            let keyboard_focus_window = xcb.generate_id()?;
            check_reply(
                || "X11 keyboard-focus window creation failed.",
                xcb.create_window(
                    0,
                    keyboard_focus_window,
                    x_window,
                    -1,
                    -1,
                    1,
                    1,
                    0,
                    xproto::WindowClass::INPUT_ONLY,
                    x11rb::COPY_FROM_PARENT,
                    &xproto::CreateWindowAux::new().event_mask(
                        xproto::EventMask::KEY_PRESS
                            | xproto::EventMask::KEY_RELEASE
                            | xproto::EventMask::FOCUS_CHANGE,
                    ),
                ),
            )?;
            check_reply(
                || "X11 keyboard-focus window mapping failed.",
                xcb.map_window(keyboard_focus_window),
            )?;
            check_reply(
                || "X11 keyboard-focus window property failed.",
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms._GPUI_KEYBOARD_FOCUS_WINDOW,
                    xproto::AtomEnum::WINDOW,
                    &[keyboard_focus_window],
                ),
            )?;
            let pid = std::process::id();
            check_reply(
                || "X11 ChangeProperty for _NET_WM_PID failed.",
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms._NET_WM_PID,
                    xproto::AtomEnum::CARDINAL,
                    &[pid],
                ),
            )?;

            let reply = get_reply(|| "X11 GetGeometry failed.", xcb.get_geometry(x_window))?;
            if reply.x == 0 && reply.y == 0 {
                bounds.origin.x.0 += 2;
                // Work around a bug where our rendered content appears
                // outside the window bounds when opened at the default position
                // (14px, 49px on X + Gnome + Ubuntu 22).
                let x = bounds.origin.x.0;
                let y = bounds.origin.y.0;
                check_reply(
                    || format!("X11 ConfigureWindow failed. x: {}, y: {}", x, y),
                    xcb.configure_window(x_window, &xproto::ConfigureWindowAux::new().x(x).y(y)),
                )?;
            }
            let mut glass = crate::linux::glass::Glass::default();
            glass.title = params
                .titlebar
                .as_ref()
                .and_then(|bar| bar.title.as_ref())
                .map(ToString::to_string)
                .unwrap_or_default();
            if let Some(titlebar) = params.titlebar
                && let Some(title) = titlebar.title
            {
                check_reply(
                    || "X11 ChangeProperty8 on WM_NAME failed.",
                    xcb.change_property8(
                        xproto::PropMode::REPLACE,
                        x_window,
                        xproto::AtomEnum::WM_NAME,
                        xproto::AtomEnum::STRING,
                        title.as_bytes(),
                    ),
                )?;
                check_reply(
                    || "X11 ChangeProperty8 on _NET_WM_NAME failed.",
                    xcb.change_property8(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_NAME,
                        atoms.UTF8_STRING,
                        title.as_bytes(),
                    ),
                )?;
            }

            // CDXC:PlatformSupport 2026-10-28 WHY:
            // Hyprland gives a click on an override-redirect X11 window to the focused window instead whenever the window's type says it takes no input (NOTIFICATION, TOOLTIP, MENU, POPUP_MENU, DROPDOWN_MENU, COMBO, UTILITY, SPLASH, DND, DESKTOP; `wantsFocus` in its xwayland/XSurface.cpp), so with NOTIFICATION the app modals' close button, toast buttons, chat suggestions and the Docs format bar could not be clicked on Omarchy. TOOLBAR is a floating type outside that list, which Hyprland also maps without giving it focus. The window stays override-redirect, so window managers still leave it unmanaged: no decorations, no taskbar or alt-tab entry, no focus change, placed where the app puts it, as every X11 server already delivered pointer input to it.
            if params.kind == WindowKind::PopUp {
                check_reply(
                    || "X11 ChangeProperty32 setting window type for pop-up failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_WINDOW_TYPE,
                        xproto::AtomEnum::ATOM,
                        &[atoms._NET_WM_WINDOW_TYPE_TOOLBAR],
                    ),
                )?;
            }

            // CDXC:PlatformSupport 2026-10-28 WHY:
            // A floating window opened without a parent (Ghostex's capture panel, prompt and editor,
            // Docs note windows) carried no WM_TRANSIENT_FOR and the default NORMAL type, so tiling
            // window managers (Hyprland on Omarchy) tiled it beside the app. The DIALOG type is the
            // standard "float this" hint every tiling manager honours; no modal state is set, so the
            // window still lets the app behind it be used, and a window with a parent keeps the
            // transient hint below and the type it had.
            if params.kind == WindowKind::Floating && parent_window.is_none() {
                check_reply(
                    || "X11 ChangeProperty32 setting window type for floating window failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_WINDOW_TYPE,
                        xproto::AtomEnum::ATOM,
                        &[atoms._NET_WM_WINDOW_TYPE_DIALOG],
                    ),
                )?;
            }

            if params.kind == WindowKind::Floating || params.kind == WindowKind::Dialog {
                if let Some(parent_window) = parent_window.as_ref().map(|w| w.x_window) {
                    // WM_TRANSIENT_FOR hint indicating the main application window. For floating windows, we set
                    // a parent window (WM_TRANSIENT_FOR) such that the window manager knows where to
                    // place the floating window in relation to the main window.
                    // https://specifications.freedesktop.org/wm-spec/1.4/ar01s05.html
                    check_reply(
                        || "X11 ChangeProperty32 setting WM_TRANSIENT_FOR for floating window failed.",
                        xcb.change_property32(
                            xproto::PropMode::REPLACE,
                            x_window,
                            atoms.WM_TRANSIENT_FOR,
                            xproto::AtomEnum::WINDOW,
                            &[parent_window],
                        ),
                    )?;
                }
            }

            #[cfg(target_os = "linux")]
            let explicit_owner = params.x11_parent.and(parent_window.clone());
            let parent = if params.kind == WindowKind::Dialog
                && let Some(parent) = parent_window
            {
                parent.add_child(x_window);

                Some(parent)
            } else {
                None
            };

            if params.kind == WindowKind::Dialog {
                // _NET_WM_WINDOW_TYPE_DIALOG indicates that this is a dialog (floating) window
                // https://specifications.freedesktop.org/wm-spec/1.4/ar01s05.html
                check_reply(
                    || "X11 ChangeProperty32 setting window type for dialog window failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_WINDOW_TYPE,
                        xproto::AtomEnum::ATOM,
                        &[atoms._NET_WM_WINDOW_TYPE_DIALOG],
                    ),
                )?;

                // We set the modal state for dialog windows, so that the window manager
                // can handle it appropriately (e.g., prevent interaction with the parent window
                // while the dialog is open).
                check_reply(
                    || "X11 ChangeProperty32 setting modal state for dialog window failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_STATE,
                        xproto::AtomEnum::ATOM,
                        &[atoms._NET_WM_STATE_MODAL],
                    ),
                )?;
            }

            check_reply(
                || "X11 ChangeProperty32 setting protocols failed.",
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms.WM_PROTOCOLS,
                    xproto::AtomEnum::ATOM,
                    &[atoms.WM_DELETE_WINDOW, atoms._NET_WM_SYNC_REQUEST],
                ),
            )?;

            get_reply(
                || "X11 sync protocol initialize failed.",
                sync::initialize(xcb, 3, 1),
            )?;
            let sync_request_counter = xcb.generate_id()?;
            check_reply(
                || "X11 sync CreateCounter failed.",
                sync::create_counter(xcb, sync_request_counter, sync::Int64 { lo: 0, hi: 0 }),
            )?;

            check_reply(
                || "X11 ChangeProperty32 setting sync request counter failed.",
                xcb.change_property32(
                    xproto::PropMode::REPLACE,
                    x_window,
                    atoms._NET_WM_SYNC_REQUEST_COUNTER,
                    xproto::AtomEnum::CARDINAL,
                    &[sync_request_counter],
                ),
            )?;

            let mut xi_event_mask = xinput::XIEventMask::MOTION
                | xinput::XIEventMask::BUTTON_PRESS
                | xinput::XIEventMask::BUTTON_RELEASE
                | xinput::XIEventMask::ENTER
                | xinput::XIEventMask::LEAVE;
            if supports_xinput_touch {
                xi_event_mask |= xinput::XIEventMask::TOUCH_BEGIN
                    | xinput::XIEventMask::TOUCH_UPDATE
                    | xinput::XIEventMask::TOUCH_END;
            }
            if supports_xinput_gestures {
                // x11rb 0.13 doesn't define XIEventMask constants for gesture
                // events, so we construct them from the event opcodes (each
                // XInput event type N maps to mask bit N).
                xi_event_mask |=
                    xinput::XIEventMask::from(1u32 << xinput::GESTURE_PINCH_BEGIN_EVENT)
                        | xinput::XIEventMask::from(1u32 << xinput::GESTURE_PINCH_UPDATE_EVENT)
                        | xinput::XIEventMask::from(1u32 << xinput::GESTURE_PINCH_END_EVENT);
            }
            check_reply(
                || "X11 XiSelectEvents failed.",
                xcb.xinput_xi_select_events(
                    x_window,
                    &[xinput::EventMask {
                        deviceid: XINPUT_ALL_DEVICE_GROUPS,
                        mask: vec![xi_event_mask],
                    }],
                ),
            )?;

            check_reply(
                || "X11 XiSelectEvents for device changes failed.",
                xcb.xinput_xi_select_events(
                    x_window,
                    &[xinput::EventMask {
                        deviceid: XINPUT_ALL_DEVICES,
                        mask: vec![
                            xinput::XIEventMask::HIERARCHY | xinput::XIEventMask::DEVICE_CHANGED,
                        ],
                    }],
                ),
            )?;

            xcb_flush(xcb);

            let mut renderer = {
                let raw_window = RawWindow {
                    connection: as_raw_xcb_connection::AsRawXcbConnection::as_raw_xcb_connection(
                        xcb,
                    ) as *mut _,
                    screen_id: x_screen_index,
                    window_id: x_window,
                    visual_id: visual.id,
                };
                let config = WgpuSurfaceConfig {
                    // Note: this has to be done after the GPU init, or otherwise
                    // the sizes are immediately invalidated.
                    size: query_render_extent(xcb, x_window)?,
                    // We set it to transparent by default, even if we have client-side
                    // decorations, since those seem to work on X11 even without `true` here.
                    // If the window appearance changes, then the renderer will get updated
                    // too
                    transparent: false,
                    preferred_present_mode: None,
                };
                WgpuRenderer::new(gpu_context, &raw_window, config, compositor_gpu)?
            };

            renderer.set_subpixel_layout(is_bgr);
            renderer.set_presents_through_xwayland(
                xcb.extension_information("XWAYLAND")
                    .log_err()
                    .flatten()
                    .is_some(),
            );

            // Set max window size hints based on the GPU's maximum texture dimension.
            // This prevents the window from being resized larger than what the GPU can render.
            let max_texture_size = renderer.max_texture_size();
            let mut size_hints = WmSizeHints::new();
            if let Some(size) = params.window_min_size {
                size_hints.min_size =
                    Some((f32::from(size.width) as i32, f32::from(size.height) as i32));
            }
            size_hints.max_size = Some((max_texture_size as i32, max_texture_size as i32));
            // CDXC:PlatformSupport 2026-09-24 WHY:
            // A fixed-size Linux window needs equal physical-pixel size hints. Programmatic fit-height resizes update both limits, so dialogs are not trapped at their first-frame estimate.
            let fixed_size = cfg!(target_os = "linux") && !params.is_resizable;
            if fixed_size {
                let dimensions = (bounds.size.width.0, bounds.size.height.0);
                size_hints.min_size = Some(dimensions);
                size_hints.max_size = Some(dimensions);
            }
            // CDXC:PlatformSupport 2026-09-29 WHY:
            // Without a position in WM_NORMAL_HINTS, KWin applied its own placement (centered) and ignored the origin the window was created at, so a window reopened at its saved frame always came back centered. A user-specified position is the one window managers keep; KWin puts the window's visible frame there, which is the origin `bounds()` reports back.
            size_hints.position = Some((
                x11rb::properties::WmSizeHintsSpecification::UserSpecified,
                bounds.origin.x.0,
                bounds.origin.y.0,
            ));
            check_reply(
                || {
                    format!(
                        "X11 change of WM_SIZE_HINTS failed. max_size: {:?}",
                        max_texture_size
                    )
                },
                size_hints.set_normal_hints(xcb, x_window),
            )?;

            if let Some(image) = params.icon {
                // https://specifications.freedesktop.org/wm-spec/1.4/ar01s05.html#id-1.6.13
                let property_size = 2 + (image.width() * image.height()) as usize;
                let mut property_data: Vec<u32> = Vec::with_capacity(property_size);
                property_data.push(image.width());
                property_data.push(image.height());
                property_data.extend(image.pixels().map(|px| {
                    let [r, g, b, a]: [u8; 4] = px.0;
                    u32::from_le_bytes([b, g, r, a])
                }));

                check_reply(
                    || "X11 ChangeProperty32 for _NET_ICON_NAME failed.",
                    xcb.change_property32(
                        xproto::PropMode::REPLACE,
                        x_window,
                        atoms._NET_WM_ICON,
                        xproto::AtomEnum::CARDINAL,
                        &property_data,
                    ),
                )?;
            }

            let display = Rc::new(X11Display::new(xcb, scale_factor, x_screen_index)?);

            #[cfg(target_os = "linux")]
            // CDXC:PlatformSupport 2026-11-14 WHY: a Floating window opened without `x11_parent`
            // (the chat's answer and reply box, among others) was not held, so on Omarchy's floating
            // workspaces it opened at 1100x760; every Floating or Dialog window is placed by the app,
            // resizable or not, so on Hyprland they are all held.
            let app_frame = (params.kind == WindowKind::PopUp
                || (app_frame_needs_holding_on_hyprland()
                    && (matches!(params.kind, WindowKind::Floating | WindowKind::Dialog)
                        || (fixed_size && explicit_owner.is_some()))))
            .then_some(Bounds {
                origin: Point {
                    x: bounds.origin.x.0,
                    y: bounds.origin.y.0,
                },
                size: Size {
                    width: bounds.size.width.0,
                    height: bounds.size.height.0,
                },
            });

            // Only a pop-up with an owner: a work area dropdown (no owner) that took the keyboard
            // would deactivate the main window, which closes it.
            #[cfg(target_os = "linux")]
            let focus_on_map =
                params.kind == WindowKind::PopUp && params.focus && explicit_owner.is_some();
            #[cfg(not(target_os = "linux"))]
            let focus_on_map = false;

            Ok(Self {
                #[cfg(target_os = "linux")]
                explicit_owner,
                fixed_size,
                #[cfg(target_os = "linux")]
                app_frame,
                #[cfg(target_os = "linux")]
                app_frame_held_until: None,
                #[cfg(target_os = "linux")]
                app_frame_restores: 0,
                #[cfg(target_os = "linux")]
                app_frame_follows: params.kind != WindowKind::PopUp,
                #[cfg(target_os = "linux")]
                client_move: None,
                #[cfg(target_os = "linux")]
                owned_children: FxHashSet::default(),
                parent,
                keyboard_focus_window,
                activation_focus_pending: false,
                focus_on_map,
                children: FxHashSet::default(),
                client,
                executor,
                display,
                x_root_window: visual_set.root,
                x_screen_index,
                visual_id: visual.id,
                bounds: bounds.to_pixels(scale_factor),
                scale_factor,
                renderer: Some(renderer),
                fast_composition: crate::fast::composition::x11::Composition::new(
                    xcb,
                    x_window,
                    visual.depth,
                    visual.id,
                    supports_xinput_touch,
                ),
                atoms: *atoms,
                input_handler: None,
                active: false,
                // The window is not mapped until the client sees `MapNotify`.
                visibility: WindowVisibility::Hidden,
                hovered: false,
                force_render_after_recovery: false,
                fullscreen: false,
                maximized_vertical: false,
                maximized_horizontal: false,
                hyprland: HyprlandWindowState::default(),
                hidden: false,
                appearance,
                handle,
                glass,
                background_appearance: WindowBackgroundAppearance::Opaque,
                client_side_decorations_supported,
                decorations: WindowDecorations::Server,
                last_insets: [0, 0, 0, 0],
                edge_constraints: None,
                accesskit_adapter: None,
                counter_id: sync_request_counter,
                last_sync_counter: None,
            })
        });

        if setup_result.is_err() {
            check_reply(
                || "X11 DestroyWindow failed while cleaning it up after setup failure.",
                xcb.destroy_window(x_window),
            )?;
            xcb_flush(xcb);
        }

        setup_result
    }

    fn content_size(&self) -> Size<Pixels> {
        self.bounds.size
    }
}

/// CDXC:PlatformSupport 2026-11-14 WHY:
/// Omarchy's floating workspaces give every window that opens on them a window rule (float, `min(1100, 64%) x min(760, 68%)`, centred with a cascade) that Hyprland also applies to override-redirect windows and to an owned window's fixed min = max size, so a 24px modal close button, a toast, a tooltip, a composer menu or an app modal opened as a 1100x760 window (an invisible one over the app for the pop-ups) away from where the app put it. A window whose frame the app owns (override-redirect, and on Hyprland every Floating or Dialog window and every fixed-size window with an owner) puts the app's frame back when the window manager changes it in the moments after it maps; a later move, such as the user dragging a dialog, is left alone. Other window managers already keep these frames, so nothing changes there.
#[cfg(target_os = "linux")]
fn app_frame_needs_holding_on_hyprland() -> bool {
    std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some()
}

/// CDXC:PlatformSupport 2026-11-15 WHY:
/// Hyprland's maximize (`zoom` there, Omarchy's titlebar `□`, a key binding) sets no `_NET_WM_STATE` on an X11 window, so `is_maximized` was always false and Ghostex's maximize button never turned into Restore. On Hyprland the state is asked of Hyprland itself: after each resize, since maximizing and restoring a floating window resize it, and after the window's own `zoom`, which a lone tiled window survives at the same size; for the window's address, which is learnt the first time the window draws while it is Hyprland's active window.
#[cfg(target_os = "linux")]
impl X11WindowStatePtr {
    fn hyprland_maximized(&self) -> bool {
        let state = self.state.borrow();
        let hyprland = &state.hyprland;
        if let Some(maximized) = hyprland.maximized.get() {
            return maximized;
        }
        if hyprland.address.borrow().is_none() && state.active && !hyprland.address_asked.get() {
            hyprland.address_asked.set(true);
            *hyprland.address.borrow_mut() = hyprland_active_window_address(&state.glass.title);
        }
        let Some(address) = hyprland.address.borrow().clone() else {
            return false;
        };
        let maximized = hyprland_window_maximized(&address).unwrap_or(false);
        hyprland.maximized.set(Some(maximized));
        maximized
    }
}

impl X11WindowStatePtr {
    /// Lays the window out again at a new scale (`set_x11_scale_factor`). The X window keeps its
    /// size in device pixels, as it would if the window manager left it alone, so its logical size
    /// changes and GPUI hears of it through the resize callback.
    pub(crate) fn set_scale_factor(&self, scale_factor: f32) {
        let (content_size, scale_factor) = {
            let mut state = self.state.borrow_mut();
            let previous = state.scale_factor;
            if (previous - scale_factor).abs() < f32::EPSILON {
                return;
            }
            state.bounds = state
                .bounds
                .map(|value| px(f32::from(value) * previous / scale_factor));
            state.scale_factor = scale_factor;
            if let Some(display) =
                X11Display::new(&self.xcb, scale_factor, state.x_screen_index).log_err()
            {
                state.display = Rc::new(display);
            }
            (state.content_size(), scale_factor)
        };
        if let Some(fun) = self.callbacks.borrow_mut().resize.as_mut() {
            fun(content_size, scale_factor);
        }
    }
}

#[cfg(target_os = "linux")]
const APP_FRAME_HOLD: std::time::Duration = std::time::Duration::from_millis(1500);
/// A window manager that keeps forcing its frame wins after this many restores, so the app is never
/// left believing in a frame the window doesn't have.
#[cfg(target_os = "linux")]
const APP_FRAME_MAX_RESTORES: u8 = 3;

impl X11WindowStatePtr {
    /// Starts the moments after a map in which a window manager's change to the app's frame is undone.
    #[cfg(target_os = "linux")]
    fn hold_app_frame(&self) {
        let mut state = self.state.borrow_mut();
        if state.app_frame.is_some() {
            state.app_frame_held_until = Some(std::time::Instant::now() + APP_FRAME_HOLD);
            state.app_frame_restores = 0;
        }
    }

    /// Puts the app's frame back when a window manager moved or resized the window while it is held,
    /// and says so, so the frame the window manager forced is never handed to the app (a pop-up that
    /// fits itself to its content would otherwise keep the forced width).
    #[cfg(target_os = "linux")]
    fn restore_app_frame(&self, reported: Bounds<i32>) -> bool {
        let frame = {
            let mut state = self.state.borrow_mut();
            let Some(frame) = state.app_frame else {
                return false;
            };
            if frame == reported
                || state.app_frame_restores >= APP_FRAME_MAX_RESTORES
                || state
                    .app_frame_held_until
                    .is_none_or(|until| std::time::Instant::now() > until)
            {
                return false;
            }
            state.app_frame_restores += 1;
            frame
        };
        if self.return_to_owner_workspace_on_hyprland(frame) {
            return true;
        }
        check_reply(
            || "X11 ConfigureWindow restoring the app's frame failed.",
            self.xcb.configure_window(
                self.x_window,
                &xproto::ConfigureWindowAux::new()
                    .x(frame.origin.x)
                    .y(frame.origin.y)
                    .width(frame.size.width as u32)
                    .height(frame.size.height as u32),
            ),
        )
        .log_err();
        xcb_flush(&self.xcb);
        true
    }

    /// When Hyprland mapped a window the app placed over its owner on another workspace than the
    /// owner's, moves it to the owner's workspace through Hyprland, which puts it back where the
    /// app placed it, and says so; `restore_app_frame` must not move it with ConfigureWindow then.
    ///
    /// CDXC:PlatformSupport 2026-12-03 WHY:
    /// Issue #1051 (Hyprland 0.56, XWayland, a scale 1 and a scale 2 monitor): Settings never opened. Hyprland maps a new X11 window on its focused monitor (the one under the pointer, which may not be the one Ghostex is on) and moves a window whose frame lies on another monitor onto that one, at the same offset from the monitor's corner (`CWindowTarget::desiredGeometry`). Putting the app's frame back with ConfigureWindow then sent it off every screen: Hyprland reads a floating X11 window's configure request against the monitor the window is on now (`CWindow::xwaylandPositionToReal`), and XWayland lays the monitors out side by side in X pixels, so a frame on the other monitor came out past that monitor's edge (Settings at X 7975, over a Ghostex window on the scale 1 monitor, read against the scale 2 monitor at logical x 3440 came out at x 7427, beyond its right edge at 6512). Moving the window to its owner's workspace, Hyprland's own move, keeps that offset on the owner's monitor (`moveWindowToWorkspace`), which undoes the map's move exactly; the window follows the move when it has the keyboard, so typing still reaches it, and Hyprland then places the pointer on it unless `cursor:no_warps` is set. Only a window whose frame was placed over its owner moves: a Live page left on another display keeps the plain restore.
    #[cfg(target_os = "linux")]
    fn return_to_owner_workspace_on_hyprland(&self, frame: Bounds<i32>) -> bool {
        if !app_frame_needs_holding_on_hyprland() {
            return false;
        }
        let (title, owner_address, owner_title) = {
            let state = self.state.borrow();
            let Some(owner) = state.explicit_owner.as_ref() else {
                return false;
            };
            let owner = owner.state.borrow();
            let owner_frame = owner.bounds.scale(owner.scale_factor);
            let center = Point {
                x: ScaledPixels(frame.origin.x as f32 + frame.size.width as f32 / 2.0),
                y: ScaledPixels(frame.origin.y as f32 + frame.size.height as f32 / 2.0),
            };
            if !owner_frame.contains(&center) || state.glass.title.is_empty() {
                return false;
            }
            let owner_address = owner.hyprland.address.borrow().clone();
            (
                state.glass.title.clone(),
                owner_address,
                owner.glass.title.clone(),
            )
        };
        let Some(clients) = hyprland_clients_of_this_process() else {
            return false;
        };
        let most_recent = |title: &str, except: Option<&str>| {
            clients
                .iter()
                .filter(|client| client.title == title && Some(client.address.as_str()) != except)
                .min_by_key(|client| client.focus_history)
        };
        // The owner's address is learnt while it is Hyprland's active window (`hyprland_maximized`).
        let owner = owner_address
            .and_then(|address| clients.iter().find(|client| client.address == address))
            .or_else(|| most_recent(&owner_title, None));
        let Some(owner) = owner else {
            return false;
        };
        let Some(window) = most_recent(&title, Some(&owner.address)) else {
            return false;
        };
        if window.workspace_id == owner.workspace_id {
            return false;
        }
        let Some(workspace) = owner.workspace_selector() else {
            return false;
        };
        move_hyprland_window_to_workspace(&window.address, &workspace, window.focus_history == 0)
    }

    /// Takes where the window is now for the app's frame, once a change to it was not undone.
    ///
    /// CDXC:PlatformSupport 2026-12-30 WHY:
    /// GitHub issue #3243: a Live page opened on the other monitor and moved to Ghostex's with Super+drag was held to the frame it had opened with. Hidden by a click in Ghostex and shown again, which activates it, it went back there: off both monitors, since Hyprland read that frame against the monitor the page was on, and the next time to the other monitor. Ghostex kept each of those as the page's place. So a window the user moved is held where they left it.
    #[cfg(target_os = "linux")]
    fn keep_moved_frame(state: &mut X11WindowState) {
        if state.app_frame_follows && state.app_frame.is_some() {
            let scale = state.scale_factor;
            state.app_frame = Some(
                state
                    .bounds
                    .map(|side| (f32::from(side) * scale).round() as i32),
            );
        }
    }

    #[cfg(target_os = "linux")]
    fn set_app_frame_size(&self, width: i32, height: i32) {
        if let Some(frame) = self.state.borrow_mut().app_frame.as_mut() {
            frame.size = Size { width, height };
        }
    }

    #[cfg(target_os = "linux")]
    fn set_app_frame_origin(&self, x: i32, y: i32) {
        if let Some(frame) = self.state.borrow_mut().app_frame.as_mut() {
            frame.origin = Point { x, y };
        }
    }
}

/// Where the pointer and the window's top-left corner were, in root device pixels, when a move
/// the app does itself started.
#[cfg(target_os = "linux")]
struct ClientMove {
    pointer: Point<i32>,
    origin: Point<i32>,
    /// Wakes the thread that has Hyprland move the window (`HyprlandMove`) on each pointer step;
    /// dropping it ends the move. `None` when Hyprland could not name the window, and the window
    /// moves itself with ConfigureWindow.
    hyprland: Option<std::sync::mpsc::Sender<()>>,
    /// Hyprland's cursor at the press, which the ConfigureWindow move follows instead of the
    /// motion's root position (`start_hyprland_move`); `None` when Hyprland doesn't answer.
    cursor: Option<HyprlandCursor>,
}

/// Hyprland's cursor position at the press, in its logical coordinates, and the X pixels in one
/// logical pixel.
#[cfg(target_os = "linux")]
struct HyprlandCursor {
    start: Point<f64>,
    x_pixels_per_logical: f64,
}

#[cfg(target_os = "linux")]
impl HyprlandCursor {
    fn at_press() -> Option<Self> {
        let start = hyprland_cursor_position()?;
        let options: serde_json::Value = serde_json::from_str(&hyprland_request(
            "j/getoption xwayland:force_zero_scaling",
        )?)
        .ok()?;
        let zero_scaling = options
            .get("bool")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                options
                    .get("int")
                    .and_then(serde_json::Value::as_i64)
                    .map(|value| value != 0)
            })?;
        // Only XWayland's zero scaling gives X pixels other than Hyprland's logical ones; then
        // they are the device pixels of the monitor under the cursor.
        let x_pixels_per_logical = if zero_scaling {
            let monitors: serde_json::Value =
                serde_json::from_str(&hyprland_request("j/monitors")?).ok()?;
            monitors.as_array()?.iter().find_map(|monitor| {
                let number = |key: &str| monitor.get(key).and_then(serde_json::Value::as_f64);
                let scale = number("scale").filter(|scale| *scale > 0.0)?;
                let (x, y) = (number("x")?, number("y")?);
                let width = number("width")? / scale;
                let height = number("height")? / scale;
                (start.x >= x && start.x < x + width && start.y >= y && start.y < y + height)
                    .then_some(scale)
            })?
        } else {
            1.0
        };
        Some(Self {
            start,
            x_pixels_per_logical,
        })
    }

    /// The cursor's travel since the press in X pixels.
    fn travel(&self) -> Option<Point<i32>> {
        let now = hyprland_cursor_position()?;
        Some(Point {
            x: ((now.x - self.start.x) * self.x_pixels_per_logical).round() as i32,
            y: ((now.y - self.start.y) * self.x_pixels_per_logical).round() as i32,
        })
    }
}

/// What Hyprland says about a window that its X11 properties don't carry, read on demand. The
/// cells let `is_maximized` fill it in under the shared borrow `window_bounds` holds.
#[derive(Default)]
struct HyprlandWindowState {
    /// The window's Hyprland address, learnt while it is Hyprland's active window.
    address: RefCell<Option<String>>,
    /// The address was asked for since the window last took focus.
    address_asked: std::cell::Cell<bool>,
    /// Hyprland's maximize, asked again after each resize.
    maximized: std::cell::Cell<Option<bool>>,
}

/// The window being moved as Hyprland knows it: its address and its top-left corner in
/// Hyprland's logical coordinates.
#[cfg(target_os = "linux")]
struct HyprlandMove {
    address: String,
    at: Point<f64>,
}

/// CDXC:PlatformSupport 2026-11-24 WHY:
/// User: "moving the app around is really broken now.. jitters a ton", after the 2026-11-14 fixes for a jerky move and black flashes. A window moving itself under Hyprland's XWayland can't follow the pointer position X11 reports: XWayland makes a motion's root position from the window's X position plus the pointer's place on its Wayland surface, and while the window moves those two update at different moments, so the root position runs ahead by the last step. Following it moved the window further, which moved the root position further: the window overshot by up to 138 logical pixels and swung back about 40 times in one drag, with ConfigureWindow and with Hyprland's move dispatch alike (measured in a nested Hyprland 0.56.2 at scale 2, docs/2026-11-23/window-move-jitter/). Both moves therefore follow Hyprland's own cursor position (`j/cursorpos`), which doesn't depend on the window and kept it within 7 pixels of the pointer with no swing; a motion only says when to look. The 2026-11-14 reasons stay: Hyprland animates every position an X11 window asks for, so `no_anim` is on during the move; under a fractional scale (Omarchy's 1.6) a ConfigureWindow position lands at a fraction of a logical pixel and Hyprland rounds it into a size one pixel off, so the window resized and flashed black on every step, hence Hyprland's move dispatch in whole logical pixels, from a thread that sends only the newest position. Hyprland's own Super+drag can't be started for the window instead: its `mouse` dispatcher (`hyprctl dispatch mouse`, `hl.dsp.window.drag()`) only starts a drag from a key binding's press. The window is found as Hyprland's active window, which the press that started the move made it, checked against this process's id; when that fails the window moves itself with ConfigureWindow, steered by Hyprland's cursor too (`HyprlandCursor`), and by the root position only when Hyprland doesn't answer.
#[cfg(target_os = "linux")]
fn start_hyprland_move() -> Option<std::sync::mpsc::Sender<()>> {
    let window = hyprland_active_window()?;
    let start = hyprland_cursor_position()?;
    let (sender, steps) = std::sync::mpsc::channel::<()>();
    std::thread::Builder::new()
        .name("hyprland-move".into())
        .spawn(move || {
            let animation_off = set_hyprland_window_prop(&window.address, "no_anim", "1");
            let mut lua = true;
            let mut placed = None;
            // Waits for the next step, then skips the ones queued behind it.
            while steps.recv().is_ok() {
                while steps.try_recv().is_ok() {}
                let Some(cursor) = hyprland_cursor_position() else {
                    continue;
                };
                let to = (
                    (window.at.x + cursor.x - start.x).round() as i64,
                    (window.at.y + cursor.y - start.y).round() as i64,
                );
                if placed == Some(to) {
                    continue;
                }
                placed = Some(to);
                lua = move_hyprland_window(&window.address, to, lua);
            }
            if let Some(to) = placed {
                count_hyprland_window_where_dropped(&window.address, to);
            }
            if animation_off {
                set_hyprland_window_prop(&window.address, "no_anim", "unset");
            }
        })
        .log_err()?;
    Some(sender)
}

/// CDXC:PlatformSupport 2026-11-14 DECISION:
/// User: "make double clicking titlebar on omarchy full screen the app (regular full screen like pressing maximise button in the new floating titlebar in omarchy 4.5)". Omarchy's window rules give every window `suppress_event = "maximize"`, so the `_NET_WM_STATE` maximize request `zoom` sends elsewhere was dropped and a double-click on a drag strip did nothing. On Hyprland `zoom` sends what Omarchy's titlebar maximize button and its double-click send (workspace-modes.lua): `hl.dsp.window.fullscreen({ mode = "maximized", action = "toggle" })` for the window, which a second double-click undoes; an older Hyprland gets `fullscreen 1`, the same toggle for its active window. The window is Hyprland's active window, which the double-click made it, checked against this process's id.
#[cfg(target_os = "linux")]
fn toggle_hyprland_maximize(address: Option<String>) {
    // A window that knows its address (`X11WindowStatePtr::hyprland_maximized`) is toggled at
    // once, so the next frame already reads the new state; a single tiled window keeps its size
    // when maximized, which leaves no resize to refresh it from.
    if let Some(address) = address {
        send_hyprland_maximize_toggle(&address);
        return;
    }
    std::thread::Builder::new()
        .name("hyprland-maximize".into())
        .spawn(|| {
            let Some(window) = hyprland_active_window() else {
                return;
            };
            send_hyprland_maximize_toggle(&window.address);
        })
        .log_err();
}

#[cfg(target_os = "linux")]
fn send_hyprland_maximize_toggle(address: &str) {
    let lua = format!(
        r#"dispatch hl.dsp.window.fullscreen({{ mode = "maximized", action = "toggle", window = "address:{address}" }})"#
    );
    if !hyprland_request(&lua).is_some_and(|answer| answer.trim() == "ok") {
        hyprland_request("dispatch fullscreen 1");
    }
}

/// Omarchy's minimize, which its floating workspaces' titlebar `−` and Super+M run.
#[cfg(target_os = "linux")]
const OMARCHY_MINIMIZE_COMMAND: &str = "omarchy-hyprland-window-minimize";

/// CDXC:PlatformSupport 2026-11-15 WHY:
/// Ghostex shows a minimize button on Hyprland (user, 2026-11-15: "please on arch show the close/minimize/maximise buttons on the top right like on windows"), but Hyprland has no minimize of its own: it ignores the ICCCM iconify request `minimize` sends elsewhere (the window stays on its workspace). On Hyprland `minimize` runs Omarchy's minimize for the window instead, which moves it to Omarchy's hidden minimized workspace, from where Omarchy's dock brings it back; Omarchy minimizes only on its floating workspaces, the ones the dock shows on, and leaves the window where it is on any other. Ghostex shows its minimize button only where that command exists (apps/desktop/src/linux_hyprland.rs). The window is Hyprland's active window, which the click on the button made it, checked against this process's id.
#[cfg(target_os = "linux")]
fn minimize_on_hyprland() {
    std::thread::Builder::new()
        .name("hyprland-minimize".into())
        .spawn(|| {
            let Some(window) = hyprland_active_window() else {
                return;
            };
            std::process::Command::new(OMARCHY_MINIMIZE_COMMAND)
                .arg(&window.address)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status()
                .log_err();
        })
        .log_err();
}

/// The address of Hyprland's active window when it is this process's window titled `title` (any
/// title when empty).
#[cfg(target_os = "linux")]
fn hyprland_active_window_address(title: &str) -> Option<String> {
    let window: serde_json::Value =
        serde_json::from_str(&hyprland_request("j/activewindow")?).ok()?;
    if window.get("pid")?.as_u64()? != u64::from(std::process::id()) {
        return None;
    }
    if !title.is_empty() && window.get("title")?.as_str()? != title {
        return None;
    }
    Some(window.get("address")?.as_str()?.to_string())
}

/// Whether Hyprland has the window at `address` maximized (its fullscreen mode 1, which Omarchy's
/// maximize and `zoom` set); `None` when Hyprland doesn't answer or no longer knows the window.
#[cfg(target_os = "linux")]
fn hyprland_window_maximized(address: &str) -> Option<bool> {
    let clients: serde_json::Value = serde_json::from_str(&hyprland_request("j/clients")?).ok()?;
    let window = clients.as_array()?.iter().find(|client| {
        client.get("address").and_then(serde_json::Value::as_str) == Some(address)
    })?;
    Some(window.get("fullscreen")?.as_i64()? == 1)
}

/// One of this process's windows as Hyprland lists it (`j/clients`).
#[cfg(target_os = "linux")]
struct HyprlandClient {
    address: String,
    title: String,
    workspace_id: i64,
    workspace_name: String,
    /// 0 for the window with the keyboard, higher the longer ago it had it.
    focus_history: i64,
}

#[cfg(target_os = "linux")]
impl HyprlandClient {
    fn workspace_selector(&self) -> Option<String> {
        hyprland_workspace_selector(self.workspace_id, &self.workspace_name)
    }
}

/// A workspace as a dispatch names it: its id, or the name of a special or named workspace; `None`
/// for a name a dispatch can't carry.
#[cfg(target_os = "linux")]
fn hyprland_workspace_selector(id: i64, name: &str) -> Option<String> {
    if id > 0 {
        return Some(id.to_string());
    }
    if name.is_empty() || name.contains(|character: char| matches!(character, '"' | '\\' | '\n')) {
        return None;
    }
    Some(if name.starts_with("special:") {
        name.to_string()
    } else {
        format!("name:{name}")
    })
}

/// Has Hyprland count the window on the monitor it was dropped on, `at` in its logical coordinates.
///
/// CDXC:PlatformSupport 2026-12-30 WHY:
/// GitHub issue #3243: Hyprland's move request leaves a window counted on the monitor it was on; only its own Super+drag counts it anew. A Live page dragged by its top edge to the other monitor was shown there, but its place for the X server was read off the first monitor, past every other one, so Ghostex took it for out of reach and put it in the middle of its main window. The window goes to the workspace that monitor shows, which shifts it, and back to where it was dropped, in one request so neither shows; the mouse stays (`cursor.no_warps`), and the window keeps the keyboard.
#[cfg(target_os = "linux")]
fn count_hyprland_window_where_dropped(address: &str, at: (i64, i64)) -> Option<()> {
    let ask = |request: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&hyprland_request(request)?).ok()
    };
    let (clients, monitors) = (ask("j/clients")?, ask("j/monitors")?);
    let window = clients
        .as_array()?
        .iter()
        .find(|client| client["address"] == address)?;
    let middle = (
        at.0 as f64 + window["size"][0].as_f64()? / 2.0,
        at.1 as f64 + window["size"][1].as_f64()? / 2.0,
    );
    let monitor = monitors.as_array()?.iter().find(|monitor| {
        let number = |name: &str| monitor[name].as_f64().unwrap_or_default();
        let turned = monitor["transform"].as_i64().unwrap_or_default() % 2 == 1;
        let (across, down) = if turned {
            ("height", "width")
        } else {
            ("width", "height")
        };
        let holds = |place: f64, start: f64, length: f64| {
            (start..start + length / number("scale").max(0.1)).contains(&place)
        };
        holds(middle.0, number("x"), number(across)) && holds(middle.1, number("y"), number(down))
    })?;
    if monitor["id"] == window["monitor"] {
        return None;
    }
    let shown = &monitor["activeWorkspace"];
    let workspace = hyprland_workspace_selector(shown["id"].as_i64()?, shown["name"].as_str()?)?;
    let (x, y) = at;
    let lua = format!(
        r#"eval local kept = hl.get_config("cursor.no_warps"); hl.config({{ cursor = {{ no_warps = true }} }}); local moved, problem = pcall(function() hl.dispatch(hl.dsp.window.move({{ workspace = "{workspace}", follow = true, window = "address:{address}" }})); hl.dispatch(hl.dsp.window.move({{ x = {x}, y = {y}, window = "address:{address}" }})) end); hl.config({{ cursor = {{ no_warps = kept }} }}); if not moved then error(problem) end"#
    );
    if !hyprland_request(&lua).is_some_and(|answer| answer.trim() == "ok") {
        move_hyprland_window_to_workspace(address, &workspace, true);
        move_hyprland_window(address, at, true);
    }
    Some(())
}

/// This process's windows as Hyprland lists them; `None` when Hyprland doesn't answer.
#[cfg(target_os = "linux")]
fn hyprland_clients_of_this_process() -> Option<Vec<HyprlandClient>> {
    let clients: serde_json::Value = serde_json::from_str(&hyprland_request("j/clients")?).ok()?;
    let pid = u64::from(std::process::id());
    Some(
        clients
            .as_array()?
            .iter()
            .filter_map(|client| {
                if client.get("pid")?.as_u64()? != pid {
                    return None;
                }
                let workspace = client.get("workspace")?;
                Some(HyprlandClient {
                    address: client.get("address")?.as_str()?.to_string(),
                    title: client.get("title")?.as_str()?.to_string(),
                    workspace_id: workspace.get("id")?.as_i64()?,
                    workspace_name: workspace
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    // -1 for a window that never had the keyboard.
                    focus_history: client
                        .get("focusHistoryID")
                        .and_then(serde_json::Value::as_i64)
                        .filter(|id| *id >= 0)
                        .unwrap_or(i64::MAX),
                })
            })
            .collect(),
    )
}

/// Moves the window at `address` to `workspace` (a dispatch's workspace selector), following it
/// when `follow`, in Hyprland's Lua dispatch (0.56 and later) or the older one; answers whether
/// Hyprland did it.
#[cfg(target_os = "linux")]
fn move_hyprland_window_to_workspace(address: &str, workspace: &str, follow: bool) -> bool {
    let lua = format!(
        r#"dispatch hl.dsp.window.move({{ workspace = "{workspace}", follow = {follow}, window = "address:{address}" }})"#
    );
    if hyprland_request(&lua).is_some_and(|answer| answer.trim() == "ok") {
        return true;
    }
    let dispatcher = if follow {
        "movetoworkspace"
    } else {
        "movetoworkspacesilent"
    };
    hyprland_request(&format!(
        "dispatch {dispatcher} {workspace},address:{address}"
    ))
    .is_some_and(|answer| answer.trim() == "ok")
}

/// Moves the window to `to` in Hyprland's logical coordinates, in its Lua dispatch (0.56 and
/// later) while `lua` and the older one otherwise; answers whether the Lua dispatch is the one
/// to use next time.
#[cfg(target_os = "linux")]
fn move_hyprland_window(address: &str, to: (i64, i64), lua: bool) -> bool {
    let (x, y) = to;
    let lua_request = format!(
        r#"dispatch hl.dsp.window.move({{ x = {x}, y = {y}, window = "address:{address}" }})"#
    );
    if lua && hyprland_request(&lua_request).is_some_and(|answer| answer.trim() == "ok") {
        return true;
    }
    hyprland_request(&format!(
        "dispatch movewindowpixel exact {x} {y},address:{address}"
    ));
    false
}

/// One request on Hyprland's request socket and its answer.
#[cfg(target_os = "linux")]
fn hyprland_request(request: &str) -> Option<String> {
    use std::io::{Read as _, Write as _};
    let signature = std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE")?;
    let runtime = std::env::var_os("XDG_RUNTIME_DIR")?;
    let mut socket = std::os::unix::net::UnixStream::connect(
        std::path::Path::new(&runtime)
            .join("hypr")
            .join(signature)
            .join(".socket.sock"),
    )
    .ok()?;
    let timeout = Some(std::time::Duration::from_millis(250));
    socket.set_read_timeout(timeout).ok()?;
    socket.set_write_timeout(timeout).ok()?;
    socket.write_all(request.as_bytes()).ok()?;
    let mut answer = String::new();
    socket.take(1024 * 1024).read_to_string(&mut answer).ok()?;
    Some(answer)
}

/// Hyprland's active window when this process owns it.
#[cfg(target_os = "linux")]
fn hyprland_active_window() -> Option<HyprlandMove> {
    let window: serde_json::Value =
        serde_json::from_str(&hyprland_request("j/activewindow")?).ok()?;
    if window.get("pid")?.as_u64()? != u64::from(std::process::id()) {
        return None;
    }
    let at = window.get("at")?.as_array()?;
    Some(HyprlandMove {
        address: window.get("address")?.as_str()?.to_string(),
        at: Point {
            x: at.first()?.as_f64()?,
            y: at.get(1)?.as_f64()?,
        },
    })
}

/// Where Hyprland has the cursor, in its logical coordinates.
#[cfg(target_os = "linux")]
fn hyprland_cursor_position() -> Option<Point<f64>> {
    let cursor: serde_json::Value = serde_json::from_str(&hyprland_request("j/cursorpos")?).ok()?;
    Some(Point {
        x: cursor.get("x")?.as_f64()?,
        y: cursor.get("y")?.as_f64()?,
    })
}

/// Sets a window property, in the Lua dispatch of Hyprland 0.56 and later or the older one.
#[cfg(target_os = "linux")]
fn set_hyprland_window_prop(address: &str, prop: &str, value: &str) -> bool {
    [
        format!(
            r#"dispatch hl.dsp.window.set_prop({{ prop = "{prop}", value = "{value}", window = "address:{address}" }})"#
        ),
        format!("dispatch setprop address:{address} {prop} {value}"),
    ]
    .iter()
    .any(|request| hyprland_request(request).is_some_and(|answer| answer.trim() == "ok"))
}

/// CDXC:PlatformSupport 2026-11-14 WHY:
/// On Omarchy a Ghostex window without a title bar (the page window a `ghostex show` card opens, the app modals) could not be dragged by its top band: Hyprland's XWayland window manager lists `_NET_WM_MOVERESIZE` as supported but drops the message (0.56 `CXWM::handleClientMessage` handles only `_NET_WM_STATE`, `WM_CHANGE_STATE`, `_NET_ACTIVE_WINDOW` and the Wayland and drag-and-drop messages), so `start_window_move` asked for a move nobody made. On Hyprland the window moves itself instead: it keeps the press's pointer grab, follows the pointer (`start_hyprland_move`) and stops at the release. Other window managers still get `_NET_WM_MOVERESIZE`.
#[cfg(target_os = "linux")]
fn window_manager_ignores_moveresize() -> bool {
    app_frame_needs_holding_on_hyprland()
}

#[cfg(target_os = "linux")]
impl X11WindowStatePtr {
    /// Starts a move the app does itself (`window_manager_ignores_moveresize`) from where the
    /// pointer and the window are now.
    fn start_client_move(&self) -> anyhow::Result<()> {
        let x_root_window = self.state.borrow().x_root_window;
        let pointer = get_reply(
            || "X11 QueryPointer before moving the window failed.",
            self.xcb.query_pointer(self.x_window),
        )?;
        let origin = get_reply(
            || "X11 TranslateCoordinates before moving the window failed.",
            self.xcb
                .translate_coordinates(self.x_window, x_root_window, 0, 0),
        )?;
        let hyprland = start_hyprland_move();
        let cursor = if hyprland.is_none() {
            HyprlandCursor::at_press()
        } else {
            None
        };
        let mut state = self.state.borrow_mut();
        // The user placing the window ends the moments in which the window manager's changes
        // to the app's frame are undone (`hold_app_frame`).
        state.app_frame_held_until = None;
        state.client_move = Some(ClientMove {
            pointer: Point {
                x: pointer.root_x as i32,
                y: pointer.root_y as i32,
            },
            origin: Point {
                x: origin.dst_x as i32,
                y: origin.dst_y as i32,
            },
            hyprland,
            cursor,
        });
        Ok(())
    }

    /// Follows the pointer during a move the app does itself, on a motion at root position
    /// `root_x`, `root_y` (which steers it only when Hyprland's cursor can't,
    /// `start_hyprland_move`); false when there is none, so the motion is the app's.
    pub(crate) fn continue_client_move(&self, root_x: i32, root_y: i32) -> bool {
        let Some((x, y, hyprland)) = self.state.borrow().client_move.as_ref().map(|moving| {
            let travel = moving
                .cursor
                .as_ref()
                .and_then(HyprlandCursor::travel)
                .unwrap_or(Point {
                    x: root_x - moving.pointer.x,
                    y: root_y - moving.pointer.y,
                });
            (
                moving.origin.x + travel.x,
                moving.origin.y + travel.y,
                moving
                    .hyprland
                    .as_ref()
                    .map(|hyprland| hyprland.send(()).is_ok()),
            )
        }) else {
            return false;
        };
        if hyprland == Some(true) {
            // Where that is for the X server, on another monitor too, is reported (`set_bounds`).
            return true;
        }
        // A move in the moments after the window opened is the user's, not one to undo.
        self.set_app_frame_origin(x, y);
        // Not waited on: a round trip per pointer step held up the next step.
        self.xcb
            .configure_window(self.x_window, &xproto::ConfigureWindowAux::new().x(x).y(y))
            .map(|cookie| cookie.ignore_error())
            .log_err();
        xcb_flush(&self.xcb);
        true
    }

    /// Ends a move the app does itself; true when one was running.
    pub(crate) fn end_client_move(&self) -> bool {
        self.state.borrow_mut().client_move.take().is_some()
    }
}

pub(crate) struct X11Window(pub X11WindowStatePtr);

impl Drop for X11Window {
    fn drop(&mut self) {
        let mut state = self.0.state.borrow_mut();

        if let Some(parent) = state.parent.as_ref() {
            parent.state.borrow_mut().children.remove(&self.0.x_window);
        }

        #[cfg(target_os = "linux")]
        if let Some(owner) = state.explicit_owner.as_ref() {
            owner
                .state
                .borrow_mut()
                .owned_children
                .remove(&self.0.x_window);
        }

        crate::fast::composition::x11::Composition::destroy(&state.fast_composition);
        // The renderer's GPU objects use the X connection, and a display mode switch closes the
        // connection once no window is left in the client's window map, so both go now.
        state.renderer.take();

        maybe!({
            check_reply(
                || "X11 DestroyWindow failure.",
                self.0.xcb.destroy_window(self.0.x_window),
            )?;
            xcb_flush(&self.0.xcb);

            anyhow::Ok(())
        })
        .log_err();
        let client = state.client.clone();
        let executor = state.executor.clone();
        drop(state);

        client.drop_window(self.0.x_window);
        let this_ptr = self.0.clone();
        executor.spawn(async move { this_ptr.close() }).detach();
    }
}

enum WmHintPropertyState {
    // Remove = 0,
    // Add = 1,
    Toggle = 2,
}

impl X11Window {
    pub fn new(
        handle: AnyWindowHandle,
        client: X11ClientStatePtr,
        executor: ForegroundExecutor,
        gpu_context: gpui_wgpu::GpuContext,
        compositor_gpu: Option<CompositorGpuHint>,
        params: WindowParams,
        xcb: &Rc<XCBConnection>,
        client_side_decorations_supported: bool,
        x_main_screen_index: usize,
        x_window: xproto::Window,
        atoms: &XcbAtoms,
        scale_factor: f32,
        appearance: WindowAppearance,
        parent_window: Option<X11WindowStatePtr>,
        supports_xinput_touch: bool,
        supports_xinput_gestures: bool,
        is_bgr: bool,
    ) -> anyhow::Result<Self> {
        let ptr = X11WindowStatePtr {
            state: Rc::new(RefCell::new(X11WindowState::new(
                handle,
                client,
                executor,
                gpu_context,
                compositor_gpu,
                params,
                xcb,
                client_side_decorations_supported,
                x_main_screen_index,
                x_window,
                atoms,
                scale_factor,
                appearance,
                parent_window,
                supports_xinput_touch,
                supports_xinput_gestures,
                is_bgr,
            )?)),
            callbacks: Rc::new(RefCell::new(Callbacks::default())),
            xcb: xcb.clone(),
            x_window,
        };

        let state = ptr.state.borrow_mut();
        ptr.set_wm_properties(state)?;
        #[cfg(target_os = "linux")]
        if let Some(owner) = ptr.state.borrow().explicit_owner.as_ref() {
            owner.state.borrow_mut().owned_children.insert(x_window);
        }

        Ok(Self(ptr))
    }

    fn set_wm_hints<C: Display + Send + Sync + 'static, F: FnOnce() -> C>(
        &self,
        failure_context: F,
        wm_hint_property_state: WmHintPropertyState,
        prop1: u32,
        prop2: u32,
    ) -> anyhow::Result<()> {
        let state = self.0.state.borrow();
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms._NET_WM_STATE,
            [wm_hint_property_state as u32, prop1, prop2, 1, 0],
        );
        check_reply(
            failure_context,
            self.0.xcb.send_event(
                false,
                state.x_root_window,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                message,
            ),
        )?;
        xcb_flush(&self.0.xcb);
        Ok(())
    }

    fn get_root_position(
        &self,
        position: Point<Pixels>,
    ) -> anyhow::Result<TranslateCoordinatesReply> {
        let state = self.0.state.borrow();
        get_reply(
            || "X11 TranslateCoordinates failed.",
            self.0.xcb.translate_coordinates(
                self.0.x_window,
                state.x_root_window,
                (f32::from(position.x) * state.scale_factor) as i16,
                (f32::from(position.y) * state.scale_factor) as i16,
            ),
        )
    }

    fn send_moveresize(&self, flag: u32) -> anyhow::Result<()> {
        let state = self.0.state.borrow();

        check_reply(
            || "X11 UngrabPointer before move/resize of window failed.",
            self.0.xcb.ungrab_pointer(x11rb::CURRENT_TIME),
        )?;

        let pointer = get_reply(
            || "X11 QueryPointer before move/resize of window failed.",
            self.0.xcb.query_pointer(self.0.x_window),
        )?;
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms._NET_WM_MOVERESIZE,
            [
                pointer.root_x as u32,
                pointer.root_y as u32,
                flag,
                0, // Left mouse button
                0,
            ],
        );
        check_reply(
            || "X11 SendEvent to move/resize window failed.",
            self.0.xcb.send_event(
                false,
                state.x_root_window,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                message,
            ),
        )?;

        xcb_flush(&self.0.xcb);
        Ok(())
    }
}

impl X11WindowStatePtr {
    /// Gives an override-redirect pop-up opened with `focus` and an `x11_parent` the keyboard once it
    /// is mapped.
    ///
    /// CDXC:PlatformSupport 2026-11-14 WHY: no window manager manages an override-redirect window,
    /// so the focus `activate` asks it for (`_NET_ACTIVE_WINDOW`) never comes, and keys kept going to
    /// the window under it. Ghostex's chat menus open as override-redirect pop-ups on Hyprland, so
    /// Omarchy's open rule never places them before the app does (popup_frame.rs
    /// `menu_window_kind`), and their search field, arrow keys and Escape need the keyboard; an X11
    /// menu takes it itself, as here.
    pub(crate) fn focus_override_redirect_after_map(&self) {
        let keyboard_focus_window = {
            let mut state = self.state.borrow_mut();
            if !std::mem::take(&mut state.focus_on_map) {
                return;
            }
            state.keyboard_focus_window
        };
        self.xcb
            .set_input_focus(
                xproto::InputFocus::POINTER_ROOT,
                keyboard_focus_window,
                xproto::Time::CURRENT_TIME,
            )
            .log_err();
        xcb_flush(&self.xcb);
    }

    /// Moves X focus from the toplevel to its keyboard-focus child when the WM grants focus that
    /// `activate` asked for. Only focus arriving from outside the window (`Ancestor`, `Nonlinear`)
    /// counts: focus coming back from an inferior is an embedded client's own handoff, and focus
    /// already on an inferior needs no move.
    pub(crate) fn focus_keyboard_window_after_activation(&self, detail: xproto::NotifyDetail) {
        let keyboard_focus_window = {
            let mut state = self.state.borrow_mut();
            if !std::mem::take(&mut state.activation_focus_pending) {
                return;
            }
            state.keyboard_focus_window
        };
        if detail != xproto::NotifyDetail::ANCESTOR && detail != xproto::NotifyDetail::NONLINEAR {
            return;
        }
        self.xcb
            .set_input_focus(
                xproto::InputFocus::POINTER_ROOT,
                keyboard_focus_window,
                xproto::Time::CURRENT_TIME,
            )
            .log_err();
        xcb_flush(&self.xcb);
    }

    pub fn should_close(&self) -> bool {
        let mut cb = self.callbacks.borrow_mut();
        if let Some(mut should_close) = cb.should_close.take() {
            let result = (should_close)();
            cb.should_close = Some(should_close);
            result
        } else {
            true
        }
    }

    pub fn property_notify(&self, event: xproto::PropertyNotifyEvent) -> anyhow::Result<()> {
        let state = self.state.borrow_mut();
        if event.atom == state.atoms._NET_WM_STATE {
            self.set_wm_properties(state)?;
        } else if event.atom == state.atoms._GTK_EDGE_CONSTRAINTS {
            self.set_edge_constraints(state)?;
        }
        Ok(())
    }

    fn set_edge_constraints(
        &self,
        mut state: std::cell::RefMut<X11WindowState>,
    ) -> anyhow::Result<()> {
        let reply = get_reply(
            || "X11 GetProperty for _GTK_EDGE_CONSTRAINTS failed.",
            self.xcb.get_property(
                false,
                self.x_window,
                state.atoms._GTK_EDGE_CONSTRAINTS,
                xproto::AtomEnum::CARDINAL,
                0,
                4,
            ),
        )?;

        if reply.value_len != 0 {
            if let Ok(bytes) = reply.value[0..4].try_into() {
                let atom = u32::from_ne_bytes(bytes);
                let edge_constraints = EdgeConstraints::from_atom(atom);
                state.edge_constraints.replace(edge_constraints);
            } else {
                log::error!("Failed to parse GTK_EDGE_CONSTRAINTS");
            }
        }

        Ok(())
    }

    fn set_wm_properties(
        &self,
        mut state: std::cell::RefMut<X11WindowState>,
    ) -> anyhow::Result<()> {
        let reply = get_reply(
            || "X11 GetProperty for _NET_WM_STATE failed.",
            self.xcb.get_property(
                false,
                self.x_window,
                state.atoms._NET_WM_STATE,
                xproto::AtomEnum::ATOM,
                0,
                u32::MAX,
            ),
        )?;

        let atoms = reply
            .value
            .chunks_exact(4)
            .map(|chunk| u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));

        let was_active = state.active;
        state.active = false;
        state.fullscreen = false;
        state.maximized_vertical = false;
        state.maximized_horizontal = false;
        state.hidden = false;

        for atom in atoms {
            if atom == state.atoms._NET_WM_STATE_FOCUSED {
                state.active = true;
            } else if atom == state.atoms._NET_WM_STATE_FULLSCREEN {
                state.fullscreen = true;
            } else if atom == state.atoms._NET_WM_STATE_MAXIMIZED_VERT {
                state.maximized_vertical = true;
            } else if atom == state.atoms._NET_WM_STATE_MAXIMIZED_HORZ {
                state.maximized_horizontal = true;
            } else if atom == state.atoms._NET_WM_STATE_HIDDEN {
                state.hidden = true;
            }
        }

        let active = state.active && state.visibility.is_visible();
        state.glass.set_active(active);

        // The urgency hint has no withdrawal signal of its own; ICCCM leaves that to
        // the client, and focus is the conventional means for the user to zero it.
        if state.active && !was_active {
            set_wm_hints_urgency(&self.xcb, self.x_window, false);
            state.hyprland.address_asked.set(false);
        }

        Ok(())
    }

    pub fn add_child(&self, child: xproto::Window) {
        let mut state = self.state.borrow_mut();
        state.children.insert(child);
    }

    pub fn is_blocked(&self) -> bool {
        let state = self.state.borrow();
        !state.children.is_empty()
    }

    pub fn close(&self) {
        let state = self.state.borrow();
        let client = state.client.clone();
        #[allow(clippy::mutable_key_type)]
        let children = state.children.clone();
        #[cfg(target_os = "linux")]
        let children = children
            .union(&state.owned_children)
            .copied()
            .collect::<Vec<_>>();
        drop(state);

        if let Some(client) = client.get_client() {
            for child in children {
                if let Some(child_window) = client.get_window(child) {
                    child_window.close();
                }
            }
        }

        let mut callbacks = self.callbacks.borrow_mut();
        if let Some(fun) = callbacks.close.take() {
            fun()
        }
    }

    pub fn refresh(&self, mut request_frame_options: RequestFrameOptions) {
        request_frame_options.force_render |= self.state.borrow().glass.needs_frame();
        let callback = self.callbacks.borrow_mut().request_frame.take();
        if let Some(mut fun) = callback {
            // Expose events can present a frame before the refresh timer runs,
            // so every frame request must rebuild stale atlas references after recovery.
            request_frame_options.force_render |=
                std::mem::take(&mut self.state.borrow_mut().force_render_after_recovery);
            fun(request_frame_options);
            self.callbacks.borrow_mut().request_frame = Some(fun);
        }
    }

    pub fn handle_input(&self, input: PlatformInput) {
        if self.is_blocked() {
            return;
        }
        let callback = self.callbacks.borrow_mut().input.take();
        if let Some(mut fun) = callback {
            let result = fun(input.clone());
            self.callbacks.borrow_mut().input = Some(fun);
            if !result.propagate {
                return;
            }
        }
        if let PlatformInput::KeyDown(event) = input {
            // only allow shift modifier when inserting text
            if event.keystroke.modifiers.is_subset_of(&Modifiers::shift()) {
                let mut state = self.state.borrow_mut();
                if let Some(mut input_handler) = state.input_handler.take() {
                    if let Some(key_char) = &event.keystroke.key_char {
                        drop(state);
                        input_handler.replace_text_in_range(None, key_char);
                        state = self.state.borrow_mut();
                    }
                    state.input_handler = Some(input_handler);
                }
            }
        }
    }

    pub fn handle_ime_commit(&self, text: String) {
        if self.is_blocked() {
            return;
        }
        let mut state = self.state.borrow_mut();
        if let Some(mut input_handler) = state.input_handler.take() {
            drop(state);
            input_handler.replace_text_in_range(None, &text);
            let mut state = self.state.borrow_mut();
            state.input_handler = Some(input_handler);
        }
    }

    pub fn handle_ime_preedit(&self, text: String) {
        if self.is_blocked() {
            return;
        }
        let mut state = self.state.borrow_mut();
        if let Some(mut input_handler) = state.input_handler.take() {
            drop(state);
            input_handler.replace_and_mark_text_in_range(None, &text, None);
            let mut state = self.state.borrow_mut();
            state.input_handler = Some(input_handler);
        }
    }

    pub fn handle_ime_unmark(&self) {
        if self.is_blocked() {
            return;
        }
        let mut state = self.state.borrow_mut();
        if let Some(mut input_handler) = state.input_handler.take() {
            drop(state);
            input_handler.unmark_text();
            let mut state = self.state.borrow_mut();
            state.input_handler = Some(input_handler);
        }
    }

    pub fn handle_ime_delete(&self) {
        if self.is_blocked() {
            return;
        }
        let mut state = self.state.borrow_mut();
        if let Some(mut input_handler) = state.input_handler.take() {
            drop(state);
            if let Some(marked) = input_handler.marked_text_range() {
                input_handler.replace_text_in_range(Some(marked), "");
            }
            let mut state = self.state.borrow_mut();
            state.input_handler = Some(input_handler);
        }
    }

    pub fn get_ime_area(&self) -> Option<Bounds<ScaledPixels>> {
        let mut state = self.state.borrow_mut();
        let scale_factor = state.scale_factor;
        let mut bounds: Option<Bounds<Pixels>> = None;
        if let Some(mut input_handler) = state.input_handler.take() {
            drop(state);
            if let Some(selection) = input_handler.selected_text_range(true) {
                bounds = input_handler.bounds_for_range(selection.range);
            }
            let mut state = self.state.borrow_mut();
            state.input_handler = Some(input_handler);
        };
        bounds.map(|b| b.scale(scale_factor))
    }

    pub fn set_bounds(&self, bounds: Bounds<i32>) -> anyhow::Result<()> {
        #[cfg(target_os = "linux")]
        if self.restore_app_frame(bounds) {
            let mut state = self.state.borrow_mut();
            if let Some(value) = state.last_sync_counter.take() {
                check_reply(
                    || "X11 sync SetCounter failed.",
                    sync::set_counter(&self.xcb, state.counter_id, value),
                )?;
            }
            return Ok(());
        }
        let (is_resize, content_size, scale_factor) = {
            let mut state = self.state.borrow_mut();
            let bounds = bounds.map(|f| px(f as f32 / state.scale_factor));

            let is_resize = bounds.size.width != state.bounds.size.width
                || bounds.size.height != state.bounds.size.height;

            // If it's a resize event (only width/height changed), we ignore `bounds.origin`
            // because it contains wrong values.
            if is_resize {
                state.bounds.size = bounds.size;
                state.hyprland.maximized.set(None);
                // CDXC:PlatformSupport 2026-09-29 WHY:
                // Keeping the old origin on a resize left `bounds()` at the requested position after the window manager grew a client-decorated window by its `_GTK_FRAME_EXTENTS` and moved it out by the inset, while a later move reported the real one. The two differ by the inset, so a saved and restored window shifted on every launch. The real position is read from the server instead.
                if let Some(position) = get_reply(
                    || "X11 TranslateCoordinates after resize failed.",
                    self.xcb
                        .translate_coordinates(self.x_window, state.x_root_window, 0, 0),
                )
                .log_err()
                {
                    state.bounds.origin.x = px(position.dst_x as f32 / state.scale_factor);
                    state.bounds.origin.y = px(position.dst_y as f32 / state.scale_factor);
                }
            } else {
                state.bounds = bounds;
            }
            #[cfg(target_os = "linux")]
            Self::keep_moved_frame(&mut state);

            let gpu_size = query_render_extent(&self.xcb, self.x_window)?;
            if let Some(renderer) = &mut state.renderer {
                renderer.update_drawable_size(gpu_size);
            }
            let result = (is_resize, state.content_size(), state.scale_factor);
            if let Some(value) = state.last_sync_counter.take() {
                check_reply(
                    || "X11 sync SetCounter failed.",
                    sync::set_counter(&self.xcb, state.counter_id, value),
                )?;
            }
            result
        };

        let mut callbacks = self.callbacks.borrow_mut();
        if let Some(ref mut fun) = callbacks.resize {
            fun(content_size, scale_factor)
        }

        if !is_resize && let Some(ref mut fun) = callbacks.moved {
            fun();
        }

        Ok(())
    }

    pub fn set_active(&self, focus: bool) {
        let callback = self.callbacks.borrow_mut().active_status_change.take();
        if let Some(mut fun) = callback {
            fun(focus);
            self.callbacks.borrow_mut().active_status_change = Some(fun);
        }
        if let Some(adapter) = self.state.borrow_mut().accesskit_adapter.as_mut() {
            adapter.update_window_focus_state(focus);
        }
    }

    pub fn set_hovered(&self, focus: bool) {
        let callback = self.callbacks.borrow_mut().hovered_status_change.take();
        if let Some(mut fun) = callback {
            fun(focus);
            self.callbacks.borrow_mut().hovered_status_change = Some(fun);
        }
    }

    pub fn set_visibility(&self, visibility: WindowVisibility) {
        if std::mem::replace(&mut self.state.borrow_mut().visibility, visibility) == visibility {
            return;
        }
        {
            let mut state = self.state.borrow_mut();
            let active = state.active && visibility.is_visible();
            state.glass.set_active(active);
        }
        let callback = self.callbacks.borrow_mut().visibility_change.take();
        if let Some(mut fun) = callback {
            fun(visibility);
            self.callbacks.borrow_mut().visibility_change = Some(fun);
        }
    }

    pub fn set_appearance(&mut self, appearance: WindowAppearance) {
        let mut state = self.state.borrow_mut();
        state.appearance = appearance;
        state.update_transparency();
        state.appearance = appearance;
        drop(state);
        let callback = self.callbacks.borrow_mut().appearance_changed.take();
        if let Some(mut fun) = callback {
            fun();
            self.callbacks.borrow_mut().appearance_changed = Some(fun);
        }
    }

    pub fn set_button_layout(&self) {
        let callback = self.callbacks.borrow_mut().button_layout_changed.take();
        if let Some(mut fun) = callback {
            fun();
            self.callbacks.borrow_mut().button_layout_changed = Some(fun);
        }
    }
}

impl PlatformWindow for X11Window {
    fn bounds(&self) -> Bounds<Pixels> {
        self.0.state.borrow().bounds
    }

    fn is_maximized(&self) -> bool {
        #[cfg(target_os = "linux")]
        if window_manager_ignores_moveresize() {
            return self.0.hyprland_maximized();
        }
        let state = self.0.state.borrow();

        // A maximized window that gets minimized will still retain its maximized state.
        !state.hidden && state.maximized_vertical && state.maximized_horizontal
    }

    fn window_bounds(&self) -> WindowBounds {
        let state = self.0.state.borrow();
        if self.is_maximized() {
            WindowBounds::Maximized(state.bounds)
        } else {
            WindowBounds::Windowed(state.bounds)
        }
    }

    fn inner_window_bounds(&self) -> WindowBounds {
        let state = self.0.state.borrow();
        if self.is_maximized() {
            WindowBounds::Maximized(state.bounds)
        } else {
            let mut bounds = state.bounds;
            let [left, right, top, bottom] = state.last_insets;

            let [left, right, top, bottom] = [
                px((left as f32) / state.scale_factor),
                px((right as f32) / state.scale_factor),
                px((top as f32) / state.scale_factor),
                px((bottom as f32) / state.scale_factor),
            ];

            bounds.origin.x += left;
            bounds.origin.y += top;
            bounds.size.width -= left + right;
            bounds.size.height -= top + bottom;

            WindowBounds::Windowed(bounds)
        }
    }

    fn content_size(&self) -> Size<Pixels> {
        // After the wgpu migration, X11WindowState::content_size() returns logical pixels
        // (bounds.size is already divided by scale_factor in set_bounds), so no further
        // division is needed here. This matches the Wayland implementation.
        self.0.state.borrow().content_size()
    }

    fn resize(&mut self, size: Size<Pixels>) {
        #[cfg(target_os = "linux")]
        {
            let scale_factor = self.0.state.borrow().scale_factor;
            let device_size = size.to_device_pixels(scale_factor);
            self.0
                .set_app_frame_size(device_size.width.0, device_size.height.0);
        }
        let state = self.0.state.borrow();
        let size = size.to_device_pixels(state.scale_factor);
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        if state.fixed_size {
            let mut hints = WmSizeHints::new();
            let dimensions = (width as i32, height as i32);
            hints.min_size = Some(dimensions);
            hints.max_size = Some(dimensions);
            if check_reply(
                || "X11 fixed-size window hints update failed",
                hints.set_normal_hints(&*self.0.xcb, self.0.x_window),
            )
            .log_err()
            .is_none()
            {
                return;
            }
        }

        check_reply(
            || {
                format!(
                    "X11 ConfigureWindow failed. width: {}, height: {}",
                    width, height
                )
            },
            self.0.xcb.configure_window(
                self.0.x_window,
                &xproto::ConfigureWindowAux::new()
                    .width(width)
                    .height(height),
            ),
        )
        .log_err();
        xcb_flush(&self.0.xcb);
    }

    #[cfg(target_os = "linux")]
    fn set_x11_frame(&mut self, frame: Bounds<Pixels>) -> bool {
        let (scale, fixed_size) = {
            let state = self.0.state.borrow();
            (state.scale_factor, state.fixed_size)
        };
        let Bounds { origin, size } = frame.to_device_pixels(scale);
        self.0.set_app_frame_origin(origin.x.0, origin.y.0);
        self.0.set_app_frame_size(size.width.0, size.height.0);
        if fixed_size {
            // Its size hints have to allow the new size first.
            self.resize(frame.size);
        }
        // One request: a size and then a place showed the new size at the old place for a moment.
        let moved = check_reply(
            || "X11 window placement failed",
            self.0.xcb.configure_window(
                self.0.x_window,
                &xproto::ConfigureWindowAux::new()
                    .x(origin.x.0)
                    .y(origin.y.0)
                    .width(size.width.0.max(1) as u32)
                    .height(size.height.0.max(1) as u32),
            ),
        )
        .log_err()
        .is_some();
        xcb_flush(&self.0.xcb);
        moved
    }

    #[cfg(target_os = "linux")]
    fn set_x11_frame_in_parent(&mut self, frame: Bounds<Pixels>) -> bool {
        let bounds = {
            let state = self.0.state.borrow();
            let Some(owner) = state.explicit_owner.as_ref() else {
                return false;
            };
            let owner = owner.state.borrow();
            if owner.renderer.is_none() {
                return false;
            }
            Bounds::new(owner.bounds.origin + frame.origin, frame.size)
        };
        if self.bounds() == bounds {
            return true;
        }
        self.resize(bounds.size);
        let scale = self.0.state.borrow().scale_factor;
        let origin = bounds.to_device_pixels(scale).origin;
        self.0.set_app_frame_origin(origin.x.0, origin.y.0);
        let moved = check_reply(
            || "X11 transient window placement failed",
            self.0.xcb.configure_window(
                self.0.x_window,
                &xproto::ConfigureWindowAux::new()
                    .x(origin.x.0)
                    .y(origin.y.0),
            ),
        )
        .log_err()
        .is_some();
        xcb_flush(&self.0.xcb);
        moved
    }

    fn scale_factor(&self) -> f32 {
        self.0.state.borrow().scale_factor
    }

    fn appearance(&self) -> WindowAppearance {
        self.0.state.borrow().appearance
    }

    fn display(&self) -> Option<Rc<dyn PlatformDisplay>> {
        Some(self.0.state.borrow().display.clone())
    }

    fn mouse_position(&self) -> Point<Pixels> {
        get_reply(
            || "X11 QueryPointer failed.",
            self.0.xcb.query_pointer(self.0.x_window),
        )
        .log_err()
        .map_or(Point::new(Pixels::ZERO, Pixels::ZERO), |reply| {
            let scale_factor = self.0.state.borrow().scale_factor;
            Point::new(
                px(reply.win_x as f32 / scale_factor),
                px(reply.win_y as f32 / scale_factor),
            )
        })
    }

    fn modifiers(&self) -> Modifiers {
        self.0
            .state
            .borrow()
            .client
            .0
            .upgrade()
            .map(|ref_cell| ref_cell.borrow().modifiers)
            .unwrap_or_default()
    }

    fn capslock(&self) -> gpui::Capslock {
        self.0
            .state
            .borrow()
            .client
            .0
            .upgrade()
            .map(|ref_cell| ref_cell.borrow().capslock)
            .unwrap_or_default()
    }

    fn set_input_handler(&mut self, input_handler: PlatformInputHandler) {
        self.0.state.borrow_mut().input_handler = Some(input_handler);
    }

    fn take_input_handler(&mut self) -> Option<PlatformInputHandler> {
        self.0.state.borrow_mut().input_handler.take()
    }

    fn prompt(
        &self,
        _level: PromptLevel,
        _msg: &str,
        _detail: Option<&str>,
        _answers: &[PromptButton],
    ) -> Option<futures::channel::oneshot::Receiver<usize>> {
        None
    }

    fn activate(&self) {
        // CDXC:PlatformSupport 2026-09-11 WHY:
        // Windows created with show=false stay unmapped until activation; requesting focus alone cannot reveal them.
        // SEE-ALSO: gpui/src/window.rs (initial mapping respects show).
        #[cfg(target_os = "linux")]
        self.0.hold_app_frame();
        if check_reply(
            || "X11 MapWindow on activation failed.",
            self.0.xcb.map_window(self.0.x_window),
        )
        .log_err()
        .is_none()
        {
            return;
        }
        let data = [1, xproto::Time::CURRENT_TIME.into(), 0, 0, 0];
        let message = xproto::ClientMessageEvent::new(
            32,
            self.0.x_window,
            self.0.state.borrow().atoms._NET_ACTIVE_WINDOW,
            data,
        );
        self.0
            .xcb
            .send_event(
                false,
                self.0.state.borrow().x_root_window,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                message,
            )
            .log_err();
        // CDXC:FocusRouting 2026-09-26 WHY:
        // Activation is the WM's to grant (`_NET_ACTIVE_WINDOW` above; upstream stopped forcing SetInputFocus on the toplevel so the WM's focus policy holds). GPUI still has to put the keyboard on its leaf child once it has focus, or keys go to embedded Chromium under the pointer. A window that already holds focus moves it to the leaf now; otherwise the leaf takes it when the WM's FocusIn arrives (`focus_keyboard_window_after_activation`).
        let (active, keyboard_focus_window) = {
            let state = self.0.state.borrow();
            (state.active, state.keyboard_focus_window)
        };
        if active {
            self.0
                .xcb
                .set_input_focus(
                    xproto::InputFocus::POINTER_ROOT,
                    keyboard_focus_window,
                    xproto::Time::CURRENT_TIME,
                )
                .log_err();
        } else {
            self.0.state.borrow_mut().activation_focus_pending = true;
        }
        xcb_flush(&self.0.xcb);
    }

    fn request_attention(&self) {
        if self.is_active() {
            return;
        }

        set_wm_hints_urgency(&self.0.xcb, self.0.x_window, true);
    }

    fn is_active(&self) -> bool {
        self.0.state.borrow().active
    }

    fn visibility(&self) -> WindowVisibility {
        self.0.state.borrow().visibility
    }

    fn is_hovered(&self) -> bool {
        self.0.state.borrow().hovered
    }

    fn set_title(&mut self, title: &str) {
        self.0.state.borrow_mut().glass.title = title.to_owned();
        check_reply(
            || "X11 ChangeProperty8 on WM_NAME failed.",
            self.0.xcb.change_property8(
                xproto::PropMode::REPLACE,
                self.0.x_window,
                xproto::AtomEnum::WM_NAME,
                xproto::AtomEnum::STRING,
                title.as_bytes(),
            ),
        )
        .log_err();

        check_reply(
            || "X11 ChangeProperty8 on _NET_WM_NAME failed.",
            self.0.xcb.change_property8(
                xproto::PropMode::REPLACE,
                self.0.x_window,
                self.0.state.borrow().atoms._NET_WM_NAME,
                self.0.state.borrow().atoms.UTF8_STRING,
                title.as_bytes(),
            ),
        )
        .log_err();
        xcb_flush(&self.0.xcb);
    }

    fn set_app_id(&mut self, app_id: &str) {
        let mut data = Vec::with_capacity(app_id.len() * 2 + 2);
        data.extend(app_id.bytes()); // instance https://unix.stackexchange.com/a/494170
        data.push(b'\0');
        data.extend(app_id.bytes()); // class
        data.push(b'\0');

        check_reply(
            || "X11 ChangeProperty8 for WM_CLASS failed.",
            self.0.xcb.change_property8(
                xproto::PropMode::REPLACE,
                self.0.x_window,
                xproto::AtomEnum::WM_CLASS,
                xproto::AtomEnum::STRING,
                &data,
            ),
        )
        .log_err();
    }

    fn map_window(&mut self) -> anyhow::Result<()> {
        #[cfg(target_os = "linux")]
        self.0.hold_app_frame();
        check_reply(
            || "X11 MapWindow failed.",
            self.0.xcb.map_window(self.0.x_window),
        )?;
        Ok(())
    }

    fn set_background_appearance(&self, background_appearance: WindowBackgroundAppearance) {
        let mut state = self.0.state.borrow_mut();
        state.background_appearance = background_appearance;
        state.update_transparency();
        // KWin's property is also understood by compositors implementing its blur contract.
        // Empty CARDINAL data means the whole window; deleting it removes the request.
        if background_appearance == WindowBackgroundAppearance::Blurred {
            self.0
                .xcb
                .change_property32(
                    xproto::PropMode::REPLACE,
                    self.0.x_window,
                    state.atoms._KDE_NET_WM_BLUR_BEHIND_REGION,
                    xproto::AtomEnum::CARDINAL,
                    &[],
                )
                .log_err();
        } else {
            self.0
                .xcb
                .delete_property(self.0.x_window, state.atoms._KDE_NET_WM_BLUR_BEHIND_REGION)
                .log_err();
        }
        xcb_flush(&self.0.xcb);
        state.force_render_after_recovery = true;
    }

    fn set_background_wallpaper(&self, enabled: bool) {
        self.0.state.borrow_mut().glass.enabled = enabled;
    }
    fn set_background_wallpaper_image(&self, image: Option<std::path::PathBuf>) {
        self.0.state.borrow_mut().glass.image = image;
    }
    fn set_background_wallpaper_follows_screen(&self, follows: bool) {
        self.0.state.borrow_mut().glass.follows_screen = follows;
    }
    fn set_background_wallpaper_cover(&self, cover: Option<Bounds<Pixels>>) {
        self.0.state.borrow_mut().glass.cover = cover;
    }
    fn set_background_blur_style(&self, radius: Pixels, _keep_saturation: bool) {
        self.0.state.borrow_mut().glass.set_blur_radius(radius);
    }
    fn set_background_live(&self, live: Option<gpui::LiveBackground>) {
        self.0.state.borrow_mut().glass.live = live;
    }
    fn set_background_video(&self, video: Option<std::path::PathBuf>, only_on_power: bool) {
        let mut state = self.0.state.borrow_mut();
        state.glass.video = video;
        state.glass.only_on_power = only_on_power;
    }

    fn background_appearance(&self) -> WindowBackgroundAppearance {
        self.0.state.borrow().background_appearance
    }

    fn is_subpixel_rendering_supported(&self) -> bool {
        self.0
            .state
            .borrow()
            .client
            .0
            .upgrade()
            .map(|ref_cell| {
                let state = ref_cell.borrow();
                state
                    .gpu_context
                    .borrow()
                    .as_ref()
                    .is_some_and(|ctx| ctx.supports_dual_source_blending())
            })
            .unwrap_or_default()
    }

    fn minimize(&self) {
        #[cfg(target_os = "linux")]
        if window_manager_ignores_moveresize() {
            minimize_on_hyprland();
            return;
        }
        let state = self.0.state.borrow();
        const WINDOW_ICONIC_STATE: u32 = 3;
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms.WM_CHANGE_STATE,
            [WINDOW_ICONIC_STATE, 0, 0, 0, 0],
        );
        check_reply(
            || "X11 SendEvent to minimize window failed.",
            self.0.xcb.send_event(
                false,
                state.x_root_window,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                message,
            ),
        )
        .log_err();
    }

    fn zoom(&self) {
        #[cfg(target_os = "linux")]
        if window_manager_ignores_moveresize() {
            let state = self.0.state.borrow();
            let address = state.hyprland.address.borrow().clone();
            toggle_hyprland_maximize(address);
            state.hyprland.maximized.set(None);
            return;
        }
        let state = self.0.state.borrow();
        self.set_wm_hints(
            || "X11 SendEvent to maximize a window failed.",
            WmHintPropertyState::Toggle,
            state.atoms._NET_WM_STATE_MAXIMIZED_VERT,
            state.atoms._NET_WM_STATE_MAXIMIZED_HORZ,
        )
        .log_err();
    }

    fn toggle_fullscreen(&self) {
        let state = self.0.state.borrow();
        self.set_wm_hints(
            || "X11 SendEvent to fullscreen a window failed.",
            WmHintPropertyState::Toggle,
            state.atoms._NET_WM_STATE_FULLSCREEN,
            xproto::AtomEnum::NONE.into(),
        )
        .log_err();
    }

    fn is_fullscreen(&self) -> bool {
        self.0.state.borrow().fullscreen
    }

    fn on_request_frame(&self, callback: Box<dyn FnMut(RequestFrameOptions)>) {
        self.0.callbacks.borrow_mut().request_frame = Some(callback);
    }

    fn on_input(&self, callback: Box<dyn FnMut(PlatformInput) -> gpui::DispatchEventResult>) {
        self.0.callbacks.borrow_mut().input = Some(callback);
    }

    fn on_active_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.0.callbacks.borrow_mut().active_status_change = Some(callback);
    }

    fn on_visibility_change(&self, callback: Box<dyn FnMut(WindowVisibility)>) {
        self.0.callbacks.borrow_mut().visibility_change = Some(callback);
    }

    fn on_hover_status_change(&self, callback: Box<dyn FnMut(bool)>) {
        self.0.callbacks.borrow_mut().hovered_status_change = Some(callback);
    }

    fn on_resize(&self, callback: Box<dyn FnMut(Size<Pixels>, f32)>) {
        self.0.callbacks.borrow_mut().resize = Some(callback);
    }

    fn on_moved(&self, callback: Box<dyn FnMut()>) {
        self.0.callbacks.borrow_mut().moved = Some(callback);
    }

    // A GPUI display on X11 is an X screen, which spans every monitor, and a
    // window never changes screen.
    fn on_display_changed(&self, _callback: Box<dyn FnMut()>) {}

    fn on_should_close(&self, callback: Box<dyn FnMut() -> bool>) {
        self.0.callbacks.borrow_mut().should_close = Some(callback);
    }

    fn on_close(&self, callback: Box<dyn FnOnce()>) {
        self.0.callbacks.borrow_mut().close = Some(callback);
    }

    fn on_hit_test_window_control(
        &self,
        _callback: Box<dyn FnMut(gpui::Point<gpui::Pixels>) -> Option<WindowControlArea>>,
    ) {
    }

    fn on_appearance_changed(&self, callback: Box<dyn FnMut()>) {
        self.0.callbacks.borrow_mut().appearance_changed = Some(callback);
    }

    fn on_button_layout_changed(&self, callback: Box<dyn FnMut()>) {
        self.0.callbacks.borrow_mut().button_layout_changed = Some(callback);
    }

    fn draw_group(
        &self,
        scene: &Scene,
        size: Size<DevicePixels>,
        background: Rgba,
    ) -> anyhow::Result<Rc<dyn GroupTexture>> {
        let mut state = self.0.state.try_borrow_mut()?;
        let renderer = state.renderer.as_mut();
        let renderer = renderer.ok_or_else(|| anyhow::anyhow!("the window has no renderer"))?;
        Ok(Rc::new(renderer.draw_group(scene, size, background)?))
    }

    fn draw(&self, scene: &Scene) {
        let mut inner = self.0.state.borrow_mut();
        let inner = &mut *inner;
        let Some(renderer) = &mut inner.renderer else {
            return;
        };

        if renderer.device_lost() {
            let raw_window = RawWindow {
                connection: as_raw_xcb_connection::AsRawXcbConnection::as_raw_xcb_connection(
                    &*self.0.xcb,
                ) as *mut _,
                screen_id: inner.x_screen_index,
                window_id: self.0.x_window,
                visual_id: inner.visual_id,
            };
            match renderer.recover(&raw_window) {
                Ok(()) => {}
                Err(err) => {
                    log::warn!("GPU recovery failed, will retry on next frame: {err}");
                }
            }

            inner.force_render_after_recovery = true;
            return;
        }

        let active = inner.active && inner.visibility.is_visible();
        let bounds = inner.bounds;
        let screen = inner.display.bounds();
        let light = matches!(
            inner.appearance,
            WindowAppearance::Light | WindowAppearance::VibrantLight
        );
        let frame = inner
            .glass
            .frame(active, bounds, screen, None, light, false);
        renderer.set_glass_frame(frame);
        renderer.draw(scene);

        if renderer.needs_redraw() || inner.glass.needs_frame() {
            inner.force_render_after_recovery = true;
        }
    }

    fn draw_composed(&self, scene: gpui::ComposedScene<'_>) {
        crate::fast::composition::x11::draw_composed(self, scene)
    }

    fn enable_window_composition(&self) -> anyhow::Result<()> {
        crate::fast::composition::x11::enable_window_composition(self)
    }

    fn create_native_surface(&self) -> anyhow::Result<Rc<dyn gpui::PlatformSurfaceAttachment>> {
        crate::fast::composition::x11::create_native_surface(self)
    }

    fn set_composition_order(
        &self,
        fast_surfaces: &[gpui::PlatformCompositionSurface],
    ) -> anyhow::Result<()> {
        crate::fast::composition::x11::set_composition_order(self, fast_surfaces)
    }

    fn sprite_atlas(&self) -> Arc<dyn PlatformAtlas> {
        self.0
            .state
            .borrow()
            .renderer
            .as_ref()
            .expect("the renderer is only taken when the window is dropped")
            .sprite_atlas()
            .clone()
    }

    fn show_window_menu(&self, position: Point<Pixels>) {
        let state = self.0.state.borrow();

        check_reply(
            || "X11 UngrabPointer failed.",
            self.0.xcb.ungrab_pointer(x11rb::CURRENT_TIME),
        )
        .log_err();

        let Some(coords) = self.get_root_position(position).log_err() else {
            return;
        };
        let message = ClientMessageEvent::new(
            32,
            self.0.x_window,
            state.atoms._GTK_SHOW_WINDOW_MENU,
            [
                XINPUT_ALL_DEVICE_GROUPS as u32,
                coords.dst_x as u32,
                coords.dst_y as u32,
                0,
                0,
            ],
        );
        check_reply(
            || "X11 SendEvent to show window menu failed.",
            self.0.xcb.send_event(
                false,
                state.x_root_window,
                xproto::EventMask::SUBSTRUCTURE_REDIRECT | xproto::EventMask::SUBSTRUCTURE_NOTIFY,
                message,
            ),
        )
        .log_err();
    }

    fn start_window_move(&self) {
        #[cfg(target_os = "linux")]
        if window_manager_ignores_moveresize() {
            self.0.start_client_move().log_err();
            return;
        }
        const MOVERESIZE_MOVE: u32 = 8;
        self.send_moveresize(MOVERESIZE_MOVE).log_err();
    }

    fn start_window_resize(&self, edge: ResizeEdge) {
        self.send_moveresize(resize_edge_to_moveresize(edge))
            .log_err();
    }

    fn window_decorations(&self) -> gpui::Decorations {
        let state = self.0.state.borrow();

        // Client window decorations require compositor support
        if !state.client_side_decorations_supported {
            return Decorations::Server;
        }

        match state.decorations {
            WindowDecorations::Server => Decorations::Server,
            WindowDecorations::Client => {
                let tiling = if state.fullscreen {
                    Tiling::tiled()
                } else if let Some(edge_constraints) = &state.edge_constraints {
                    edge_constraints.to_tiling()
                } else {
                    // https://source.chromium.org/chromium/chromium/src/+/main:ui/ozone/platform/x11/x11_window.cc;l=2519;drc=1f14cc876cc5bf899d13284a12c451498219bb2d
                    Tiling {
                        top: state.maximized_vertical,
                        bottom: state.maximized_vertical,
                        left: state.maximized_horizontal,
                        right: state.maximized_horizontal,
                    }
                };
                Decorations::Client { tiling }
            }
        }
    }

    fn set_client_inset(&self, inset: Pixels) {
        let mut state = self.0.state.borrow_mut();

        let dp = (f32::from(inset) * state.scale_factor) as u32;

        let insets = if state.fullscreen {
            [0, 0, 0, 0]
        } else if let Some(edge_constraints) = &state.edge_constraints {
            let left = if edge_constraints.left_tiled { 0 } else { dp };
            let top = if edge_constraints.top_tiled { 0 } else { dp };
            let right = if edge_constraints.right_tiled { 0 } else { dp };
            let bottom = if edge_constraints.bottom_tiled { 0 } else { dp };

            [left, right, top, bottom]
        } else {
            let (left, right) = if state.maximized_horizontal {
                (0, 0)
            } else {
                (dp, dp)
            };
            let (top, bottom) = if state.maximized_vertical {
                (0, 0)
            } else {
                (dp, dp)
            };
            [left, right, top, bottom]
        };

        if state.last_insets != insets {
            state.last_insets = insets;

            check_reply(
                || "X11 ChangeProperty for _GTK_FRAME_EXTENTS failed.",
                self.0.xcb.change_property(
                    xproto::PropMode::REPLACE,
                    self.0.x_window,
                    state.atoms._GTK_FRAME_EXTENTS,
                    xproto::AtomEnum::CARDINAL,
                    size_of::<u32>() as u8 * 8,
                    4,
                    bytemuck::cast_slice::<u32, u8>(&insets),
                ),
            )
            .log_err();
        }
    }

    fn request_decorations(&self, mut decorations: gpui::WindowDecorations) {
        let mut state = self.0.state.borrow_mut();

        if matches!(decorations, gpui::WindowDecorations::Client)
            && !state.client_side_decorations_supported
        {
            log::info!(
                "x11: no compositor present, falling back to server-side window decorations"
            );
            decorations = gpui::WindowDecorations::Server;
        }

        // https://github.com/rust-windowing/winit/blob/master/src/platform_impl/linux/x11/util/hint.rs#L53-L87
        let hints_data: [u32; 5] = match decorations {
            WindowDecorations::Server => [1 << 1, 0, 1, 0, 0],
            WindowDecorations::Client => [1 << 1, 0, 0, 0, 0],
        };

        let success = check_reply(
            || "X11 ChangeProperty for _MOTIF_WM_HINTS failed.",
            self.0.xcb.change_property(
                xproto::PropMode::REPLACE,
                self.0.x_window,
                state.atoms._MOTIF_WM_HINTS,
                state.atoms._MOTIF_WM_HINTS,
                size_of::<u32>() as u8 * 8,
                5,
                bytemuck::cast_slice::<u32, u8>(&hints_data),
            ),
        )
        .log_err();

        let Some(()) = success else {
            return;
        };

        match decorations {
            WindowDecorations::Server => {
                state.decorations = WindowDecorations::Server;
                state.update_transparency();
            }
            WindowDecorations::Client => {
                state.decorations = WindowDecorations::Client;
                state.update_transparency();
            }
        }

        drop(state);
        let mut callbacks = self.0.callbacks.borrow_mut();
        if let Some(appearance_changed) = callbacks.appearance_changed.as_mut() {
            appearance_changed();
        }
    }

    fn update_ime_position(&self, bounds: Bounds<Pixels>) {
        let state = self.0.state.borrow();
        let client = state.client.clone();
        drop(state);
        client.update_ime_position(bounds);
    }

    fn gpu_specs(&self) -> Option<GpuSpecs> {
        self.0.state.borrow().renderer.as_ref()?.gpu_specs()
    }

    fn play_system_bell(&self) {
        // Volume 0% means don't increase or decrease from system volume
        let _ = self.0.xcb.bell(0);
    }

    fn a11y_init(&self, callbacks: gpui::A11yCallbacks) {
        let activation_handler = TrivialActivationHandler {
            callback: callbacks.activation,
        };
        let action_handler = TrivialActionHandler(callbacks.action);
        let deactivation_handler = TrivialDeactivationHandler {
            callback: callbacks.deactivation,
        };

        let adapter =
            accesskit_unix::Adapter::new(activation_handler, action_handler, deactivation_handler);

        self.0.state.borrow_mut().accesskit_adapter = Some(adapter);
    }

    fn a11y_tree_update(&self, tree_update: accesskit::TreeUpdate) {
        let mut state = self.0.state.borrow_mut();
        if let Some(adapter) = state.accesskit_adapter.as_mut() {
            adapter.update_if_active(|| tree_update);
        }
    }

    fn a11y_update_window_bounds(&self) {
        let mut state = self.0.state.borrow_mut();
        let scale = state.scale_factor;
        let bounds = state.bounds;
        let [left, right, top, bottom] = state.last_insets;

        let x = f32::from(bounds.origin.x);
        let y = f32::from(bounds.origin.y);
        let width = f32::from(bounds.size.width);
        let height = f32::from(bounds.size.height);

        let outer = accesskit::Rect {
            x0: (x * scale) as f64,
            y0: (y * scale) as f64,
            x1: ((x + width) * scale) as f64,
            y1: ((y + height) * scale) as f64,
        };

        let inner = accesskit::Rect {
            x0: (x * scale) as f64 + left as f64,
            y0: (y * scale) as f64 + top as f64,
            x1: ((x + width) * scale) as f64 - right as f64,
            y1: ((y + height) * scale) as f64 - bottom as f64,
        };

        if let Some(adapter) = state.accesskit_adapter.as_mut() {
            adapter.set_root_window_bounds(outer, inner);
        }
    }
}

struct TrivialActivationHandler {
    callback: Box<dyn Fn() -> Option<accesskit::TreeUpdate> + Send + 'static>,
}

impl accesskit::ActivationHandler for TrivialActivationHandler {
    fn request_initial_tree(&mut self) -> Option<accesskit::TreeUpdate> {
        (self.callback)()
    }
}

struct TrivialActionHandler(Box<dyn Fn(accesskit::ActionRequest) + Send + 'static>);

impl accesskit::ActionHandler for TrivialActionHandler {
    fn do_action(&mut self, request: accesskit::ActionRequest) {
        (self.0)(request);
    }
}

struct TrivialDeactivationHandler {
    callback: Box<dyn Fn() + Send + 'static>,
}

impl accesskit::DeactivationHandler for TrivialDeactivationHandler {
    fn deactivate_accessibility(&mut self) {
        (self.callback)();
    }
}
