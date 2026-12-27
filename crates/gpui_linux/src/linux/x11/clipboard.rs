/*
 * Copyright 2022 - 2025 Zed Industries, Inc.
 * License: Apache-2.0
 * See LICENSE-APACHE for complete license terms
 *
 * Adapted from the x11 submodule of the arboard project https://github.com/1Password/arboard
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 *
 * Copyright 2022 The Arboard contributors
 *
 * The project to which this file belongs is licensed under either of
 * the Apache 2.0 or the MIT license at the licensee's choice. The terms
 * and conditions of the chosen license apply to this file.
*/

// More info about using the clipboard on X11:
// https://tronche.com/gui/x/icccm/sec-2.html#s-2.6
// https://freedesktop.org/wiki/ClipboardManager/

use std::{
    cell::RefCell,
    collections::{HashMap, hash_map::Entry},
    os::fd::AsRawFd,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread::JoinHandle,
    thread_local,
    time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex, MutexGuard, RwLock};
use x11rb::{
    COPY_DEPTH_FROM_PARENT, COPY_FROM_PARENT, NONE,
    connection::Connection,
    protocol::{
        Event,
        xproto::{
            Atom, AtomEnum, ChangeWindowAttributesAux, ConnectionExt as _, CreateWindowAux,
            EventMask, PropMode, Property, PropertyNotifyEvent, SELECTION_NOTIFY_EVENT,
            SelectionNotifyEvent, SelectionRequestEvent, Time, WindowClass,
        },
    },
    rust_connection::RustConnection,
    wrapper::ConnectionExt as _,
};

use crate::linux::platform::{
    CLIPBOARD_CHUNK_TIMEOUT, CLIPBOARD_MAX_BYTES, CLIPBOARD_TOTAL_TIMEOUT,
};
use gpui::{ClipboardEntry, ClipboardItem, Image, ImageFormat, hash};
use strum::IntoEnumIterator;

type Result<T, E = Error> = std::result::Result<T, E>;

static CLIPBOARD: Mutex<Option<GlobalClipboard>> = parking_lot::const_mutex(None);

x11rb::atom_manager! {
    pub Atoms: AtomCookies {
        CLIPBOARD,
        PRIMARY,
        SECONDARY,

        CLIPBOARD_MANAGER,
        SAVE_TARGETS,
        TARGETS,
        ATOM,
        INCR,

        UTF8_STRING,
        UTF8_MIME_0: b"text/plain;charset=utf-8",
        UTF8_MIME_1: b"text/plain;charset=UTF-8",
        // Text in ISO Latin-1 encoding
        // See: https://tronche.com/gui/x/icccm/sec-2.html#s-2.6.2
        STRING,
        // Text in unknown encoding
        // See: https://tronche.com/gui/x/icccm/sec-2.html#s-2.6.2
        TEXT,
        TEXT_MIME_UNKNOWN: b"text/plain",

        // HTML: b"text/html",
        // URI_LIST: b"text/uri-list",

        PNG__MIME: ImageFormat::mime_type(ImageFormat::Png ).as_bytes(),
        JPEG_MIME: ImageFormat::mime_type(ImageFormat::Jpeg).as_bytes(),
        WEBP_MIME: ImageFormat::mime_type(ImageFormat::Webp).as_bytes(),
        GIF__MIME: ImageFormat::mime_type(ImageFormat::Gif ).as_bytes(),
        SVG__MIME: ImageFormat::mime_type(ImageFormat::Svg ).as_bytes(),
        BMP__MIME: ImageFormat::mime_type(ImageFormat::Bmp ).as_bytes(),
        TIFF_MIME: ImageFormat::mime_type(ImageFormat::Tiff).as_bytes(),
        ICO__MIME: ImageFormat::mime_type(ImageFormat::Ico ).as_bytes(),
        PNM__MIME: ImageFormat::mime_type(ImageFormat::Pnm ).as_bytes(),
        // This is just some random name for the property on our window, into which
        // the clipboard owner writes the data we requested.
        ARBOARD_CLIPBOARD,
    }
}

thread_local! {
    static ATOM_NAME_CACHE: RefCell<HashMap<Atom, &'static str>> = Default::default();
}

const SELECTION_NOTIFY_TIMEOUT: Duration = CLIPBOARD_CHUNK_TIMEOUT;
const INCR_CHUNK_TIMEOUT: Duration = CLIPBOARD_CHUNK_TIMEOUT;
const TOTAL_READ_TIMEOUT: Duration = CLIPBOARD_TOTAL_TIMEOUT;
const MAX_CLIPBOARD_BYTES: usize = CLIPBOARD_MAX_BYTES;
/// Cap pre-allocation from untrusted INCR length hints so a huge hint cannot OOM.
const MAX_INCR_INITIAL_RESERVE: usize = 1024 * 1024;
/// Serve payloads larger than 256 KiB via X11 INCR so we never exceed server max request length.
const X11_INCR_CHUNK_BYTES: usize = 256 * 1024;
const X11_INCR_WRITE_CHUNK_TIMEOUT: Duration = Duration::from_secs(3);
const X11_INCR_WRITE_TOTAL_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_CONCURRENT_INCR_SENDS: usize = 4;

#[derive(Debug, PartialEq, Eq)]
enum ManagerHandoverState {
    Idle,
    InProgress,
    Finished,
}

struct GlobalClipboard {
    inner: Arc<Inner>,
    /// Number of live [`Clipboard`] handles (independent of transient background [`ClipboardReader`] clones).
    live_handles: usize,
    /// Join handle to the thread which serves selection requests.
    server_handle: JoinHandle<()>,
}

struct XContext {
    conn: RustConnection,
    win_id: u32,
}

struct Inner {
    /// The X display every clipboard connection uses.
    display: String,
    /// The context for the thread which serves clipboard read
    /// requests coming to us.
    server: XContext,
    atoms: Atoms,

    clipboard: Selection,
    primary: Selection,
    secondary: Selection,

    handover_state: Mutex<ManagerHandoverState>,
    handover_cv: Condvar,

    serve_stopped: AtomicBool,
    active_incr_sends: Arc<AtomicUsize>,
}

impl XContext {
    fn new(display: &str) -> Result<Self> {
        // create a new connection to an X11 server
        let (conn, screen_num): (RustConnection, _) = RustConnection::connect(Some(display))
            .map_err(|_| {
                Error::unknown("X11 server connection timed out because it was unreachable")
            })?;
        let screen = conn
            .setup()
            .roots
            .get(screen_num)
            .ok_or(Error::unknown("no screen found"))?;
        let win_id = conn.generate_id().map_err(into_unknown)?;

        let event_mask =
            // Just in case that some program reports SelectionNotify events
            // with XCB_EVENT_MASK_PROPERTY_CHANGE mask.
            EventMask::PROPERTY_CHANGE |
            // To receive DestroyNotify event and stop the message loop.
            EventMask::STRUCTURE_NOTIFY;
        // create the window
        conn.create_window(
            // copy as much as possible from the parent, because no other specific input is needed
            COPY_DEPTH_FROM_PARENT,
            win_id,
            screen.root,
            0,
            0,
            1,
            1,
            0,
            WindowClass::COPY_FROM_PARENT,
            COPY_FROM_PARENT,
            // don't subscribe to any special events because we are requesting everything we need ourselves
            &CreateWindowAux::new().event_mask(event_mask),
        )
        .map_err(into_unknown)?;
        conn.flush().map_err(into_unknown)?;

        Ok(Self { conn, win_id })
    }
}

#[derive(Default)]
struct Selection {
    data: RwLock<Option<Vec<ClipboardData>>>,
    item: RwLock<Option<ClipboardItem>>,
    /// Mutex around nothing to use with the below condvar.
    mutex: Mutex<()>,
    /// A condvar that is notified when the contents of this clipboard are changed.
    ///
    /// This is associated with `Self::mutex`.
    data_changed: Condvar,
}

#[derive(Debug, Clone)]
struct ClipboardData {
    bytes: Vec<u8>,

    /// The atom representing the format in which the data is encoded.
    format: Atom,
}

enum ReadSelNotifyResult {
    GotData(ClipboardData),
    IncrStarted,
    EventNotRecognized,
}

/// Polls an X11 connection for the next event until `deadline` expires.
fn wait_for_x11_event(conn: &RustConnection, deadline: Instant) -> Result<Option<Event>> {
    loop {
        if let Some(event) = conn.poll_for_event().map_err(into_unknown)? {
            return Ok(Some(event));
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Ok(None);
        }
        let mut poll_fds = [filedescriptor::pollfd {
            fd: conn.stream().as_raw_fd(),
            events: filedescriptor::POLLIN,
            revents: 0,
        }];
        match filedescriptor::poll(&mut poll_fds, Some(remaining)) {
            Ok(0) => return Ok(None),
            Ok(_) => {}
            Err(filedescriptor::Error::Poll(err))
                if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(into_unknown(err)),
        }
    }
}

impl Inner {
    fn new(display: &str) -> Result<Self> {
        let server = XContext::new(display)?;
        let atoms = Atoms::new(&server.conn)
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?;

        Ok(Self {
            display: display.to_owned(),
            server,
            atoms,
            clipboard: Selection::default(),
            primary: Selection::default(),
            secondary: Selection::default(),
            handover_state: Mutex::new(ManagerHandoverState::Idle),
            handover_cv: Condvar::new(),
            serve_stopped: AtomicBool::new(false),
            active_incr_sends: Arc::new(AtomicUsize::new(0)),
        })
    }

    fn write(
        &self,
        data: Vec<ClipboardData>,
        item: ClipboardItem,
        selection: ClipboardKind,
        wait: WaitConfig,
    ) -> Result<()> {
        if self.serve_stopped.load(Ordering::Relaxed) {
            return Err(Error::unknown(
                "The clipboard handler thread seems to have stopped. Logging messages may reveal the cause. (See the `log` crate.)",
            ));
        }

        let server_win = self.server.win_id;

        // ICCCM version 2, section 2.6.1.3 states that we should re-assert ownership whenever data
        // changes.
        self.server
            .conn
            .set_selection_owner(server_win, self.atom_of(selection), Time::CURRENT_TIME)
            .map_err(|_| Error::ClipboardOccupied)?;

        self.server.conn.flush().map_err(into_unknown)?;

        // Just setting the data, and the `serve_requests` will take care of the rest.
        let selection = self.selection_of(selection);
        let mut data_guard = selection.data.write();
        *data_guard = Some(data);
        *selection.item.write() = Some(item);

        // Lock the mutex to both ensure that no wakers of `data_changed` can wake us between
        // dropping the `data_guard` and calling `wait[_for]` and that we don't wake other
        // threads in that position.
        let mut guard = selection.mutex.lock();

        // Notify any existing waiting threads that we have changed the data in the selection.
        // It is important that the mutex is locked to prevent this notification getting lost.
        selection.data_changed.notify_all();

        match wait {
            WaitConfig::None => {}
            WaitConfig::Forever => {
                drop(data_guard);
                selection.data_changed.wait(&mut guard);
            }
            WaitConfig::Until(deadline) => {
                drop(data_guard);
                selection.data_changed.wait_until(&mut guard, deadline);
            }
        }

        Ok(())
    }

    /// Returns our cached item directly if we still own `selection` on `conn`.
    fn own_item_if_owner(
        &self,
        conn: &RustConnection,
        selection: ClipboardKind,
    ) -> Result<Option<ClipboardItem>> {
        let owner = conn
            .get_selection_owner(self.atom_of(selection))
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?
            .owner;
        if owner == self.server.win_id {
            Ok(self.selection_of(selection).item.read().clone())
        } else {
            Ok(None)
        }
    }

    /// `formats` must be a slice of atoms, where each atom represents a target format.
    /// The first format from `formats`, which the clipboard owner supports will be the
    /// format of the return value.
    fn read_with_context(
        &self,
        reader: &XContext,
        formats: &[Atom],
        selection: ClipboardKind,
    ) -> Result<ClipboardData> {
        let owner = reader
            .conn
            .get_selection_owner(self.atom_of(selection))
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?
            .owner;
        if owner == NONE {
            return Err(Error::ContentNotAvailable);
        }
        // If we are the current owner, read directly from our local buffer.
        if owner == self.server.win_id {
            let data = self.selection_of(selection).data.read();
            if let Some(data_list) = &*data {
                for data in data_list {
                    for format in formats {
                        if *format == data.format {
                            return Ok(data.clone());
                        }
                    }
                }
            }
            return Err(Error::ContentNotAvailable);
        }

        let highest_precedence_format =
            match self.read_single(reader, selection, self.atoms.TARGETS) {
                Ok(ClipboardData { bytes, format }) => {
                    if format == self.atoms.ATOM {
                        let available_formats = Self::parse_formats(&bytes);
                        formats
                            .iter()
                            .find(|format| available_formats.contains(format))
                    } else {
                        log::trace!(
                            "Unexpected clipboard TARGETS format {}",
                            self.atom_name(format)
                        );
                        None
                    }
                }
                Err(Error::ContentNotAvailable) => {
                    // Owner actively refused TARGETS (property == NONE); fall back to probing formats.
                    None
                }
                Err(err) => {
                    // Unresponsive owner, closed owner, or oversized payload: never multiply
                    // the wait by probing every remaining format.
                    log::debug!("Clipboard TARGETS query aborted: {err:?}");
                    return Err(err);
                }
            };

        if let Some(&format) = highest_precedence_format {
            let data = self.read_single(reader, selection, format)?;
            if !formats.contains(&data.format) {
                // This shouldn't happen since the format is from the TARGETS list.
                log::trace!(
                    "Conversion to {} responded with {} which is not supported",
                    self.atom_name(format),
                    self.atom_name(data.format),
                );
                return Err(Error::ConversionFailure);
            }
            return Ok(data);
        }

        log::trace!("Falling back on attempting to convert clipboard to each format.");
        for format in formats {
            match self.read_single(reader, selection, *format) {
                Ok(data) => {
                    if formats.contains(&data.format) {
                        return Ok(data);
                    } else {
                        log::trace!(
                            "Conversion to {} responded with {} which is not supported",
                            self.atom_name(*format),
                            self.atom_name(data.format),
                        );
                        continue;
                    }
                }
                Err(Error::ContentNotAvailable) => {
                    continue;
                }
                Err(e) => {
                    log::debug!("Conversion to {} aborted: {e:?}", self.atom_name(*format));
                    return Err(e);
                }
            }
        }
        log::trace!("All conversions to supported formats failed.");
        Err(Error::ContentNotAvailable)
    }

    fn parse_formats(bytes: &[u8]) -> Vec<Atom> {
        bytes
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect()
    }

    fn cleanup_reader_property(&self, reader: &XContext) {
        let _ = reader
            .conn
            .delete_property(reader.win_id, self.atoms.ARBOARD_CLIPBOARD);
        let _ = reader.conn.flush();
    }

    fn read_single(
        &self,
        reader: &XContext,
        selection: ClipboardKind,
        target_format: Atom,
    ) -> Result<ClipboardData> {
        let selection_atom = self.atom_of(selection);
        let owner = reader
            .conn
            .get_selection_owner(selection_atom)
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?
            .owner;
        if owner == NONE {
            return Err(Error::ContentNotAvailable);
        }

        // Watch the selection owner for DestroyNotify so an owner that quits halfway
        // aborts the transfer right away instead of waiting for a timeout.
        let _ = reader.conn.change_window_attributes(
            owner,
            &ChangeWindowAttributesAux::new().event_mask(EventMask::STRUCTURE_NOTIFY),
        );

        // Delete the property so that we can detect (using property notify)
        // when the selection owner writes our requested data.
        reader
            .conn
            .delete_property(reader.win_id, self.atoms.ARBOARD_CLIPBOARD)
            .map_err(into_unknown)?;

        // Request to convert the clipboard selection to our target format.
        reader
            .conn
            .convert_selection(
                reader.win_id,
                selection_atom,
                target_format,
                self.atoms.ARBOARD_CLIPBOARD,
                Time::CURRENT_TIME,
            )
            .map_err(into_unknown)?;
        reader.conn.flush().map_err(into_unknown)?;

        log::trace!("Finished `convert_selection`");

        let mut incr_data: Vec<u8> = Vec::new();
        let mut using_incr = false;

        let started = Instant::now();
        let total_deadline = started + TOTAL_READ_TIMEOUT;
        let mut chunk_deadline = (started + SELECTION_NOTIFY_TIMEOUT).min(total_deadline);

        loop {
            let deadline = chunk_deadline.min(total_deadline);
            let Some(event) = wait_for_x11_event(&reader.conn, deadline)? else {
                self.cleanup_reader_property(reader);
                log::warn!("X11 clipboard read timed out");
                return Err(Error::TimedOut);
            };
            match event {
                Event::DestroyNotify(event) if event.window == owner => {
                    self.cleanup_reader_property(reader);
                    log::debug!("X11 clipboard owner window closed during transfer");
                    return Err(Error::OwnerClosed);
                }
                // The first response after requesting a selection.
                Event::SelectionNotify(event) => {
                    log::trace!("Read SelectionNotify");
                    let result = self.handle_read_selection_notify(
                        reader,
                        selection_atom,
                        target_format,
                        &mut using_incr,
                        &mut incr_data,
                        event,
                    );
                    match result {
                        Ok(ReadSelNotifyResult::GotData(data)) => return Ok(data),
                        Ok(ReadSelNotifyResult::IncrStarted) => {
                            chunk_deadline =
                                (Instant::now() + INCR_CHUNK_TIMEOUT).min(total_deadline);
                        }
                        Ok(ReadSelNotifyResult::EventNotRecognized) => (),
                        Err(err) => {
                            self.cleanup_reader_property(reader);
                            return Err(err);
                        }
                    }
                }
                // If the previous SelectionNotify event specified that the data
                // will be sent in INCR segments, each segment is transferred in
                // a PropertyNotify event.
                Event::PropertyNotify(event) => {
                    match self.handle_read_property_notify(
                        reader,
                        using_incr,
                        &mut incr_data,
                        &mut chunk_deadline,
                        total_deadline,
                        event,
                    ) {
                        Ok(true) => {
                            return Ok(ClipboardData {
                                bytes: incr_data,
                                format: target_format,
                            });
                        }
                        Ok(false) => {}
                        Err(err) => {
                            self.cleanup_reader_property(reader);
                            return Err(err);
                        }
                    }
                }
                _ => log::trace!(
                    "An unexpected event arrived while reading the clipboard: {:?}",
                    event
                ),
            }
        }
    }

    fn atom_of(&self, selection: ClipboardKind) -> Atom {
        match selection {
            ClipboardKind::Clipboard => self.atoms.CLIPBOARD,
            ClipboardKind::Primary => self.atoms.PRIMARY,
            ClipboardKind::Secondary => self.atoms.SECONDARY,
        }
    }

    fn selection_of(&self, selection: ClipboardKind) -> &Selection {
        match selection {
            ClipboardKind::Clipboard => &self.clipboard,
            ClipboardKind::Primary => &self.primary,
            ClipboardKind::Secondary => &self.secondary,
        }
    }

    fn kind_of(&self, atom: Atom) -> Option<ClipboardKind> {
        match atom {
            a if a == self.atoms.CLIPBOARD => Some(ClipboardKind::Clipboard),
            a if a == self.atoms.PRIMARY => Some(ClipboardKind::Primary),
            a if a == self.atoms.SECONDARY => Some(ClipboardKind::Secondary),
            _ => None,
        }
    }

    fn is_owner(&self, selection: ClipboardKind) -> Result<bool> {
        let current = self
            .server
            .conn
            .get_selection_owner(self.atom_of(selection))
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?
            .owner;

        Ok(current == self.server.win_id)
    }

    fn query_atom_name(&self, atom: x11rb::protocol::xproto::Atom) -> Result<String> {
        String::from_utf8(
            self.server
                .conn
                .get_atom_name(atom)
                .map_err(into_unknown)?
                .reply()
                .map_err(into_unknown)?
                .name,
        )
        .map_err(into_unknown)
    }

    fn atom_name(&self, atom: x11rb::protocol::xproto::Atom) -> &'static str {
        ATOM_NAME_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            match cache.entry(atom) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let s = self
                        .query_atom_name(atom)
                        .map(|s| Box::leak(s.into_boxed_str()) as &str)
                        .unwrap_or("FAILED-TO-GET-THE-ATOM-NAME");
                    entry.insert(s);
                    s
                }
            }
        })
    }

    fn handle_read_selection_notify(
        &self,
        reader: &XContext,
        selection_atom: Atom,
        target_format: u32,
        using_incr: &mut bool,
        incr_data: &mut Vec<u8>,
        event: SelectionNotifyEvent,
    ) -> Result<ReadSelNotifyResult> {
        if event.selection != selection_atom || event.target != target_format {
            return Ok(ReadSelNotifyResult::EventNotRecognized);
        }
        // The property being set to NONE means that the `convert_selection` failed.
        if event.property == NONE {
            return Err(Error::ContentNotAvailable);
        }
        if *using_incr {
            log::warn!("Received a SelectionNotify while already expecting INCR segments.");
            return Ok(ReadSelNotifyResult::EventNotRecognized);
        }

        // `AtomEnum::ANY` matches every property type and deletes the property in one round-trip
        // (which also signals INCR readiness to the selection owner when `reply.type_ == INCR`).
        let long_length = (MAX_CLIPBOARD_BYTES / 4 + 1) as u32;
        let reply = reader
            .conn
            .get_property(
                true,
                event.requestor,
                event.property,
                AtomEnum::ANY,
                0,
                long_length,
            )
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?;

        if reply.bytes_after > 0 || reply.value.len() > MAX_CLIPBOARD_BYTES {
            log::warn!(
                "X11 clipboard payload exceeded {} byte limit",
                MAX_CLIPBOARD_BYTES
            );
            return Err(Error::PayloadTooLarge);
        }

        if reply.type_ == self.atoms.INCR {
            log::trace!("Receiving INCR segments");
            *using_incr = true;
            if let Some(min_data_len) = reply.value32().and_then(|mut vals| vals.next()) {
                let hinted = min_data_len as usize;
                if hinted > MAX_CLIPBOARD_BYTES {
                    log::warn!(
                        "X11 INCR clipboard hint ({hinted} bytes) exceeded {} byte limit",
                        MAX_CLIPBOARD_BYTES
                    );
                    return Err(Error::PayloadTooLarge);
                }
                incr_data.reserve(hinted.min(MAX_INCR_INITIAL_RESERVE));
            }
            Ok(ReadSelNotifyResult::IncrStarted)
        } else {
            Ok(ReadSelNotifyResult::GotData(ClipboardData {
                bytes: reply.value,
                format: reply.type_,
            }))
        }
    }

    /// Returns Ok(true) when the incr_data is ready.
    fn handle_read_property_notify(
        &self,
        reader: &XContext,
        using_incr: bool,
        incr_data: &mut Vec<u8>,
        chunk_deadline: &mut Instant,
        total_deadline: Instant,
        event: PropertyNotifyEvent,
    ) -> Result<bool> {
        if event.window != reader.win_id
            || event.atom != self.atoms.ARBOARD_CLIPBOARD
            || event.state != Property::NEW_VALUE
        {
            return Ok(false);
        }
        if !using_incr {
            return Ok(false);
        }
        let long_length = (MAX_CLIPBOARD_BYTES / 4 + 1) as u32;
        let reply = reader
            .conn
            .get_property(
                true,
                event.window,
                event.atom,
                AtomEnum::ANY,
                0,
                long_length,
            )
            .map_err(into_unknown)?
            .reply()
            .map_err(into_unknown)?;

        if reply.value.is_empty() {
            // Zero-length property marks the end of the INCR transfer.
            return Ok(true);
        }
        if reply.bytes_after > 0
            || incr_data.len().saturating_add(reply.value.len()) > MAX_CLIPBOARD_BYTES
        {
            log::warn!(
                "X11 INCR clipboard transfer exceeded {} byte limit",
                MAX_CLIPBOARD_BYTES
            );
            return Err(Error::PayloadTooLarge);
        }
        incr_data.extend_from_slice(&reply.value);

        // Re-arm per-chunk deadline, still capped by overall transfer deadline.
        *chunk_deadline = (Instant::now() + INCR_CHUNK_TIMEOUT).min(total_deadline);
        Ok(false)
    }

    fn find_selection_data<'a>(
        &self,
        data_list: &'a [ClipboardData],
        target: Atom,
    ) -> Option<&'a ClipboardData> {
        if let Some(exact) = data_list.iter().find(|d| d.format == target) {
            return Some(exact);
        }
        if target == self.atoms.UTF8_MIME_0 || target == self.atoms.UTF8_MIME_1 {
            return data_list
                .iter()
                .find(|d| d.format == self.atoms.UTF8_STRING);
        }
        None
    }

    fn spawn_incr_send(&self, event: SelectionRequestEvent, bytes: Vec<u8>) -> bool {
        let prev = self.active_incr_sends.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_INCR_SENDS {
            self.active_incr_sends.fetch_sub(1, Ordering::AcqRel);
            log::warn!("Dropping X11 INCR clipboard send: too many concurrent transfers");
            return false;
        }
        let display = self.display.clone();
        let incr_atom = self.atoms.INCR;
        let active = Arc::clone(&self.active_incr_sends);
        let spawned = std::thread::Builder::new()
            .name("Clipboard INCR send".to_owned())
            .spawn(move || {
                let _guard = gpui_util::defer(move || {
                    active.fetch_sub(1, Ordering::AcqRel);
                });
                let _ = run_x11_incr_send(&display, incr_atom, event, &bytes);
            });
        if spawned.is_err() {
            self.active_incr_sends.fetch_sub(1, Ordering::AcqRel);
            return false;
        }
        true
    }

    fn handle_selection_request(&self, event: SelectionRequestEvent) -> Result<()> {
        let selection = match self.kind_of(event.selection) {
            Some(kind) => kind,
            None => {
                log::warn!(
                    "Received a selection request to a selection other than the CLIPBOARD, PRIMARY or SECONDARY. This is unexpected."
                );
                return Ok(());
            }
        };

        let dst_property = if event.property == NONE {
            event.target
        } else {
            event.property
        };

        let success;
        // we are asked for a list of supported conversion targets
        if event.target == self.atoms.TARGETS {
            log::trace!(
                "Handling TARGETS, dst property is {}",
                self.atom_name(dst_property)
            );
            let mut targets = Vec::with_capacity(10);
            targets.push(self.atoms.TARGETS);
            targets.push(self.atoms.SAVE_TARGETS);
            let data = self.selection_of(selection).data.read();
            if let Some(data_list) = &*data {
                for data in data_list {
                    targets.push(data.format);
                    if data.format == self.atoms.UTF8_STRING {
                        // When we are storing a UTF8 string,
                        // add all equivalent formats to the supported targets
                        targets.push(self.atoms.UTF8_MIME_0);
                        targets.push(self.atoms.UTF8_MIME_1);
                    }
                }
            }
            self.server
                .conn
                .change_property32(
                    PropMode::REPLACE,
                    event.requestor,
                    dst_property,
                    self.atoms.ATOM,
                    &targets,
                )
                .map_err(into_unknown)?;
            self.server.conn.flush().map_err(into_unknown)?;
            success = true;
        } else {
            log::trace!("Handling request for clipboard contents.");
            let data_guard = self.selection_of(selection).data.read();
            if let Some(data_list) = &*data_guard {
                match self.find_selection_data(data_list, event.target) {
                    Some(data) if data.bytes.len() > X11_INCR_CHUNK_BYTES => {
                        let bytes = data.bytes.clone();
                        drop(data_guard);
                        let mut incr_event = event;
                        incr_event.property = dst_property;
                        if self.spawn_incr_send(incr_event, bytes) {
                            // The INCR worker sends SelectionNotify after installing the INCR property.
                            return Ok(());
                        }
                        success = false;
                    }
                    Some(data) => {
                        self.server
                            .conn
                            .change_property8(
                                PropMode::REPLACE,
                                event.requestor,
                                dst_property,
                                event.target,
                                &data.bytes,
                            )
                            .map_err(into_unknown)?;
                        self.server.conn.flush().map_err(into_unknown)?;
                        success = true;
                    }
                    None => success = false,
                }
            } else {
                // We lost ownership of the data since the other side requested it.
                success = false;
            }
        }
        // on failure we notify the requester of it
        let property = if success {
            dst_property
        } else {
            AtomEnum::NONE.into()
        };
        // tell the requestor that we finished sending data
        self.server
            .conn
            .send_event(
                false,
                event.requestor,
                EventMask::NO_EVENT,
                SelectionNotifyEvent {
                    response_type: SELECTION_NOTIFY_EVENT,
                    sequence: event.sequence,
                    time: event.time,
                    requestor: event.requestor,
                    selection: event.selection,
                    target: event.target,
                    property,
                },
            )
            .map_err(into_unknown)?;

        self.server.conn.flush().map_err(into_unknown)
    }

    fn ask_clipboard_manager_to_request_our_data(&self) -> Result<()> {
        if self.server.win_id == 0 {
            log::error!("The server's window id was 0. This is unexpected");
            return Ok(());
        }

        if !self.is_owner(ClipboardKind::Clipboard)? {
            return Ok(());
        }
        if self
            .selection_of(ClipboardKind::Clipboard)
            .data
            .read()
            .is_none()
        {
            return Ok(());
        }

        let mut handover_state = self.handover_state.lock();

        log::trace!("Sending the data to the clipboard manager");
        self.server
            .conn
            .convert_selection(
                self.server.win_id,
                self.atoms.CLIPBOARD_MANAGER,
                self.atoms.SAVE_TARGETS,
                self.atoms.ARBOARD_CLIPBOARD,
                Time::CURRENT_TIME,
            )
            .map_err(into_unknown)?;
        self.server.conn.flush().map_err(into_unknown)?;

        *handover_state = ManagerHandoverState::InProgress;
        let max_handover_duration = Duration::from_millis(100);

        let result = self
            .handover_cv
            .wait_for(&mut handover_state, max_handover_duration);

        if *handover_state == ManagerHandoverState::Finished {
            return Ok(());
        }
        if result.timed_out() {
            log::warn!(
                "Could not hand the clipboard contents over to the clipboard manager. The request timed out."
            );
            return Ok(());
        }

        Err(Error::unknown(
            "The handover was not finished and the condvar didn't time out, yet the condvar wait ended. This should be unreachable.",
        ))
    }

    fn image_format_atom(&self, format: ImageFormat) -> Atom {
        match format {
            ImageFormat::Png => self.atoms.PNG__MIME,
            ImageFormat::Jpeg => self.atoms.JPEG_MIME,
            ImageFormat::Webp => self.atoms.WEBP_MIME,
            ImageFormat::Gif => self.atoms.GIF__MIME,
            ImageFormat::Svg => self.atoms.SVG__MIME,
            ImageFormat::Bmp => self.atoms.BMP__MIME,
            ImageFormat::Tiff => self.atoms.TIFF_MIME,
            ImageFormat::Ico => self.atoms.ICO__MIME,
            ImageFormat::Pnm => self.atoms.PNM__MIME,
        }
    }

    fn get_any(&self, selection: ClipboardKind) -> Result<ClipboardItem> {
        let reader = XContext::new(&self.display)?;
        if let Some(own_item) = self.own_item_if_owner(&reader.conn, selection)? {
            return Ok(own_item);
        }

        let image_entries = ImageFormat::iter()
            .map(|format| (self.image_format_atom(format), format))
            .collect::<Vec<_>>();

        let text_format_atoms: &[Atom] = &[
            self.atoms.UTF8_STRING,
            self.atoms.UTF8_MIME_0,
            self.atoms.UTF8_MIME_1,
            self.atoms.STRING,
            self.atoms.TEXT,
            self.atoms.TEXT_MIME_UNKNOWN,
        ];

        // image formats first, as they are more specific, and read will return the first
        // format that the contents can be converted to
        let mut format_atoms = Vec::with_capacity(image_entries.len() + text_format_atoms.len());
        format_atoms.extend(image_entries.iter().map(|(atom, _)| *atom));
        format_atoms.extend_from_slice(text_format_atoms);

        let result = self.read_with_context(&reader, &format_atoms, selection)?;

        log::trace!(
            "read clipboard as format {:?}",
            self.atom_name(result.format)
        );

        for (format_atom, image_format) in image_entries {
            if result.format == format_atom {
                let bytes = result.bytes;
                let id = hash(&bytes);
                return Ok(ClipboardItem::new_image(&Image {
                    id,
                    format: image_format,
                    bytes,
                }));
            }
        }

        let text = if result.format == self.atoms.STRING {
            // ISO Latin-1
            // See: https://stackoverflow.com/questions/28169745/what-are-the-options-to-convert-iso-8859-1-latin-1-to-a-string-utf-8
            result.bytes.into_iter().map(|c| c as char).collect()
        } else {
            String::from_utf8(result.bytes).map_err(|_| Error::ConversionFailure)?
        };
        Ok(ClipboardItem::new_string(text))
    }
}

fn run_x11_incr_send(
    display: &str,
    incr_atom: Atom,
    event: SelectionRequestEvent,
    bytes: &[u8],
) -> Result<()> {
    let (conn, _): (RustConnection, _) =
        RustConnection::connect(Some(display)).map_err(into_unknown)?;
    conn.change_window_attributes(
        event.requestor,
        &ChangeWindowAttributesAux::new()
            .event_mask(EventMask::PROPERTY_CHANGE | EventMask::STRUCTURE_NOTIFY),
    )
    .map_err(into_unknown)?;

    let size_hint = bytes.len().min(u32::MAX as usize) as u32;
    conn.change_property32(
        PropMode::REPLACE,
        event.requestor,
        event.property,
        incr_atom,
        &[size_hint],
    )
    .map_err(into_unknown)?;
    conn.send_event(
        false,
        event.requestor,
        EventMask::NO_EVENT,
        SelectionNotifyEvent {
            response_type: SELECTION_NOTIFY_EVENT,
            sequence: event.sequence,
            time: event.time,
            requestor: event.requestor,
            selection: event.selection,
            target: event.target,
            property: event.property,
        },
    )
    .map_err(into_unknown)?;
    conn.flush().map_err(into_unknown)?;

    let started = Instant::now();
    let total_deadline = started + X11_INCR_WRITE_TOTAL_TIMEOUT;
    let mut offset = 0usize;
    let mut finished = false;

    while !finished {
        let chunk_deadline = (Instant::now() + X11_INCR_WRITE_CHUNK_TIMEOUT).min(total_deadline);
        let Some(ev) = wait_for_x11_event(&conn, chunk_deadline)? else {
            log::debug!("X11 INCR clipboard send timed out waiting for requestor");
            return Ok(());
        };
        match ev {
            Event::DestroyNotify(ev) if ev.window == event.requestor => {
                return Ok(());
            }
            Event::PropertyNotify(ev)
                if ev.window == event.requestor
                    && ev.atom == event.property
                    && ev.state == Property::DELETE =>
            {
                if offset < bytes.len() {
                    let end = (offset + X11_INCR_CHUNK_BYTES).min(bytes.len());
                    conn.change_property8(
                        PropMode::REPLACE,
                        event.requestor,
                        event.property,
                        event.target,
                        &bytes[offset..end],
                    )
                    .map_err(into_unknown)?;
                    conn.flush().map_err(into_unknown)?;
                    offset = end;
                } else {
                    conn.change_property8(
                        PropMode::REPLACE,
                        event.requestor,
                        event.property,
                        event.target,
                        &[],
                    )
                    .map_err(into_unknown)?;
                    conn.flush().map_err(into_unknown)?;
                    finished = true;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn serve_requests(context: Arc<Inner>) -> Result<(), Box<dyn std::error::Error>> {
    fn handover_finished(clip: &Arc<Inner>, mut handover_state: MutexGuard<ManagerHandoverState>) {
        log::trace!("Finishing clipboard manager handover.");
        *handover_state = ManagerHandoverState::Finished;

        drop(handover_state);

        clip.handover_cv.notify_all();
    }

    log::trace!("Started serve requests thread.");

    let _guard = gpui_util::defer(|| {
        context.serve_stopped.store(true, Ordering::Relaxed);
    });

    let mut written = false;
    let mut notified = false;

    loop {
        match context.server.conn.wait_for_event().map_err(into_unknown)? {
            Event::DestroyNotify(event) if event.window == context.server.win_id => {
                log::trace!("Clipboard server window is being destroyed x_x");
                return Ok(());
            }
            Event::SelectionClear(event) => {
                log::trace!("Somebody else owns the clipboard now");

                if let Some(selection) = context.kind_of(event.selection) {
                    let selection = context.selection_of(selection);
                    let mut data_guard = selection.data.write();
                    *data_guard = None;
                    *selection.item.write() = None;

                    let _guard = selection.mutex.lock();
                    selection.data_changed.notify_all();
                }
            }
            Event::SelectionRequest(event) => {
                log::trace!(
                    "SelectionRequest - selection is: {}, target is {}",
                    context.atom_name(event.selection),
                    context.atom_name(event.target),
                );
                // Never kill the clipboard server thread if a single requestor vanished or errored.
                if let Err(err) = context.handle_selection_request(event) {
                    log::debug!("X11 clipboard SelectionRequest failed: {err}");
                    continue;
                }

                let handover_state = context.handover_state.lock();
                if *handover_state == ManagerHandoverState::InProgress {
                    if event.target != context.atoms.TARGETS {
                        log::trace!("The contents were written to the clipboard manager.");
                        written = true;
                        if notified {
                            handover_finished(&context, handover_state);
                        }
                    }
                }
            }
            Event::SelectionNotify(event) => {
                if event.selection != context.atoms.CLIPBOARD_MANAGER {
                    log::error!(
                        "Received a `SelectionNotify` from a selection other than the CLIPBOARD_MANAGER. This is unexpected in this thread."
                    );
                    continue;
                }
                let handover_state = context.handover_state.lock();
                if *handover_state == ManagerHandoverState::InProgress {
                    log::trace!(
                        "The clipboard manager indicated that it's done requesting the contents from us."
                    );
                    notified = true;
                    if written {
                        handover_finished(&context, handover_state);
                    }
                }
            }
            _event => {}
        }
    }
}

/// Thread-safe handle for reading X11 selections off the UI thread without
/// participating in [`Clipboard`]'s shutdown reference count.
#[derive(Clone)]
pub(crate) struct ClipboardReader {
    inner: Arc<Inner>,
}

impl ClipboardReader {
    pub(crate) fn get_any(&self, selection: ClipboardKind) -> Result<ClipboardItem> {
        self.inner.get_any(selection)
    }
}

pub(crate) struct Clipboard {
    inner: Arc<Inner>,
}

impl Clipboard {
    /// Returns the process's clipboard, connecting it to `display` if it doesn't exist yet.
    pub(crate) fn new(display: &str) -> Result<Self> {
        let mut global_cb = CLIPBOARD.lock();
        if let Some(global_cb) = &mut *global_cb {
            global_cb.live_handles += 1;
            return Ok(Self {
                inner: Arc::clone(&global_cb.inner),
            });
        }
        let ctx = Arc::new(Inner::new(display)?);
        let join_handle = std::thread::Builder::new()
            .name("Clipboard".to_owned())
            .spawn({
                let ctx = Arc::clone(&ctx);
                move || {
                    if let Err(error) = serve_requests(ctx) {
                        log::error!("Worker thread errored with: {}", error);
                    }
                }
            })
            .unwrap();
        *global_cb = Some(GlobalClipboard {
            inner: Arc::clone(&ctx),
            live_handles: 1,
            server_handle: join_handle,
        });
        Ok(Self { inner: ctx })
    }

    pub(crate) fn reader(&self) -> ClipboardReader {
        ClipboardReader {
            inner: Arc::clone(&self.inner),
        }
    }

    /// Offers every image in the item under its own MIME target (`image/png`, ...), plus its text
    /// as `UTF8_STRING`. An image-only item offers no text target, so pasting into a browser
    /// gets the image instead of an empty string.
    pub(crate) fn set_item(
        &self,
        item: &ClipboardItem,
        selection: ClipboardKind,
        wait: WaitConfig,
    ) -> Result<()> {
        let mut data: Vec<ClipboardData> = Vec::new();
        for entry in item.entries() {
            if let ClipboardEntry::Image(image) = entry {
                let format = self.inner.image_format_atom(image.format);
                if !data.iter().any(|existing| existing.format == format) {
                    data.push(ClipboardData {
                        bytes: image.bytes.clone(),
                        format,
                    });
                }
            }
        }
        let text = item.text().unwrap_or_default();
        if data.is_empty() || !text.is_empty() {
            data.push(ClipboardData {
                bytes: text.into_bytes(),
                format: self.inner.atoms.UTF8_STRING,
            });
        }
        self.inner.write(data, item.clone(), selection, wait)
    }

    pub(crate) fn get_any(&self, selection: ClipboardKind) -> Result<ClipboardItem> {
        self.inner.get_any(selection)
    }
}

impl Drop for Clipboard {
    fn drop(&mut self) {
        let mut global_cb = CLIPBOARD.lock();
        let should_shut_down = match global_cb.as_mut() {
            Some(cb) if Arc::ptr_eq(&cb.inner, &self.inner) => {
                cb.live_handles = cb.live_handles.saturating_sub(1);
                cb.live_handles == 0
            }
            _ => false,
        };
        if should_shut_down {
            let Some(global_cb) = global_cb.take() else {
                return;
            };
            let inner = Arc::clone(&self.inner);
            match std::thread::Builder::new()
                .name("Clipboard handover".to_owned())
                .spawn(move || shut_down(inner, global_cb))
            {
                Ok(handover) => HANDOVERS.lock().push(handover),
                Err(error) => {
                    log::error!(
                        "Failed to hand the clipboard over to the clipboard manager: {error}"
                    )
                }
            }
        }
    }
}

/// Threads handing a dropped clipboard's data to the clipboard manager.
static HANDOVERS: Mutex<Vec<JoinHandle<()>>> = parking_lot::const_mutex(Vec::new());

/// Waits for dropped clipboards to finish handing their data to the clipboard manager.
///
/// Called before the process exits, which would otherwise lose data still being handed over.
pub(crate) fn wait_for_clipboard_handovers() {
    let handovers = std::mem::take(&mut *HANDOVERS.lock());
    for handover in handovers {
        if handover.join().is_err() {
            log::error!("The clipboard handover thread panicked.");
        }
    }
}

/// Hands the clipboard's data to the clipboard manager, then stops serving it.
fn shut_down(inner: Arc<Inner>, global_cb: GlobalClipboard) {
    if let Err(e) = inner.ask_clipboard_manager_to_request_our_data() {
        log::error!(
            "Could not hand the clipboard data over to the clipboard manager: {}",
            e
        );
    }
    if let Err(e) = inner.server.conn.destroy_window(inner.server.win_id) {
        log::error!("Failed to destroy the clipboard window. Error: {}", e);
        return;
    }
    if let Err(e) = inner.server.conn.flush() {
        log::error!("Failed to flush the clipboard window. Error: {}", e);
        return;
    }
    if let Err(e) = global_cb.server_handle.join() {
        let message;
        if let Some(msg) = e.downcast_ref::<&'static str>() {
            message = Some((*msg).to_string());
        } else if let Some(msg) = e.downcast_ref::<String>() {
            message = Some(msg.clone());
        } else {
            message = None;
        }
        if let Some(message) = message {
            log::error!(
                "The clipboard server thread panicked. Panic message: '{}'",
                message,
            );
        } else {
            log::error!("The clipboard server thread panicked.");
        }
    }
}

fn into_unknown<E: std::fmt::Display>(error: E) -> Error {
    Error::Unknown {
        description: error.to_string(),
    }
}

/// Clipboard selection
///
/// Linux has a concept of clipboard "selections" which tend to be used in different contexts. This
/// enum provides a way to get/set to a specific clipboard
///
/// See <https://specifications.freedesktop.org/clipboards-spec/clipboards-0.1.txt> for a better
/// description of the different clipboards.
#[derive(Copy, Clone, Debug)]
pub enum ClipboardKind {
    /// Typically used selection for explicit cut/copy/paste actions (ie. windows/macos like
    /// clipboard behavior)
    Clipboard,

    /// Typically used for mouse selections and/or currently selected text. Accessible via middle
    /// mouse click.
    Primary,

    /// The secondary clipboard is rarely used but theoretically available on X11.
    Secondary,
}

/// Configuration on how long to wait for a new X11 copy event is emitted.
#[derive(Default)]
pub(crate) enum WaitConfig {
    /// Waits until the given [`Instant`] has reached.
    #[allow(
        unused,
        reason = "Right now we don't wait for clipboard contents to sync on app close, but we may in the future"
    )]
    Until(Instant),

    /// Waits forever until a new event is reached.
    #[allow(
        unused,
        reason = "Right now we don't wait for clipboard contents to sync on app close, but we may in the future"
    )]
    Forever,

    /// It shouldn't wait.
    #[default]
    None,
}

#[non_exhaustive]
pub enum Error {
    /// The clipboard contents were not available in the requested format.
    ContentNotAvailable,

    /// The clipboard owner did not reply before the timeout expired.
    TimedOut,

    /// The clipboard payload exceeded the safety size cap.
    PayloadTooLarge,

    /// The clipboard owner closed before finishing the transfer.
    OwnerClosed,

    /// The native clipboard is not accessible due to being held by another party.
    ClipboardOccupied,

    /// The image or the text that was about to be transferred to/from the clipboard could not be
    /// converted to the appropriate format.
    ConversionFailure,

    /// Any error that doesn't fit the other error types.
    Unknown { description: String },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ContentNotAvailable => f.write_str("The clipboard contents were not available in the requested format or the clipboard is empty."),
            Error::TimedOut => f.write_str("Timed out waiting for the clipboard owner to reply."),
            Error::PayloadTooLarge => f.write_str("The clipboard contents exceeded the maximum supported size."),
            Error::OwnerClosed => f.write_str("The clipboard owner closed before finishing the transfer."),
            Error::ClipboardOccupied => f.write_str("The native clipboard is not accessible due to being held by an other party."),
            Error::ConversionFailure => f.write_str("The image or the text that was about the be transferred to/from the clipboard could not be converted to the appropriate format."),
            Error::Unknown { description } => f.write_fmt(format_args!("Unknown error while interacting with the clipboard: {description}")),
        }
    }
}

impl std::error::Error for Error {}

impl std::fmt::Debug for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use Error::*;
        macro_rules! kind_to_str {
            ($( $e: pat ),*) => {
                match self {
                    $(
                        $e => stringify!($e),
                    )*
                }
            }
        }
        let name = kind_to_str!(
            ContentNotAvailable,
            TimedOut,
            PayloadTooLarge,
            OwnerClosed,
            ClipboardOccupied,
            ConversionFailure,
            Unknown { .. }
        );
        f.write_fmt(format_args!("{name} - \"{self}\""))
    }
}

impl Error {
    pub(crate) fn unknown<M: Into<String>>(message: M) -> Self {
        Error::Unknown {
            description: message.into(),
        }
    }
}
