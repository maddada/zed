use std::{
    os::fd::{AsRawFd, BorrowedFd, OwnedFd},
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use filedescriptor::{FileDescriptor, Pipe};
use strum::IntoEnumIterator;
use wayland_client::{Connection, protocol::wl_data_offer::WlDataOffer};
use wayland_protocols::wp::primary_selection::zv1::client::zwp_primary_selection_offer_v1::ZwpPrimarySelectionOfferV1;

use crate::linux::platform::{
    CLIPBOARD_CHUNK_TIMEOUT, CLIPBOARD_MAX_BYTES, CLIPBOARD_TOTAL_TIMEOUT,
    CLIPBOARD_WRITE_CHUNK_TIMEOUT, CLIPBOARD_WRITE_TOTAL_TIMEOUT, PipeReadError, read_fd_bounded,
    write_fd_bounded,
};
use gpui::{BackgroundExecutor, ClipboardEntry, ClipboardItem, Image, ImageFormat, hash};

/// Text mime types that we'll offer to other programs.
pub(crate) const TEXT_MIME_TYPES: [&str; 3] =
    ["text/plain;charset=utf-8", "UTF8_STRING", "text/plain"];
pub(crate) const FILE_LIST_MIME_TYPE: &str = "text/uri-list";

/// Text mime types that we'll accept from other programs.
pub(crate) const ALLOWED_TEXT_MIME_TYPES: [&str; 2] = ["text/plain;charset=utf-8", "UTF8_STRING"];

/// Cap concurrent outgoing Wayland clipboard transfers so stalled pasting apps
/// cannot accumulate unbounded background tasks or memory.
const MAX_CONCURRENT_SENDS: usize = 8;

/// The MIME types other programs can paste the item as: each image under its own type, then
/// text. An image-only item offers no text type, so a paste gets the image, not an empty string.
pub(crate) fn offered_mime_types(item: &ClipboardItem) -> Vec<&'static str> {
    let mut mime_types = Vec::new();
    for entry in item.entries() {
        if let ClipboardEntry::Image(image) = entry {
            let mime_type = image.format.mime_type();
            if !mime_types.contains(&mime_type) {
                mime_types.push(mime_type);
            }
        }
    }
    if mime_types.is_empty() || item.text().is_some_and(|text| !text.is_empty()) {
        mime_types.extend(TEXT_MIME_TYPES);
    }
    mime_types
}

fn bytes_for_mime_type(item: &ClipboardItem, mime_type: &str) -> Option<Vec<u8>> {
    let image = item.entries().iter().find_map(|entry| match entry {
        ClipboardEntry::Image(image) if image.format.mime_type() == mime_type => Some(image),
        _ => None,
    });
    match image {
        Some(image) => Some(image.bytes.clone()),
        None => item.text().map(String::into_bytes),
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum PreparedFormat {
    Text,
    Image(ImageFormat),
}

pub(crate) enum PreparedRead {
    Ready(Option<ClipboardItem>),
    Pending {
        fd: FileDescriptor,
        format: PreparedFormat,
        generation: u64,
    },
}

pub(crate) fn decode_prepared_read(
    fd: FileDescriptor,
    format: PreparedFormat,
) -> Option<ClipboardItem> {
    let bytes = match read_fd_bounded(
        fd,
        CLIPBOARD_CHUNK_TIMEOUT,
        CLIPBOARD_TOTAL_TIMEOUT,
        CLIPBOARD_MAX_BYTES,
    ) {
        Ok(bytes) => bytes,
        Err(PipeReadError::TimedOut) => {
            log::warn!("Wayland clipboard read timed out");
            return None;
        }
        Err(PipeReadError::TooLarge) => {
            log::warn!(
                "Wayland clipboard payload exceeded {} byte limit",
                CLIPBOARD_MAX_BYTES
            );
            return None;
        }
        Err(PipeReadError::Io(err)) => {
            log::error!("error reading clipboard pipe: {err:?}");
            return None;
        }
    };
    decode_bytes(bytes, format)
}

fn decode_bytes(bytes: Vec<u8>, format: PreparedFormat) -> Option<ClipboardItem> {
    match format {
        PreparedFormat::Text => {
            let text_content = match String::from_utf8(bytes) {
                Ok(content) => content,
                Err(err) => {
                    log::error!("Failed to convert clipboard content to UTF-8: {err}");
                    return None;
                }
            };
            // Normalize the text to unix line endings, otherwise
            // copying from eg: firefox inserts a lot of blank
            // lines, and that is super annoying.
            let result = text_content.replace("\r\n", "\n");
            Some(ClipboardItem::new_string(result))
        }
        PreparedFormat::Image(format) => {
            if bytes.is_empty() {
                return None;
            }
            let id = hash(&bytes);
            Some(ClipboardItem {
                entries: vec![ClipboardEntry::Image(Image { format, bytes, id })],
            })
        }
    }
}

pub(crate) struct Clipboard {
    connection: Connection,
    background_executor: BackgroundExecutor,
    self_mime: String,
    active_sends: Arc<AtomicUsize>,

    // Internal clipboard
    contents: Option<ClipboardItem>,
    primary_contents: Option<ClipboardItem>,

    // External clipboard
    cached_read: Option<ClipboardItem>,
    current_offer: Option<DataOffer<WlDataOffer>>,
    offer_generation: u64,
    cached_primary_read: Option<ClipboardItem>,
    current_primary_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>,
    primary_offer_generation: u64,
}

pub(crate) trait ReceiveData {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>);
}

impl ReceiveData for WlDataOffer {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

impl ReceiveData for ZwpPrimarySelectionOfferV1 {
    fn receive_data(&self, mime_type: String, fd: BorrowedFd<'_>) {
        self.receive(mime_type, fd);
    }
}

#[derive(Clone, Debug)]
/// Wrapper for `WlDataOffer` and `ZwpPrimarySelectionOfferV1`, used to help track mime types.
pub(crate) struct DataOffer<T: ReceiveData> {
    pub inner: T,
    mime_types: Vec<String>,
}

impl<T: ReceiveData> DataOffer<T> {
    pub fn new(offer: T) -> Self {
        Self {
            inner: offer,
            mime_types: Vec::new(),
        }
    }

    pub fn add_mime_type(&mut self, mime_type: String) {
        self.mime_types.push(mime_type)
    }

    fn has_mime_type(&self, mime_type: &str) -> bool {
        self.mime_types.iter().any(|t| t == mime_type)
    }

    fn preferred_mime(&self) -> Option<(&str, PreparedFormat)> {
        if let Some(mime_type) = self.mime_types.iter().find(|mime_type| {
            ALLOWED_TEXT_MIME_TYPES
                .iter()
                .any(|allowed| allowed == mime_type)
        }) {
            return Some((mime_type.as_str(), PreparedFormat::Text));
        }
        for format in ImageFormat::iter() {
            let mime_type = format.mime_type();
            if self.has_mime_type(mime_type) {
                return Some((mime_type, PreparedFormat::Image(format)));
            }
        }
        None
    }

    fn start_receive(&self, connection: &Connection, mime_type: &str) -> Option<FileDescriptor> {
        let pipe = match Pipe::new() {
            Ok(pipe) => pipe,
            Err(err) => {
                log::error!("error creating clipboard pipe: {err:?}");
                return None;
            }
        };
        // SAFETY: `pipe.write` stays alive for the duration of `receive_data`.
        self.inner.receive_data(mime_type.to_string(), unsafe {
            BorrowedFd::borrow_raw(pipe.write.as_raw_fd())
        });
        let fd = pipe.read;
        drop(pipe.write);

        if let Err(err) = connection.flush() {
            log::error!("error flushing Wayland clipboard receive: {err:?}");
            return None;
        }
        Some(fd)
    }
}

impl Clipboard {
    pub fn new(connection: Connection, background_executor: BackgroundExecutor) -> Self {
        Self {
            connection,
            background_executor,
            self_mime: format!("pid/{}", std::process::id()),
            active_sends: Arc::new(AtomicUsize::new(0)),

            contents: None,
            primary_contents: None,

            cached_read: None,
            current_offer: None,
            offer_generation: 0,
            cached_primary_read: None,
            current_primary_offer: None,
            primary_offer_generation: 0,
        }
    }

    pub fn set(&mut self, item: ClipboardItem) {
        self.contents = Some(item);
    }

    pub fn set_primary(&mut self, item: ClipboardItem) {
        self.primary_contents = Some(item);
    }

    pub fn set_offer(&mut self, data_offer: Option<DataOffer<WlDataOffer>>) {
        self.offer_generation = self.offer_generation.wrapping_add(1);
        self.cached_read = None;
        self.current_offer = data_offer;
    }

    pub fn set_primary_offer(&mut self, data_offer: Option<DataOffer<ZwpPrimarySelectionOfferV1>>) {
        self.primary_offer_generation = self.primary_offer_generation.wrapping_add(1);
        self.cached_primary_read = None;
        self.current_primary_offer = data_offer;
    }

    pub fn self_mime(&self) -> String {
        self.self_mime.clone()
    }

    pub fn send(&self, mime_type: String, fd: OwnedFd) {
        if let Some(bytes) = self
            .contents
            .as_ref()
            .and_then(|contents| bytes_for_mime_type(contents, &mime_type))
        {
            self.send_bytes(fd, bytes);
        }
    }

    pub fn send_primary(&self, mime_type: String, fd: OwnedFd) {
        if let Some(bytes) = self
            .primary_contents
            .as_ref()
            .and_then(|contents| bytes_for_mime_type(contents, &mime_type))
        {
            self.send_bytes(fd, bytes);
        }
    }

    pub fn prepare_read(&self) -> PreparedRead {
        Self::prepare_offer(
            &self.connection,
            &self.self_mime,
            self.current_offer.as_ref(),
            self.cached_read.as_ref(),
            self.contents.as_ref(),
            self.offer_generation,
        )
    }

    pub fn prepare_primary_read(&self) -> PreparedRead {
        Self::prepare_offer(
            &self.connection,
            &self.self_mime,
            self.current_primary_offer.as_ref(),
            self.cached_primary_read.as_ref(),
            self.primary_contents.as_ref(),
            self.primary_offer_generation,
        )
    }

    fn prepare_offer<T: ReceiveData>(
        connection: &Connection,
        self_mime: &str,
        offer: Option<&DataOffer<T>>,
        cached: Option<&ClipboardItem>,
        own: Option<&ClipboardItem>,
        generation: u64,
    ) -> PreparedRead {
        let Some(offer) = offer else {
            return PreparedRead::Ready(None);
        };
        if let Some(cached) = cached {
            return PreparedRead::Ready(Some(cached.clone()));
        }
        if offer.has_mime_type(self_mime) {
            return PreparedRead::Ready(own.cloned());
        }
        let Some((mime_type, format)) = offer.preferred_mime() else {
            return PreparedRead::Ready(None);
        };
        let Some(fd) = offer.start_receive(connection, mime_type) else {
            return PreparedRead::Ready(None);
        };
        PreparedRead::Pending {
            fd,
            format,
            generation,
        }
    }

    pub fn cache_read(&mut self, generation: u64, item: ClipboardItem) {
        if self.offer_generation == generation {
            self.cached_read = Some(item);
        }
    }

    pub fn cache_primary_read(&mut self, generation: u64, item: ClipboardItem) {
        if self.primary_offer_generation == generation {
            self.cached_primary_read = Some(item);
        }
    }

    pub fn read(&mut self) -> Option<ClipboardItem> {
        match self.prepare_read() {
            PreparedRead::Ready(item) => item,
            PreparedRead::Pending {
                fd,
                format,
                generation,
            } => {
                let item = decode_prepared_read(fd, format)?;
                self.cache_read(generation, item.clone());
                Some(item)
            }
        }
    }

    pub fn read_primary(&mut self) -> Option<ClipboardItem> {
        match self.prepare_primary_read() {
            PreparedRead::Ready(item) => item,
            PreparedRead::Pending {
                fd,
                format,
                generation,
            } => {
                let item = decode_prepared_read(fd, format)?;
                self.cache_primary_read(generation, item.clone());
                Some(item)
            }
        }
    }

    pub fn send_bytes(&self, fd: OwnedFd, bytes: Vec<u8>) {
        // Sending on a background thread with O_NONBLOCK and bounded poll timeouts
        // prevents a slow or stalled pasting app from blocking the Wayland event loop.
        let prev = self.active_sends.fetch_add(1, Ordering::AcqRel);
        if prev >= MAX_CONCURRENT_SENDS {
            self.active_sends.fetch_sub(1, Ordering::AcqRel);
            log::warn!("Dropping Wayland clipboard send: too many concurrent transfers");
            return;
        }
        let active_sends = Arc::clone(&self.active_sends);
        self.background_executor
            .spawn(async move {
                let _guard = gpui_util::defer(move || {
                    active_sends.fetch_sub(1, Ordering::AcqRel);
                });
                write_fd_bounded(
                    fd,
                    &bytes,
                    CLIPBOARD_WRITE_CHUNK_TIMEOUT,
                    CLIPBOARD_WRITE_TOTAL_TIMEOUT,
                );
            })
            .detach();
    }
}
