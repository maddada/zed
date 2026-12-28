//! Measuring only (W1292), never merged: for every picture of a window, the place of the pointer it
//! was drawn with, when its drawing began and ended, when it was handed over, and when the system
//! says it came on screen. Off until [`start`].

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// One picture.
#[derive(Clone, Debug)]
pub struct Picture {
    /// The window's id.
    pub window: u64,
    /// The system asked for it.
    pub began: Instant,
    /// Laid out and painted.
    pub drawn: Instant,
    /// Given to the system.
    pub handed: Instant,
    /// On screen, where the system tells.
    pub shown: Option<Instant>,
    /// When the system planned to show it, where it says so beforehand.
    pub due: Option<Instant>,
    /// Where the pointer was for the window while it drew.
    pub pointer: (f32, f32),
}

static ON: AtomicBool = AtomicBool::new(false);
static PICTURES: Mutex<Vec<Picture>> = Mutex::new(Vec::new());
static NOTE: Mutex<String> = Mutex::new(String::new());
static DUE: Mutex<Option<Instant>> = Mutex::new(None);

/// Notes pictures from now on.
pub fn start() {
    PICTURES.lock().unwrap().clear();
    ON.store(true, Ordering::Release);
}

/// No more; returns what was noted.
pub fn stop() -> Vec<Picture> {
    ON.store(false, Ordering::Release);
    std::mem::take(&mut *PICTURES.lock().unwrap())
}

/// Something worth knowing about how pictures are shown.
pub fn say(note: impl Into<String>) {
    let note = note.into();
    let mut all = NOTE.lock().unwrap();
    if !all.contains(&note) {
        all.push_str(&note);
        all.push_str("; ");
    }
}

/// All that was said.
pub fn note() -> String {
    NOTE.lock().unwrap().clone()
}

static BUILT: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());

/// A view of this type was rendered.
pub(crate) fn built(name: &'static str) {
    if ON.load(Ordering::Acquire) {
        let mut built = BUILT.lock().unwrap();
        match built.iter_mut().find(|(known, _)| *known == name) {
            Some((_, times)) => *times += 1,
            None => built.push((name, 1)),
        }
    }
}

/// How often each type of view was rendered since this was last asked.
pub fn views() -> Vec<(&'static str, u32)> {
    std::mem::take(&mut *BUILT.lock().unwrap())
}

/// A switch for trying a fix without another build.
pub fn trying(name: &str) -> Option<f32> {
    std::env::var(name).ok()?.trim().parse().ok()
}

pub(crate) fn drawn(window: u64, began: Instant, pointer: (f32, f32)) {
    if ON.load(Ordering::Acquire) {
        let now = Instant::now();
        PICTURES.lock().unwrap().push(Picture {
            window,
            began,
            drawn: now,
            handed: now,
            shown: None,
            due: DUE.lock().unwrap().take(),
            pointer,
        });
    }
}

pub(crate) fn handed() {
    if ON.load(Ordering::Acquire)
        && let Some(last) = PICTURES.lock().unwrap().last_mut()
    {
        last.handed = Instant::now();
    }
}

/// The picture being handed over, for [`shown`].
pub fn current() -> Option<usize> {
    ON.load(Ordering::Acquire)
        .then(|| PICTURES.lock().unwrap().len().checked_sub(1))
        .flatten()
}

/// When the picture drawn next is planned to come on screen.
pub fn due(at: Instant) {
    *DUE.lock().unwrap() = Some(at);
}

/// It came on screen.
pub fn shown(picture: usize, at: Instant) {
    if ON.load(Ordering::Acquire)
        && let Some(picture) = PICTURES.lock().unwrap().get_mut(picture)
    {
        picture.shown = Some(at);
    }
}
