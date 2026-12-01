//! Ghostex: a new window stays cloaked until its first frame is on screen.
//!
//! CDXC:PlatformSupport 2026-12-01 WHY:
//! Windows showed a GPUI window as soon as it was created, before its view was built or any frame
//! presented, so DWM drew the empty window (its border and shadow over grey, or its acrylic) until
//! GPUI's first frame landed: Settings and the other app modals flashed a grey rectangle where they
//! would open, and on a slow computer the grey stayed for a while. A window is now cloaked from
//! creation. Windows still treats it as shown, so it activates, takes focus and gets the WM_PAINT
//! that draws it, but DWM draws none of it until the GPU has finished the first presented frame.
//! Keeping it hidden instead would not work: a hidden window gets no WM_PAINT, so it never draws.

use std::cell::RefCell;

use gpui_util::ResultExt as _;
use windows::{
    Win32::{
        Foundation::HWND,
        Graphics::{
            Direct3D11::{D3D11_QUERY_DESC, D3D11_QUERY_EVENT, ID3D11Query},
            Dwm::{
                DWM_CLOAKED_APP, DWMWA_CLOAK, DWMWA_CLOAKED, DwmGetWindowAttribute,
                DwmSetWindowAttribute,
            },
        },
    },
    core::BOOL,
};

use crate::DirectXRenderer;

#[derive(Default)]
enum Stage {
    /// Not cloaked: the first frame is on screen, or cloaking failed.
    #[default]
    Shown,
    /// Cloaked, no frame presented yet.
    Cloaked,
    /// Cloaked, the first frame presented; the query completes once the GPU has drawn it.
    Presented(ID3D11Query),
}

#[derive(Default)]
pub(crate) struct FirstFrame {
    stage: RefCell<Stage>,
}

impl FirstFrame {
    /// Cloaks `hwnd`, which is not shown yet.
    pub(crate) fn cloak(&self, hwnd: HWND) {
        if set_cloaked(hwnd, true) {
            *self.stage.borrow_mut() = Stage::Cloaked;
        }
    }

    /// Called after every draw: the first one that presented a frame starts waiting for the GPU to
    /// finish it. A draw that failed uncloaks at once, so a window that cannot draw still shows.
    pub(crate) fn drawn(&self, hwnd: HWND, renderer: &DirectXRenderer, presented: bool, ok: bool) {
        if !matches!(*self.stage.borrow(), Stage::Cloaked) {
            return;
        }
        if !ok {
            self.uncloak(hwnd);
            return;
        }
        if !presented {
            return;
        }
        match frame_done_query(renderer) {
            Some(query) => *self.stage.borrow_mut() = Stage::Presented(query),
            None => self.uncloak(hwnd),
        }
    }

    /// Called at the start of every paint: uncloaks once the first frame is drawn. Returns whether
    /// the window is still waiting for it, so the caller asks for another paint.
    pub(crate) fn poll(&self, hwnd: HWND, renderer: &DirectXRenderer) -> bool {
        let done = match &*self.stage.borrow() {
            Stage::Shown => return false,
            Stage::Cloaked => return true,
            Stage::Presented(query) => frame_done(renderer, query),
        };
        if done {
            self.uncloak(hwnd);
        }
        !done
    }

    pub(crate) fn is_cloaked(&self) -> bool {
        !matches!(*self.stage.borrow(), Stage::Shown)
    }

    fn uncloak(&self, hwnd: HWND) {
        *self.stage.borrow_mut() = Stage::Shown;
        set_cloaked(hwnd, false);
    }
}

/// Whether `hwnd` is cloaked by this app (its first-frame cloak), not by the shell (a window on
/// another virtual desktop), which uncloaks it without telling us.
pub(crate) fn is_cloaked(hwnd: HWND) -> bool {
    let mut cloaked = 0u32;
    unsafe {
        DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED,
            &mut cloaked as *mut u32 as *mut _,
            std::mem::size_of::<u32>() as u32,
        )
    }
    .is_ok()
        && cloaked & DWM_CLOAKED_APP != 0
}

fn set_cloaked(hwnd: HWND, cloaked: bool) -> bool {
    let value = BOOL::from(cloaked);
    unsafe {
        DwmSetWindowAttribute(
            hwnd,
            DWMWA_CLOAK,
            &value as *const BOOL as *const _,
            std::mem::size_of::<BOOL>() as u32,
        )
    }
    .log_err()
    .is_some()
}

/// An event query issued after the frame just presented.
fn frame_done_query(renderer: &DirectXRenderer) -> Option<ID3D11Query> {
    let devices = renderer.devices.as_ref()?;
    let desc = D3D11_QUERY_DESC {
        Query: D3D11_QUERY_EVENT,
        MiscFlags: 0,
    };
    let mut query = None;
    unsafe { devices.device.CreateQuery(&desc, Some(&mut query)) }.log_err()?;
    let query = query?;
    unsafe { devices.device_context.End(&query) };
    Some(query)
}

/// Whether the GPU has finished the work before `query`. A lost device counts as done, so the
/// window shows rather than staying cloaked.
fn frame_done(renderer: &DirectXRenderer, query: &ID3D11Query) -> bool {
    let Some(devices) = renderer.devices.as_ref() else {
        return true;
    };
    let mut done = BOOL(0);
    // S_FALSE (not done yet) leaves `done` untouched.
    unsafe {
        devices.device_context.GetData(
            query,
            Some(&mut done as *mut BOOL as *mut _),
            std::mem::size_of::<BOOL>() as u32,
            0,
        )
    }
    .map_or(true, |()| done.as_bool())
}
