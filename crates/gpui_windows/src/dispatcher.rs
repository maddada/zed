use std::{
    ffi::c_void,
    ptr::NonNull,
    sync::atomic::{AtomicBool, Ordering},
    thread::{ThreadId, current},
    time::Duration,
};

use anyhow::Context;
use gpui_util::ResultExt;
use windows::Win32::{
    Foundation::{FILETIME, LPARAM, WPARAM},
    Media::{timeBeginPeriod, timeEndPeriod},
    System::Threading::{
        CloseThreadpoolTimer, CreateThreadpoolTimer, GetCurrentThread, PTP_CALLBACK_INSTANCE,
        PTP_TIMER, SetThreadPriority, SetThreadpoolTimer, THREAD_PRIORITY_TIME_CRITICAL,
        TP_CALLBACK_ENVIRON_V3, TP_CALLBACK_PRIORITY, TP_CALLBACK_PRIORITY_HIGH,
        TP_CALLBACK_PRIORITY_LOW, TP_CALLBACK_PRIORITY_NORMAL, TrySubmitThreadpoolCallback,
    },
    UI::WindowsAndMessaging::PostMessageW,
};

use crate::{HWND, SafeHwnd, WM_GPUI_TASK_DISPATCHED_ON_MAIN_THREAD};
use gpui::{
    PlatformDispatcher, Priority, PriorityQueueSender, RunnableVariant, TimerResolutionGuard,
};

thread_local! {
    static RUNNING_FOREGROUND_TASK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// How many window callbacks are on this thread's stack.
    static APP_CALLBACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The wake-up a window callback held back: the platform window and its validation number.
    static HELD_WAKE_UP: std::cell::Cell<Option<(HWND, usize)>> =
        const { std::cell::Cell::new(None) };
}

/// Whether a foreground task is running further up this thread's stack.
///
/// CDXC:PlatformSupport 2026-11-19 WHY:
/// A foreground task usually holds the App borrowed, and Windows can run window messages inside
/// it (a modal loop, a COM call or a synchronous Win32 call that pumps). The queued tasks that
/// such a nested message runs would borrow the App again and panic; before #675 that panic
/// aborted the app as "panic in a function that cannot unwind", after `RefCell already borrowed`
/// errors in the log. They stay queued instead: the outer `run_foreground_task` or size-move timer
/// loop runs them once the running task returns, and a new task posts a fresh wake-up.
///
/// Window callbacks ([`AppCallback`]) borrow the App in the same way, so this is also true inside
/// one of those.
pub(crate) fn must_hold_foreground_tasks() -> bool {
    RUNNING_FOREGROUND_TASK.get() || APP_CALLBACKS.get() > 0
}

/// Marks a window or platform callback that enters the App (input, resize, paint, close, launch)
/// until it is dropped.
///
/// CDXC:PlatformSupport 2026-12-26 WHY:
/// Windows can run window messages inside such a callback too (opening a window from a click pumps
/// them), and a timer's task run there panicked on the borrowed App and closed Ghostex (#1926,
/// #2421). The queued tasks wait for the callback. Unlike a foreground task, a callback has no loop
/// that runs the queue afterwards, and the wake-up it swallowed is gone, so the outermost one posts
/// a new wake-up when it ends; without it every timer would stall until the next task was queued.
pub(crate) struct AppCallback(std::marker::PhantomData<*const ()>);

impl AppCallback {
    pub(crate) fn enter() -> Self {
        APP_CALLBACKS.set(APP_CALLBACKS.get() + 1);
        Self(std::marker::PhantomData)
    }

    /// Has the outermost callback on the stack, if there is one, wake the queue when it ends.
    pub(crate) fn hold_wake_up(platform_window: HWND, validation_number: usize) {
        if APP_CALLBACKS.get() > 0 {
            HELD_WAKE_UP.set(Some((platform_window, validation_number)));
        }
    }
}

impl Drop for AppCallback {
    fn drop(&mut self) {
        let outer = APP_CALLBACKS.get() - 1;
        APP_CALLBACKS.set(outer);
        if outer == 0
            && let Some((platform_window, validation_number)) = HELD_WAKE_UP.take()
        {
            unsafe {
                PostMessageW(
                    Some(platform_window),
                    WM_GPUI_TASK_DISPATCHED_ON_MAIN_THREAD,
                    WPARAM(validation_number),
                    LPARAM(0),
                )
                .log_err();
            }
        }
    }
}

pub(crate) struct WindowsDispatcher {
    pub(crate) wake_posted: AtomicBool,
    main_sender: PriorityQueueSender<RunnableVariant>,
    main_thread_id: ThreadId,
    pub(crate) platform_window_handle: SafeHwnd,
    validation_number: usize,
}

impl WindowsDispatcher {
    pub(crate) fn new(
        main_sender: PriorityQueueSender<RunnableVariant>,
        platform_window_handle: HWND,
        validation_number: usize,
    ) -> Self {
        let main_thread_id = current().id();
        let platform_window_handle = platform_window_handle.into();

        WindowsDispatcher {
            main_sender,
            main_thread_id,
            platform_window_handle,
            validation_number,
            wake_posted: AtomicBool::new(false),
        }
    }

    fn dispatch_on_threadpool(&self, priority: TP_CALLBACK_PRIORITY, runnable: RunnableVariant) {
        let environ = TP_CALLBACK_ENVIRON_V3 {
            Version: 3,
            CallbackPriority: priority,
            Size: size_of::<TP_CALLBACK_ENVIRON_V3>() as u32,
            ..Default::default()
        };

        // If the thread pool never runs our callback, the matching `from_raw` is never called, which leaks the runnable.
        // Dropping the scheduled runnable would cancel its task and make the next poll of any awaiter panic. Since we expect
        // the scenario to usually happen during shutdown, this leak is acceptable.
        let context = runnable.into_raw().as_ptr() as *mut c_void;

        unsafe {
            TrySubmitThreadpoolCallback(Some(run_work_callback), Some(context), Some(&environ))
                .log_err();
        }
    }

    fn dispatch_on_threadpool_after(&self, runnable: RunnableVariant, duration: Duration) {
        let context = runnable.into_raw().as_ptr() as *mut c_void;

        unsafe {
            if let Ok(timer) = CreateThreadpoolTimer(Some(run_timer_callback), Some(context), None)
            {
                // Negative FILETIME expresses a relative delay in 100ns ticks
                let ticks = (duration.as_nanos() / 100).min(i64::MAX as u128) as i64;
                let due = (-ticks) as u64;
                let due_time = FILETIME {
                    dwLowDateTime: due as u32,
                    dwHighDateTime: (due >> 32) as u32,
                };
                SetThreadpoolTimer(timer, Some(&due_time), 0, None);
            }
        }
    }

    /// Runs a runnable from the main thread's queue, noting that a foreground task is running
    /// until it returns.
    pub(crate) fn execute_foreground_runnable(runnable: RunnableVariant) {
        struct Running(bool);
        impl Drop for Running {
            fn drop(&mut self) {
                RUNNING_FOREGROUND_TASK.set(self.0);
            }
        }
        let _running = Running(RUNNING_FOREGROUND_TASK.replace(true));
        Self::execute_runnable(runnable);
    }

    #[inline(always)]
    pub(crate) fn execute_runnable(runnable: RunnableVariant) {
        let location = runnable.metadata().location;
        let spawned = runnable.metadata().spawned;
        gpui::profiler::update_running_task(spawned, location);
        runnable.run();
        gpui::profiler::save_task_timing();
    }
}

impl PlatformDispatcher for WindowsDispatcher {
    fn is_main_thread(&self) -> bool {
        current().id() == self.main_thread_id
    }

    fn dispatch(&self, runnable: RunnableVariant, priority: Priority) {
        let priority = match priority {
            Priority::RealtimeAudio => {
                panic!("RealtimeAudio priority should use spawn_realtime, not dispatch")
            }
            Priority::High => TP_CALLBACK_PRIORITY_HIGH,
            Priority::Medium => TP_CALLBACK_PRIORITY_NORMAL,
            Priority::Low => TP_CALLBACK_PRIORITY_LOW,
        };
        self.dispatch_on_threadpool(priority, runnable);
    }

    fn dispatch_on_main_thread(&self, runnable: RunnableVariant, priority: Priority) {
        match self.main_sender.send(priority, runnable) {
            Ok(_) => {
                if !self.wake_posted.swap(true, Ordering::AcqRel) {
                    unsafe {
                        PostMessageW(
                            Some(self.platform_window_handle.as_raw()),
                            WM_GPUI_TASK_DISPATCHED_ON_MAIN_THREAD,
                            WPARAM(self.validation_number),
                            LPARAM(0),
                        )
                        .log_err();
                    }
                }
            }
            Err(runnable) => {
                // NOTE: Runnable may wrap a Future that is !Send.
                //
                // This is usually safe because we only poll it on the main thread.
                // However if the send fails, we know that:
                // 1. main_receiver has been dropped (which implies the app is shutting down)
                // 2. we are on a background thread.
                // It is not safe to drop something !Send on the wrong thread, and
                // the app will exit soon anyway, so we must forget the runnable.
                std::mem::forget(runnable);
            }
        }
    }

    fn dispatch_after(&self, duration: Duration, runnable: RunnableVariant) {
        self.dispatch_on_threadpool_after(runnable, duration);
    }

    fn spawn_realtime(&self, f: Box<dyn FnOnce() + Send>) {
        std::thread::spawn(move || {
            // SAFETY: always safe to call
            let thread_handle = unsafe { GetCurrentThread() };

            // SAFETY: thread_handle is a valid handle to the current thread
            unsafe { SetThreadPriority(thread_handle, THREAD_PRIORITY_TIME_CRITICAL) }
                .context("thread priority")
                .log_err();

            f();
        });
    }

    fn increase_timer_resolution(&self) -> TimerResolutionGuard {
        unsafe {
            timeBeginPeriod(1);
        }
        gpui_util::defer(Box::new(|| unsafe {
            timeEndPeriod(1);
        }))
    }
}

unsafe extern "system" fn run_work_callback(
    _instance: PTP_CALLBACK_INSTANCE,
    context: *mut c_void,
) {
    let runnable = unsafe { RunnableVariant::from_raw(NonNull::new_unchecked(context as *mut ())) };
    WindowsDispatcher::execute_runnable(runnable);
}

unsafe extern "system" fn run_timer_callback(
    _instance: PTP_CALLBACK_INSTANCE,
    context: *mut c_void,
    timer: PTP_TIMER,
) {
    let runnable = unsafe { RunnableVariant::from_raw(NonNull::new_unchecked(context as *mut ())) };
    WindowsDispatcher::execute_runnable(runnable);
    unsafe { CloseThreadpoolTimer(timer) };
}
