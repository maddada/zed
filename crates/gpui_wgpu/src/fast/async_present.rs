//! Presents NVIDIA XWayland frames after their GPU submission finishes, off
//! the main thread so GPUI's refresh timer, input handling, and CEF's external
//! message pump overlap with GPU execution instead of stalling the main thread
//! while preserving the zero-flicker guarantee before `vkQueuePresentKHR`.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, SendError, SyncSender};
use std::thread::JoinHandle;
use std::time::Duration;

const WAIT_TIMEOUT: Duration = Duration::from_millis(100);

pub(crate) struct PendingPresent {
    pub(crate) device: Arc<wgpu::Device>,
    pub(crate) queue: Arc<wgpu::Queue>,
    pub(crate) submission: wgpu::SubmissionIndex,
    pub(crate) frame: wgpu::SurfaceTexture,
}

pub(crate) struct AsyncPresenter {
    tx: Option<SyncSender<PendingPresent>>,
    done_rx: Receiver<()>,
    handle: Option<JoinHandle<()>>,
    in_flight: bool,
}

impl AsyncPresenter {
    pub(crate) fn new() -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<PendingPresent>(1);
        let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let handle = std::thread::Builder::new()
            .name("gpui-xwayland-present".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    present_after_wait(job);
                    if done_tx.send(()).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            tx: Some(tx),
            done_rx,
            handle: Some(handle),
            in_flight: false,
        })
    }

    pub(crate) fn wait_idle(&mut self) {
        if self.in_flight {
            let _ = self.done_rx.recv();
            self.in_flight = false;
        }
    }

    pub(crate) fn submit(&mut self, job: PendingPresent) {
        self.wait_idle();
        if let Some(tx) = &self.tx {
            match tx.send(job) {
                Ok(()) => {
                    self.in_flight = true;
                }
                Err(SendError(job)) => present_after_wait(job),
            }
        } else {
            present_after_wait(job);
        }
    }
}

impl Drop for AsyncPresenter {
    fn drop(&mut self) {
        self.wait_idle();
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub(crate) fn present_after_wait(job: PendingPresent) {
    if let Err(error) = job.device.poll(wgpu::PollType::Wait {
        submission_index: Some(job.submission),
        timeout: Some(WAIT_TIMEOUT),
    }) {
        log::warn!("Waiting for the frame before presenting it failed: {error:?}");
    }
    job.queue.present(job.frame);
}
