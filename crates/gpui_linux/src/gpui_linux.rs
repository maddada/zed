#![cfg(any(target_os = "linux", target_os = "freebsd"))]
mod fast;
mod linux;

#[cfg(feature = "x11")]
pub use fast::event_age::current_event_age;
#[cfg(feature = "x11")]
pub use linux::set_x11_scale_factor;
pub use linux::{current_platform, linux_platform};
