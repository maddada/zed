//! How old the X11 event being handled is. While a frame takes long, the events behind it wait and
//! then come all at once: the speed of two fingers follows from when they moved, not from when
//! that was read.

use std::{cell::RefCell, time::Instant};

/// More than this is a clock that jumped, not a wait.
const LONGEST_WAIT: i64 = 2000;

struct Clock {
    /// A moment here and the X server's time of the event that came with it, in milliseconds.
    start: (Instant, u32),
    /// How far the least delayed event was behind that.
    least: i64,
    age: i64,
}

thread_local! {
    static CLOCK: RefCell<Option<Clock>> = const { RefCell::new(None) };
}

/// Every pointer event says its `time` here before it is handled.
pub(crate) fn event_came(time: u32) {
    let now = Instant::now();
    CLOCK.with_borrow_mut(|clock| {
        let known = clock.get_or_insert(Clock {
            start: (now, time),
            least: 0,
            age: 0,
        });
        let here = now.duration_since(known.start.0).as_millis() as i64;
        // The server's milliseconds start over after 49 days, `start` moves on long before.
        let there = i64::from(time.wrapping_sub(known.start.1) as i32);
        let behind = here - there;
        known.least = known.least.min(behind);
        known.age = behind - known.least;
        if known.age > LONGEST_WAIT || here > i64::from(i32::MAX / 2) {
            *clock = Some(Clock {
                start: (now, time),
                least: 0,
                age: 0,
            });
        }
    });
}

/// Seconds since the pointer event being handled happened.
pub fn current_event_age() -> f64 {
    CLOCK.with_borrow(|clock| {
        clock
            .as_ref()
            .map_or(0.0, |clock| clock.age as f64 / 1000.0)
    })
}
