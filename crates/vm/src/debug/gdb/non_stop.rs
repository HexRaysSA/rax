//! GDB RSP `QNonStop` asynchronous notification framing and `vStopped` queue.
//!
//! In non-stop mode (`QNonStop:1`), individual threads stop independently while
//! sibling threads continue executing. The stub notifies the client of the
//! first queued stop via an asynchronous notification packet (`%Stop:...#cs`)
//! and buffers subsequent stops until the client drains them with `vStopped`
//! (terminating with `OK` when the queue is empty).

use std::collections::VecDeque;
use std::io::Write;

use super::watchpoints::WatchpointKind;

/// One thread stop event formatted for GDB RSP replies or `%Stop:` notifications.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopEvent {
    /// POSIX-style signal number (e.g., 5 = SIGTRAP, 2 = SIGINT).
    pub signal: u8,
    /// One-based RSP thread identifier (or guest TID for user-mode targets).
    pub thread_id: usize,
    /// Zero-based virtual CPU/core index (if known).
    pub core: Option<usize>,
    /// Optional watchpoint trigger `(kind, address)`.
    pub watchpoint: Option<(WatchpointKind, u64)>,
}

impl StopEvent {
    pub fn thread_stop(signal: u8, zero_based_cpu: usize) -> Self {
        Self {
            signal,
            thread_id: zero_based_cpu + 1,
            core: Some(zero_based_cpu),
            watchpoint: None,
        }
    }

    pub fn watchpoint_stop(
        signal: u8,
        zero_based_cpu: usize,
        kind: WatchpointKind,
        addr: u64,
    ) -> Self {
        Self {
            signal,
            thread_id: zero_based_cpu + 1,
            core: Some(zero_based_cpu),
            watchpoint: Some((kind, addr)),
        }
    }

    /// Format as a GDB `T` stop-reply payload (without `$` / `%` framing).
    pub fn format_reply(&self) -> String {
        let mut s = format!("T{:02x}", self.signal);
        if let Some((kind, addr)) = self.watchpoint {
            s.push_str(kind.rsp_stop_reason());
            s.push(':');
            s.push_str(&format!("{addr:x};"));
        }
        s.push_str(&format!("thread:{:x};", self.thread_id));
        if let Some(core) = self.core {
            s.push_str(&format!("core:{core:x};"));
        }
        s
    }
}

/// Non-stop session state owned by the RSP transport loop.
#[derive(Debug, Default)]
pub struct NonStopState {
    enabled: bool,
    notification_in_flight: bool,
    queue: VecDeque<StopEvent>,
}

impl NonStopState {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.notification_in_flight = false;
            self.queue.clear();
        }
    }

    /// Enqueue a stop event. Returns `Some(payload)` when the caller should
    /// immediately emit `%Stop:<payload>#<cs>` (no prior notification is still
    /// awaiting a `vStopped` drain).
    pub fn push_stop(&mut self, event: StopEvent) -> Option<String> {
        if !self.notification_in_flight {
            self.notification_in_flight = true;
            Some(event.format_reply())
        } else {
            self.queue.push_back(event);
            None
        }
    }

    /// Handle a `vStopped` packet from the client. Returns the next queued stop
    /// reply payload, or `"OK"` once all pending stops have been delivered.
    pub fn handle_vstopped(&mut self) -> String {
        if let Some(next) = self.queue.pop_front() {
            next.format_reply()
        } else {
            self.notification_in_flight = false;
            "OK".to_string()
        }
    }

    pub fn pending_count(&self) -> usize {
        self.queue.len()
    }
}

/// Write a GDB RSP asynchronous notification (`%<data>#<checksum>`).
pub fn send_notification<W: Write>(writer: &mut W, data: &str) -> std::io::Result<()> {
    let sum = data
        .as_bytes()
        .iter()
        .fold(0u8, |acc, &b| acc.wrapping_add(b));
    write!(writer, "%{data}#{sum:02x}")?;
    writer.flush()
}

/// Write an asynchronous `%Stop:<reply>#<cs>` notification for `event`.
pub fn send_stop_notification<W: Write>(writer: &mut W, reply: &str) -> std::io::Result<()> {
    send_notification(writer, &format!("Stop:{reply}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_stop_queue_notifies_first_then_drains_via_vstopped() {
        let mut ns = NonStopState::new();
        ns.set_enabled(true);

        let first = ns.push_stop(StopEvent::thread_stop(5, 0));
        assert_eq!(first.as_deref(), Some("T05thread:1;core:0;"));

        // Second stop queues silently while first notification is in flight.
        let second = ns.push_stop(StopEvent::watchpoint_stop(
            5,
            1,
            WatchpointKind::Write,
            0x2000,
        ));
        assert!(second.is_none());
        assert_eq!(ns.pending_count(), 1);

        // First vStopped returns the queued event; second returns OK.
        assert_eq!(ns.handle_vstopped(), "T05watch:2000;thread:2;core:1;");
        assert_eq!(ns.handle_vstopped(), "OK");

        // After draining, the next stop triggers a fresh %Stop: notification.
        let third = ns.push_stop(StopEvent::thread_stop(2, 0));
        assert_eq!(third.as_deref(), Some("T02thread:1;core:0;"));
    }

    #[test]
    fn async_notification_uses_percent_framing_and_valid_checksum() {
        let mut wire = Vec::new();
        send_stop_notification(&mut wire, "T05thread:1;core:0;").unwrap();
        let text = String::from_utf8(wire).unwrap();
        assert!(text.starts_with("%Stop:T05thread:1;core:0;#"));
        let (body, hex_cs) = text[1..].split_once('#').unwrap();
        let expected = body.bytes().fold(0u8, u8::wrapping_add);
        assert_eq!(u8::from_str_radix(hex_cs, 16).unwrap(), expected);
    }
}
