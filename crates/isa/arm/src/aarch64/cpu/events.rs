//! Stable per-PE event latch shared with the owning software platform.
use super::AArch64Cpu;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

impl AArch64Cpu {
    pub fn has_wait_or_event_state(&self) -> bool {
        self.wfi || self.wfe || self.event_pending()
    }

    pub fn event_pending(&self) -> bool {
        self.event_register.load(Ordering::Acquire)
    }

    pub(in crate::aarch64) fn set_event(&self) {
        self.event_register.store(true, Ordering::Release);
    }

    pub(super) fn clear_event(&self) {
        self.event_register.store(false, Ordering::Release);
    }

    pub(in crate::aarch64) fn take_event(&self) -> bool {
        self.event_register.swap(false, Ordering::AcqRel)
    }

    pub fn event_register_handle(&self) -> Arc<AtomicBool> {
        self.event_register.clone()
    }

    /// Bind a prepared CPU without publishing its saved latch value.
    pub fn bind_event_register(&mut self, handle: Arc<AtomicBool>) {
        self.event_register = handle;
    }
}
