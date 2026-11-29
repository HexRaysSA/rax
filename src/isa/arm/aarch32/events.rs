//! Event latches and halted-instruction state for standalone AArch32 PEs.

use super::cpu::Armv7Cpu;
use crate::config::Aarch32Isa;
use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

#[derive(Debug, Default)]
pub(crate) struct EventGroup {
    members: Mutex<Vec<Weak<AtomicBool>>>,
}

impl EventGroup {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<Weak<AtomicBool>>> {
        // The entries have no cross-member invariant. A poisoned lock still
        // contains independent atomic latches that can receive events.
        self.members
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn send(&self) {
        self.lock().retain(|member| {
            if let Some(latch) = member.upgrade() {
                latch.store(true, Ordering::Release);
                true
            } else {
                false
            }
        });
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Events {
    local: bool,
    shared: Option<(Arc<EventGroup>, Arc<AtomicBool>)>,
    waiting: bool,
}

/// The wire view has no host binding. A waiting PE may already have an event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct EventState {
    pending: bool,
    waiting: bool,
}

impl Armv7Cpu {
    pub(crate) fn join_event_group(&mut self, group: &Arc<EventGroup>) {
        let latch = Arc::new(AtomicBool::new(self.events.local));
        group.lock().push(Arc::downgrade(&latch));
        self.events.shared = Some((group.clone(), latch));
    }

    pub(crate) fn event_state(&self) -> EventState {
        EventState {
            pending: self
                .events
                .shared
                .as_ref()
                .map_or(self.events.local, |(_, latch)| {
                    latch.load(Ordering::Acquire)
                }),
            waiting: self.events.waiting,
        }
    }

    /// Apply a wire image to an isolated CPU during decode.
    pub(crate) fn decode_event_state(&mut self, state: EventState) {
        self.events.local = state.pending;
        self.events.waiting = state.waiting;
    }

    pub(crate) fn event_state_is_valid(&self) -> bool {
        !self.events.waiting || self.is_halted
    }

    pub(crate) fn validate_legacy_event_checkpoint(&self, id: u32) -> Result<()> {
        if self.event_state() != EventState::default() {
            return Err(Error::InvalidConfig(format!(
                "AArch32 event state on vCPU {id} requires a complete checkpoint"
            )));
        }
        Ok(())
    }

    /// Retain the live destination's slot without changing its value.
    /// The publication permit installs the decoded value at commit.
    pub(crate) fn bind_checkpoint_events(
        &mut self,
        target: &Self,
    ) -> Option<(Arc<AtomicBool>, bool)> {
        let (_, latch) = target.events.shared.as_ref()?;
        let pending = self.event_state().pending;
        self.events.shared = target.events.shared.clone();
        Some((latch.clone(), pending))
    }

    pub(crate) fn supports_event_register(&self) -> bool {
        self.fp_access_context.is_none()
            && !matches!(
                self.configured_fp_isa,
                Some(Aarch32Isa::V6 | Aarch32Isa::V6T2)
            )
    }

    pub(crate) fn send_event(&mut self, local: bool) {
        match &self.events.shared {
            Some((group, _)) if !local => group.send(),
            Some((_, latch)) => latch.store(true, Ordering::Release),
            None => self.events.local = true,
        }
    }

    pub(crate) fn take_event(&mut self) -> bool {
        match &self.events.shared {
            Some((_, latch)) => latch.swap(false, Ordering::AcqRel),
            None => std::mem::take(&mut self.events.local),
        }
    }

    pub(crate) fn halt(&mut self, waiting_for_event: bool) {
        self.events.waiting = waiting_for_event;
        self.is_halted = true;
    }

    pub(crate) fn wake(&mut self) {
        self.events.waiting = false;
        self.is_halted = false;
    }

    pub(crate) fn poll_wait(&mut self, interrupt_pending: bool, interrupt_unmasked: bool) -> bool {
        if self.is_halted {
            let ready = if self.events.waiting {
                self.take_event() || interrupt_unmasked
            } else {
                interrupt_pending
            };
            if ready {
                self.wake();
            }
        }
        self.is_halted
    }

    /// Public register-only restores lack an event latch and a wait kind.
    pub(crate) fn restore_public_halt(&mut self, halted: bool) {
        self.take_event();
        self.events.waiting = false;
        self.is_halted = halted;
    }
}
