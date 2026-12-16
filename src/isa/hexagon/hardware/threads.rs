//! Single-thread Monitor MODECTL and the five solo SYSTEM instructions.
use super::{Event, Hardware, MODECTL, SSR};
use crate::isa::hexagon::decode::ThreadCommand;

const ENABLED: u32 = 1;
const WAITING: u32 = ENABLED | (1 << 16);
const EVB: u8 = 16;

/// Hardware sleep state. A VM yield or a debugger stop does not change it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadState {
    Running,
    Waiting,
    Stopped,
}

impl Hardware {
    pub fn thread_state(&self) -> ThreadState {
        match self.get(MODECTL) {
            0 => ThreadState::Stopped,
            WAITING => ThreadState::Waiting,
            _ => ThreadState::Running,
        }
    }

    pub(crate) fn supports_wait(&self) -> bool {
        self.get(29) as u8 >= 0x62
    }

    pub(crate) fn valid_mode(&self) -> bool {
        match self.get(MODECTL) {
            ENABLED => true,
            WAITING => self.monitor() && self.supports_wait(),
            0 => self.monitor(),
            _ => false,
        }
    }

    pub(crate) fn idle(&self) -> bool {
        self.get(MODECTL) != ENABLED
    }

    /// An explicit RESUME has no effect on a powered-off thread.
    pub fn resume_thread(&mut self) -> bool {
        if self.thread_state() == ThreadState::Waiting {
            self.set(MODECTL, ENABLED);
            true
        } else {
            false
        }
    }

    /// Commit one selected operation at the next packet PC. A new fetch
    /// address also ends the lifetime of the exclusive reservation.
    pub(crate) fn thread_command(&mut self, command: ThreadCommand, pc: u32) -> Option<u32> {
        use ThreadCommand::*;
        match command {
            Start => {
                // All writable status fields and the reset cause are zero.
                self.set(SSR, 0);
                self.set(MODECTL, ENABLED);
                Some(self.get(EVB))
            }
            Stop => {
                self.set(MODECTL, 0);
                None
            }
            Wait => {
                self.set(MODECTL, WAITING);
                None
            }
            Resume => {
                self.resume_thread();
                None
            }
            Nmi if self.thread_state() == ThreadState::Stopped => None,
            Nmi => {
                // Upstream hexswi.c HEX_EVENT_IMPRECISE offsets the saved
                // PC by one word except on WAIT or a double exception.
                let woke = self.resume_thread();
                let elr = if woke || self.exception_active() {
                    pc
                } else {
                    pc.wrapping_add(4)
                };
                Some(self.enter_event(Event::fault(0x43), elr))
            }
        }
    }
}
