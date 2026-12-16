//! Monitor MODECTL and the five solo SYSTEM instructions.
use super::{Event, Hardware, MODECTL, SSR};
use crate::isa::hexagon::decode::ThreadCommand;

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
        let bit = self.thread_bit();
        let mode = self.get(MODECTL);
        if mode & bit == 0 {
            ThreadState::Stopped
        } else if mode & (bit << 16) != 0 {
            ThreadState::Waiting
        } else {
            ThreadState::Running
        }
    }

    pub(crate) fn supports_wait(&self) -> bool {
        self.get(29) as u8 >= 0x62
    }

    pub(crate) fn valid_mode(&self) -> bool {
        if !self.valid_topology()
            || self.get(MODECTL) & !(self.thread_mask() * 0x10001) != 0
            || self.get(MODECTL) >> 16 & !self.get(MODECTL) != 0
        {
            return false;
        }
        match self.thread_state() {
            ThreadState::Running => true,
            ThreadState::Waiting => self.monitor() && self.supports_wait(),
            ThreadState::Stopped => self.monitor(),
        }
    }

    pub(crate) fn idle(&self) -> bool {
        self.thread_state() != ThreadState::Running
    }

    fn set_thread_state(&mut self, state: ThreadState) {
        let bit = self.thread_bit();
        let clear = self.get(MODECTL) & !(bit | bit << 16);
        let mode = match state {
            ThreadState::Stopped => 0,
            ThreadState::Running => bit,
            ThreadState::Waiting => bit | bit << 16,
        };
        self.set(MODECTL, clear | mode);
    }

    /// An explicit RESUME has no effect on a powered-off thread.
    pub fn resume_thread(&mut self) -> bool {
        if self.thread_state() == ThreadState::Waiting {
            self.set_thread_state(ThreadState::Running);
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
                self.cancel_wait();
                // All writable status fields and the reset cause are zero.
                self.set(SSR, 0);
                self.set_thread_state(ThreadState::Running);
                Some(self.get(EVB))
            }
            Stop => {
                self.set_thread_state(ThreadState::Stopped);
                None
            }
            Wait => {
                self.set_thread_state(ThreadState::Waiting);
                None
            }
            Resume => {
                self.resume_thread();
                None
            }
            Nmi if self.thread_state() == ThreadState::Stopped => None,
            Nmi => {
                self.cancel_wait();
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
