//! V69 SYSTEM interrupt controls for the Monitor board.
use super::{EX, Hardware, IAD, IPEND, SSR, SYSCFG, ThreadState, Transfer};
use crate::decode::InterruptOperation;
use rax_state::hexagon::HexagonRegisters;

const IMASK: u8 = 10;
const SCHEDCFG: u8 = 25;
const IE: u32 = 1 << 18;
const GIE: u32 = 1 << 4;

impl Transfer {
    /// An out-of-range thread selector has undefined results. Return
    /// zero on read and preserve IMASK on write, as in the sim DSP.
    pub fn interrupt(&mut self, op: InterruptOperation, regs: &HexagonRegisters) -> Option<u32> {
        use InterruptOperation::*;
        let old = self.system[0];
        let value = self.gpr[0];
        match op {
            Raise | Disable => self.gpr[0] = old | value,
            Cancel | Enable => self.gpr[0] = old & !value,
            Assign => {
                let bit = (value >> 16) & 31;
                for (id, mask) in self.peers.iter_mut().enumerate() {
                    *mask = (*mask & !(1 << bit)) | (((value >> id) & 1) << bit);
                }
            }
            ReadAssignment { src } => {
                let bit = (regs.r[src as usize] >> 16) & 31;
                return Some(
                    self.peers
                        .iter()
                        .enumerate()
                        .fold(0, |result, (id, mask)| result | (((mask >> bit) & 1) << id)),
                );
            }
            ReadMask { thread } => {
                return Some(
                    self.peers
                        .get(regs.r[thread as usize] as usize)
                        .copied()
                        .unwrap_or(0),
                );
            }
            WriteMask { predicate } => {
                if let Some(mask) = self.peers.get_mut(regs.p[predicate as usize] as usize) {
                    *mask = value;
                }
            }
        };
        None
    }
}

impl Hardware {
    /// A CIAD acknowledges only a line whose auto-disable bit was set.
    pub fn update_interrupt(&mut self, auto_disable: bool, value: u32) {
        if auto_disable {
            let cleared = self.get(IAD) & !value;
            self.set(IAD, value);
            if cleared != 0 {
                self.acknowledge(cleared);
            }
        } else {
            self.set(IPEND, value);
        }
    }

    /// Latch an external edge even while masked. Only a reset can
    /// reactivate a stopped thread.
    pub fn post_interrupt(&mut self, line: u8) -> bool {
        let Some(mask) = 1u32.checked_shl(line.into()) else {
            return false;
        };
        if self.thread_state() == ThreadState::Stopped {
            return false;
        }
        self.set(IPEND, self.get(IPEND) | mask);
        true
    }

    pub(super) fn interruptible(&self) -> bool {
        self.get(SSR) & (IE | EX) == IE
    }

    pub fn interrupt_window(&self) -> u32 {
        if self.thread_state() == ThreadState::Stopped
            || self.acquiring()
            || !self.interruptible()
            || self.get(SYSCFG) & GIE == 0
        {
            return 0;
        }
        let lines = !self.get(IAD) & !self.get(IMASK);
        if self.get(SCHEDCFG) & (1 << 8) != 0 {
            self.steer_interrupts(lines)
        } else {
            lines
        }
    }

    /// Whether the next poll delivers an interrupt to a running thread. It
    /// stays false until the guest changes a control, a line is posted or a
    /// timer expires.
    pub fn interrupt_due(&self) -> bool {
        self.get(IPEND) & self.interrupt_window() != 0
    }

    /// The simulator clears the accepted pending bit and sets the matching
    /// auto-disable bit. Other requests stay latched across exception entry.
    pub fn take_interrupt(&mut self, pc: u32) -> Option<u32> {
        let ssr = self.get(SSR);
        let window = self.interrupt_window();
        if self.get(IPEND) & window == 0 {
            self.poll_wait_timer(window);
        }
        let pending = self.get(IPEND);
        let ready = pending & window;
        if ready == 0 {
            return None;
        }
        self.resume_thread();
        let line = ready.trailing_zeros();
        let mask = 1 << line;
        self.set(IPEND, pending & !mask);
        self.set(IAD, self.get(IAD) | mask);
        if let Some(target) = self.redirect_interrupt(line, pc) {
            return Some(target);
        }
        self.set(3, pc);
        self.set(SSR, (ssr & !0xff) | EX | 0xc0 | line);
        Some(self.get(16) + (16 + line) * 4)
    }
}
