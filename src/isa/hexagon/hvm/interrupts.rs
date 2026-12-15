//! HVM 80-NB419-3 §§5–6 and A.2.4. The Comet uniprocessor has
//! 32 first-level lines. Posting latches an edge even if delivery is
//! masked. A claim clears pending and global enable together.
use super::{
    Hvm,
    events::{Event, Resume},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Interrupts {
    pending: u32,
    global: u32,
    local: u32,
    pub(crate) waiting: bool,
}

impl Default for Interrupts {
    fn default() -> Self {
        // Comet's Linux irq_cpu.c unmasks a new line with LOCEN alone.
        // GLOBEN is the end-of-interrupt operation after a claim.
        Self {
            pending: 0,
            global: u32::MAX,
            local: 0,
            waiting: false,
        }
    }
}

impl Interrupts {
    fn eligible(&self) -> u32 {
        self.global & self.local
    }

    fn next(&self) -> Option<u32> {
        let ready = self.pending & self.eligible();
        (ready != 0).then(|| ready.trailing_zeros())
    }

    fn claim(&mut self, line: u32) {
        let keep = !(1 << line);
        self.pending &= keep;
        self.global &= keep;
    }

    pub(super) fn operation(&mut self, op: u32, line: u32, target: u32) -> u32 {
        const FAILED: u32 = u32::MAX;
        match op {
            0 => return 0,
            // GET and PEEK act on the highest-priority enabled pending
            // line. Like VMINTOP itself, they need no processor IE bit.
            6 => {
                let Some(next) = self.next() else {
                    return FAILED;
                };
                self.claim(next);
                return 0;
            }
            7 => return self.next().unwrap_or(FAILED),
            _ => {}
        }
        let Some(bit) = 1u32.checked_shl(line) else {
            return FAILED;
        };
        match op {
            1 => self.global |= bit,
            2 => self.global &= !bit,
            3 => self.local |= bit,
            4 => self.local &= !bit,
            // The initial processor is virtual processor zero. An
            // absent target must not change its local enables.
            5 if target == 0 => self.local |= bit,
            8 => {
                return u32::from(self.pending & bit != 0)
                    | (u32::from(self.local & bit != 0) << 1)
                    | (u32::from(self.global & bit != 0) << 2);
            }
            9 => self.pending |= bit,
            10 => self.pending &= !bit,
            _ => return FAILED,
        }
        0
    }

    pub(super) fn wait(&mut self, result: &mut u32) -> Resume {
        if let Some(line) = self.next() {
            *result = line;
            Resume::Next
        } else {
            self.waiting = true;
            Resume::Wait
        }
    }
}

impl Hvm {
    /// Latch an external edge in the virtual controller, including when
    /// either the line or processor is masked. Returns false for a stopped
    /// processor or a line outside the configured first-level controller.
    pub fn post_interrupt(&mut self, line: u8) -> bool {
        !self.events.stopped && self.interrupts.operation(9, u32::from(line), 0) == 0
    }

    pub(crate) fn interrupt_window(&self) -> u32 {
        if !self.events.stopped && (self.events.ie || self.interrupts.waiting) {
            self.interrupts.eligible()
        } else {
            0
        }
    }

    /// Check once at the packet boundary, before instruction translation.
    /// A waiting processor also wakes with IE clear. In that case the
    /// edge remains pending and the next packet sees its number in R0.
    pub(crate) fn poll_interrupt(&mut self, pc: u32, regs: &mut [u32; 32]) -> Option<Resume> {
        if !self.events.ie && !self.interrupts.waiting {
            return None;
        }
        // A posted line wins over future timer deadlines. A masked
        // timer cannot advance time repeatedly while the VP is asleep.
        if self.interrupts.waiting && self.interrupts.next().is_none() {
            self.idle_until_timer();
        }
        let Some(line) = self.interrupts.next() else {
            return self.interrupts.waiting.then_some(Resume::Wait);
        };
        if self.interrupts.waiting {
            self.interrupts.waiting = false;
            regs[0] = line;
        }
        if !self.events.ie {
            return None;
        }
        self.interrupts.claim(line);
        Some(self.dispatch(Event::Interrupt(line as u16), pc, regs))
    }
}
