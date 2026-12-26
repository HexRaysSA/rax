//! HVM 80-NB419-3 §§5–6 and A.2.4. The Comet uniprocessor has
//! 32 first-level lines. Posting latches an edge even if delivery is
//! masked. A claim clears pending and global enable together.
use super::{
    Hvm,
    events::{Event, Resume},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Interrupts {
    pending: u32,
    global: u32,
    local: u32,
    pub waiting: bool,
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
}

impl Hvm {
    /// `vmintop` on the controller of this machine. Processors of a cluster
    /// share one, and `Interrupts` is the one of a single processor.
    pub(super) fn interrupt_operation(&mut self, op: u32, line: u32, target: u32) -> u32 {
        match &self.cluster.0 {
            Some(cluster) => cluster.intop(self.vp_id, op, line, target),
            None => self.interrupts.operation(op, line, target),
        }
    }

    fn next_interrupt(&self) -> Option<u32> {
        match &self.cluster.0 {
            Some(cluster) => cluster.next_interrupt(self.vp_id),
            None => self.interrupts.next(),
        }
    }

    fn take_interrupt(&mut self) -> Option<u32> {
        if let Some(cluster) = &self.cluster.0 {
            return cluster.take_interrupt(self.vp_id);
        }
        let line = self.interrupts.next()?;
        self.interrupts.claim(line);
        Some(line)
    }

    pub(super) fn wait_for_interrupt(&mut self, result: &mut u32) -> Resume {
        if let Some(line) = self.next_interrupt() {
            *result = line;
            Resume::Next
        } else {
            self.interrupts.waiting = true;
            Resume::Wait
        }
    }

    /// Latch an external edge in the virtual controller, including when
    /// either the line or processor is masked. Returns false for a stopped
    /// processor or a line outside the configured first-level controller.
    pub fn post_interrupt(&mut self, line: u8) -> bool {
        !self.events.stopped && self.interrupt_operation(9, u32::from(line), 0) == 0
    }

    pub fn interrupt_window(&self) -> u32 {
        if self.events.stopped || !(self.events.ie || self.interrupts.waiting) {
            return 0;
        }
        match &self.cluster.0 {
            Some(cluster) => cluster.eligible_lines(self.vp_id),
            None => self.interrupts.eligible(),
        }
    }

    /// Whether an enabled line is pending. The processor takes it as soon as
    /// its interrupt enable is set.
    pub fn interrupt_ready(&self) -> bool {
        self.next_interrupt().is_some()
    }

    /// The interrupt enable that vmgetie returns.
    pub fn interrupts_enabled(&self) -> bool {
        self.events.ie
    }

    pub fn enable_interrupts(&mut self, enabled: bool) {
        self.events.ie = enabled;
    }

    /// Whether the next poll has an effect. It stays false until the guest
    /// changes the controller, a line is posted or the timer expires. In a
    /// cluster, another processor can do the first two at any time.
    pub fn interrupt_due(&self) -> bool {
        self.interrupts.waiting || (self.events.ie && self.interrupt_ready())
    }

    /// Check once at the packet boundary, before instruction translation.
    /// A waiting processor also wakes with IE clear. In that case the
    /// edge remains pending and the next packet sees its number in R0.
    pub fn poll_interrupt(&mut self, pc: u32, regs: &mut [u32; 32]) -> Option<Resume> {
        if !self.events.ie && !self.interrupts.waiting {
            return None;
        }
        // A posted line wins over future timer deadlines. A masked
        // timer cannot advance time repeatedly while the VP is asleep.
        if self.interrupts.waiting && !self.interrupt_ready() {
            self.idle_until_timer();
        }
        // Another processor of a cluster can take the line until this one has
        // claimed it.
        let line = if self.events.ie {
            self.take_interrupt()
        } else {
            self.next_interrupt()
        };
        let Some(line) = line else {
            return self.interrupts.waiting.then_some(Resume::Wait);
        };
        if self.interrupts.waiting {
            self.interrupts.waiting = false;
            regs[0] = line;
        }
        if !self.events.ie {
            return None;
        }
        Some(self.dispatch(Event::Interrupt(line as u16), pc, regs))
    }
}
