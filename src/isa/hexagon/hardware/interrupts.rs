//! V69 SYSTEM interrupt controls for the single-thread Monitor board.
use super::{EX, Hardware, IAD, IPEND, SSR, SYSCFG, Transfer};
use crate::isa::hexagon::decode::InterruptOperation;
use crate::vm::vcpu::HexagonRegisters;

const IMASK: u8 = 10;
const IE: u32 = 1 << 18;
const GIE: u32 = 1 << 4;

impl Transfer {
    /// An out-of-range thread selector has undefined results. Return
    /// zero on read and preserve IMASK on write, as in the sim DSP.
    pub(crate) fn interrupt(
        &mut self,
        op: InterruptOperation,
        regs: &HexagonRegisters,
    ) -> Option<u32> {
        use InterruptOperation::*;
        let old = self.system[0];
        let value = self.gpr[0];
        self.gpr[0] = match op {
            Raise | Disable => old | value,
            Cancel | Enable => old & !value,
            Assign => {
                let bit = (value >> 16) & 31;
                (old & !(1 << bit)) | ((value & 1) << bit)
            }
            ReadAssignment { src } => {
                let bit = (regs.r[src as usize] >> 16) & 31;
                return Some((old >> bit) & 1);
            }
            ReadMask { thread } => return Some(if regs.r[thread as usize] == 0 { old } else { 0 }),
            WriteMask { predicate } => {
                if regs.p[predicate as usize] == 0 {
                    value
                } else {
                    old
                }
            }
        };
        None
    }
}

impl Hardware {
    /// Only SWI/CSWI and SIAD/CIAD update these read-only S registers.
    pub(crate) fn update_interrupt(&mut self, auto_disable: bool, value: u32) {
        self.set(if auto_disable { IAD } else { IPEND }, value);
    }

    /// The simulator clears the accepted pending bit and sets the matching
    /// auto-disable bit. Other requests stay latched across exception entry.
    pub(crate) fn take_interrupt(&mut self, pc: u32) -> Option<u32> {
        let ssr = self.get(SSR);
        if ssr & (IE | EX) != IE || self.get(SYSCFG) & GIE == 0 {
            return None;
        }
        let pending = self.get(IPEND);
        let ready = pending & !self.get(IAD) & !self.get(IMASK);
        if ready == 0 {
            return None;
        }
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
