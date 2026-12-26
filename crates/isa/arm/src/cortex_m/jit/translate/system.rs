//! Special registers, barriers, and hints.

use rax_smir::ir::Terminator;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{FenceKind, ShiftOp};

use super::super::emit::{
    Emitter, OTHER_SP, SP, SPECIAL, STATUS, W32, W64, imm, shifted, special, src, x,
};
use super::super::exit::{Carry, Result32, ending};
use super::super::kind::Special;
use super::super::plan::{Insn, flag};

const Q: u32 = 1 << 27;
const GE: u32 = 0xF << 16;
const IPSR: u32 = 0x1FF;

impl Emitter<'_> {
    /// The register holding the main or the process stack pointer.
    fn stack_register(&self, process: bool) -> u8 {
        if process == self.mode.process_stack {
            SP
        } else {
            OTHER_SP
        }
    }

    /// MRS. Unprivileged code reads zero from the privileged registers.
    pub(super) fn read_special(&mut self, d: u8, from: Special) {
        let value = self.temp();
        match from {
            Special::Psr { apsr, ipsr } => {
                let mut mask = 0;
                if ipsr {
                    mask |= IPSR;
                }
                if apsr {
                    mask |= Q;
                    if self.features.dsp {
                        mask |= GE;
                    }
                }
                self.and(value, STATUS, imm(mask), W32);
                if apsr {
                    self.flags_to_host(flag::ALL);
                    let flags = self.temp();
                    self.read_flags(flags);
                    self.or(value, value, src(flags), W32);
                }
            }
            Special::Control => self.extract(value, SPECIAL, special::CONTROL, 2, false),
            _ if !self.mode.privileged => self.constant(value, 0),
            Special::Msp => self.mov(value, src(self.stack_register(false))),
            Special::Psp => self.mov(value, src(self.stack_register(true))),
            Special::Primask => self.extract(value, SPECIAL, special::PRIMASK, 1, false),
            Special::Faultmask => self.extract(value, SPECIAL, special::FAULTMASK, 1, false),
            Special::Basepri | Special::BasepriMax => {
                self.extract(value, SPECIAL, special::BASEPRI, 8, false);
            }
            Special::Zero => self.constant(value, 0),
        }
        self.write(d, value);
    }

    pub(super) fn write_apsr(&mut self, n: u8, nzcvq: bool, ge: bool) {
        let value = self.temp();
        if ge {
            self.extract(value, n, 16, 4, false);
            self.insert(STATUS, value, 16, 4);
        }
        if nzcvq {
            self.extract(value, n, 27, 1, false);
            self.insert(STATUS, value, 27, 1);
            self.and(value, n, imm(0xF000_0000), W32);
            self.write_flags(value);
            self.nz = Result32::Host;
            self.carry = Carry::Host;
        }
    }

    /// MSR. Unprivileged code cannot write the privileged registers.
    pub(super) fn write_special(&mut self, n: u8, to: Special) {
        if !self.mode.privileged {
            return;
        }
        match to {
            Special::Msp | Special::Psp => {
                let register = self.stack_register(to == Special::Psp);
                self.and(register, n, imm(!3), W32);
            }
            Special::Primask => self.insert(SPECIAL, n, special::PRIMASK, 1),
            Special::Basepri => self.insert(SPECIAL, n, special::BASEPRI, 8),
            Special::BasepriMax => self.raise_basepri(n),
            Special::Faultmask => {
                let set = self.temp();
                self.extract(set, n, 0, 1, false);
                let refused = self.temp();
                self.extract(refused, SPECIAL, special::NEGATIVE_PRIORITY, 1, false);
                self.and_not(set, set, src(refused), W32);
                self.set_faultmask(set);
            }
            // Handler mode is privileged and cannot select a stack.
            Special::Control => self.insert(SPECIAL, n, special::CONTROL, 1),
            Special::Psr { .. } | Special::Zero => {}
        }
    }

    /// Sets FAULTMASK if `set` is 1. A FAULTMASK that is set stays so: the
    /// execution priority is negative, at which writes are ignored.
    fn set_faultmask(&mut self, set: u8) {
        let faultmask = shifted(set, ShiftOp::Lsl, special::FAULTMASK);
        self.or(SPECIAL, SPECIAL, faultmask, W32);
    }

    /// MSR CONTROL in privileged Thread mode. The run ends if the instruction
    /// selects the other stack or drops the privilege.
    pub(super) fn select_mode(&mut self, insn: &Insn, n: u8) {
        self.insert(SPECIAL, n, special::CONTROL, 2);
        let changed = self.temp();
        self.extract(changed, n, 0, 2, false);
        if self.mode.process_stack {
            self.xor(changed, changed, imm(2), W32);
        }
        self.flags_to_host(flag::ALL);
        let ended = self.exit_block(ending(insn.next));
        let next = self.edge(insn.next);
        self.uncounted += 1;
        self.branch_if((x(changed), false), ended, next);
    }

    /// Writes the low byte of `n` to BASEPRI if it is not zero and lower than
    /// BASEPRI, in which zero masks nothing. With one subtracted from both,
    /// zero becomes the highest 32-bit value and the lower value remains.
    fn raise_basepri(&mut self, n: u8) {
        let new = self.temp();
        let old = self.temp();
        self.extract(new, n, 0, 8, false);
        self.sub(new, new, imm(1), W32);
        self.extract(old, SPECIAL, special::BASEPRI, 8, false);
        self.sub(old, old, imm(1), W32);
        let lower = self.temp();
        self.sub(lower, new, src(old), W64);
        let sign = self.temp();
        self.shift_imm(ShiftOp::Asr, sign, lower, 63, W64);
        self.and(lower, lower, src(sign), W64);
        self.add(old, old, src(lower), W32);
        self.add(old, old, imm(1), W32);
        self.insert(SPECIAL, old, special::BASEPRI, 8);
    }

    /// CPSID (`disable`) and CPSIE, which unprivileged code cannot use.
    pub(super) fn change_masks(&mut self, disable: bool, primask: bool, faultmask: bool) {
        if !self.mode.privileged {
            return;
        }
        let primask = u32::from(primask) << special::PRIMASK;
        if !disable {
            let masks = primask | u32::from(faultmask) << special::FAULTMASK;
            self.and(SPECIAL, SPECIAL, imm(!masks), W32);
            return;
        }
        if faultmask {
            let set = self.temp();
            self.extract(set, SPECIAL, special::NEGATIVE_PRIORITY, 1, false);
            self.xor(set, set, imm(1), W32);
            self.set_faultmask(set);
        }
        if primask != 0 {
            self.or(SPECIAL, SPECIAL, imm(primask), W32);
        }
    }

    pub(super) fn send_event(&mut self) {
        self.or(SPECIAL, SPECIAL, imm(1 << special::EVENT), W32);
    }

    /// The interpreter puts the processor to sleep if there is no event.
    pub(super) fn wait_for_event(&mut self) {
        let event = self.temp();
        self.extract(event, SPECIAL, special::EVENT, 1, false);
        self.replay_unless(event);
        self.and(SPECIAL, SPECIAL, imm(!(1 << special::EVENT)), W32);
    }

    /// DMB, DSB and ISB order the accesses of the processor for others, like the
    /// fence of the interpreter. All effects of earlier instructions are already
    /// complete. The barrier of both hosts that orders stores before later
    /// loads also orders all other accesses; a full fence would make an AArch64
    /// host wait for them.
    pub(super) fn barrier(&mut self) {
        self.op(OpKind::Fence {
            kind: FenceKind::StoreLoad,
        });
    }

    /// Leaves the region after `insn`, so that the caller can take an
    /// exception it unmasked.
    pub(super) fn leave_after(&mut self, insn: &Insn) {
        self.uncounted += 1;
        self.flags_to_host(flag::ALL);
        let target = self.exit_block(ending(insn.next));
        self.end(Terminator::Branch { target });
    }
}
