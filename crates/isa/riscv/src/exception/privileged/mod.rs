//! Environment calls, trap returns, WFI, address-space fences and hypervisor
//! virtual-machine loads and stores.

use rax_core::attempt::Notice;
use rax_model_riscv::{Insn, Op, Priv, RiscVExit, Trap};

use super::{MSTATUS_SIE, MSTATUS_SPIE, MSTATUS_SPP};
use crate::cpu::RiscVCpu;

#[cfg(test)]
mod tests;

const MSTATUS_MPRV: u64 = 1 << 17;
const MSTATUS_TVM: u64 = 1 << 20;
const MSTATUS_TW: u64 = 1 << 21;
const MSTATUS_TSR: u64 = 1 << 22;

impl RiscVCpu {
    pub(crate) fn supervisor_translation_trapped(&self) -> bool {
        self.priv_ == Priv::Supervisor && self.mstatus & MSTATUS_TVM != 0
    }

    /// Execute a privileged instruction at `pc`. The caller has already set
    /// the PC to the next instruction.
    pub(crate) fn exec_privileged(&mut self, insn: &Insn, pc: u64) -> Result<RiscVExit, Trap> {
        let rd = insn.rd;
        let a = self.x(insn.rs1);
        let b = self.x(insn.rs2);
        match insn.op {
            Op::SfenceVma | Op::SinvalVma | Op::HfenceGvma | Op::HinvalGvma => {
                if self.priv_ == Priv::User || self.supervisor_translation_trapped() {
                    return Err(Trap::illegal(insn.raw));
                }
                self.log_fence(insn);
                #[cfg(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                ))]
                self.fence_native_translations(insn);
            }
            Op::SfenceWInval | Op::SfenceInvalIr | Op::HfenceVvma | Op::HinvalVvma => {
                if self.priv_ == Priv::User {
                    return Err(Trap::illegal(insn.raw));
                }
            }
            Op::Ecall => {
                self.pc = pc; // leave PC at the ECALL for the handler/embedder
                return Ok(RiscVExit::Ecall);
            }
            Op::Ebreak => {
                self.pc = pc;
                return Ok(RiscVExit::Ebreak);
            }
            Op::HlvB => self.load(rd, a, 0, 1, true)?,
            Op::HlvBu => self.load(rd, a, 0, 1, false)?,
            Op::HlvH => self.load(rd, a, 0, 2, true)?,
            Op::HlvHu | Op::HlvxHu => self.load(rd, a, 0, 2, false)?,
            Op::HlvW => self.load(rd, a, 0, 4, true)?,
            Op::HlvWu | Op::HlvxWu => self.load(rd, a, 0, 4, false)?,
            Op::HlvD => self.load(rd, a, 0, 8, true)?,
            Op::HsvB => self.store(a, 0, b, 1)?,
            Op::HsvH => self.store(a, 0, b, 2)?,
            Op::HsvW => self.store(a, 0, b, 4)?,
            Op::HsvD => self.store(a, 0, b, 8)?,
            Op::Wfi => {
                // U-mode WFI is optional. Intercept S-mode WFI immediately
                // when TW is set, including with a locally enabled interrupt.
                if self.priv_ == Priv::User
                    || (self.priv_ == Priv::Supervisor && self.mstatus & MSTATUS_TW != 0)
                {
                    return Err(Trap::illegal(insn.raw));
                }
                return Ok(if self.locally_enabled_interrupt_pending() {
                    RiscVExit::Continue
                } else {
                    RiscVExit::Wfi
                });
            }
            Op::Mret => {
                // MRET is an M-mode instruction: any lower privilege raises an
                // illegal-instruction exception (Privileged ISA §3.3.2).
                if self.priv_ != Priv::Machine {
                    return Err(Trap::illegal(insn.raw));
                }
                self.mret();
                self.attempts.notice(Notice::Return);
            }
            Op::Sret => {
                self.sret(insn)?;
                self.attempts.notice(Notice::Return);
            }
            // `uret` and `sfence.vm` decode, but the hart does not implement them.
            _ => return Err(Trap::illegal(insn.raw)),
        }
        Ok(RiscVExit::Continue)
    }

    /// Drop the translations that native code cached and `insn` fences. A fence
    /// with an address covers only the leaf page table entry of that address,
    /// and one with an address space identifier only that address space
    /// (Privileged ISA, "Supervisor Memory-Management Fence Instruction").
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn fence_native_translations(&mut self, insn: &Insn) {
        let is_supervisor_fence = matches!(insn.op, Op::SfenceVma | Op::SinvalVma);
        if is_supervisor_fence && insn.rs1 != 0 {
            self.jit.invalidate_address(self.x(insn.rs1));
        } else if is_supervisor_fence && insn.rs2 != 0 {
            self.jit.invalidate_space(self.x(insn.rs2) as u16);
        } else {
            self.jit.invalidate_translations();
        }
    }

    fn mret(&mut self) {
        // pc <- mepc; MIE <- MPIE; MPIE <- 1; priv <- MPP; MPP <- U.
        self.pc = self.mepc_read_value();
        let mpie = (self.mstatus >> 7) & 1;
        self.mstatus &= !(1 << 3);
        self.mstatus |= mpie << 3;
        self.mstatus |= 1 << 7;
        let mpp = (self.mstatus >> 11) & 0b11;
        self.priv_ = match mpp {
            3 => Priv::Machine,
            1 => Priv::Supervisor,
            _ => Priv::User,
        };
        self.mstatus &= !(0b11 << 11);
        if self.priv_ != Priv::Machine {
            self.mstatus &= !MSTATUS_MPRV;
        }
    }

    fn sret(&mut self, insn: &Insn) -> Result<(), Trap> {
        if self.priv_ < Priv::Supervisor
            || (self.priv_ == Priv::Supervisor && self.mstatus & MSTATUS_TSR != 0)
        {
            return Err(Trap::illegal(insn.raw));
        }

        self.pc = self.sepc_read_value();
        let spie = self.mstatus & MSTATUS_SPIE != 0;
        self.mstatus &= !MSTATUS_SIE;
        self.mstatus |= u64::from(spie) * MSTATUS_SIE;
        self.mstatus |= MSTATUS_SPIE;
        self.priv_ = if self.mstatus & MSTATUS_SPP != 0 {
            Priv::Supervisor
        } else {
            Priv::User
        };
        self.mstatus &= !(MSTATUS_SPP | MSTATUS_MPRV);
        Ok(())
    }
}
