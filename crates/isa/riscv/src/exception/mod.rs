//! Trap delivery and entry, interrupts and privileged instructions.

use rax_core::attempt::{Exception, Notice};
use rax_model_riscv::{Priv, Trap, cause};

use crate::cpu::RiscVCpu;

mod interrupts;
mod privileged;

pub(crate) use interrupts::{
    IMPLEMENTED_INTERRUPT_MASK, M_INTERRUPT_MASK, MIP_MEIP, MIP_MSIP, MIP_MTIP, S_INTERRUPT_MASK,
};

const MSTATUS_SIE: u64 = 1 << 1;
const MSTATUS_MIE: u64 = 1 << 3;
const MSTATUS_SPIE: u64 = 1 << 5;
const MSTATUS_SPP: u64 = 1 << 8;
pub(crate) const DELEGATABLE_EXCEPTION_MASK: u64 = (1 << cause::INSTR_MISALIGNED)
    | (1 << cause::INSTR_ACCESS_FAULT)
    | (1 << cause::ILLEGAL_INSTR)
    | (1 << cause::BREAKPOINT)
    | (1 << cause::LOAD_MISALIGNED)
    | (1 << cause::LOAD_ACCESS_FAULT)
    | (1 << cause::STORE_MISALIGNED)
    | (1 << cause::STORE_ACCESS_FAULT)
    | (1 << cause::ECALL_U)
    | (1 << cause::ECALL_S)
    | (1 << cause::INSTR_PAGE_FAULT)
    | (1 << cause::LOAD_PAGE_FAULT)
    | (1 << cause::STORE_PAGE_FAULT);

impl RiscVCpu {
    /// Deliver the `ECALL` left pending by [`RiscVExit::Ecall`](crate::RiscVExit::Ecall).
    pub fn deliver_ecall_trap(&mut self) {
        let trap = Trap {
            cause: match self.priv_ {
                Priv::User => cause::ECALL_U,
                Priv::Supervisor => cause::ECALL_S,
                Priv::Machine => cause::ECALL_M,
            },
            tval: 0,
        };
        self.deliver_trap(trap, self.pc);
    }

    /// Deliver the breakpoint left pending by [`RiscVExit::Ebreak`](crate::RiscVExit::Ebreak).
    pub fn deliver_ebreak_trap(&mut self) {
        let trap = Trap {
            cause: cause::BREAKPOINT,
            tval: self.pc,
        };
        self.deliver_trap(trap, self.pc);
    }

    pub(crate) fn deliver_trap(&mut self, trap: Trap, epc: u64) {
        if self.priv_ != Priv::Machine
            && trap.cause < u64::from(u64::BITS)
            && self.medeleg & DELEGATABLE_EXCEPTION_MASK & (1 << trap.cause) != 0
        {
            self.enter_supervisor_trap(trap, epc);
        } else {
            self.enter_machine_trap(trap, epc);
        }
    }

    /// Tells the log about a trap that is taken now.
    fn log_trap(&mut self, trap: Trap, epc: u64) {
        let interrupt_bit = self.interrupt_cause_bit();
        let is_interrupt = trap.cause & interrupt_bit != 0;
        let has_address = !is_interrupt
            && matches!(
                trap.cause,
                cause::INSTR_MISALIGNED
                    | cause::INSTR_ACCESS_FAULT
                    | cause::LOAD_MISALIGNED
                    | cause::LOAD_ACCESS_FAULT
                    | cause::STORE_MISALIGNED
                    | cause::STORE_ACCESS_FAULT
                    | cause::INSTR_PAGE_FAULT
                    | cause::LOAD_PAGE_FAULT
                    | cause::STORE_PAGE_FAULT
            );
        self.attempts.notice(Notice::Exception(Exception {
            is_interrupt,
            number: trap.cause & !interrupt_bit,
            detail: trap.tval,
            address: has_address.then_some(trap.tval),
            source: epc,
        }));
    }

    fn enter_supervisor_trap(&mut self, trap: Trap, epc: u64) {
        self.log_trap(trap, epc);
        self.sepc = epc;
        self.scause = trap.cause;
        self.stval = trap.tval;
        let sie = self.mstatus & MSTATUS_SIE != 0;
        let supervisor = self.priv_ == Priv::Supervisor;
        self.mstatus = (self.mstatus & !(MSTATUS_SIE | MSTATUS_SPIE | MSTATUS_SPP))
            | (u64::from(sie) * MSTATUS_SPIE)
            | (u64::from(supervisor) * MSTATUS_SPP);
        self.priv_ = Priv::Supervisor;
        self.pc = self.trap_entry_pc(self.stvec, trap.cause);
    }

    pub(crate) fn enter_machine_trap(&mut self, trap: Trap, epc: u64) {
        self.log_trap(trap, epc);
        self.mepc = epc;
        self.mcause = trap.cause;
        self.mtval = trap.tval;
        // mstatus: MPIE <- MIE, MIE <- 0, MPP <- current priv.
        let mie = (self.mstatus >> 3) & 1;
        self.mstatus &= !(1 << 7); // clear MPIE
        self.mstatus |= mie << 7; // MPIE = MIE
        self.mstatus &= !(1 << 3); // MIE = 0
        self.mstatus &= !(0b11 << 11); // clear MPP
        self.mstatus |= (self.priv_ as u64 & 0b11) << 11;
        self.priv_ = Priv::Machine;
        self.pc = self.trap_entry_pc(self.mtvec, trap.cause);
    }

    fn trap_entry_pc(&self, vector: u64, cause: u64) -> u64 {
        let base = vector & !0b11;
        let interrupt_bit = self.interrupt_cause_bit();
        if cause & interrupt_bit != 0 && vector & 0b11 == 1 {
            base.wrapping_add(4 * (cause & !interrupt_bit)) & self.xmask()
        } else {
            base & self.xmask()
        }
    }

    fn interrupt_cause_bit(&self) -> u64 {
        1u64 << (self.xbits() - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_model_riscv::{FlatMemory, RiscVConfig, RiscVExit, Xlen};

    fn cpu(xlen: Xlen) -> RiscVCpu {
        let cfg = RiscVConfig {
            xlen,
            ..RiscVConfig::rv64gc()
        };
        RiscVCpu::new(cfg, Box::new(FlatMemory::new(0, 0x1_0000)))
    }

    #[test]
    fn ecall_exit_can_be_delivered_as_machine_trap() {
        let mut c = cpu(Xlen::Rv64);
        c.set_pc(0x200);
        c.csr_write(0x305, 0x1000).unwrap(); // mtvec

        c.write_memory(0x200, &0x0000_0073u32.to_le_bytes())
            .unwrap();
        assert_eq!(c.step(), RiscVExit::Ecall);
        c.deliver_ecall_trap();

        assert_eq!(c.pc(), 0x1000);
        assert_eq!(c.csr_read(0x341).unwrap(), 0x200); // mepc
        assert_eq!(c.csr_read(0x342).unwrap(), cause::ECALL_M); // mcause
        assert_eq!(c.csr_read(0x343).unwrap(), 0); // mtval
    }

    #[test]
    fn machine_external_interrupt_enters_rv32_vectored_mtvec() {
        let mut c = cpu(Xlen::Rv32);
        c.set_pc(0x200);
        c.csr_write(0x305, 0x1001).unwrap(); // mtvec BASE=0x1000, MODE=vectored
        c.csr_write(0x304, MIP_MEIP).unwrap(); // mie.MEIE
        c.csr_write(0x300, MSTATUS_MIE).unwrap(); // mstatus.MIE

        c.set_interrupt_pending(MIP_MEIP, true);

        assert_eq!(c.step(), RiscVExit::Continue);
        assert_eq!(c.pc(), 0x1000 + 4 * cause::INT_M_EXTERNAL);
        assert_eq!(c.csr_read(0x341).unwrap(), 0x200); // mepc
        assert_eq!(
            c.csr_read(0x342).unwrap(),
            (1u64 << 31) | cause::INT_M_EXTERNAL
        );
        assert_eq!(c.csr_read(0x343).unwrap(), 0); // mtval
        assert_eq!(c.csr_read(0x300).unwrap() & MSTATUS_MIE, 0);
        assert_eq!(c.instret(), 0);

        c.set_interrupt_pending(MIP_MEIP, false);
        assert_eq!(c.csr_read(0x344).unwrap() & MIP_MEIP, 0);
    }
}
