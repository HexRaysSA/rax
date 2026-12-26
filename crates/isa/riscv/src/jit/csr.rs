//! Privileged CSRs that generated code accesses in the hart.

use std::mem::offset_of;

use rax_model_riscv::{Csr, Insn, Op, RiscVConfig, Xlen};
use rax_smir::lower::cross::riscv::region::{
    RiscVCounter, RiscVCsrAccess, RiscVCsrChange, RiscVCsrOperand, RiscVCsrOperation,
    RiscVHartLayout, RiscVHartRegister,
};

use crate::cpu::RiscVCpu;
use crate::exception::S_INTERRUPT_MASK;
use crate::execute::sstatus_mask;

pub(super) const HART_LAYOUT: RiscVHartLayout = RiscVHartLayout {
    mstatus: offset_of!(RiscVCpu, mstatus) as i32,
    mie: offset_of!(RiscVCpu, mie) as i32,
    mip: offset_of!(RiscVCpu, mip) as i32,
    external_seip: offset_of!(RiscVCpu, external_seip) as i32,
    mideleg: offset_of!(RiscVCpu, mideleg) as i32,
    time: offset_of!(RiscVCpu, time) as i32,
    supervisor_interrupts: S_INTERRUPT_MASK,
};

/// How generated code executes `insn`, if it is a CSR instruction that usually
/// needs no runtime.
pub(super) fn access(insn: &Insn, config: &RiscVConfig) -> Option<RiscVCsrAccess> {
    let (operation, immediate) = match insn.op {
        Op::Csrrw => (RiscVCsrOperation::Swap, false),
        Op::Csrrs => (RiscVCsrOperation::Set, false),
        Op::Csrrc => (RiscVCsrOperation::Clear, false),
        Op::Csrrwi => (RiscVCsrOperation::Swap, true),
        Op::Csrrsi => (RiscVCsrOperation::Set, true),
        Op::Csrrci => (RiscVCsrOperation::Clear, true),
        _ => return None,
    };
    let writes = operation == RiscVCsrOperation::Swap || insn.rs1 != 0;
    let change = writes.then_some(RiscVCsrChange {
        operation,
        operand: if immediate {
            RiscVCsrOperand::Immediate(insn.rs1)
        } else {
            RiscVCsrOperand::Register(insn.rs1)
        },
    });
    Some(RiscVCsrAccess {
        register: register(Csr::from_addr(insn.csr)?, writes, config)?,
        change,
        rd: insn.rd,
        privilege: ((insn.csr >> 8) & 0b11) as u8,
    })
}

fn register(csr: Csr, writes: bool, config: &RiscVConfig) -> Option<RiscVHartRegister> {
    let word = config.xlen.mask();
    let address = word & if config.isa.c { !0b1 } else { !0b11 };
    let summary = 1u64 << (config.xlen.bits() - 1);
    let value = |offset: usize, mask: u64| RiscVHartRegister::Value {
        offset: offset as i32,
        mask,
    };
    let counter = |counter: RiscVCounter, shift: u8| RiscVHartRegister::Counter {
        counter,
        shift,
        mask: word,
    };
    let has_high_halves = config.xlen == Xlen::Rv32;
    Some(match csr {
        // Writes of counters are illegal, and so are the high halves on RV64.
        Csr::Cycle if !writes => counter(RiscVCounter::Cycle, 0),
        Csr::Time if !writes => counter(RiscVCounter::Time, 0),
        Csr::Instret if !writes => counter(RiscVCounter::Instret, 0),
        Csr::CycleH if !writes && has_high_halves => counter(RiscVCounter::Cycle, 32),
        Csr::TimeH if !writes && has_high_halves => counter(RiscVCounter::Time, 32),
        Csr::InstretH if !writes && has_high_halves => counter(RiscVCounter::Instret, 32),
        Csr::Sscratch => value(offset_of!(RiscVCpu, sscratch), word),
        Csr::Sepc => value(offset_of!(RiscVCpu, sepc), address),
        Csr::Scause => value(offset_of!(RiscVCpu, scause), word),
        Csr::Stval => value(offset_of!(RiscVCpu, stval), word),
        Csr::Mscratch => value(offset_of!(RiscVCpu, mscratch), word),
        Csr::Mepc => value(offset_of!(RiscVCpu, mepc), address),
        Csr::Mcause => value(offset_of!(RiscVCpu, mcause), word),
        Csr::Mtval => value(offset_of!(RiscVCpu, mtval), word),
        Csr::Mhartid if !writes => value(offset_of!(RiscVCpu, mhartid), word),
        Csr::Sstatus => RiscVHartRegister::Status {
            readable: sstatus_mask(config.xlen),
            writable: sstatus_mask(config.xlen) & !summary,
            summary,
        },
        Csr::Mstatus => RiscVHartRegister::Status {
            readable: word,
            writable: word & !summary,
            summary,
        },
        Csr::Sie => RiscVHartRegister::InterruptEnables { delegated: true },
        Csr::Mie => RiscVHartRegister::InterruptEnables { delegated: false },
        _ => return None,
    })
}
