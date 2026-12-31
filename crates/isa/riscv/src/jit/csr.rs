//! Privileged CSRs that generated code accesses in the hart.

use std::mem::offset_of;

use rax_model_riscv::csr::{MTINST, MTVAL2, SATP};
use rax_model_riscv::{Csr, Insn, Op, RiscVConfig, Xlen};
use rax_smir::lower::cross::riscv::region::{
    RiscVCounter, RiscVCsrAccess, RiscVCsrChange, RiscVCsrOperand, RiscVCsrOperation,
    RiscVHartLayout, RiscVHartRegister, RiscVModeChange, RiscVTrapLayout, RiscVWaitLayout,
};

use crate::cpu::{RiscVCpu, spin_wait};
use crate::exception::{DELEGATABLE_EXCEPTION_MASK, S_INTERRUPT_MASK};
use crate::execute::{misa, sstatus_mask};

pub(super) fn hart_layout(config: &RiscVConfig) -> RiscVHartLayout {
    RiscVHartLayout {
        privilege: offset_of!(RiscVCpu, priv_) as i32,
        mstatus: offset_of!(RiscVCpu, mstatus) as i32,
        mie: offset_of!(RiscVCpu, mie) as i32,
        mip: offset_of!(RiscVCpu, mip) as i32,
        external_seip: offset_of!(RiscVCpu, external_seip) as i32,
        medeleg: offset_of!(RiscVCpu, medeleg) as i32,
        mideleg: offset_of!(RiscVCpu, mideleg) as i32,
        mcounteren: offset_of!(RiscVCpu, mcounteren) as i32,
        scounteren: offset_of!(RiscVCpu, scounteren) as i32,
        satp: offset_of!(RiscVCpu, satp) as i32,
        time: offset_of!(RiscVCpu, time) as i32,
        waits: RiscVWaitLayout {
            last: offset_of!(RiscVCpu, spin_wait.last) as i32,
            hints: offset_of!(RiscVCpu, spin_wait.hints) as i32,
            limit: spin_wait::HINTS,
            loop_length: spin_wait::LOOP_LENGTH as u32,
        },
        supervisor_traps: RiscVTrapLayout {
            vector: offset_of!(RiscVCpu, stvec) as i32,
            pc: offset_of!(RiscVCpu, sepc) as i32,
            cause: offset_of!(RiscVCpu, scause) as i32,
            value: offset_of!(RiscVCpu, stval) as i32,
        },
        machine_traps: RiscVTrapLayout {
            vector: offset_of!(RiscVCpu, mtvec) as i32,
            pc: offset_of!(RiscVCpu, mepc) as i32,
            cause: offset_of!(RiscVCpu, mcause) as i32,
            value: offset_of!(RiscVCpu, mtval) as i32,
        },
        supervisor_interrupts: S_INTERRUPT_MASK,
        return_mask: epc_mask(config),
    }
}

/// Bits that an exception PC can have.
fn epc_mask(config: &RiscVConfig) -> u64 {
    config.xlen.mask() & if config.isa.c { !0b1 } else { !0b11 }
}

/// How generated code changes the mode for `insn`, if it is an environment call
/// or a trap return.
pub(super) fn mode_change(insn: &Insn) -> Option<RiscVModeChange> {
    Some(match insn.op {
        Op::Ecall => RiscVModeChange::Call,
        Op::Sret => RiscVModeChange::SupervisorReturn,
        Op::Mret => RiscVModeChange::MachineReturn,
        _ => return None,
    })
}

/// How generated code executes `insn`, if it is a CSR instruction, a fence or a
/// hint that usually needs no runtime. The hart can use page tables if it
/// `translates`.
pub(super) fn access(
    insn: &Insn,
    config: &RiscVConfig,
    translates: bool,
) -> Option<RiscVCsrAccess> {
    let without_result = |register: RiscVHartRegister, privilege: u8| RiscVCsrAccess {
        register,
        change: None,
        rd: 0,
        privilege,
    };
    let (operation, immediate) = match insn.op {
        // The invalidations between the Svinval fences take effect at once, and
        // no guest address is translated twice.
        Op::SfenceWInval | Op::SfenceInvalIr | Op::HfenceVvma | Op::HinvalVvma => {
            let nothing = RiscVHartRegister::Constant { value: 0 };
            return Some(without_result(nothing, 1));
        }
        // Only TVM distinguishes these from the above.
        Op::HfenceGvma | Op::HinvalGvma => {
            let permission = RiscVHartRegister::VirtualMemoryPermission;
            return Some(without_result(permission, 1));
        }
        // Neither the user mode of the hart nor TVM refuses th.sfence.vmas.
        Op::SfenceVma | Op::SinvalVma | Op::ThSfenceVmas => {
            let fence = RiscVHartRegister::TranslationFence {
                address: insn.rs1,
                asid: insn.rs2,
            };
            let privilege = u8::from(insn.op != Op::ThSfenceVmas);
            return Some(without_result(fence, privilege));
        }
        // The operands of the T-Head instructions name a part of the memory.
        Op::FenceI
        | Op::ThIcacheIall
        | Op::ThIcacheIalls
        | Op::ThIcacheIpa
        | Op::ThIcacheIva
        | Op::ThSyncI
        | Op::ThSyncIS => {
            return Some(without_result(RiscVHartRegister::InstructionFence, 0));
        }
        Op::Pause | Op::WrsNto | Op::WrsSto => {
            return Some(without_result(RiscVHartRegister::WaitHint, 0));
        }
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
        register: match Csr::from_addr(insn.csr) {
            Some(csr) => register(csr, writes, config)?,
            None => unnamed_register(insn.csr, config, translates)?,
        },
        change,
        rd: insn.rd,
        privilege: ((insn.csr >> 8) & 0b11) as u8,
    })
}

/// CSRs that the model does not name.
fn unnamed_register(
    address: u16,
    config: &RiscVConfig,
    translates: bool,
) -> Option<RiscVHartRegister> {
    // Xsoteria stores every CSR that has no other meaning.
    if config.isa.xsoteria {
        return None;
    }
    match address {
        MTINST | MTVAL2 if config.isa.h => Some(RiscVHartRegister::Constant { value: 0 }),
        SATP => Some(RiscVHartRegister::AddressSpace { translates }),
        _ => None,
    }
}

fn register(csr: Csr, writes: bool, config: &RiscVConfig) -> Option<RiscVHartRegister> {
    /// Counter enables have 32 bits. They restrict only modes below the ones
    /// that may write them, so a write never changes what the hart may read.
    const COUNTER_ENABLES: u64 = 0xffff_ffff;
    let word = config.xlen.mask();
    let address = epc_mask(config);
    let summary = 1u64 << (config.xlen.bits() - 1);
    let value = |offset: usize, mask: u64| RiscVHartRegister::Value {
        offset: offset as i32,
        mask,
    };
    let vector = |offset: usize| RiscVHartRegister::TrapVector {
        offset: offset as i32,
        mask: word & !0b10,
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
        Csr::Mvendorid | Csr::Marchid | Csr::Mimpid if !writes => {
            RiscVHartRegister::Constant { value: 0 }
        }
        Csr::Misa => RiscVHartRegister::Constant {
            value: misa(config),
        },
        Csr::Medeleg => value(
            offset_of!(RiscVCpu, medeleg),
            DELEGATABLE_EXCEPTION_MASK & word,
        ),
        Csr::Mideleg => RiscVHartRegister::Delegation {
            mask: S_INTERRUPT_MASK,
        },
        Csr::Mcounteren => RiscVHartRegister::CounterEnables {
            offset: offset_of!(RiscVCpu, mcounteren) as i32,
            mask: COUNTER_ENABLES,
        },
        Csr::Scounteren => RiscVHartRegister::CounterEnables {
            offset: offset_of!(RiscVCpu, scounteren) as i32,
            mask: COUNTER_ENABLES,
        },
        Csr::Stvec => vector(offset_of!(RiscVCpu, stvec)),
        Csr::Mtvec => vector(offset_of!(RiscVCpu, mtvec)),
        Csr::Mip => RiscVHartRegister::PendingInterrupts { delegated: false },
        Csr::Sip => RiscVHartRegister::PendingInterrupts { delegated: true },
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
