//! Native forms of the transfers between core registers and the system registers
//! of CP15 and of the floating-point unit.
//!
//! The registers are those of the CPU that runs the code, so a region has their
//! offsets and no values. The runtime keeps the transfers with other effects:
//! TLB maintenance, and writes of registers that decide how code executes. It
//! also has the registers whose value depends on others, such as the CPACR.

use std::mem::offset_of;

use crate::aarch32::cpu::Armv7Cpu;
use crate::aarch32::execute::xscale::XscaleState;
use crate::aarch32::memory::tcm::TcmState;
use crate::aarch32::memory::tlb::EndedTranslations;
use crate::aarch32::system::cp15::Cp15State;
use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
use rax_model_arm::common::sysreg::Cp15Encoding;
use rax_model_arm::common::vfp::VfpState;
use rax_model_arm::decoder::{DecodedInsn, Mnemonic};
use rax_smir::abi::aarch32::links::A32Change;
use rax_smir::lower::cross::arm::aarch32::region::op::{Op, SystemValue};
use rax_smir::lower::cross::arm::aarch32::region::{FpSystem, RegionConfig};

/// FPEXC.TFV, which VMSR does not change.
const FPEXC_TFV: u32 = 1 << 26;
/// What FPEXC.VECITR has always.
const FPEXC_VECITR: u32 = 7 << 8;

/// The ARM926EJ-S has registers that the others before ARMv6 lack.
const ARM926_MIDR: u32 = 0x4106_9265;
/// CRn, op1, CRm and op2 of HSTR.
const HSTR: (u8, u8, u8, u8) = (1, 4, 1, 3);

/// The offset of a field of the CP15 registers in the CPU.
macro_rules! cp15 {
    ($field:ident) => {
        offset_of!(Armv7Cpu, cp15) + offset_of!(Cp15State, $field)
    };
    ($field:ident, $index:expr) => {
        cp15!($field) + $index * size_of::<u32>()
    };
}

macro_rules! vfp {
    ($field:ident) => {
        offset_of!(Armv7Cpu, vfp) + offset_of!(VfpState, $field)
    };
}

macro_rules! tcm {
    ($field:ident) => {
        offset_of!(Armv7Cpu, tcm) + offset_of!(TcmState, $field)
    };
}

macro_rules! xscale {
    ($field:ident) => {
        offset_of!(Armv7Cpu, xscale) + offset_of!(XscaleState, $field)
    };
}

/// The native form of a system register transfer that the CPU admits. `next` is
/// the [target](rax_smir::abi::aarch32::region::a32_jump_target) of the next
/// instruction.
pub(super) fn system_transfer(insn: &DecodedInsn, config: &RegionConfig, next: u64) -> Option<Op> {
    let field = |lsb: u32, width: u32| insn.raw >> lsb & ((1 << width) - 1);
    let rt = field(12, 4) as u8;
    let is_read = match insn.mnemonic {
        Mnemonic::MRC | Mnemonic::VMRS => true,
        Mnemonic::MCR | Mnemonic::VMSR => false,
        _ => return None,
    };
    let rd = (rt != 15).then_some(rt);
    match field(8, 4) {
        10 if field(21, 3) == 7 => {
            let system = config.fp.system?;
            let register = field(16, 4);
            if is_read {
                let source = fp_register(register, system)?;
                Some(Op::ReadSystemRegister {
                    rd: Some(rd?),
                    source,
                })
            } else {
                write_fp_register(rd?, register, system)
            }
        }
        15 if config.plain_system_registers => {
            let [crn, op1, crm, op2] =
                [(16, 4), (21, 3), (0, 4), (5, 3)].map(|(lsb, width)| field(lsb, width) as u8);
            let register = Cp15Encoding::new(crn, op1, crm, op2);
            if is_read {
                let source = cp15_value(register, config.profile)?;
                Some(Op::ReadSystemRegister { rd, source })
            } else {
                let next = config.changes_state.then_some(next);
                write_cp15(rd?, register, config.profile, next)
            }
        }
        coprocessor if config.plain_system_registers => {
            if !is_without_effect(coprocessor, config.profile) {
                return None;
            }
            // Such a read does not change the flags either.
            let read = rd.filter(|_| is_read);
            Some(read.map_or(Op::Nop, |rd| Op::ReadSystemRegister {
                rd: Some(rd),
                source: SystemValue::Constant(0),
            }))
        }
        _ => None,
    }
}

/// Whether the CPU has no registers in `coprocessor`, but admits its transfers.
fn is_without_effect(coprocessor: u32, profile: Aarch32CoreProfile) -> bool {
    !profile.is_pre_v6()
        && match coprocessor {
            // The CPUs with registers in 0 and 1 are older.
            0..=9 | 12 | 13 => true,
            14 => !profile.has_jazelle_dbx(),
            _ => false,
        }
}

/// A word of the CPU that a register reads as.
fn word(offset: usize) -> SystemValue {
    SystemValue::Register {
        offset: offset as u32,
        mask: u32::MAX,
        ones: 0,
    }
}

/// What VMRS reads, without the FPSCR.
fn fp_register(register: u32, system: FpSystem) -> Option<SystemValue> {
    Some(match register {
        0 => SystemValue::Constant(system.identity),
        5 => word(vfp!(mvfr2)),
        6 => word(vfp!(mvfr1)),
        7 => word(vfp!(mvfr0)),
        8 => SystemValue::Register {
            offset: vfp!(fpexc) as u32,
            mask: system.enable_bits,
            ones: system.enable_ones,
        },
        _ => return None,
    })
}

fn write_fp_register(rt: u8, register: u32, system: FpSystem) -> Option<Op> {
    match register {
        // FPSID is read-only.
        0 => Some(Op::Nop),
        8 => Some(Op::KeepSystemRegister {
            rt,
            offset: vfp!(fpexc) as u32,
            mask: system.enable_bits & !FPEXC_TFV,
            ones: system.enable_ones,
            kept: system.enable_bits & FPEXC_TFV & !system.enable_ones,
        }),
        _ => None,
    }
}

/// [`FpConfig::system`](rax_smir::lower::cross::arm::aarch32::region::FpConfig)
/// of a CPU whose mode may use these registers.
pub(super) fn fp_system(vfp: &VfpState) -> FpSystem {
    let every_bit = VfpState {
        fpexc: u32::MAX,
        ..vfp.clone()
    };
    let no_bit = VfpState {
        fpexc: 0,
        ..vfp.clone()
    };
    let ones = no_bit.read_fpexc();
    debug_assert_eq!(ones & FPEXC_VECITR, FPEXC_VECITR);
    FpSystem {
        identity: vfp.read_fpsid(),
        enable_bits: every_bit.read_fpexc() & !FPEXC_VECITR,
        enable_ones: ones,
    }
}

/// What MRC of a CP15 register reads.
fn cp15_value(register: Cp15Encoding, profile: Aarch32CoreProfile) -> Option<SystemValue> {
    if profile.is_pre_v6() {
        return cp15_value_before_v6(register, profile);
    }
    let field = (register.crn, register.op1, register.crm, register.op2);
    Some(word(match field {
        (0, 0, 0, 0) => cp15!(midr),
        (0, 0, 0, 1) => cp15!(ctr),
        (0, 0, 0, 2) => cp15!(tcmtr),
        (0, 0, 0, 3) => cp15!(tlbtr),
        (0, 0, 0, 5) => cp15!(mpidr),
        (0, 0, 1, 0) => cp15!(id_pfr0),
        (0, 0, 1, 1) => cp15!(id_pfr1),
        (0, 0, 1, 2) => cp15!(id_dfr0),
        (0, 0, 1, 3) => cp15!(id_afr0),
        (0, 0, 1, op2 @ 4..=7) => cp15!(id_mmfr, usize::from(op2 - 4)),
        (0, 0, 2, op2 @ 0..=4) => cp15!(id_isar, usize::from(op2)),
        (1, 0, 0, 0) => cp15!(sctlr),
        (1, 0, 0, 1) => cp15!(actlr),
        // The low half of the 64 bits.
        (2, 0, 0, 0) => cp15!(ttbr0),
        (2, 0, 0, 1) => cp15!(ttbr1),
        (2, 0, 0, 2) => cp15!(ttbcr),
        (3, 0, 0, 0) => cp15!(dacr),
        (5, 0, 0, 0) => cp15!(dfsr),
        (5, 0, 0, 1) => cp15!(ifsr),
        (5, 0, 1, 0) => cp15!(adfsr),
        (5, 0, 1, 1) => cp15!(aifsr),
        (6, 0, 0, 0) => cp15!(dfar),
        (6, 0, 0, 2) => cp15!(ifar),
        (9, 0, 12, 0) => cp15!(pmcr),
        (9, 0, 12, 1) => cp15!(pmcntenset),
        (9, 0, 13, 0) => cp15!(pmccntr),
        (9, 0, 14, 0) => cp15!(pmuserenr),
        (13, 0, 0, 0) => cp15!(fcseidr),
        (13, 0, 0, 1) => cp15!(contextidr),
        (14, 0, 0, 0) => cp15!(cntfrq),
        (14, 0, 1, 0) => cp15!(cntkctl),
        // A register without a model reads as zero. HSTR is not one of CP15.
        _ if field != HSTR && Cp15State::default().read(register).is_none() => {
            return Some(SystemValue::Constant(0));
        }
        // CPACR, ID_ISAR5 and ID_ISAR6 depend on other registers. The registers
        // of Hyp mode and of the Security Extensions have access rules of their
        // own. Native code has the thread IDs itself.
        _ => return None,
    }))
}

fn cp15_value_before_v6(
    register: Cp15Encoding,
    profile: Aarch32CoreProfile,
) -> Option<SystemValue> {
    if register.op1 != 0 {
        return None;
    }
    Some(word(match (register.crn, register.crm, register.op2) {
        (0, 0, 1) => cp15!(ctr),
        (0, 0, 2) if profile.has_tcm() => cp15!(tcmtr),
        (0, 0, _) => cp15!(midr),
        (1, 0, 0) => cp15!(sctlr),
        (1, 0, 1) if profile.has_xscale_acc0() => xscale!(aux_cr),
        (2, 0, 0) => cp15!(ttbr0),
        (3, 0, 0) => cp15!(dacr),
        (5, 0, 0) => cp15!(dfsr),
        (5, 0, 1) => cp15!(ifsr),
        (6, 0, 0) => cp15!(dfar),
        // The result of a test and clean is a clean cache.
        (7, 10 | 14, 3) => return Some(SystemValue::Constant(1 << 30)),
        (9, 0, 0) if profile.has_tcm() => tcm!(dcache_lockdown),
        (9, 0, 1) if profile.has_tcm() => tcm!(icache_lockdown),
        (13, 0, 0) => {
            return Some(SystemValue::Register {
                offset: cp15!(fcseidr) as u32,
                mask: 0xfe00_0000,
                ones: 0,
            });
        }
        (13, 0, 1) => cp15!(contextidr),
        // TLB lockdown and debug override.
        (10, 0, 0) if profile.midr == ARM926_MIDR => offset_of!(Armv7Cpu, tlb_lockdown),
        (15, 0, 0) if profile.midr == ARM926_MIDR => return Some(SystemValue::Constant(0)),
        (15, 1, 0) if profile.has_xscale_acc0() => xscale!(cpar),
        _ => return None,
    }))
}

/// MCR of a CP15 register. Native code can change the address space only with
/// `next`.
fn write_cp15(
    rt: u8,
    register: Cp15Encoding,
    profile: Aarch32CoreProfile,
    next: Option<u64>,
) -> Option<Op> {
    let is_pre_v6 = profile.is_pre_v6();
    if EndedTranslations::of(register, 0, is_pre_v6) != EndedTranslations::None {
        return None;
    }
    let field = (register.crn, register.op1, register.crm, register.op2);
    let selection = match field {
        (2, 0, 0, 0) => Some((A32Change::TranslationTable, cp15!(ttbr0))),
        (3, 0, 0, 0) => Some((A32Change::DomainAccess, cp15!(dacr))),
        (13, 0, 0, 1) => Some((A32Change::ContextId, cp15!(contextidr))),
        _ => None,
    };
    if let Some((change, offset)) = selection {
        let has_low_bits = !is_pre_v6 || change != A32Change::TranslationTable;
        return Some(Op::SelectTranslation {
            rt,
            change,
            offset: offset as u32,
            mask: if has_low_bits { u32::MAX } else { 0xffff_c000 },
            next: next?,
        });
    }
    let (offset, mask) = match (field, is_pre_v6) {
        ((5, 0, 0, 0), true) => (cp15!(dfsr), 0xff),
        ((5, 0, 0, 1), true) => (cp15!(ifsr), 0xf),
        ((6, 0, 0, 0), true) => (cp15!(dfar), u32::MAX),
        (_, true) => return None,
        ((5, 0, 0, 0), false) => (cp15!(dfsr), u32::MAX),
        ((5, 0, 0, 1), false) => (cp15!(ifsr), u32::MAX),
        ((5, 0, 1, 0), false) => (cp15!(adfsr), u32::MAX),
        ((5, 0, 1, 1), false) => (cp15!(aifsr), u32::MAX),
        ((6, 0, 0, 0), false) => (cp15!(dfar), u32::MAX),
        ((6, 0, 0, 2), false) => (cp15!(ifar), u32::MAX),
        ((9, 0, 12, 0), false) => (cp15!(pmcr), u32::MAX),
        ((9, 0, 13, 0), false) => (cp15!(pmccntr), u32::MAX),
        ((9, 0, 14, 0), false) => (cp15!(pmuserenr), u32::MAX),
        ((14, 0, 0, 0), false) => (cp15!(cntfrq), u32::MAX),
        ((14, 0, 1, 0), false) => (cp15!(cntkctl), u32::MAX),
        ((14, 0, 2, 0), false) => (cp15!(cntp_tval), u32::MAX),
        ((14, 0, 2, 1), false) => (cp15!(cntp_ctl), u32::MAX),
        ((14, 0, 3, 0), false) => (cp15!(cntv_tval), u32::MAX),
        ((14, 0, 3, 1), false) => (cp15!(cntv_ctl), u32::MAX),
        // The identification registers are read-only, and others have no model.
        _ if field != HSTR && !Cp15State::default().write(register, 0) => return Some(Op::Nop),
        // SCTLR, CPACR, TTBR1 and TTBCR decide how code executes. The writes of
        // PMCNTENSET and PMCNTENCLR combine the value with the old one. Cache
        // maintenance and the thread IDs have other operations.
        _ => return None,
    };
    Some(Op::WriteSystemRegister {
        rt,
        offset: offset as u32,
        mask,
    })
}
