//! System instructions that native code executes itself.
//!
//! Registers that a program can observe only through `MRS` and `MSR`, or that
//! only name what an exception does next, are plain fields of the CPU. Native
//! code loads and stores them. A write that changes translation, permissions,
//! interrupts or the time goes through the CPU, as does a read that depends on
//! the time or on a device; see `helper`.

use std::mem::offset_of;

use super::tags::{tagged_block_store, untagged_block_store};
use super::words::is_synchronization_barrier;
use super::*;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ARM_ZERO_BLOCK_BYTES, ArmCpuField, ArmHostAccess, ArmRuntimeOp, OpKind};
use rax_smir::ir::types::{Address, ArchReg, ArmReg, FenceKind, OpWidth, SrcOperand, VReg};

/// `LDRB WZR, [X0]`, without its base register.
const PROBE_BYTE: u32 = 0x3940_001f;
/// `DC ZVA, X0`.
const ZERO_BLOCK: u32 = 0xd50b_7420;

/// The 8-byte field `$field` of the CPU.
macro_rules! word_field {
    ($($field:tt)+) => {
        ArmCpuField {
            offset: offset_of!(AArch64Cpu, $($field)+) as u32,
            bytes: 8,
        }
    };
}

/// The 1-byte field `$field` of the CPU.
macro_rules! byte_field {
    ($($field:tt)+) => {
        ArmCpuField {
            offset: offset_of!(AArch64Cpu, $($field)+) as u32,
            bytes: 1,
        }
    };
}
pub(super) use {byte_field, word_field};

/// A register that is one field of the CPU.
struct FieldRegister {
    field: ArmCpuField,
    /// Position of the field in the register.
    shift: u8,
    /// Whether `MSR` only changes the field.
    writable: bool,
}

impl FieldRegister {
    const fn new(field: ArmCpuField) -> Self {
        Self {
            field,
            shift: 0,
            writable: true,
        }
    }

    const fn read_only(field: ArmCpuField) -> Self {
        Self {
            writable: false,
            ..Self::new(field)
        }
    }

    const fn bit(field: ArmCpuField, shift: u8) -> Self {
        Self {
            shift,
            ..Self::read_only(field)
        }
    }
}

/// The register that `encoding` names, if it is one field. `own_sp` tells whether
/// the current SP is not `SP_EL0`.
fn field_register(encoding: Aarch64SysRegEncoding, own_sp: bool) -> Option<FieldRegister> {
    let key = (
        encoding.op0,
        encoding.op1,
        encoding.crn,
        encoding.crm,
        encoding.op2,
    );
    let read_only = FieldRegister::read_only;
    Some(match key {
        // Identification.
        (3, 0, 0, 0, 0) => read_only(word_field!(sysregs.midr_el1)),
        (3, 0, 0, 0, 5) => read_only(word_field!(sysregs.mpidr_el1)),
        (3, 0, 0, 0, 6) => read_only(word_field!(sysregs.revidr_el1)),
        (3, 0, 0, 4, 0) => read_only(word_field!(sysregs.id_aa64pfr0_el1)),
        (3, 0, 0, 4, 1) => read_only(word_field!(sysregs.id_aa64pfr1_el1)),
        (3, 0, 0, 5, 0) => read_only(word_field!(sysregs.id_aa64dfr0_el1)),
        (3, 0, 0, 5, 1) => read_only(word_field!(sysregs.id_aa64dfr1_el1)),
        (3, 0, 0, 6, 0) => read_only(word_field!(sysregs.id_aa64isar0_el1)),
        (3, 0, 0, 6, 1) => read_only(word_field!(sysregs.id_aa64isar1_el1)),
        (3, 0, 0, 6, 2) => read_only(word_field!(sysregs.id_aa64isar2_el1)),
        (3, 0, 0, 7, 0) => read_only(word_field!(sysregs.id_aa64mmfr0_el1)),
        (3, 0, 0, 7, 1) => read_only(word_field!(sysregs.id_aa64mmfr1_el1)),
        (3, 0, 0, 7, 2) => read_only(word_field!(sysregs.id_aa64mmfr2_el1)),
        (3, 1, 0, 0, 1) => read_only(word_field!(sysregs.clidr_el1)),
        (3, 3, 0, 0, 1) => read_only(word_field!(sysregs.ctr_el0)),
        (3, 3, 0, 0, 7) => read_only(word_field!(sysregs.dczid_el0)),
        (3, 3, 14, 0, 0) => read_only(word_field!(sysregs.cntfrq_el0)),
        // Translation and access controls.
        (3, 0, 1, 0, 0) => read_only(word_field!(sysregs.el1.sctlr)),
        (3, 0, 1, 0, 2) => read_only(word_field!(sysregs.el1.cpacr)),
        (3, 0, 2, 0, 0) => read_only(word_field!(sysregs.el1.ttbr0)),
        (3, 0, 2, 0, 1) => read_only(word_field!(sysregs.el1.ttbr1)),
        (3, 0, 2, 0, 2) => read_only(word_field!(sysregs.el1.tcr)),
        (3, 0, 10, 2, 0) => read_only(word_field!(sysregs.el1.mair)),
        (3, 4, 1, 1, 0) => read_only(word_field!(sysregs.hcr_el2)),
        // Exception state, which only exceptions and `ERET` use.
        (3, 0, 4, 0, 0) => FieldRegister::new(word_field!(sysregs.el1.spsr)),
        (3, 0, 4, 0, 1) => FieldRegister::new(word_field!(sysregs.el1.elr)),
        (3, 0, 5, 2, 0) => FieldRegister::new(word_field!(sysregs.el1.esr)),
        (3, 0, 6, 0, 0) => FieldRegister::new(word_field!(sysregs.el1.far)),
        (3, 0, 12, 0, 0) => FieldRegister::new(word_field!(sysregs.el1.vbar)),
        (3, 4, 4, 0, 0) => FieldRegister::new(word_field!(sysregs.el2.spsr)),
        (3, 4, 4, 0, 1) => FieldRegister::new(word_field!(sysregs.el2.elr)),
        (3, 4, 5, 2, 0) => FieldRegister::new(word_field!(sysregs.el2.esr)),
        (3, 4, 6, 0, 0) => FieldRegister::new(word_field!(sysregs.el2.far)),
        (3, 4, 12, 0, 0) => FieldRegister::new(word_field!(sysregs.el2.vbar)),
        // Software thread registers.
        (3, 3, 13, 0, 2) => FieldRegister::new(word_field!(sysregs.tpidr_el0)),
        (3, 3, 13, 0, 3) => FieldRegister::new(word_field!(sysregs.tpidrro_el0)),
        (3, 0, 13, 0, 4) => FieldRegister::new(word_field!(sysregs.el1.tpidr)),
        // SP_EL0 while it is not the SP of native code.
        (3, 0, 4, 1, 0) if own_sp => FieldRegister::new(word_field!(sp_el)),
        // PSTATE.
        (3, 3, 4, 2, 1) => FieldRegister::bit(byte_field!(daif), 6),
        (3, 3, 4, 2, 5) => FieldRegister::bit(byte_field!(dit), 24),
        (3, 3, 4, 2, 6) => FieldRegister::bit(byte_field!(ssbs), 12),
        (3, 3, 4, 2, 7) => FieldRegister::bit(byte_field!(tco), 25),
        _ => return None,
    })
}

/// PSTATE.BTYPE.
pub(super) fn branch_type_field() -> ArmCpuField {
    byte_field!(btype)
}

/// Condition flags of AArch32 in FPSR. An AArch64 host without AArch32 does not
/// implement them, so the CPU keeps them while native code runs there.
const AARCH32_FLAGS: u32 = 0xf000_0000;

/// Bits of FPSR that native code keeps in the register file.
pub(super) const NATIVE_FPSR: u32 = if cfg!(target_arch = "aarch64") {
    !AARCH32_FLAGS
} else {
    u32::MAX
};

/// The byte of FPSR with [`AARCH32_FLAGS`] in its upper half.
pub(super) fn aarch32_flags_field() -> ArmCpuField {
    ArmCpuField {
        offset: offset_of!(AArch64Cpu, fpsr) as u32 + 3,
        bytes: 1,
    }
}

/// The operations that follow the access `raw` of the FPSR of the host, if it
/// lacks bits that the CPU keeps. `temporary` names a new virtual register.
pub(super) fn aarch32_flag_operations(raw: u32, temporary: impl FnOnce() -> VReg) -> Vec<OpKind> {
    const READ: u32 = 0xd53b_4420; // MRS X0, FPSR
    const WRITE: u32 = 0xd51b_4420; // MSR FPSR, X0
    const SHIFT: SrcOperand = SrcOperand::Imm(24);

    let register = general(raw);
    if NATIVE_FPSR == u32::MAX {
        return Vec::new();
    }
    let width = OpWidth::W64;
    let flags = FlagUpdate::None;
    match (raw & !31, register) {
        (READ, VReg::Arch(_)) => {
            let kept = temporary();
            vec![
                load(kept, aarch32_flags_field()),
                OpKind::And {
                    dst: kept,
                    src1: kept,
                    src2: SrcOperand::Imm(i64::from(AARCH32_FLAGS >> 24)),
                    width,
                    flags,
                },
                OpKind::Shl {
                    dst: kept,
                    src: kept,
                    amount: SHIFT,
                    width,
                    flags,
                },
                OpKind::Or {
                    dst: register,
                    src1: register,
                    src2: SrcOperand::Reg(kept),
                    width,
                    flags,
                },
            ]
        }
        (WRITE, VReg::Arch(_)) => {
            let kept = temporary();
            vec![
                OpKind::Shr {
                    dst: kept,
                    src: register,
                    amount: SHIFT,
                    width,
                    flags,
                },
                store(kept, aarch32_flags_field()),
            ]
        }
        (WRITE, zero) => vec![store(zero, aarch32_flags_field())],
        _ => Vec::new(),
    }
}

fn fence(kind: FenceKind) -> OpKind {
    OpKind::Fence { kind }
}

pub(super) fn load(dst: VReg, field: ArmCpuField) -> OpKind {
    OpKind::ArmRuntime(ArmRuntimeOp::Load { dst, field })
}

pub(super) fn store(src: VReg, field: ArmCpuField) -> OpKind {
    OpKind::ArmRuntime(ArmRuntimeOp::Store { src, field })
}

fn general(number: u32) -> VReg {
    match number & 31 {
        31 => VReg::Imm(0),
        number => VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))),
    }
}

/// Native code on x86-64 clears a block of this size.
#[cfg(target_arch = "x86_64")]
fn host_zero_block_bytes() -> u32 {
    ARM_ZERO_BLOCK_BYTES
}

/// `DC ZVA` clears this many bytes on the host, or 0 if it is not available.
#[cfg(target_arch = "aarch64")]
fn host_zero_block_bytes() -> u32 {
    let dczid: u64;
    // SAFETY: DCZID_EL0 is readable at EL0, and reading it has no effect.
    unsafe {
        std::arch::asm!(
            "mrs {}, dczid_el0",
            out(reg) dczid,
            options(nomem, nostack, preserves_flags)
        );
    }
    let prohibited = dczid & (1 << 4) != 0;
    if prohibited { 0 } else { 4 << (dczid & 15) }
}

/// `MSR DAIF, XZR`.
const WRITE_MASKS: u32 = 0xd51b_423f;
/// `MSR DAIFClr, #0`.
const CLEAR_MASKS: u32 = 0xd503_40ff;
/// Position of PSTATE.DAIF in the register that `MRS` and `MSR` use.
const MASKS_SHIFT: i64 = 6;

/// `dst = src op operand` for a logical operation with 64 bits.
macro_rules! logic {
    ($operation:ident, $dst:expr, $src:expr, $operand:expr) => {
        OpKind::$operation {
            dst: $dst,
            src1: $src,
            src2: $operand,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    };
}
pub(super) use logic;

/// `dst = src >> 6`, which moves the masks from a register to their position in
/// the CPU.
fn masks_of(dst: VReg, src: VReg) -> OpKind {
    OpKind::Shr {
        dst,
        src,
        amount: SrcOperand::Imm(MASKS_SHIFT),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }
}

/// The condition under which the CPU has to execute the instruction `raw`,
/// although [`system_operations`] has native code for it: it unmasks a pending
/// interrupt. Not zero in the result means that it does. The burst ends at the
/// next deadline of a timer, and every device access of native code looks for
/// interrupts, so none becomes pending without the CPU.
pub(super) fn unmasked_interrupts(
    raw: u32,
    mut temporary: impl FnMut() -> VReg,
) -> Option<(Vec<OpKind>, VReg)> {
    let register = general(raw);
    let writes = raw & !31 == WRITE_MASKS & !31;
    let clears = raw & !(15 << 8) == CLEAR_MASKS;
    if !writes && !clears {
        return None;
    }
    let pending = temporary();
    let mut operations = vec![load(pending, byte_field!(jit.pending_interrupts))];
    if clears {
        let cleared = SrcOperand::Imm(i64::from(raw >> 8 & 15));
        operations.push(logic!(And, pending, pending, cleared));
    } else if let VReg::Arch(_) = register {
        let masks = temporary();
        operations.push(masks_of(masks, register));
        operations.push(logic!(AndNot, pending, pending, SrcOperand::Reg(masks)));
    }
    Some((operations, pending))
}

/// The operations of the system instruction `raw`, or `None` if native code has
/// to call the CPU for it. They are precise: no register or field changes before
/// an access that can fault. `temporary` names a new virtual register.
pub(super) fn system_operations(
    cpu: &AArch64Cpu,
    raw: u32,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    let field = |low: u32, bits: u32| raw >> low & ((1 << bits) - 1);
    let (op1, crn, crm, op2, rt) = (
        field(16, 3),
        field(12, 4),
        field(8, 4),
        field(5, 3),
        field(0, 5),
    );
    let privileged = cpu.current_el != 0;
    match raw >> 19 & 7 {
        // Barriers and writes of PSTATE fields.
        0b000 => match (op1, crn, op2) {
            _ if rt != 31 => None,
            (3, 3, 6) => Some(vec![fence(FenceKind::ISync)]),
            (3, 3, 7) if crm == 0 => Some(vec![fence(FenceKind::DSync)]),
            // DSB with the nXS qualifier.
            (3, 3, 1) if crm & 3 == 2 => Some(vec![fence(FenceKind::DSync)]),
            (3, 4, 1) => Some(vec![store(
                VReg::Imm(i64::from(crm & 1)),
                byte_field!(ssbs),
            )]),
            (3, 4, 2) => Some(vec![store(VReg::Imm(i64::from(crm & 1)), byte_field!(dit))]),
            (3, 4, 4) => Some(vec![store(VReg::Imm(i64::from(crm & 1)), byte_field!(tco))]),
            // PAN has no effect on the accesses of this CPU.
            (0, 4, 4) if privileged && cpu.has_pan_ext() => {
                Some(vec![store(VReg::Imm(i64::from(crm & 1)), byte_field!(pan))])
            }
            // DAIFSet and DAIFClr.
            (3, 4, 6 | 7) if privileged => {
                let masks = temporary();
                let named = SrcOperand::Imm(i64::from(crm));
                let kept = SrcOperand::Imm(i64::from(!crm & 15));
                Some(vec![
                    load(masks, byte_field!(daif)),
                    if op2 == 6 {
                        logic!(Or, masks, masks, named)
                    } else {
                        logic!(And, masks, masks, kept)
                    },
                    store(masks, byte_field!(daif)),
                ])
            }
            // The CPU ignores the writes of unallocated fields.
            (_, 4, _) if privileged && !matches!((op1, op2), (0, 0..=5)) => Some(vec![OpKind::Nop]),
            _ => None,
        },
        // SYS.
        0b001 => {
            let has_tags = cpu.memory.has_allocation_tags();
            match (op1, crn, crm, op2) {
                // DC ZVA. Its access needs the address of the block to compare tags.
                (3, 7, 4, 1) if has_tags && rt != 31 => {
                    let block = temporary();
                    let align = OpKind::And {
                        dst: block,
                        src1: general(rt),
                        src2: SrcOperand::Imm64(-i64::from(ARM_ZERO_BLOCK_BYTES)),
                        width: OpWidth::W64,
                        flags: FlagUpdate::None,
                    };
                    let kinds = zero_block(cpu, Address::Direct(block))?;
                    return Some([align].into_iter().chain(kinds).collect());
                }
                (3, 7, 4, 1) => return zero_block(cpu, address_in(rt)),
                // DC GVA and DC GZVA, which store a block of tags.
                (3, 7, 4, 3 | 4) if has_tags && rt != 31 => {
                    return has_usual_blocks(cpu)
                        .then(|| tagged_block_store(raw, general(rt), op2 == 4, temporary));
                }
                (3, 7, 4, 4) if !has_tags => return zero_block(cpu, address_in(rt)),
                (3, 7, 4, 3) if !has_tags && rt != 31 => {
                    return Some(untagged_block_store(raw, general(rt), temporary));
                }
                _ => {}
            }
            // Cleaning to a point by address, which reads a byte to find out whether
            // the address is accessible.
            let by_address = op1 == 3
                && crn == 7
                && matches!(crm, 10 | 12 | 13 | 14)
                && matches!(op2, 1 | 3 | 5);
            if by_address {
                return Some(vec![host_access(PROBE_BYTE, address_in(rt))]);
            }
            // TLBI, the instruction caches, blocks of tags and AT, which translates.
            let needs_cpu = crn == 8
                || crn == 7
                    && (matches!(crm, 1 | 5)
                        || (op1, crm) == (3, 4)
                        || (op1, crm) == (0, 8) && op2 < 4);
            // The CPU ignores all others, such as those for the data cache.
            (privileged && !needs_cpu).then(|| vec![OpKind::Nop])
        }
        // SYSL, which returns 0 for every operation.
        0b101 if privileged => Some(vec![match general(rt) {
            VReg::Imm(_) => OpKind::Nop,
            register => OpKind::Mov {
                dst: register,
                src: SrcOperand::Imm(0),
                width: OpWidth::W64,
            },
        }]),
        // MSR.
        0b010 | 0b011 if privileged && raw & !31 == WRITE_MASKS & !31 => {
            let masks = temporary();
            Some(match general(rt) {
                VReg::Imm(_) => vec![store(VReg::Imm(0), byte_field!(daif))],
                register => vec![
                    masks_of(masks, register),
                    logic!(And, masks, masks, SrcOperand::Imm(15)),
                    store(masks, byte_field!(daif)),
                ],
            })
        }
        0b010 | 0b011 => {
            let encoding = system_register(raw);
            let register = field_register(encoding, own_sp(cpu))?;
            let allowed = privileged || AArch64Cpu::sysreg_write_allowed_at_el0(encoding);
            (allowed && register.writable).then(|| vec![store(general(rt), register.field)])
        }
        // MRS.
        0b110 | 0b111 => {
            let encoding = system_register(raw);
            if !privileged && !AArch64Cpu::sysreg_read_allowed_at_el0(encoding) {
                return None;
            }
            // These are part of the mode that the region was compiled for.
            let constant = match encoding.encode() {
                code if code == CURRENT_EL.encode() => Some(i64::from(cpu.current_el) << 2),
                code if code == SP_SEL.encode() => Some(i64::from(cpu.sp_sel)),
                _ => None,
            };
            let destination = match general(rt) {
                VReg::Imm(_) => temporary(),
                register => register,
            };
            if let Some(value) = constant {
                return Some(vec![OpKind::Mov {
                    dst: destination,
                    src: SrcOperand::Imm(value),
                    width: OpWidth::W64,
                }]);
            }
            let register = field_register(encoding, own_sp(cpu))?;
            let mut operations = vec![load(destination, register.field)];
            if register.shift != 0 {
                operations.push(OpKind::Shl {
                    dst: destination,
                    src: destination,
                    amount: SrcOperand::Imm(i64::from(register.shift)),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
            }
            Some(operations)
        }
        _ => None,
    }
}

/// Whether `word` is `SYS`, `SYSL`, `MSR` or `MRS` and uses no register of floating
/// point. The CPU executes it with the general-purpose registers alone.
pub(super) fn is_system_function(word: u32) -> bool {
    const FPCR_OR_FPSR: u32 = 0xd51b_4400;

    word & 0xffc0_0000 == 0xd500_0000 && word >> 19 & 3 != 0 && word & 0xffdf_ffc0 != FPCR_OR_FPSR
}

/// Whether `word` sends an event or waits for one.
#[cfg(test)]
pub(super) fn is_event_hint(word: u32) -> bool {
    matches!(word, SEV | SEVL | WFE)
}

pub(super) const WFE: u32 = 0xd503_205f;
const SEV: u32 = 0xd503_209f;
const SEVL: u32 = 0xd503_20bf;

impl AArch64Cpu {
    /// Execute `word` if it sends an event or finds one. Returns `false` if the
    /// CPU has to execute it, which is so for `WFE` without an event.
    pub(super) fn execute_event_hint(&mut self, word: u32) -> bool {
        match word {
            // As in the interpreter, the other CPUs come first.
            SEV if self.memory.send_event().is_ok() => self.set_event(),
            SEVL => self.set_event(),
            WFE if self.take_event() => {}
            _ => return false,
        }
        self.jit.lose_host_monitor();
        if self.jit.verify_mem_undo.is_some() {
            self.jit.verify_fallback_dirty = true;
        }
        self.jit_count(|stats| stats.count_helped(word));
        true
    }

    /// Execute `word` if it is a `DSB` of a CPU in a cluster that has no `TLBI` or
    /// `IC` to complete. It is then the fence of a CPU without peers.
    pub(super) fn execute_plain_barrier(&mut self, word: u32) -> bool {
        if !is_synchronization_barrier(word) || self.jit.broadcasts_pending {
            return false;
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.jit.lose_host_monitor();
        self.jit_count(|stats| stats.count_helped(word));
        true
    }
}

const CURRENT_EL: Aarch64SysRegEncoding = Aarch64SysRegEncoding::new(3, 0, 4, 2, 2);
const SP_SEL: Aarch64SysRegEncoding = Aarch64SysRegEncoding::new(3, 0, 4, 2, 0);

/// The register that `MRS` or `MSR` names.
fn system_register(raw: u32) -> Aarch64SysRegEncoding {
    Aarch64SysRegEncoding::new(
        (raw >> 19 & 1) as u8 + 2,
        (raw >> 16 & 7) as u8,
        (raw >> 12 & 15) as u8,
        (raw >> 8 & 15) as u8,
        (raw >> 5 & 7) as u8,
    )
}

/// Whether the SP of native code is that of the exception level.
fn own_sp(cpu: &AArch64Cpu) -> bool {
    cpu.current_el != 0 && cpu.sp_sel
}

/// Whether `DC ZVA` of the CPU clears [`ARM_ZERO_BLOCK_BYTES`] bytes.
pub(super) fn has_usual_blocks(cpu: &AArch64Cpu) -> bool {
    4 << (cpu.sysregs.dczid_el0 & 15) == ARM_ZERO_BLOCK_BYTES
}

/// `DC ZVA` for the block that contains `address`, if it has the same size on the
/// host.
pub(super) fn zero_block(cpu: &AArch64Cpu, address: Address) -> Option<Vec<OpKind>> {
    let same = has_usual_blocks(cpu) && host_zero_block_bytes() == ARM_ZERO_BLOCK_BYTES;
    same.then(|| vec![host_access(ZERO_BLOCK, address)])
}

/// The address in register `rt`.
fn address_in(rt: u32) -> Address {
    match general(rt) {
        VReg::Imm(address) => Address::Absolute(address as u64),
        register => Address::Direct(register),
    }
}

fn host_access(host: u32, address: Address) -> OpKind {
    OpKind::ArmHostAccess(ArmHostAccess {
        host,
        address,
        writeback: None,
        unprivileged: false,
    })
}
