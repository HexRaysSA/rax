//! Calls, breakpoints and exception returns within native code.
//!
//! These instructions only write fields of the CPU, PSTATE and SP, and select the
//! TLBs, the linked regions and the environment of pointer authentication that
//! belong to the exception level. A region continues in the region at the target
//! like after any other indirect branch.
//!
//! `SVC` from EL0 to EL1 and `ERET` back are host code. The runtime prepares what
//! both levels use ([`AArch64Cpu::jit_open_levels`]). All others call the runtime,
//! which changes the level for the region, see [`super::exceptions`]. So do these two
//! if
//!
//! - the change is *closed*: the exception goes to another level or to AArch32
//!   state, a debugger or recorder looks at the CPU, or no level has changed for a
//!   while, so that nothing is prepared,
//! - `SPSR_EL1` asks for another level, a branch type, an illegal state or a single
//!   step, or
//! - `ERET` unmasks a pending interrupt.
//!
//! What the tables contain can change at any time. Which tables they are changes
//! with the system registers, and every `MSR` that native code does not execute
//! itself prepares them again.

use std::mem::{offset_of, size_of};

use super::system::{byte_field, load, logic, store, word_field};
use super::*;
use crate::aarch64::system::exceptions::{SyndromeRegister, VECTOR_TABLE_MASK};
use rax_model_arm::aarch64::control::{sctlr, spsr};
use rax_model_arm::aarch64::exception_return::{
    ExceptionReturnMode, classify_exception_return, uses_aarch32,
};
use rax_smir::abi::aarch64::level_tables::A64LevelTables;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ArmCpuField, ArmRuntimeOp, OpKind};
use rax_smir::ir::types::{ArchReg, ArmReg, OpWidth, ShiftOp, SrcOperand, VReg};

const ERET: u32 = 0xd69f_03e0;
const ERETAA: u32 = 0xd69f_0bff;
const ERETAB: u32 = 0xd69f_0fff;

/// Whether `word` is `SVC`, for every immediate.
pub(super) fn is_supervisor_call(word: u32) -> bool {
    word & 0xffe0_001f == 0xd400_0001
}

/// Whether `word` is `SVC`, `HVC`, `SMC` or `BRK`, for every immediate.
pub(super) fn is_call(word: u32) -> bool {
    matches!(
        word & 0xffe0_001f,
        0xd400_0001 | 0xd400_0002 | 0xd400_0003 | 0xd420_0000
    )
}

/// Whether `word` is `BRK`, for every immediate. Its exception saves PSTATE.BTYPE.
pub(super) fn is_breakpoint(word: u32) -> bool {
    word & 0xffe0_001f == 0xd420_0000
}

/// Whether `word` takes an exception or returns from one, which can change the
/// exception level. The branch to its target always leaves the region, which is for
/// one level.
pub(super) fn changes_level(word: u32) -> bool {
    is_call(word) || matches!(word, ERET | ERETAA | ERETAB)
}

/// Offset of the handler of a synchronous exception from a lower exception level
/// in AArch64 state.
const FROM_LOWER: i64 = 0x400;
const CONDITION_FLAGS: u64 = spsr::N | spsr::Z | spsr::C | spsr::V;
const MASKS: u64 = spsr::D | spsr::A | spsr::I | spsr::F;
/// Position of PSTATE.DAIF in SPSR.
const MASKS_SHIFT: u32 = spsr::F.trailing_zeros();
/// PSTATE.DAIF after an exception.
const ALL_MASKED: i64 = 0xf;

/// The fields of PSTATE that have a byte of the CPU each and that EL0 can have,
/// with their bits in SPSR.
const STATE_FIELDS: [(ArmCpuField, u64); 4] = [
    (byte_field!(daif), MASKS),
    (byte_field!(ssbs), spsr::SSBS),
    (byte_field!(dit), spsr::DIT),
    (byte_field!(tco), spsr::TCO),
];
/// What SPSR may contain for a return in native code. Everything else is 0, which
/// includes the mode: EL0 with `SP_EL0`. A CPU without PAN or UAO ignores its bit.
const RETURNED: u64 =
    CONDITION_FLAGS | MASKS | spsr::SSBS | spsr::DIT | spsr::TCO | spsr::PAN | spsr::UAO;

/// The [`STATE_FIELDS`] of `cpu` and those that only some CPUs have. The others are
/// 0 at both levels.
fn state_fields(cpu: &AArch64Cpu) -> impl Iterator<Item = (ArmCpuField, u64)> {
    let pan = cpu.has_pan_ext().then_some((byte_field!(pan), spsr::PAN));
    let uao = cpu.has_uao_ext().then_some((byte_field!(uao), spsr::UAO));
    STATE_FIELDS.into_iter().chain(pan).chain(uao)
}

const SP: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Sp));
const NZCV: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));

/// What native code needs to change between EL0 and EL1.
pub(crate) struct LevelChanges {
    /// What the register file has at EL0 and at EL1, outside of streaming mode and in
    /// it, while `is_closed` is not set.
    tables: [[A64LevelTables; 2]; 2],
    /// Native code has to leave every change to the runtime.
    is_closed: bool,
    /// The level has changed in the current or the last burst.
    is_wanted: bool,
    /// Changes that native code has made.
    count: u64,
    /// Changes that the runtime has made for a region.
    helped: u64,
}

impl Default for LevelChanges {
    fn default() -> Self {
        Self {
            tables: Default::default(),
            is_closed: true,
            is_wanted: false,
            count: 0,
            helped: 0,
        }
    }
}

/// Native code for `SVC` or `ERET`.
pub(super) struct LevelChange {
    /// Computes whether native code has to leave: whether the register is not 0.
    pub(super) guard: (Vec<OpKind>, VReg),
    pub(super) operations: Vec<OpKind>,
    /// The address to continue at.
    pub(super) target: VReg,
}

/// Host code for the instruction `word` of `cpu` at `pc`, or `None` if the runtime
/// always has to execute it. `temporary` names a new virtual register.
pub(super) fn level_change(
    cpu: &AArch64Cpu,
    pc: u64,
    word: u32,
    temporary: impl FnMut() -> VReg,
) -> Option<LevelChange> {
    match cpu.current_el {
        0 if is_supervisor_call(word) => Some(supervisor_call(cpu, pc, word, temporary)),
        1 if word == ERET => Some(exception_return(cpu, temporary)),
        _ => None,
    }
}

fn shift_right(dst: VReg, src: VReg, amount: u32) -> OpKind {
    OpKind::Shr {
        dst,
        src,
        amount: SrcOperand::Imm(amount.into()),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }
}

fn shifted_left(register: VReg, amount: u32) -> SrcOperand {
    SrcOperand::Shifted {
        reg: register,
        shift: ShiftOp::Lsl,
        amount: amount as u8,
    }
}

/// The operations that select the tables of `level` in the mode of `cpu`. They count
/// the change.
fn select_tables(cpu: &AArch64Cpu, level: usize, count: VReg) -> [OpKind; 4] {
    let first = offset_of!(AArch64Cpu, jit.levels.tables);
    let index = 2 * usize::from(cpu.is_streaming()) + level;
    let field = word_field!(jit.levels.count);
    [
        load(count, field),
        OpKind::Add {
            dst: count,
            src1: count,
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        store(count, field),
        OpKind::ArmRuntime(ArmRuntimeOp::SelectLevel {
            offset: (first + index * size_of::<A64LevelTables>()) as u32,
            sets_event: level == 0,
        }),
    ]
}

/// `SVC` at EL0. It has the effects of [`AArch64Cpu::take_exception`].
fn supervisor_call(
    cpu: &AArch64Cpu,
    pc: u64,
    word: u32,
    mut temporary: impl FnMut() -> VReg,
) -> LevelChange {
    let refused = temporary();
    let guard = vec![load(refused, byte_field!(jit.levels.is_closed))];

    let [saved, value] = [temporary(), temporary()];
    let mut operations = vec![
        OpKind::ClearExclusive,
        OpKind::And {
            dst: saved,
            src1: NZCV,
            src2: SrcOperand::Imm(CONDITION_FLAGS as i64),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        },
    ];
    // PSTATE.EL and SP are 0. So are the others while the change is not closed.
    for (field, bits) in state_fields(cpu) {
        let shifted = shifted_left(value, bits.trailing_zeros());
        operations.extend([load(value, field), logic!(Or, saved, saved, shifted)]);
    }
    let syndrome = SyndromeRegister::svc((word >> 5) as u16).value;
    let own_stack = ArmCpuField {
        offset: offset_of!(AArch64Cpu, sp_el) as u32 + 8,
        bytes: 8,
    };
    operations.extend([
        store(saved, word_field!(sysregs.el1.spsr)),
        store(
            VReg::Imm(pc.wrapping_add(4) as i64),
            word_field!(sysregs.el1.elr),
        ),
        store(VReg::Imm(syndrome as i64), word_field!(sysregs.el1.esr)),
        store(SP, word_field!(sp_el)),
        load(SP, own_stack),
        store(VReg::Imm(ALL_MASKED), byte_field!(daif)),
        store(VReg::Imm(1), byte_field!(current_el)),
        store(VReg::Imm(1), byte_field!(sp_sel)),
    ]);
    operations.extend(state_of_handler(cpu, [saved, value]));
    operations.extend(select_tables(cpu, 1, value));
    let target = temporary();
    let table = SrcOperand::Imm(!VECTOR_TABLE_MASK as i64);
    operations.extend([
        load(target, word_field!(sysregs.el1.vbar)),
        logic!(And, target, target, table),
        OpKind::Add {
            dst: target,
            src1: target,
            src2: SrcOperand::Imm(FROM_LOWER),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ]);
    LevelChange {
        guard: (guard, refused),
        operations,
        target,
    }
}

/// Set the fields of PSTATE that an exception to EL1 takes from `SCTLR_EL1`, and
/// those that it sets to a constant, if `cpu` has them.
fn state_of_handler(cpu: &AArch64Cpu, temporaries: [VReg; 2]) -> Vec<OpKind> {
    let [controls, value] = temporaries;
    let features = cpu.config.features;
    let (has_pan, has_ssbs) = (cpu.has_pan_ext(), features.contains(ArmFeatures::SSBS));
    let bit = |control: u64| {
        [
            shift_right(value, controls, control.trailing_zeros()),
            logic!(And, value, value, SrcOperand::Imm(1)),
        ]
    };

    let mut operations = Vec::new();
    if has_pan || has_ssbs {
        operations.push(load(controls, word_field!(sysregs.el1.sctlr)));
    }
    if has_ssbs {
        operations.extend(bit(sctlr::DSSBS));
        operations.push(store(value, byte_field!(ssbs)));
    }
    if has_pan {
        // The field keeps a 1.
        operations.extend(bit(sctlr::SPAN));
        operations.extend([
            logic!(Xor, value, value, SrcOperand::Imm(1)),
            load(controls, byte_field!(pan)),
            logic!(Or, value, value, SrcOperand::Reg(controls)),
            store(value, byte_field!(pan)),
        ]);
    }
    if cpu.has_uao_ext() {
        operations.push(store(VReg::Imm(0), byte_field!(uao)));
    }
    if features.has_mte() {
        operations.push(store(VReg::Imm(1), byte_field!(tco)));
    }
    operations
}

/// `ERET` at EL1 to EL0. It has the effects of [`AArch64Cpu::exception_return`].
fn exception_return(cpu: &AArch64Cpu, mut temporary: impl FnMut() -> VReg) -> LevelChange {
    // A CPU without FEAT_BTI ignores the branch type.
    let ignored = if cpu.config.features.contains(ArmFeatures::BTI) {
        0
    } else {
        spsr::BTYPE_MASK
    };
    let [refused, saved, value] = [temporary(), temporary(), temporary()];
    let guard = vec![
        load(refused, byte_field!(jit.levels.is_closed)),
        load(saved, word_field!(sysregs.el1.spsr)),
        logic!(
            And,
            value,
            saved,
            SrcOperand::Imm(!(RETURNED | ignored) as i64)
        ),
        logic!(Or, refused, refused, SrcOperand::Reg(value)),
        // The interrupts that are pending and that SPSR does not mask.
        shift_right(saved, saved, MASKS_SHIFT),
        load(value, byte_field!(jit.pending_interrupts)),
        logic!(AndNot, value, value, SrcOperand::Reg(saved)),
        logic!(Or, refused, refused, SrcOperand::Reg(value)),
    ];

    let [saved, value] = [temporary(), temporary()];
    let own_stack = ArmCpuField {
        offset: offset_of!(AArch64Cpu, sp_el) as u32 + 8,
        bytes: 8,
    };
    let mut operations = vec![
        OpKind::ClearExclusive,
        load(saved, word_field!(sysregs.el1.spsr)),
        logic!(And, value, saved, SrcOperand::Imm(CONDITION_FLAGS as i64)),
        OpKind::Mov {
            dst: NZCV,
            src: SrcOperand::Reg(value),
            width: OpWidth::W32,
        },
    ];
    for (field, bits) in state_fields(cpu) {
        let shift = bits.trailing_zeros();
        let mask = SrcOperand::Imm((bits >> shift) as i64);
        operations.extend([
            shift_right(value, saved, shift),
            logic!(And, value, value, mask),
            store(value, field),
        ]);
    }
    if cpu.sp_sel {
        operations.extend([store(SP, own_stack), load(SP, word_field!(sp_el))]);
    }
    operations.extend([
        store(VReg::Imm(0), byte_field!(current_el)),
        store(VReg::Imm(0), byte_field!(sp_sel)),
    ]);
    operations.extend(select_tables(cpu, 0, value));
    let target = temporary();
    operations.push(load(target, word_field!(sysregs.el1.elr)));
    LevelChange {
        guard: (guard, refused),
        operations,
        target,
    }
}

impl AArch64Cpu {
    /// Leave every change of the exception level to the runtime.
    pub(super) fn jit_close_levels(&mut self) {
        self.jit.levels.is_closed = true;
    }

    /// Whether native code leaves every change of the exception level to the runtime.
    pub(super) fn jit_levels_are_closed(&self) -> bool {
        self.jit.levels.is_closed
    }

    /// Note a change of the exception level. Native code makes the next ones
    /// itself if [`Self::jit_open_levels`] allows it.
    pub(super) fn jit_want_levels(&mut self) {
        self.jit.levels.is_wanted = true;
    }

    /// Forget that the level has changed, at the end of a burst that has not
    /// `changed` it. The next one then does not prepare for changes. A return to
    /// AArch32 state is always for the runtime, and so is probably the next one.
    pub(super) fn jit_end_levels(&mut self, changed: bool) {
        self.jit.levels.is_wanted = changed && self.aarch32.is_none();
    }

    /// Note a change of the exception level that the runtime makes for a region.
    pub(super) fn jit_help_level_change(&mut self) {
        self.jit.levels.helped += 1;
        self.jit_want_levels();
    }

    /// Changes of the exception level that native code has made.
    #[cfg(test)]
    pub(super) fn jit_native_level_changes(&self) -> u64 {
        self.jit.levels.count
    }

    /// Changes of the exception level in regions, with the help of the runtime or
    /// without it.
    pub(super) fn jit_level_changes(&self) -> u64 {
        self.jit.levels.count + self.jit.levels.helped
    }

    /// Prepare for changes of the exception level in native code, if there were
    /// some lately and the CPU permits it, and for changes of the mode. The tables of
    /// native code are ready for the current level, and `jit.native_fp` has its value
    /// for the next region.
    pub(super) fn jit_open_levels(&mut self) {
        let opens = self.jit.levels.is_wanted && self.changes_levels_natively();
        self.jit.levels.is_closed = !(opens && self.provide_level_tables());
        // That was also for both modes of the current level, unless EL1 uses `SP_EL0`.
        let has_modes = opens && self.sp_sel == (self.current_el == 1);
        if self.config.features.contains(ArmFeatures::SME) && !has_modes {
            self.jit_provide_mode_links(true);
        }
    }

    /// Whether the state of the CPU, apart from the controls of EL2 and EL3, lets
    /// native code change between EL0 and EL1.
    fn changes_levels_natively(&self) -> bool {
        let has_fields = (!self.pan || self.has_pan_ext()) && (!self.uao || self.has_uao_ext());
        let is_ordinary = match self.current_el {
            0 => !self.sp_sel,
            level => level == 1,
        };
        is_ordinary
            && has_fields
            && self.jit.takes_exceptions
            && !self.jit.multi_block_user_mode
            && self.jit.verify_mem_undo.is_none()
            && self.aarch32.is_none()
            && !self.il
            && !self.ss
            && !self.attempts.is_listening()
    }

    /// Set `jit.levels.tables`. Returns `false` if one of the instructions does not
    /// lead from EL0 to EL1 or back, or if only one level uses the TLBs.
    fn provide_level_tables(&mut self) -> bool {
        let before = (self.current_el, self.sp_sel, self.uao, self.pc);
        // The address selects the tag of the regions, see `jit_mode_tag`. If this
        // is not the half of the address space that the level continues in, native
        // code finds no region there.
        let entry = [self.sysregs.el1.elr, self.sysregs.el1.vbar];
        let mut permitted = true;
        for el in [0, 1] {
            if el != before.0 {
                self.pc = entry[usize::from(el)];
            } else {
                self.pc = before.3;
            }
            (self.current_el, self.sp_sel, self.uao) = (el, el == 1, false);
            permitted &= self.leads_to_other_level()
                && self.jit_fast_tlb_allowed() == self.jit.fast_tlb.armed;
            let tables = self.level_tables();
            for (mode, jump_table) in self.jit_provide_mode_links(true).into_iter().enumerate() {
                self.jit.levels.tables[mode][usize::from(el)] = A64LevelTables {
                    jump_table,
                    ..tables
                };
            }
        }
        (self.current_el, self.sp_sel, self.uao, self.pc) = before;
        permitted
    }

    /// Whether `SVC` at EL0 leads to EL1, and `ERET` at EL1 to EL0 if `SPSR_EL1` says
    /// so, both in AArch64 state.
    fn leads_to_other_level(&self) -> bool {
        const TO_EL0: ExceptionReturnMode = ExceptionReturnMode::Aarch64 {
            el: 0,
            sp_elx: false,
        };

        let controls = self.pauth_controls();
        let features = self.sysregs.id_aa64pfr0_el1;
        if self.current_el == 0 {
            controls.local_exception_target() == 1
                && controls.regime_el() == 1
                && uses_aarch32(controls, features, 1) != Some(true)
        } else {
            classify_exception_return(controls, features, spsr::EL0T) == TO_EL0
                && self.check_exception_return_trap(false, false).is_ok()
        }
    }

    /// What native code uses at the current exception level, except the regions, which
    /// depend on the mode.
    fn level_tables(&mut self) -> A64LevelTables {
        let (read_tlb, write_tlb) = self.native_tables(Some(self.current_el));
        let (user_read_tlb, user_write_tlb) = self.native_tables(self.unprivileged_tlb_level());
        A64LevelTables {
            read_tlb,
            write_tlb,
            user_read_tlb,
            user_write_tlb,
            jump_table: 0,
            pauth_environment: self.jit_pauth_environment().unwrap_or(0),
            event_register: self.event_register.as_ptr() as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calls_breakpoints_and_returns_change_the_level() {
        for (word, calls, changes) in [
            (0xd400_0001, true, true),   // svc #0
            (0xd41f_ffe1, true, true),   // svc #0xffff
            (0xd400_0002, true, true),   // hvc #0
            (0xd41f_ffe2, true, true),   // hvc #0xffff
            (0xd400_0003, true, true),   // smc #0
            (0xd420_0000, true, true),   // brk #0
            (0xd43f_ffe0, true, true),   // brk #0xffff
            (0xd69f_03e0, false, true),  // eret
            (0xd69f_0bff, false, true),  // eretaa
            (0xd69f_0fff, false, true),  // eretab
            (0xd400_0000, false, false), // unallocated
            (0xd400_0005, false, false), // unallocated
            (0xd440_0000, false, false), // hlt #0
            (0xd4a0_0001, false, false), // dcps1 #0
            (0xd6bf_03e0, false, false), // drps
            (0xd65f_03c0, false, false), // ret
            (0xd503_207f, false, false), // wfi
        ] {
            assert_eq!(is_call(word), calls, "{word:#010x}");
            assert_eq!(changes_level(word), changes, "{word:#010x}");
            assert_eq!(
                is_supervisor_call(word),
                calls && word & 3 == 1,
                "{word:#010x}"
            );
        }
    }
}
