//! Host floating-point environment: the guest's rounding mode and the sticky
//! flags.
//!
//! The host collects the flags of the guest from the first region with
//! floating-point operations until native code returns to the runtime, because
//! changing its sticky flags takes longer than several operations. They are a
//! part of the flags in `fcsr` and flags that `fcsr` lacks yet. Reads of `fcsr`
//! merge them, writes drop the ones that the guest clears, and calls preserve
//! them. The guest must not see flags of inactive elements, so vector operations
//! compute those with operands that raise none.
//!
//! A host with [`Masm::EARLY_UNDERFLOW`] reports an underflow for some results
//! that are none. Generated code therefore adds an underflow to `fcsr` itself
//! and never merges the one of the host. A sticky underflow flag that `fcsr`
//! lacks exists only until the check of the result that caused it.
//!
//! Selecting a host rounding mode costs more than most operations. Compilers
//! change `frm` around single conversions, which can name their rounding mode
//! in the host instruction. A change of `frm` therefore only updates `fcsr`,
//! and the host follows before the next operation that depends on its mode.

use std::collections::HashMap;

use super::analysis::{FCSR, Guest, guest_register};
use super::masm::{Alu, Cc, Gpr, Label, Masm, Shift};
use super::{Engine, frame, virtual_id};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::SmirBlock;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{OpWidth, ShiftOp, SrcOperand, VReg};
use crate::lower::LowerError;

/// Position of `frm` in `fcsr`.
pub(super) const FRM_SHIFT: u32 = 5;
const FRM_MASK: i64 = 7 << FRM_SHIFT;
/// The bits of `fcsr` above these are reserved and read as zero.
const FCSR_BITS: usize = 8;

/// Compile-time knowledge about the rounding mode of a region that changes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Rounding {
    /// Value of `frm`.
    pub known: Option<u8>,
    /// The host may use another mode than the one in `fcsr`.
    pub deferred: bool,
}

/// Origin of one bit of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bit {
    Constant(bool),
    /// Bit of `fcsr` before the instruction.
    Fcsr(usize),
    /// Bit of another register before the instruction.
    Register(VReg, usize),
}

type Word = [Bit; 64];

const ZERO: Bit = Bit::Constant(false);
const ONE: Bit = Bit::Constant(true);

fn constant_word(value: u64) -> Word {
    std::array::from_fn(|i| Bit::Constant(value >> i & 1 != 0))
}

/// Value of a word without unknown bits.
fn constant_value(word: &Word) -> Option<u64> {
    word.iter()
        .enumerate()
        .try_fold(0, |value, (i, bit)| match bit {
            Bit::Constant(set) => Some(value | u64::from(*set) << i),
            _ => None,
        })
}

/// Values the operations of one instruction have assigned.
#[derive(Default)]
struct Values(HashMap<VReg, Word>);

impl Values {
    fn read(&self, reg: VReg) -> Word {
        if let Some(word) = self.0.get(&reg) {
            return *word;
        }
        match (reg, guest_register(reg)) {
            (VReg::Imm(value), _) => constant_word(value as u64),
            (_, Some(Guest::Zero)) => constant_word(0),
            (_, Some(Guest::Constant(value))) => constant_word(value),
            (_, Some(Guest::Int(FCSR))) => {
                std::array::from_fn(|i| if i < FCSR_BITS { Bit::Fcsr(i) } else { ZERO })
            }
            _ => std::array::from_fn(|i| Bit::Register(reg, i)),
        }
    }

    /// Second operand of an operation of `width`, at which its shift works.
    fn operand(&self, source: &SrcOperand, width: OpWidth) -> Option<Word> {
        match *source {
            SrcOperand::Reg(reg) => Some(self.read(reg)),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(constant_word(value as u64)),
            SrcOperand::Shifted { reg, shift, amount } => {
                let word = truncate(self.read(reg), width);
                let amount = usize::from(amount);
                match shift {
                    ShiftOp::Lsl => Some(shift_left(word, amount)),
                    ShiftOp::Lsr => Some(shift_right(word, amount)),
                    _ => None,
                }
            }
            SrcOperand::Extended { .. } => None,
        }
    }

    /// Execute an operation that moves bits. Returns `None` for others.
    fn step(&mut self, kind: &OpKind) -> Option<()> {
        if !kind.flags_written().is_empty() {
            return None;
        }
        let (dst, width, word) = match kind {
            OpKind::Mov { dst, src, width } => (*dst, *width, self.operand(src, *width)?),
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                ..
            } => {
                let word = combine(self.read(*src1), self.operand(src2, *width)?, and)?;
                (*dst, *width, word)
            }
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                ..
            } => {
                let word = combine(self.read(*src1), self.operand(src2, *width)?, and_not)?;
                (*dst, *width, word)
            }
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                ..
            } => {
                let word = combine(self.read(*src1), self.operand(src2, *width)?, or)?;
                (*dst, *width, word)
            }
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                ..
            } => {
                let amount = self.amount(amount, *width)?;
                (*dst, *width, shift_left(self.read(*src), amount))
            }
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                ..
            } => {
                let amount = self.amount(amount, *width)?;
                let source = truncate(self.read(*src), *width);
                (*dst, *width, shift_right(source, amount))
            }
            _ => return None,
        };
        if !matches!(width, OpWidth::W32 | OpWidth::W64) {
            return None;
        }
        self.0.insert(dst, truncate(word, width));
        Some(())
    }

    fn amount(&self, source: &SrcOperand, width: OpWidth) -> Option<usize> {
        let amount = constant_value(&self.operand(source, OpWidth::W64)?)?;
        usize::try_from(amount)
            .ok()
            .filter(|&amount| amount < width.bits() as usize)
    }
}

fn truncate(word: Word, width: OpWidth) -> Word {
    let bits = width.bits() as usize;
    std::array::from_fn(|i| if i < bits { word[i] } else { ZERO })
}

fn shift_left(word: Word, amount: usize) -> Word {
    std::array::from_fn(|i| i.checked_sub(amount).map_or(ZERO, |i| word[i]))
}

fn shift_right(word: Word, amount: usize) -> Word {
    std::array::from_fn(|i| word.get(i + amount).copied().unwrap_or(ZERO))
}

fn combine(a: Word, b: Word, operation: fn(Bit, Bit) -> Option<Bit>) -> Option<Word> {
    let mut result = a;
    for (bit, other) in result.iter_mut().zip(b) {
        *bit = operation(*bit, other)?;
    }
    Some(result)
}

fn and(a: Bit, b: Bit) -> Option<Bit> {
    match (a, b) {
        (ZERO, _) | (_, ZERO) => Some(ZERO),
        (ONE, other) | (other, ONE) => Some(other),
        _ => (a == b).then_some(a),
    }
}

fn or(a: Bit, b: Bit) -> Option<Bit> {
    match (a, b) {
        (ONE, _) | (_, ONE) => Some(ONE),
        (ZERO, other) | (other, ZERO) => Some(other),
        _ => (a == b).then_some(a),
    }
}

fn and_not(a: Bit, b: Bit) -> Option<Bit> {
    match (a, b) {
        (ZERO, _) | (_, ONE) => Some(ZERO),
        (_, ZERO) => Some(a),
        _ => None,
    }
}

/// New rounding mode of an instruction that accesses `frm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Unchanged,
    Constant(u8),
    /// The low bits of a register.
    Register(VReg),
}

/// Instruction that reads `frm` into registers, replaces it, or does both.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RoundingAccess {
    /// Number of operations.
    length: usize,
    /// Registers that receive the old mode.
    old: Vec<VReg>,
    mode: Mode,
}

impl RoundingAccess {
    /// Recognize the operations of the instruction that starts at `position`.
    /// `survives` tells whether a virtual register is read after them.
    fn new(
        block: &SmirBlock,
        position: usize,
        survives: impl Fn(VReg, usize) -> bool,
    ) -> Option<Self> {
        let first = &block.ops[position];
        let OpKind::Mov {
            src: SrcOperand::Reg(source),
            ..
        } = first.kind
        else {
            return None;
        };
        let continues = |op: &SmirOp| op.guest_pc == first.guest_pc;
        if guest_register(source) != Some(Guest::Int(FCSR))
            || position > 0 && continues(&block.ops[position - 1])
        {
            return None;
        }
        let group = &block.ops[position..];
        let length = group.iter().take_while(|op| continues(op)).count();
        let mut values = Values::default();
        for op in &group[..length] {
            values.step(&op.kind)?;
        }

        let mut mode = Mode::Unchanged;
        let mut old = Vec::new();
        for (&reg, word) in &values.0 {
            if guest_register(reg) == Some(Guest::Int(FCSR)) {
                mode = new_mode(word)?;
            } else if matches!(reg, VReg::Arch(_)) || survives(reg, position + length - 1) {
                if !is_old_mode(word) {
                    return None;
                }
                old.push(reg);
            }
        }
        // The order of a hash map differs between runs.
        old.sort_by_key(|reg| virtual_id(*reg).map(|id| id.0));
        Some(Self { length, old, mode })
    }
}

fn is_old_mode(word: &Word) -> bool {
    word.iter().enumerate().all(|(i, &bit)| {
        let expected = if i < 3 {
            Bit::Fcsr(i + FRM_SHIFT as usize)
        } else {
            ZERO
        };
        bit == expected
    })
}

/// Rounding mode a new value of `fcsr` selects. The flags must keep their
/// values. A write ignores the reserved bits, so the optimizer may have removed
/// the mask of a register that has no other bits than the mode.
fn new_mode(word: &Word) -> Option<Mode> {
    let first = FRM_SHIFT as usize;
    if (0..first).any(|i| word[i] != Bit::Fcsr(i)) {
        return None;
    }
    let field = [word[first], word[first + 1], word[first + 2]];
    match field {
        [
            Bit::Constant(bit0),
            Bit::Constant(bit1),
            Bit::Constant(bit2),
        ] => {
            let mode = u8::from(bit0) | u8::from(bit1) << 1 | u8::from(bit2) << 2;
            Some(Mode::Constant(mode))
        }
        [
            Bit::Register(a, 0),
            Bit::Register(b, 1),
            Bit::Register(c, 2),
        ] if a == b && b == c => Some(Mode::Register(a)),
        _ => (0..3)
            .all(|i| field[i] == Bit::Fcsr(first + i))
            .then_some(Mode::Unchanged),
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Lower an instruction that only accesses `frm`, which starts at
    /// `position`. Returns the number of operations it consists of, or `None`
    /// when `fcsr` has to be exact or the host has no environment to defer.
    pub(super) fn lower_rounding_access(
        &mut self,
        block: &SmirBlock,
        position: usize,
    ) -> Result<Option<usize>, LowerError> {
        let Some(fcsr) = self.regions.int_pins[FCSR].filter(|_| self.state.environment) else {
            return Ok(None);
        };
        let survives = |reg: VReg, last: usize| {
            virtual_id(reg).is_some_and(|id| {
                self.shared_slots.contains_key(&id)
                    || self.last_use.get(&id).is_some_and(|&use_| use_ > last)
            })
        };
        let Some(access) = RoundingAccess::new(block, position, survives) else {
            return Ok(None);
        };
        if let Mode::Register(source) = access.mode {
            // The register may be one that receives the old mode.
            let value = self.value(source, M::T1)?;
            self.m.alu_imm(Alu::And, false, M::T1, value, 7);
            self.m.shift_imm(Shift::Shl, false, M::T1, M::T1, FRM_SHIFT);
        }
        for reg in access.old {
            if let Some(mode) = self.state.rounding.known {
                self.define_constant(reg, u64::from(mode))?;
                continue;
            }
            let target = self.target(reg, M::T0);
            self.extract_mode(target, fcsr);
            self.define(reg, target)?;
        }
        let known = match access.mode {
            Mode::Unchanged => return Ok(Some(access.length)),
            Mode::Constant(mode) => Some(mode),
            Mode::Register(_) => None,
        };
        if known.is_some() && known == self.state.rounding.known {
            return Ok(Some(access.length));
        }
        self.m.alu_imm(Alu::And, true, fcsr, fcsr, !FRM_MASK);
        match known {
            Some(0) => {}
            Some(mode) => {
                let field = i64::from(mode) << FRM_SHIFT;
                self.m.alu_imm(Alu::Or, true, fcsr, fcsr, field);
            }
            None => self.m.alu(Alu::Or, true, fcsr, fcsr, M::T1),
        }
        self.state.dirty.g |= 1 << FCSR;
        self.state.rounding = Rounding {
            known,
            deferred: true,
        };
        Ok(Some(access.length))
    }

    /// `dst` = `frm`
    pub(super) fn extract_mode(&mut self, dst: Gpr, fcsr: Gpr) {
        self.m.shift_imm(Shift::Shr, false, dst, fcsr, FRM_SHIFT);
        self.m.alu_imm(Alu::And, false, dst, dst, 7);
    }

    /// Branch to `other` unless `fcsr` names a rounding mode of the host or, with
    /// `accepts_rmm`, one that is not reserved. Changes `T0`.
    pub(super) fn require_mode(&mut self, fcsr: Gpr, accepts_rmm: bool, other: Label) {
        /// Encoding of `rmm`. Only the reserved modes above it share its bit.
        const RMM: i64 = 4;
        let ready = self.m.new_label();
        let high = if accepts_rmm {
            self.cold(move |e| {
                e.extract_mode(M::T0, fcsr);
                e.m.cmp_imm(false, M::T0, RMM);
                e.m.jump_if(Cc::Ne, other);
                e.m.jump(ready);
                Ok(())
            })
        } else {
            other
        };
        self.m.test_imm(fcsr, (RMM << FRM_SHIFT) as u64);
        self.m.jump_if(Cc::Ne, high);
        self.m.bind(ready);
    }

    /// Make the host use the rounding mode in `fcsr`. An operation that
    /// depends on the host's mode calls this before it uses any scratch
    /// register.
    pub(super) fn settle_rounding(&mut self) {
        if !std::mem::take(&mut self.state.rounding.deferred) {
            return;
        }
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return;
        };
        let ready = self.m.new_label();
        let select = self.cold(move |e| {
            e.select_environment();
            e.m.jump(ready);
            Ok(())
        });
        // Code that changes the mode for a few instructions ends with the mode
        // the host already uses.
        self.extract_mode(M::T0, fcsr);
        self.m.load(M::T1, M::FRAME, frame::ROUNDING, 8, false);
        self.m.cmp(false, M::T0, M::T1);
        self.m.jump_if(Cc::Ne, select);
        self.m.bind(ready);
    }

    /// Select the guest's rounding mode. Rounding modes the host lacks leave
    /// at `pc` with `reason` unless operations check the mode themselves.
    pub(super) fn enter_environment(&mut self, pc: u64, reason: u64) {
        if !self.regions.has_float_environment {
            return;
        }
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return;
        };
        self.state.environment = false;
        self.state.rounding = Rounding::default();
        if self.writes_fcsr {
            self.select_environment();
            self.state.environment = true;
            return;
        }
        let ready = self.m.new_label();
        let slow = self.cold(move |e| {
            let other = if e.has_host_mode() {
                e.cold(move |e| e.emit_exit(pc, reason))
            } else {
                // The host rounds to nearest, and the operations that depend on
                // the mode of the guest check it themselves.
                ready
            };
            e.extract_mode(M::T0, fcsr);
            e.m.cmp_imm(false, M::T0, 3);
            e.m.jump_if(Cc::Ugt, other);
            e.m.float_enter(M::T0);
            e.m.jump(ready);
            Ok(())
        });
        // Host code also rounds to nearest.
        self.m.test_imm(fcsr, FRM_MASK as u64);
        self.m.jump_if(Cc::Ne, slow);
        self.m.bind(ready);
        self.state.environment = true;
    }

    /// Restore the rounding mode host code expects.
    pub(super) fn leave_environment(&mut self) {
        if !self.state.environment {
            return;
        }
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return;
        };
        let done = self.m.new_label();
        if !self.writes_fcsr {
            self.m.test_imm(fcsr, FRM_MASK as u64);
            self.m.jump_if(Cc::Eq, done);
        }
        self.m.float_leave();
        self.m.bind(done);
        self.state.environment = false;
    }

    /// Read `fcsr` with every flag raised so far. The value may be placed in
    /// `scratch`.
    pub(super) fn read_fcsr(&mut self, scratch: Gpr) -> Gpr {
        let fcsr = match self.regions.int_pins[FCSR] {
            Some(host) => host,
            None => {
                self.m.load(scratch, M::STATE, Regs::FCSR_OFFSET, 8, false);
                scratch
            }
        };
        self.with_sticky_flags(move |e| e.m.float_merge_flags(fcsr));
        fcsr
    }

    /// Emit `body`, which works with sticky flags of the guest. A region without
    /// floating-point operations runs it only after another region began to
    /// collect them. Changes registers private to the host.
    pub(super) fn with_sticky_flags(&mut self, body: impl FnOnce(&mut Self) + 'a) {
        if self.regions.has_floats {
            body(self);
            return;
        }
        let done = self.m.new_label();
        let active = self.cold(move |e| {
            body(e);
            e.m.jump(done);
            Ok(())
        });
        self.m
            .jump_if_state(Cc::Ne, Regs::FLOATS_ACTIVE_OFFSET, active);
        self.m.bind(done);
    }

    /// Complete a write of `fcsr`, whose new value is in `fcsr`.
    pub(super) fn note_fcsr_write(&mut self, fcsr: Gpr) {
        self.with_sticky_flags(move |e| e.m.float_drop_flags(fcsr));
        if self.state.environment {
            self.state.rounding = Rounding::default();
            self.select_environment();
        }
    }

    /// Add the flags raised so far to `fcsr` in the state. Changes `T0`.
    pub(super) fn publish_flags(&mut self) {
        self.with_sticky_flags(|e| {
            e.m.load(M::T0, M::STATE, Regs::FCSR_OFFSET, 8, false);
            e.m.float_merge_flags(M::T0);
            e.m.store(M::T0, M::STATE, Regs::FCSR_OFFSET, 8);
        });
    }

    /// Enter the environment selected by the pinned `fcsr`.
    pub(super) fn select_environment(&mut self) {
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return;
        };
        let valid = self.m.new_label();
        self.extract_mode(M::T0, fcsr);
        self.m.store(M::T0, M::FRAME, frame::ROUNDING, 8);
        self.m.cmp_imm(false, M::T0, 3);
        self.m.jump_if(Cc::Ule, valid);
        // Operations that use an unsupported mode check `frm` themselves.
        self.m.imm(M::T0, 0);
        self.m.bind(valid);
        self.m.float_enter(M::T0);
    }

    /// Whether the region only runs while `frm` names a mode of the host. It
    /// checks that at its entry and does not change the mode.
    fn has_host_mode(&self) -> bool {
        !self.writes_fcsr && !self.options.unknown_floats
    }

    /// Whether `frm` names one of the modes up to `largest` wherever the
    /// operation that is being compiled runs.
    pub(super) fn rounding_is_usable(&self, largest: u8) -> bool {
        self.has_host_mode()
            || self
                .state
                .rounding
                .known
                .is_some_and(|mode| mode <= largest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::{ArchReg, BlockId, FunctionId, OpId, RiscVReg, SourceArch, VirtualId};
    use crate::ir::{FunctionBuilder, Terminator};
    use crate::lift::riscv::RiscVLifter;
    use crate::lift::{LiftContext, SmirLifter};
    use crate::optimize::{OptLevel, RegionContract, optimize_region};

    const FCSR_REG: VReg = VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(3)));

    fn x(n: u8) -> VReg {
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)))
    }

    fn v(n: u32) -> VReg {
        VReg::Virtual(VirtualId(n))
    }

    fn mov(dst: VReg, src: SrcOperand) -> OpKind {
        let width = OpWidth::W64;
        OpKind::Mov { dst, src, width }
    }

    fn and(dst: VReg, src1: VReg, mask: i64) -> OpKind {
        OpKind::And {
            dst,
            src1,
            src2: SrcOperand::Imm(mask),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    fn and_not(dst: VReg, src1: VReg, mask: i64) -> OpKind {
        OpKind::AndNot {
            dst,
            src1,
            src2: SrcOperand::Imm(mask),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    fn or(dst: VReg, src1: VReg, src2: SrcOperand) -> OpKind {
        OpKind::Or {
            dst,
            src1,
            src2,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    fn shift(left: bool, dst: VReg, src: VReg, amount: i64) -> OpKind {
        let amount = SrcOperand::Imm(amount);
        let (width, flags) = (OpWidth::W64, FlagUpdate::None);
        if left {
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            }
        } else {
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            }
        }
    }

    fn recognize(kinds: Vec<OpKind>, survivor: Option<VReg>) -> Option<RoundingAccess> {
        let ops = kinds
            .into_iter()
            .zip(0..)
            .map(|(kind, id)| SmirOp::new(OpId(id), 0x1000, kind))
            .collect();
        let block = SmirBlock {
            id: BlockId(0),
            guest_pc: 0x1000,
            phis: Vec::new(),
            ops,
            terminator: Terminator::Unreachable,
            extent: None,
            exec_count: 0,
        };
        RoundingAccess::new(&block, 0, |reg, _| Some(reg) == survivor)
    }

    /// `rd` receives the old mode and `x12` holds the new one.
    fn replace_mode(rd: VReg) -> Vec<OpKind> {
        vec![
            mov(v(0), SrcOperand::Reg(FCSR_REG)),
            shift(false, v(1), v(0), 5),
            and(v(2), v(1), 7),
            mov(v(3), SrcOperand::Reg(x(12))),
            mov(rd, SrcOperand::Reg(v(2))),
            and(v(4), v(3), 7),
            and_not(v(5), v(0), 0xe0),
            shift(true, v(6), v(4), 5),
            or(v(7), v(5), SrcOperand::Reg(v(6))),
            mov(FCSR_REG, SrcOperand::Reg(v(7))),
        ]
    }

    #[test]
    fn accesses_to_the_rounding_mode_are_recognized() {
        let register = Mode::Register(x(12));
        for rd in [x(10), x(12)] {
            let access = recognize(replace_mode(rd), None).unwrap();
            assert_eq!(access.length, 10);
            assert_eq!(access.old, [rd]);
            assert_eq!(access.mode, register);
        }
        let access = recognize(replace_mode(x(10)), Some(v(2))).unwrap();
        assert_eq!(access.old, [x(10), v(2)]);

        let constant = vec![
            mov(v(0), SrcOperand::Reg(FCSR_REG)),
            and_not(v(1), v(0), 0xe0),
            or(v(2), v(1), SrcOperand::Imm(3 << 5)),
            mov(FCSR_REG, SrcOperand::Reg(v(2))),
        ];
        let access = recognize(constant, None).unwrap();
        assert_eq!((access.old, access.mode), (vec![], Mode::Constant(3)));

        let read = vec![
            mov(v(0), SrcOperand::Reg(FCSR_REG)),
            shift(false, v(1), v(0), 5),
            and(x(10), v(1), 7),
        ];
        let access = recognize(read, None).unwrap();
        assert_eq!((access.old, access.mode), (vec![x(10)], Mode::Unchanged));
    }

    /// The optimizer moves shifts into the operations that use their results.
    #[test]
    fn accesses_with_shifted_operands_are_recognized() {
        let shifted = |reg, shift, amount| SrcOperand::Shifted { reg, shift, amount };
        let replace = |amount| {
            vec![
                mov(v(0), SrcOperand::Reg(FCSR_REG)),
                mov(x(10), shifted(v(0), ShiftOp::Lsr, 5)),
                and(x(10), x(10), 7),
                and(v(1), x(12), 7),
                and_not(v(2), v(0), 0xe0),
                or(v(3), v(2), shifted(v(1), ShiftOp::Lsl, amount)),
                mov(FCSR_REG, SrcOperand::Reg(v(3))),
            ]
        };
        let access = recognize(replace(5), None).unwrap();
        assert_eq!(access.old, [x(10)]);
        assert_eq!(access.mode, Mode::Register(x(12)));
        // These bits reach the flags.
        assert_eq!(recognize(replace(4), None), None);

        // The flags in place of the mode.
        let flags = vec![mov(v(0), SrcOperand::Reg(FCSR_REG)), and(x(10), v(0), 7)];
        assert_eq!(recognize(flags, None), None);
    }

    /// Operations of consecutive instructions after the passes that native
    /// regions use.
    fn optimized(instructions: &[u32]) -> SmirBlock {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let mut context = LiftContext::new(SourceArch::RiscV64);
        for (pc, instruction) in (0x1000..).step_by(4).zip(instructions) {
            let lifted = RiscVLifter::rv64gc()
                .lift_insn(pc, &instruction.to_le_bytes(), &mut context)
                .unwrap();
            for op in lifted.ops {
                builder.push_op(pc, op.kind);
            }
        }
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut function = builder.finish();
        let contract = RegionContract {
            single_entry: true,
            ..RegionContract::default()
        };
        optimize_region(&mut function, OptLevel::O2, &contract);
        function.blocks.swap_remove(0)
    }

    /// A change of the optimizer must not make changes of the mode generic
    /// writes of `fcsr`, which select a mode in the host.
    #[test]
    fn accesses_are_recognized_after_optimization() {
        const FRRM_A0: u32 = 0x0020_2573;
        const FSRM_A2: u32 = 0x0026_1073;
        const FSRM_A2_A2: u32 = 0x0026_1673;
        const FSRMI_A2_2: u32 = 0x0021_5673;
        const FSRMI_3: u32 = 0x0021_d073;
        // fcvt.l.d a0, fa0
        const CONVERT: u32 = 0xc225_7553;
        let register = Mode::Register(x(12));
        let cases: [(&[u32], &[(u64, Mode)]); 5] = [
            (&[FRRM_A0, CONVERT], &[(0x1000, Mode::Unchanged)]),
            (&[FSRMI_3, CONVERT], &[(0x1000, Mode::Constant(3))]),
            (&[FSRM_A2, CONVERT], &[(0x1000, register)]),
            (&[FSRM_A2_A2, CONVERT], &[(0x1000, register)]),
            // rint() and lrint() in a function with a rounding mode.
            (
                &[FSRMI_A2_2, CONVERT, FSRM_A2],
                &[(0x1000, Mode::Constant(2)), (0x1008, register)],
            ),
        ];
        for (instructions, expected) in cases {
            let block = optimized(instructions);
            let survives = |reg: VReg, last: usize| {
                let mut later = block.ops[last + 1..].iter();
                virtual_id(reg).is_some() && later.any(|op| op.kind.source_vregs().contains(&reg))
            };
            let found: Vec<_> = (0..block.ops.len())
                .filter_map(|position| {
                    let access = RoundingAccess::new(&block, position, survives)?;
                    let mode = match access.mode {
                        // The virtual register that `x12` was copied from.
                        Mode::Register(VReg::Virtual(_)) => register,
                        mode => mode,
                    };
                    Some((block.ops[position].guest_pc, mode))
                })
                .collect();
            assert_eq!(found, expected, "{:#?}", block.ops);
        }
    }

    #[test]
    fn accesses_to_other_fields_need_the_exact_register() {
        // The whole register is read or survives.
        let whole = vec![mov(x(10), SrcOperand::Reg(FCSR_REG))];
        assert_eq!(recognize(whole, None), None);
        assert_eq!(recognize(replace_mode(x(10)), Some(v(0))), None);
        // A flag changes together with the mode, or alone.
        for mask in [0xe1, 0x10] {
            let clear = vec![
                mov(v(0), SrcOperand::Reg(FCSR_REG)),
                and_not(v(1), v(0), mask),
                mov(FCSR_REG, SrcOperand::Reg(v(1))),
            ];
            assert_eq!(recognize(clear, None), None);
        }
        // Setting bits of the mode depends on its old value.
        let set = vec![
            mov(v(0), SrcOperand::Reg(FCSR_REG)),
            or(v(1), v(0), SrcOperand::Imm(1 << 5)),
            mov(FCSR_REG, SrcOperand::Reg(v(1))),
        ];
        assert_eq!(recognize(set, None), None);
    }
}
