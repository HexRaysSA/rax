//! Comparisons that give NZCV again.
//!
//! As long as the operands of a comparison keep their values, the same comparison
//! gives the same NZCV. Code that rarely runs, such as an exit, can then make up for
//! an NZCV that was never stored.

use crate::ir::flags::FlagUpdate;
use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, ArmReg, Condition, DispSize, OpWidth, SrcOperand, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::conditional_compare::ConditionalCompare;
use super::flags::{FlagForm, host_condition};
use super::integer::{AddSub, Operand, immediate};
use super::{ACC, Aarch64X86_64Lowerer, RHS};

/// The largest number of comparisons in front of a conditional one.
const LONGEST_CHAIN: usize = 3;

/// An instruction that sets NZCV, with operands that the guest registers still have.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FlagSource {
    /// Set for a conditional comparison.
    gate: Option<Box<Gate>>,
    operation: Operation,
    /// The first operand is this register, or constant, plus the distance.
    first: VReg,
    first_distance: i32,
    /// The same for the second one. Only a register without a shift has a distance.
    second: SrcOperand,
    second_distance: i32,
    width: OpWidth,
}

/// The comparison only counts if `condition` holds for the NZCV of `earlier`. NZCV is
/// `otherwise` if not.
#[derive(Clone, Debug, PartialEq)]
struct Gate {
    earlier: FlagSource,
    condition: Condition,
    /// NZCV in bits 31 to 28.
    otherwise: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    /// The flags of an addition or a subtraction.
    Arithmetic(AddSub),
    /// N and Z of both operands combined with AND, and zeros for C and V.
    Test,
}

/// Whether `register` is a general register of the guest or SP.
fn is_general(register: VReg) -> bool {
    matches!(
        register,
        VReg::Arch(ArchReg::Arm(ArmReg::X(_) | ArmReg::Sp))
    )
}

/// The constant that `kind` adds to a guest register, with the width of the addition.
fn added_constant(kind: &OpKind) -> Option<(VReg, i32, OpWidth)> {
    let (register, amount, width, op) = match kind {
        OpKind::Add {
            dst,
            src1,
            src2,
            width,
            ..
        } if dst == src1 => (*dst, src2, *width, AddSub::Add),
        OpKind::Sub {
            dst,
            src1,
            src2,
            width,
            ..
        } if dst == src1 => (*dst, src2, *width, AddSub::Sub),
        OpKind::ArmHostAccess(access) => {
            let writeback = access.writeback.as_ref()?;
            let amount = &writeback.amount;
            (writeback.register, amount, OpWidth::W64, AddSub::Add)
        }
        _ => return None,
    };
    let amount = i32::try_from(immediate(amount, width)?).ok()?;
    let amount = match op {
        AddSub::Add => amount,
        AddSub::Sub => amount.checked_neg()?,
    };
    Some((register, amount, width))
}

impl FlagSource {
    /// How to get NZCV again that `kind` has set, from the registers as they are
    /// behind it.
    pub(super) fn of(kind: &OpKind) -> Option<Self> {
        match kind {
            OpKind::Cmp { src1, src2, width } => {
                Self::new(Operation::Arithmetic(AddSub::Sub), *src1, src2, *width)
            }
            OpKind::Cmn { src1, src2, width } => {
                Self::new(Operation::Arithmetic(AddSub::Add), *src1, src2, *width)
            }
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            } => Self::with_result(AddSub::Sub, *dst, *src1, src2, *width),
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            } => Self::with_result(AddSub::Add, *dst, *src1, src2, *width),
            OpKind::Test { src1, src2, width } => Self::new(Operation::Test, *src1, src2, *width),
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags: FlagUpdate::All,
            } if !is_general(*dst) => Self::new(Operation::Test, *src1, src2, *width),
            OpKind::And {
                dst,
                width,
                flags: FlagUpdate::All,
                ..
            }
            | OpKind::AndNot {
                dst,
                width,
                flags: FlagUpdate::All,
                ..
            } => Self::new(Operation::Test, *dst, &SrcOperand::Reg(*dst), *width),
            _ => None,
        }
    }

    /// The operands are constants or come from guest registers. A temporary does not
    /// live long enough.
    fn new(operation: Operation, first: VReg, second: &SrcOperand, width: OpWidth) -> Option<Self> {
        let is_kept = |register: VReg| matches!(register, VReg::Imm(_)) || is_general(register);
        let is_suitable = matches!(width, OpWidth::W32 | OpWidth::W64)
            && is_kept(first)
            && second.register().is_none_or(is_kept);
        is_suitable.then(|| Self {
            gate: None,
            operation,
            first,
            first_distance: 0,
            second: second.clone(),
            second_distance: 0,
            width,
        })
    }

    /// The flags of `first op second`, whose result went to `dst`.
    fn with_result(
        op: AddSub,
        dst: VReg,
        first: VReg,
        second: &SrcOperand,
        width: OpWidth,
    ) -> Option<Self> {
        let mut source = Self::new(Operation::Arithmetic(op), first, second, width)?;
        if !is_general(dst) {
            return Some(source);
        }
        if second.register() == Some(dst) {
            return None;
        }
        if first == dst {
            // The old value is the result with the constant taken back.
            let amount = i32::try_from(immediate(second, width)?).ok()?;
            source.first_distance = match op {
                AddSub::Add => amount.checked_neg()?,
                AddSub::Sub => amount,
            };
        }
        Some(source)
    }

    /// The flags of `compare`, in front of which NZCV comes from `self`.
    pub(super) fn with_conditional(self, compare: &ConditionalCompare) -> Option<Self> {
        if self.chain() == LONGEST_CHAIN {
            return None;
        }
        let operation = Operation::Arithmetic(compare.op);
        let mut source = Self::new(operation, compare.first, &compare.second, compare.width)?;
        source.gate = Some(Box::new(Gate {
            earlier: self,
            condition: compare.condition,
            otherwise: compare.otherwise,
        }));
        Some(source)
    }

    /// The number of comparisons in front of this one that decide whether it counts.
    fn chain(&self) -> usize {
        let gate = self.gate.as_ref();
        gate.map_or(0, |gate| 1 + gate.earlier.chain())
    }

    fn names(&self, register: VReg) -> bool {
        self.first == register || self.second.register() == Some(register)
    }

    /// The same flags from the registers as they are behind `kind`, which writes
    /// `dests` and does not change NZCV.
    pub(super) fn behind(mut self, kind: &OpKind, dests: &[VReg]) -> Option<Self> {
        if let Some(gate) = self.gate.take() {
            let earlier = gate.earlier.behind(kind, dests)?;
            self.gate = Some(Box::new(Gate { earlier, ..*gate }));
        }
        let mut changed = dests.iter().filter(|register| self.names(**register));
        let Some(&register) = changed.next() else {
            return Some(self);
        };
        let (added_to, amount, width) = added_constant(kind)?;
        // A result of 32 bits has lost the upper half.
        let keeps_width = width == OpWidth::W64 || self.width == OpWidth::W32;
        if changed.next().is_some() || added_to != register || !keeps_width {
            return None;
        }
        if self.first == register {
            self.first_distance = self.first_distance.checked_sub(amount)?;
        }
        if self.second.register() == Some(register) {
            if !matches!(self.second, SrcOperand::Reg(_)) {
                return None;
            }
            self.second_distance = self.second_distance.checked_sub(amount)?;
        }
        Some(self)
    }
}

impl Aarch64X86_64Lowerer {
    /// Leave NZCV in RFLAGS as `source` gives it. Returns its form. Uses `ACC` and
    /// `RHS`.
    pub(super) fn emit_flag_source(&mut self, source: &FlagSource) -> Result<FlagForm, LowerError> {
        let Some(gate) = &source.gate else {
            return self.emit_ungated_source(source);
        };
        let form = self.emit_flag_source(&gate.earlier)?;
        let condition = host_condition(gate.condition, form)
            .ok_or_else(|| LowerError::Internal("a condition without a test".into()))?;
        self.emit_gated_flags(condition, gate.otherwise, |s| s.emit_ungated_source(source))
    }

    /// The flags of `source` if its comparison counts.
    fn emit_ungated_source(&mut self, source: &FlagSource) -> Result<FlagForm, LowerError> {
        let width = source.width;
        let first = self.read_gpr(source.first, ACC)?;
        let first = self.emit_distance(first, source.first_distance, ACC);
        let second = if source.second_distance == 0 {
            self.read_operand(&source.second, RHS, width)?
        } else {
            let value = self.read_src(&source.second, RHS, width)?;
            Operand::Register(self.emit_distance(value, source.second_distance, RHS))
        };
        Ok(match source.operation {
            Operation::Arithmetic(op) => self.emit_arithmetic_flags(op, first, second, width),
            Operation::Test => self.emit_test_flags(first, second, width),
        })
    }

    /// `register + distance`, in `scratch` unless the distance is 0.
    fn emit_distance(&mut self, register: PhysReg, distance: i32, scratch: PhysReg) -> PhysReg {
        if distance == 0 {
            return register;
        }
        self.asm()
            .emit_lea_disp(scratch, register, distance, DispSize::Auto);
        scratch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::{ArmHostAccess, ArmWriteback};
    use crate::ir::types::{Address, ExtendOp, MemWidth, ShiftOp, SignExtend};

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::Arm(ArmReg::X(number)))
    }

    fn add(dst: VReg, src1: VReg, src2: SrcOperand, width: OpWidth, flags: FlagUpdate) -> OpKind {
        OpKind::Add {
            dst,
            src1,
            src2,
            width,
            flags,
        }
    }

    fn compare(src1: VReg, src2: SrcOperand, width: OpWidth) -> FlagSource {
        FlagSource::of(&OpKind::Cmp { src1, src2, width }).expect("a source")
    }

    fn behind(source: &FlagSource, kind: &OpKind) -> Option<FlagSource> {
        source.clone().behind(kind, &kind.dests())
    }

    #[test]
    fn a_result_in_the_place_of_an_operand_is_taken_back() {
        let subtract = |second| {
            FlagSource::of(&OpKind::Sub {
                dst: x(2),
                src1: x(2),
                src2: second,
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            })
        };
        let source = subtract(SrcOperand::Imm(1)).expect("a source");
        assert_eq!((source.first, source.first_distance), (x(2), 1));
        assert_eq!(source.second, SrcOperand::Imm(1));
        // x2 - x1 does not give x2 back without an addition.
        assert_eq!(subtract(SrcOperand::Reg(x(1))), None);

        let constant = SrcOperand::Imm(0x1000);
        let sum = add(x(2), x(2), constant, OpWidth::W32, FlagUpdate::All);
        let source = FlagSource::of(&sum).expect("a source");
        assert_eq!(source.first_distance, -0x1000);
        // The result is in the place of the second operand.
        let second = SrcOperand::Reg(x(2));
        let sum = add(x(2), x(1), second, OpWidth::W64, FlagUpdate::All);
        assert_eq!(FlagSource::of(&sum), None);
    }

    #[test]
    fn additions_move_operands_and_other_writes_end_a_source() {
        let (w32, w64, none) = (OpWidth::W32, OpWidth::W64, FlagUpdate::None);
        let source = compare(x(1), SrcOperand::Reg(x(3)), w64);
        let step = add(x(1), x(1), SrcOperand::Imm(8), w64, none);
        let moved = behind(&source, &step).expect("a source");
        assert_eq!((moved.first_distance, moved.second_distance), (-8, 0));
        let step = add(x(3), x(3), SrcOperand::Imm(-4), w64, none);
        let moved = behind(&moved, &step).expect("a source");
        assert_eq!((moved.first_distance, moved.second_distance), (-8, 4));
        // The upper halves of the registers are lost.
        let step = add(x(1), x(1), SrcOperand::Imm(8), w32, none);
        assert_eq!(behind(&source, &step), None);
        let narrow = compare(x(1), SrcOperand::Reg(x(3)), w32);
        assert!(behind(&narrow, &step).is_some());

        let other = add(x(1), x(4), SrcOperand::Imm(8), w64, none);
        assert_eq!(behind(&source, &other), None);
        let other = add(x(4), x(1), SrcOperand::Imm(8), w64, none);
        assert_eq!(behind(&source, &other), Some(source));
        // A shifted operand has no distance.
        let shifted = SrcOperand::Shifted {
            reg: x(3),
            shift: ShiftOp::Lsl,
            amount: 2,
        };
        let extended = SrcOperand::Extended {
            reg: x(3),
            extend: ExtendOp::Sxtw,
            shift: 0,
        };
        for second in [shifted, extended] {
            let step = add(x(3), x(3), SrcOperand::Imm(8), w64, none);
            assert_eq!(behind(&compare(x(1), second, w64), &step), None);
        }
    }

    #[test]
    fn loads_change_their_destination_and_base() {
        let source = compare(x(1), SrcOperand::Imm(5), OpWidth::W64);
        let load = |dst| OpKind::Load {
            dst,
            addr: Address::Direct(x(1)),
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        };
        assert_eq!(behind(&source, &load(x(1))), None);
        assert_eq!(behind(&source, &load(x(2))), Some(source.clone()));
        // ldp x8, x9, [x1], #16, and the same for x1 and x9
        let pair = |host| {
            OpKind::ArmHostAccess(ArmHostAccess {
                host,
                address: Address::Direct(x(1)),
                writeback: Some(ArmWriteback {
                    register: x(1),
                    amount: SrcOperand::Imm(16),
                }),
                unprivileged: false,
            })
        };
        let access = pair(0xa940_2408);
        let moved = source.clone().behind(&access, &[x(8), x(9), x(1)]);
        assert_eq!(moved.map(|source| source.first_distance), Some(-16));
        let moved = source.behind(&pair(0xa940_2401), &[x(1), x(9), x(1)]);
        assert_eq!(moved, None);
    }

    #[test]
    fn temporaries_and_other_operations_have_no_source() {
        let width = OpWidth::W64;
        for (src1, src2) in [
            (VReg::virt(0), SrcOperand::Imm(0)),
            (x(0), SrcOperand::Reg(VReg::virt(0))),
        ] {
            let kind = OpKind::Cmp { src1, src2, width };
            assert_eq!(FlagSource::of(&kind), None);
        }
        let carried = OpKind::Adc {
            dst: x(0),
            src1: x(1),
            src2: SrcOperand::Reg(x(2)),
            width,
            flags: FlagUpdate::All,
        };
        assert_eq!(FlagSource::of(&carried), None);
    }
}
