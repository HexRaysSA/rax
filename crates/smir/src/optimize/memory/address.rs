//! Addresses computed by the operations of the same guest instruction.
//!
//! The AArch64 lifter computes an address with an index register, and the base
//! of a pre-indexed access, in virtual registers. [`fold_addresses`] moves such
//! a sum into the [`Address`] of the access. The virtual registers then have no
//! reader and dead-code elimination removes their operations.
//!
//! The access itself keeps its place, width and value, so it faults and exits
//! as before. An architectural register that holds an address stays observable
//! at every exit, so a sum in such a register is left alone: folding it would
//! compute it twice.

use crate::ir::SmirBlock;
use crate::ir::ops::OpKind;
use crate::ir::types::{
    Address, ArchReg, ArmReg, DispSize, ExtendOp, OpWidth, ShiftOp, SrcOperand, VReg,
};

use crate::optimize::liveness::op_exit_observes_state;
use crate::optimize::local::facts::{Definition, Facts, Scope};
use crate::optimize::local::guest::Guest;
use crate::optimize::registry::BlockContext;

/// Definitions that one address can absorb.
const MAX_STEPS: usize = 4;

/// Largest shift of an index register.
const MAX_INDEX_SHIFT: u32 = 3;

/// `base + (index << shift) + displacement`.
#[derive(Clone, Copy)]
struct Sum {
    base: VReg,
    index: Option<(VReg, u32)>,
    displacement: i64,
}

impl Sum {
    fn of(address: &Address) -> Option<Self> {
        let (base, index, displacement) = match *address {
            Address::Direct(base) => (base, None, 0),
            Address::BaseOffset { base, offset, .. } => (base, None, offset),
            Address::BaseIndexScale {
                base: Some(base),
                index,
                scale,
                disp,
                ..
            } if scale.is_power_of_two() => {
                (base, Some((index, scale.trailing_zeros())), i64::from(disp))
            }
            _ => return None,
        };
        Some(Self {
            base,
            index,
            displacement,
        })
    }

    fn address(self) -> Option<Address> {
        let disp_size = DispSize::Auto;
        Some(match self.index {
            Some((index, shift)) => Address::BaseIndexScale {
                base: Some(self.base),
                index,
                scale: 1 << shift,
                disp: i32::try_from(self.displacement).ok()?,
                disp_size,
            },
            None if self.displacement == 0 => Address::Direct(self.base),
            None => Address::BaseOffset {
                base: self.base,
                offset: self.displacement,
                disp_size,
            },
        })
    }

    /// Replace a virtual register of the sum by the operands of the operation
    /// that defined it.
    fn absorb(self, scope: &Scope<'_>) -> Option<Self> {
        self.absorb_base(scope).or_else(|| self.absorb_index(scope))
    }

    fn absorb_base(self, scope: &Scope<'_>) -> Option<Self> {
        let definition = temporary_definition(scope, self.base)?;
        if let Some(base) = copied(scope, definition) {
            return Some(Self { base, ..self });
        }
        let (src1, src2, subtract) = match definition.kind {
            OpKind::Add {
                src1,
                src2,
                width: OpWidth::W64,
                ..
            } => (*src1, src2, false),
            OpKind::Sub {
                src1,
                src2,
                width: OpWidth::W64,
                ..
            } => (*src1, src2, true),
            _ => return None,
        };
        let base = scope.reuse(src1, definition)?;
        if let Some(value) = src2.as_imm() {
            let value = if subtract {
                value.wrapping_neg()
            } else {
                value
            };
            return Some(Self {
                base,
                displacement: self.displacement.wrapping_add(value),
                ..self
            });
        }
        if subtract || self.index.is_some() {
            return None;
        }
        let (index, shift) = match *src2 {
            SrcOperand::Reg(index) => (index, 0),
            SrcOperand::Shifted {
                reg,
                shift: ShiftOp::Lsl,
                amount,
            } => (reg, u32::from(amount)),
            SrcOperand::Extended {
                reg,
                extend: ExtendOp::Uxtx | ExtendOp::Sxtx,
                shift,
            } => (reg, u32::from(shift)),
            _ => return None,
        };
        // SP is not an index register in any A64 encoding.
        if shift > MAX_INDEX_SHIFT || index == VReg::Arch(ArchReg::Arm(ArmReg::Sp)) {
            return None;
        }
        Some(Self {
            base,
            index: Some((scope.reuse(index, definition)?, shift)),
            ..self
        })
    }

    fn absorb_index(self, scope: &Scope<'_>) -> Option<Self> {
        let (register, shift) = self.index?;
        let definition = temporary_definition(scope, register)?;
        if let Some(index) = copied(scope, definition) {
            return Some(Self {
                index: Some((index, shift)),
                ..self
            });
        }
        if let OpKind::Mov {
            src: SrcOperand::Imm(value),
            width: OpWidth::W64,
            ..
        } = definition.kind
        {
            let displacement = self.displacement.wrapping_add(value.wrapping_shl(shift));
            return Some(Self {
                index: None,
                displacement,
                ..self
            });
        }
        let OpKind::Shl {
            src,
            amount,
            width: OpWidth::W64,
            ..
        } = definition.kind
        else {
            return None;
        };
        let count = u32::try_from(amount.as_imm()?).ok()?.checked_add(shift)?;
        if count > MAX_INDEX_SHIFT {
            return None;
        }
        Some(Self {
            index: Some((scope.reuse(*src, definition)?, count)),
            ..self
        })
    }
}

/// The register that `definition` copied at full width.
fn copied(scope: &Scope<'_>, definition: Definition<'_>) -> Option<VReg> {
    let src = match definition.kind {
        OpKind::Mov {
            src: SrcOperand::Reg(src),
            width: OpWidth::W64,
            ..
        }
        | OpKind::ZeroExtend {
            src,
            from_width: OpWidth::W64,
            ..
        }
        | OpKind::SignExtend {
            src,
            from_width: OpWidth::W64,
            ..
        } => *src,
        _ => return None,
    };
    scope.reuse(src, definition)
}

/// The operation of the current guest instruction that defined a virtual
/// register.
fn temporary_definition<'a>(scope: &Scope<'a>, register: VReg) -> Option<Definition<'a>> {
    if !matches!(register, VReg::Virtual(_)) {
        return None;
    }
    let definition = scope.definition(register, OpWidth::W64)?;
    (scope.ops.get(definition.index)?.guest_pc == scope.pc).then_some(definition)
}

/// The address of an access that the lowerers accept in every form of [`Sum`],
/// and whether that includes an index register.
fn folded_operand(kind: &mut OpKind) -> Option<(&mut Address, bool)> {
    match kind {
        OpKind::Load { addr, .. }
        | OpKind::Store { addr, .. }
        | OpKind::VLoad { addr, .. }
        | OpKind::VStore { addr, .. } => Some((addr, true)),
        // No A64 pair instruction has an index register.
        OpKind::LoadPair { addr, .. } | OpKind::StorePair { addr, .. } => Some((addr, false)),
        _ => None,
    }
}

/// Whether `kind` accesses memory through a virtual register.
fn has_temporary_address(kind: &OpKind) -> bool {
    let (OpKind::Load { addr, .. }
    | OpKind::Store { addr, .. }
    | OpKind::VLoad { addr, .. }
    | OpKind::VStore { addr, .. }
    | OpKind::LoadPair { addr, .. }
    | OpKind::StorePair { addr, .. }) = kind
    else {
        return false;
    };
    let is_temporary = |register: VReg| matches!(register, VReg::Virtual(_));
    Sum::of(addr).is_some_and(|sum| {
        is_temporary(sum.base) || sum.index.is_some_and(|(index, _)| is_temporary(index))
    })
}

/// Move sums in virtual registers into the addresses of the accesses that use
/// them. Returns the number of changed accesses.
pub(in crate::optimize) fn fold_addresses(
    block: &mut SmirBlock,
    context: &BlockContext<'_>,
) -> usize {
    let has_candidate = block.ops.iter().any(|op| has_temporary_address(&op.kind));
    let guest = Guest::of_block(block);
    if guest != Guest::Arm || !has_candidate {
        return 0;
    }
    let mut facts = Facts::default();
    let mut changes = 0;
    for index in 0..block.ops.len() {
        let (before, rest) = block.ops.split_at_mut(index);
        let op = &mut rest[0];
        let scope = Scope {
            ops: before,
            facts: &facts,
            guest,
            pc: op.guest_pc,
        };
        if let Some((address, accepts_index)) = folded_operand(&mut op.kind)
            && let Some(folded) = fold(&scope, address, accepts_index)
        {
            *address = folded;
            changes += 1;
        }
        let exits = op_exit_observes_state(&op.kind, context.attrs);
        facts.record(op, guest, exits);
    }
    changes
}

/// The form of `address` with the fewest virtual registers.
fn fold(scope: &Scope<'_>, address: &Address, accepts_index: bool) -> Option<Address> {
    let mut sum = Sum::of(address)?;
    let mut folded = None;
    for _ in 0..MAX_STEPS {
        let Some(next) = sum.absorb(scope) else {
            break;
        };
        sum = next;
        if (accepts_index || sum.index.is_none())
            && let Some(address) = sum.address()
        {
            folded = Some(address);
        }
    }
    folded
}
