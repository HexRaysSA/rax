//! Operand access for the scalar rules and for copy propagation.

use crate::ir::ops::OpKind;
use crate::ir::types::{Address, ArchReg, ArmReg, SrcOperand, VReg};

use super::transfer::scalar_result;

/// Define a visitor of the scalar operands of an operation, for shared or for
/// mutable access.
macro_rules! scalar_source_visitor {
    ($(#[$documentation:meta])* $name:ident $(, $mutable:ident)?) => {
        $(#[$documentation])*
        pub(in crate::optimize) fn $name(
            kind: &$($mutable)? OpKind,
            mut visit: impl FnMut(&$($mutable)? VReg),
        ) -> bool {
            fn operand(
                operand: &$($mutable)? SrcOperand,
                visit: &mut impl FnMut(&$($mutable)? VReg),
            ) {
                match operand {
                    SrcOperand::Reg(register)
                    | SrcOperand::Shifted { reg: register, .. }
                    | SrcOperand::Extended { reg: register, .. } => visit(register),
                    SrcOperand::Imm(_) | SrcOperand::Imm64(_) => {}
                }
            }
            match kind {
                OpKind::Add { src1, src2, .. }
                | OpKind::Sub { src1, src2, .. }
                | OpKind::And { src1, src2, .. }
                | OpKind::Or { src1, src2, .. }
                | OpKind::Xor { src1, src2, .. }
                | OpKind::AndNot { src1, src2, .. }
                | OpKind::MulU {
                    src1,
                    src2,
                    dst_hi: None,
                    ..
                }
                | OpKind::MulS {
                    src1,
                    src2,
                    dst_hi: None,
                    ..
                } => {
                    visit(src1);
                    operand(src2, &mut visit);
                }
                OpKind::MulAdd {
                    acc, src1, src2, ..
                }
                | OpKind::MulSub {
                    acc, src1, src2, ..
                } => {
                    visit(acc);
                    visit(src1);
                    visit(src2);
                }
                OpKind::Shl { src, amount, .. }
                | OpKind::Shr { src, amount, .. }
                | OpKind::Sar { src, amount, .. }
                | OpKind::Rol { src, amount, .. }
                | OpKind::Ror { src, amount, .. } => {
                    visit(src);
                    operand(amount, &mut visit);
                }
                OpKind::Mov { src, .. } => operand(src, &mut visit),
                OpKind::Neg { src, .. }
                | OpKind::Inc { src, .. }
                | OpKind::Dec { src, .. }
                | OpKind::Not { src, .. }
                | OpKind::Clz { src, .. }
                | OpKind::Ctz { src, .. }
                | OpKind::Popcnt { src, .. }
                | OpKind::Bswap { src, .. }
                | OpKind::Rbit { src, .. }
                | OpKind::ZeroExtend { src, .. }
                | OpKind::SignExtend { src, .. }
                | OpKind::Truncate { src, .. }
                | OpKind::Bfx { src, .. } => visit(src),
                OpKind::Bfi { dst_in, src, .. } => {
                    visit(dst_in);
                    visit(src);
                }
                OpKind::Select {
                    cond,
                    src_true,
                    src_false,
                    ..
                } => {
                    visit(cond);
                    visit(src_true);
                    visit(src_false);
                }
                _ => return false,
            }
            true
        }
    };
}

scalar_source_visitor! {
    /// Call `visit` with every register that `kind` reads as a scalar operand.
    ///
    /// Returns `false`, without a call, for an operation outside the scalar
    /// subset that the local rules rewrite.
    for_each_scalar_source
}

scalar_source_visitor! {
    /// [`for_each_scalar_source`] for a visitor that replaces registers.
    visit_scalar_sources, mut
}

/// Let `kind` read a copied register instead of its copy in shifted and extended
/// operands, multiply-accumulate operands, bit-field sources, addresses and
/// stored values. `source_of` returns the register that holds the same value.
/// Returns the number of changed operands.
///
/// An x86 register stays: the x86 lowerers match addresses and stored values
/// against the registers of the instruction. SP stays out as well, because it
/// is not an operand of the A64 forms with a shifted register, and an access
/// through SP has an alignment check of its own.
pub(in crate::optimize) fn rewrite_copied_operands(
    kind: &mut OpKind,
    source_of: &dyn Fn(VReg) -> VReg,
) -> usize {
    let mut changed = 0;
    let mut rewrite = |register: &mut VReg| {
        let source = source_of(*register);
        let is_fixed = |register: VReg| {
            matches!(
                register,
                VReg::Arch(ArchReg::X86(_)) | VReg::Arch(ArchReg::Arm(ArmReg::Sp))
            )
        };
        // A read of a virtual register behind the copy to an architectural one
        // would only keep the virtual register alive.
        let outlives = matches!(source, VReg::Virtual(_)) && matches!(register, VReg::Arch(_));
        if source != *register && !is_fixed(source) && !is_fixed(*register) && !outlives {
            *register = source;
            changed += 1;
        }
    };
    match kind {
        OpKind::Add { src2, .. }
        | OpKind::Sub { src2, .. }
        | OpKind::And { src2, .. }
        | OpKind::Or { src2, .. }
        | OpKind::Xor { src2, .. }
        | OpKind::AndNot { src2, .. }
        | OpKind::Cmp { src2, .. }
        | OpKind::Cmn { src2, .. }
        | OpKind::Test { src2, .. } => {
            if let SrcOperand::Shifted { reg, .. } | SrcOperand::Extended { reg, .. } = src2 {
                rewrite(reg);
            }
        }
        OpKind::MulAdd {
            acc, src1, src2, ..
        }
        | OpKind::MulSub {
            acc, src1, src2, ..
        } => [acc, src1, src2].into_iter().for_each(rewrite),
        // The register that `Bfi` inserts into is usually its destination,
        // which saves the lowerers a copy.
        OpKind::Bfx { src, .. } | OpKind::Bfi { src, .. } => rewrite(src),
        OpKind::Load { addr, .. }
        | OpKind::LoadPair { addr, .. }
        | OpKind::VLoad { addr, .. }
        | OpKind::VStore { addr, .. } => visit_address(addr, &mut rewrite),
        OpKind::Store { src, addr, .. } => {
            rewrite(src);
            visit_address(addr, &mut rewrite);
        }
        OpKind::StorePair {
            src1, src2, addr, ..
        } => {
            rewrite(src1);
            rewrite(src2);
            visit_address(addr, &mut rewrite);
        }
        _ => {}
    }
    changed
}

/// Call `visit` with the registers of an address that is not specific to x86 or
/// Hexagon.
fn visit_address(address: &mut Address, visit: &mut impl FnMut(&mut VReg)) {
    match address {
        Address::Direct(base) | Address::BaseOffset { base, .. } => visit(base),
        Address::BaseIndexScale { base, index, .. } => {
            base.iter_mut().for_each(&mut *visit);
            visit(index);
        }
        _ => {}
    }
}

/// Whether `kind` reads `register`.
pub(super) fn reads_register(kind: &OpKind, register: VReg) -> bool {
    let mut reads = false;
    let is_scalar = for_each_scalar_source(kind, |&source| reads |= source == register);
    if is_scalar {
        reads
    } else {
        kind.source_vregs().contains(&register)
    }
}

/// Whether `kind` writes `register`.
pub(super) fn writes_register(kind: &OpKind, register: VReg) -> bool {
    match scalar_result(kind) {
        Some((dest, _)) => dest == register,
        None => kind.dests().contains(&register),
    }
}

/// Redirect the result of an operation of the scalar subset to `result`.
pub(super) fn set_scalar_result(kind: &mut OpKind, result: VReg) -> bool {
    match kind {
        OpKind::Add { dst, .. }
        | OpKind::Sub { dst, .. }
        | OpKind::And { dst, .. }
        | OpKind::Or { dst, .. }
        | OpKind::Xor { dst, .. }
        | OpKind::AndNot { dst, .. }
        | OpKind::MulU {
            dst_lo: dst,
            dst_hi: None,
            ..
        }
        | OpKind::MulS {
            dst_lo: dst,
            dst_hi: None,
            ..
        }
        | OpKind::MulAdd { dst, .. }
        | OpKind::MulSub { dst, .. }
        | OpKind::Shl { dst, .. }
        | OpKind::Shr { dst, .. }
        | OpKind::Sar { dst, .. }
        | OpKind::Rol { dst, .. }
        | OpKind::Ror { dst, .. }
        | OpKind::Mov { dst, .. }
        | OpKind::Neg { dst, .. }
        | OpKind::Inc { dst, .. }
        | OpKind::Dec { dst, .. }
        | OpKind::Not { dst, .. }
        | OpKind::Clz { dst, .. }
        | OpKind::Ctz { dst, .. }
        | OpKind::Popcnt { dst, .. }
        | OpKind::Bswap { dst, .. }
        | OpKind::Rbit { dst, .. }
        | OpKind::ZeroExtend { dst, .. }
        | OpKind::SignExtend { dst, .. }
        | OpKind::Truncate { dst, .. }
        | OpKind::Bfx { dst, .. }
        | OpKind::Bfi { dst, .. }
        | OpKind::Select { dst, .. } => {
            *dst = result;
            true
        }
        _ => false,
    }
}
