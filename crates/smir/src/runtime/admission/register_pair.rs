//! Register classes and widths of AArch64 pair accesses that both hosts lower.

use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, ArmReg, MemWidth, VReg};

/// Whether `kind` is a `LoadPair` or `StorePair` with a lowered shape: two
/// general-purpose operands of 4 or 8 bytes, or two V registers of 4, 8, or 16
/// bytes. A vector load needs distinct destinations.
pub(super) fn aarch64_pair_shape_valid(kind: &OpKind) -> bool {
    let (first, second, width, is_load) = match kind {
        OpKind::LoadPair {
            dst1, dst2, width, ..
        } => (*dst1, *dst2, *width, true),
        OpKind::StorePair {
            src1, src2, width, ..
        } => (*src1, *src2, *width, false),
        _ => return false,
    };
    let is_vector = |register| matches!(register, VReg::Arch(ArchReg::Arm(ArmReg::V(_))));
    match (is_vector(first), is_vector(second)) {
        (false, false) => matches!(width, MemWidth::B4 | MemWidth::B8),
        (true, true) => {
            matches!(width, MemWidth::B4 | MemWidth::B8 | MemWidth::B16)
                && !(is_load && first == second)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::types::Address;

    const X0: VReg = VReg::Arch(ArchReg::Arm(ArmReg::X(0)));
    const X1: VReg = VReg::Arch(ArchReg::Arm(ArmReg::X(1)));
    const V0: VReg = VReg::Arch(ArchReg::Arm(ArmReg::V(0)));
    const V1: VReg = VReg::Arch(ArchReg::Arm(ArmReg::V(1)));

    fn load(dst1: VReg, dst2: VReg, width: MemWidth) -> OpKind {
        OpKind::LoadPair {
            dst1,
            dst2,
            addr: Address::Direct(X0),
            width,
        }
    }

    fn store(src1: VReg, src2: VReg, width: MemWidth) -> OpKind {
        OpKind::StorePair {
            src1,
            src2,
            addr: Address::Direct(X0),
            width,
        }
    }

    #[test]
    fn accepts_only_lowered_pair_shapes() {
        for width in [MemWidth::B4, MemWidth::B8] {
            assert!(aarch64_pair_shape_valid(&load(X0, X1, width)));
            assert!(aarch64_pair_shape_valid(&store(X0, X0, width)));
            assert!(aarch64_pair_shape_valid(&store(VReg::Imm(0), X1, width)));
        }
        for width in [MemWidth::B4, MemWidth::B8, MemWidth::B16] {
            assert!(aarch64_pair_shape_valid(&load(V0, V1, width)));
            assert!(aarch64_pair_shape_valid(&store(V0, V1, width)));
            assert!(aarch64_pair_shape_valid(&store(V0, V0, width)));
            assert!(!aarch64_pair_shape_valid(&load(V0, V0, width)));
            assert!(!aarch64_pair_shape_valid(&load(V0, X1, width)));
            assert!(!aarch64_pair_shape_valid(&store(X0, V1, width)));
        }
        assert!(!aarch64_pair_shape_valid(&load(X0, X1, MemWidth::B16)));
        assert!(!aarch64_pair_shape_valid(&store(X0, X1, MemWidth::B16)));
        for width in [MemWidth::B1, MemWidth::B2, MemWidth::B32] {
            assert!(!aarch64_pair_shape_valid(&load(X0, X1, width)));
            assert!(!aarch64_pair_shape_valid(&store(V0, V1, width)));
        }
        assert!(!aarch64_pair_shape_valid(&OpKind::Nop));
    }
}
