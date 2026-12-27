//! Guest-dependent register rules and the operation shapes a guest's lowerers
//! accept.
//!
//! A [`SmirFunction`] does not name its source architecture. The architectural
//! registers it uses identify the guest. A function without any of them is
//! [`Guest::Unknown`], for which only rules that hold for every guest apply.

use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{ArchReg, ArmReg, Condition, OpWidth, RiscVReg, SrcOperand, VReg, X86Reg};
use crate::ir::{SmirBlock, SmirFunction};

use super::known_bits::{low_mask, sign_extend};
use super::transfer::scalar_result;

/// Guest architecture of a function, derived from its registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::optimize) enum Guest {
    X86,
    /// AArch64, AArch32 and Thumb, which share their register names.
    Arm,
    Hexagon,
    RiscV,
    Ebpf,
    Unknown,
}

fn guest_of_register(register: VReg) -> Option<Guest> {
    match register {
        VReg::Arch(ArchReg::X86(_)) => Some(Guest::X86),
        VReg::Arch(ArchReg::Arm(_)) => Some(Guest::Arm),
        VReg::Arch(ArchReg::Hexagon(_)) => Some(Guest::Hexagon),
        VReg::Arch(ArchReg::RiscV(_)) => Some(Guest::RiscV),
        VReg::Arch(ArchReg::Ebpf(_)) => Some(Guest::Ebpf),
        VReg::Virtual(_) | VReg::Imm(_) => None,
    }
}

impl Guest {
    pub(in crate::optimize) fn of(function: &SmirFunction) -> Self {
        function
            .blocks
            .iter()
            .map(Guest::of_block)
            .find(|guest| *guest != Guest::Unknown)
            .unwrap_or(Guest::Unknown)
    }

    pub(in crate::optimize) fn of_block(block: &SmirBlock) -> Self {
        block
            .ops
            .iter()
            .find_map(|op| {
                if matches!(op.kind, OpKind::EbpfInstruction { .. }) {
                    return Some(Guest::Ebpf);
                }
                // Most blocks have an operation with one result at the start,
                // which needs no list of registers.
                let result = scalar_result(&op.kind);
                if let Some(guest) = result.and_then(|(dst, _)| guest_of_register(dst)) {
                    return Some(guest);
                }
                op.kind
                    .dests()
                    .into_iter()
                    .chain(op.kind.source_vregs())
                    .find_map(guest_of_register)
            })
            .unwrap_or(Guest::Unknown)
    }

    /// Whether the guest has status flags that the interpreter can observe
    /// after a region. RISC-V and eBPF have none: their lifters use the SMIR
    /// flags only inside one guest instruction.
    pub(in crate::optimize) fn has_status_flags(self) -> bool {
        !matches!(self, Guest::RiscV | Guest::Ebpf)
    }

    /// Whether the lowerers of this guest accept `Bfx` and `Bfi`.
    pub(super) fn has_bitfields(self) -> bool {
        matches!(self, Guest::Arm | Guest::Unknown)
    }

    /// Whether the lowerers of this guest accept shifted register operands.
    pub(super) fn has_shifted_operands(self) -> bool {
        matches!(self, Guest::Arm | Guest::Unknown)
    }

    /// Whether the scalar rules may rewrite `kind` without breaking a sequence
    /// that a lowerer matches as a whole.
    ///
    /// The x86 and Arm lifters pass intermediate values of one instruction in
    /// virtual registers, and the lowerers recognize many of these sequences by
    /// their exact shape. Arm operations of this kind have rules of their own in
    /// `temporaries`. Hexagon packets have their own register rules.
    pub(in crate::optimize) fn admits(self, kind: &OpKind) -> bool {
        if !is_scalar(kind) {
            return false;
        }
        match self {
            Guest::Hexagon => false,
            Guest::Arm | Guest::RiscV | Guest::Ebpf | Guest::Unknown => true,
            Guest::X86 => {
                matches!(scalar_result(kind), Some((_, OpWidth::W32 | OpWidth::W64)))
                    && names_free_x86_registers(kind)
            }
        }
    }

    /// Whether every lowerer of this guest accepts `kind` as the result of a
    /// rule for architectural registers.
    pub(in crate::optimize) fn accepts_result(self, kind: &OpKind) -> bool {
        match self {
            Guest::Arm => !uses_virtual_register(kind),
            Guest::X86 => names_free_x86_registers(kind) && is_x86_shape(kind),
            _ => true,
        }
    }

    /// Whether an operation may read a virtual register that an earlier guest
    /// instruction defined. The RISC-V lowerers keep every virtual register in
    /// a frame slot that lives as long as its uses.
    pub(super) fn shares_temporaries(self) -> bool {
        matches!(self, Guest::RiscV | Guest::Unknown)
    }

    /// Whether `DivU` and `DivS` divide a single-width dividend and cannot trap
    /// for a nonzero divisor. x86 divides RDX:RAX, and SBPF traps on overflow.
    pub(super) fn has_simple_division(self) -> bool {
        matches!(self, Guest::Arm | Guest::RiscV)
    }

    /// Effective count of a generic shift, or `None` when it depends on a guest
    /// that is not known.
    ///
    /// The interpreter masks the count of an x86 or eBPF shift to five bits, or
    /// to six bits at 64-bit width. It masks every other count to six bits, so
    /// that a 32-bit shift by 32 or more shifts out the whole value.
    pub(in crate::optimize) fn shift_count(self, amount: u64, width: OpWidth) -> Option<u32> {
        let narrow = (amount & 0x1f) as u32;
        let wide = (amount & 0x3f) as u32;
        if width == OpWidth::W64 {
            return Some(wide);
        }
        match self {
            Guest::X86 | Guest::Ebpf => Some(narrow),
            Guest::Arm | Guest::Hexagon | Guest::RiscV => Some(wide),
            Guest::Unknown => (narrow == wide).then_some(wide),
        }
    }

    /// Whether a shift or rotate of this guest may take its count from
    /// `register`. The x86 lowerers accept CL only.
    pub(super) fn accepts_count(self, register: VReg) -> bool {
        self != Guest::X86 || register == VReg::Arch(ArchReg::X86(X86Reg::Rcx))
    }

    /// Whether adding or subtracting `value` needs no separate constant on the
    /// hosts that run this guest. `value` is the signed operand.
    pub(in crate::optimize) fn is_cheap_addend(self, value: i64) -> bool {
        if self == Guest::X86 {
            return i32::try_from(value).is_ok();
        }
        let magnitude = value.unsigned_abs();
        magnitude < 1 << 12 || (magnitude < 1 << 24 && magnitude & 0xfff == 0)
    }

    /// Whether a logical operation with `value` needs no separate constant.
    /// `value` holds the operand bits of `width`.
    ///
    /// For guests other than x86 this is the rule of an AArch64 host. An x86-64
    /// host loads a mask of more than 32 bits into a scratch register, which
    /// pays off only if the register that held the mask is not needed any more.
    pub(super) fn is_cheap_logic_mask(self, value: u64, width: OpWidth) -> bool {
        if self == Guest::X86 {
            return width == OpWidth::W32 || i32::try_from(value as i64).is_ok();
        }
        is_bitmask_immediate(value, width)
    }

    /// Whether `register` holds a scalar whose value the local passes follow.
    ///
    /// Hexagon registers are excluded: inside a packet, a read of a register
    /// returns the packet-entry value even after a write.
    pub(in crate::optimize) fn tracks(self, register: VReg) -> bool {
        match register {
            VReg::Virtual(_) => true,
            VReg::Arch(ArchReg::X86(register)) => register.gpr_index().is_some(),
            VReg::Arch(ArchReg::Arm(ArmReg::X(0..=30) | ArmReg::Sp)) => true,
            VReg::Arch(ArchReg::RiscV(RiscVReg::X(1..=31))) => true,
            VReg::Arch(ArchReg::Ebpf(crate::ir::types::EbpfReg::R(_))) => true,
            VReg::Arch(_) | VReg::Imm(_) => false,
        }
    }

    /// Whether a rewrite may name `register` in an operation that did not name
    /// it before. The x86 lowerers restrict the registers that their entry code
    /// or the host reserves, and the APX registers, to exact shapes.
    pub(super) fn may_introduce(self, register: VReg) -> bool {
        match register {
            VReg::Arch(ArchReg::X86(register)) => {
                register.gpr_index().is_some_and(|index| index < 16)
                    && !matches!(register, X86Reg::Rsp | X86Reg::Rbp)
            }
            _ => true,
        }
    }
}

/// Operations with rewrite rules.
fn is_scalar(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Add { .. }
            | OpKind::Sub { .. }
            | OpKind::And { .. }
            | OpKind::Or { .. }
            | OpKind::Xor { .. }
            | OpKind::AndNot { .. }
            | OpKind::Not { .. }
            | OpKind::Neg { .. }
            | OpKind::Inc { .. }
            | OpKind::Dec { .. }
            | OpKind::Shl { .. }
            | OpKind::Shr { .. }
            | OpKind::Sar { .. }
            | OpKind::Rol { .. }
            | OpKind::Ror { .. }
            | OpKind::Mov { .. }
            | OpKind::MulU { dst_hi: None, .. }
            | OpKind::MulS { dst_hi: None, .. }
            | OpKind::MulAdd { .. }
            | OpKind::MulSub { .. }
            | OpKind::DivU { .. }
            | OpKind::DivS { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
            | OpKind::Bfx { .. }
            | OpKind::Bfi { .. }
            | OpKind::Clz { .. }
            | OpKind::Ctz { .. }
            | OpKind::Popcnt { .. }
            | OpKind::Bswap { .. }
            | OpKind::Rbit { .. }
            | OpKind::Select { .. }
            | OpKind::CMove {
                cond: Condition::Always,
                ..
            }
    )
}

fn uses_virtual_register(kind: &OpKind) -> bool {
    let is_virtual = |register: &VReg| matches!(register, VReg::Virtual(_));
    kind.source_vregs().iter().any(is_virtual) || kind.dests().iter().any(is_virtual)
}

/// Whether `kind` names only general-purpose registers without a fixed role in
/// the x86 lowerers.
fn names_free_x86_registers(kind: &OpKind) -> bool {
    let is_free = |register: &VReg| match register {
        VReg::Arch(ArchReg::X86(_)) => Guest::X86.may_introduce(*register),
        VReg::Imm(_) => true,
        _ => false,
    };
    kind.source_vregs().iter().all(is_free) && kind.dests().iter().all(is_free)
}

/// Whether `kind` has the shape of a two-address x86 instruction.
fn is_x86_shape(kind: &OpKind) -> bool {
    let is_operand = |operand: &SrcOperand| match operand {
        SrcOperand::Reg(VReg::Arch(_)) => true,
        SrcOperand::Imm(value) => i32::try_from(*value).is_ok(),
        _ => false,
    };
    match kind {
        OpKind::Mov {
            src: SrcOperand::Reg(VReg::Arch(_)) | SrcOperand::Imm(_),
            ..
        } => true,
        OpKind::Add {
            dst, src1, src2, ..
        }
        | OpKind::Sub {
            dst, src1, src2, ..
        }
        | OpKind::And {
            dst, src1, src2, ..
        }
        | OpKind::Or {
            dst, src1, src2, ..
        }
        | OpKind::Xor {
            dst, src1, src2, ..
        } => dst == src1 && is_operand(src2),
        OpKind::Shl {
            dst, src, amount, ..
        }
        | OpKind::Shr {
            dst, src, amount, ..
        }
        | OpKind::Sar {
            dst, src, amount, ..
        }
        | OpKind::Rol {
            dst, src, amount, ..
        }
        | OpKind::Ror {
            dst, src, amount, ..
        } => dst == src && is_operand(amount),
        OpKind::Not { dst, src, .. }
        | OpKind::Neg { dst, src, .. }
        | OpKind::Bswap { dst, src, .. } => dst == src,
        OpKind::SignExtend {
            from_width: OpWidth::W32,
            to_width: OpWidth::W64,
            ..
        } => true,
        _ => false,
    }
}

/// Whether the encoding hint of `op` leaves the meaning of its operands alone.
///
/// Encoding preferences do. `LegacyHighByteReg` selects bits 15:8 of a source,
/// `Mulx` changes the implicit operands, and the vector hints identify exact
/// replay sequences.
pub(in crate::optimize) fn has_plain_operands(op: &SmirOp) -> bool {
    matches!(
        op.x86_hint,
        None | Some(
            X86OpHint::AluEncoding(_)
                | X86OpHint::MovImmModRm
                | X86OpHint::ImulImm8
                | X86OpHint::ImulImm32
                | X86OpHint::RexByteReg
        )
    )
}

/// Whether `value` is an AArch64 bitmask immediate at `width`: a repetition of
/// one element of 2, 4, 8, 16, 32 or 64 bits that is a rotated run of ones.
pub(in crate::optimize) fn is_bitmask_immediate(value: u64, width: OpWidth) -> bool {
    let bits = width.bits();
    if bits < 32 {
        return false;
    }
    let mut value = value & low_mask(bits);
    if bits == 32 {
        value |= value << 32;
    }
    if value == 0 || value == u64::MAX {
        return false;
    }
    let mut size = 64;
    while size > 2 {
        let half = size / 2;
        if value & low_mask(half) != (value >> half) & low_mask(half) {
            break;
        }
        size = half;
    }
    let element = value & low_mask(size);
    // A rotated run has exactly two transitions between neighbours.
    let rotated = ((element >> 1) | (element << (size - 1))) & low_mask(size);
    (element ^ rotated).count_ones() == 2
}

/// Signed value of the low bits of `value` that an operation of `width` uses.
pub(super) fn signed_at(value: u64, width: OpWidth) -> i64 {
    sign_extend(value & width.mask(), width.bits().min(64)) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitmask_immediates_match_an_enumeration_of_all_encodings() {
        use std::collections::HashSet;
        let mut encodings = HashSet::new();
        for size in [2u32, 4, 8, 16, 32, 64] {
            for ones in 1..size {
                for rotation in 0..size {
                    let run = low_mask(ones);
                    let element = if rotation == 0 {
                        run
                    } else {
                        ((run >> rotation) | (run << (size - rotation))) & low_mask(size)
                    };
                    let mut value = 0u64;
                    for position in (0..64).step_by(size as usize) {
                        value |= element << position;
                    }
                    encodings.insert(value);
                }
            }
        }
        assert_eq!(encodings.len(), 5334);
        for &value in &encodings {
            assert!(is_bitmask_immediate(value, OpWidth::W64), "{value:#x}");
            for bit in 0..64 {
                let near = value ^ (1u64 << bit);
                assert_eq!(
                    is_bitmask_immediate(near, OpWidth::W64),
                    encodings.contains(&near),
                    "{near:#x}"
                );
            }
        }
        assert!(is_bitmask_immediate(0xffff_ff00, OpWidth::W32));
        assert!(is_bitmask_immediate(0x8000_0001, OpWidth::W32));
        assert!(!is_bitmask_immediate(0xffff_ffff, OpWidth::W32));
        assert!(!is_bitmask_immediate(0, OpWidth::W64));
        assert!(!is_bitmask_immediate(0x5, OpWidth::W64));
    }

    #[test]
    fn shift_counts_follow_the_interpreter_masks() {
        for amount in 0..200u64 {
            assert_eq!(
                Guest::X86.shift_count(amount, OpWidth::W32),
                Some((amount & 31) as u32)
            );
            assert_eq!(
                Guest::Arm.shift_count(amount, OpWidth::W32),
                Some((amount & 63) as u32)
            );
            for guest in [Guest::X86, Guest::Arm, Guest::Unknown] {
                assert_eq!(
                    guest.shift_count(amount, OpWidth::W64),
                    Some((amount & 63) as u32)
                );
            }
            assert_eq!(
                Guest::Unknown.shift_count(amount, OpWidth::W32).is_some(),
                amount & 32 == 0
            );
        }
    }
}
