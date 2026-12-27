//! `CASP`, which compares and swaps a pair of registers.
//!
//! An AArch64 host executes it in its own encoding, see
//! [`super::host::general_access`], unless one of its registers has another use
//! there. SMIR has no operation for a pair of words, which is one doubleword.

use super::host::base_register;
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, MemWidth, MemoryOrder, OpWidth, SrcOperand, VReg,
};

/// The general-purpose register `number`, or `None` for `XZR`.
fn register(number: u32) -> Option<VReg> {
    (number != 31).then_some(VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))))
}

fn shift_left(dst: VReg, src: VReg) -> OpKind {
    OpKind::Shl {
        dst,
        src,
        amount: SrcOperand::Imm(32),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    }
}

fn zero_extended_word(dst: VReg, src: VReg) -> OpKind {
    OpKind::Mov {
        dst,
        src: SrcOperand::Reg(src),
        width: OpWidth::W32,
    }
}

/// Add the operations that put the words of the pair `first` and the register
/// after it into one temporary.
fn combine(kinds: &mut Vec<OpKind>, first: u32, temporary: &mut impl FnMut() -> VReg) -> VReg {
    let low = temporary();
    kinds.push(zero_extended_word(
        low,
        register(first).unwrap_or(VReg::Imm(0)),
    ));
    let Some(second) = register(first + 1) else {
        return low;
    };
    let (high, combined) = (temporary(), temporary());
    kinds.push(shift_left(high, second));
    kinds.push(OpKind::Or {
        dst: combined,
        src1: low,
        src2: SrcOperand::Reg(high),
        width: OpWidth::W64,
        flags: FlagUpdate::None,
    });
    combined
}

/// The operations of `raw` if it is a defined `CASP`. `temporary` names a new
/// virtual register.
pub(super) fn compare_and_swap_pair(
    raw: u32,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    let (rs, rt) = (raw >> 16 & 31, raw & 31);
    if raw & 0xbfa0_7c00 != 0x0820_7c00 || (rs | rt) & 1 != 0 {
        return None;
    }
    let addr = Address::Direct(base_register(raw));
    let order = match (raw >> 22 & 1 != 0, raw >> 15 & 1 != 0) {
        (false, false) => MemoryOrder::Relaxed,
        (true, false) => MemoryOrder::Acquire,
        (false, true) => MemoryOrder::Release,
        (true, true) => MemoryOrder::SeqCst,
    };

    let mut kinds = Vec::new();
    if raw >> 30 & 1 != 0 {
        let operand = |number| register(number).unwrap_or(VReg::Imm(0));
        let mut result = |number| register(number).unwrap_or_else(&mut temporary);
        kinds.push(OpKind::CasPair {
            dst_lo: result(rs),
            dst_hi: result(rs + 1),
            success: temporary(),
            addr,
            expected_lo: operand(rs),
            expected_hi: operand(rs + 1),
            new_lo: operand(rt),
            new_hi: operand(rt + 1),
            order,
            failure_order: order,
        });
        return Some(kinds);
    }

    let expected = combine(&mut kinds, rs, &mut temporary);
    let new_val = combine(&mut kinds, rt, &mut temporary);
    let old = temporary();
    kinds.push(OpKind::Cas {
        dst: old,
        success: temporary(),
        addr,
        expected,
        new_val,
        width: MemWidth::B8,
        order,
    });
    if let Some(low) = register(rs) {
        kinds.push(zero_extended_word(low, old));
    }
    if let Some(high) = register(rs + 1) {
        kinds.push(OpKind::Shr {
            dst: high,
            src: old,
            amount: SrcOperand::Imm(32),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
    }
    Some(kinds)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::VirtualId;

    fn operations(raw: u32) -> Option<Vec<OpKind>> {
        let mut number = 0;
        compare_and_swap_pair(raw, || {
            number += 1;
            VReg::Virtual(VirtualId(number))
        })
    }

    #[test]
    fn a_pair_is_one_atomic_access() {
        // (word, whether it is a pair of doublewords, name)
        for (raw, is_wide, name) in [
            (0x0824_7c22_u32, false, "casp w4, w5, w2, w3, [x1]"),
            (0x0864_fc22, false, "caspal w4, w5, w2, w3, [x1]"),
            (0x083e_7c3e, false, "casp w30, wzr, w30, wzr, [x1]"),
            (0x4824_7fe2, true, "casp x4, x5, x2, x3, [sp]"),
            (0x483e_7c3c, true, "casp x30, xzr, x28, x29, [x1]"),
        ] {
            let kinds = operations(raw).unwrap_or_else(|| panic!("{name}"));
            let accesses: Vec<bool> = kinds
                .iter()
                .filter(|kind| kind.reads_memory() || kind.writes_memory())
                .map(|kind| matches!(kind, OpKind::CasPair { .. }))
                .collect();
            assert_eq!(accesses, [is_wide], "{name}");
        }
    }

    #[test]
    fn undefined_registers_and_other_instructions_have_no_operations() {
        for (raw, name) in [
            (0x4825_7c22_u32, "casp x5, x6, x2, x3, [x1]"),
            (0x4824_7c23, "casp x4, x5, x3, x4, [x1]"),
            (0xc8a4_7c22, "cas x4, x2, [x1]"),
            (0x8824_7c22, "stxp w4, w2, wzr, [x1]"),
        ] {
            assert!(operations(raw).is_none(), "{name}");
        }
    }
}
