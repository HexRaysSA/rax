//! Status flags in the two layouts that recorded guests use.

use super::{Op, Width};

/// Where the status flags of the recorded architecture are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlagLayout {
    /// No flags cell.
    None,
    /// RFLAGS: CF 0, PF 2, AF 4, ZF 6, SF 7, OF 11.
    X86,
    /// PSTATE and CPSR: V 28, C 29, Z 30, N 31. A subtraction sets C when it
    /// does not borrow.
    Arm,
}

const X86_CARRY: u64 = 1;
const X86_OVERFLOW: u64 = 1 << 11;
const X86_STATUS: u64 = 0x8d5;
const ARM_STATUS: u64 = 0xf000_0000;

impl FlagLayout {
    /// The carry as an operand of an addition with carry.
    #[inline]
    pub(super) fn carry(self, flags: u64) -> u64 {
        match self {
            Self::None => 0,
            Self::X86 => flags & 1,
            Self::Arm => flags >> 29 & 1,
        }
    }

    /// What a subtraction with borrow takes away in addition.
    #[inline]
    pub(super) fn borrow(self, flags: u64) -> u64 {
        match self {
            Self::None => 0,
            Self::X86 => flags & 1,
            Self::Arm => !flags >> 29 & 1,
        }
    }
}

/// Evaluates a condition code of the recorded architecture: the low nibble of
/// the x86 `Jcc` opcodes, or the four condition bits of Arm.
#[inline]
pub fn condition(layout: FlagLayout, flags: u64, code: u8) -> bool {
    let bit = |index: u32| flags >> index & 1 != 0;
    let value = match layout {
        FlagLayout::None => return false,
        FlagLayout::X86 => {
            let (carry, parity, zero) = (bit(0), bit(2), bit(6));
            let (sign, overflow) = (bit(7), bit(11));
            match code >> 1 & 7 {
                0 => overflow,
                1 => carry,
                2 => zero,
                3 => carry || zero,
                4 => sign,
                5 => parity,
                6 => sign != overflow,
                _ => zero || sign != overflow,
            }
        }
        FlagLayout::Arm => {
            let (overflow, carry, zero, negative) = (bit(28), bit(29), bit(30), bit(31));
            match code >> 1 & 7 {
                0 => zero,
                1 => carry,
                2 => negative,
                3 => overflow,
                4 => carry && !zero,
                5 => negative == overflow,
                6 => negative == overflow && !zero,
                _ => return true,
            }
        }
    };
    value != (code & 1 != 0)
}

struct Outcome {
    result: u64,
    carry: bool,
    overflow: bool,
}

/// The flags after `op`, with the bits that it does not change from `old`.
#[inline(always)]
pub(super) fn after(op: Op, x: u64, y: u64, old: u64, width: Width, layout: FlagLayout) -> u64 {
    let bits = width.bits();
    let mask = u64::MAX >> (64 - bits);
    let (x, y) = (x & mask, y & mask);
    let top = |value: u64| value >> (bits - 1) & 1 != 0;
    let outcome = match op {
        Op::FlagsAdd | Op::FlagsIncrement | Op::FlagsAddCarry => {
            let carry = match op {
                Op::FlagsAddCarry => layout.carry(old),
                _ => 0,
            };
            let wide = u128::from(x) + u128::from(y) + u128::from(carry);
            let result = wide as u64 & mask;
            Outcome {
                result,
                carry: wide > u128::from(mask),
                overflow: top((x ^ result) & (y ^ result)),
            }
        }
        Op::FlagsSub | Op::FlagsDecrement | Op::FlagsSubBorrow => {
            let borrow = match op {
                Op::FlagsSubBorrow => layout.borrow(old),
                _ => 0,
            };
            let result = x.wrapping_sub(y).wrapping_sub(borrow) & mask;
            let borrowed = u128::from(x) < u128::from(y) + u128::from(borrow);
            Outcome {
                result,
                carry: borrowed != (layout == FlagLayout::Arm),
                overflow: top((x ^ y) & (x ^ result)),
            }
        }
        Op::FlagsShiftLeft
        | Op::FlagsShiftRight
        | Op::FlagsShiftRightSigned
        | Op::FlagsRotateLeft
        | Op::FlagsRotateRight => return shifted(op, x, y, old, bits),
        Op::FlagsMul => {
            let signed = |value: u64| i128::from((value << (64 - bits)) as i64 >> (64 - bits));
            let product = signed(x) * signed(y);
            let lost = product != signed(product as u64);
            let status = if lost { X86_CARRY | X86_OVERFLOW } else { 0 };
            return old & !(X86_CARRY | X86_OVERFLOW) | status;
        }
        _ => Outcome {
            result: x & y,
            carry: false,
            overflow: false,
        },
    };
    let negative = top(outcome.result);
    let zero = outcome.result == 0;
    if layout == FlagLayout::Arm {
        let status = u64::from(outcome.overflow) << 28
            | u64::from(outcome.carry) << 29
            | u64::from(zero) << 30
            | u64::from(negative) << 31;
        return old & !ARM_STATUS | status;
    }
    let half = op != Op::FlagsAnd && (x ^ y ^ outcome.result) >> 4 & 1 != 0;
    let keeps_carry = matches!(op, Op::FlagsIncrement | Op::FlagsDecrement);
    let carry = if keeps_carry {
        old & X86_CARRY != 0
    } else {
        outcome.carry
    };
    x86_status(old, outcome.result, bits, carry, half, outcome.overflow)
}

fn x86_status(old: u64, result: u64, bits: u32, carry: bool, half: bool, overflow: bool) -> u64 {
    old & !X86_STATUS
        | u64::from(carry)
        | u64::from((result as u8).count_ones() % 2 == 0) << 2
        | u64::from(half) << 4
        | u64::from(result == 0) << 6
        | (result >> (bits - 1) & 1) << 7
        | u64::from(overflow) << 11
}

/// x86 shifts and rotates. A count of zero changes no flag. The architecture
/// defines OF only for a count of one; for others a shift clears it here and a
/// rotate keeps it, as the emulator does.
fn shifted(op: Op, x: u64, count: u64, old: u64, bits: u32) -> u64 {
    let mask = u64::MAX >> (64 - bits);
    let count = (count & if bits == 64 { 63 } else { 31 }) as u32;
    if count == 0 {
        return old;
    }
    let top = |value: u64| value >> (bits - 1) & 1 != 0;
    match op {
        Op::FlagsShiftLeft => {
            let result = x << count & mask;
            let carry = count <= bits && x >> (bits - count) & 1 != 0;
            let overflow = count == 1 && top(result) != carry;
            x86_status(old, result, bits, carry, false, overflow)
        }
        Op::FlagsShiftRight => {
            let carry = x >> (count - 1) & 1 != 0;
            let overflow = count == 1 && top(x);
            x86_status(old, x >> count, bits, carry, false, overflow)
        }
        Op::FlagsShiftRightSigned => {
            let signed = (x << (64 - bits)) as i64 >> (64 - bits);
            let result = (signed >> count) as u64 & mask;
            let carry = signed >> (count - 1) & 1 != 0;
            x86_status(old, result, bits, carry, false, false)
        }
        _ => {
            let left = match op {
                Op::FlagsRotateLeft => count % bits,
                _ => (bits - count % bits) % bits,
            };
            let result = match left {
                0 => x,
                _ => (x << left | x >> (bits - left)) & mask,
            };
            let (carry, overflow) = match op {
                Op::FlagsRotateLeft => (result & 1 != 0, top(result) != (result & 1 != 0)),
                _ => (top(result), top(result) != (result >> (bits - 2) & 1 != 0)),
            };
            let old = old & !X86_CARRY | u64::from(carry);
            match count {
                1 => old & !X86_OVERFLOW | u64::from(overflow) << 11,
                _ => old,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn x86_addition_and_subtraction_flags() {
        let add = |x, y, width| after(Op::FlagsAdd, x, y, 0x202, width, FlagLayout::X86);
        // 0xff + 1 = 0: carry, half carry, zero, even parity.
        assert_eq!(add(0xff, 1, Width::W8), 0x202 | 0x55);
        // 0x7f + 1 overflows to a negative number.
        assert_eq!(add(0x7f, 1, Width::W8), 0x202 | 0x890);
        let sub = after(Op::FlagsSub, 0, 1, 0x202, Width::W64, FlagLayout::X86);
        assert_eq!(sub, 0x202 | 0x95);
    }

    #[test]
    fn increments_keep_the_carry() {
        let flags = after(
            Op::FlagsIncrement,
            u64::MAX,
            1,
            1,
            Width::W64,
            FlagLayout::X86,
        );
        assert_eq!(flags & 1, 1);
        assert_eq!(flags >> 6 & 1, 1);
    }

    #[test]
    fn arm_subtraction_sets_carry_without_borrow() {
        let sub = |x, y| after(Op::FlagsSub, x, y, 0, Width::W32, FlagLayout::Arm) >> 28;
        assert_eq!(sub(5, 5), 0b0110);
        assert_eq!(sub(4, 5), 0b1000);
        assert_eq!(sub(0x8000_0000, 1), 0b0011);
    }

    #[test]
    fn conditions_follow_both_layouts() {
        // Equal: x86 `E`, Arm `EQ`; and their inversions.
        assert!(condition(FlagLayout::X86, 1 << 6, 4));
        assert!(!condition(FlagLayout::X86, 1 << 6, 5));
        assert!(condition(FlagLayout::Arm, 1 << 30, 0));
        assert!(!condition(FlagLayout::Arm, 1 << 30, 1));
        // Both encodings of `always`.
        assert!(condition(FlagLayout::Arm, 0, 14));
        assert!(condition(FlagLayout::Arm, 0, 15));
    }

    #[test]
    fn shifts_by_every_count_do_not_overflow() {
        for op in [
            Op::FlagsShiftLeft,
            Op::FlagsShiftRight,
            Op::FlagsShiftRightSigned,
            Op::FlagsRotateLeft,
            Op::FlagsRotateRight,
        ] {
            for width in Width::ALL {
                for count in 0..=255 {
                    after(op, 0x8765_4321_8765_4321, count, 0, width, FlagLayout::X86);
                }
            }
        }
    }
}
