//! Evaluation of rules. A reader in another language must return the same bits.

use super::flags::{self, FlagLayout, condition};
use super::{Extend, IMMEDIATE, Op, Rule, Shift, Width};

#[inline(always)]
fn extend(value: u64, extend: Extend) -> u64 {
    match extend {
        Extend::None => value,
        Extend::Zero32 => u64::from(value as u32),
        Extend::Sign32 => value as i32 as u64,
        Extend::Zero16 => u64::from(value as u16),
        Extend::Sign16 => value as i16 as u64,
        Extend::Zero8 => u64::from(value as u8),
        Extend::Sign8 => value as i8 as u64,
        Extend::High8 => value >> 8 & 0xff,
    }
}

/// Shifts `value`. Right shifts and rotates of a 32-bit operation act on the
/// low 32 bits and take the amount modulo 32.
#[inline(always)]
fn shift(value: u64, shift: Shift, width: Width) -> u64 {
    if shift.amount == 0 {
        return value;
    }
    let amount = u32::from(shift.amount);
    let narrow = matches!(width, Width::W32 | Width::W32Signed);
    match shift.kind {
        0 => value << amount,
        1 if narrow => u64::from(value as u32 >> (amount & 31)),
        1 => value >> amount,
        2 if narrow => u64::from((value as i32 >> (amount & 31)) as u32),
        2 => (value as i64 >> amount) as u64,
        _ if narrow => u64::from((value as u32).rotate_right(amount)),
        _ => value.rotate_right(amount),
    }
}

/// Puts a result into the previous value of its cell.
#[inline(always)]
fn merge(value: u64, old: u64, width: Width) -> u64 {
    match width {
        Width::W64 => value,
        Width::W32 => u64::from(value as u32),
        Width::W16 => old & !0xffff | value & 0xffff,
        Width::W8 => old & !0xff | value & 0xff,
        Width::W8High => old & !0xff00 | (value & 0xff) << 8,
        Width::W32Signed => value as i32 as u64,
    }
}

/// Divides `x`, or `z:x` when `long`, by `y`.
fn divide(op: Op, x: u64, y: u64, z: u64, long: bool, width: Width) -> u64 {
    let bits = width.bits();
    let mask = u64::MAX >> (64 - bits);
    let (x, y, z) = (x & mask, y & mask, z & mask);
    if y == 0 {
        return 0;
    }
    if matches!(op, Op::Divide | Op::Remainder) {
        let dividend = u128::from(x) | u128::from(if long { z } else { 0 }) << bits;
        let divisor = u128::from(y);
        return match op {
            Op::Divide => (dividend / divisor) as u64,
            _ => (dividend % divisor) as u64,
        };
    }
    let signed = |value: u128, bits: u32| (value << (128 - bits)) as i128 >> (128 - bits);
    let dividend = match long {
        true => signed(u128::from(x) | u128::from(z) << bits, 2 * bits),
        false => signed(x.into(), bits),
    };
    let divisor = signed(y.into(), bits);
    match op {
        Op::DivideSigned => dividend.wrapping_div(divisor) as u64,
        _ => dividend.wrapping_rem(divisor) as u64,
    }
}

/// Moves the bits `first..=last` of `value` to the bottom, or, when `last` is
/// below `first`, the bits `0..=last` up by the operand size minus `first`.
/// The constant holds `first` in bits 0 to 5 and `last` in bits 8 to 13.
fn field(op: Op, value: u64, old: u64, constant: u64, width: Width) -> u64 {
    let size = if width == Width::W64 { 64 } else { 32 };
    let value = if size == 32 {
        u64::from(value as u32)
    } else {
        value
    };
    let first = (constant & 63) as u32;
    let last = (constant >> 8 & 63) as u32;
    let (bits, length, position) = if last >= first {
        (value >> first, last - first + 1, 0)
    } else {
        (value, last + 1, (size - first.min(size)) & 63)
    };
    let mask = u64::MAX >> (64 - length);
    match op {
        Op::Field => (bits & mask) << position,
        Op::FieldInsert => old & !(mask << position) | (bits & mask) << position,
        _ => (((bits << (64 - length)) as i64 >> (64 - length)) as u64) << position,
    }
}

fn double(op: Op, x: u64, y: u64) -> u64 {
    let (x, y) = (f64::from_bits(x), f64::from_bits(y));
    let value = match op {
        Op::AddDouble => x + y,
        Op::SubDouble => x - y,
        Op::MulDouble => x * y,
        _ => x / y,
    };
    double_bits(value)
}

/// The bits of a result. Hosts give different bits to a NaN, so every NaN has
/// those of the default NaN of Arm and RISC-V.
fn double_bits(value: f64) -> u64 {
    match value.is_nan() {
        true => 0x7ff8 << 48,
        false => value.to_bits(),
    }
}

fn singles(op: Op, x: u64, y: u64) -> u64 {
    let lane = |x: u32, y: u32| {
        let (x, y) = (f32::from_bits(x), f32::from_bits(y));
        let value = match op {
            Op::AddSingles => x + y,
            Op::SubSingles => x - y,
            _ => x * y,
        };
        // See `double_bits`.
        u64::from(match value.is_nan() {
            true => 0x7fc0 << 16,
            false => value.to_bits(),
        })
    };
    lane(x as u32, y as u32) | lane((x >> 32) as u32, (y >> 32) as u32) << 32
}

/// The value of `rule`.
///
/// `operands` are the cells before the instruction followed by the values that
/// it has produced so far, `old` is the previous value of the target and
/// `flags` that of the flags cell. Every operand of the rule must lie inside
/// `operands`; see [`Rule::reads_below`].
#[inline(always)]
pub fn evaluate(rule: &Rule, operands: &[u64], old: u64, flags: u64, layout: FlagLayout) -> u64 {
    // Two thirds of all values are copies, sums with a constant, or constants.
    if rule.op == Op::Add && rule.y == IMMEDIATE {
        let x = extend(operands[usize::from(rule.x)], rule.extend_x);
        return merge(x.wrapping_add(rule.constant), old, rule.width);
    }
    if rule.op == Op::Const {
        return rule.constant;
    }
    general(rule, operands, old, flags, layout)
}

fn general(rule: &Rule, operands: &[u64], old: u64, flags: u64, layout: FlagLayout) -> u64 {
    compute(rule, operands, old, flags, layout)
}

/// Like [`evaluate`], for loops over one rule. Where the operation is known, the
/// compiler keeps only what it needs.
#[inline(always)]
pub(super) fn compute(
    rule: &Rule,
    operands: &[u64],
    old: u64,
    flags: u64,
    layout: FlagLayout,
) -> u64 {
    let Rule {
        op,
        width,
        constant,
        ..
    } = *rule;
    let shape = op.shape();
    let x = match shape.x {
        true => extend(operands[usize::from(rule.x)], rule.extend_x),
        false => 0,
    };
    let y = match shape.y {
        true if rule.y == IMMEDIATE => constant,
        true => {
            let value = extend(operands[usize::from(rule.y)], rule.extend_y);
            shift(value, rule.shift_y, width)
        }
        false => 0,
    };
    let z = match shape.z {
        true => operands[usize::from(rule.z)],
        false => 0,
    };
    let addend = if rule.y == IMMEDIATE { 0 } else { constant };
    let amount = (y & if width == Width::W64 { 63 } else { 31 }) as u32;
    let narrow = matches!(width, Width::W32 | Width::W32Signed);
    let holds = || condition(layout, flags, constant as u8 & 15);
    let value = match op {
        Op::Stored | Op::Memory => 0,
        Op::Const => return constant,
        Op::Add => x.wrapping_add(y).wrapping_add(addend),
        Op::Sub => x.wrapping_sub(y).wrapping_add(addend),
        Op::SubReverse => y.wrapping_sub(x),
        Op::And => x & y,
        Op::Or => x | y,
        Op::Xor => x ^ y,
        Op::AndNot => x & !y,
        Op::Mul => x.wrapping_mul(y),
        Op::MulHigh if narrow => u64::from(x as u32) * u64::from(y as u32) >> 32,
        Op::MulHighSigned if narrow => (i64::from(x as i32) * i64::from(y as i32) >> 32) as u64,
        Op::MulHigh => (u128::from(x) * u128::from(y) >> 64) as u64,
        Op::MulHighSigned => (i128::from(x as i64) * i128::from(y as i64) >> 64) as u64,
        Op::MulAdd => z.wrapping_add(x.wrapping_mul(y)),
        Op::MulSub => z.wrapping_sub(x.wrapping_mul(y)),
        Op::ShiftLeft => x << amount,
        Op::ShiftRight => x >> amount,
        Op::ShiftRightSigned => (x as i64 >> amount) as u64,
        Op::RotateLeft if narrow => u64::from((x as u32).rotate_left(amount)),
        Op::RotateLeft => x.rotate_left(amount),
        Op::RotateRight if narrow => u64::from((x as u32).rotate_right(amount)),
        Op::RotateRight => x.rotate_right(amount),
        Op::Divide | Op::DivideSigned | Op::Remainder | Op::RemainderSigned => {
            divide(op, x, y, z, constant & 1 != 0, width)
        }
        Op::Field | Op::FieldSigned | Op::FieldInsert => field(op, x, old, constant, width),
        Op::Extract if narrow => (x << 32 | u64::from(y as u32)) >> (constant & 31),
        Op::Extract => ((u128::from(x) << 64 | u128::from(y)) >> (constant & 63)) as u64,
        Op::Select => {
            if holds() {
                x
            } else {
                y
            }
        }
        Op::SelectIncrement => {
            if holds() {
                x
            } else {
                y.wrapping_add(1)
            }
        }
        Op::Condition => u64::from(holds()),
        Op::AddCarry => x.wrapping_add(y).wrapping_add(layout.carry(flags)),
        Op::SubBorrow => x.wrapping_sub(y).wrapping_sub(layout.borrow(flags)),
        Op::SwapBytes if narrow => u64::from((x as u32).swap_bytes()),
        Op::SwapBytes => x.swap_bytes(),
        Op::TrailingZeros if narrow => u64::from((x as u32).trailing_zeros()),
        Op::TrailingZeros => u64::from(x.trailing_zeros()),
        Op::LeadingZeros if narrow => u64::from((x as u32).leading_zeros()),
        Op::LeadingZeros => u64::from(x.leading_zeros()),
        Op::Less => u64::from((x as i64) < y as i64),
        Op::Below => u64::from(x < y),
        Op::Halves => {
            let low = x >> (32 * (constant & 1)) & 0xffff_ffff;
            let high = y >> (32 * (constant >> 1 & 1)) & 0xffff_ffff;
            low | high << 32
        }
        Op::AddHalves => {
            let low = (x as u32).wrapping_add(y as u32);
            let high = ((x >> 32) as u32).wrapping_add((y >> 32) as u32);
            u64::from(low) | u64::from(high) << 32
        }
        Op::AddDouble | Op::SubDouble | Op::MulDouble | Op::DivDouble => double(op, x, y),
        Op::FusedDouble => {
            let sign = |value: u64, bit: u32| f64::from_bits(value ^ (constant >> bit & 1) << 63);
            let product = sign(x, 0).mul_add(f64::from_bits(y), sign(z, 1));
            double_bits(product)
        }
        Op::AddSingles | Op::SubSingles | Op::MulSingles => singles(op, x, y),
        Op::FlagsIncrement | Op::FlagsDecrement => {
            return flags::after(op, x, 1, old, width, layout);
        }
        Op::FlagsConditional => {
            if !holds() {
                // Bits 4 to 7 of the constant are the flags N, Z, C and V.
                return old & !0xf000_0000 | (constant >> 4 & 15) << 28;
            }
            let op = match constant >> 8 & 1 {
                0 => Op::FlagsAdd,
                _ => Op::FlagsSub,
            };
            // Bit 9 selects the immediate operand in bits 16 to 20.
            let y = match constant >> 9 & 1 {
                0 => y,
                _ => constant >> 16 & 31,
            };
            return flags::after(op, x, y, old, width, layout);
        }
        _ => return flags::after(op, x, y, old, width, layout),
    };
    merge(value, old, width)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(rule: Rule, operands: &[u64]) -> u64 {
        evaluate(&rule, operands, operands[0], 0, FlagLayout::Arm)
    }

    fn binary(op: Op, width: Width) -> Rule {
        Rule {
            op,
            width,
            x: 0,
            y: 1,
            ..Rule::default()
        }
    }

    #[test]
    fn a_narrow_result_can_keep_its_sign() {
        let operands = [0x7fff_ffff, 1];
        let sum = value(binary(Op::Add, Width::W32Signed), &operands);
        assert_eq!(sum, 0xffff_ffff_8000_0000);
        let high = value(binary(Op::MulHigh, Width::W32), &[1 << 31, 6]);
        assert_eq!(high, 3);
    }

    #[test]
    fn narrow_results_follow_their_merge_rule() {
        let operands = [0xffff_ffff_ffff_fff0, 0x20];
        let sum = |width| value(binary(Op::Add, width), &operands);
        assert_eq!(sum(Width::W64), 0x10);
        assert_eq!(sum(Width::W32), 0x10);
        assert_eq!(sum(Width::W16), 0xffff_ffff_ffff_0010);
        assert_eq!(sum(Width::W8), 0xffff_ffff_ffff_ff10);
        assert_eq!(sum(Width::W8High), 0xffff_ffff_ffff_10f0);
    }

    #[test]
    fn shifted_operands_match_the_instructions() {
        let rule = |kind, amount, width| Rule {
            shift_y: Shift { kind, amount },
            ..binary(Op::Xor, width)
        };
        let operands = [0, 0x8000_0001];
        assert_eq!(value(rule(3, 1, Width::W32), &operands), 0xc000_0000);
        assert_eq!(value(rule(2, 1, Width::W32), &operands), 0xc000_0000);
        assert_eq!(value(rule(1, 1, Width::W32), &operands), 0x4000_0000);
        assert_eq!(value(rule(0, 1, Width::W32), &operands), 2);
    }

    #[test]
    fn fields_move_in_both_directions() {
        let rule = |op, first: u64, last: u64| Rule {
            op,
            constant: first | last << 8,
            ..Rule::default()
        };
        // UBFX x, #8, #8 and LSL x, #8.
        assert_eq!(value(rule(Op::Field, 8, 15), &[0x1234]), 0x12);
        assert_eq!(value(rule(Op::Field, 56, 55), &[0x1234]), 0x12_3400);
        // SXTB.
        assert_eq!(value(rule(Op::FieldSigned, 0, 7), &[0x80]), !0x7f);
        // BFI x, x, #8, #8.
        assert_eq!(value(rule(Op::FieldInsert, 56, 7), &[0x1234]), 0x3434);
    }

    #[test]
    fn divisions_use_the_long_dividend_on_request() {
        let rule = |op, width, long| Rule {
            z: 2,
            constant: long,
            ..binary(op, width)
        };
        // 0x1_0000_0005 / 16 with the upper half in the third operand.
        let operands = [5, 16, 1];
        assert_eq!(
            value(rule(Op::Divide, Width::W32, 1), &operands),
            0x1000_0000
        );
        assert_eq!(value(rule(Op::Remainder, Width::W32, 1), &operands), 5);
        assert_eq!(value(rule(Op::Divide, Width::W32, 0), &operands), 0);
        // -7 / 2 rounds towards zero.
        let operands = [-7i64 as u64, 2, u64::MAX];
        for long in 0..2 {
            assert_eq!(
                value(rule(Op::DivideSigned, Width::W64, long), &operands),
                -3i64 as u64
            );
            assert_eq!(
                value(rule(Op::RemainderSigned, Width::W64, long), &operands),
                -1i64 as u64
            );
        }
        // Division by zero, and the quotient that does not fit.
        assert_eq!(value(rule(Op::Divide, Width::W64, 0), &[1, 0, 0]), 0);
        let least = 1u64 << 63;
        assert_eq!(
            value(rule(Op::DivideSigned, Width::W64, 0), &[least, u64::MAX, 0]),
            least
        );
    }

    #[test]
    fn hostile_rules_do_not_panic() {
        let operands = [u64::MAX, 0, 1 << 63, 0x8000_0000];
        for code in 0..super::super::OPS {
            for width in Width::ALL {
                for constant in [0, 1, 63, 0x3f3f, 0x3f00, u64::MAX, 0x003f] {
                    for kind in 0..4 {
                        for y in [1, 2, IMMEDIATE] {
                            let rule = Rule {
                                op: Op::from_code(code).unwrap(),
                                width,
                                x: 3,
                                y,
                                z: 2,
                                constant,
                                shift_y: Shift { kind, amount: 63 },
                                ..Rule::default()
                            };
                            for layout in [FlagLayout::None, FlagLayout::X86, FlagLayout::Arm] {
                                evaluate(&rule, &operands, 0, u64::MAX, layout);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_nan_has_the_same_bits() {
        let nan = 0xfff8_0000_0000_1234;
        for operands in [[0, 0], [nan, 0], [0, nan], [nan, !0]] {
            for op in [Op::DivDouble, Op::MulDouble] {
                let quotient = value(binary(op, Width::W64), &operands);
                let zeros = operands == [0, 0] && op == Op::MulDouble;
                assert_eq!(quotient, if zeros { 0 } else { 0x7ff8 << 48 });
            }
        }
        let one = 1f64.to_bits();
        assert_eq!(value(binary(Op::DivDouble, Width::W64), &[one, one]), one);
        let infinity = 0x7f80_0000_7f80_0000;
        let zero_and_one = u64::from(1f32.to_bits()) << 32;
        assert_eq!(
            value(
                binary(Op::MulSingles, Width::W64),
                &[infinity, zero_and_one]
            ),
            0x7f80_0000_7fc0_0000
        );
    }
}
