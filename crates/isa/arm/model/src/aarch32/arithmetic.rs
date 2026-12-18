//! Integer flags, shifts and immediate expansion shared by AArch32 and SMIR.

use crate::decoder::ShiftType;

/// Compute N (Negative) flag from 32-bit result.
#[inline]
pub fn compute_n_flag(result: u32) -> bool {
    (result >> 31) != 0
}

/// Compute Z (Zero) flag from 32-bit result.
#[inline]
pub fn compute_z_flag(result: u32) -> bool {
    result == 0
}

/// Add with carry, returning (result, carry_out, overflow).
///
/// This is the fundamental arithmetic operation for ARM. It handles:
/// - ADD: add_with_carry(x, y, 0)
/// - ADC: add_with_carry(x, y, C)
/// - SUB: add_with_carry(x, !y, 1)
/// - SBC: add_with_carry(x, !y, C)
/// - RSB: add_with_carry(!x, y, 1)
/// - RSC: add_with_carry(!x, y, C)
/// - CMP: add_with_carry(x, !y, 1) (discard result, keep flags)
/// - CMN: add_with_carry(x, y, 0) (discard result, keep flags)
///
/// # Implementation
///
/// ```text
/// unsigned_sum = x + y + carry_in
/// signed_sum = (x as i32) + (y as i32) + carry_in
/// result = unsigned_sum & 0xFFFFFFFF
/// carry_out = (result != unsigned_sum)  // overflow in unsigned domain
/// overflow = (result as i32 != signed_sum)  // overflow in signed domain
/// ```
#[inline]
pub fn add_with_carry(x: u32, y: u32, carry_in: u32) -> (u32, bool, bool) {
    let unsigned_sum = (x as u64) + (y as u64) + (carry_in as u64);
    let signed_sum = (x as i32 as i64) + (y as i32 as i64) + (carry_in as i64);
    let result = unsigned_sum as u32;

    let carry_out = result as u64 != unsigned_sum;
    let overflow = result as i32 as i64 != signed_sum;

    (result, carry_out, overflow)
}

/// Sign-extend a value from `from_bits` to 32 bits.
#[inline]
pub fn sign_extend(value: u32, from_bits: u32) -> u32 {
    if from_bits == 0 {
        return 0;
    }
    if from_bits >= 32 {
        return value;
    }

    let sign_bit = 1u32 << (from_bits - 1);
    if (value & sign_bit) != 0 {
        value | !((1u32 << from_bits) - 1)
    } else {
        value
    }
}

/// Convert u32 to i32 (two's complement interpretation).
#[inline]
pub fn sint32(x: u32) -> i32 {
    x as i32
}

// =============================================================================
// Shift Operations with Carry
// =============================================================================

/// Perform shift operation with carry output.
///
/// Returns (result, carry_out).
///
/// # Shift Types
///
/// - **LSL (Logical Shift Left)**: Shifts bits left, fills with zeros.
///   Carry out is the last bit shifted out (bit 32-amount).
///
/// - **LSR (Logical Shift Right)**: Shifts bits right, fills with zeros.
///   Carry out is the last bit shifted out (bit amount-1).
///
/// - **ASR (Arithmetic Shift Right)**: Shifts bits right, fills with sign bit.
///   Carry out is the last bit shifted out (bit amount-1).
///
/// - **ROR (Rotate Right)**: Rotates bits right.
///   Carry out is bit 31 of result.
///
/// - **RRX (Rotate Right with Extend)**: 33-bit rotate through carry.
///   `Result[31]` = carry_in, `Result[30:0]` = `value[31:1]`.
///   Carry out is `value[0]`.
///
/// # Special Cases
///
/// - Amount = 0: Return value unchanged, carry_out = carry_in
/// - LSL by 32: Result = 0, carry_out = `value[0]`
/// - LSR/ASR by 32: Result = 0 (LSR) or all sign bits (ASR), carry_out = `value[31]`
pub fn shift_c(value: u32, shift_type: ShiftType, amount: u32, carry_in: bool) -> (u32, bool) {
    if amount == 0 {
        return (value, carry_in);
    }

    match shift_type {
        ShiftType::LSL => {
            if amount >= 32 {
                let carry = if amount == 32 {
                    (value & 1) != 0
                } else {
                    false
                };
                (0, carry)
            } else {
                let extended = (value as u64) << amount;
                let carry = ((extended >> 32) & 1) != 0;
                (extended as u32, carry)
            }
        }
        ShiftType::LSR => {
            if amount >= 32 {
                let carry = if amount == 32 {
                    (value >> 31) != 0
                } else {
                    false
                };
                (0, carry)
            } else {
                let carry = ((value >> (amount - 1)) & 1) != 0;
                (value >> amount, carry)
            }
        }
        ShiftType::ASR => {
            if amount >= 32 {
                let sign = (value >> 31) != 0;
                let result = if sign { 0xFFFFFFFF } else { 0 };
                (result, sign)
            } else {
                let carry = ((value >> (amount - 1)) & 1) != 0;
                let result = ((value as i32) >> amount) as u32;
                (result, carry)
            }
        }
        ShiftType::ROR => {
            let m = amount % 32;
            let result = if m == 0 { value } else { value.rotate_right(m) };
            let carry = (result >> 31) != 0;
            (result, carry)
        }
        ShiftType::RRX => {
            // 33-bit rotate: carry_in -> bit 31, bit 0 -> carry_out
            let carry = (value & 1) != 0;
            let result = (value >> 1) | (if carry_in { 1 << 31 } else { 0 });
            (result, carry)
        }
    }
}

/// Perform shift without carry (for cases where carry is not needed).
#[inline]
pub fn shift(value: u32, shift_type: ShiftType, amount: u32, carry_in: bool) -> u32 {
    shift_c(value, shift_type, amount, carry_in).0
}

/// Decode immediate shift encoding from instruction.
///
/// In ARM encoding, shift type is 2 bits and imm5 is 5 bits:
/// - Type 00 (LSL): shift_n = imm5
/// - Type 01 (LSR): shift_n = if imm5 == 0 then 32 else imm5
/// - Type 10 (ASR): shift_n = if imm5 == 0 then 32 else imm5
/// - Type 11: if imm5 == 0 then RRX else ROR(imm5)
pub fn decode_imm_shift(shift_type_bits: u8, imm5: u8) -> (ShiftType, u8) {
    match shift_type_bits {
        0b00 => (ShiftType::LSL, imm5),
        0b01 => (ShiftType::LSR, if imm5 == 0 { 32 } else { imm5 }),
        0b10 => (ShiftType::ASR, if imm5 == 0 { 32 } else { imm5 }),
        0b11 => {
            if imm5 == 0 {
                (ShiftType::RRX, 1)
            } else {
                (ShiftType::ROR, imm5)
            }
        }
        _ => unreachable!(),
    }
}

/// Expand modified immediate constant (ARM encoding).
///
/// ARM uses a 12-bit immediate encoding: 4-bit rotation + 8-bit immediate.
/// Result = ROR(imm8, rotation * 2)
///
/// Returns (expanded_value, carry_out).
pub fn expand_imm_c(imm12: u32, carry_in: bool) -> (u32, bool) {
    let unrotated = imm12 & 0xFF;
    let rotation = ((imm12 >> 8) & 0xF) * 2;

    if rotation == 0 {
        (unrotated, carry_in)
    } else {
        let result = unrotated.rotate_right(rotation);
        let carry = (result >> 31) != 0;
        (result, carry)
    }
}
