//! Coefficients of the estimates of x86-64 guests for the native code of both
//! hosts.

use crate::interpret::{
    X86_EXP2_COEFFICIENTS, X86_RCP14_COEFFICIENTS, X86_RCP28_COEFFICIENTS,
    X86_RSQRT14_COEFFICIENTS, X86_RSQRT28_COEFFICIENTS,
};
use rax_smir::abi::aarch64::x86_guest::{X86A64EstimateTable, X86A64ExtState};

/// Coefficients for `VRCP14`, `VRSQRT14`, `VEXP2`, `VRCP28` and `VRSQRT28` in native
/// code. On AArch64 hosts, the address belongs in `X86A64ExtState::estimate_table`.
/// Regions of x86-64 hosts contain the address.
pub static X86_ESTIMATE_TABLE: X86A64EstimateTable = estimate_table();

const fn estimate_table() -> X86A64EstimateTable {
    let mut table = [0; X86A64ExtState::ESTIMATE_WORDS];
    let mut index = 0;
    while index < 64 {
        let (slope, offset) = X86_RCP14_COEFFICIENTS[index];
        table[index] = (slope | (2 * offset) << 10) as u32;
        // The interpreter has the parity of the unbiased exponent in bit 0 of
        // the index. The bias is odd.
        let is_odd = index >> 5 == 0;
        let (slope, offset) = X86_RSQRT14_COEFFICIENTS[2 * (index & 31) + is_odd as usize];
        table[X86A64ExtState::ESTIMATE_ROOT_ENTRY + index] = (slope | offset << 10) as u32;
        index += 1;
    }

    // The scales of the interpreter, which uses 53 fraction bits as well.
    let mut index = 0;
    while index < X86_EXP2_COEFFICIENTS.len() {
        let (a, b, c) = X86_EXP2_COEFFICIENTS[index];
        let first = X86A64ExtState::ESTIMATE_POWER_ENTRY + 4 * index;
        set_quadratic_function(&mut table, first, a << 24, (b << 9) as i32, (c << 9) as i32);
        index += 1;
    }
    let first = X86A64ExtState::ESTIMATE_RECIPROCAL28_ENTRY;
    set_approx28_functions(&mut table, first, &X86_RCP28_COEFFICIENTS);
    let first = X86A64ExtState::ESTIMATE_ROOT28_ENTRY;
    set_approx28_functions(&mut table, first, &X86_RSQRT28_COEFFICIENTS);
    table
}

const fn set_approx28_functions(
    table: &mut X86A64EstimateTable,
    first: usize,
    coefficients: &[(u64, u64, u64)],
) {
    let mut index = 0;
    while index < coefficients.len() {
        let (a, b, c) = coefficients[index];
        let b = (b as i32 - 0x40_0000) << 3;
        set_quadratic_function(table, first + 4 * index, a << 20, b, (c << 3) as i32);
        index += 1;
    }
}

const fn set_quadratic_function(
    table: &mut X86A64EstimateTable,
    first: usize,
    a: u64,
    b: i32,
    c: i32,
) {
    table[first] = a as u32;
    table[first + 1] = (a >> 32) as u32;
    table[first + 2] = b as u32;
    table[first + 3] = c as u32;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Native code takes the position of the leading bit for granted. Reciprocals
    /// are at least 1/2 and less than one. Powers are less than two, and at least
    /// one after the rounding to 24 bits.
    #[test]
    fn quadratic_functions_keep_the_position_of_the_leading_bit() {
        const ONE: i64 = 1 << 53;
        /// Half of the distance between one and the number of 24 bits below it.
        const ROUNDED_UP: i64 = 1 << 28;
        const LAST_POSITION: i64 = (1 << 22) - 1;
        let powers = X86A64ExtState::ESTIMATE_POWER_ENTRY;
        let reciprocals = X86A64ExtState::ESTIMATE_RECIPROCAL28_ENTRY;
        let mut functions = 0;
        for (entries, range) in [
            (
                &X86_ESTIMATE_TABLE[powers..reciprocals],
                ONE - ROUNDED_UP..2 * ONE - ROUNDED_UP,
            ),
            (&X86_ESTIMATE_TABLE[reciprocals..], ONE / 2..ONE),
        ] {
            for entry in entries.chunks_exact(4) {
                functions += 1;
                let constant = i64::from(entry[0]) | i64::from(entry[1]) << 32;
                let linear = i64::from(entry[2] as i32);
                let quadratic = i64::from(entry[3] as i32);
                // From one position to the next, the scaled square grows by at
                // most one. So the function is monotonic, and its values are
                // between those at both ends.
                assert!(linear.abs() > quadratic.abs(), "{entry:x?}");
                for position in [0, LAST_POSITION] {
                    let square = position * position >> 24;
                    let value = constant + linear * position + quadratic * square;
                    assert!(range.contains(&value), "{entry:x?}: {value:#x}");
                }
            }
        }
        assert_eq!(functions, 64 + 256 + 512);
    }
}
