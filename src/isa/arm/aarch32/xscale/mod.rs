//! Intel XScale (`CP0` 40-bit `acc0` + `CP15 c15, c1, 0` `CPAR`) and Intel / Marvell
//! Wireless MMX (`iwMMXt` v1 & `iwMMXt2` v2) 64-bit packed SIMD coprocessor (`CP0` / `CP1`).
//!
//! Normative references:
//! - *Intel XScale Core Developer's Manual* (`273473-002`): 40-bit signed `acc0` DSP (`MAR`, `MRA`,
//!   `MIA`, `MIAPH`, `MIA<x><y>`) and CP15 Coprocessor Access Register (`CPAR`, `bits[13:0]`).
//! - *Intel Wireless MMX Technology Developer Guide* (`251793-002`) & Marvell WMMX2:
//!   64-bit data registers `wR0..wR15` (`wR0` aliases `acc0`), control registers `wCID`,
//!   `wCon`, `wCSSF`, `wCASF`, `wCGR0..wCGR3`, and `CP0`/`CP1` transfers, loads/stores,
//!   packed ALU/shift/pack/unpack, and multiply-accumulate / Q15 instructions.

pub mod acc0;
pub mod iwmmxt_alu;
pub mod iwmmxt_mac;
pub mod iwmmxt_mem;
pub mod iwmmxt_regs;
#[cfg(test)]
mod tests;

pub use rax_model_arm::aarch32::xscale::*;

/// Encode a 4-bit `{N, Z, C, V}` nibble for `wCASF`.
#[inline]
pub(crate) const fn nzcv_nibble(n: bool, z: bool, c: bool, v: bool) -> u32 {
    ((n as u32) << 3) | ((z as u32) << 2) | ((c as u32) << 1) | (v as u32)
}

/// Compute `wCASF` from 8 byte lanes' `(N, Z, C, V)` flags.
#[inline]
pub(crate) fn pack_wcasf_b(nibbles: [u32; 8]) -> u32 {
    let mut out = 0u32;
    for (i, &nib) in nibbles.iter().enumerate() {
        out |= (nib & 0xF) << (i * 4);
    }
    out
}

/// Compute `wCASF` from 4 halfword lanes' `(N, Z, C, V)` flags (placed in nibbles `1, 3, 5, 7`).
#[inline]
pub(crate) fn pack_wcasf_h(nibbles: [u32; 4]) -> u32 {
    let mut out = 0u32;
    for (h, &nib) in nibbles.iter().enumerate() {
        out |= (nib & 0xF) << ((2 * h + 1) * 4);
    }
    out
}

/// Compute `wCASF` from 2 word lanes' `(N, Z, C, V)` flags (placed in nibbles `3, 7`).
#[inline]
pub(crate) fn pack_wcasf_w(nibbles: [u32; 2]) -> u32 {
    ((nibbles[0] & 0xF) << 12) | ((nibbles[1] & 0xF) << 28)
}

/// Compute `wCASF` for a 64-bit operation (placed in top nibble `7`, bits `[31:28]`).
#[inline]
pub(crate) const fn pack_wcasf_d(nib: u32) -> u32 {
    (nib & 0xF) << 28
}
