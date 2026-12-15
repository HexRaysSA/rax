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

use crate::config::Aarch32Isa;

/// Intel PXA27x Wireless MMX v1 Coprocessor ID (`wCID`).
pub const WCID_IWMMXT_V1: u32 = 0x6905_1000;
/// Intel PXA3xx / Marvell Wireless MMX v2 Coprocessor ID (`wCID`).
pub const WCID_IWMMXT_V2: u32 = 0x5605_2010;

/// `CPAR` (`CP15 c15, c1, 0`) implemented bitmask (`CP0..CP13`).
pub const CPAR_MASK: u32 = 0x0000_3FFF;
/// `CPAR` bit 0: enables `CP0` (XScale `acc0` and `iwMMXt` data plane).
pub const CPAR_CP0: u32 = 1 << 0;
/// `CPAR` bit 1: enables `CP1` (`iwMMXt` control registers and word/doubleword memory plane).
pub const CPAR_CP1: u32 = 1 << 1;

/// `wCon` bit 0 (`CUP`): Co-processor Update — set whenever `wR0..wR15`, `wCASF`, or `wCSSF` changes.
pub const WCON_CUP: u32 = 1 << 0;
/// `wCon` bit 1 (`MUP`): Mask/Control Update — set whenever `wCGR0..wCGR3` changes.
pub const WCON_MUP: u32 = 1 << 1;

/// XScale and Wireless MMX (`iwMMXt` / `iwMMXt2`) architectural state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct XscaleState {
    /// CP15 `(15, 0, 1, 0)` Coprocessor Access Register (`CPAR`, `bits[13:0]`).
    pub cpar: u32,
    /// XScale CP15 `(1, 0, 0, 1)` Auxiliary Control Register (`bits[1:0]`).
    pub aux_cr: u32,
    /// 16 x 64-bit Wireless MMX SIMD data registers `wR0..wR15`.
    /// On plain XScale (`!has_iwmmxt()`), `wr[0]` stores the 40-bit signed `acc0` accumulator
    /// sign-extended from bit 39 into bits `[63:40]`.
    pub wr: [u64; 16],
    /// `wCID` (`CRn = 0`, read-only): Wireless MMX Coprocessor ID Register.
    pub wcid: u32,
    /// `wCon` (`CRn = 1`, RW `bits[1:0]`): Control Register (`CUP`, `MUP`).
    pub wcon: u32,
    /// `wCSSF` (`CRn = 2`, RW `bits[7:0]`): Carry / Saturation Sticky Flags.
    pub wcssf: u32,
    /// `wCASF` (`CRn = 3`, RW 32-bit): Arithmetic Status Flags (8 x 4-bit `{N, Z, C, V}` nibbles).
    pub wcasf: u32,
    /// `wCGR0..wCGR3` (`CRn = 8..=11`, RW 32-bit): Control General Purpose Registers.
    pub wcgr: [u32; 4],
}

impl Default for XscaleState {
    fn default() -> Self {
        Self::new_for_isa(Aarch32Isa::Xscale)
    }
}

impl XscaleState {
    /// Reset state for the selected [`Aarch32Isa`].
    #[inline]
    pub const fn new_for_isa(isa: Aarch32Isa) -> Self {
        let wcid = match isa {
            Aarch32Isa::Iwmmxt => WCID_IWMMXT_V1,
            Aarch32Isa::Iwmmxt2 => WCID_IWMMXT_V2,
            _ => 0,
        };
        Self {
            cpar: 0,
            aux_cr: 0,
            wr: [0; 16],
            wcid,
            wcon: 0,
            wcssf: 0,
            wcasf: 0,
            wcgr: [0; 4],
        }
    }

    /// Validate read-only identity, control widths and the plain XScale
    /// accumulator representation before publishing a saved register bank.
    pub fn validate_saved(&self, isa: Aarch32Isa) -> Result<(), &'static str> {
        let mut allowed = Self::new_for_isa(isa);
        if self.wcid != allowed.wcid
            || self.cpar & !CPAR_MASK != 0
            || self.aux_cr & !3 != 0
            || self.wcon & !3 != 0
            || self.wcssf & !0xff != 0
        {
            return Err("invalid XScale register identity or control bits");
        }
        if isa == Aarch32Isa::Xscale {
            allowed.cpar = self.cpar;
            allowed.aux_cr = self.aux_cr;
            allowed.wr[0] = sign_extend_40(self.wr[0]);
            if *self != allowed {
                return Err("invalid XScale accumulator or unavailable iwMMXt state");
            }
        }
        Ok(())
    }

    /// Returns `true` when all XScale/`iwMMXt` registers match their reset defaults for `isa`.
    #[inline]
    pub fn is_reset_default(&self, isa: Aarch32Isa) -> bool {
        *self == Self::new_for_isa(isa)
    }

    /// Returns `true` when `CPAR[0]` enables `CP0`.
    #[inline]
    pub const fn cp0_enabled(&self) -> bool {
        (self.cpar & CPAR_CP0) != 0
    }

    /// Returns `true` when `CPAR[1]` enables `CP1`.
    #[inline]
    pub const fn cp1_enabled(&self) -> bool {
        (self.cpar & CPAR_CP1) != 0
    }

    /// Returns `true` when both `CP0` and `CP1` are enabled in `CPAR` (required for `iwMMXt`).
    #[inline]
    pub const fn iwmmxt_enabled(&self) -> bool {
        (self.cpar & (CPAR_CP0 | CPAR_CP1)) == (CPAR_CP0 | CPAR_CP1)
    }

    #[inline]
    pub(crate) fn mark_cup(&mut self) {
        self.wcon |= WCON_CUP;
    }

    #[inline]
    pub(crate) fn mark_mup(&mut self) {
        self.wcon |= WCON_MUP;
    }
}

/// Sign-extend a 40-bit signed XScale `acc0` value (`bit 39`) into `u64`.
#[inline]
pub(crate) const fn sign_extend_40(val: u64) -> u64 {
    (((val << 24) as i64) >> 24) as u64
}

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
