//! NZCV in its slot of the guest state.
//!
//! The runtime and all callbacks use the architectural form, with N to V in bits
//! 31 to 28. Linked regions keep NZCV as LAHF and SETO produce it after a
//! comparison, because comparisons store it far more often than anything needs it.
//! They convert it where the runtime enters, where they return, and around
//! callbacks that access the guest state.

use crate::ir::types::{Condition, DispSize, OpWidth};
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::{BitTestRegOp, X86Cond};

use super::flags::FlagForm;
use super::{A64_NZCV_OFFSET, ACC, Aarch64X86_64Lowerer, NZCV_C, NZCV_N, NZCV_V, NZCV_Z, STATE};

/// SF, ZF and CF in `EAX` after LAHF, and OF after SETO AL.
///
/// N, Z, the complement of C, and V have the same places in the slot of a linked
/// region. Its other bits are undefined, except bits 7 to 1, which are zero.
const CAPTURED_N: u32 = 15;
const CAPTURED_Z: u32 = 14;
const CAPTURED_C: u32 = 8;
const CAPTURED_V: u32 = 0;
const CAPTURED: i64 = 1 << CAPTURED_N | 1 << CAPTURED_Z | 1 << CAPTURED_C | 1 << CAPTURED_V;
/// The bit that is set if C is clear.
const BORROW: i64 = 1 << CAPTURED_C;

const ARCHITECTURAL: i64 = NZCV_N | NZCV_Z | NZCV_C | NZCV_V;

/// x86 ALU digit of CMP.
const CMP_DIGIT: u8 = 7;

/// A value that stands for the NZCV of comparison `index` in a slot with the captured
/// form, see [`flag_plan`](super::flag_plan). NZCV itself has zeros in bits 7 to 1.
fn marker(index: usize) -> i64 {
    2 * (index as i64 + 1)
}

/// Position in the captured form of bit `bit` in the architectural form.
fn captured_position(bit: u32) -> u32 {
    match bit {
        31 => CAPTURED_N,
        30 => CAPTURED_Z,
        29 => CAPTURED_C,
        _ => CAPTURED_V,
    }
}

/// The bits of NZCV that a single test finds out `cond` with, and the x86
/// condition for it after TEST.
fn single_bit(cond: Condition) -> Option<(i64, X86Cond)> {
    Some(match cond {
        Condition::Eq => (NZCV_Z, X86Cond::Ne),
        Condition::Ne => (NZCV_Z, X86Cond::E),
        Condition::Uge => (NZCV_C, X86Cond::Ne),
        Condition::Ult => (NZCV_C, X86Cond::E),
        Condition::Negative => (NZCV_N, X86Cond::Ne),
        Condition::Positive => (NZCV_N, X86Cond::E),
        Condition::Overflow => (NZCV_V, X86Cond::Ne),
        Condition::NoOverflow => (NZCV_V, X86Cond::E),
        _ => return None,
    })
}

impl Aarch64X86_64Lowerer {
    /// Whether the slot holds the captured form.
    pub(super) fn captures_nzcv(&self) -> bool {
        self.linked.is_some() && self.host.lahf
    }

    /// How RFLAGS has to represent NZCV when LAHF copies it for the slot.
    fn slot_form(&self) -> FlagForm {
        if self.captures_nzcv() {
            FlagForm::Borrow
        } else {
            FlagForm::Carry
        }
    }

    /// Position in the slot of bit `bit` in the architectural form.
    fn nzcv_position(&self, bit: u32) -> u32 {
        if self.captures_nzcv() {
            captured_position(bit)
        } else {
            bit
        }
    }

    /// What the slot holds for the architectural value `nzcv`.
    pub(super) fn nzcv_slot_value(&self, nzcv: i64) -> i64 {
        let value = (28..32)
            .filter(|bit| nzcv >> bit & 1 != 0)
            .fold(0, |value, bit| value | 1 << self.nzcv_position(bit));
        if self.captures_nzcv() {
            value ^ BORROW
        } else {
            value
        }
    }

    /// Store the constant `nzcv`, given in the architectural form. RFLAGS keeps
    /// its value.
    pub(super) fn emit_store_constant_nzcv(&mut self, nzcv: i64) {
        let value = self.nzcv_slot_value(nzcv);
        self.asm().emit_mov_mi_disp(
            STATE,
            A64_NZCV_OFFSET,
            DispSize::Auto,
            i64::from(value as i32),
            OpWidth::W32,
        );
    }

    /// Store the marker of comparison `index` instead of NZCV. RFLAGS keeps its value.
    pub(super) fn emit_store_marker(&mut self, index: usize) {
        debug_assert!(self.captures_nzcv());
        self.asm().emit_mov_mi_disp(
            STATE,
            A64_NZCV_OFFSET,
            DispSize::Auto,
            marker(index),
            OpWidth::W32,
        );
    }

    /// Look for the marker of comparison `index` in the slot. Returns the jump that is
    /// taken if the slot has something else.
    pub(super) fn emit_test_marker(&mut self, index: usize) -> usize {
        self.asm().emit_alu_mi_disp(
            CMP_DIGIT,
            STATE,
            A64_NZCV_OFFSET,
            DispSize::Auto,
            marker(index),
            OpWidth::W8,
        );
        self.emit_jcc_placeholder(X86Cond::Ne)
    }

    /// Store NZCV from RFLAGS, where it has `form`, which is not one of a
    /// floating-point comparison. Changes `ACC` and RFLAGS.
    pub(super) fn emit_store_host_flags(&mut self, form: FlagForm) {
        let slot_form = self.slot_form();
        if form != slot_form {
            self.asm().emit_cmc();
        }
        self.emit_capture_flags();
        self.emit_store_captured_flags(slot_form);
    }

    /// Copy SF, ZF, CF and OF to bits 15, 14, 8 and 0 of `EAX`. RFLAGS keeps its
    /// value.
    pub(super) fn emit_capture_flags(&mut self) {
        self.code.emit_u8(0x9F); // LAHF
        self.asm().emit_setcc(X86Cond::O, ACC);
    }

    /// Store the flags of `form` that [`Self::emit_capture_flags`] left in `EAX`.
    /// Changes `ACC` and RFLAGS.
    pub(super) fn emit_store_captured_flags(&mut self, form: FlagForm) {
        if form != self.slot_form() {
            self.asm().emit_xor_ri(ACC, BORROW, OpWidth::W32);
        }
        if !self.captures_nzcv() {
            self.emit_spread_captured(ACC);
        }
        self.asm()
            .emit_mov_mr(STATE, A64_NZCV_OFFSET, ACC, OpWidth::W32);
    }

    /// Store NZCV from `register`, which has the architectural form and zeros in
    /// the other bits. Changes `register` and RFLAGS.
    pub(super) fn emit_store_nzcv(&mut self, register: PhysReg) {
        if self.captures_nzcv() {
            self.emit_architectural_to_captured(register);
        }
        self.asm()
            .emit_mov_mr(STATE, A64_NZCV_OFFSET, register, OpWidth::W32);
    }

    /// Load NZCV in the architectural form, with zeros in the other bits.
    /// Changes RFLAGS.
    pub(super) fn emit_load_nzcv(&mut self, register: PhysReg) {
        self.asm()
            .emit_mov_rm(register, STATE, A64_NZCV_OFFSET, OpWidth::W32);
        if self.captures_nzcv() {
            self.asm().emit_xor_ri(register, BORROW, OpWidth::W32);
            self.emit_spread_captured(register);
        } else {
            self.asm()
                .emit_and_ri(register, ARCHITECTURAL, OpWidth::W32);
        }
    }

    /// Give the slot the form that the runtime uses. Changes `scratch` and
    /// RFLAGS.
    pub(super) fn emit_publish_nzcv(&mut self, scratch: PhysReg) {
        if self.captures_nzcv() {
            self.emit_load_nzcv(scratch);
            self.asm()
                .emit_mov_mr(STATE, A64_NZCV_OFFSET, scratch, OpWidth::W32);
        }
    }

    /// Give the slot the form of this function after the runtime has written it.
    /// Changes `scratch` and RFLAGS.
    pub(super) fn emit_accept_nzcv(&mut self, scratch: PhysReg) {
        if self.captures_nzcv() {
            self.asm()
                .emit_mov_rm(scratch, STATE, A64_NZCV_OFFSET, OpWidth::W32);
            self.emit_store_nzcv(scratch);
        }
    }

    /// Convert flags that LAHF and SETO copied, with C in the place of the borrow,
    /// to the architectural form.
    fn emit_spread_captured(&mut self, register: PhysReg) {
        // Moves bits 15 and 14 up by 16, bit 8 by 21 and bit 0 by 28. The other
        // products stay below bit 28 or leave the 32-bit result.
        const SPREAD: i32 =
            1 << (31 - CAPTURED_N) | 1 << (29 - CAPTURED_C) | 1 << (28 - CAPTURED_V);
        let mut e = self.asm();
        e.emit_and_ri(register, CAPTURED, OpWidth::W32);
        e.emit_imul_rri(register, register, SPREAD, OpWidth::W32);
        e.emit_and_ri(register, ARCHITECTURAL, OpWidth::W32);
    }

    fn emit_architectural_to_captured(&mut self, register: PhysReg) {
        // The three copies of the four bits do not overlap.
        const SPREAD: i32 = 1 << (CAPTURED_N - 3) | 1 << (CAPTURED_C - 1) | 1 << CAPTURED_V;
        let mut e = self.asm();
        e.emit_shr_ri(register, 28, OpWidth::W32);
        e.emit_imul_rri(register, register, SPREAD, OpWidth::W32);
        e.emit_and_ri(register, CAPTURED, OpWidth::W32);
        e.emit_xor_ri(register, BORROW, OpWidth::W32);
    }

    /// Test one bit of NZCV in the slot if that decides `cond`. Returns the
    /// condition on RFLAGS.
    pub(super) fn emit_test_nzcv_bit(&mut self, cond: Condition) -> Option<X86Cond> {
        let (bit, host) = single_bit(cond)?;
        let position = self.nzcv_position(bit.trailing_zeros());
        self.asm().emit_test_mi_disp(
            STATE,
            A64_NZCV_OFFSET + (position / 8) as i32,
            DispSize::Auto,
            1 << (position % 8),
            OpWidth::W8,
        );
        let borrows = bit == NZCV_C && self.captures_nzcv();
        Some(if borrows { host.invert() } else { host })
    }

    /// Copy C from the slot to CF. Uses no register. Returns whether CF is its
    /// complement.
    pub(super) fn emit_load_carry(&mut self) -> bool {
        let position = self.nzcv_position(NZCV_C.trailing_zeros());
        self.asm().emit_bit_test_mi_disp(
            BitTestRegOp::Test,
            STATE,
            A64_NZCV_OFFSET,
            position as u8,
            OpWidth::W32,
        );
        self.captures_nzcv()
    }

    /// Load NZCV from a slot in the captured form to RFLAGS, where it has the
    /// returned form. Changes `ACC`.
    pub(super) fn emit_load_host_flags(&mut self) -> FlagForm {
        debug_assert!(self.captures_nzcv());
        let mut e = self.asm();
        e.emit_mov_rm(ACC, STATE, A64_NZCV_OFFSET, OpWidth::W32);
        // SAHF does not set OF, so an 8-bit addition that overflows for V does.
        e.emit_add_ri(ACC, 0x7f, OpWidth::W8);
        e.code.emit_u8(0x9E); // SAHF
        FlagForm::Borrow
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NZCV in the architectural form for each combination of its bits.
    fn values() -> impl Iterator<Item = u32> {
        (0..16).map(|nzcv| nzcv << 28)
    }

    #[test]
    fn conversions_invert_each_other() {
        let to_captured = |nzcv: u32| {
            let spread = 1 << (CAPTURED_N - 3) | 1 << (CAPTURED_C - 1) | 1 << CAPTURED_V;
            (nzcv >> 28).wrapping_mul(spread) & CAPTURED as u32 ^ BORROW as u32
        };
        let to_architectural = |captured: u32| {
            let spread =
                1 << (31 - CAPTURED_N) | 1 << (29 - CAPTURED_C) | 1u32 << (28 - CAPTURED_V);
            ((captured ^ BORROW as u32) & CAPTURED as u32).wrapping_mul(spread)
                & ARCHITECTURAL as u32
        };
        for nzcv in values() {
            let captured = to_captured(nzcv);
            for bit in 28..32 {
                let copy = captured >> captured_position(bit) & 1;
                assert_eq!(nzcv >> bit & 1, copy ^ u32::from(bit == 29));
            }
            // LAHF also copies AF and PF and sets bit 9. The upper half keeps
            // what the register held.
            let undefined = 0xabcd_0000 | 1 << 12 | 1 << 10 | 1 << 9;
            assert_eq!(to_architectural(captured | undefined), nzcv);
        }
    }
}
