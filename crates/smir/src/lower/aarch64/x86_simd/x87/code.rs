//! Scalar instructions, branches and the frame of the x87 routines.

use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::types::{ArmReg, OpWidth};
use crate::lower::LowerError;

use super::super::super::Aarch64Lowerer;
use super::super::graph::{X_ADD, X_AND, X_EOR, X_ORR};
use super::{EXT_STATE, T0, T1, T2, V_CORE_LINK, V_LINK, V_NZCV};

/// Always zero as an operand and discarded as a result.
pub(super) const XZR: u8 = 31;

/// Conditions of AArch64 conditional instructions.
pub(super) const EQ: u32 = 0;
pub(super) const NE: u32 = 1;
pub(super) const HS: u32 = 2;
pub(super) const LO: u32 = 3;
pub(super) const MI: u32 = 4;
pub(super) const PL: u32 = 5;
pub(super) const HI: u32 = 8;
pub(super) const LS: u32 = 9;
pub(super) const LT: u32 = 11;
pub(super) const GT: u32 = 12;
const ALWAYS: u32 = 14;

/// Instructions with three registers.
pub(super) const ADDS: u32 = 0xab00_0000;
pub(super) const SUBS: u32 = 0xeb00_0000;
pub(super) const ADC: u32 = 0x9a00_0000;
pub(super) const ADCS: u32 = 0xba00_0000;
pub(super) const SBC: u32 = 0xda00_0000;
pub(super) const SBCS: u32 = 0xfa00_0000;
pub(super) const TST: u32 = 0xea00_0000;
pub(super) const LSLV: u32 = 0x9ac0_2000;
pub(super) const LSRV: u32 = 0x9ac0_2400;
pub(super) const MUL: u32 = 0x9b00_7c00;
pub(super) const UMULH: u32 = 0x9bc0_7c00;
/// Product of the low halves.
pub(super) const UMULL: u32 = 0x9ba0_7c00;
pub(super) const UDIV: u32 = 0x9ac0_0800;
/// An unsigned integer of 64 bits to binary64.
pub(super) const UCVTF: u32 = 0x9e63_0000;
/// Square root of a binary64 number.
pub(super) const FSQRT: u32 = 0x1e61_c000;
/// Binary64 to an unsigned integer of 32 bits, with truncation and saturation.
pub(super) const FCVTZU_W: u32 = 0x1e79_0000;
/// Shift the second operand right instead of left.
pub(super) const SHIFT_RIGHT: u32 = 1 << 22;
/// Invert the second operand of a logical instruction.
pub(super) const INVERT: u32 = 1 << 21;

const FMOV_TO_V: u32 = 0x9e67_0000;
const FMOV_FROM_V: u32 = 0x9e66_0000;
const CLZ: u32 = 0xdac0_1000;
pub(super) const RET: u32 = 0xd65f_03c0;

/// A forward branch whose target is not known yet.
#[must_use]
pub(super) struct Forward(usize);

/// Emits the body of one routine.
pub(super) struct Code<'a> {
    pub(super) lowerer: &'a mut Aarch64Lowerer,
    /// Branches that are taken if the operands need the instruction helper.
    failures: Vec<Forward>,
}

impl<'a> Code<'a> {
    pub(super) fn new(lowerer: &'a mut Aarch64Lowerer) -> Self {
        Self {
            lowerer,
            failures: Vec::new(),
        }
    }

    // ---------------------------------------------------------------------
    // Instructions
    // ---------------------------------------------------------------------

    pub(super) fn x3(&mut self, word: u32, d: u8, n: u8, m: u8) {
        self.lowerer.v3(word, d, n, m);
    }

    /// The same with the second operand shifted by `amount` bits, to the left
    /// if `word` does not contain [`SHIFT_RIGHT`].
    pub(super) fn x3_shifted(&mut self, word: u32, d: u8, n: u8, m: u8, amount: u32) {
        self.x3(word | (amount << 10), d, n, m);
    }

    /// `Xa + Xn * Xm`.
    pub(super) fn madd(&mut self, d: u8, n: u8, m: u8, a: u8) {
        self.x3(0x9b00_0000 | (u32::from(a) << 10), d, n, m);
    }

    /// `Xa - Xn * Xm`.
    pub(super) fn msub(&mut self, d: u8, n: u8, m: u8, a: u8) {
        self.x3(0x9b00_8000 | (u32::from(a) << 10), d, n, m);
    }

    /// Bits 63:0 of `Xn:Xm >> amount`.
    pub(super) fn extr(&mut self, d: u8, n: u8, m: u8, amount: u32) {
        self.x3(0x93c0_0000 | (amount << 10), d, n, m);
    }

    pub(super) fn clz(&mut self, d: u8, n: u8) {
        self.x3(CLZ, d, n, 0);
    }

    pub(super) fn mov(&mut self, d: u8, n: u8) {
        self.x3(X_ORR, d, XZR, n);
    }

    pub(super) fn mov_imm(&mut self, d: u8, value: u64) -> Result<(), LowerError> {
        self.lowerer.emit_mov_imm(d, value as i64, OpWidth::W64)
    }

    pub(super) fn add_imm(&mut self, d: u8, n: u8, value: i64) -> Result<(), LowerError> {
        self.lowerer
            .emit_addsub_imm(d, n, value.abs(), value < 0, false, OpWidth::W64)
    }

    pub(super) fn and_imm(&mut self, d: u8, n: u8, mask: u64) -> Result<(), LowerError> {
        self.logic_imm(d, n, 0b00, mask)
    }

    pub(super) fn orr_imm(&mut self, d: u8, n: u8, mask: u64) -> Result<(), LowerError> {
        self.logic_imm(d, n, 0b01, mask)
    }

    pub(super) fn eor_imm(&mut self, d: u8, n: u8, mask: u64) -> Result<(), LowerError> {
        self.logic_imm(d, n, 0b10, mask)
    }

    fn logic_imm(&mut self, d: u8, n: u8, opcode: u32, mask: u64) -> Result<(), LowerError> {
        self.lowerer
            .emit_logic_imm_mask(d, n, opcode, mask as i64, OpWidth::W64)
    }

    /// Bits `first + count - 1..first`, zero-extended.
    pub(super) fn bits(&mut self, d: u8, n: u8, first: u32, count: u32) -> Result<(), LowerError> {
        let last = first + count - 1;
        self.lowerer
            .emit_bitfield(d, n, 0b10, first, last, OpWidth::W64)
    }

    /// The low `count` bits, sign-extended.
    pub(super) fn sign_extend(&mut self, d: u8, n: u8, count: u32) -> Result<(), LowerError> {
        self.lowerer
            .emit_bitfield(d, n, 0b00, 0, count - 1, OpWidth::W64)
    }

    /// Replace bits `first + count - 1..first` by the low bits of `n`.
    pub(super) fn insert(
        &mut self,
        d: u8,
        n: u8,
        first: u32,
        count: u32,
    ) -> Result<(), LowerError> {
        self.lowerer
            .emit_bitfield(d, n, 0b01, (64 - first) % 64, count - 1, OpWidth::W64)
    }

    pub(super) fn shift_left(&mut self, d: u8, n: u8, amount: u32) -> Result<(), LowerError> {
        self.lowerer
            .emit_bitfield(d, n, 0b10, 64 - amount, 63 - amount, OpWidth::W64)
    }

    pub(super) fn shift_right(&mut self, d: u8, n: u8, amount: u32) -> Result<(), LowerError> {
        self.bits(d, n, amount, 64 - amount)
    }

    /// `not(shift)` selects the distance to a full word minus one in a shift by
    /// a register: bits 5:0 are `63 - shift`.
    pub(super) fn not(&mut self, d: u8, n: u8) {
        self.x3(X_ORR | INVERT, d, XZR, n);
    }

    pub(super) fn compare(&mut self, n: u8, m: u8) {
        self.x3(SUBS, XZR, n, m);
    }

    pub(super) fn compare_imm(&mut self, n: u8, value: u32) -> Result<(), LowerError> {
        self.lowerer
            .emit_addsub_imm(XZR, n, value.into(), true, true, OpWidth::W64)
    }

    /// If `condition` holds, compare `n` with zero, otherwise report equality.
    pub(super) fn compare_zero_if(&mut self, condition: u32, n: u8) {
        const EQUAL: u32 = 0b0100;
        let word = 0xfa40_0800 | (condition << 12) | EQUAL;
        self.x3(word, 0, n, 0);
    }

    /// One if the condition holds, otherwise zero.
    pub(super) fn set_if(&mut self, d: u8, condition: u32) {
        // CSINC with the inverted condition.
        self.x3(0x9a80_0400 | ((condition ^ 1) << 12), d, XZR, XZR);
    }

    pub(super) fn select(&mut self, d: u8, on: u8, off: u8, condition: u32) {
        self.x3(0x9a80_0000 | (condition << 12), d, on, off);
    }

    /// `n` if the condition holds, otherwise its negation.
    pub(super) fn negate_unless(&mut self, d: u8, n: u8, condition: u32) {
        self.x3(0xda80_0400 | (condition << 12), d, n, n);
    }

    pub(super) fn to_v(&mut self, d: u8, n: u8) {
        self.x3(FMOV_TO_V, d, n, 0);
    }

    pub(super) fn from_v(&mut self, d: u8, n: u8) {
        self.x3(FMOV_FROM_V, d, n, 0);
    }

    pub(super) fn load(&mut self, t: u8, base: u8, offset: i32, bytes: u32) {
        self.access(t, base, offset, bytes, true);
    }

    pub(super) fn store(&mut self, t: u8, base: u8, offset: i32, bytes: u32) {
        self.access(t, base, offset, bytes, false);
    }

    fn access(&mut self, t: u8, base: u8, offset: i32, bytes: u32, load: bool) {
        let size = bytes.trailing_zeros();
        self.lowerer
            .emit_ldst_unsigned(t, base, size, u32::from(load), offset as u32 >> size);
    }

    /// Load a halfword of the x87 environment.
    pub(super) fn load_field(&mut self, t: u8, offset: i32) {
        self.load(t, EXT_STATE, offset, 2);
    }

    pub(super) fn store_field(&mut self, t: u8, offset: i32) {
        self.store(t, EXT_STATE, offset, 2);
    }

    // ---------------------------------------------------------------------
    // Branches
    // ---------------------------------------------------------------------

    fn forward(&mut self, word: u32) -> Forward {
        let site = self.lowerer.code.position();
        self.lowerer.emit(word);
        Forward(site)
    }

    pub(super) fn branch(&mut self) -> Forward {
        self.branch_if(ALWAYS)
    }

    pub(super) fn branch_if(&mut self, condition: u32) -> Forward {
        self.forward(0x5400_0000 | condition)
    }

    pub(super) fn branch_if_zero(&mut self, register: u8) -> Forward {
        self.forward(0xb400_0000 | u32::from(register))
    }

    pub(super) fn branch_if_nonzero(&mut self, register: u8) -> Forward {
        self.forward(0xb500_0000 | u32::from(register))
    }

    /// The target of `branch` is here.
    pub(super) fn land(&mut self, branch: Forward) -> Result<(), LowerError> {
        self.lowerer.patch_imm19_to_current(branch.0)
    }

    pub(super) fn position(&self) -> usize {
        self.lowerer.code.position()
    }

    pub(super) fn repeat_if_zero(&mut self, register: u8, target: usize) -> Result<(), LowerError> {
        self.lowerer
            .emit_compare_branch_to_offset(register, false, target)
    }

    pub(super) fn repeat_if_nonzero(
        &mut self,
        register: u8,
        target: usize,
    ) -> Result<(), LowerError> {
        self.lowerer
            .emit_compare_branch_to_offset(register, true, target)
    }

    /// Leave the routine unsuccessfully if `register` is not zero.
    pub(super) fn fail_if_nonzero(&mut self, register: u8) {
        let branch = self.branch_if_nonzero(register);
        self.failures.push(branch);
    }

    pub(super) fn fail_if_zero(&mut self, register: u8) {
        let branch = self.branch_if_zero(register);
        self.failures.push(branch);
    }

    pub(super) fn fail_if(&mut self, condition: u32) {
        let branch = self.branch_if(condition);
        self.failures.push(branch);
    }

    // ---------------------------------------------------------------------
    // Frame
    // ---------------------------------------------------------------------

    /// Begin a routine that an instruction calls. It fails if x87 instructions
    /// are not available or an exception is pending, because the instruction
    /// helper then leaves the region.
    pub(super) fn enter(&mut self, saves_flags: bool) -> Result<(), LowerError> {
        const CR0_EM_TS: u64 = 0b1100;
        const FSW_ES: u64 = 1 << 7;
        self.lowerer.load_ext_pointer(EXT_STATE);
        self.to_v(V_LINK, T2);
        if saves_flags {
            self.lowerer.emit_sysreg(T0, ArmReg::Nzcv, true)?;
            self.to_v(V_NZCV, T0);
        }
        self.load_field(T1, X86A64ExtState::FSW_OFFSET);
        self.and_imm(T1, T1, FSW_ES)?;
        if !self.lowerer.x86_simd.settings.x87_enabled {
            self.load(T0, EXT_STATE, X86A64ExtState::CR0_OFFSET, 8);
            self.and_imm(T0, T0, CR0_EM_TS)?;
            self.x3(X_ORR, T1, T0, T1);
        }
        self.fail_if_nonzero(T1);
        Ok(())
    }

    /// End a routine that began with [`Self::enter`]. X17 is zero if it was
    /// successful.
    pub(super) fn leave(mut self, saves_flags: bool) -> Result<(), LowerError> {
        self.mov_imm(T1, 0)?;
        let end = self.position();
        if saves_flags {
            self.from_v(T0, V_NZCV);
            self.lowerer.emit_sysreg(T0, ArmReg::Nzcv, false)?;
        }
        self.from_v(T2, V_LINK);
        self.lowerer.emit(RET);
        self.land_failures()?;
        self.mov_imm(T1, 1)?;
        self.lowerer.emit_branch_to_offset(end)
    }

    /// Begin a routine that other routines call. It can change the flags.
    pub(super) fn enter_core(&mut self) {
        self.to_v(V_CORE_LINK, T2);
    }

    /// End a routine that began with [`Self::enter_core`]. `status` is
    /// `failure` if it was not successful.
    pub(super) fn leave_core(mut self, status: u8, failure: u64) -> Result<(), LowerError> {
        let end = self.position();
        self.from_v(T2, V_CORE_LINK);
        self.lowerer.emit(RET);
        self.land_failures()?;
        self.mov_imm(status, failure)?;
        self.lowerer.emit_branch_to_offset(end)
    }

    fn land_failures(&mut self) -> Result<(), LowerError> {
        for branch in std::mem::take(&mut self.failures) {
            self.land(branch)?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------------
    // Register stack
    // ---------------------------------------------------------------------

    /// Number of the physical register that contains `ST(logical)`.
    pub(super) fn physical_index(&mut self, d: u8, logical: u8) -> Result<(), LowerError> {
        self.load_field(d, X86A64ExtState::FSW_OFFSET);
        self.bits(d, d, 11, 3)?;
        if logical != 0 {
            self.add_imm(d, d, i64::from(logical))?;
            self.and_imm(d, d, 7)?;
        }
        Ok(())
    }

    /// Address of the physical register `index` relative to
    /// `X86A64ExtState::X87_OFFSET`.
    pub(super) fn element_base(&mut self, d: u8, index: u8) {
        self.x3_shifted(X_ADD, d, EXT_STATE, index, 4);
    }

    /// Fail unless the significand and the sign and exponent are those of a
    /// normal number or zero. Clobbers X16.
    pub(super) fn require_number(
        &mut self,
        significand: u8,
        sign_exponent: u8,
    ) -> Result<(), LowerError> {
        self.bits(T0, sign_exponent, 0, 15)?;
        let is_nonzero = self.branch_if_nonzero(T0);
        self.fail_if_nonzero(significand);
        let done = self.branch();
        self.land(is_nonzero)?;
        self.add_imm(T0, T0, 1)?;
        self.shift_right(T0, T0, 15)?;
        self.fail_if_nonzero(T0);
        self.shift_right(T0, significand, 63)?;
        self.fail_if_zero(T0);
        self.land(done)
    }

    /// Exchange two registers.
    pub(super) fn swap(&mut self, first: u8, second: u8) {
        for (d, n, m) in [
            (first, first, second),
            (second, first, second),
            (first, first, second),
        ] {
            self.x3(X_EOR, d, n, m);
        }
    }

    /// Clear the bits of `d` that are not in `mask`, which logical instructions
    /// cannot encode as an immediate.
    pub(super) fn keep_bits(&mut self, d: u8, mask: u64, scratch: u8) -> Result<(), LowerError> {
        self.mov_imm(scratch, mask)?;
        self.x3(X_AND, d, d, scratch);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::SmirLowerer;

    /// Expected words come from `llvm-mc -triple=aarch64`.
    #[test]
    fn emitted_words_match_llvm_mc() {
        let mut lowerer = Aarch64Lowerer::new();
        let mut code = Code::new(&mut lowerer);
        code.x3_shifted(X_ADD, 1, 2, 3, 5);
        code.x3_shifted(X_ORR | SHIFT_RIGHT, 1, 2, 3, 7);
        code.madd(1, 2, 3, 4);
        code.msub(1, 2, 3, 4);
        code.extr(1, 2, 3, 63);
        code.clz(1, 2);
        code.mov(1, 2);
        code.not(1, 2);
        code.add_imm(1, 2, -8).unwrap();
        code.and_imm(1, 2, 7).unwrap();
        code.orr_imm(1, 2, 1 << 63).unwrap();
        code.eor_imm(1, 2, 1 << 15).unwrap();
        code.bits(1, 2, 11, 3).unwrap();
        code.sign_extend(1, 2, 16).unwrap();
        code.insert(1, 2, 11, 3).unwrap();
        code.shift_left(1, 2, 53).unwrap();
        code.shift_right(1, 2, 15).unwrap();
        code.compare(1, 2);
        code.compare_imm(1, 64).unwrap();
        code.compare_zero_if(NE, 1);
        code.set_if(1, HS);
        code.select(1, 2, 3, LO);
        code.negate_unless(1, 2, EQ);
        code.to_v(17, 2);
        code.from_v(1, 17);
        code.load(1, 2, 2054, 2);
        code.store(1, 2, 2088, 8);
        for word in [
            ADDS, SUBS, ADC, ADCS, SBC, SBCS, TST, LSLV, LSRV, MUL, UMULH, UMULL, UDIV,
        ] {
            code.x3(word, 1, 2, 3);
        }
        for word in [UCVTF, FSQRT, FCVTZU_W] {
            code.x3(word, 1, 2, 0);
        }
        let words: Vec<u32> = lowerer
            .finalize()
            .unwrap()
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
            .collect();
        assert_eq!(
            words,
            [
                0x8b03_1441, // add x1, x2, x3, lsl #5
                0xaa43_1c41, // orr x1, x2, x3, lsr #7
                0x9b03_1041, // madd x1, x2, x3, x4
                0x9b03_9041, // msub x1, x2, x3, x4
                0x93c3_fc41, // extr x1, x2, x3, #63
                0xdac0_1041, // clz x1, x2
                0xaa02_03e1, // mov x1, x2
                0xaa22_03e1, // mvn x1, x2
                0xd100_2041, // sub x1, x2, #8
                0x9240_0841, // and x1, x2, #7
                0xb241_0041, // orr x1, x2, #0x8000000000000000
                0xd271_0041, // eor x1, x2, #0x8000
                0xd34b_3441, // ubfx x1, x2, #11, #3
                0x9340_3c41, // sxth x1, w2
                0xb375_0841, // bfi x1, x2, #11, #3
                0xd34b_2841, // lsl x1, x2, #53
                0xd34f_fc41, // lsr x1, x2, #15
                0xeb02_003f, // cmp x1, x2
                0xf101_003f, // cmp x1, #64
                0xfa40_1824, // ccmp x1, #0, #4, ne
                0x9a9f_37e1, // cset x1, hs
                0x9a83_3041, // csel x1, x2, x3, lo
                0xda82_0441, // cneg x1, x2, ne
                0x9e67_0051, // fmov d17, x2
                0x9e66_0221, // fmov x1, d17
                0x7950_0c41, // ldrh w1, [x2, #2054]
                0xf904_1441, // str x1, [x2, #2088]
                0xab03_0041, // adds x1, x2, x3
                0xeb03_0041, // subs x1, x2, x3
                0x9a03_0041, // adc x1, x2, x3
                0xba03_0041, // adcs x1, x2, x3
                0xda03_0041, // sbc x1, x2, x3
                0xfa03_0041, // sbcs x1, x2, x3
                0xea03_0041, // ands x1, x2, x3
                0x9ac3_2041, // lsl x1, x2, x3
                0x9ac3_2441, // lsr x1, x2, x3
                0x9b03_7c41, // mul x1, x2, x3
                0x9bc3_7c41, // umulh x1, x2, x3
                0x9ba3_7c41, // umull x1, w2, w3
                0x9ac3_0841, // udiv x1, x2, x3
                0x9e63_0041, // ucvtf d1, x2
                0x1e61_c041, // fsqrt d1, d2
                0x1e79_0041, // fcvtzu w1, d2
            ]
        );
    }
}
