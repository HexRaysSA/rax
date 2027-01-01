//! Cryptographic instructions, which keep their A64 encoding.
//!
//! Both architectures have the same steps of AES, SHA-1 and SHA-256, but divide
//! them differently between instructions and order the words of the state the
//! other way around. The rounds of SHA-512 use general-purpose registers, since
//! few x86-64 hosts have instructions for them. So do those of SHA-1 and SHA-256
//! on a host without the SHA extensions, see `hash_rounds`, and those of SM4, see
//! `block_cipher`. Without AES-NI and PCLMULQDQ, several instructions of SSE4.2 take
//! their place.

use rax_model_arm::aarch64::block_cipher::Sm4Rounds;

use crate::ir::types::{OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::older_hosts::replace_mix_columns;

use super::asm::*;
use super::encoded_instruction::Word;
use super::vector::splat;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, HostFeatures, RHS};

/// Reverses the four words of a register in `PSHUFD`.
const REVERSE_WORDS: u8 = 0b0001_1011;
/// Exchanges the words of each doubleword in `PSHUFD`.
const EXCHANGE_WORDS: u8 = 0b1011_0001;
/// Copies the upper doubleword to the lower one in `PSHUFD`.
const UPPER_HALF: u8 = 0b1110_1110;

/// A round function of SHA-1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sha1Function {
    Choose,
    Parity,
    Majority,
}

impl Sha1Function {
    /// The immediate operand of `SHA1RNDS4`, and the constant that it adds.
    fn host(self) -> (u8, u32) {
        match self {
            Self::Choose => (0, 0x5A82_7999),
            Self::Parity => (1, 0x6ED9_EBA1),
            Self::Majority => (2, 0x8F1B_BCDC),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CryptoInstruction {
    /// `AESE` and `AESD`.
    AesRound { decrypt: bool },
    /// `AESMC` and `AESIMC`.
    AesMixColumns { inverse: bool },
    /// `PMULL` and `PMULL2` of doublewords.
    CarrylessMultiply { upper: bool },
    /// `SHA1C`, `SHA1P` and `SHA1M`.
    Sha1Rounds(Sha1Function),
    /// `SHA1H`.
    Sha1Rotate,
    /// `SHA1SU0`.
    Sha1Schedule0,
    /// `SHA1SU1`.
    Sha1Schedule1,
    /// `SHA256H`, and `SHA256H2` for the words E to H.
    Sha256Rounds { second: bool },
    /// `SHA256SU0`.
    Sha256Schedule0,
    /// `SHA256SU1`.
    Sha256Schedule1,
    /// `SHA512H`, and `SHA512H2` for the rest of the same rounds.
    Sha512Rounds { second: bool },
    /// `SHA512SU0`.
    Sha512Schedule0,
    /// `SHA512SU1`.
    Sha512Schedule1,
    /// `SM4E` and `SM4EKEY`.
    BlockCipher(Sm4Rounds),
    /// `EOR3`.
    ThreeWayExclusiveOr,
    /// `BCAX`.
    ClearAndExclusiveOr,
    /// `RAX1`.
    RotateAndExclusiveOr,
    /// `XAR`, which rotates to the right by `amount`.
    ExclusiveOrAndRotate { amount: u8 },
}

impl CryptoInstruction {
    pub(super) fn decode(word: Word) -> Option<Self> {
        let two_registers = match word.0 & 0xffff_fc00 {
            0x4e28_4800 => Some(Self::AesRound { decrypt: false }),
            0x4e28_5800 => Some(Self::AesRound { decrypt: true }),
            0x4e28_6800 => Some(Self::AesMixColumns { inverse: false }),
            0x4e28_7800 => Some(Self::AesMixColumns { inverse: true }),
            0x5e28_0800 => Some(Self::Sha1Rotate),
            0x5e28_1800 => Some(Self::Sha1Schedule1),
            0x5e28_2800 => Some(Self::Sha256Schedule0),
            0xcec0_8000 => Some(Self::Sha512Schedule0),
            0xcec0_8400 => Some(Self::BlockCipher(Sm4Rounds::Encryption)),
            _ => None,
        };
        if two_registers.is_some() {
            return two_registers;
        }
        let three_registers = match word.0 & 0xffe0_fc00 {
            0x0ee0_e000 => Some(Self::CarrylessMultiply { upper: false }),
            0x4ee0_e000 => Some(Self::CarrylessMultiply { upper: true }),
            0x5e00_0000 => Some(Self::Sha1Rounds(Sha1Function::Choose)),
            0x5e00_1000 => Some(Self::Sha1Rounds(Sha1Function::Parity)),
            0x5e00_2000 => Some(Self::Sha1Rounds(Sha1Function::Majority)),
            0x5e00_3000 => Some(Self::Sha1Schedule0),
            0x5e00_4000 => Some(Self::Sha256Rounds { second: false }),
            0x5e00_5000 => Some(Self::Sha256Rounds { second: true }),
            0x5e00_6000 => Some(Self::Sha256Schedule1),
            0xce60_8000 => Some(Self::Sha512Rounds { second: false }),
            0xce60_8400 => Some(Self::Sha512Rounds { second: true }),
            0xce60_8800 => Some(Self::Sha512Schedule1),
            0xce60_8c00 => Some(Self::RotateAndExclusiveOr),
            0xce60_c800 => Some(Self::BlockCipher(Sm4Rounds::KeySchedule)),
            _ => None,
        };
        if three_registers.is_some() {
            return three_registers;
        }
        match word.0 & 0xffe0_8000 {
            0xce00_0000 => Some(Self::ThreeWayExclusiveOr),
            0xce20_0000 => Some(Self::ClearAndExclusiveOr),
            _ if word.matches(0xffe0_0000, 0xce80_0000) => Some(Self::ExclusiveOrAndRotate {
                amount: word.field(10, 6) as u8,
            }),
            _ => None,
        }
    }

    pub(super) fn is_inline(&self, host: &HostFeatures) -> bool {
        // Hosts with SSE4.2 have steps for these without AES-NI and PCLMULQDQ.
        match self {
            Self::AesRound { .. } | Self::AesMixColumns { .. } => host.aes || host.sse42,
            Self::CarrylessMultiply { .. } => host.pclmulqdq || host.sse42,
            _ => true,
        }
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn lower_encoded_crypto(
        &mut self,
        word: Word,
        instruction: CryptoInstruction,
    ) -> Result<(), LowerError> {
        use CryptoInstruction as Crypto;
        let dst = word.vd();
        match instruction {
            Crypto::AesRound { decrypt } => {
                let state = self.read_vector(dst, X0)?;
                let key = self.read_vector(word.vn(), X1)?;
                self.vector_op(PXOR, X2, state, key);
                // The host adds the round key last, so give it zero.
                self.zero_vector(X3);
                let round = if decrypt { AESDECLAST } else { AESENCLAST };
                self.emit_cipher(round, X2, X3, None);
            }
            Crypto::AesMixColumns { inverse: true } => {
                let state = self.read_vector(word.vn(), X0)?;
                self.emit_cipher(AESIMC, X2, state, None);
            }
            Crypto::AesMixColumns { inverse: false } if !self.host.aes => {
                let state = self.read_vector(word.vn(), X0)?;
                let steps = replace_mix_columns(X2.encoding(), state.encoding());
                self.code.emit_bytes(&steps.before);
            }
            Crypto::AesMixColumns { inverse: false } => {
                // Undo the other steps of a round before it.
                self.load_vector(word.vn(), X2)?;
                self.zero_vector(X3);
                self.emit_cipher(AESDECLAST, X2, X3, None);
                self.emit_cipher(AESENC, X2, X3, None);
            }
            Crypto::CarrylessMultiply { upper } => {
                self.load_vector(word.vn(), X2)?;
                let second = self.read_vector(word.vm(), X1)?;
                let halves = if upper { 0x11 } else { 0x00 };
                self.emit_cipher(PCLMULQDQ, X2, second, Some(halves));
            }
            Crypto::Sha1Rounds(function) if self.has_hash_rounds() => {
                self.emit_sha1_rounds(word, function)?;
            }
            Crypto::Sha1Rounds(function) => self.emit_scalar_sha1_rounds(word, function)?,
            Crypto::Sha1Rotate => {
                let source = self.read_vector(word.vn(), X0)?;
                self.vector_to_gpr32(ACC, source);
                self.asm().emit_rol_ri(ACC, 30, OpWidth::W32);
                self.gpr32_to_vector(X2, ACC);
            }
            Crypto::Sha1Schedule0 => {
                // Words 2 to 5 of both registers.
                let first = self.read_vector(dst, X0)?;
                let second = self.read_vector(word.vn(), X1)?;
                self.vector_op_imm(SHUFPS, X2, first, second, 0b0100_1110);
                self.sse(PXOR, X2, first);
                let third = self.read_vector(word.vm(), X1)?;
                self.sse(PXOR, X2, third);
            }
            Crypto::Sha1Schedule1 => self.emit_sha1_schedule1(word)?,
            Crypto::Sha256Rounds { second } if self.has_hash_rounds() => {
                self.emit_sha256_rounds(word, second)?;
            }
            Crypto::Sha256Rounds { second } => self.emit_scalar_sha256_rounds(word, second)?,
            Crypto::Sha256Schedule0 => self.emit_sha256_schedule0(word)?,
            Crypto::Sha256Schedule1 => self.emit_sha256_schedule1(word)?,
            Crypto::Sha512Rounds { second: false } => self.emit_sha512_first_rounds(word)?,
            Crypto::Sha512Rounds { second: true } => self.emit_sha512_second_rounds(word)?,
            Crypto::Sha512Schedule0 => {
                // The next words: the upper one and the first of the other source.
                let first = self.read_vector(dst, X0)?;
                let second = self.read_vector(word.vn(), X1)?;
                self.vector_op_imm(SHUFPD, X3, first, second, 0b01);
                self.emit_schedule_sigma(OpWidth::W64, X2, X3, [1, 8], 7);
                self.sse(PADDQ, X2, first);
            }
            Crypto::Sha512Schedule1 => {
                self.load_vector(word.vn(), X3)?;
                self.emit_schedule_sigma(OpWidth::W64, X2, X3, [19, 61], 6);
                let old = self.read_vector(dst, X0)?;
                self.sse(PADDQ, X2, old);
                let third = self.read_vector(word.vm(), X1)?;
                self.sse(PADDQ, X2, third);
            }
            Crypto::BlockCipher(rounds) => {
                let [state, keys] = match rounds {
                    Sm4Rounds::Encryption => [dst, word.vn()],
                    Sm4Rounds::KeySchedule => [word.vn(), word.vm()],
                };
                self.emit_block_cipher_rounds(rounds, state, keys)?;
            }
            Crypto::ThreeWayExclusiveOr => {
                let first = self.read_vector(word.vn(), X0)?;
                let second = self.read_vector(word.vm(), X1)?;
                self.vector_op(PXOR, X2, first, second);
                let third = self.read_vector(word.va(), X1)?;
                self.sse(PXOR, X2, third);
            }
            Crypto::ClearAndExclusiveOr => {
                let kept = self.read_vector(word.vm(), X0)?;
                let cleared = self.read_vector(word.va(), X1)?;
                self.vector_op(PANDN, X2, cleared, kept);
                let first = self.read_vector(word.vn(), X1)?;
                self.sse(PXOR, X2, first);
            }
            Crypto::RotateAndExclusiveOr => {
                self.load_vector(word.vm(), X3)?;
                self.emit_rotate_right(OpWidth::W64, X2, X3, 63);
                let first = self.read_vector(word.vn(), X0)?;
                self.sse(PXOR, X2, first);
            }
            Crypto::ExclusiveOrAndRotate { amount } => {
                let first = self.read_vector(word.vn(), X0)?;
                let second = self.read_vector(word.vm(), X1)?;
                self.vector_op(PXOR, X3, first, second);
                self.emit_rotate_right(OpWidth::W64, X2, X3, amount);
            }
        }
        self.write_vector(dst, X2)
    }

    /// Whether the host has the rounds of SHA-1 and SHA-256. The ones here also
    /// need its later shuffles.
    fn has_hash_rounds(&self) -> bool {
        self.host.sha && self.host.sse42
    }

    /// Set `dst` to the elements of `src`, which have 32 or 64 bits, rotated to
    /// the right by `amount`. Uses `X5`.
    fn emit_rotate_right(&mut self, width: OpWidth, dst: PhysReg, src: PhysReg, amount: u8) {
        self.copy_vector(dst, src);
        if amount == 0 {
            return;
        }
        let (right, left, bits) = match width {
            OpWidth::W32 => (PSRLD_IMM, PSLLD_IMM, 32),
            _ => (PSRLQ_IMM, PSLLQ_IMM, 64),
        };
        self.vector_shift_imm(right, dst, amount);
        self.copy_vector(X5, src);
        self.vector_shift_imm(left, X5, bits - amount);
        self.sse(POR, dst, X5);
    }

    /// Set `dst` to the exclusive OR of two rotations and a shift to the right of
    /// the elements of `src`, which have 32 or 64 bits. Uses `X4` and `X5`.
    fn emit_schedule_sigma(
        &mut self,
        width: OpWidth,
        dst: PhysReg,
        src: PhysReg,
        rotations: [u8; 2],
        shift: u8,
    ) {
        self.emit_rotate_right(width, dst, src, rotations[0]);
        self.emit_rotate_right(width, X4, src, rotations[1]);
        self.sse(PXOR, dst, X4);
        self.copy_vector(X4, src);
        let right = match width {
            OpWidth::W32 => PSRLD_IMM,
            _ => PSRLQ_IMM,
        };
        self.vector_shift_imm(right, X4, shift);
        self.sse(PXOR, dst, X4);
    }

    /// Set `dst` to the upper three words of `low` and the first one of `high`.
    /// Uses `X4`.
    fn emit_next_words(&mut self, dst: PhysReg, low: PhysReg, high: PhysReg) {
        self.copy_vector(dst, low);
        self.vector_shift_imm(PSRLDQ, dst, 4);
        self.copy_vector(X4, high);
        self.vector_shift_imm(PSLLDQ, X4, 12);
        self.sse(POR, dst, X4);
    }

    /// Set `X2` to the result of `SHA256SU0`.
    fn emit_sha256_schedule0(&mut self, word: Word) -> Result<(), LowerError> {
        let first = self.read_vector(word.vd(), X0)?;
        let next = self.read_vector(word.vn(), X1)?;
        if self.host.sha {
            self.copy_vector(X2, first);
            self.sse(SHA256MSG1, X2, next);
            return Ok(());
        }
        self.emit_next_words(X3, first, next);
        self.emit_schedule_sigma(OpWidth::W32, X2, X3, [7, 18], 3);
        self.sse(PADDD, X2, first);
        Ok(())
    }

    /// Set `X2` to the result of `SHA256SU1`.
    fn emit_sha256_schedule1(&mut self, word: Word) -> Result<(), LowerError> {
        // Words 9 to 12 of the schedule.
        let first = self.read_vector(word.vn(), X0)?;
        let second = self.read_vector(word.vm(), X1)?;
        self.emit_next_words(X2, first, second);
        let old = self.read_vector(word.vd(), X0)?;
        self.sse(PADDD, X2, old);
        if self.host.sha {
            self.sse(SHA256MSG2, X2, second);
            return Ok(());
        }
        // Words 14 and 15, for the lower half of the result. The upper half needs
        // that one.
        self.copy_vector(X3, second);
        self.vector_shift_imm(PSRLDQ, X3, 8);
        self.emit_schedule_sigma(OpWidth::W32, X0, X3, [17, 19], 10);
        self.sse(PADDD, X2, X0);
        self.copy_vector(X3, X2);
        self.vector_shift_imm(PSLLDQ, X3, 8);
        self.emit_schedule_sigma(OpWidth::W32, X0, X3, [17, 19], 10);
        self.sse(PADDD, X2, X0);
        Ok(())
    }

    /// Copy the doublewords of a vector register to general-purpose registers.
    /// Uses `X0` and `X1`.
    fn load_doublewords(
        &mut self,
        vreg: VReg,
        [low, high]: [PhysReg; 2],
    ) -> Result<(), LowerError> {
        let source = self.read_vector(vreg, X0)?;
        self.vector_to_gpr(low, source);
        self.sse_imm(PSHUFD, X1, source, UPPER_HALF);
        self.vector_to_gpr(high, X1);
        Ok(())
    }

    /// Set `dst` to the exclusive OR of three rotations of `src` to the right, by
    /// the sums of all, of the last two, and of the last one of `rotations`.
    pub(super) fn emit_rotation_sum(
        &mut self,
        width: OpWidth,
        dst: PhysReg,
        src: PhysReg,
        rotations: [u8; 3],
    ) {
        let mut e = self.asm();
        e.emit_mov_rr(dst, src, width);
        e.emit_ror_ri(dst, rotations[0], width);
        e.emit_xor_rr(dst, src, width);
        e.emit_ror_ri(dst, rotations[1], width);
        e.emit_xor_rr(dst, src, width);
        e.emit_ror_ri(dst, rotations[2], width);
    }

    /// Set `dst` to the bits of `f` where `e` is set, and to those of `g` elsewhere.
    fn emit_choose(&mut self, dst: PhysReg, [e, f, g]: [PhysReg; 3]) {
        let mut asm = self.asm();
        asm.emit_mov_rr(dst, f, OpWidth::W64);
        asm.emit_xor_rr(dst, g, OpWidth::W64);
        asm.emit_and_rr(dst, e, OpWidth::W64);
        asm.emit_xor_rr(dst, g, OpWidth::W64);
    }

    /// Add doubleword `index` of the vector register `src` to `dst`. Uses
    /// `scratch` and `X1`.
    fn add_doubleword(&mut self, dst: PhysReg, src: PhysReg, index: u32, scratch: PhysReg) {
        if index == 0 {
            self.vector_to_gpr(scratch, src);
        } else {
            self.sse_imm(PSHUFD, X1, src, UPPER_HALF);
            self.vector_to_gpr(scratch, X1);
        }
        self.asm().emit_add_rr(dst, scratch, OpWidth::W64);
    }

    /// Set `X2` to the sums that two rounds add to D and H. Vd has the scheduled
    /// words and H, the upper one for the first round.
    fn emit_sha512_first_rounds(&mut self, word: Word) -> Result<(), LowerError> {
        const ROTATIONS: [u8; 3] = [41 - 18, 18 - 14, 14];
        let (d, e) = (ADDR, HI);
        let (f, g) = (RHS, B0);
        self.load_doublewords(word.vm(), [d, e])?;
        self.load_doublewords(word.vn(), [f, g])?;
        let schedule = self.read_vector(word.vd(), X0)?;

        self.emit_choose(ACC, [e, f, g]);
        let first = g;
        self.emit_rotation_sum(OpWidth::W64, first, e, ROTATIONS);
        self.asm().emit_add_rr(first, ACC, OpWidth::W64);
        self.add_doubleword(first, schedule, 1, ACC);

        // The second round has the new E, and the old E and F as F and G.
        self.asm().emit_add_rr(d, first, OpWidth::W64);
        self.emit_choose(ACC, [d, e, f]);
        self.emit_rotation_sum(OpWidth::W64, e, d, ROTATIONS);
        self.asm().emit_add_rr(ACC, e, OpWidth::W64);
        self.add_doubleword(ACC, schedule, 0, e);
        self.join_doublewords(ACC, first);
        Ok(())
    }

    /// Set `X2` to A after each of two rounds, the upper one after the first.
    /// Vd has the sums of `SHA512H`.
    fn emit_sha512_second_rounds(&mut self, word: Word) -> Result<(), LowerError> {
        const ROTATIONS: [u8; 3] = [39 - 34, 34 - 28, 28];
        let (a, b) = (HI, RHS);
        self.load_doublewords(word.vm(), [a, b])?;
        let c = self.read_vector(word.vn(), X0)?;
        self.vector_to_gpr(ADDR, c);
        let sums = self.read_vector(word.vd(), X0)?;

        // The majority of A, B and another number is `both`, or the bits of
        // that number in `one`. Both rounds have A and B.
        let (both, one, first) = (ACC, b, B0);
        let mut asm = self.asm();
        asm.emit_mov_rr(both, a, OpWidth::W64);
        asm.emit_and_rr(both, b, OpWidth::W64);
        asm.emit_xor_rr(one, a, OpWidth::W64);
        self.emit_rotation_sum(OpWidth::W64, first, a, ROTATIONS);
        let mut asm = self.asm();
        asm.emit_add_rr(first, both, OpWidth::W64);
        asm.emit_and_rr(ADDR, one, OpWidth::W64);
        asm.emit_add_rr(first, ADDR, OpWidth::W64);
        self.add_doubleword(first, sums, 1, ADDR);

        let second = both;
        self.emit_rotation_sum(OpWidth::W64, a, first, ROTATIONS);
        let mut asm = self.asm();
        asm.emit_add_rr(second, a, OpWidth::W64);
        asm.emit_and_rr(one, first, OpWidth::W64);
        asm.emit_add_rr(second, one, OpWidth::W64);
        self.add_doubleword(second, sums, 0, a);
        self.join_doublewords(second, first);
        Ok(())
    }

    /// Set `X2` to `low` and `high`. Uses `X3`.
    fn join_doublewords(&mut self, low: PhysReg, high: PhysReg) {
        self.gpr_to_vector(X2, low);
        self.gpr_to_vector(X3, high);
        self.sse(PUNPCKLQDQ, X2, X3);
    }

    /// Set `X2` to the words A to D after four rounds.
    fn emit_sha1_rounds(&mut self, word: Word, function: Sha1Function) -> Result<(), LowerError> {
        let (immediate, constant) = function.host();
        // The scheduled words already include the constant, which the host adds.
        let schedule = self.read_vector(word.vm(), X1)?;
        self.sse_imm(PSHUFD, X3, schedule, REVERSE_WORDS);
        self.load_constant(X4, splat(u64::from(constant), 4));
        self.sse(PSUBD, X3, X4);
        // E goes to the first word, which is the uppermost here.
        let e = self.read_vector(word.vn(), X0)?;
        self.copy_vector(X4, e);
        self.vector_shift_imm(PSLLDQ, X4, 12);
        self.sse(PADDD, X3, X4);
        let state = self.read_vector(word.vd(), X0)?;
        self.sse_imm(PSHUFD, X2, state, REVERSE_WORDS);
        self.sse_imm(SHA1RNDS4, X2, X3, immediate);
        self.sse_imm(PSHUFD, X2, X2, REVERSE_WORDS);
        Ok(())
    }

    fn emit_sha1_schedule1(&mut self, word: Word) -> Result<(), LowerError> {
        // T = Vd ^ (Vn >> 32), and the result is T rotated by 1. The last word
        // also needs the first one of the result, rotated once more.
        self.load_vector(word.vn(), X3)?;
        self.vector_shift_imm(PSRLDQ, X3, 4);
        let old = self.read_vector(word.vd(), X0)?;
        self.sse(PXOR, X3, old);
        let rotate_left = |s: &mut Self, dst: PhysReg, src: PhysReg| {
            s.copy_vector(dst, src);
            s.vector_shift_imm(PSLLD_IMM, dst, 1);
            s.copy_vector(X5, src);
            s.vector_shift_imm(PSRLD_IMM, X5, 31);
            s.sse(POR, dst, X5);
        };
        rotate_left(self, X2, X3);
        rotate_left(self, X4, X2);
        self.vector_shift_imm(PSLLDQ, X4, 12);
        self.sse(PXOR, X2, X4);
        Ok(())
    }

    /// Set `X2` to the words A to D after four rounds, or to E to H if `second`.
    fn emit_sha256_rounds(&mut self, word: Word, second: bool) -> Result<(), LowerError> {
        // `SHA256H2` names the two halves of the state in the other order.
        let [a_to_d, e_to_h] = if second {
            [word.vn(), word.vd()]
        } else {
            [word.vd(), word.vn()]
        };
        let low = self.read_vector(a_to_d, X1)?;
        let high = self.read_vector(e_to_h, X2)?;
        self.vector_op(PUNPCKHQDQ, X4, high, low);
        self.vector_op(PUNPCKLQDQ, X3, high, low);
        // C, D, G and H, then A, B, E and F, the first in the uppermost word.
        self.sse_imm(PSHUFD, X4, X4, EXCHANGE_WORDS);
        self.sse_imm(PSHUFD, X3, X3, EXCHANGE_WORDS);
        self.load_vector(word.vm(), X0)?;
        self.sse(SHA256RNDS2, X4, X3);
        self.sse_imm(PSHUFD, X0, X0, UPPER_HALF);
        self.sse(SHA256RNDS2, X3, X4);
        // Now X3 has A, B, E and F, and X4 the other words.
        let unpack = if second { PUNPCKLQDQ } else { PUNPCKHQDQ };
        self.vector_op(unpack, X2, X3, X4);
        self.sse_imm(PSHUFD, X2, X2, EXCHANGE_WORDS);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_select_their_instruction() {
        use CryptoInstruction as Crypto;
        for (word, expected) in [
            // aese v2.16b, v3.16b
            (0x4e28_4862, Some(Crypto::AesRound { decrypt: false })),
            // aesimc v2.16b, v3.16b
            (0x4e28_7862, Some(Crypto::AesMixColumns { inverse: true })),
            // pmull2 v1.1q, v2.2d, v3.2d
            (0x4ee3_e041, Some(Crypto::CarrylessMultiply { upper: true })),
            // pmull v1.8h, v2.8b, v3.8b
            (0x0e23_e041, None),
            // sha1p q1, s2, v3.4s
            (0x5e03_1041, Some(Crypto::Sha1Rounds(Sha1Function::Parity))),
            // sha256h2 q1, q2, v3.4s
            (0x5e03_5041, Some(Crypto::Sha256Rounds { second: true })),
            // sha512h q1, q2, v3.2d
            (0xce63_8041, Some(Crypto::Sha512Rounds { second: false })),
            // sha512h2 q1, q2, v3.2d
            (0xce63_8441, Some(Crypto::Sha512Rounds { second: true })),
            // xar v1.2d, v2.2d, v3.2d, #17
            (
                0xce83_4441,
                Some(Crypto::ExclusiveOrAndRotate { amount: 17 }),
            ),
            // sm4e v1.4s, v2.4s
            (
                0xcec0_8441,
                Some(Crypto::BlockCipher(Sm4Rounds::Encryption)),
            ),
            // sm4ekey v1.4s, v2.4s, v3.4s
            (
                0xce63_c841,
                Some(Crypto::BlockCipher(Sm4Rounds::KeySchedule)),
            ),
            // sm3ss1 v1.4s, v2.4s, v3.4s, v4.4s
            (0xce43_1041, None),
        ] {
            let decoded = CryptoInstruction::decode(Word(word));
            assert_eq!(decoded, expected, "{word:#010x}");
        }
    }
}
