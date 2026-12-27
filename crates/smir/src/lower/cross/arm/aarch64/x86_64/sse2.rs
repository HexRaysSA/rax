//! SSE2 sequences for the SSSE3 to SSE4.2 instructions of the lowerings.
//!
//! [`Aarch64X86_64Lowerer::sse`] and [`Aarch64X86_64Lowerer::sse_imm`] encode a
//! sequence in place of the instruction on a host without them. It has the same
//! operands and the same result, and like the instruction it changes no other
//! register and no flag. Values of the two scratch registers that a sequence
//! takes wait in the frame meanwhile.

use crate::ir::ops::{X86AluEncoding, X86SsePrefix};
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::regalloc::PhysReg;

use super::asm::*;
use super::float::FloatShape;
use super::float_convert::SUPPRESS_INEXACT;
use super::float_environment::rounding_mxcsr;
use super::{ACC, Aarch64X86_64Lowerer};

/// Offsets in the frame block of the sequences, after 16 bytes for each of up to
/// three scratch registers.
const SAVED_ACC: i32 = 48;
const SAVED_MXCSR: i32 = 56;
const RESULT: i32 = 64;
/// A table for [`PSHUFB`]: 16 elements, and zeros for the other indices.
const TABLE: i32 = 80;
const INDICES: i32 = 112;
const BLOCK_BYTES: usize = 128;

/// The first powers of two from which on all numbers of the type are integral.
const TWO_POW_23: u32 = 0x4B00_0000;
const TWO_POW_52: u64 = 0x4330_0000_0000_0000;

/// Opcode of OR for [`X86Emitter::emit_alu_mem_disp`].
///
/// [`X86Emitter::emit_alu_mem_disp`]: crate::lower::x86_64::X86Emitter::emit_alu_mem_disp
const OR_OPCODE: u8 = 0x08;

/// `value` in every word.
const fn words(value: u32) -> u128 {
    value as u128 * 0x0000_0001_0000_0001_0000_0001_0000_0001
}

/// Whether there is a sequence for `op`. Instructions of other extensions are
/// only used after a check for them.
fn has_sequence(op: Sse) -> bool {
    !op.is_sse2()
        && ![AESIMC, AESENC, AESENCLAST, AESDECLAST, PCLMULQDQ]
            .into_iter()
            .chain([SHA256RNDS2, SHA256MSG1, SHA256MSG2, SHA1RNDS4])
            .any(|other| op == other)
}

impl Aarch64X86_64Lowerer {
    /// Emit an SSE2 sequence for `op register, operand, immediate` if the host
    /// lacks the instruction. Returns whether it did.
    pub(super) fn emit_sse2_sequence(
        &mut self,
        op: Sse,
        register: PhysReg,
        operand: PhysReg,
        immediate: u8,
    ) -> bool {
        if self.host.sse42 || !has_sequence(op) {
            return false;
        }
        if self.emit_sse2_extension(op, register, operand) {
            return true;
        }
        let block = self.sse2_block();
        let scratches: [PhysReg; 2] = self.take_vectors([register, operand]);
        match op {
            PALIGNR => {
                let [low, _] = scratches;
                self.copy_vector(low, operand);
                self.vector_shift_imm(PSRLDQ, low, immediate);
                self.vector_shift_imm(PSLLDQ, register, 16 - immediate);
                self.sse(POR, register, low);
            }
            INSERTPS => {
                self.emit_sse2_insert_word(block, register, operand, immediate, scratches[0]);
            }
            PSHUFB => self.emit_sse2_table(block, register, operand, scratches[0]),
            _ => self.emit_sse2_arithmetic(op, register, operand, scratches),
        }
        self.restore_vectors(scratches);
        true
    }

    /// Save `N` of the scratch registers that are not in `used`.
    fn take_vectors<const N: usize, const USED: usize>(
        &mut self,
        used: [PhysReg; USED],
    ) -> [PhysReg; N] {
        const { assert!(N + USED <= 6) };
        let block = self.sse2_block();
        let mut free = [X0, X1, X2, X3, X4, X5]
            .into_iter()
            .filter(|register| !used.contains(register));
        std::array::from_fn(|index| {
            let register = free.next().expect("more registers than uses");
            self.store_vector128(block.offset(16 * index as i32), register);
            register
        })
    }

    fn restore_vectors(&mut self, registers: impl IntoIterator<Item = PhysReg>) {
        let block = self.sse2_block();
        for (index, register) in registers.into_iter().enumerate() {
            self.load_vector128(register, block.offset(16 * index as i32));
        }
    }

    fn sse2_block(&mut self) -> Mem {
        let block = match self.sse2_block {
            Some(block) => block,
            None => {
                let block = self.frame_slot(BLOCK_BYTES);
                self.sse2_block = Some(block);
                block
            }
        };
        Self::frame_mem(block)
    }

    /// Widen the low elements of `operand`. Returns `false` for other
    /// instructions.
    fn emit_sse2_extension(&mut self, op: Sse, register: PhysReg, operand: PhysReg) -> bool {
        // The elements move to the high part of the wider ones.
        let (unpacks, shift, bits): (&[Sse], ShiftImm, u8) = match op {
            PMOVZXBW => (&[PUNPCKLBW], PSRLW_IMM, 8),
            PMOVSXBW => (&[PUNPCKLBW], PSRAW_IMM, 8),
            PMOVZXBD => (&[PUNPCKLBW, PUNPCKLWD], PSRLD_IMM, 24),
            PMOVSXBD => (&[PUNPCKLBW, PUNPCKLWD], PSRAD_IMM, 24),
            PMOVZXWD => (&[PUNPCKLWD], PSRLD_IMM, 16),
            PMOVSXWD => (&[PUNPCKLWD], PSRAD_IMM, 16),
            PMOVZXDQ => (&[PUNPCKLDQ], PSRLQ_IMM, 32),
            _ => return false,
        };
        self.copy_vector(register, operand);
        for unpack in unpacks {
            self.sse(*unpack, register, register);
        }
        self.vector_shift_imm(shift, register, bits);
        true
    }

    /// The instructions on elements. `operand` may be `register`, which changes
    /// only after the last use of `operand`.
    fn emit_sse2_arithmetic(
        &mut self,
        op: Sse,
        register: PhysReg,
        operand: PhysReg,
        [first, second]: [PhysReg; 2],
    ) {
        match op {
            PMOVSXDQ => {
                self.copy_vector(first, operand);
                self.vector_shift_imm(PSRAD_IMM, first, 31);
                self.copy_vector(register, operand);
                self.sse(PUNPCKLDQ, register, first);
            }
            PABSB | PABSW => {
                // Of a number and its negative, the absolute value is the lower
                // unsigned byte and the higher signed halfword.
                let (subtract, select) = if op == PABSB {
                    (PSUBB, PMINUB)
                } else {
                    (PSUBW, PMAXSW)
                };
                self.zero_vector(first);
                self.sse(subtract, first, operand);
                self.copy_vector(register, operand);
                self.sse(select, register, first);
            }
            PABSD => {
                self.copy_vector(first, operand);
                self.vector_shift_imm(PSRAD_IMM, first, 31);
                self.copy_vector(register, operand);
                self.sse(PXOR, register, first);
                self.sse(PSUBD, register, first);
            }
            PMADDUBSW => {
                // The products of the even bytes, then those of the odd ones.
                self.copy_vector(first, operand);
                self.vector_shift_imm(PSLLW_IMM, first, 8);
                self.vector_shift_imm(PSRAW_IMM, first, 8);
                self.copy_vector(second, register);
                self.vector_shift_imm(PSLLW_IMM, second, 8);
                self.vector_shift_imm(PSRLW_IMM, second, 8);
                self.sse(PMULLW, second, first);
                self.copy_vector(first, operand);
                self.vector_shift_imm(PSRAW_IMM, first, 8);
                self.vector_shift_imm(PSRLW_IMM, register, 8);
                self.sse(PMULLW, register, first);
                self.sse(PADDSW, register, second);
            }
            PMULHRSW => {
                // Bits 30:15 of the product, plus bit 14.
                self.copy_vector(first, register);
                self.sse(PMULLW, first, operand);
                self.sse(PMULHW, register, operand);
                self.copy_vector(second, first);
                self.vector_shift_imm(PSRLW_IMM, second, 15);
                self.vector_shift_imm(PSLLW_IMM, first, 1);
                self.vector_shift_imm(PSRLW_IMM, first, 15);
                self.vector_shift_imm(PSLLW_IMM, register, 1);
                self.sse(POR, register, second);
                self.sse(PADDW, register, first);
            }
            PMULDQ => {
                // The unsigned product is too large by the other factor times 2^32
                // for each negative one.
                self.copy_vector(first, register);
                self.vector_shift_imm(PSRAD_IMM, first, 31);
                self.sse(PAND, first, operand);
                self.copy_vector(second, operand);
                self.vector_shift_imm(PSRAD_IMM, second, 31);
                self.sse(PAND, second, register);
                self.sse(PADDD, first, second);
                self.vector_shift_imm(PSLLQ_IMM, first, 32);
                self.sse(PMULUDQ, register, operand);
                self.sse(PSUBQ, register, first);
            }
            PMULLD => {
                self.copy_vector(first, register);
                self.vector_shift_imm(PSRLQ_IMM, first, 32);
                self.copy_vector(second, operand);
                self.vector_shift_imm(PSRLQ_IMM, second, 32);
                self.sse(PMULUDQ, first, second);
                self.sse(PMULUDQ, register, operand);
                self.sse_imm(PSHUFD, register, register, 0b1000);
                self.sse_imm(PSHUFD, first, first, 0b1000);
                self.sse(PUNPCKLDQ, register, first);
            }
            PCMPEQQ => {
                self.sse(PCMPEQD, register, operand);
                self.sse_imm(PSHUFD, first, register, 0b1011_0001);
                self.sse(PAND, register, first);
            }
            PCMPGTQ => {
                // Between equal upper words, the borrow of the lower ones decides.
                self.copy_vector(first, operand);
                self.sse(PSUBQ, first, register);
                self.copy_vector(second, register);
                self.sse(PCMPEQD, second, operand);
                self.sse(PAND, first, second);
                self.sse(PCMPGTD, register, operand);
                self.sse(POR, register, first);
                self.vector_shift_imm(PSRAD_IMM, register, 31);
                self.sse_imm(PSHUFD, register, register, 0b1111_0101);
            }
            PACKUSDW => {
                // PACKSSDW saturates at the same places if the words are lower by
                // 0x8000. Negative ones become zero first.
                self.copy_vector(second, operand);
                self.vector_shift_imm(PSRAD_IMM, second, 31);
                self.sse(PANDN, second, operand);
                self.copy_vector(first, register);
                self.vector_shift_imm(PSRAD_IMM, first, 31);
                self.sse(PANDN, first, register);
                self.copy_vector(register, first);
                self.load_constant(first, words(0x8000));
                self.sse(PSUBD, register, first);
                self.sse(PSUBD, second, first);
                self.sse(PACKSSDW, register, second);
                self.load_constant(first, words(0x8000_8000));
                self.sse(PXOR, register, first);
            }
            PMINSB | PMAXSB => {
                let unsigned = if op == PMINSB { PMINUB } else { PMAXUB };
                self.load_constant(first, words(0x8080_8080));
                self.copy_vector(second, operand);
                self.sse(PXOR, second, first);
                self.sse(PXOR, register, first);
                self.sse(unsigned, register, second);
                self.sse(PXOR, register, first);
            }
            PMINUW | PMAXUW => {
                // How much `register` exceeds `operand`.
                self.copy_vector(first, register);
                self.sse(PSUBUSW, first, operand);
                if op == PMINUW {
                    self.sse(PSUBW, register, first);
                } else {
                    self.copy_vector(register, operand);
                    self.sse(PADDW, register, first);
                }
            }
            PMINSD | PMAXSD | PMINUD | PMAXUD => {
                // Set `first` where `register` is greater.
                if matches!(op, PMINUD | PMAXUD) {
                    self.load_constant(first, words(0x8000_0000));
                    self.copy_vector(second, operand);
                    self.sse(PXOR, second, first);
                    self.sse(PXOR, first, register);
                    self.sse(PCMPGTD, first, second);
                } else {
                    self.copy_vector(first, register);
                    self.sse(PCMPGTD, first, operand);
                }
                let (greater, other) = if matches!(op, PMINSD | PMINUD) {
                    (operand, register)
                } else {
                    (register, operand)
                };
                self.copy_vector(second, greater);
                self.sse(PAND, second, first);
                self.sse(PANDN, first, other);
                self.sse(POR, first, second);
                self.copy_vector(register, first);
            }
            _ => unreachable!("no SSE2 sequence for {op:?}"),
        }
    }

    /// Replace element `lane`, which has `width`, of `register` by the low bits of
    /// `value`.
    pub(super) fn emit_sse2_insert_element(
        &mut self,
        register: PhysReg,
        value: PhysReg,
        width: OpWidth,
        lane: u8,
    ) {
        let result = self.sse2_block().offset(RESULT);
        self.store_vector128(result, register);
        let position = result.disp + i32::from(lane) * width.bytes() as i32;
        self.asm().emit_mov_mr(result.base, position, value, width);
        self.load_vector128(register, result);
    }

    /// [`INSERTPS`] of a register.
    fn emit_sse2_insert_word(
        &mut self,
        block: Mem,
        register: PhysReg,
        operand: PhysReg,
        immediate: u8,
        scratch: PhysReg,
    ) {
        let word = |offset, number| block.offset(offset + 4 * i32::from(number));
        self.store_vector128(block.offset(TABLE), operand);
        self.store_vector128(block.offset(RESULT), register);
        self.load_vector32(scratch, word(TABLE, immediate >> 6));
        self.store_vector32(word(RESULT, immediate >> 4 & 3), scratch);
        self.zero_vector(scratch);
        for number in (0..4).filter(|number| immediate >> number & 1 != 0) {
            self.store_vector32(word(RESULT, number), scratch);
        }
        self.load_vector128(register, block.offset(RESULT));
    }

    /// [`PSHUFB`]: replace each byte of `register` by the one that the same byte
    /// of `indices` selects, or by zero if that is negative.
    fn emit_sse2_table(
        &mut self,
        block: Mem,
        register: PhysReg,
        indices: PhysReg,
        scratch: PhysReg,
    ) {
        // Every negative index becomes 16.
        const NEGATIVE: u128 = words(0x8f8f_8f8f);
        const LAST: u128 = words(0x1010_1010);

        self.store_vector128(block.offset(TABLE), register);
        self.load_constant(scratch, NEGATIVE);
        self.sse(PAND, scratch, indices);
        self.load_constant(register, LAST);
        self.sse(PMINUB, register, scratch);
        self.store_vector128(block.offset(INDICES), register);
        self.zero_vector(scratch);
        self.store_vector128(block.offset(TABLE + 16), scratch);

        let (byte, auto) = (OpWidth::W8, DispSize::Auto);
        let mut e = self.asm();
        e.emit_mov_mr(block.base, block.disp + SAVED_ACC, ACC, OpWidth::W64);
        for index in 0..16 {
            let position = block.disp + INDICES + index;
            e.emit_movzx_rm_disp(ACC, block.base, position, auto, byte, OpWidth::W32);
            let base = Some(block.base);
            let table = block.disp + TABLE;
            e.emit_movzx_rm_sib_disp(ACC, base, ACC, 1, table, auto, byte, OpWidth::W32);
            e.emit_mov_mr(block.base, block.disp + RESULT + index, ACC, byte);
        }
        e.emit_mov_rm(ACC, block.base, block.disp + SAVED_ACC, OpWidth::W64);
        self.load_vector128(register, block.offset(RESULT));
    }

    /// `ROUNDPS result, source, mode` or one of its other forms for elements that
    /// are numbers. `mode` is an explicit one, and `result` is not `source`.
    pub(super) fn emit_sse2_round(
        &mut self,
        shape: FloatShape,
        mode: u8,
        result: PhysReg,
        source: PhysReg,
    ) {
        debug_assert!(result != source && mode & !SUPPRESS_INEXACT <= 3);
        let saved_mxcsr = self.sse2_block().disp + SAVED_MXCSR;
        let scratches: [PhysReg; 3] = self.take_vectors([result, source]);
        let [sign, limit, small] = scratches;
        // Compute all elements. The unused ones can only change MXCSR.
        let packed = shape.type_prefix();
        self.emit_store_mxcsr(saved_mxcsr);
        self.load_mxcsr_constant(rounding_mxcsr(mode & !SUPPRESS_INEXACT));

        // From this limit on, every number is integral. The sum of the limit and a
        // smaller number is rounded to an integer.
        self.load_constant(sign, shape.sign_mask());
        self.vector_op(ANDNPS, small, sign, source);
        self.sse(ANDPS, sign, source);
        self.load_constant(limit, shape.splat(TWO_POW_23, TWO_POW_52));
        self.sse_imm(CMP.with_prefix(packed), small, limit, CMP_LT);
        self.sse(ORPS, limit, sign);
        self.copy_vector(result, source);
        self.sse(ADD.with_prefix(packed), result, limit);
        self.sse(SUB.with_prefix(packed), result, limit);
        // A zero has the sign of the rounding mode.
        self.load_constant(limit, shape.sign_mask());
        self.sse(ANDNPS, limit, result);
        self.sse(ORPS, limit, sign);
        self.sse(ANDPS, limit, small);
        self.sse(ANDNPS, small, source);
        self.vector_op(ORPS, result, limit, small);
        self.emit_load_mxcsr(saved_mxcsr);

        if mode & SUPPRESS_INEXACT == 0 {
            // Convert 0.5 to an integer for each used element that has changed.
            let used = u128::MAX >> (128 - 8 * shape.bytes());
            self.vector_op(PXOR, small, result, source);
            self.zero_vector(limit);
            self.sse(PCMPEQD, small, limit);
            self.load_constant(limit, words(0.5f32.to_bits()) & used);
            self.sse(PANDN, small, limit);
            self.sse(CVT_WORDS.with_prefix(X86SsePrefix::OpSize), small, small);
        }
        self.restore_vectors(scratches);
    }

    /// Shift each word, or doubleword if `double`, of `source` by the unsigned
    /// number in the same element of `counts`. `shift` is the instruction that
    /// shifts all elements by one number.
    pub(super) fn emit_sse2_element_shift(
        &mut self,
        shift: Sse,
        double: bool,
        dst: PhysReg,
        source: PhysReg,
        counts: PhysReg,
    ) {
        let block = self.sse2_block();
        let [count]: [PhysReg; 1] = self.take_vectors([dst, source, counts]);
        self.store_vector128(block.offset(TABLE), source);
        self.store_vector128(block.offset(INDICES), counts);
        let bytes = if double { 8 } else { 4 };
        for offset in (0..16).step_by(bytes) {
            let element = block.offset(TABLE + offset);
            let number = block.offset(INDICES + offset);
            if double {
                self.load_vector64(dst, element);
                self.load_vector64(count, number);
                self.sse(shift, dst, count);
                self.store_vector64(element, dst);
            } else {
                self.load_vector32(dst, element);
                self.load_vector32(count, number);
                self.sse(shift, dst, count);
                self.store_vector32(element, dst);
            }
        }
        self.restore_vectors([count]);
        self.load_vector128(dst, block.offset(TABLE));
    }

    /// Clear ZF if a bit of `register` is set, and set it if not.
    pub(super) fn emit_sse2_bit_test(&mut self, register: PhysReg) {
        let block = self.sse2_block();
        self.store_vector128(block.offset(RESULT), register);
        let (base, saved) = (block.base, block.disp + SAVED_ACC);
        let result = block.disp + RESULT;
        let mut e = self.asm();
        e.emit_mov_mr(base, saved, ACC, OpWidth::W64);
        e.emit_mov_rm(ACC, base, result, OpWidth::W64);
        e.emit_alu_mem_disp(
            OR_OPCODE,
            ACC,
            base,
            result + 8,
            DispSize::Auto,
            OpWidth::W64,
            X86AluEncoding::RegRm,
        );
        e.emit_mov_rm(ACC, base, saved, OpWidth::W64); // keeps the flags
    }
}
