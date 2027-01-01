//! Vector instructions, constants and memory operands of the emitted code.
//!
//! Vector instructions are named by [`Sse`] descriptors, so a lowering can pick
//! the three-operand VEX form on hosts with AVX and a copy with the legacy form
//! elsewhere. VEX instructions here are 128 bits wide and leave no dirty upper
//! halves, so both encodings may be mixed.

use crate::ir::ops::{X86SsePrefix, X86VecMap};
use crate::ir::types::{DispSize, OpWidth, VecWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Emitter;
use crate::lower::x86_64::older_hosts::steps::Insn;
use crate::lower::x86_64::older_hosts::{Source, VexInstruction, replace, replace_cipher};

use super::Aarch64X86_64Lowerer;

/// Scratch vector registers of one operation. `XMM8` and up hold guest
/// registers, `XMM6` and `XMM7` temporaries.
pub(super) const X0: PhysReg = PhysReg::Xmm(0);
pub(super) const X1: PhysReg = PhysReg::Xmm(1);
pub(super) const X2: PhysReg = PhysReg::Xmm(2);
pub(super) const X3: PhysReg = PhysReg::Xmm(3);
pub(super) const X4: PhysReg = PhysReg::Xmm(4);
/// Free only between instructions that take one register for both the result and
/// the first operand, because [`Aarch64X86_64Lowerer::vector_op`] uses it on
/// hosts without AVX.
pub(super) const X5: PhysReg = PhysReg::Xmm(5);

/// One SSE instruction: mandatory prefix, opcode map and opcode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sse {
    prefix: X86SsePrefix,
    map: X86VecMap,
    opcode: u8,
    /// Exchanging the sources does not change the result.
    commutes: bool,
}

impl Sse {
    const fn new(prefix: X86SsePrefix, map: X86VecMap, opcode: u8) -> Self {
        Self {
            prefix,
            map,
            opcode,
            commutes: false,
        }
    }

    const fn commutative(self) -> Self {
        Self {
            commutes: true,
            ..self
        }
    }

    /// Whether every x86-64 processor has the instruction.
    pub(super) fn is_sse2(self) -> bool {
        self.map == X86VecMap::Map0F
    }

    /// The same operation on the element type that `prefix` selects.
    pub(super) const fn with_prefix(self, prefix: X86SsePrefix) -> Self {
        Self { prefix, ..self }
    }

    const fn prefix_byte(self) -> Option<u8> {
        match self.prefix {
            X86SsePrefix::None => None,
            X86SsePrefix::OpSize => Some(0x66),
            X86SsePrefix::Rep => Some(0xF3),
            X86SsePrefix::Repne => Some(0xF2),
        }
    }
}

impl From<Sse> for Insn {
    fn from(op: Sse) -> Self {
        Self {
            map: match op.map {
                X86VecMap::Map0F38 => 2,
                X86VecMap::Map0F3A => 3,
                _ => 1,
            },
            prefix: match op.prefix {
                X86SsePrefix::None => 0,
                X86SsePrefix::OpSize => 1,
                X86SsePrefix::Rep => 2,
                X86SsePrefix::Repne => 3,
            },
            opcode: op.opcode,
            wide: false,
        }
    }
}

const fn int(opcode: u8) -> Sse {
    Sse::new(X86SsePrefix::OpSize, X86VecMap::Map0F, opcode)
}

const fn int38(opcode: u8) -> Sse {
    Sse::new(X86SsePrefix::OpSize, X86VecMap::Map0F38, opcode)
}

const fn int3a(opcode: u8) -> Sse {
    Sse::new(X86SsePrefix::OpSize, X86VecMap::Map0F3A, opcode)
}

/// A floating-point instruction, whose prefix selects the element type.
const fn float(opcode: u8) -> Sse {
    Sse::new(X86SsePrefix::None, X86VecMap::Map0F, opcode)
}

// SSE2 integer instructions.
pub(super) const PUNPCKLBW: Sse = int(0x60);
pub(super) const PUNPCKLWD: Sse = int(0x61);
pub(super) const PUNPCKLDQ: Sse = int(0x62);
pub(super) const PACKSSWB: Sse = int(0x63);
pub(super) const PCMPGTB: Sse = int(0x64);
pub(super) const PCMPGTW: Sse = int(0x65);
pub(super) const PCMPGTD: Sse = int(0x66);
pub(super) const PACKUSWB: Sse = int(0x67);
pub(super) const PUNPCKHBW: Sse = int(0x68);
pub(super) const PUNPCKHWD: Sse = int(0x69);
pub(super) const PUNPCKHDQ: Sse = int(0x6A);
pub(super) const PACKSSDW: Sse = int(0x6B);
pub(super) const PUNPCKLQDQ: Sse = int(0x6C);
pub(super) const PUNPCKHQDQ: Sse = int(0x6D);
pub(super) const MOVDQA: Sse = int(0x6F);
pub(super) const PSHUFD: Sse = int(0x70);
pub(super) const PCMPEQB: Sse = int(0x74).commutative();
pub(super) const PCMPEQW: Sse = int(0x75).commutative();
pub(super) const PCMPEQD: Sse = int(0x76).commutative();
pub(super) const PSRLW: Sse = int(0xD1);
pub(super) const PSRLD: Sse = int(0xD2);
pub(super) const PSRLQ: Sse = int(0xD3);
pub(super) const PADDQ: Sse = int(0xD4).commutative();
pub(super) const PMULLW: Sse = int(0xD5).commutative();
pub(super) const PSUBUSB: Sse = int(0xD8);
pub(super) const PSUBUSW: Sse = int(0xD9);
pub(super) const PMINUB: Sse = int(0xDA).commutative();
pub(super) const PAND: Sse = int(0xDB).commutative();
pub(super) const PADDUSB: Sse = int(0xDC).commutative();
pub(super) const PADDUSW: Sse = int(0xDD).commutative();
pub(super) const PMAXUB: Sse = int(0xDE).commutative();
/// `!first & second`.
pub(super) const PANDN: Sse = int(0xDF);
pub(super) const PAVGB: Sse = int(0xE0).commutative();
pub(super) const PSRAW: Sse = int(0xE1);
pub(super) const PSRAD: Sse = int(0xE2);
pub(super) const PAVGW: Sse = int(0xE3).commutative();
pub(super) const PMULHUW: Sse = int(0xE4).commutative();
pub(super) const PMULHW: Sse = int(0xE5).commutative();
pub(super) const PSUBSB: Sse = int(0xE8);
pub(super) const PSUBSW: Sse = int(0xE9);
pub(super) const PMINSW: Sse = int(0xEA).commutative();
pub(super) const POR: Sse = int(0xEB).commutative();
pub(super) const PADDSB: Sse = int(0xEC).commutative();
pub(super) const PADDSW: Sse = int(0xED).commutative();
pub(super) const PMAXSW: Sse = int(0xEE).commutative();
pub(super) const PXOR: Sse = int(0xEF).commutative();
pub(super) const PSLLW: Sse = int(0xF1);
pub(super) const PSLLD: Sse = int(0xF2);
pub(super) const PSLLQ: Sse = int(0xF3);
pub(super) const PMULUDQ: Sse = int(0xF4).commutative();
pub(super) const PMADDWD: Sse = int(0xF5).commutative();
pub(super) const PSADBW: Sse = int(0xF6).commutative();
pub(super) const PSUBB: Sse = int(0xF8);
pub(super) const PSUBW: Sse = int(0xF9);
pub(super) const PSUBD: Sse = int(0xFA);
pub(super) const PSUBQ: Sse = int(0xFB);
pub(super) const PADDB: Sse = int(0xFC).commutative();
pub(super) const PADDW: Sse = int(0xFD).commutative();
pub(super) const PADDD: Sse = int(0xFE).commutative();
/// Low doubleword, with the upper one cleared.
pub(super) const MOVQ: Sse = Sse::new(X86SsePrefix::Rep, X86VecMap::Map0F, 0x7E);
pub(super) const PSHUFLW: Sse = Sse::new(X86SsePrefix::Repne, X86VecMap::Map0F, 0x70);
pub(super) const PSHUFHW: Sse = Sse::new(X86SsePrefix::Rep, X86VecMap::Map0F, 0x70);
pub(super) const SHUFPS: Sse = float(0xC6);
pub(super) const SHUFPD: Sse = int(0xC6);

// SSSE3 and SSE4 instructions.
pub(super) const PSHUFB: Sse = int38(0x00);
pub(super) const PHADDW: Sse = int38(0x01);
pub(super) const PHADDD: Sse = int38(0x02);
/// Unsigned bytes of the first source times signed bytes of the second.
pub(super) const PMADDUBSW: Sse = int38(0x04);
pub(super) const PMULHRSW: Sse = int38(0x0B).commutative();
/// Sets ZF if both registers have no common bit.
pub(super) const PTEST: Sse = int38(0x17);
pub(super) const PABSB: Sse = int38(0x1C);
pub(super) const PABSW: Sse = int38(0x1D);
pub(super) const PABSD: Sse = int38(0x1E);
pub(super) const PMOVSXBW: Sse = int38(0x20);
pub(super) const PMOVSXBD: Sse = int38(0x21);
pub(super) const PMOVSXWD: Sse = int38(0x23);
pub(super) const PMOVSXDQ: Sse = int38(0x25);
pub(super) const PMULDQ: Sse = int38(0x28).commutative();
pub(super) const PCMPEQQ: Sse = int38(0x29).commutative();
pub(super) const PACKUSDW: Sse = int38(0x2B);
pub(super) const PMOVZXBW: Sse = int38(0x30);
pub(super) const PMOVZXBD: Sse = int38(0x31);
pub(super) const PMOVZXWD: Sse = int38(0x33);
pub(super) const PMOVZXDQ: Sse = int38(0x35);
pub(super) const PCMPGTQ: Sse = int38(0x37);
pub(super) const PMINSB: Sse = int38(0x38).commutative();
pub(super) const PMINSD: Sse = int38(0x39).commutative();
pub(super) const PMINUW: Sse = int38(0x3A).commutative();
pub(super) const PMINUD: Sse = int38(0x3B).commutative();
pub(super) const PMAXSB: Sse = int38(0x3C).commutative();
pub(super) const PMAXSD: Sse = int38(0x3D).commutative();
pub(super) const PMAXUW: Sse = int38(0x3E).commutative();
pub(super) const PMAXUD: Sse = int38(0x3F).commutative();
pub(super) const PMULLD: Sse = int38(0x40).commutative();
pub(super) const ROUNDPS: Sse = int3a(0x08);
pub(super) const ROUNDPD: Sse = int3a(0x09);
pub(super) const ROUNDSS: Sse = int3a(0x0A);
pub(super) const ROUNDSD: Sse = int3a(0x0B);
pub(super) const PALIGNR: Sse = int3a(0x0F);
pub(super) const INSERTPS: Sse = int3a(0x21);

/// An instruction of the SHA extensions.
const fn sha(map: X86VecMap, opcode: u8) -> Sse {
    Sse::new(X86SsePrefix::None, map, opcode)
}

// Instructions of the cryptographic extensions. [`Aarch64X86_64Lowerer::emit_cipher`]
// encodes the first five, and [`Aarch64X86_64Lowerer::sse`] the others.
pub(super) const AESIMC: Sse = int38(0xDB);
pub(super) const AESENC: Sse = int38(0xDC);
pub(super) const AESENCLAST: Sse = int38(0xDD);
pub(super) const AESDECLAST: Sse = int38(0xDF);
pub(super) const PCLMULQDQ: Sse = int3a(0x44);
/// Two rounds with the words in `XMM0`. The first operand has C, D, G and H, and
/// becomes the new A, B, E and F. The second one has the old ones.
pub(super) const SHA256RNDS2: Sse = sha(X86VecMap::Map0F38, 0xCB);
pub(super) const SHA256MSG1: Sse = sha(X86VecMap::Map0F38, 0xCC);
pub(super) const SHA256MSG2: Sse = sha(X86VecMap::Map0F38, 0xCD);
/// Four rounds, whose function the immediate operand selects.
pub(super) const SHA1RNDS4: Sse = sha(X86VecMap::Map0F3A, 0xCC);

// Floating-point instructions of the SSE and SSE2 sets.
pub(super) const UCOMIS: Sse = float(0x2E);
pub(super) const COMIS: Sse = float(0x2F);
pub(super) const SQRT: Sse = float(0x51);
pub(super) const ANDPS: Sse = float(0x54).commutative();
pub(super) const ANDNPS: Sse = float(0x55);
pub(super) const ORPS: Sse = float(0x56).commutative();
pub(super) const XORPS: Sse = float(0x57).commutative();
pub(super) const ADD: Sse = float(0x58);
pub(super) const MUL: Sse = float(0x59);
/// Between F32 and F64. The prefix selects the source type.
pub(super) const CVT_FLOAT: Sse = float(0x5A);
/// Between signed words and F32. Without a prefix it converts to F32, with
/// `OpSize` it rounds to an integer, and with `Rep` it truncates to one.
pub(super) const CVT_WORDS: Sse = float(0x5B);
pub(super) const SUB: Sse = float(0x5C);
pub(super) const MIN: Sse = float(0x5D);
pub(super) const DIV: Sse = float(0x5E);
pub(super) const MAX: Sse = float(0x5F);
pub(super) const CMP: Sse = float(0xC2);

/// Predicates of [`CMP`] that signal only for signaling NaNs.
pub(super) const CMP_EQ: u8 = 0;
pub(super) const CMP_UNORDERED: u8 = 3;
pub(super) const CMP_NOT_EQUAL: u8 = 4;
/// Predicates of [`CMP`] that signal for every NaN.
pub(super) const CMP_LT: u8 = 1;
pub(super) const CMP_LE: u8 = 2;

/// A host memory operand.
#[derive(Clone, Copy, Debug)]
pub(super) struct Mem {
    pub(super) base: PhysReg,
    pub(super) index: Option<PhysReg>,
    pub(super) disp: i32,
}

impl Mem {
    pub(super) fn at(base: PhysReg, disp: i32) -> Self {
        Self {
            base,
            index: None,
            disp,
        }
    }

    pub(super) fn offset(self, bytes: i32) -> Self {
        Self {
            disp: self.disp + bytes,
            ..self
        }
    }
}

/// 128-bit constants placed behind the code.
#[derive(Default)]
pub(super) struct ConstantPool {
    values: Vec<u128>,
    /// Offsets of RIP-relative displacements and the constants they address.
    uses: Vec<(usize, usize)>,
}

impl ConstantPool {
    pub(super) fn clear(&mut self) {
        self.values.clear();
        self.uses.clear();
    }

    fn index(&mut self, value: u128) -> usize {
        match self.values.iter().position(|&known| known == value) {
            Some(index) => index,
            None => {
                self.values.push(value);
                self.values.len() - 1
            }
        }
    }
}

impl Aarch64X86_64Lowerer {
    pub(super) fn asm(&mut self) -> X86Emitter<'_> {
        X86Emitter::new(&mut self.code)
    }

    /// Emit the legacy form `op register, operand`, or a sequence with the same
    /// effect on a host without the instruction.
    pub(super) fn sse(&mut self, op: Sse, register: PhysReg, operand: PhysReg) {
        if self.emit_sse2_sequence(op, register, operand, 0) {
            return;
        }
        let prefix = op.prefix_byte();
        let mut e = self.asm();
        match op.map {
            X86VecMap::Map0F => e.emit_sse_mov_rr(prefix, op.opcode, register, operand),
            _ => e.emit_sse_op38_rr(prefix, op.opcode, register, operand),
        }
    }

    /// Emit the legacy form `op register, operand, immediate`, or a sequence with
    /// the same effect on a host without the instruction.
    pub(super) fn sse_imm(&mut self, op: Sse, register: PhysReg, operand: PhysReg, immediate: u8) {
        if self.emit_sse2_sequence(op, register, operand, immediate) {
            return;
        }
        let prefix = op.prefix_byte();
        if op.map == X86VecMap::Map0F3A {
            self.asm()
                .emit_sse_op3a_rr_imm(prefix, op.opcode, register, operand, immediate);
        } else {
            self.sse(op, register, operand);
            self.code.emit_u8(immediate);
        }
    }

    /// Copy a whole vector register.
    pub(super) fn copy_vector(&mut self, dst: PhysReg, src: PhysReg) {
        if dst != src {
            self.sse(MOVDQA, dst, src);
        }
    }

    /// Compute `dst = first op second`. Every register may alias another one,
    /// and only `dst` changes. The VEX form of an operation with a single source
    /// is undefined with a first operand, so [`Self::sse`] has to encode those.
    pub(super) fn vector_op(&mut self, op: Sse, dst: PhysReg, first: PhysReg, second: PhysReg) {
        self.vector_op_with(op, dst, first, second, None);
    }

    /// [`Self::vector_op`] for an instruction with an immediate operand.
    pub(super) fn vector_op_imm(
        &mut self,
        op: Sse,
        dst: PhysReg,
        first: PhysReg,
        second: PhysReg,
        immediate: u8,
    ) {
        self.vector_op_with(op, dst, first, second, Some(immediate));
    }

    /// [`Self::vector_op`] with a constant as the second operand.
    pub(super) fn vector_op_constant(
        &mut self,
        op: Sse,
        dst: PhysReg,
        first: PhysReg,
        value: u128,
    ) {
        if !self.host.avx {
            self.load_constant(X5, value);
            return self.vector_op(op, dst, first, X5);
        }
        let index = self.constants.index(value);
        let displacement = self.asm().emit_vex_rm_pcrel(
            op.map,
            op.prefix,
            VecWidth::V128,
            false,
            op.opcode,
            dst,
            first.encoding(),
            0,
        );
        self.constants.uses.push((displacement, index));
    }

    fn vector_op_with(
        &mut self,
        op: Sse,
        dst: PhysReg,
        first: PhysReg,
        second: PhysReg,
        immediate: Option<u8>,
    ) {
        let swapped = op.commutes && dst == second;
        let (first, second) = if swapped {
            (second, first)
        } else {
            (first, second)
        };
        if self.host.avx && dst != first {
            self.asm().emit_vex_rrr(
                op.map,
                op.prefix,
                VecWidth::V128,
                false,
                op.opcode,
                dst,
                first,
                second,
            );
            if let Some(immediate) = immediate {
                self.code.emit_u8(immediate);
            }
            return;
        }
        let work = if dst == second && dst != first {
            X5
        } else {
            dst
        };
        self.copy_vector(work, first);
        match immediate {
            Some(immediate) => self.sse_imm(op, work, second, immediate),
            None => self.sse(op, work, second),
        }
        self.copy_vector(dst, work);
    }

    /// A VEX instruction without a legacy form. Unless `is_supported`, emit
    /// instructions of SSE4.2 with the same effect, which the host must have then.
    pub(super) fn emit_modern(
        &mut self,
        is_supported: bool,
        insn: Insn,
        [register, first, source]: [PhysReg; 3],
        immediate: Option<u8>,
    ) {
        let instruction = VexInstruction {
            insn,
            register: register.encoding(),
            first: first.encoding(),
            source: Source::Register(source.encoding()),
            immediate,
        };
        if !is_supported && let Some(replacement) = replace(instruction) {
            self.code.emit_bytes(&replacement.before);
            self.code.emit_bytes(&replacement.after);
            return;
        }
        let map = match insn.map {
            2 => X86VecMap::Map0F38,
            _ => X86VecMap::Map0F3A,
        };
        self.asm().emit_vex_rrr(
            map,
            X86SsePrefix::OpSize,
            VecWidth::V128,
            insn.wide,
            insn.opcode,
            register,
            first,
            source,
        );
        if let Some(immediate) = immediate {
            self.code.emit_u8(immediate);
        }
    }

    /// The legacy form of an instruction of AES-NI or PCLMULQDQ, or instructions of
    /// SSE4.2 with the same effect on a host without it.
    pub(super) fn emit_cipher(
        &mut self,
        op: Sse,
        register: PhysReg,
        operand: PhysReg,
        immediate: Option<u8>,
    ) {
        let is_supported = if op == PCLMULQDQ {
            self.host.pclmulqdq
        } else {
            self.host.aes
        };
        let instruction = VexInstruction {
            insn: op.into(),
            register: register.encoding(),
            first: register.encoding(),
            source: Source::Register(operand.encoding()),
            immediate,
        };
        if !is_supported && let Some(replacement) = replace_cipher(instruction) {
            self.code.emit_bytes(&replacement.before);
            self.code.emit_bytes(&replacement.after);
            return;
        }
        match immediate {
            Some(immediate) => self.sse_imm(op, register, operand, immediate),
            None => self.sse(op, register, operand),
        }
    }

    /// Shift the elements of `register` by `amount` bits, or for `PSLLDQ` and
    /// `PSRLDQ` by bytes.
    pub(super) fn vector_shift_imm(&mut self, shift: ShiftImm, register: PhysReg, amount: u8) {
        let ShiftImm { opcode, digit } = shift;
        let mut e = self.asm();
        e.code.emit_u8(0x66);
        if register.is_extended() {
            e.code.emit_u8(0x41);
        }
        e.code.emit_bytes(&[0x0F, opcode]);
        e.emit_modrm_digit(0b11, digit, register);
        e.code.emit_u8(amount);
    }

    /// Clear `register`.
    pub(super) fn zero_vector(&mut self, register: PhysReg) {
        self.sse(PXOR, register, register);
    }

    /// Set every bit of `register`.
    pub(super) fn ones_vector(&mut self, register: PhysReg) {
        self.sse(PCMPEQD, register, register);
    }

    /// Load `value` from the constant pool.
    pub(super) fn load_constant(&mut self, register: PhysReg, value: u128) {
        if value == 0 {
            return self.zero_vector(register);
        }
        if value == u128::MAX {
            return self.ones_vector(register);
        }
        let index = self.constants.index(value);
        // MOVDQU, because only the caller of the code knows its alignment.
        let displacement = self
            .asm()
            .emit_sse_mov_rm_pcrel(Some(0xF3), 0x6F, register, 0);
        self.constants.uses.push((displacement, index));
    }

    /// Move the low 64 bits of a general register to a vector register and
    /// clear the upper half.
    pub(super) fn gpr_to_vector(&mut self, dst: PhysReg, src: PhysReg) {
        self.asm()
            .emit_sse_fp_to_int_rr(0x66, 0x6E, dst, src, OpWidth::W64);
    }

    /// Move the low 64 bits of a vector register to a general register.
    pub(super) fn vector_to_gpr(&mut self, dst: PhysReg, src: PhysReg) {
        self.asm()
            .emit_sse_fp_to_int_rr(0x66, 0x7E, src, dst, OpWidth::W64);
    }

    /// Move the low 32 bits of a general register to a vector register and clear
    /// the rest.
    pub(super) fn gpr32_to_vector(&mut self, dst: PhysReg, src: PhysReg) {
        self.asm()
            .emit_sse_fp_to_int_rr(0x66, 0x6E, dst, src, OpWidth::W32);
    }

    /// Move the low 32 bits of a vector register to a general register.
    pub(super) fn vector_to_gpr32(&mut self, dst: PhysReg, src: PhysReg) {
        self.asm()
            .emit_sse_fp_to_int_rr(0x66, 0x7E, src, dst, OpWidth::W32);
    }

    fn vector_memory_op(&mut self, prefix: Option<u8>, opcode: u8, register: PhysReg, mem: Mem) {
        let mut e = self.asm();
        match mem.index {
            Some(index) => e.emit_sse_mov_rm_sib_disp(
                prefix,
                opcode,
                register,
                Some(mem.base),
                index,
                1,
                mem.disp,
                DispSize::Auto,
            ),
            None => {
                e.emit_sse_mov_rm_disp(prefix, opcode, register, mem.base, mem.disp, DispSize::Auto)
            }
        }
    }

    /// Load 16 unaligned bytes.
    pub(super) fn load_vector128(&mut self, register: PhysReg, mem: Mem) {
        self.vector_memory_op(Some(0xF3), 0x6F, register, mem);
    }

    /// Store 16 unaligned bytes.
    pub(super) fn store_vector128(&mut self, mem: Mem, register: PhysReg) {
        self.vector_memory_op(Some(0xF3), 0x7F, register, mem);
    }

    /// Load 16 bytes at a multiple of 16 with `MOVDQA`.
    pub(super) fn load_aligned_vector128(&mut self, register: PhysReg, mem: Mem) {
        self.vector_memory_op(Some(0x66), 0x6F, register, mem);
    }

    /// Store 16 bytes at a multiple of 16 with `MOVDQA`.
    pub(super) fn store_aligned_vector128(&mut self, mem: Mem, register: PhysReg) {
        self.vector_memory_op(Some(0x66), 0x7F, register, mem);
    }

    /// Load 8 bytes and clear the upper half.
    pub(super) fn load_vector64(&mut self, register: PhysReg, mem: Mem) {
        self.vector_memory_op(Some(0xF3), 0x7E, register, mem);
    }

    /// Load 8 bytes to the upper half.
    pub(super) fn load_vector_high64(&mut self, register: PhysReg, mem: Mem) {
        self.vector_memory_op(None, 0x16, register, mem);
    }

    /// Store the low 8 bytes.
    pub(super) fn store_vector64(&mut self, mem: Mem, register: PhysReg) {
        self.vector_memory_op(Some(0x66), 0xD6, register, mem);
    }

    /// Store the high 8 bytes.
    pub(super) fn store_vector_high64(&mut self, mem: Mem, register: PhysReg) {
        self.vector_memory_op(None, 0x17, register, mem);
    }

    /// Load 4 bytes and clear the rest.
    pub(super) fn load_vector32(&mut self, register: PhysReg, mem: Mem) {
        self.vector_memory_op(Some(0x66), 0x6E, register, mem);
    }

    /// Store the low 4 bytes.
    pub(super) fn store_vector32(&mut self, mem: Mem, register: PhysReg) {
        self.vector_memory_op(Some(0x66), 0x7E, register, mem);
    }

    /// `LDMXCSR` of a constant.
    pub(super) fn load_mxcsr_constant(&mut self, value: u32) {
        let index = self.constants.index(u128::from(value));
        self.code.emit_bytes(&[0x0F, 0xAE, 0x15]); // LDMXCSR [RIP + disp32]
        let displacement = self.code.position();
        self.code.emit_u32(0);
        self.constants.uses.push((displacement, index));
    }

    /// Load the address of a copy of `table`, whose size is a multiple of 16
    /// bytes, in the constant pool.
    pub(super) fn load_table_address(&mut self, register: PhysReg, table: &[u8]) {
        let blocks: Vec<u128> = table
            .chunks_exact(16)
            .map(|block| u128::from_le_bytes(block.try_into().unwrap()))
            .collect();
        debug_assert_eq!(16 * blocks.len(), table.len());
        let values = &mut self.constants.values;
        let known = values
            .windows(blocks.len())
            .position(|window| window == blocks);
        let index = known.unwrap_or_else(|| {
            values.extend(blocks);
            values.len() - table.len() / 16
        });
        let displacement = self.asm().emit_lea_pcrel(register, 0);
        self.constants.uses.push((displacement, index));
    }

    /// Place the constants behind the code and resolve their addresses.
    pub(super) fn emit_constants(&mut self) -> Result<(), LowerError> {
        if self.constants.values.is_empty() {
            return Ok(());
        }
        while self.code.position() % 16 != 0 {
            self.code.emit_u8(0xCC);
        }
        let start = self.code.position();
        let ConstantPool { values, uses } = std::mem::take(&mut self.constants);
        for value in values {
            self.code.emit_bytes(&value.to_le_bytes());
        }
        for (displacement, index) in uses {
            let target = start + index * 16;
            let distance = target as i64 - displacement as i64 - 4;
            let distance =
                i32::try_from(distance).map_err(|_| LowerError::RelocationOutOfRange {
                    offset: displacement,
                    target,
                })?;
            self.code.patch_i32(displacement, distance);
        }
        Ok(())
    }
}

/// A vector shift by an immediate: opcode and ModR/M digit.
#[derive(Clone, Copy, Debug)]
pub(super) struct ShiftImm {
    opcode: u8,
    digit: u8,
}

const fn shift_imm(opcode: u8, digit: u8) -> ShiftImm {
    ShiftImm { opcode, digit }
}

pub(super) const PSRLW_IMM: ShiftImm = shift_imm(0x71, 2);
pub(super) const PSRAW_IMM: ShiftImm = shift_imm(0x71, 4);
pub(super) const PSLLW_IMM: ShiftImm = shift_imm(0x71, 6);
pub(super) const PSRLD_IMM: ShiftImm = shift_imm(0x72, 2);
pub(super) const PSRAD_IMM: ShiftImm = shift_imm(0x72, 4);
pub(super) const PSLLD_IMM: ShiftImm = shift_imm(0x72, 6);
pub(super) const PSRLQ_IMM: ShiftImm = shift_imm(0x73, 2);
pub(super) const PSRLDQ: ShiftImm = shift_imm(0x73, 3);
pub(super) const PSLLQ_IMM: ShiftImm = shift_imm(0x73, 6);
pub(super) const PSLLDQ: ShiftImm = shift_imm(0x73, 7);
