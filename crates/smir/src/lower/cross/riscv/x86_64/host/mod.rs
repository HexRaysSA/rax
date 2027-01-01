//! x86-64 instruction selection for the RISC-V region compiler.
//!
//! `r11`, `xmm4` and `xmm5` belong to this module. Integer and scalar
//! floating-point code needs only the x86-64 baseline. Vector code uses VEX
//! encodings. On a host without AVX2, they become legacy instructions up to
//! SSE4.2, and so do those of AES-NI and PCLMULQDQ on a host without them, see
//! [`crate::lower::x86_64::older_hosts`].

mod conversions;
mod encoding;
mod environment;
mod half;
mod half_groups;
mod half_lanes;
mod integer;
mod simd;
mod special;

use rax_core::extensions::x86_64::{self as extensions, Extensions};

use self::encoding::*;
use crate::lower::LowerError;
use crate::lower::cross::riscv::engine::masm::{
    AesRound, Alu, Amo, Cc, DivResults, Farith, Fcmp, Fsz, Gpr, Label, Lane, Masm, Round,
    STACK_PROBE_BYTES, Shift, Simd, Unary, repeated_lane,
};
use crate::lower::return_table::ENTRY_BYTES;

const A: Gpr = 11;
/// Registers that a function of the System V ABI preserves, without `rsp`.
const PRESERVED: [Gpr; 6] = [15, 3, 5, 12, 13, 14];
/// Bytes of a page of the fast TLB.
const PAGE_BYTES: i32 = 4096;
/// The extensions of [`Features::modern`].
const MODERN: Extensions = Extensions::AVX2
    .with(Extensions::FMA)
    .with(Extensions::BMI1)
    .with(Extensions::BMI2)
    .with(Extensions::LZCNT)
    .with(Extensions::POPCNT);

/// The extensions of [`Features::vectors`].
const VECTORS: Extensions = Extensions::SSSE3
    .with(Extensions::SSE41)
    .with(Extensions::SSE42);

/// Optional host features.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Features {
    /// SSSE3, SSE4.1 and SSE4.2, or their VEX encodings with `modern`.
    pub vectors: bool,
    /// AVX2, FMA, BMI1, BMI2, LZCNT and POPCNT.
    pub modern: bool,
    /// AES instructions, used only together with `vectors`. Others replace them.
    pub aes: bool,
    /// Carry-less multiplication, used only together with `vectors`. Other
    /// instructions replace it.
    pub pclmul: bool,
    /// Conversions between binary16 and binary32, used only together with
    /// `modern`.
    pub f16c: bool,
    /// CMPXCHG16B.
    pub pair_swap: bool,
}

impl Features {
    /// What native code may use of the running host. There are no features when
    /// another architecture lowers code it cannot run.
    pub fn detect() -> Self {
        let host = extensions::host();
        let vectors = host.contains(VECTORS);
        let modern = vectors && host.contains(MODERN);
        Self {
            vectors,
            modern,
            aes: vectors && host.contains(Extensions::AES),
            pclmul: vectors && host.contains(Extensions::PCLMULQDQ),
            f16c: modern && host.contains(Extensions::F16C),
            pair_swap: host.contains(Extensions::CX16),
        }
    }

    /// Whether elements of vectors can be binary16 numbers. Every host has steps in
    /// place of F16C and FMA that lacks AVX2.
    pub fn half_lanes(&self) -> bool {
        self.f16c || self.vectors && !self.modern
    }
}

/// Instruction bytes with symbolic branch targets.
#[derive(Default)]
pub(super) struct Assembler {
    code: Code,
    features: Features,
    /// Offset from `rsp` of the bytes that the region frame does not use:
    /// 16 bytes for one sequence at a time, and [`Self::OPERAND`] and what
    /// follows it on a host without AVX2.
    private: i32,
    /// Targets of [`Masm::call`], each with the label of the code that removes the
    /// return address from the stack and continues there.
    called: Vec<(Label, Label)>,
}

impl Assembler {
    /// Offset in the private bytes of an operand that a legacy instruction would
    /// overwrite.
    const OPERAND: i32 = 16;
    /// Offset in the private bytes of the places of [`half_groups`].
    const GROUPS: i32 = 32;

    pub fn new(features: Features) -> Self {
        Self {
            code: Code::new(!features.modern),
            features,
            ..Self::default()
        }
    }

    /// Bytes to subtract from `rsp` for a frame of `size` bytes and the private
    /// ones.
    fn frame_bytes(&self, size: u32) -> u32 {
        // The return address and an odd number of registers keep rsp aligned.
        let padding = if PRESERVED.len() % 2 == 0 { 8 } else { 0 };
        let private = if self.features.modern {
            Self::OPERAND
        } else {
            Self::GROUPS + half_groups::PLACES_BYTES
        };
        size + private as u32 + padding
    }

    /// Operand with a repeated 64-bit constant.
    fn repeated(&mut self, value: u64) -> Rm {
        self.code.constant(&value.to_le_bytes().repeat(2))
    }

    /// Move between SIMD registers and memory or general-purpose registers.
    fn simd_move(&mut self, op: Op, reg: Simd, rm: Rm) {
        self.code.vex(op, reg, 0, rm, &[]);
    }
}

const MOV_LOAD: Op = basic(0x8b);
const MOV_STORE: Op = basic(0x89);
const LEA: Op = basic(0x8d).wide(true);

impl Masm for Assembler {
    const STATE: Gpr = 15;
    const FRAME: Gpr = RSP;
    const T0: Gpr = RAX;
    const T1: Gpr = RDX;
    const T2: Gpr = RCX;
    const SPARE: Gpr = A;
    const SAVED: &'static [Gpr] = &[3, 5, 12, 13, 14];
    const VOLATILE: &'static [Gpr] = &[6, 7, 8, 9, 10];
    const ARGS: &'static [Gpr] = &[7, 6, 2, 1, 8, 9];
    const V0: Simd = 0;
    const V1: Simd = 1;
    const V2: Simd = 2;
    const V3: Simd = 3;
    const SIMD: &'static [Simd] = &[6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    // With the return address.
    const SAVED_BYTES: usize = 8 * (PRESERVED.len() + 1);
    // Operations return the default NaN with its sign set or a NaN operand.
    const CANONICAL_NANS: bool = false;
    const EARLY_UNDERFLOW: bool = false;
    // MOVMSKPD has all bits at once.
    const ADDS_LANES: bool = false;
    const LONG_IMMEDIATES: bool = true;

    fn new_label(&mut self) -> Label {
        self.code.new_label()
    }

    fn bind(&mut self, label: Label) {
        self.code.bind(label);
    }

    fn finish(&mut self) -> Result<Vec<u8>, LowerError> {
        for (target, entry) in std::mem::take(&mut self.called) {
            self.bind(entry);
            self.code.legacy(LEA, RSP, Rm::At(RSP, 8), &[]);
            self.jump(target);
        }
        self.code.finish()
    }

    fn offset_of(&self, label: Label) -> usize {
        self.code.offset_of(label)
    }

    fn save_host(&mut self) {
        for reg in PRESERVED {
            self.push(reg);
        }
        self.mov(Self::STATE, RDI);
    }

    fn restore_host(&mut self) {
        for reg in PRESERVED.into_iter().rev() {
            self.pop(reg);
        }
        self.code.raw(&[0xc3]);
    }

    fn allocate_frame(&mut self, size: u32) {
        let bytes = self.frame_bytes(size);
        // Touch every page in order, so that an overflow reaches a guard page.
        for _ in 0..bytes / STACK_PROBE_BYTES {
            self.add_immediate(true, RSP, -i64::from(STACK_PROBE_BYTES));
            self.store(RDI, RSP, 0, 8);
        }
        self.add_immediate(true, RSP, -i64::from(bytes % STACK_PROBE_BYTES));
        self.private = size as i32;
    }

    fn release_frame(&mut self, size: u32) {
        self.add_immediate(true, RSP, i64::from(self.frame_bytes(size)));
    }

    fn jump_register(&mut self, target: Gpr) {
        self.code.legacy(basic(0xff), 4, Rm::Reg(target), &[]);
    }

    fn label_address(&mut self, dst: Gpr, label: Label) {
        let lea = basic(0x8d).wide(true);
        self.code.legacy(lea, dst, Rm::Constant(label), &[]);
    }

    fn jump(&mut self, target: Label) {
        self.code.jump(target);
    }

    /// The frame starts at `rsp`, so the return address leaves the stack at once. The
    /// host remembers it nevertheless.
    fn call(&mut self, target: Label) {
        let known = self.called.iter().find(|(called, _)| *called == target);
        let entry = match known {
            Some(&(_, entry)) => entry,
            None => {
                let entry = self.new_label();
                self.called.push((target, entry));
                entry
            }
        };
        self.code.call(entry);
    }

    fn return_to(&mut self, address: Gpr, places: &[(u64, Label)]) {
        let Some((table, index)) = self.code.return_table(places) else {
            return;
        };
        let entry = Self::T1;
        debug_assert_ne!(address, entry);
        let other = self.new_label();

        // The offset of the entry in the table.
        self.mov(A, address);
        let scale = ENTRY_BYTES.trailing_zeros();
        if index.shift >= scale {
            self.shift_by_immediate(Shift::Shr, true, A, A, index.shift - scale);
        } else {
            self.shift_by_immediate(Shift::Shl, true, A, A, scale - index.shift);
        }
        let mask = ((1usize << index.bits) - 1) * ENTRY_BYTES;
        self.group_one(4, false, Rm::Reg(A), mask as i32);
        self.code.legacy(LEA, entry, table, &[]);
        self.code
            .legacy(LEA, entry, Rm::Indexed(entry, A, 0, 0), &[]);

        let compare = basic(0x3b).wide(true);
        self.code.legacy(compare, address, Rm::At(entry, 0), &[]);
        self.jump_if(Cc::Ne, other);
        let add = basic(0x03).wide(true);
        self.code.legacy(add, entry, Rm::At(entry, 8), &[]);
        self.push(entry);
        self.code.raw(&[0xc3]);
        self.bind(other);
    }

    fn jump_if(&mut self, cc: Cc, target: Label) {
        self.code.jump_if(condition(cc), target);
    }

    fn jump_if_word(&mut self, address: Gpr, target: Label) {
        self.code.legacy(basic(0x83), 7, Rm::At(address, 0), &[0]);
        self.jump_if(Cc::Ne, target);
    }

    fn jump_if_state(&mut self, cc: Cc, offset: i32, target: Label) {
        self.group_one(7, true, Rm::At(Self::STATE, offset), 0);
        self.jump_if(cc, target);
    }

    fn call_state(&mut self, offset: i32) {
        self.code
            .legacy(basic(0xff), 2, Rm::At(Self::STATE, offset), &[]);
    }

    fn mov(&mut self, dst: Gpr, src: Gpr) {
        if dst != src {
            self.code
                .legacy(MOV_LOAD.wide(true), dst, Rm::Reg(src), &[]);
        }
    }

    fn mov_w(&mut self, wide: bool, dst: Gpr, src: Gpr) {
        if wide {
            self.mov(dst, src);
        } else {
            self.code.legacy(MOV_LOAD, dst, Rm::Reg(src), &[]);
        }
    }

    fn imm(&mut self, dst: Gpr, value: u64) {
        self.load_immediate(dst, value);
    }

    fn alu(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, b: Gpr) {
        self.binary(op, wide, dst, a, b);
    }

    fn alu_imm(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, value: i64) {
        self.binary_immediate(op, wide, dst, a, value);
    }

    fn add_shifted(&mut self, dst: Gpr, a: Gpr, b: Gpr, shift: u32) {
        self.code.legacy(LEA, dst, Rm::Indexed(a, b, shift, 0), &[]);
    }

    fn add_keep_flags(&mut self, dst: Gpr, a: Gpr, value: i32) {
        if value != 0 {
            self.code.legacy(LEA, dst, Rm::At(a, value), &[]);
        } else {
            self.mov(dst, a);
        }
    }

    fn sub_compare(&mut self, dst: Gpr, a: Gpr, value: u32) {
        self.mov(dst, a);
        match i32::try_from(value) {
            Ok(value) => self.group_one(5, true, Rm::Reg(dst), value),
            Err(_) => {
                self.imm(A, u64::from(value));
                self.code
                    .legacy(basic(0x2b).wide(true), dst, Rm::Reg(A), &[]);
            }
        }
    }

    fn shift(&mut self, op: Shift, wide: bool, dst: Gpr, a: Gpr, amount: Gpr) {
        self.shift_by_register(op, wide, dst, a, amount);
    }

    fn shift_imm(&mut self, op: Shift, wide: bool, dst: Gpr, a: Gpr, amount: u32) {
        self.shift_by_immediate(op, wide, dst, a, amount);
    }

    fn extend(&mut self, dst: Gpr, src: Gpr, bits: u32, signed: bool) {
        self.extend_bits(dst, src, bits, signed);
    }

    fn unary(&mut self, op: Unary, wide: bool, dst: Gpr, src: Gpr) {
        match op {
            Unary::Clz => self.leading_zeros(wide, dst, src),
            Unary::Ctz => self.trailing_zeros(wide, dst, src),
            Unary::Popcnt => self.count_ones(wide, dst, src),
            Unary::Bswap => {
                self.mov_w(wide, dst, src);
                self.swap_bytes(wide, dst);
            }
            Unary::Rbit => self.reverse_bits(wide, dst, src),
        }
    }

    fn mul(&mut self, wide: bool, dst: Gpr, a: Gpr, b: Gpr) {
        let multiply = op(0, 1, 0xaf).wide(wide);
        if dst == b {
            self.code.legacy(multiply, dst, Rm::Reg(a), &[]);
        } else {
            self.mov(dst, a);
            self.code.legacy(multiply, dst, Rm::Reg(b), &[]);
        }
    }

    fn mul_high(&mut self, signed: bool, dst: Gpr, a: Gpr, b: Gpr) {
        self.multiply_high(signed, dst, a, b);
    }

    fn div(&mut self, signed: bool, wide: bool, _results: DivResults, a: Gpr, b: Gpr) {
        self.divide(signed, wide, a, b);
    }

    fn cmp(&mut self, wide: bool, a: Gpr, b: Gpr) {
        self.code.legacy(basic(0x3b).wide(wide), a, Rm::Reg(b), &[]);
    }

    fn cmp_imm(&mut self, wide: bool, a: Gpr, value: i64) {
        let value = if wide { value } else { i64::from(value as i32) };
        if value == 0 {
            self.code.legacy(basic(0x85).wide(wide), a, Rm::Reg(a), &[]);
        } else if let Ok(value) = i32::try_from(value) {
            self.group_one(7, wide, Rm::Reg(a), value);
        } else {
            self.imm(A, value as u64);
            self.cmp(wide, a, A);
        }
    }

    fn test_imm(&mut self, a: Gpr, value: u64) {
        if let Ok(value) = u32::try_from(value) {
            self.code
                .legacy(basic(0xf7), 0, Rm::Reg(a), &value.to_le_bytes());
        } else {
            self.imm(A, value);
            self.code.legacy(basic(0x85).wide(true), a, Rm::Reg(A), &[]);
        }
    }

    fn set(&mut self, cc: Cc, dst: Gpr) {
        self.set_condition(condition(cc), dst);
    }

    fn select(&mut self, cc: Cc, dst: Gpr, a: Gpr, b: Gpr) {
        let (cc, other) = if dst == a {
            (cc.negate(), b)
        } else {
            self.mov(dst, b);
            (cc, a)
        };
        let code = op(0, 1, 0x40 | condition(cc)).wide(true);
        self.code.legacy(code, dst, Rm::Reg(other), &[]);
    }

    fn load(&mut self, dst: Gpr, base: Gpr, offset: i32, size: u32, signed: bool) {
        self.load_operand(dst, Rm::At(base, offset), size, signed);
    }

    fn store(&mut self, src: Gpr, base: Gpr, offset: i32, size: u32) {
        self.store_operand(src, Rm::At(base, offset), size);
    }

    fn load_indexed(&mut self, dst: Gpr, base: Gpr, index: Gpr, size: u32, signed: bool) {
        self.load_operand(dst, Rm::Indexed(base, index, 0, 0), size, signed);
    }

    fn store_indexed(&mut self, src: Gpr, base: Gpr, index: Gpr, size: u32) {
        self.store_operand(src, Rm::Indexed(base, index, 0, 0), size);
    }

    fn probe_tlb(&mut self, table: Gpr, address: Gpr, size: u32, miss: Label) -> Gpr {
        // Address bits 21:12 select a 16-byte entry.
        self.mov(A, address);
        self.shift_by_immediate(Shift::Shr, false, A, A, 8);
        self.group_one(4, false, Rm::Reg(A), 0x3ff0);
        self.code
            .legacy(basic(0x03).wide(true), A, Rm::Reg(table), &[]);
        // The page of the last byte equals the tag only when the access stays
        // in the page the entry stands for.
        self.add_keep_flags(Self::T1, address, size as i32 - 1);
        self.group_one(4, true, Rm::Reg(Self::T1), !0xfff);
        self.code
            .legacy(basic(0x3b).wide(true), Self::T1, Rm::At(A, 0), &[]);
        self.jump_if(Cc::Ne, miss);
        self.load(A, A, 8, 8, false);
        A
    }

    fn probe_recent_page(
        &mut self,
        table: Gpr,
        entry: i32,
        address: Gpr,
        size: u32,
        other: Label,
    ) -> Gpr {
        self.mov(A, address);
        // The tag has no bits below the number of the page.
        self.group_one(4, true, Rm::Reg(A), !0xfff | (size as i32 - 1));
        self.code
            .legacy(basic(0x3b).wide(true), A, Rm::At(table, entry), &[]);
        self.jump_if(Cc::Ne, other);
        self.load(A, table, entry + 8, 8, false);
        A
    }

    fn probe_recent_range(
        &mut self,
        table: Gpr,
        entry: i32,
        address: Gpr,
        span: u32,
        other: Label,
    ) -> Gpr {
        self.mov(A, address);
        // The offset of the first byte, with bits above it if the page is another
        // one.
        self.code
            .legacy(basic(0x33).wide(true), A, Rm::At(table, entry), &[]);
        self.group_one(7, true, Rm::Reg(A), PAGE_BYTES - span as i32);
        self.jump_if(Cc::Ugt, other);
        // TEST r/m8, imm8. Only the addend of an unused entry is odd.
        self.code
            .legacy(basic(0xf6), 0, Rm::At(table, entry + 8), &[1]);
        self.jump_if(Cc::Ne, other);
        self.load(A, table, entry + 8, 8, false);
        A
    }

    fn keep_recent_page(&mut self, table: Gpr, entry: i32, address: Gpr) {
        self.store(A, table, entry + 8, 8);
        self.mov(A, address);
        self.group_one(4, true, Rm::Reg(A), !0xfff);
        self.store(A, table, entry, 8);
        self.load(A, table, entry + 8, 8, false);
    }

    fn count_down(&mut self, offset: i32, zero: Label) {
        self.group_one(5, true, Rm::At(Self::STATE, offset), 1);
        self.jump_if(Cc::Eq, zero);
    }

    fn fence(&mut self) {
        // LOCK OR DWORD PTR [RSP], 0
        self.code.raw(&[0xf0]);
        self.code.legacy(basic(0x83), 1, Rm::At(RSP, 0), &[0]);
    }

    /// Only a later load can overtake an earlier store.
    fn partial_fence(&mut self, _loads: bool, _stores: bool) {}

    fn spin_hint(&mut self) {
        // PAUSE
        self.code.raw(&[0xf3, 0x90]);
    }

    fn amo(&mut self, op: Amo, size: u32, old: Gpr, address: Gpr, operand: Gpr) {
        self.atomic(op, size, old, address, operand);
    }

    fn compare_and_swap(&mut self, size: u32, address: Gpr, new: Gpr) {
        self.exchange_if_equal(size, address, new);
    }

    fn has_pair_swap(&self) -> bool {
        self.features.pair_swap
    }

    fn compare_and_swap_pair(&mut self, low: i32) {
        self.exchange_pair_if_equal(low);
    }

    fn has_carryless(&self) -> bool {
        self.features.vectors
    }

    fn carryless(&mut self, high: bool, dst: Gpr, a: Gpr, b: Gpr) {
        self.fmov_from_gpr(true, 4, a);
        self.fmov_from_gpr(true, 5, b);
        self.cipher(simd::PCLMULQDQ, 4, 5, &[0]);
        self.extract_lane(64, dst, 4, u32::from(high));
    }

    fn has_permute(&self) -> bool {
        self.features.vectors
    }

    fn permute_bytes(&mut self, dst: Gpr, table: Gpr, index: Gpr) {
        self.fmov_from_gpr(true, 4, table);
        self.fmov_from_gpr(true, 5, index);
        // PSHUFB uses the low four bits of an index unless bit 7 is set. The
        // upper half of the table is zero.
        let bias = self.repeated(0x7070_7070_7070_7070);
        self.three(simd::PADDUSB, 5, 5, bias);
        self.three(simd::PSHUFB, 4, 4, Rm::Reg(5));
        self.fmov_to_gpr(true, dst, 4);
    }

    fn permute_nibbles(&mut self, dst: Gpr, table: Gpr, index: Gpr) {
        self.combine_nibbles(dst, table, index);
    }

    fn has_aes(&self) -> bool {
        self.features.vectors
    }

    fn aes_round(&mut self, round: AesRound, dst: Gpr, low: Gpr, high: Gpr) {
        self.fmov_from_gpr(true, 4, low);
        self.insert_lane(64, 4, 1, high);
        self.vzero(5);
        let round = match round {
            AesRound::Encrypt => simd::AESENC,
            AesRound::EncryptLast => simd::AESENCLAST,
            AesRound::Decrypt => simd::AESDEC,
            AesRound::DecryptLast => simd::AESDECLAST,
        };
        self.cipher(round, 4, 5, &[]);
        self.fmov_to_gpr(true, dst, 4);
    }

    fn aes_inverse_mix(&mut self, dst: Gpr, src: Gpr) {
        self.fmov_from_gpr(true, 4, src);
        self.cipher(simd::AESIMC, 4, 4, &[]);
        self.fmov_to_gpr(true, dst, 4);
    }

    fn aes_sub_word(&mut self, dst: Gpr, src: Gpr) {
        // ShiftRows has no effect on four equal columns.
        self.splat_gpr(32, 4, src);
        self.vzero(5);
        self.cipher(simd::AESENCLAST, 4, 5, &[]);
        self.fmov_to_gpr(false, dst, 4);
    }

    fn aes_sub_byte(&mut self, inverse: bool, mix: bool, dst: Gpr, src: Gpr) {
        // Row 0 is not shifted, so the byte stays in place.
        let substitute = if inverse {
            simd::AESDECLAST
        } else {
            simd::AESENCLAST
        };
        self.fmov_from_gpr(false, 4, src);
        self.vzero(5);
        self.cipher(substitute, 4, 5, &[]);
        self.fmov_to_gpr(false, dst, 4);
        self.extend_bits(dst, dst, 8, false);
        if !mix {
            return;
        }
        self.fmov_from_gpr(false, 4, dst);
        if inverse {
            self.cipher(simd::AESIMC, 4, 4, &[]);
        } else if self.features.aes {
            // The inverse substitution cancels the one AESENC applies.
            self.cipher(simd::AESDECLAST, 4, 5, &[]);
            self.cipher(simd::AESENC, 4, 5, &[]);
        } else {
            self.code.mix_columns_steps(4);
        }
        self.fmov_to_gpr(false, dst, 4);
    }

    fn fmov(&mut self, dst: Simd, src: Simd) {
        self.vmov(dst, src);
    }

    fn vmov(&mut self, dst: Simd, src: Simd) {
        if dst != src {
            self.simd_move(op(0, 1, 0x28), dst, Rm::Reg(src));
        }
    }

    fn fmov_from_gpr(&mut self, wide: bool, dst: Simd, src: Gpr) {
        self.simd_move(op(0x66, 1, 0x6e).wide(wide), dst, Rm::Reg(src));
    }

    fn fmov_to_gpr(&mut self, wide: bool, dst: Gpr, src: Simd) {
        self.simd_move(op(0x66, 1, 0x7e).wide(wide), src, Rm::Reg(dst));
    }

    fn fload(&mut self, dst: Simd, base: Gpr, offset: i32, size: u32) {
        self.load_simd(dst, Rm::At(base, offset), size);
    }

    fn fstore(&mut self, src: Simd, base: Gpr, offset: i32, size: u32) {
        self.store_simd(src, Rm::At(base, offset), size);
    }

    fn fload_indexed(&mut self, dst: Simd, base: Gpr, index: Gpr, size: u32) {
        self.load_simd(dst, Rm::Indexed(base, index, 0, 0), size);
    }

    fn fstore_indexed(&mut self, src: Simd, base: Gpr, index: Gpr, size: u32) {
        if size == 2 {
            // `store_simd` moves the value through `A`, which holds the addend
            // of a translated address.
            self.fmov_to_gpr(false, Self::T1, src);
            return self.store_indexed(Self::T1, base, index, size);
        }
        self.store_simd(src, Rm::Indexed(base, index, 0, 0), size);
    }

    fn has_fma(&self) -> bool {
        self.features.modern
    }

    fn farith(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        if size == Fsz::H {
            return self.half_arithmetic(op, dst, a, b);
        }
        self.float_binary(op, simd::scalar(size), dst, a, b);
    }

    fn fsqrt(&mut self, size: Fsz, dst: Simd, a: Simd) {
        if size == Fsz::H {
            return self.half_square_root(dst, a);
        }
        self.three(op(simd::scalar(size), 1, 0x51), dst, a, Rm::Reg(a));
    }

    fn fma(
        &mut self,
        size: Fsz,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    ) {
        if size == Fsz::H {
            return self.half_fused(negate_product, negate_addend, dst, a, b, c);
        }
        // Scalar opcodes follow the packed ones.
        self.fused(size, 1, negate_product, negate_addend, dst, a, b, c);
    }

    fn jump_if_nan(&mut self, size: Fsz, a: Simd, b: Simd, target: Label) {
        self.compare_floats(size, a, b);
        self.code.jump_if(PARITY, target);
    }

    fn raise_invalid_product(&mut self, size: Fsz, a: Simd, b: Simd, scratch: Simd) {
        self.check_invalid_products(size, true, a, b, scratch);
    }

    fn jump_if_nan_result(&mut self, size: Fsz, value: Simd, target: Label) {
        self.branch_if_nan_result(size, value, target);
    }

    fn fcmp_set(&mut self, op: Fcmp, signaling: bool, size: Fsz, dst: Gpr, a: Simd, b: Simd) {
        if size == Fsz::H {
            self.widen_half(4, a);
            self.widen_half(5, b);
            return self.fcmp_set(op, signaling, Fsz::S, dst, 4, 5);
        }
        // COMISS also raises invalid for a quiet NaN. The carry flag means
        // "less than" and also covers unordered operands, so the greater
        // operand comes first.
        let compare = encoding::op(simd::packed(size), 1, if signaling { 0x2f } else { 0x2e });
        let cc = match op {
            Fcmp::Eq => {
                // The zero flag covers unordered operands too.
                let equal = encoding::op(simd::scalar(size), 1, 0xc2);
                self.three_with(equal, 4, a, Rm::Reg(b), &[0]);
                self.fmov_to_gpr(false, dst, 4);
                self.group_one(4, false, Rm::Reg(dst), 1);
                return;
            }
            Fcmp::Lt => Cc::Ugt,
            Fcmp::Le => Cc::Uge,
        };
        self.two(compare, b, Rm::Reg(a));
        self.set(cc, dst);
    }

    fn fconvert(&mut self, dst_size: Fsz, dst: Simd, src_size: Fsz, src: Simd) {
        debug_assert_ne!(dst_size, src_size);
        if dst_size == Fsz::H || src_size == Fsz::H {
            return self.convert_half(dst_size, dst, src_size, src);
        }
        self.three(op(simd::scalar(src_size), 1, 0x5a), dst, src, Rm::Reg(src));
    }

    fn int_to_float(&mut self, signed: bool, wide: bool, size: Fsz, dst: Simd, src: Gpr) {
        if size == Fsz::H {
            return self.half_from_integer(signed, wide, dst, src);
        }
        self.convert_from_integer(signed, wide, size, dst, src);
    }

    fn round_to_integral(&mut self, round: Round, inexact: bool, size: Fsz, dst: Simd, src: Simd) {
        if size == Fsz::H {
            return self.round_half(round, inexact, dst, src);
        }
        self.round_to_integral_scalar(round, inexact, size, dst, src);
    }

    fn float_to_int(
        &mut self,
        round: Round,
        signed: bool,
        wide: bool,
        dst: Gpr,
        size: Fsz,
        src: Simd,
        invalid: Label,
    ) {
        if size == Fsz::H {
            self.widen_half(Self::V3, src);
            return self.convert_to_integer(round, signed, wide, dst, Fsz::S, Self::V3, invalid);
        }
        self.convert_to_integer(round, signed, wide, dst, size, src, invalid);
    }

    fn special_float_to_int(
        &mut self,
        round: Round,
        signed: bool,
        wide: bool,
        dst: Gpr,
        size: Fsz,
        src: Simd,
    ) {
        let bits = if wide { 64 } else { 32 };
        if size == Fsz::H {
            self.widen_half(Self::V3, src);
            return self.saturating_integer(round, signed, bits, dst, Fsz::S, Self::V3);
        }
        self.saturating_integer(round, signed, bits, dst, size, src);
    }

    fn has_modular_conversion(&self) -> bool {
        true
    }

    fn double_to_word(&mut self, dst: Gpr, src: Simd) {
        self.low_word_of_double(dst, src);
    }

    fn fsign(&mut self, size: Fsz, invert: bool, xor: bool, dst: Simd, a: Simd, b: Simd) {
        self.combine_signs(size, invert, xor, dst, a, b);
    }

    fn float_enter(&mut self, frm: Gpr) {
        self.select_rounding(frm);
    }

    fn float_leave(&mut self) {
        self.round_to_nearest();
    }

    fn float_suspend(&mut self, offset: i32) {
        self.store_mxcsr(offset);
        self.reset_mxcsr();
    }

    fn float_resume(&mut self, offset: i32) {
        self.load_mxcsr(Rm::At(RSP, offset));
    }

    fn float_prepare(&mut self, _fflags: Gpr) {
        self.reset_mxcsr();
    }

    fn float_merge_flags(&mut self, dst: Gpr) {
        self.merge_flags(dst);
    }

    fn float_drop_flags(&mut self, _fflags: Gpr) {
        self.drop_flags();
    }

    fn float_save_flags(&mut self, offset: i32) {
        self.store_mxcsr(offset);
    }

    fn float_restore_flags(&mut self, offset: i32) {
        self.load_mxcsr(Rm::At(RSP, offset));
    }

    fn has_vectors(&self) -> bool {
        self.features.vectors
    }

    fn lanes(&mut self, op: Lane, bits: u32, dst: Simd, a: Simd, b: Simd) {
        self.lane_operation(op, bits, dst, a, b);
    }

    fn lanes_mul_add(&mut self, subtract: bool, bits: u32, dst: Simd, a: Simd, b: Simd, c: Simd) {
        self.multiply_add_lanes(subtract, bits, dst, a, b, c);
    }

    fn lanes_shift_imm(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, amount: u32) {
        self.lane_shift_immediate(op, bits, dst, a, amount);
    }

    fn lanes_shift(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, b: Simd) {
        self.lane_shift(op, bits, dst, a, b);
    }

    fn lanes_saturating(
        &mut self,
        subtract: bool,
        signed: bool,
        bits: u32,
        dst: Simd,
        a: Simd,
        b: Simd,
    ) {
        self.saturating_lanes(subtract, signed, bits, dst, a, b);
    }

    fn table_bytes(&mut self, dst: Simd, table: Simd, index: Simd) {
        self.select_bytes(dst, table, index);
    }

    fn float_widen(&mut self, from: Fsz, high: bool, dst: Simd, src: Simd) {
        if from == Fsz::H {
            return self.widen_half_lanes(high, dst, src);
        }
        self.widen_floats(high, dst, src);
    }

    fn float_narrow(&mut self, odd: bool, to: Fsz, dst: Simd, low: Simd, high: Simd) {
        debug_assert!(!odd || to == Fsz::S);
        if to == Fsz::H {
            return self.narrow_to_half_lanes(dst, low, high);
        }
        if odd {
            return self.narrow_floats_to_odd(dst, low, high);
        }
        self.narrow_floats(dst, low, high);
    }

    fn float_lanes_to_int(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
        invalid: Label,
    ) {
        if size == Fsz::H {
            return self.half_lanes_to_integers(round, signed, bits, dst, src, invalid);
        }
        self.lanes_to_integers(round, signed, bits, size, dst, src, scratch, invalid);
    }

    fn special_float_lanes_to_int(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        dst: Simd,
        src: Simd,
        scratch: Simd,
    ) {
        if size == Fsz::H {
            self.saturating_half_lanes_to_integers(round, signed, bits, dst, src, scratch);
        } else {
            self.saturating_lanes_to_integers(round, signed, bits, size, dst, src, scratch);
        }
    }

    fn int_lanes_to_float(&mut self, signed: bool, size: Fsz, dst: Simd, src: Simd) {
        if size == Fsz::H {
            return self.half_lanes_from_integers(signed, dst, src);
        }
        self.lanes_from_integers(signed, size, dst, src);
    }

    fn widen_mul(&mut self, bits: u32, signed: bool, high: bool, dst: Simd, a: Simd, b: Simd) {
        self.widening_product(bits, signed, high, dst, a, b);
    }

    fn dot_bytes(&mut self, signed: [bool; 2], dst: Simd, a: Simd, b: Simd) {
        self.multiply_and_add_bytes(signed, dst, a, b);
    }

    fn splat_gpr(&mut self, bits: u32, dst: Simd, src: Gpr) {
        self.fmov_from_gpr(bits == 64, dst, src);
        self.splat_lane(bits, dst, dst);
    }

    fn splat_lane(&mut self, bits: u32, dst: Simd, src: Simd) {
        let opcode = match bits {
            8 => 0x78,
            16 => 0x79,
            32 => 0x58,
            _ => 0x59,
        };
        self.two(op(0x66, 2, opcode), dst, Rm::Reg(src));
    }

    fn splat_constant(&mut self, bits: u32, dst: Simd, value: u64) {
        let constant = self.repeated(repeated_lane(bits, value));
        self.load_simd(dst, constant, 16);
    }

    fn vzero(&mut self, dst: Simd) {
        self.three(simd::PXOR, dst, dst, Rm::Reg(dst));
    }

    fn vselect(&mut self, dst: Simd, mask: Simd, a: Simd, b: Simd) {
        self.three(simd::PAND, 4, mask, Rm::Reg(a));
        self.three(simd::PANDN, 5, mask, Rm::Reg(b));
        self.three(simd::POR, dst, 4, Rm::Reg(5));
    }

    fn lane_mask_to_gpr(&mut self, bits: u32, dst: Gpr, src: Simd) {
        self.gather_mask(bits, dst, src);
    }

    fn lane_mask_from_gpr(&mut self, bits: u32, dst: Simd, src: Gpr, first: u32) {
        self.spread_mask(bits, dst, src, first);
    }

    fn lane_mask_from_bits(&mut self, bits: u32, dst: Simd, src: Simd, first: u32) {
        self.splat_lane(bits, 4, src);
        self.test_lane_bits(bits, dst, first);
    }

    fn load_lane_weights(&mut self, bits: u32, dst: Simd, first: u32) {
        let weights = self.weights(bits, first);
        self.load_simd(dst, weights, 16);
    }

    fn widen(&mut self, bits: u32, signed: bool, high: bool, dst: Simd, src: Simd) {
        self.widen_lanes(bits, signed, high, dst, src);
    }

    fn narrow(&mut self, bits: u32, dst: Simd, low: Simd, high: Simd) {
        self.narrow_lanes(bits, dst, low, high);
    }

    fn extract_bytes(&mut self, dst: Simd, low: Simd, high: Simd, amount: u32) {
        self.code
            .vex(op(0x66, 3, 0x0f), dst, high, Rm::Reg(low), &[amount as u8]);
    }

    fn reduce_add(&mut self, bits: u32, dst: Simd, src: Simd) {
        self.add_lanes(bits, dst, src);
    }

    fn insert_low(&mut self, bits: u32, dst: Simd, src: Simd) {
        match bits {
            8 => {
                self.extract_lane(8, A, src, 0);
                self.insert_lane(8, dst, 0, A);
            }
            // PBLENDW replaces the halfwords its immediate selects.
            _ => {
                let selected = (1u32 << (bits / 16)) - 1;
                self.code
                    .vex(simd::PBLENDW, dst, dst, Rm::Reg(src), &[selected as u8]);
            }
        }
    }

    fn extract_lane(&mut self, bits: u32, dst: Gpr, src: Simd, lane: u32) {
        let extract = match bits {
            8 => op(0x66, 3, 0x14),
            16 => op(0x66, 3, 0x15),
            32 => op(0x66, 3, 0x16),
            _ => op(0x66, 3, 0x16).wide(true),
        };
        self.code.vex(extract, src, 0, Rm::Reg(dst), &[lane as u8]);
    }

    fn insert_lane(&mut self, bits: u32, dst: Simd, lane: u32, src: Gpr) {
        let insert = match bits {
            8 => op(0x66, 3, 0x20),
            16 => op(0x66, 1, 0xc4),
            32 => op(0x66, 3, 0x22),
            _ => op(0x66, 3, 0x22).wide(true),
        };
        self.code.vex(insert, dst, dst, Rm::Reg(src), &[lane as u8]);
    }

    fn float_lanes(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        if size == Fsz::H {
            return self.half_lanes(op, dst, a, b);
        }
        self.float_binary(op, simd::packed(size), dst, a, b);
    }

    fn float_lanes_sqrt(&mut self, size: Fsz, dst: Simd, a: Simd) {
        if size == Fsz::H {
            return self.half_lanes_root(dst, a);
        }
        self.two(op(simd::packed(size), 1, 0x51), dst, Rm::Reg(a));
    }

    fn float_lanes_fma(
        &mut self,
        size: Fsz,
        negate_product: bool,
        negate_addend: bool,
        dst: Simd,
        a: Simd,
        b: Simd,
        c: Simd,
    ) {
        if size == Fsz::H {
            return self.half_lanes_fused(negate_product, negate_addend, dst, a, b, c);
        }
        self.fused(size, 0, negate_product, negate_addend, dst, a, b, c);
    }

    fn float_lanes_compare(&mut self, op: Fcmp, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        let predicate = match op {
            Fcmp::Eq => 0,
            Fcmp::Lt => 1,
            Fcmp::Le => 2,
        };
        if size == Fsz::H {
            return self.half_lanes_compare(predicate, dst, a, b);
        }
        self.compare_lanes(size, predicate, dst, a, b);
    }

    fn float_lanes_extremum(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        self.number_lanes_extremum(op, size, dst, a, b);
    }

    fn jump_if_nan_results(&mut self, size: Fsz, values: &[Simd], target: Label) {
        self.branch_if_nan_results(size, values, target);
    }

    fn canonicalize_lanes(&mut self, size: Fsz, value: Simd) {
        self.replace_nans(size, value);
    }

    fn raise_invalid_products(&mut self, size: Fsz, a: Simd, b: Simd, scratch: Simd) {
        self.check_invalid_products(size, false, a, b, scratch);
    }

    fn jump_if_nan_lanes(&mut self, size: Fsz, a: Simd, b: Simd, target: Label) {
        const UNORDERED: u8 = 3;
        if size == Fsz::H {
            return self.half_lanes_check_nan(a, b, target);
        }
        self.compare_lanes(size, UNORDERED, 4, a, b);
        self.two(simd::MOVMSKPS, A, Rm::Reg(4));
        self.cmp_imm(false, A, 0);
        self.jump_if(Cc::Ne, target);
    }
}
