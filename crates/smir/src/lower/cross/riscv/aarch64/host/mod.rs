//! AArch64 instruction selection for the RISC-V region compiler.
//!
//! `x16`, `x17` and `v4` to `v7` belong to this module. `x18` is reserved by
//! the platform and never used.

mod encoding;
mod simd;

use self::encoding::*;
use crate::lower::LowerError;
use crate::lower::cross::riscv::engine::masm::{
    AesRound, Alu, Amo, Cc, DivResults, Farith, Fcmp, Fsz, Gpr, Label, Lane, Masm, Round,
    STACK_PROBE_BYTES, Shift, Simd, Unary,
};

const A: Gpr = 16;
const B: Gpr = 17;
const SP: Gpr = 31;
const FP: Gpr = 29;
const LR: Gpr = 30;
/// Sticky underflow flag of FPSR.
const UFC: i64 = 1 << 3;

/// Optional host features.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Features {
    pub atomics: bool,
    pub half: bool,
    pub aes: bool,
    pub pmull: bool,
}

impl Features {
    /// Features of the running host, or none when another architecture lowers
    /// code it cannot run.
    pub fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            Self {
                atomics: std::arch::is_aarch64_feature_detected!("lse"),
                half: std::arch::is_aarch64_feature_detected!("fp16"),
                aes: std::arch::is_aarch64_feature_detected!("aes"),
                pmull: std::arch::is_aarch64_feature_detected!("pmull"),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            Self::default()
        }
    }
}

/// Branch displacement field of an instruction that refers to a label.
#[derive(Clone, Copy, Debug)]
enum Reach {
    /// `imm26` of `B`.
    Far,
    /// `imm19` of `B.cond` and `CBNZ`.
    Near,
}

struct Fixup {
    at: usize,
    label: Label,
    reach: Reach,
}

/// Instruction class of `op` with two source registers. The logical operations
/// and additions share the fields of the shifted second one.
fn register_opcode(op: Alu) -> u32 {
    match op {
        Alu::Add => ADD,
        Alu::Sub => SUB,
        Alu::And => AND,
        Alu::Or => ORR,
        Alu::Xor => EOR,
        Alu::AndNot => BIC,
        Alu::OrNot => ORN,
        Alu::XorNot => EON,
    }
}

/// Instruction words with symbolic branch targets.
#[derive(Default)]
pub(super) struct Assembler {
    words: Vec<u32>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Fixup>,
    features: Features,
}

impl Assembler {
    pub fn new(features: Features) -> Self {
        Self {
            features,
            ..Self::default()
        }
    }

    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    fn branch(&mut self, word: u32, label: Label, reach: Reach) {
        self.fixups.push(Fixup {
            at: self.words.len(),
            label,
            reach,
        });
        self.emit(word);
    }

    fn branch_if(&mut self, condition: u32, label: Label) {
        self.branch(0x5400_0000 | condition, label, Reach::Near);
    }

    fn three(&mut self, opcode: u32, wide: bool, rd: Gpr, rn: Gpr, rm: Gpr) {
        self.emit(three_registers(opcode, wide, rd, rn, rm, 0));
    }

    /// `rd = rn + value`, using `scratch` when the value has no immediate form.
    fn add_value(&mut self, wide: bool, rd: Gpr, rn: Gpr, value: i64, scratch: Gpr) {
        let (opcode, magnitude) = if value < 0 {
            (SUB, value.unsigned_abs())
        } else {
            (ADD, value as u64)
        };
        if magnitude < 1 << 12 {
            self.emit(add_immediate(opcode, wide, rd, rn, magnitude as u32, false));
        } else if magnitude < 1 << 24 {
            self.emit(add_immediate(
                opcode,
                wide,
                rd,
                rn,
                (magnitude >> 12) as u32,
                true,
            ));
            if magnitude & 0xfff != 0 {
                let low = magnitude as u32 & 0xfff;
                self.emit(add_immediate(opcode, wide, rd, rd, low, false));
            }
        } else {
            self.imm(scratch, value as u64);
            self.three(ADD, wide, rd, rn, scratch);
        }
    }

    /// `A` = the sticky flags in the format of `fflags`.
    fn read_flags(&mut self) {
        // FPSR has the flags in the reverse order: IOC, DZC, OFC, UFC, IXC.
        self.emit(read_system(FPSR, A));
        self.emit(one_register(RBIT, false, A, A));
        self.shift_imm(Shift::Shr, false, A, A, 27);
    }

    /// Emit a load or store, computing the address when an immediate offset
    /// has no encoding.
    fn addressed(&mut self, base: Gpr, offset: i32, encode: impl Fn(Gpr, i32) -> Option<u32>) {
        match encode(base, offset) {
            Some(word) => self.emit(word),
            None => {
                self.add_value(true, A, base, i64::from(offset), A);
                if let Some(word) = encode(A, 0) {
                    self.emit(word);
                }
            }
        }
    }

    /// Split `registers` into pairs stored below the frame pointer.
    fn saved_pairs(saved: &[Gpr], saved_simd: &[Simd]) -> (Vec<(bool, u8, u8, i32)>, u32) {
        let mut pairs = Vec::new();
        let mut offset = 0;
        let mut integers = vec![Self::STATE];
        integers.extend_from_slice(saved);
        let simd: Vec<Simd> = saved_simd
            .iter()
            .copied()
            .filter(|reg| (8..16).contains(reg))
            .collect();
        for (is_simd, registers) in [(false, integers), (true, simd)] {
            for pair in registers.chunks(2) {
                offset -= 16;
                let second = pair.get(1).copied().unwrap_or(pair[0]);
                pairs.push((is_simd, pair[0], second, offset));
            }
        }
        (pairs, offset.unsigned_abs())
    }
}

impl Masm for Assembler {
    const STATE: Gpr = 19;
    const FRAME: Gpr = SP;
    const T0: Gpr = 0;
    const T1: Gpr = 1;
    const T2: Gpr = 2;
    const SPARE: Gpr = B;
    const SAVED: &'static [Gpr] = &[20, 21, 22, 23, 24, 25, 26, 27, 28];
    const VOLATILE: &'static [Gpr] = &[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 3];
    const ARGS: &'static [Gpr] = &[0, 1, 2, 3, 4, 5, 6, 7];
    const V0: Simd = 0;
    const V1: Simd = 1;
    const V2: Simd = 2;
    const V3: Simd = 3;
    const SIMD: &'static [Simd] = &[
        8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        31,
    ];
    // Underflow is detected before rounding, the other flags as in RISC-V.
    const EXACT_FLAGS: bool = true;

    fn new_label(&mut self) -> Label {
        self.labels.push(None);
        Label(self.labels.len() - 1)
    }

    fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.words.len());
    }

    fn finish(&mut self) -> Result<Vec<u8>, LowerError> {
        for fixup in std::mem::take(&mut self.fixups) {
            let Some(target) = self.labels[fixup.label.0] else {
                return Err(LowerError::UndefinedLabel {
                    label: format!("{:?}", fixup.label),
                });
            };
            let distance = target as i64 - fixup.at as i64;
            let (bits, shift) = match fixup.reach {
                Reach::Far => (26, 0),
                Reach::Near => (19, 5),
            };
            let limit = 1i64 << (bits - 1);
            if !(-limit..limit).contains(&distance) {
                return Err(LowerError::RelocationOutOfRange {
                    offset: fixup.at * 4,
                    target: target * 4,
                });
            }
            self.words[fixup.at] |= (distance as u32 & ((1 << bits) - 1)) << shift;
        }
        Ok(self
            .words
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect())
    }

    fn offset_of(&self, label: Label) -> usize {
        self.labels[label.0].unwrap_or(0) * 4
    }

    fn prologue(&mut self, size: u32, saved: &[Gpr], saved_simd: &[Simd]) {
        debug_assert!(!saved.contains(&LR));
        let (pairs, area) = Self::saved_pairs(saved, saved_simd);
        self.emit(PUSH_FRAME);
        self.emit(add_immediate(ADD, true, FP, SP, 0, false));
        self.add_value(true, SP, SP, -i64::from(area), A);
        for (simd, first, second, offset) in pairs {
            self.emit(pair(false, simd, first, second, FP, offset));
        }
        // Touch every page in order, so that an overflow reaches a guard page.
        for _ in 0..size / STACK_PROBE_BYTES {
            self.add_value(true, SP, SP, -i64::from(STACK_PROBE_BYTES), A);
            self.store(ZR, SP, 0, 8);
        }
        self.add_value(true, SP, SP, -i64::from(size % STACK_PROBE_BYTES), A);
        self.mov(Self::STATE, 0);
    }

    fn teardown(&mut self, _size: u32, saved: &[Gpr], saved_simd: &[Simd]) {
        let (pairs, _) = Self::saved_pairs(saved, saved_simd);
        for (simd, first, second, offset) in pairs {
            // A single register was stored twice and LDP cannot load one
            // register twice.
            if first == second {
                self.addressed(FP, offset, |base, offset| {
                    if simd {
                        simd_access(true, 8, first, base, Offset::Immediate(offset))
                    } else {
                        access(Access::LoadZero, 8, first, base, Offset::Immediate(offset))
                    }
                });
            } else {
                self.emit(pair(true, simd, first, second, FP, offset));
            }
        }
        self.emit(add_immediate(ADD, true, SP, FP, 0, false));
        self.emit(POP_FRAME);
    }

    fn ret(&mut self) {
        self.emit(RET);
    }

    fn save_state_argument(&mut self) {
        self.mov(0, Self::STATE);
    }

    fn jump_register(&mut self, target: Gpr) {
        self.emit(BR | (u32::from(target) << 5));
    }

    fn jump(&mut self, target: Label) {
        self.branch(0x1400_0000, target, Reach::Far);
    }

    fn jump_if(&mut self, cc: Cc, target: Label) {
        self.branch_if(condition(cc), target);
    }

    fn jump_if_word(&mut self, address: Gpr, target: Label) {
        self.load(A, address, 0, 4, false);
        self.branch(compare_and_branch(false, A), target, Reach::Near);
    }

    fn call_state(&mut self, offset: i32) {
        self.load(A, Self::STATE, offset, 8, false);
        self.emit(BLR | (u32::from(A) << 5));
    }

    fn mov(&mut self, dst: Gpr, src: Gpr) {
        if dst == SP || src == SP {
            self.emit(add_immediate(ADD, true, dst, src, 0, false));
        } else if dst != src {
            self.three(ORR, true, dst, ZR, src);
        }
    }

    fn mov_w(&mut self, wide: bool, dst: Gpr, src: Gpr) {
        if wide {
            self.mov(dst, src);
        } else {
            self.three(ORR, false, dst, ZR, src);
        }
    }

    fn imm(&mut self, dst: Gpr, value: u64) {
        let halves = [0u32, 16, 32, 48].map(|shift| (shift, (value >> shift) as u16));
        let zeros = halves.iter().filter(|(_, half)| *half == 0).count();
        let ones = halves.iter().filter(|(_, half)| *half == u16::MAX).count();
        if zeros < 3
            && ones < 3
            && let Some(field) = bitmask(value, true)
        {
            self.emit(ORR_IMMEDIATE | (1 << 31) | field | registers(dst, ZR, 0));
            return;
        }
        // Start with the more frequent half and insert the others.
        let (opcode, skipped, invert) = if ones > zeros {
            (0x9280_0000u32, u16::MAX, u16::MAX)
        } else {
            (0xd280_0000u32, 0, 0)
        };
        let mut started = false;
        for (shift, half) in halves {
            if half == skipped {
                continue;
            }
            let (opcode, half) = if started {
                (0xf280_0000, half)
            } else {
                (opcode, half ^ invert)
            };
            started = true;
            self.emit(opcode | ((shift / 16) << 21) | (u32::from(half) << 5) | u32::from(dst));
        }
        if !started {
            self.emit(opcode | u32::from(dst));
        }
    }

    fn alu(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, b: Gpr) {
        self.three(register_opcode(op), wide, dst, a, b);
    }

    fn alu_shifted(
        &mut self,
        op: Alu,
        wide: bool,
        dst: Gpr,
        a: Gpr,
        b: Gpr,
        shift: Shift,
        amount: u32,
    ) {
        let kind = match shift {
            Shift::Shl => 0b00,
            Shift::Shr => 0b01,
            Shift::Sar => 0b10,
            Shift::Ror => 0b11,
        };
        let opcode = register_opcode(op) | (kind << 22);
        self.emit(three_registers(opcode, wide, dst, a, b, amount));
    }

    fn alu_imm(&mut self, op: Alu, wide: bool, dst: Gpr, a: Gpr, value: i64) {
        let value = if wide { value } else { i64::from(value as i32) };
        let (opcode, value) = match op {
            Alu::Add => return self.add_value(wide, dst, a, value, A),
            Alu::Sub => return self.add_value(wide, dst, a, value.wrapping_neg(), A),
            Alu::And => (AND, value),
            Alu::Or => (ORR, value),
            Alu::Xor => (EOR, value),
            Alu::AndNot => (AND, !value),
            Alu::OrNot => (ORR, !value),
            Alu::XorNot => (EOR, !value),
        };
        if value == -1 && opcode != AND {
            let invert = if opcode == EOR { a } else { ZR };
            self.three(ORN, wide, dst, ZR, invert);
            return;
        }
        if let Some(field) = bitmask(value as u64, wide) {
            let immediate = match opcode {
                AND => AND_IMMEDIATE,
                ORR => ORR_IMMEDIATE,
                _ => EOR_IMMEDIATE,
            };
            let wide = u32::from(wide) << 31;
            self.emit(immediate | wide | field | registers(dst, a, 0));
            return;
        }
        self.imm(A, value as u64);
        self.three(opcode, wide, dst, a, A);
    }

    fn add_shifted(&mut self, dst: Gpr, a: Gpr, b: Gpr, shift: u32) {
        self.emit(three_registers(ADD, true, dst, a, b, shift));
    }

    fn add_keep_flags(&mut self, dst: Gpr, a: Gpr, value: i32) {
        self.add_value(true, dst, a, i64::from(value), A);
    }

    fn sub_compare(&mut self, dst: Gpr, a: Gpr, value: u32) {
        if value < 1 << 12 {
            self.emit(add_immediate(SUBS, true, dst, a, value, false));
        } else {
            self.imm(A, u64::from(value));
            self.three(SUBS, true, dst, a, A);
        }
    }

    fn shift(&mut self, op: Shift, wide: bool, dst: Gpr, a: Gpr, amount: Gpr) {
        let opcode = match op {
            Shift::Shl => LSLV,
            Shift::Shr => LSRV,
            Shift::Sar => ASRV,
            Shift::Ror => RORV,
        };
        self.three(opcode, wide, dst, a, amount);
    }

    fn shift_imm(&mut self, op: Shift, wide: bool, dst: Gpr, a: Gpr, amount: u32) {
        let bits = if wide { 64 } else { 32 };
        if amount == 0 {
            return self.mov_w(wide, dst, a);
        }
        let word = match op {
            Shift::Shl => bitfield(false, wide, dst, a, bits - amount, bits - 1 - amount),
            Shift::Shr => bitfield(false, wide, dst, a, amount, bits - 1),
            Shift::Sar => bitfield(true, wide, dst, a, amount, bits - 1),
            Shift::Ror => extract(wide, dst, a, a, amount),
        };
        self.emit(word);
    }

    fn extend(&mut self, dst: Gpr, src: Gpr, bits: u32, signed: bool) {
        match (bits, signed) {
            (64, _) => self.mov(dst, src),
            (32, false) => self.mov_w(false, dst, src),
            _ => self.emit(bitfield(signed, true, dst, src, 0, bits - 1)),
        }
    }

    fn unary(&mut self, op: Unary, wide: bool, dst: Gpr, src: Gpr) {
        match op {
            Unary::Clz => self.emit(one_register(CLZ, wide, dst, src)),
            Unary::Rbit => self.emit(one_register(RBIT, wide, dst, src)),
            Unary::Ctz => {
                self.emit(one_register(RBIT, wide, dst, src));
                self.emit(one_register(CLZ, wide, dst, dst));
            }
            Unary::Bswap => self.emit(reverse_bytes(wide, dst, src)),
            Unary::Popcnt => self.count_ones(wide, dst, src),
        }
    }

    fn mul(&mut self, wide: bool, dst: Gpr, a: Gpr, b: Gpr) {
        self.emit(multiply_add(false, wide, dst, ZR, a, b));
    }

    fn mul_high(&mut self, signed: bool, dst: Gpr, a: Gpr, b: Gpr) {
        self.emit(multiply_high(signed, dst, a, b));
    }

    fn div(&mut self, signed: bool, wide: bool, results: DivResults, a: Gpr, b: Gpr) {
        let opcode = if signed { SDIV } else { UDIV };
        if results == DivResults::Quotient {
            self.three(opcode, wide, Self::T0, a, b);
        } else {
            // Arm divides by zero with the quotient 0, so the remainder is `a`.
            self.three(opcode, wide, A, a, b);
            self.emit(multiply_add(true, wide, Self::T1, a, A, b));
            if results == DivResults::Remainder {
                return;
            }
            self.mov(Self::T0, A);
        }
        let done = self.new_label();
        self.branch(compare_and_branch(wide, b), done, Reach::Near);
        self.imm(Self::T0, if wide { u64::MAX } else { 0xffff_ffff });
        self.bind(done);
    }

    fn cmp(&mut self, wide: bool, a: Gpr, b: Gpr) {
        self.three(SUBS, wide, ZR, a, b);
    }

    fn cmp_imm(&mut self, wide: bool, a: Gpr, value: i64) {
        let value = if wide { value } else { i64::from(value as i32) };
        // ADDS sets the same flags as SUBS of the negated value except for 0.
        const ADDS: u32 = 0x2b00_0000;
        let (opcode, magnitude) = if value < 0 {
            (ADDS, value.unsigned_abs())
        } else {
            (SUBS, value as u64)
        };
        if magnitude < 1 << 12 {
            let word = add_immediate(opcode, wide, ZR, a, magnitude as u32, false);
            self.emit(word);
        } else if magnitude < 1 << 24 && magnitude & 0xfff == 0 {
            let word = add_immediate(opcode, wide, ZR, a, (magnitude >> 12) as u32, true);
            self.emit(word);
        } else {
            self.imm(A, value as u64);
            self.cmp(wide, a, A);
        }
    }

    fn test_imm(&mut self, a: Gpr, value: u64) {
        match bitmask(value, true) {
            Some(field) => {
                self.emit(ANDS_IMMEDIATE | (1 << 31) | field | registers(ZR, a, 0));
            }
            None => {
                self.imm(A, value);
                self.three(0x6a00_0000, true, ZR, a, A);
            }
        }
    }

    fn set(&mut self, cc: Cc, dst: Gpr) {
        self.emit(set(condition(cc), dst));
    }

    fn select(&mut self, cc: Cc, dst: Gpr, a: Gpr, b: Gpr) {
        self.emit(select(cc, dst, a, b));
    }

    fn load(&mut self, dst: Gpr, base: Gpr, offset: i32, size: u32, signed: bool) {
        let kind = load_kind(signed);
        self.addressed(base, offset, |base, offset| {
            access(kind, size, dst, base, Offset::Immediate(offset))
        });
    }

    fn store(&mut self, src: Gpr, base: Gpr, offset: i32, size: u32) {
        self.addressed(base, offset, |base, offset| {
            access(Access::Store, size, src, base, Offset::Immediate(offset))
        });
    }

    fn load_indexed(&mut self, dst: Gpr, base: Gpr, index: Gpr, size: u32, signed: bool) {
        let word = access(load_kind(signed), size, dst, base, Offset::Register(index));
        self.words.extend(word);
    }

    fn store_indexed(&mut self, src: Gpr, base: Gpr, index: Gpr, size: u32) {
        let word = access(Access::Store, size, src, base, Offset::Register(index));
        self.words.extend(word);
    }

    fn probe_tlb(&mut self, table: Gpr, address: Gpr, size: u32, miss: Label) -> Gpr {
        // Address bits 21:12 select a 16-byte entry.
        self.emit(bitfield(false, true, A, address, 12, 21));
        self.emit(three_registers(ADD, true, A, table, A, 4));
        self.emit(pair(true, false, A, B, A, 0));
        // The page of the last byte equals the tag only when the access stays
        // in the page the entry stands for.
        let last = if size == 1 {
            address
        } else {
            self.emit(add_immediate(ADD, true, Self::T1, address, size - 1, false));
            Self::T1
        };
        self.alu_imm(Alu::And, true, Self::T1, last, !0xfff);
        self.cmp(true, A, Self::T1);
        self.jump_if(Cc::Ne, miss);
        B
    }

    fn fence(&mut self) {
        self.emit(BARRIER);
    }

    fn partial_fence(&mut self, loads: bool, stores: bool) {
        match (loads, stores) {
            (false, false) => {}
            (true, false) => self.emit(LOAD_BARRIER),
            (false, true) => self.emit(STORE_BARRIER),
            // Two barriers cost more than a full one.
            (true, true) => self.fence(),
        }
    }

    fn has_atomics(&self) -> bool {
        self.features.atomics
    }

    fn amo(&mut self, op: Amo, size: u32, old: Gpr, address: Gpr, operand: Gpr) {
        const ACQUIRE_RELEASE: u32 = 0x38e0_0000;
        let (operation, operand) = match op {
            Amo::Add => (0, operand),
            Amo::And => {
                // LDCLR clears the bits that are set in its operand.
                self.three(ORN, true, A, ZR, operand);
                (1, A)
            }
            Amo::Xor => (2, operand),
            Amo::Or => (3, operand),
            Amo::Max => (4, operand),
            Amo::Min => (5, operand),
            Amo::Umax => (6, operand),
            Amo::Umin => (7, operand),
            Amo::Swap => (8, operand),
        };
        self.emit(
            ACQUIRE_RELEASE
                | (size.trailing_zeros() << 30)
                | (operation << 12)
                | registers(old, address, operand),
        );
    }

    fn compare_and_swap(&mut self, size: u32, address: Gpr, new: Gpr) {
        const CASAL: u32 = 0x08e0_fc00;
        self.mov(A, Self::T0);
        self.emit(CASAL | (size.trailing_zeros() << 30) | registers(new, address, Self::T0));
        self.cmp(true, Self::T0, A);
    }

    fn has_pair_swap(&self) -> bool {
        self.features.atomics
    }

    fn compare_and_swap_pair(&mut self, low: i32) {
        // CASPAL names each pair by its first register, which is even.
        const { assert!(Self::T0 == 0 && Self::T1 == 1 && B == A + 1) };
        self.load(A, SP, low, 8, false);
        self.fmov_from_gpr(true, 4, Self::T0);
        self.fmov_from_gpr(true, 5, Self::T1);
        self.emit(CASPAL | registers(A, Self::T2, Self::T0));
        self.fmov_to_gpr(true, A, 4);
        self.fmov_to_gpr(true, B, 5);
        self.cmp(true, Self::T0, A);
        self.emit(CCMP_EQ | registers(0, Self::T1, B));
    }

    fn has_carryless(&self) -> bool {
        self.features.pmull
    }

    fn carryless(&mut self, high: bool, dst: Gpr, a: Gpr, b: Gpr) {
        self.emit(move_general(true, true, 4, a));
        self.emit(move_general(true, true, 5, b));
        self.emit(PMULL | registers(4, 4, 5));
        if high {
            self.emit(read_high(dst, 4));
        } else {
            self.emit(move_general(false, true, dst, 4));
        }
    }

    fn has_permute(&self) -> bool {
        true
    }

    fn permute_bytes(&mut self, dst: Gpr, table: Gpr, index: Gpr) {
        // The upper half of the table register is zero, and so is the result
        // for every index above 15.
        self.emit(move_general(true, true, 4, table));
        self.emit(move_general(true, true, 5, index));
        self.emit(V_TBL | registers(4, 4, 5));
        self.emit(move_general(false, true, dst, 4));
    }

    fn permute_nibbles(&mut self, dst: Gpr, table: Gpr, index: Gpr) {
        self.split_nibbles(4, table);
        self.split_nibbles(5, index);
        self.emit(V_TBL | registers(4, 4, 5));
        self.emit(V_UZP1 | registers(5, 4, 4));
        self.emit(V_UZP2 | registers(6, 4, 4));
        self.emit(lanes_immediate(V_SHL, 8 + 4, 6, 6));
        self.emit(V_ORR | registers(4, 5, 6));
        self.emit(move_general(false, true, dst, 4));
    }

    fn has_aes(&self) -> bool {
        self.features.aes
    }

    fn aes_round(&mut self, round: AesRound, dst: Gpr, low: Gpr, high: Gpr) {
        self.emit(move_general(true, true, 4, low));
        self.emit(write_lane(64, 4, 1, high));
        self.emit(splat_byte(5, 0));
        let (substitute, mix) = match round {
            AesRound::Encrypt => (AESE, Some(AESMC)),
            AesRound::EncryptLast => (AESE, None),
            AesRound::Decrypt => (AESD, Some(AESIMC)),
            AesRound::DecryptLast => (AESD, None),
        };
        self.emit(substitute | registers(4, 5, 0));
        if let Some(mix) = mix {
            self.emit(mix | registers(4, 4, 0));
        }
        self.emit(move_general(false, true, dst, 4));
    }

    fn aes_inverse_mix(&mut self, dst: Gpr, src: Gpr) {
        self.emit(move_general(true, true, 4, src));
        self.emit(AESIMC | registers(4, 4, 0));
        self.emit(move_general(false, true, dst, 4));
    }

    fn aes_sub_word(&mut self, dst: Gpr, src: Gpr) {
        // ShiftRows has no effect on four equal columns.
        self.emit(duplicate_general(32, 4, src));
        self.emit(splat_byte(5, 0));
        self.emit(AESE | registers(4, 5, 0));
        self.emit(move_general(false, false, dst, 4));
    }

    fn aes_sub_byte(&mut self, inverse: bool, mix: bool, dst: Gpr, src: Gpr) {
        let (substitute, mix_columns) = if inverse {
            (AESD, AESIMC)
        } else {
            (AESE, AESMC)
        };
        self.emit(duplicate_general(8, 4, src));
        self.emit(splat_byte(5, 0));
        self.emit(substitute | registers(4, 5, 0));
        self.emit(read_lane(8, dst, 4, 0));
        if mix {
            self.emit(move_general(true, false, 4, dst));
            self.emit(mix_columns | registers(4, 4, 0));
            self.emit(move_general(false, false, dst, 4));
        }
    }

    fn fmov(&mut self, dst: Simd, src: Simd) {
        if dst != src {
            self.emit(0x1e60_4000 | registers(dst, src, 0));
        }
    }

    fn vmov(&mut self, dst: Simd, src: Simd) {
        if dst != src {
            self.emit(V_ORR | registers(dst, src, src));
        }
    }

    fn fmov_from_gpr(&mut self, wide: bool, dst: Simd, src: Gpr) {
        self.emit(move_general(true, wide, dst, src));
    }

    fn fmov_to_gpr(&mut self, wide: bool, dst: Gpr, src: Simd) {
        self.emit(move_general(false, wide, dst, src));
    }

    fn fload(&mut self, dst: Simd, base: Gpr, offset: i32, size: u32) {
        self.addressed(base, offset, |base, offset| {
            simd_access(true, size, dst, base, Offset::Immediate(offset))
        });
    }

    fn fstore(&mut self, src: Simd, base: Gpr, offset: i32, size: u32) {
        self.addressed(base, offset, |base, offset| {
            simd_access(false, size, src, base, Offset::Immediate(offset))
        });
    }

    fn fload_indexed(&mut self, dst: Simd, base: Gpr, index: Gpr, size: u32) {
        let word = simd_access(true, size, dst, base, Offset::Register(index));
        self.words.extend(word);
    }

    fn fstore_indexed(&mut self, src: Simd, base: Gpr, index: Gpr, size: u32) {
        let word = simd_access(false, size, src, base, Offset::Register(index));
        self.words.extend(word);
    }

    fn has_fma(&self) -> bool {
        true
    }

    fn farith(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        let opcode = match op {
            Farith::Add => 0x1e20_2800,
            Farith::Sub => 0x1e20_3800,
            Farith::Mul => 0x1e20_0800,
            Farith::Div => 0x1e20_1800,
            Farith::Max => 0x1e20_4800,
            Farith::Min => 0x1e20_5800,
        };
        self.emit(opcode | float_type(size) | registers(dst, a, b));
    }

    fn fsqrt(&mut self, size: Fsz, dst: Simd, a: Simd) {
        self.emit(0x1e21_c000 | float_type(size) | registers(dst, a, 0));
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
        let opcode = match (negate_product, negate_addend) {
            (false, false) => 0x1f00_0000,
            (true, false) => 0x1f00_8000,
            (true, true) => 0x1f20_0000,
            (false, true) => 0x1f20_8000,
        };
        self.emit(opcode | float_type(size) | (u32::from(c) << 10) | registers(dst, a, b));
    }

    fn jump_if_nan(&mut self, size: Fsz, a: Simd, b: Simd, target: Label) {
        self.compare_floats(size, a, b);
        self.branch_if(OVERFLOW, target);
    }

    fn fcmp_set(&mut self, op: Fcmp, size: Fsz, dst: Gpr, a: Simd, b: Simd) {
        self.compare_floats(size, a, b);
        let condition = match op {
            Fcmp::Eq => condition(Cc::Eq),
            Fcmp::Lt => MINUS,
            Fcmp::Le => condition(Cc::Ule),
        };
        self.emit(set(condition, dst));
    }

    fn jump_unless_ordinary(&mut self, size: Fsz, value: Simd, least: Option<Simd>, target: Label) {
        const FABS: u32 = 0x1e20_c000;
        let least = least.unwrap_or_else(|| {
            self.emit(match size {
                // MOVI V5.8H, #0x04, LSL #8
                Fsz::H => 0x4f00_a485,
                Fsz::S => splat_word(5, 0x80, 16),
                // The lower half also becomes 2^20.
                Fsz::D => splat_word(5, 0x10, 16),
            });
            5
        });
        self.emit(FABS | float_type(size) | registers(4, value, 0));
        self.compare_floats(size, 4, least);
        // Less than, equal or unordered.
        self.jump_if(Cc::Sle, target);
    }

    fn fconvert(&mut self, dst_size: Fsz, dst: Simd, src_size: Fsz, src: Simd) {
        let opcode = (float_type(dst_size) >> 22) << 15;
        self.emit(0x1e22_4000 | float_type(src_size) | opcode | registers(dst, src, 0));
    }

    fn int_to_float(&mut self, signed: bool, wide: bool, size: Fsz, dst: Simd, src: Gpr) {
        let opcode = if signed { 0x1e22_0000 } else { 0x1e23_0000 };
        let wide = u32::from(wide) << 31;
        self.emit(opcode | wide | float_type(size) | registers(dst, src, 0));
    }

    fn round_to_integral(&mut self, round: Round, inexact: bool, size: Fsz, dst: Simd, src: Simd) {
        // The FRINT* instructions other than FRINTX never raise inexact.
        let opcode = match round {
            Round::Nearest => 0x1e24_4000,
            Round::Up => 0x1e24_c000,
            Round::Down => 0x1e25_4000,
            Round::Zero => 0x1e25_c000,
            Round::Away => 0x1e26_4000,
            Round::Current => 0x1e27_c000,
        };
        self.emit(opcode | float_type(size) | registers(dst, src, 0));
        if inexact {
            self.emit(0x1e27_4000 | float_type(size) | registers(4, src, 0));
        }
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
        self.convert_to_integer(round, signed, wide, dst, size, src, invalid);
    }

    fn fsign(&mut self, size: Fsz, invert: bool, xor: bool, dst: Simd, a: Simd, b: Simd) {
        self.combine_signs(size, invert, xor, dst, a, b);
    }

    fn float_enter(&mut self, frm: Gpr) {
        // RISC-V orders the modes RNE, RTZ, RDN, RUP and FPCR.RMode encodes
        // them as 0, 3, 2, 1.
        self.three(SUB, false, A, ZR, frm);
        self.emit(bitfield(false, false, A, A, 32 - 22, 1));
        self.emit(write_system(FPCR, A));
    }

    fn float_leave(&mut self) {
        self.emit(write_system(FPCR, ZR));
    }

    fn float_suspend(&mut self, offset: i32) {
        self.emit(read_system(FPCR, A));
        self.emit(read_system(FPSR, B));
        self.emit(word_pair(false, A, B, SP, offset));
        self.emit(write_system(FPCR, ZR));
    }

    fn float_resume(&mut self, offset: i32) {
        self.emit(word_pair(true, A, B, SP, offset));
        self.emit(write_system(FPCR, A));
        self.alu_imm(Alu::And, false, B, B, !UFC);
        self.emit(write_system(FPSR, B));
    }

    fn float_merge_flags(&mut self, dst: Gpr) {
        const UNDERFLOW: i64 = 1 << 1;
        self.read_flags();
        self.alu_imm(Alu::And, false, A, A, !UNDERFLOW);
        self.three(ORR, true, dst, dst, A);
    }

    fn jump_unless_underflow(&mut self, target: Label) {
        self.emit(read_system(FPSR, A));
        self.test_imm(A, UFC as u64);
        self.jump_if(Cc::Eq, target);
    }

    fn float_drop_flags(&mut self, fflags: Gpr) {
        let done = self.new_label();
        self.read_flags();
        self.three(BIC, false, A, A, fflags);
        self.cmp_imm(false, A, 0);
        self.jump_if(Cc::Eq, done);
        self.emit(write_system(FPSR, ZR));
        self.bind(done);
    }

    fn float_save_flags(&mut self, offset: i32) {
        self.emit(read_system(FPSR, A));
        self.store(A, SP, offset, 4);
    }

    fn float_restore_flags(&mut self, offset: i32) {
        self.load(A, SP, offset, 4, false);
        self.alu_imm(Alu::And, false, A, A, !UFC);
        self.emit(write_system(FPSR, A));
    }

    fn has_vectors(&self) -> bool {
        true
    }

    fn lanes(&mut self, op: Lane, bits: u32, dst: Simd, a: Simd, b: Simd) {
        self.lane_operation(op, bits, dst, a, b);
    }

    fn lanes_mul_add(&mut self, subtract: bool, bits: u32, dst: Simd, a: Simd, b: Simd, c: Simd) {
        self.multiply_add_lanes(subtract, bits, dst, a, b, c);
    }

    fn lanes_shift_imm(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, amount: u32) {
        let (opcode, field) = match op {
            _ if amount == 0 => return self.vmov(dst, a),
            Shift::Shl => (V_SHL, bits + amount),
            Shift::Shr => (V_USHR, 2 * bits - amount),
            Shift::Sar | Shift::Ror => (V_SSHR, 2 * bits - amount),
        };
        self.emit(lanes_immediate(opcode, field, dst, a));
    }

    fn lanes_shift(&mut self, op: Shift, bits: u32, dst: Simd, a: Simd, b: Simd) {
        // USHL and SSHL use the low byte of a lane as a signed left shift.
        self.emit(splat_byte(4, bits as u8 - 1));
        self.emit(V_AND | registers(4, b, 4));
        if op != Shift::Shl {
            self.emit(V_NEG | registers(4, 4, 0));
        }
        let opcode = if op == Shift::Sar { V_SSHL } else { V_USHL };
        self.emit(lanes(opcode, bits, dst, a, 4));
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
        let opcode = match (subtract, signed) {
            (false, false) => V_UQADD,
            (false, true) => V_SQADD,
            (true, false) => V_UQSUB,
            (true, true) => V_SQSUB,
        };
        self.emit(lanes(opcode, bits, dst, a, b));
    }

    fn table_bytes(&mut self, dst: Simd, table: Simd, index: Simd) {
        self.emit(V_TBL | registers(dst, table, index));
    }

    fn float_widen(&mut self, from: Fsz, high: bool, dst: Simd, src: Simd) {
        let half = if high { HALF } else { 0 };
        let to = twice_the_size(from);
        self.emit(float_lanes(V_FCVTL | half, to, dst, src, 0));
    }

    fn float_narrow(&mut self, odd: bool, to: Fsz, dst: Simd, low: Simd, high: Simd) {
        debug_assert!(!odd || to == Fsz::S);
        let convert = if odd { V_FCVTXN } else { V_FCVTN };
        let from = twice_the_size(to);
        self.emit(float_lanes(convert, from, 4, low, 0));
        self.emit(float_lanes(convert | HALF, from, 4, high, 0));
        self.vmov(dst, 4);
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
        self.convert_lanes_to_integers(round, signed, bits, size, dst, src, scratch, invalid);
    }

    fn int_lanes_to_float(&mut self, signed: bool, size: Fsz, dst: Simd, src: Simd) {
        let opcode = if signed { V_SCVTF } else { V_UCVTF };
        self.emit(float_lanes(opcode, size, dst, src, 0));
    }

    fn widen_mul(&mut self, bits: u32, signed: bool, high: bool, dst: Simd, a: Simd, b: Simd) {
        let opcode = if signed { V_SMULL } else { V_UMULL };
        let half = if high { HALF } else { 0 };
        self.emit(lanes(opcode | half, bits, dst, a, b));
    }

    fn dot_bytes(&mut self, signed: [bool; 2], dst: Simd, a: Simd, b: Simd) {
        self.multiply_and_add_bytes(signed, dst, a, b);
    }

    fn splat_gpr(&mut self, bits: u32, dst: Simd, src: Gpr) {
        self.emit(duplicate_general(bits, dst, src));
    }

    fn splat_lane(&mut self, bits: u32, dst: Simd, src: Simd) {
        self.emit(duplicate_lane(bits, dst, src));
    }

    fn vzero(&mut self, dst: Simd) {
        self.emit(splat_byte(dst, 0));
    }

    fn vselect(&mut self, dst: Simd, mask: Simd, a: Simd, b: Simd) {
        if dst == b && dst != mask {
            self.emit(V_BIT | registers(dst, a, mask));
        } else if dst == a && dst != mask {
            self.emit(V_BIF | registers(dst, b, mask));
        } else {
            self.vmov(dst, mask);
            self.emit(V_BSL | registers(dst, a, b));
        }
    }

    fn lane_mask_to_gpr(&mut self, bits: u32, dst: Gpr, src: Simd) {
        self.gather_mask(bits, dst, src);
    }

    fn lane_mask_from_gpr(&mut self, bits: u32, dst: Simd, src: Gpr) {
        self.spread_mask(bits, dst, src);
    }

    fn widen(&mut self, bits: u32, signed: bool, high: bool, dst: Simd, src: Simd) {
        let opcode = if signed { V_SSHLL } else { V_USHLL };
        let half = if high { HALF } else { 0 };
        self.emit(lanes_immediate(opcode | half, bits, dst, src));
    }

    fn narrow(&mut self, bits: u32, dst: Simd, low: Simd, high: Simd) {
        self.emit(lanes(V_UZP1, bits, dst, low, high));
    }

    fn extract_bytes(&mut self, dst: Simd, low: Simd, high: Simd, amount: u32) {
        self.emit(extract_vector(dst, low, high, amount));
    }

    fn reduce_add(&mut self, bits: u32, dst: Simd, src: Simd) {
        if bits == 64 {
            self.emit(V_ADDP_D | registers(dst, src, 0));
        } else {
            self.emit(lanes(V_ADDV, bits, dst, src, 0));
        }
    }

    fn insert_low(&mut self, bits: u32, dst: Simd, src: Simd) {
        self.emit(copy_lane(bits, dst, 0, src));
    }

    fn extract_lane(&mut self, bits: u32, dst: Gpr, src: Simd, lane: u32) {
        self.emit(read_lane(bits, dst, src, lane));
    }

    fn insert_lane(&mut self, bits: u32, dst: Simd, lane: u32, src: Gpr) {
        self.emit(write_lane(bits, dst, lane, src));
    }

    fn float_lanes(&mut self, op: Farith, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        let opcode = match op {
            Farith::Add => V_FADD,
            Farith::Sub => V_FSUB,
            Farith::Mul => V_FMUL,
            Farith::Div => V_FDIV,
            Farith::Min => V_FMIN,
            Farith::Max => V_FMAX,
        };
        self.emit(float_lanes(opcode, size, dst, a, b));
    }

    fn float_lanes_sqrt(&mut self, size: Fsz, dst: Simd, a: Simd) {
        self.emit(float_lanes(V_FSQRT, size, dst, a, 0));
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
        let opcode = if negate_product { V_FMLS } else { V_FMLA };
        let accumulator = if negate_addend {
            self.emit(float_lanes(V_FNEG, size, 4, c, 0));
            4
        } else if dst == c || (dst != a && dst != b) {
            self.vmov(dst, c);
            dst
        } else {
            self.vmov(4, c);
            4
        };
        self.emit(float_lanes(opcode, size, accumulator, a, b));
        self.vmov(dst, accumulator);
    }

    fn float_lanes_compare(&mut self, op: Fcmp, size: Fsz, dst: Simd, a: Simd, b: Simd) {
        let word = match op {
            Fcmp::Eq => float_lanes(V_FCMEQ, size, dst, a, b),
            Fcmp::Lt => float_lanes(V_FCMGT, size, dst, b, a),
            Fcmp::Le => float_lanes(V_FCMGE, size, dst, b, a),
        };
        self.emit(word);
    }

    fn jump_if_nan_lanes(&mut self, size: Fsz, a: Simd, b: Simd, _scratch: Simd, target: Label) {
        self.check_nan_lanes(size, a, b, target);
    }

    fn jump_unless_ordinary_lanes(
        &mut self,
        size: Fsz,
        exact_small: bool,
        value: Simd,
        scratch: Simd,
        target: Label,
    ) {
        self.check_ordinary_lanes(size, exact_small, value, scratch, target);
    }

    fn jump_unless_ordinary_pair(
        &mut self,
        size: Fsz,
        exact_small: bool,
        values: [Simd; 2],
        scratch: Simd,
        target: Label,
    ) {
        self.check_ordinary_pair(size, exact_small, values, scratch, target);
    }
}

/// The next wider format of a conversion.
fn twice_the_size(size: Fsz) -> Fsz {
    if size == Fsz::H { Fsz::S } else { Fsz::D }
}

fn load_kind(signed: bool) -> Access {
    if signed {
        Access::LoadSigned
    } else {
        Access::LoadZero
    }
}
