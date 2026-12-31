//! SVE instructions that only use predicates and general-purpose registers, as
//! operations of the 16 bits that a predicate has at a vector length of 128 bits.
//! A few of them also have operations for the 32 bits of a length of 256 bits.
//!
//! The predicates and FFR are fields of the CPU, with one bit for every byte of
//! a vector. The lowest bit of an element decides whether it is active. All
//! operations are 64 bits wide, so that a shift by 16 never loses anything.

use std::mem::offset_of;

use super::*;
use crate::aarch64::execute::math::sve_pattern_count;
use crate::aarch64::execute::sve::admission::{Access, selected};
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{ArmCpuField, ArmRuntimeOp, OpKind};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, Condition, DispSize, MemWidth, OpWidth, SignExtend, SrcOperand, VReg,
};

const VECTOR_BYTES: usize = 16;
/// All bits of a predicate.
const ALL: i64 = 0xffff;
/// Number of FFR behind P0 to P15.
const FFR: u32 = 16;
const N: i64 = 1 << 31;
const Z: i64 = 1 << 30;
const C: i64 = 1 << 29;
const V: i64 = 1 << 28;

/// The field of the CPU with P`number`, or with FFR.
fn predicate_field(number: u32) -> ArmCpuField {
    let offset = if number == FFR {
        offset_of!(AArch64Cpu, sve_ffr)
    } else {
        offset_of!(AArch64Cpu, sve_p) + 4 * number as usize
    };
    ArmCpuField {
        offset: offset as u32,
        bytes: 4,
    }
}

/// The lowest bits of all elements of `1 << size` bytes.
fn element_bits(size: u32) -> i64 {
    [0xffff, 0x5555, 0x1111, 0x0101][size as usize & 3]
}

/// Collects the operations of one instruction.
struct Builder<'a> {
    kinds: Vec<OpKind>,
    temporary: &'a mut dyn FnMut() -> VReg,
    /// The vector length. Only the instructions of [`wide_predicate_operations`]
    /// support others than [`VECTOR_BYTES`].
    vector_bytes: usize,
}

/// `$name` appends the operation `$kind` and returns its result.
macro_rules! binary {
    ($($name:ident => $kind:ident),+ $(,)?) => {
        $(
            fn $name(&mut self, src1: VReg, src2: impl Into<Operand>) -> VReg {
                let dst = (self.temporary)();
                self.kinds.push(OpKind::$kind {
                    dst,
                    src1,
                    src2: src2.into().0,
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                dst
            }
        )+
    };
}

macro_rules! shift {
    ($($name:ident => $kind:ident),+ $(,)?) => {
        $(
            fn $name(&mut self, src: VReg, amount: impl Into<Operand>) -> VReg {
                let dst = (self.temporary)();
                self.kinds.push(OpKind::$kind {
                    dst,
                    src,
                    amount: amount.into().0,
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                });
                dst
            }
        )+
    };
}

/// A register or an immediate.
struct Operand(SrcOperand);

impl From<VReg> for Operand {
    fn from(register: VReg) -> Self {
        Self(match register {
            VReg::Imm(value) => SrcOperand::Imm(value),
            register => SrcOperand::Reg(register),
        })
    }
}

impl From<i64> for Operand {
    fn from(value: i64) -> Self {
        Self(SrcOperand::Imm(value))
    }
}

impl Builder<'_> {
    binary! { and => And, or => Or, xor => Xor, add => Add, sub => Sub }
    shift! { shl => Shl, shr => Shr, sar => Sar }

    fn load(&mut self, number: u32) -> VReg {
        let dst = (self.temporary)();
        let field = predicate_field(number);
        self.kinds
            .push(OpKind::ArmRuntime(ArmRuntimeOp::Load { dst, field }));
        dst
    }

    fn store(&mut self, number: u32, src: VReg) {
        let field = predicate_field(number);
        self.kinds
            .push(OpKind::ArmRuntime(ArmRuntimeOp::Store { src, field }));
    }

    fn constant(&mut self, value: i64) -> VReg {
        let dst = (self.temporary)();
        self.copy(dst, VReg::Imm(value));
        dst
    }

    /// Move `src` to `dst`, which may be an architectural register.
    fn copy(&mut self, dst: VReg, src: VReg) {
        let width = OpWidth::W64;
        let src = Operand::from(src).0;
        self.kinds.push(OpKind::Mov { dst, src, width });
    }

    /// The general-purpose register `number`. The operations read one register
    /// at least, so that zero is not an immediate.
    fn general(&mut self, number: u32) -> VReg {
        match general(number) {
            Some(register) => register,
            None => self.constant(0),
        }
    }

    /// Bits that `a` has and `b` does not. Both have 16 bits at most.
    fn without(&mut self, a: VReg, b: VReg) -> VReg {
        let inverted = self.xor(b, ALL);
        self.and(a, inverted)
    }

    fn negate(&mut self, src: VReg) -> VReg {
        let dst = (self.temporary)();
        self.kinds.push(OpKind::Neg {
            dst,
            src,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        });
        dst
    }

    /// The lowest bit of `value`.
    fn lowest(&mut self, value: VReg) -> VReg {
        let negative = self.negate(value);
        self.and(value, negative)
    }

    /// 1 if `value`, which is below 2^63, is not 0.
    fn is_nonzero(&mut self, value: VReg) -> VReg {
        let negative = self.negate(value);
        self.shr(negative, 63)
    }

    /// 1 if the highest bit of `governing` is also in `value`, all bits of which
    /// are in `governing`. The part of `governing` that has this bit is greater
    /// than the rest.
    fn has_last(&mut self, governing: VReg, value: VReg) -> VReg {
        let rest = self.xor(governing, value);
        let difference = self.sub(rest, value);
        self.shr(difference, 63)
    }

    /// `if_true` if `src1` and `src2` compare as `condition`, else `if_false`.
    /// Changes NZCV.
    fn choose(
        &mut self,
        [src1, src2]: [VReg; 2],
        condition: Condition,
        if_true: VReg,
        if_false: VReg,
    ) -> VReg {
        let width = OpWidth::W64;
        let dst = (self.temporary)();
        self.copy(dst, if_false);
        let src = match if_true {
            VReg::Imm(value) => self.constant(value),
            register => register,
        };
        let src2 = Operand::from(src2).0;
        self.kinds.push(OpKind::Cmp { src1, src2, width });
        self.kinds.push(OpKind::CMove {
            dst,
            src,
            cond: condition,
            width,
        });
        dst
    }

    fn set_flags(&mut self, value: VReg) {
        self.kinds.push(OpKind::Mov {
            dst: VReg::Arch(ArchReg::Arm(ArmReg::Nzcv)),
            src: SrcOperand::Reg(value),
            width: OpWidth::W32,
        });
    }

    /// NZCV of `PredTest(governing, result)`: N if the first active element is
    /// true, Z if none is, and C if the last one is not.
    fn test(&mut self, governing: VReg, result: VReg) {
        let result = self.and(governing, result);
        let lowest = self.lowest(governing);
        let first = self.and(result, lowest);
        let first = self.is_nonzero(first);
        let any = self.is_nonzero(result);
        let last = self.has_last(governing, result);
        self.set_test_flags(first, any, last);
    }

    /// As [`Self::test`] for a result of elements of `1 << size` bytes that all
    /// are active.
    fn test_all(&mut self, size: u32, result: VReg) {
        let first = self.and(result, 1);
        let any = self.is_nonzero(result);
        let last = self.shr(result, (self.vector_bytes - (1 << size)) as i64);
        self.set_test_flags(first, any, last);
    }

    /// The lowest bits of all elements of `1 << size` bytes in a vector.
    fn every_element(&self, size: u32) -> i64 {
        let half = element_bits(size);
        if self.vector_bytes == VECTOR_BYTES {
            half
        } else {
            half << VECTOR_BYTES | half
        }
    }

    /// Set NZCV from the answers 0 or 1.
    fn set_test_flags(&mut self, first: VReg, any: VReg, last: VReg) {
        let first = self.shl(first, 31);
        let any = self.shl(any, 30);
        let last = self.shl(last, 29);
        let flags = self.or(first, any);
        let flags = self.or(flags, last);
        let flags = self.xor(flags, Z | C);
        self.set_flags(flags);
    }

    /// The number of bits of `value`.
    fn count(&mut self, src: VReg) -> VReg {
        let dst = (self.temporary)();
        let width = OpWidth::W64;
        self.kinds.push(OpKind::Popcnt { dst, src, width });
        dst
    }

    /// `value & mask | (value << amount) & mask_above`, one step of moving bits
    /// apart.
    fn spread(&mut self, value: VReg, chunk: u32) -> VReg {
        let mut spread = value;
        for (distance, mask) in [(4, 0x0f0f), (2, 0x3333), (1, 0x5555)] {
            if distance >= chunk {
                let moved = self.shl(spread, i64::from(distance));
                let both = self.or(spread, moved);
                spread = self.and(both, mask);
            }
        }
        spread
    }

    /// Move the even chunks of `chunk` bits next to each other.
    fn gather(&mut self, value: VReg, chunk: u32) -> VReg {
        let mut gathered = self.and(value, even_chunks(chunk));
        for (distance, mask) in [(1, 0x3333), (2, 0x0f0f), (4, 0x00ff)] {
            if distance >= chunk {
                let moved = self.shr(gathered, i64::from(distance));
                let both = self.or(gathered, moved);
                gathered = self.and(both, mask);
            }
        }
        gathered
    }

    /// A predicate whose first or, with `at_end`, last `count` elements are
    /// true. `count` is not above their number.
    fn elements(&mut self, count: VReg, size: u32, at_end: bool) -> VReg {
        let bits = self.shl(count, i64::from(size));
        let one = self.constant(1);
        let run = if at_end {
            let all = self.constant(self.vector_bytes as i64);
            let clear = self.sub(all, bits);
            let limit = self.shl(one, clear);
            self.negate(limit)
        } else {
            let limit = self.shl(one, bits);
            self.sub(limit, 1)
        };
        let every = self.every_element(size);
        self.and(run, every)
    }
}

/// The chunks of `chunk` bits with an even number.
fn even_chunks(chunk: u32) -> i64 {
    match chunk {
        1 => 0x5555,
        2 => 0x3333,
        4 => 0x0f0f,
        _ => 0x00ff,
    }
}

fn general(number: u32) -> Option<VReg> {
    let number = number & 31;
    (number != 31).then_some(VReg::Arch(ArchReg::Arm(ArmReg::X(number as u8))))
}

/// The operations of `word`, or `None` if it is no such instruction or a CPU
/// with `features` does not execute it. `temporary` names a new virtual
/// register. The operations are precise: an access comes before every change.
pub(super) fn predicate_operations(
    word: u32,
    features: ArmFeatures,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    if word >> 25 & 15 != 0b0010
        || !features.contains(ArmFeatures::SVE)
        || selected(word, features)?.access != Access::Sve
    {
        return None;
    }
    let mut builder = Builder {
        kinds: Vec::new(),
        temporary: &mut temporary,
        vector_bytes: VECTOR_BYTES,
    };
    let known = match word >> 24 {
        0x05 => builder.permutation(word),
        0x04 => builder.saturating_count(word),
        0x25 => builder.predicate(word),
        0x84 | 0x85 | 0xc4 | 0xc5 | 0xe5 => builder.access(word),
        _ => None,
    };
    known.map(|()| builder.kinds)
}

/// The operations of `word`, an SVE instruction that the CPU executes, for
/// vectors of 256 bits, if it is `PTRUE`, `PFALSE`, `SETFFR`, `RDFFR`, a `WHILE`
/// that counts up, or `LDR` or `STR` of a predicate.
pub(super) fn wide_predicate_operations(
    word: u32,
    mut temporary: impl FnMut() -> VReg,
) -> Option<Vec<OpKind>> {
    let is_access = matches!(word & 0xffc0_e010, 0x8580_0000 | 0xe580_0000);
    let generates = word & 0xff3f_fc10 == 0x2518_e000
        || word & 0xffff_fff0 == 0x2518_e400
        || word == 0x252c_9000
        || word & 0xffff_fff0 == 0x2519_f000
        || word & 0xff20_e400 == 0x2520_0400;
    let mut builder = Builder {
        kinds: Vec::new(),
        temporary: &mut temporary,
        vector_bytes: 2 * VECTOR_BYTES,
    };
    if is_access {
        builder.access(word)?;
    } else if generates {
        builder.predicate(word)?;
    } else {
        return None;
    }
    Some(builder.kinds)
}

impl Builder<'_> {
    /// `ZIP`, `UZP`, `TRN`, `REV` and `PUNPK` of predicates.
    fn permutation(&mut self, word: u32) -> Option<()> {
        let field = |shift: u32| word >> shift & 15;
        let size = word >> 22 & 3;
        let chunk = 1 << size;
        let (pd, pn, pm) = (field(0), field(5), field(16));
        let even = even_chunks(chunk);
        let distance = i64::from(chunk);
        let result = if word & 0xfffe_fe10 == 0x0530_4000 {
            // PUNPKLO and PUNPKHI.
            let source = self.load(pn);
            let half = self.shr(source, if word >> 16 & 1 != 0 { 8 } else { 0 });
            let half = self.and(half, 0xff);
            self.spread(half, 1)
        } else if word & 0xff3f_fe10 == 0x0534_4000 {
            // REV swaps neighbors at every distance that is a multiple of an
            // element.
            let mut reversed = self.load(pn);
            for distance in [8, 4, 2, 1].into_iter().filter(|&size| size >= chunk) {
                let mask = even_chunks(distance);
                let low = self.and(reversed, mask);
                let low = self.shl(low, i64::from(distance));
                let high = self.shr(reversed, i64::from(distance));
                let high = self.and(high, mask);
                reversed = self.or(low, high);
            }
            reversed
        } else if word & 0xff30_e210 == 0x0520_4000 {
            let sources = [pn, pm].map(|number| self.load(number));
            let odd = word >> 10 & 1 != 0;
            let [low, high] = match word >> 11 & 3 {
                // ZIP
                0b00 => sources.map(|source| {
                    let half = self.shr(source, if odd { 8 } else { 0 });
                    let half = self.and(half, 0xff);
                    self.spread(half, chunk)
                }),
                // UZP
                0b01 => sources.map(|source| {
                    let source = self.shr(source, if odd { distance } else { 0 });
                    self.gather(source, chunk)
                }),
                // TRN
                0b10 => sources.map(|source| {
                    let source = self.shr(source, if odd { distance } else { 0 });
                    self.and(source, even)
                }),
                _ => return None,
            };
            let above = if word >> 11 & 3 == 0b01 { 8 } else { distance };
            let high = self.shl(high, above);
            self.or(low, high)
        } else {
            return None;
        };
        self.store(pd, result);
        Some(())
    }

    /// `SQINCB` to `UQDECD` of a general-purpose register.
    fn saturating_count(&mut self, word: u32) -> Option<()> {
        if word & 0xff20_f000 != 0x0420_f000 {
            return None;
        }
        let elements = VECTOR_BYTES >> (word >> 22 & 3);
        let multiplier = (word >> 16 & 15) as usize + 1;
        let count = sve_pattern_count(word >> 5 & 31, elements) * multiplier;
        let count = self.constant(count as i64);
        let (decrements, unsigned) = (word >> 11 & 1 != 0, word >> 10 & 1 != 0);
        self.saturate(word & 31, count, word >> 20 & 1 != 0, decrements, unsigned);
        Some(())
    }

    /// Add `count`, which is not negative, to the register `number`, or
    /// subtract it. The result saturates to 64 bits if `wide`, otherwise to 32
    /// bits. Leaves NZCV alone.
    fn saturate(&mut self, number: u32, count: VReg, wide: bool, decrements: bool, unsigned: bool) {
        let Some(register) = general(number) else {
            return;
        };
        let sum = |this: &mut Self, value: VReg| {
            if decrements {
                this.sub(value, count)
            } else {
                this.add(value, count)
            }
        };
        let result = match (wide, unsigned) {
            (true, true) => {
                // The carry or borrow out of bit 63.
                let result = sum(self, register);
                let inverted = self.xor(if decrements { register } else { result }, -1);
                let kept = if decrements { result } else { inverted };
                let either = self.or(if decrements { inverted } else { register }, count);
                let through = self.and(either, kept);
                let both = self.and(if decrements { inverted } else { register }, count);
                let carry = self.or(through, both);
                let overflow = self.sar(carry, 63);
                if decrements {
                    let kept = self.xor(overflow, -1);
                    self.and(result, kept)
                } else {
                    self.or(result, overflow)
                }
            }
            (true, false) => {
                // Only a change of the sign in the direction of the count is an
                // overflow.
                let result = sum(self, register);
                let signs = if decrements {
                    let inverted = self.xor(result, -1);
                    self.and(register, inverted)
                } else {
                    let inverted = self.xor(register, -1);
                    self.and(result, inverted)
                };
                let overflow = self.sar(signs, 63);
                let limit = if decrements { i64::MIN } else { i64::MAX };
                self.replace(result, overflow, limit)
            }
            (false, true) => {
                let value = self.and(register, 0xffff_ffff);
                let result = sum(self, value);
                if decrements {
                    let overflow = self.sar(result, 63);
                    self.replace(result, overflow, 0)
                } else {
                    let limit = self.constant(0xffff_ffff);
                    let room = self.sub(limit, result);
                    let overflow = self.sar(room, 63);
                    self.replace(result, overflow, 0xffff_ffff)
                }
            }
            (false, false) => {
                let value = self.shl(register, 32);
                let value = self.sar(value, 32);
                let result = sum(self, value);
                let limit = if decrements { i32::MIN } else { i32::MAX };
                let limit = i64::from(limit);
                let bound = self.constant(limit);
                let room = if decrements {
                    self.sub(result, bound)
                } else {
                    self.sub(bound, result)
                };
                let overflow = self.sar(room, 63);
                self.replace(result, overflow, limit)
            }
        };
        self.copy(register, result);
    }

    /// `limit` where `mask` is all ones, and `value` where it is 0.
    fn replace(&mut self, value: VReg, mask: VReg, limit: i64) -> VReg {
        let difference = self.xor(value, limit);
        let change = self.and(difference, mask);
        self.xor(value, change)
    }

    /// Instructions that generate, combine, count or test predicates.
    fn predicate(&mut self, word: u32) -> Option<()> {
        let field = |shift: u32| word >> shift & 15;
        let size = word >> 22 & 3;
        let elements = self.vector_bytes >> size;
        let sets_flags = size & 1 != 0;
        let (pd, pn) = (field(0), field(5));
        match word {
            0x252c_9000 => {
                let all = self.every_element(0);
                self.store(FFR, VReg::Imm(all)); // SETFFR
                return Some(());
            }
            _ if word & 0xffff_fe1f == 0x2528_9000 => {
                let source = self.load(pn);
                self.store(FFR, source); // WRFFR
                return Some(());
            }
            _ if word & 0xffff_fff0 == 0x2519_f000 => {
                let source = self.load(FFR);
                self.store(pd, source); // RDFFR
                return Some(());
            }
            _ if word & 0xffbf_fe10 == 0x2518_f000 => {
                // RDFFR and RDFFRS, predicated.
                let governing = self.load(pn);
                let source = self.load(FFR);
                let result = self.and(source, governing);
                self.store(pd, result);
                if sets_flags {
                    self.test(governing, result);
                }
                return Some(());
            }
            _ if word & 0xffff_c21f == 0x2550_c000 => {
                // PTEST.
                let governing = self.load(field(10));
                let source = self.load(pn);
                self.test(governing, source);
                return Some(());
            }
            _ if word & 0xffff_fff0 == 0x2518_e400 => {
                self.store(pd, VReg::Imm(0)); // PFALSE
                return Some(());
            }
            _ if word & 0xff3e_fc10 == 0x2518_e000 => {
                // PTRUE and PTRUES.
                let count = sve_pattern_count(word >> 5 & 31, elements);
                let below = (1_i64 << (count << size)) - 1;
                let result = below & self.every_element(size);
                self.store(pd, VReg::Imm(result));
                if word >> 16 & 1 != 0 {
                    let flags = self.constant(if result == 0 { Z | C } else { N });
                    self.set_flags(flags);
                }
                return Some(());
            }
            _ => {}
        }
        if word & 0xff30_c000 == 0x2500_4000 {
            return self.logical(word);
        }
        if word & 0xff20_c210 == 0x2520_4000 {
            return self.select_predicate(word);
        }
        if word & 0xffbf_c210 == 0x2518_4000 {
            // BRKN and BRKNS.
            let governing = self.load(field(10));
            let source = self.load(pn);
            let source = self.and(source, governing);
            let last = self.has_last(governing, source);
            let kept = self.negate(last);
            let destination = self.load(pd);
            let result = self.and(destination, kept);
            self.store(pd, result);
            if sets_flags {
                self.test_all(0, result);
            }
            return Some(());
        }
        if word & 0xff3f_c200 == 0x2510_4000 {
            return self.break_at_first(word);
        }
        if word & 0xffb0_c200 == 0x2500_c000 {
            // BRKPA, BRKPB and their forms with flags.
            let governing = self.load(field(10));
            let source = self.load(pn);
            let source = self.and(source, governing);
            let last = self.has_last(governing, source);
            let kept = self.negate(last);
            let breaks = self.load(field(16));
            let partition = self.partition(governing, breaks, word >> 4 & 1 != 0);
            let result = self.and(partition, kept);
            self.store(pd, result);
            if sets_flags {
                self.test(governing, result);
            }
            return Some(());
        }
        if word & 0xffff_fe10 == 0x2558_c000 {
            // PFIRST.
            let governing = self.load(pn);
            let destination = self.load(pd);
            let first = self.lowest(governing);
            let result = self.or(destination, first);
            self.store(pd, result);
            self.test(governing, result);
            return Some(());
        }
        if word & 0xff3f_fe10 == 0x2519_c400 {
            return self.next(word);
        }
        if word & 0xffa0_fc0f == 0x25a0_2000 {
            return self.compare_and_terminate(word);
        }
        if word & 0xff20_e000 == 0x2520_0000 {
            return self.compare_while(word);
        }
        if word & 0xff20_fc00 == 0x2520_3000 {
            return self.while_no_conflict(word);
        }
        if word & 0xff3f_c200 == 0x2520_8000 {
            // CNTP.
            let Some(result) = general(word) else {
                self.kinds.push(OpKind::Nop);
                return Some(());
            };
            let governing = self.load(field(10));
            let source = self.load(pn);
            let active = self.and(source, governing);
            let active = self.and(active, element_bits(size));
            let count = self.count(active);
            self.copy(result, count);
            return Some(());
        }
        let is_wrapping = word & 0xff3e_fe00 == 0x252c_8800;
        let is_saturating = word & 0xff3c_fa00 == 0x2528_8800;
        if is_wrapping || is_saturating {
            let governing = self.load(pn);
            let active = self.and(governing, element_bits(size));
            let count = self.count(active);
            if is_saturating {
                let (decrements, unsigned) = (word >> 17 & 1 != 0, word >> 16 & 1 != 0);
                self.saturate(word & 31, count, word >> 10 & 1 != 0, decrements, unsigned);
            } else if let Some(register) = general(word) {
                let result = if word >> 16 & 1 != 0 {
                    self.sub(register, count)
                } else {
                    self.add(register, count)
                };
                self.copy(register, result);
            }
            return Some(());
        }
        None
    }

    /// `PSEL`: Pn if the element of Pm that `Wv` and an immediate number is active, or
    /// else no element.
    fn select_predicate(&mut self, word: u32) -> Option<()> {
        let field = |shift: u32| word >> shift & 15;
        // The lowest bit that is set gives the size of the elements. The bits above it
        // are the immediate.
        let selector = (word >> 22 & 3) << 3 | word >> 18 & 7;
        let size = selector.trailing_zeros();
        if size > 3 {
            return None;
        }
        let first = selector >> (size + 1);
        let elements = VECTOR_BYTES >> size;
        let register = self.general(12 + (word >> 16 & 3));
        let index = self.add(register, i64::from(first));
        let index = self.and(index, elements as i64 - 1);
        let position = self.shl(index, i64::from(size));
        let source = self.load(field(5));
        let element = self.shr(source, position);
        let active = self.and(element, 1);
        let mask = self.negate(active);
        let selected = self.load(field(10));
        let result = self.and(selected, mask);
        self.store(field(0), result);
        Some(())
    }

    /// `AND` to `NAND` and `SEL` of predicates, with a governing one.
    fn logical(&mut self, word: u32) -> Option<()> {
        let field = |shift: u32| word >> shift & 15;
        let governing = self.load(field(10));
        let [n, m] = [field(5), field(16)].map(|number| self.load(number));
        let operation = (word >> 23 & 1) << 2 | (word >> 9 & 1) << 1 | word >> 4 & 1;
        let mut sets_flags = word >> 22 & 1 != 0;
        let result = match operation {
            0b000 => self.and(n, m),
            0b001 => self.without(n, m),
            0b010 => self.xor(n, m),
            0b011 if !sets_flags => {
                // SEL takes the bits of M where the governing one is 0.
                sets_flags = false;
                let difference = self.xor(n, m);
                let change = self.and(difference, governing);
                let result = self.xor(m, change);
                self.store(field(0), result);
                return Some(());
            }
            0b100 => self.or(n, m),
            0b101 => {
                let inverted = self.xor(m, ALL);
                self.or(n, inverted)
            }
            0b110 => {
                let either = self.or(n, m);
                self.xor(either, ALL)
            }
            0b111 => {
                let both = self.and(n, m);
                self.xor(both, ALL)
            }
            _ => return None,
        };
        let result = self.and(result, governing);
        self.store(field(0), result);
        if sets_flags {
            self.test(governing, result);
        }
        Some(())
    }

    /// The bits of `governing` before the first one that is also in `breaks`,
    /// and that one too unless `before`.
    fn partition(&mut self, governing: VReg, breaks: VReg, before: bool) -> VReg {
        let breaks = self.and(breaks, governing);
        let first = self.lowest(breaks);
        // All ones if nothing breaks.
        let mut partition = self.sub(first, 1);
        if !before {
            partition = self.or(partition, first);
        }
        self.and(partition, governing)
    }

    /// `BRKA`, `BRKB` and their forms with flags.
    fn break_at_first(&mut self, word: u32) -> Option<()> {
        let field = |shift: u32| word >> shift & 15;
        let (sets_flags, merges) = (word >> 22 & 1 != 0, word >> 4 & 1 != 0);
        if sets_flags && merges {
            return None;
        }
        let governing = self.load(field(10));
        let source = self.load(field(5));
        let mut result = self.partition(governing, source, word >> 23 & 1 != 0);
        if merges {
            let destination = self.load(field(0));
            let kept = self.without(destination, governing);
            result = self.or(result, kept);
        }
        self.store(field(0), result);
        if sets_flags {
            self.test(governing, result);
        }
        Some(())
    }

    /// `PNEXT`: the first active element after the last one of the destination.
    fn next(&mut self, word: u32) -> Option<()> {
        let field = |shift: u32| word >> shift & 15;
        let bits = element_bits(word >> 22 & 3);
        let governing = self.load(field(5));
        let governing = self.and(governing, bits);
        let current = self.load(field(0));
        let current = self.and(current, bits);
        // The number of bits up to the last element, or 0.
        let zeros = (self.temporary)();
        self.kinds.push(OpKind::Clz {
            dst: zeros,
            src: current,
            width: OpWidth::W64,
        });
        let width = self.constant(64);
        let length = self.sub(width, zeros);
        let one = self.constant(1);
        let limit = self.shl(one, length);
        let after = self.negate(limit);
        let candidates = self.and(governing, after);
        let result = self.lowest(candidates);
        self.store(field(0), result);
        self.test(governing, result);
        Some(())
    }

    /// `CTERMEQ` and `CTERMNE`, which keep Z and C.
    fn compare_and_terminate(&mut self, word: u32) -> Option<()> {
        let [n, m] = [word >> 5, word >> 16].map(|number| self.general(number));
        let mut difference = self.xor(n, m);
        if word >> 22 & 1 == 0 {
            difference = self.and(difference, 0xffff_ffff);
        }
        // Bit 63 of the difference or of its negative is set unless it is 0.
        let negative = self.negate(difference);
        let either = self.or(difference, negative);
        let mut terminates = self.shr(either, 63);
        if word >> 4 & 1 == 0 {
            terminates = self.xor(terminates, 1);
        }
        let flags = (self.temporary)();
        self.kinds.push(OpKind::Mov {
            dst: flags,
            src: SrcOperand::Reg(VReg::Arch(ArchReg::Arm(ArmReg::Nzcv))),
            width: OpWidth::W32,
        });
        let kept = self.and(flags, Z | C);
        let carry = self.shr(kept, 29);
        let continues = self.or(terminates, carry);
        let continues = self.and(continues, 1);
        let overflow = self.xor(continues, 1);
        let overflow = self.shl(overflow, i64::from(V.trailing_zeros()));
        let negative = self.shl(terminates, i64::from(N.trailing_zeros()));
        let flags = self.or(kept, negative);
        let flags = self.or(flags, overflow);
        self.set_flags(flags);
        Some(())
    }

    /// `WHILELT` to `WHILEHI`: as many elements as steps by one in the direction
    /// of the second operand fulfill the condition.
    fn compare_while(&mut self, word: u32) -> Option<()> {
        let size = word >> 22 & 3;
        let elements = (self.vector_bytes >> size) as i64;
        let (wide, unsigned) = (word >> 12 & 1 != 0, word >> 11 & 1 != 0);
        let ascends = word >> 10 & 1 != 0;
        let inclusive = (word >> 4 & 1 != 0) == ascends;
        let [first, limit] = [word >> 5, word >> 16].map(|number| {
            let register = self.general(number);
            match (wide, unsigned) {
                (true, _) => register,
                (false, true) => self.and(register, 0xffff_ffff),
                (false, false) => {
                    let high = self.shl(register, 32);
                    self.sar(high, 32)
                }
            }
        });
        let [low, high] = if ascends {
            [first, limit]
        } else {
            [limit, first]
        };
        let distance = self.sub(high, low);
        // An inclusive condition holds for one element more than the distance.
        let last = elements - i64::from(inclusive);
        let last = VReg::Imm(last);
        let count = self.choose([distance, last], Condition::Ugt, last, distance);
        let count = if inclusive { self.add(count, 1) } else { count };
        let fails = match (unsigned, inclusive) {
            (true, true) => Condition::Ugt,
            (true, false) => Condition::Uge,
            (false, true) => Condition::Sgt,
            (false, false) => Condition::Sge,
        };
        let mut count = self.choose([low, high], fails, VReg::Imm(0), count);
        if inclusive {
            // The condition always holds for the last value of the direction.
            let extreme = match (ascends, unsigned, wide) {
                (true, true, true) => -1,
                (true, true, false) => 0xffff_ffff,
                (true, false, true) => i64::MAX,
                (true, false, false) => i32::MAX.into(),
                (false, true, _) => 0,
                (false, false, true) => i64::MIN,
                (false, false, false) => i32::MIN.into(),
            };
            let extreme = self.constant(extreme);
            let all = VReg::Imm(elements);
            count = self.choose([limit, extreme], Condition::Eq, all, count);
        }
        let result = self.elements(count, size, !ascends);
        self.store(word & 15, result);
        self.test_all(size, result);
        Some(())
    }

    /// `WHILERW` and `WHILEWR`: as many elements as the pointers are apart.
    fn while_no_conflict(&mut self, word: u32) -> Option<()> {
        let size = word >> 22 & 3;
        let elements = (VECTOR_BYTES >> size) as i64;
        let [read, write] = [word >> 5, word >> 16].map(|number| self.general(number));
        let mut distance = self.sub(write, read);
        if word >> 4 & 1 != 0 {
            let reversed = self.sub(read, write);
            distance = self.choose([read, write], Condition::Ugt, reversed, distance);
        } else {
            // Nothing after the write can depend on a read before it.
            distance = self.choose([read, write], Condition::Uge, VReg::Imm(0), distance);
        }
        let count = self.shr(distance, i64::from(size));
        // 0 and distances of a vector or more have no conflict.
        let previous = self.sub(count, 1);
        let last = VReg::Imm(elements - 1);
        let all = VReg::Imm(elements);
        let count = self.choose([previous, last], Condition::Uge, all, count);
        let result = self.elements(count, size, false);
        self.store(word & 15, result);
        self.test_all(size, result);
        Some(())
    }

    /// Prefetches, which have no effect, and `LDR` and `STR` of a predicate.
    fn access(&mut self, word: u32) -> Option<()> {
        if is_prefetch(word) {
            self.kinds.push(OpKind::Nop);
            return Some(());
        }
        let stores = match word & 0xffc0_e010 {
            0x8580_0000 => false,
            0xe580_0000 => true,
            _ => return None,
        };
        let base = general(word >> 5).unwrap_or(VReg::Arch(ArchReg::Arm(ArmReg::Sp)));
        let lengths = i64::from(((word >> 16 & 0x3f) << 3 | word >> 10 & 7) as i32) << 55 >> 55;
        let addr = Address::BaseOffset {
            base,
            offset: (self.vector_bytes / 8) as i64 * lengths,
            disp_size: DispSize::Auto,
        };
        let width = if self.vector_bytes == VECTOR_BYTES {
            MemWidth::B2
        } else {
            MemWidth::B4
        };
        if stores {
            let src = self.load(word & 15);
            self.kinds.push(OpKind::Store { src, addr, width });
        } else {
            let dst = (self.temporary)();
            self.kinds.push(OpKind::Load {
                dst,
                addr,
                width,
                sign: SignExtend::Zero,
            });
            self.store(word & 15, dst);
        }
        Some(())
    }
}

/// Whether `word`, an allocated SVE instruction, is a prefetch.
fn is_prefetch(word: u32) -> bool {
    if word >> 4 & 1 != 0 {
        return false;
    }
    let operation = word >> 13 & 7;
    let form = word >> 21 & 15;
    match word >> 25 {
        // A vector of 32-bit offsets, a scalar offset or a vector of addresses,
        // and an immediate.
        0b100_0010 => {
            // X31 is no scalar offset.
            let reserved = operation == 0b110 && word >> 16 & 31 == 31;
            form & 0b1101 == 0b0001 && operation >> 2 == 0
                || form & 0b0011 == 0 && operation >> 1 == 0b11 && !reserved
                || form & 0b1110 == 0b1110 && operation >> 2 == 0
        }
        0b110_0010 => {
            form & 0b1101 == 0b0001 && operation >> 2 == 0
                || form == 0b0011 && operation >> 2 == 1
                || form & 0b0011 == 0 && operation == 0b111
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax_smir::ir::types::VirtualId;

    fn operations(word: u32) -> Option<Vec<OpKind>> {
        let mut next = 0;
        predicate_operations(word, ArmFeatures::armv9_2_base(), || {
            next += 1;
            VReg::Virtual(VirtualId(next))
        })
    }

    #[test]
    fn constant_predicates_are_stored_as_immediates() {
        let stored = |word| match operations(word).unwrap()[..] {
            [
                OpKind::ArmRuntime(ArmRuntimeOp::Store {
                    src: VReg::Imm(value),
                    field,
                }),
            ] => (field, value),
            ref other => panic!("{word:#010x}: {other:?}"),
        };
        for (word, number, value) in [
            (0x2518_e3e0, 0, 0xffff),   // ptrue p0.b
            (0x2598_e3e3, 3, 0x1111),   // ptrue p3.s
            (0x25d8_e021, 1, 0x0001),   // ptrue p1.d, vl1
            (0x2558_e0c2, 2, 0x0555),   // ptrue p2.h, vl6
            (0x2598_e102, 2, 0x0000),   // ptrue p2.s, vl8
            (0x2518_e405, 5, 0x0000),   // pfalse p5.b
            (0x252c_9000, FFR, 0xffff), // setffr
        ] {
            assert_eq!(stored(word), (predicate_field(number), value), "{word:#x}");
        }
    }

    #[test]
    fn a_few_instructions_know_wide_vectors() {
        let stored = |word| {
            let kinds = wide_predicate_operations(word, || VReg::virt(0));
            match kinds.as_deref() {
                Some(
                    [
                        OpKind::ArmRuntime(ArmRuntimeOp::Store {
                            src: VReg::Imm(value),
                            ..
                        }),
                    ],
                ) => *value,
                other => panic!("{word:#010x}: {other:?}"),
            }
        };
        for (word, value) in [
            (0x2518_e3e0, 0xffff_ffff), // ptrue p0.b
            (0x25d8_e3e3, 0x0101_0101), // ptrue p3.d
            (0x2598_e102, 0x1111_1111), // ptrue p2.s, vl8
            (0x2558_e122, 0x5555_5555), // ptrue p2.h, vl16
            (0x2518_e405, 0),           // pfalse p5.b
            (0x252c_9000, 0xffff_ffff), // setffr
        ] {
            assert_eq!(stored(word), value, "{word:#010x}");
        }
        for word in [
            0x2519_e3e0, // ptrues p0.b
            0x2518_f000, // rdffr p0.b, p0/z
            0x25a2_1070, // whilege p0.s, w3, w2
            0x0530_4000, // punpklo p0.h, p0.b
        ] {
            assert!(wide_predicate_operations(word, || VReg::virt(0)).is_none());
        }
    }

    #[test]
    fn prefetches_have_no_operation() {
        for word in [
            0x85c0_0000, // prfb pldl1keep, p0, [x0]
            0x8420_0000, // prfb pldl1keep, p0, [x0, z0.s, uxtw]
            0xc460_8000, // prfb pldl1keep, p0, [x0, z0.d]
            0x8400_c000, // prfb pldl1keep, p0, [x0, x0]
            0x8400_e000, // prfb pldl1keep, p0, [z0.s]
            0xc400_e000, // prfb pldl1keep, p0, [z0.d]
        ] {
            assert!(
                matches!(operations(word).as_deref(), Some([OpKind::Nop])),
                "{word:#010x}"
            );
        }
        // ld1b {z0.s}, p0/z, [x0, z0.s, uxtw]; ld1rb {z0.b}, p0/z, [x0]
        for word in [0x8400_4000, 0x8440_8000] {
            assert!(operations(word).is_none(), "{word:#010x}");
        }
    }

    #[test]
    fn instructions_with_vectors_are_not_represented() {
        for word in [
            0x2400_8000, // cmpge p0.b, p0/z, z0.b, z0.b
            0x0480_0041, // add z1.s, p0/m, z1.s, z2.s
            0x25ac_8000, // incp z0.s, p0
            0x04b0_c000, // incw z0.s, all with an element count
        ] {
            assert!(operations(word).is_none(), "{word:#010x}");
        }
    }
}
