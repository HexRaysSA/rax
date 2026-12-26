//! Floating-point instructions on ordinary numbers.
//!
//! Most instructions operate on normal numbers and zeros, round to nearest and
//! leave MXCSR as it is. [`execute`] performs them with the arithmetic of the
//! host. In every other case it changes nothing and returns `None`, and the
//! caller continues with [`lifted`](super::lifted) or
//! [`fp_arithmetic`](super::fp_arithmetic), which follow all rules. This includes
//! other rounding modes, static rounding, exception flags that are not yet set,
//! unmasked exceptions, and memory operands that fault or belong to a device.

use std::cmp::Ordering;

use rax_contracts::VcpuExit;
use rax_core::error::Result;
use rax_model_x86_64::simd::ordinary::{
    self, Arithmetic, Element, Format, Half, Integer, Narrowing, Real, Rounding, Vector,
    first_elements, from_elements,
};

use super::avx512::evex_rm_gpr;
use super::avx512::operands::{evex_scaled_disp8_addr, evex_three_op, get_zmm, set_zmm};
#[cfg(test)]
use super::lifted;
use crate::cpu::{EvexPrefix, InsnContext, X86_64Vcpu};
use crate::flags;
use operation::{Integers, Kind, Operation, Order, Precision};

mod operation;
#[cfg(test)]
pub(crate) mod tests;

/// The precision exception in the flags of MXCSR and in its masks.
const PRECISION: u32 = 1 << 5 | 1 << 12;
/// The rounding control of MXCSR.
const ROUNDING: u32 = 3 << 13;

/// Bit of the immediate operand of ROUNDPS that selects the rounding control of
/// MXCSR, and the bit that suppresses the precision exception.
const ROUND_BY_MXCSR: u8 = 1 << 2;
const ROUND_WITHOUT_PRECISION: u8 = 1 << 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Encoding {
    Legacy,
    Vex,
    Evex,
}

/// Fields in front of the ModR/M byte.
#[derive(Clone, Copy)]
pub(crate) struct Fields {
    pub(crate) encoding: Encoding,
    /// 1 for 0F, 2 for 0F38 and 3 for 0F3A.
    pub(crate) map: u8,
    /// Mandatory prefix as in VEX.pp.
    pub(crate) prefix: u8,
    pub(crate) opcode: u8,
    pub(crate) wide: bool,
    /// Bytes of a vector.
    pub(crate) length: usize,
    /// The register in `vvvv`. A legacy encoding does not have it.
    pub(crate) vvvv: u8,
}

impl Fields {
    pub(crate) fn legacy(ctx: &InsnContext, map: u8, opcode: u8) -> Self {
        Self {
            encoding: Encoding::Legacy,
            map,
            prefix: match ctx.rep_prefix {
                Some(0xF3) => 2,
                Some(_) => 3,
                None => u8::from(ctx.operand_size_override),
            },
            opcode,
            wide: ctx.rex_w(),
            length: 16,
            vvvv: 0,
        }
    }

    pub(crate) fn evex(prefix: &EvexPrefix, map: u8, opcode: u8) -> Self {
        let (_, vvvv, _) = evex_three_op(prefix, 0, 0);
        Self {
            encoding: Encoding::Evex,
            map,
            prefix: prefix.pp,
            opcode,
            wide: prefix.w,
            length: 16 << prefix.ll.min(2),
            vvvv,
        }
    }
}

/// An instruction whose operands are known.
struct Instruction<'a> {
    encoding: Encoding,
    operation: Operation,
    lanes: usize,
    /// Lanes that the opmask selects, and all lanes of the instruction.
    active: u32,
    all_lanes: u32,
    zeroing: bool,
    /// Register in ModRM.reg. It is the destination unless the instruction
    /// writes status flags.
    register: u8,
    /// Register of the first source operand.
    first: u8,
    /// The last source operand. It is borrowed because a copy would load parts
    /// that were stored just before, which a host cannot forward.
    second: &'a Vector,
    /// The immediate operand, or zero.
    immediate: u8,
    /// Whether the result has to be exact, because an inexact one would change
    /// MXCSR or raise an exception.
    exact: bool,
}

/// Run `operation` and leave the exception flags of the host as they were. They
/// belong to the host program, and guest arithmetic sets them, also for a result
/// that is not ordinary.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn keep_host_flags<T>(operation: impl FnOnce() -> T) -> T {
    let read = || {
        let mut control = 0_u32;
        // SAFETY: STMXCSR stores four bytes to the variable and needs only SSE,
        // which every x86-64 host has.
        unsafe {
            std::arch::asm!("stmxcsr [{}]", in(reg) &mut control,
                            options(nostack, preserves_flags));
        }
        control
    };
    let before = read();
    let result = operation();
    if read() != before {
        // SAFETY: the value comes from MXCSR, so no reserved bit is set, and it
        // has the rounding and the masks that the host program uses.
        unsafe {
            std::arch::asm!("ldmxcsr [{}]", in(reg) &before,
                            options(nostack, preserves_flags, readonly));
        }
    }
    result
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn keep_host_flags<T>(operation: impl FnOnce() -> T) -> T {
    operation()
}

/// Execute the instruction whose ModR/M byte is next. Returns `None` without any
/// effect if the instruction or its operands are not ordinary.
#[inline]
pub(crate) fn execute(
    cpu: &mut X86_64Vcpu,
    ctx: &mut InsnContext,
    fields: Fields,
) -> Option<Result<Option<VcpuExit>>> {
    #[cfg(test)]
    if lifted::operations_only() || lifted::handlers_only() {
        return None;
    }
    let start = ctx.cursor;
    let mut second = [0; 8];
    let is_complete = Instruction::decode(cpu, ctx, fields, &mut second)
        .and_then(|instruction| keep_host_flags(|| instruction.perform(cpu)))
        .is_some();
    if !is_complete {
        ctx.cursor = start;
        return None;
    }
    #[cfg(test)]
    tests::count_execution();
    cpu.regs.rip = cpu.regs.rip.wrapping_add(ctx.cursor as u64);
    Some(Ok(None))
}

impl<'a> Instruction<'a> {
    /// Decode and read the operands, the last one into `second`.
    #[inline(always)]
    fn decode(
        cpu: &mut X86_64Vcpu,
        ctx: &mut InsnContext,
        fields: Fields,
        second: &'a mut Vector,
    ) -> Option<Self> {
        let Fields {
            encoding,
            map,
            prefix,
            opcode,
            wide,
            length,
            vvvv,
        } = fields;
        let operation = operation::decode(encoding, map, prefix, opcode, wide)?;
        if cpu.mxcsr & ROUNDING != 0 && operation.rounds_by_mxcsr() {
            return None;
        }
        let is_double = operation.precision == Precision::Double;
        if operation.kind == Kind::DotProduct && is_double && length != 16 {
            // VDPPD has no 256-bit form.
            return None;
        }

        let modrm_start = ctx.cursor;
        let (register, rm, is_memory, address, _) = cpu.decode_modrm(ctx).ok()?;
        let immediate = if operation.has_immediate() {
            ctx.consume_u8().ok()?
        } else {
            0
        };
        let evex = ctx.evex.filter(|_| encoding == Encoding::Evex);
        let is_broadcast = evex.is_some_and(|prefix| prefix.broadcast);
        if is_broadcast && !is_memory {
            // Static rounding, or suppression of all exceptions.
            return None;
        }
        let (register, _, rm_vector) = match &evex {
            Some(prefix) => evex_three_op(prefix, register, rm),
            None => (register, 0, rm),
        };

        let source_bytes = operation.source_bytes();
        let lanes = if operation.scalar {
            1
        } else {
            length / source_bytes.max(operation.destination_bytes())
        };
        *second = if is_memory && is_broadcast {
            let address = evex_scaled_disp8_addr(ctx, modrm_start, address, source_bytes);
            splat(load(cpu, address, source_bytes)?, source_bytes)
        } else if is_memory {
            let bytes = lanes * source_bytes;
            let address = if evex.is_some() {
                evex_scaled_disp8_addr(ctx, modrm_start, address, bytes)
            } else {
                address
            };
            load(cpu, address, bytes)?
        } else if operation.has_general_source() {
            let rm = evex.map_or(rm, |prefix| evex_rm_gpr(&prefix, rm));
            [cpu.get_reg(rm, source_bytes as u8), 0, 0, 0, 0, 0, 0, 0]
        } else {
            get_zmm(cpu, rm_vector)
        };

        let all_lanes = u32::MAX >> (32 - lanes);
        let active = match evex {
            Some(prefix) if prefix.aaa != 0 => {
                cpu.regs.k[usize::from(prefix.aaa)] as u32 & all_lanes
            }
            _ => all_lanes,
        };
        Some(Self {
            encoding,
            operation,
            lanes,
            active,
            all_lanes,
            zeroing: evex.is_some_and(|prefix| prefix.z),
            register,
            first: if encoding == Encoding::Legacy {
                register
            } else {
                vvvv
            },
            second,
            immediate,
            exact: cpu.mxcsr & PRECISION != PRECISION,
        })
    }

    /// Compute the result and write it. Nothing is written if an operand or the
    /// result is not ordinary.
    ///
    /// A constant number of lanes lets the compiler unroll the loops over them.
    /// The time of a scalar or 128-bit instruction depends on that.
    fn perform(&self, cpu: &mut X86_64Vcpu) -> Option<()> {
        use Precision::{Double, Half as Binary16, Single};

        match (self.operation.precision, self.lanes) {
            (Binary16, 1) => self.perform_with::<Half, 1>(cpu),
            (Binary16, 8) => self.perform_with::<Half, 8>(cpu),
            (Binary16, 16) => self.perform_with::<Half, 16>(cpu),
            (Binary16, 32) => self.perform_with::<Half, 32>(cpu),
            (Single, 1) => self.perform_with::<f32, 1>(cpu),
            (Single, 2) => self.perform_with::<f32, 2>(cpu),
            (Single, 4) => self.perform_with::<f32, 4>(cpu),
            (Single, 8) => self.perform_with::<f32, 8>(cpu),
            (Single, 16) => self.perform_with::<f32, 16>(cpu),
            (Double, 1) => self.perform_with::<f64, 1>(cpu),
            (Double, 2) => self.perform_with::<f64, 2>(cpu),
            (Double, 4) => self.perform_with::<f64, 4>(cpu),
            (Double, 8) => self.perform_with::<f64, 8>(cpu),
            _ => None,
        }
    }

    fn perform_with<F: Format, const LANES: usize>(&self, cpu: &mut X86_64Vcpu) -> Option<()>
    where
        i32: Integer<F::Number>,
        i64: Integer<F::Number>,
        u32: Integer<F::Number>,
        u64: Integer<F::Number>,
    {
        let result = match self.operation.kind {
            Kind::Arithmetic(arithmetic) => {
                let first = self.operand::<F, LANES>(&get_zmm(cpu, self.first));
                let second = self.operand::<F, LANES>(self.second);
                let output = self.arithmetic(arithmetic, &first, &second)?;
                F::store(&output, self.narrowing())?
            }
            Kind::Horizontal { subtract } => {
                let first = self.operand::<F, LANES>(&get_zmm(cpu, self.first));
                let second = self.operand::<F, LANES>(self.second);
                let (lower, upper) = adjacent(&first, &second);
                let arithmetic = if subtract {
                    Arithmetic::Subtract
                } else {
                    Arithmetic::Add
                };
                let output = self.arithmetic(arithmetic, &lower, &upper)?;
                F::store(&output, self.narrowing())?
            }
            Kind::AddSubtract => {
                let first = self.operand::<F, LANES>(&get_zmm(cpu, self.first));
                let mut second = self.operand::<F, LANES>(self.second);
                negate(&mut second, [true, false]);
                let output = self.arithmetic(Arithmetic::Add, &first, &second)?;
                F::store(&output, self.narrowing())?
            }
            Kind::MultiplyAdd {
                order,
                negate_product,
                negate_addend,
            } => self.multiply_add::<F, LANES>(cpu, order, negate_product, negate_addend)?,
            Kind::Compare => {
                let first = self.operand::<F, LANES>(&get_zmm(cpu, self.first));
                let second = self.operand::<F, LANES>(self.second);
                let predicate = match self.encoding {
                    Encoding::Legacy => self.immediate & 7,
                    Encoding::Vex => self.immediate & 0x1F,
                    // The upper bits are reserved.
                    Encoding::Evex if self.immediate & 0xE0 != 0 => return None,
                    Encoding::Evex => self.immediate,
                };
                let holds = ordinary::compare(&first, &second, predicate)?;
                if self.encoding == Encoding::Evex {
                    cpu.regs.k[usize::from(self.register & 7)] = u64::from(holds & self.active);
                    return Some(());
                }
                self.lane_masks(holds)
            }
            Kind::CompareFlags => {
                let [first] = F::load(&get_zmm(cpu, self.register));
                let [second] = F::load(self.second);
                write_flags(cpu, ordinary::relation(first, second)?);
                return Some(());
            }
            Kind::Round => self.round::<F, LANES>(cpu.mxcsr)?,
            Kind::DotProduct => {
                let first = self.operand::<F, LANES>(&get_zmm(cpu, self.first));
                let second = self.operand::<F, LANES>(self.second);
                F::store(&self.dot_product(&first, &second)?, self.narrowing())?
            }
            Kind::Widen => {
                let source = self.operand::<f32, LANES>(self.second);
                let mut output = [0f64; LANES];
                ordinary::widen(&source, &mut output).then(|| from_elements(&output))?
            }
            Kind::Narrow => {
                let source = self.operand::<f64, LANES>(self.second);
                let mut output = [0f32; LANES];
                ordinary::narrow(&source, self.exact, &mut output)
                    .then(|| from_elements(&output))?
            }
            Kind::FromIntegers(integers) => match (integers.signed, integers.wide) {
                (true, false) => self.from_integers::<F, i32, LANES>()?,
                (true, true) => self.from_integers::<F, i64, LANES>()?,
                (false, false) => self.from_integers::<F, u32, LANES>()?,
                (false, true) => self.from_integers::<F, u64, LANES>()?,
            },
            Kind::ToIntegers { integers, truncate } => {
                let result = match (integers.signed, integers.wide) {
                    (true, false) => self.to_integers::<F, i32, LANES>(truncate)?,
                    (true, true) => self.to_integers::<F, i64, LANES>(truncate)?,
                    (false, false) => self.to_integers::<F, u32, LANES>(truncate)?,
                    (false, true) => self.to_integers::<F, u64, LANES>(truncate)?,
                };
                if integers.general {
                    let size = if integers.wide { 8 } else { 4 };
                    cpu.set_reg(self.register, result[0], size);
                    return Some(());
                }
                result
            }
        };
        self.write(cpu, result);
        Some(())
    }

    /// The numbers of an operand for all active lanes.
    #[inline(always)]
    fn operand<F: Format, const LANES: usize>(&self, vector: &Vector) -> [F::Number; LANES] {
        self.fill_inactive(F::load(vector))
    }

    /// Put 1 into the lanes that the opmask leaves out, so that these do not
    /// decide whether an operand is ordinary.
    #[inline(always)]
    fn fill_inactive<T: Element, const LANES: usize>(&self, mut lanes: [T; LANES]) -> [T; LANES] {
        if self.active != self.all_lanes {
            for (lane, element) in lanes.iter_mut().enumerate() {
                if self.active & 1 << lane == 0 {
                    *element = T::ONE;
                }
            }
        }
        lanes
    }

    #[inline(always)]
    fn arithmetic<T: Real, const LANES: usize>(
        &self,
        operation: Arithmetic,
        first: &[T; LANES],
        second: &[T; LANES],
    ) -> Option<[T; LANES]> {
        let mut output = [T::ZERO; LANES];
        ordinary::arithmetic(operation, first, second, self.exact, &mut output).then_some(output)
    }

    fn multiply_add<F: Format, const LANES: usize>(
        &self,
        cpu: &X86_64Vcpu,
        order: Order,
        negate_product: bool,
        negate_addend: [bool; 2],
    ) -> Option<Vector> {
        let destination = self.operand::<F, LANES>(&get_zmm(cpu, self.register));
        let first = self.operand::<F, LANES>(&get_zmm(cpu, self.first));
        let second = self.operand::<F, LANES>(self.second);
        let (mut multiplicand, multiplier, mut addend) = match order {
            Order::Order132 => (destination, second, first),
            Order::Order213 => (first, destination, second),
            Order::Order231 => (first, second, destination),
        };
        negate(&mut multiplicand, [negate_product; 2]);
        negate(&mut addend, negate_addend);
        let mut output = [F::Number::ZERO; LANES];
        let mut evaluate = |exact, narrowing| {
            ordinary::multiply_add(&multiplicand, &multiplier, &addend, exact, &mut output)
                .then(|| F::store(&output, narrowing))?
        };
        if self.exact {
            return evaluate(true, Narrowing::Exact);
        }
        // Only an exact result may be in the middle between two elements.
        evaluate(false, Narrowing::Unambiguous).or_else(|| evaluate(true, Narrowing::Nearest))
    }

    /// Rounding of a result that is correct in the number format of the host.
    fn narrowing(&self) -> Narrowing {
        if self.exact {
            Narrowing::Exact
        } else {
            Narrowing::Nearest
        }
    }

    fn from_integers<F: Format, I: Integer<F::Number>, const LANES: usize>(
        &self,
    ) -> Option<Vector> {
        let source = self.fill_inactive(first_elements::<I, LANES>(self.second));
        let mut output = [F::Number::ZERO; LANES];
        ordinary::from_integers(&source, self.exact, &mut output)
            .then(|| F::store(&output, self.narrowing()))?
    }

    fn to_integers<F: Format, I: Integer<F::Number>, const LANES: usize>(
        &self,
        truncate: bool,
    ) -> Option<Vector> {
        let source = self.operand::<F, LANES>(self.second);
        let mut output = [I::ONE; LANES];
        ordinary::to_integers(&source, truncate, self.exact, &mut output)
            .then(|| from_elements(&output))
    }

    fn round<F: Format, const LANES: usize>(&self, mxcsr: u32) -> Option<Vector> {
        if self.encoding == Encoding::Evex && self.immediate >> 4 != 0 {
            // VRNDSCALE keeps fraction bits.
            return None;
        }
        let control = if self.immediate & ROUND_BY_MXCSR != 0 {
            mxcsr >> 13
        } else {
            self.immediate.into()
        };
        let rounding = match control & 3 {
            0 => Rounding::Nearest,
            1 => Rounding::Down,
            2 => Rounding::Up,
            _ => Rounding::Truncate,
        };
        let exact = self.exact && self.immediate & ROUND_WITHOUT_PRECISION == 0;
        let source = self.operand::<F, LANES>(self.second);
        let mut output = [F::Number::ZERO; LANES];
        ordinary::round(&source, rounding, exact, &mut output)
            .then(|| F::store(&output, Narrowing::Exact))?
    }

    /// DPPS and DPPD. Each 128-bit half adds adjacent products until one sum
    /// remains, and rounds after every step (Intel SDM Vol. 2A, DPPS).
    fn dot_product<T: Real, const LANES: usize>(
        &self,
        first: &[T; LANES],
        second: &[T; LANES],
    ) -> Option<[T; LANES]> {
        let per_half = 16 / size_of::<T>();
        let zero = [T::ZERO; LANES];
        // Elements of every half without a bit in `selection` become zero.
        let select = |lanes: &mut [T; LANES], selection: u8| {
            for half in lanes.chunks_exact_mut(per_half) {
                for (position, element) in half.iter_mut().enumerate() {
                    if selection & 1 << position == 0 {
                        *element = T::ZERO;
                    }
                }
            }
        };
        let mut sums = self.arithmetic(Arithmetic::Multiply, first, second)?;
        select(&mut sums, self.immediate >> 4);
        for _ in 0..per_half.ilog2() {
            let (lower, upper) = adjacent(&sums, &zero);
            sums = self.arithmetic(Arithmetic::Add, &lower, &upper)?;
        }
        for half in sums.chunks_exact_mut(per_half) {
            half.fill(half[0]);
        }
        select(&mut sums, self.immediate);
        Some(sums)
    }

    /// Elements with all bits set in the lanes of `holds`.
    fn lane_masks(&self, holds: u32) -> Vector {
        if self.operation.precision == Precision::Double {
            std::array::from_fn(|lane| u64::from(holds >> lane & 1).wrapping_neg())
        } else {
            u32::pack(&std::array::from_fn(|lane| {
                (holds >> lane & 1).wrapping_neg()
            }))
        }
    }

    /// Write the vector register in ModRM.reg.
    fn write(&self, cpu: &mut X86_64Vcpu, mut result: Vector) {
        let bytes = self.operation.destination_bytes();
        if self.active != self.all_lanes {
            let kept = if self.zeroing {
                [0; 8]
            } else {
                get_zmm(cpu, self.register)
            };
            for lane in (0..self.lanes).filter(|lane| self.active & 1 << lane == 0) {
                copy_element(&mut result, &kept, lane, bytes);
            }
        }
        if self.operation.scalar {
            let upper = match self.operation.kind {
                Kind::MultiplyAdd { .. } => get_zmm(cpu, self.register),
                _ => get_zmm(cpu, self.first),
            };
            for lane in 1..8 / bytes {
                copy_element(&mut result, &upper, lane, bytes);
            }
            result[1] = upper[1];
        }
        if self.encoding == Encoding::Legacy {
            cpu.regs.xmm[usize::from(self.register)] = [result[0], result[1]];
        } else {
            set_zmm(cpu, self.register, result);
        }
    }
}

/// Read `length` bytes of plain RAM.
fn load(cpu: &mut X86_64Vcpu, address: u64, length: usize) -> Option<Vector> {
    let end = address.checked_add(length as u64)?;
    let wraps = !cpu.sregs.cs.l && end > 1 << 32;
    if wraps || !cpu.mmu.read_range_is_plain_ram(address, length, &cpu.sregs) {
        return None;
    }
    let mut vector = [0; 8];
    if length < 8 {
        vector[0] = cpu.read_mem(address, length as u8).ok()?;
        return Some(vector);
    }
    for (index, word) in vector[..length / 8].iter_mut().enumerate() {
        *word = cpu.read_mem(address + index as u64 * 8, 8).ok()?;
    }
    Some(vector)
}

/// Repeat the first element in all others.
fn splat(vector: Vector, element_bytes: usize) -> Vector {
    // One in every element of a word.
    let ones = match element_bytes {
        2 => 0x0001_0001_0001_0001,
        4 => 0x0000_0001_0000_0001,
        _ => 1,
    };
    [vector[0] * ones; 8]
}

/// Copy the element in one lane.
fn copy_element(target: &mut Vector, source: &Vector, lane: usize, bytes: usize) {
    let offset = lane * bytes;
    let mask = u64::MAX >> (64 - bytes * 8) << (offset % 8 * 8);
    let word = &mut target[offset / 8];
    *word = *word & !mask | source[offset / 8] & mask;
}

/// Negate the even elements, the odd elements, or both.
#[inline(always)]
fn negate<T: Real, const LANES: usize>(lanes: &mut [T; LANES], [even, odd]: [bool; 2]) {
    if !even && !odd {
        return;
    }
    for (lane, element) in lanes.iter_mut().enumerate() {
        if [even, odd][lane & 1] {
            *element = -*element;
        }
    }
}

/// The left and the right operands of a horizontal operation. Every 128-bit
/// half of its result has the pairs of `first` in front of the pairs of
/// `second`.
#[inline(always)]
fn adjacent<T: Real, const LANES: usize>(
    first: &[T; LANES],
    second: &[T; LANES],
) -> ([T; LANES], [T; LANES]) {
    let per_half = 16 / size_of::<T>();
    let pairs = per_half / 2;
    let (mut left, mut right) = ([T::ZERO; LANES], [T::ZERO; LANES]);
    let halves = left
        .chunks_exact_mut(per_half)
        .zip(right.chunks_exact_mut(per_half));
    let sources = first
        .chunks_exact(per_half)
        .zip(second.chunks_exact(per_half));
    for ((left, right), (first, second)) in halves.zip(sources) {
        for pair in 0..pairs {
            left[pair] = first[pair * 2];
            right[pair] = first[pair * 2 + 1];
            left[pairs + pair] = second[pair * 2];
            right[pairs + pair] = second[pair * 2 + 1];
        }
    }
    (left, right)
}

/// Set the status flags of COMISS and UCOMISS.
fn write_flags(cpu: &mut X86_64Vcpu, relation: Ordering) {
    use flags::bits::{AF, CF, OF, PF, SF, ZF};

    cpu.clear_lazy_flags();
    cpu.regs.rflags &= !(ZF | PF | CF | OF | AF | SF);
    cpu.regs.rflags |= match relation {
        Ordering::Less => CF,
        Ordering::Equal => ZF,
        Ordering::Greater => 0,
    };
}
