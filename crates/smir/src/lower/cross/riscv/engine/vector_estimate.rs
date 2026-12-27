//! Classes of floating-point numbers and the estimates of `vfrec7.v` and
//! `vfrsqrt7.v`. All three are integer operations on the encodings, so they
//! raise no host flag. Code out of line estimates numbers that are not normal
//! or whose estimate is not, with the flags of the instruction.

use std::ops::Range;

use rax_model_riscv::float::{REC7_TABLE, RSQRT7_TABLE};

use super::masm::{Cc, Farith, Lane, Masm, Shift, Simd};
use super::vector_plan::{Work, float_size};
use super::{Engine, frame};

/// Significand bits of an estimate, and the number of index bits.
const ESTIMATE_BITS: u32 = 7;

#[repr(C, align(16))]
struct Table([u8; 1 << ESTIMATE_BITS]);

static RECIPROCALS: Table = Table(REC7_TABLE);
static RECIPROCAL_ROOTS: Table = Table(RSQRT7_TABLE);

/// Encoding of an IEEE 754 binary format of `bits` bits.
#[derive(Clone, Copy)]
struct Format {
    bits: u32,
    /// Explicit bits of the significand.
    significand: u32,
}

impl Format {
    fn new(bits: u32) -> Self {
        let significand = match bits {
            16 => 10,
            32 => 23,
            _ => 52,
        };
        Self { bits, significand }
    }

    fn sign(self) -> u64 {
        1 << (self.bits - 1)
    }

    fn infinity(self) -> u64 {
        self.sign() - self.smallest_normal()
    }

    fn smallest_normal(self) -> u64 {
        1 << self.significand
    }

    /// Exponent bias, and the exponent field of 1.
    fn bias(self) -> u64 {
        (1 << (self.bits - self.significand - 2)) - 1
    }

    fn one(self) -> u64 {
        self.bias() << self.significand
    }

    /// Magnitudes of the normal numbers whose estimate is a normal number: the
    /// one of a reciprocal, or with `root` the one for the square root.
    fn normal_estimates(self, root: bool) -> Range<u64> {
        let end = if root {
            self.infinity()
        } else {
            (2 * self.bias() - 1) << self.significand
        };
        self.smallest_normal()..end
    }

    /// Magnitudes of the numbers other than zero whose estimate is finite.
    fn finite_estimates(self, root: bool) -> Range<u64> {
        let first = if root { 1 } else { self.smallest_normal() / 4 };
        first..self.infinity()
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    /// `out` = classes of the numbers in `a`: bit 0 for negative infinity to
    /// bit 7 for positive infinity in ascending order, bit 8 for a signaling and
    /// bit 9 for a quiet NaN. Changes `V1` to `V3`.
    pub(super) fn compute_classes(&mut self, bits: u32, out: Simd, a: Simd) {
        let format = Format::new(bits);
        let infinity = format.infinity();
        let quiet = infinity | format.smallest_normal() >> 1;
        // The bit number for a positive number is 4 plus the number of these
        // magnitudes that are smaller.
        let limits = [
            0,
            format.smallest_normal() - 1,
            infinity - 1,
            infinity,
            quiet - 1,
        ];
        self.m.lanes_shift_imm(Shift::Shl, bits, M::V1, a, 1);
        self.m.lanes_shift_imm(Shift::Shr, bits, M::V1, M::V1, 1);
        self.m.splat_constant(bits, M::V2, 4);
        for magnitude in limits {
            self.m.splat_constant(bits, M::V3, magnitude);
            self.m.lanes(Lane::CmpGtS, bits, M::V3, M::V1, M::V3);
            self.m.lanes(Lane::Sub, bits, M::V2, M::V2, M::V3);
        }
        // It is 7 minus that for a negative number. As integers these are
        // smaller than any NaN.
        self.m
            .splat_constant(bits, M::V3, (format.sign() | infinity) + 1);
        self.m.lanes(Lane::CmpGtS, bits, M::V3, M::V3, a);
        self.m
            .lanes_shift_imm(Shift::Shr, bits, M::V3, M::V3, bits - 3);
        self.m.lanes(Lane::Xor, 64, M::V2, M::V2, M::V3);
        self.m.splat_constant(bits, M::V3, 1);
        self.m.lanes_shift(Shift::Shl, bits, out, M::V3, M::V2);
    }

    /// Compute register `i` of a reciprocal estimate, or with `root` of the
    /// estimate for the square root, in `V3`. `masked` and the changed registers
    /// follow the rules of `compute_floats`.
    pub(super) fn compute_estimates(&mut self, work: &Work<'a>, root: bool, i: u32, masked: bool) {
        let bits = work.bits();
        let format = Format::new(bits);
        let mut a = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
        if masked {
            self.m.splat_constant(bits, M::V1, format.one());
            self.m.vselect(M::V0, M::V2, a, M::V1);
            a = M::V0;
        }
        let ready = self.m.new_label();
        let special = self.cold(move |e| {
            e.estimate_any_numbers(format, root, a);
            e.m.jump(ready);
            Ok(())
        });
        self.find_other_magnitudes(format, root, a, format.normal_estimates(root));
        self.m.narrow(bits / 2, M::V3, M::V3, M::V3);
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, special);
        self.estimate_normal_numbers(format, root, a);
        self.m.bind(ready);
        if masked {
            self.active_lanes(bits, M::V2, i);
        }
    }

    /// `V3` = all ones in the lanes of `a` whose magnitude is not in `range`. The
    /// magnitude of a negative number is above every range if `root` is set.
    /// Changes `V1`.
    fn find_other_magnitudes(&mut self, format: Format, root: bool, a: Simd, range: Range<u64>) {
        let bits = format.bits;
        let (mut value, mut first) = (a, range.start);
        let mut length = range.end - range.start;
        if !root {
            // The shift moves the sign out of the lane.
            self.m.lanes_shift_imm(Shift::Shl, bits, M::V3, a, 1);
            value = M::V3;
            first *= 2;
            length *= 2;
        }
        self.m.splat_constant(bits, M::V1, first);
        self.m.lanes(Lane::Sub, bits, M::V3, value, M::V1);
        self.m.splat_constant(bits, M::V1, length - 1);
        self.m.lanes(Lane::CmpGtU, bits, M::V3, M::V3, M::V1);
    }

    /// [`Self::estimate_normal_numbers`] for operands of any kind, with their
    /// flags. Changes `V0` to `V2`.
    ///
    /// Estimates follow the rules of a division for infinities, zeros and NaNs,
    /// and for a divisor so small that the quotient overflows in every rounding
    /// mode. The host divides by these. An estimate of another subnormal number
    /// or with a subnormal result differs from one of a normal number only in
    /// its exponent.
    fn estimate_any_numbers(&mut self, format: Format, root: bool, a: Simd) {
        let (bits, significand) = (format.bits, format.significand);
        let size = float_size(bits);
        // Calls do not use the slots of scratch registers.
        let slot = |register: Simd| frame::SIMD + i32::from(register) * 16;
        let (quotients, scale, selection) = (slot(M::V0), slot(M::V2), slot(M::V3));

        self.find_other_magnitudes(format, root, a, format.finite_estimates(root));
        self.m.fstore(M::V3, M::FRAME, selection, 16);
        self.m.splat_constant(bits, M::V2, format.one());
        self.m.vselect(M::V1, M::V3, a, M::V2);
        self.m.vselect(M::V0, M::V3, M::V2, a);
        if root {
            self.m.float_lanes_sqrt(size, M::V1, M::V1);
        }
        self.m.float_lanes(Farith::Div, size, M::V1, M::V2, M::V1);
        self.m.fstore(M::V1, M::FRAME, quotients, 16);

        // The estimate for `x * f` times `f`, or times the root of `f` for a
        // square root, is the one for `x`. Both products are exact.
        self.m.splat_constant(bits, M::V1, format.smallest_normal());
        if root {
            let half = u64::from(significand.div_ceil(2)) << significand;
            self.m.lanes(Lane::CmpGtU, bits, M::V3, M::V1, M::V0);
            self.m.splat_constant(bits, M::V1, half);
            self.m.lanes(Lane::And, 64, M::V3, M::V3, M::V1);
            self.m.lanes(Lane::Add, bits, M::V2, M::V2, M::V3);
            self.m.fstore(M::V2, M::FRAME, scale, 16);
            self.m.lanes(Lane::Add, bits, M::V2, M::V2, M::V3);
        } else {
            // A lane mask that is shifted by one place more than the
            // significand subtracts 2 from the exponent.
            self.m.lanes_shift_imm(Shift::Shl, bits, M::V3, M::V0, 1);
            self.m.lanes(Lane::Add, bits, M::V1, M::V1, M::V1);
            self.m.lanes(Lane::CmpGtU, bits, M::V1, M::V1, M::V3);
            self.m
                .lanes_shift_imm(Shift::Shl, bits, M::V1, M::V1, significand + 1);
            self.m.lanes(Lane::Sub, bits, M::V2, M::V2, M::V1);
            let largest = format.normal_estimates(root).end - 1;
            self.m.splat_constant(bits, M::V1, 2 * largest + 1);
            self.m.lanes(Lane::CmpGtU, bits, M::V3, M::V3, M::V1);
            self.m
                .lanes_shift_imm(Shift::Shl, bits, M::V3, M::V3, significand + 1);
            self.m.lanes(Lane::Add, bits, M::V2, M::V2, M::V3);
            self.m.fstore(M::V2, M::FRAME, scale, 16);
        }
        self.m.float_lanes(Farith::Mul, size, M::V0, M::V0, M::V2);
        self.estimate_normal_numbers(format, root, M::V0);
        self.m.fload(M::V2, M::FRAME, scale, 16);
        self.m.float_lanes(Farith::Mul, size, M::V3, M::V3, M::V2);

        self.m.fload(M::V1, M::FRAME, selection, 16);
        self.m.fload(M::V2, M::FRAME, quotients, 16);
        self.m.vselect(M::V3, M::V1, M::V2, M::V3);
        self.m.canonicalize_lanes(size, M::V3);
    }

    /// `V3` = estimates of the numbers in `a`, which are in
    /// [`Format::normal_estimates`]. Changes `V0` to `V2`, one of which can be
    /// `a`.
    fn estimate_normal_numbers(&mut self, format: Format, root: bool, a: Simd) {
        let (bits, significand) = (format.bits, format.significand);
        let bias = format.bias();
        // Sign and exponent of the result. The significand of the operand does
        // not influence them.
        self.m
            .lanes_shift_imm(Shift::Shr, bits, M::V3, a, significand);
        if root {
            self.m.splat_constant(bits, M::V1, 3 * bias - 1);
            self.m.lanes(Lane::Sub, bits, M::V3, M::V1, M::V3);
            self.m.lanes_shift_imm(Shift::Shr, bits, M::V3, M::V3, 1);
            self.m
                .lanes_shift_imm(Shift::Shl, bits, M::V3, M::V3, significand);
        } else {
            // Subtracting the sign bit changes the sign bit only.
            self.m
                .lanes_shift_imm(Shift::Shl, bits, M::V3, M::V3, significand);
            self.m
                .splat_constant(bits, M::V1, (2 * bias - 1) << significand);
            self.m.lanes(Lane::Sub, bits, M::V3, M::V1, M::V3);
        }
        self.m.fstore(M::V3, M::FRAME, frame::OUTGOING, 16);

        // The highest bits of the significand select an estimate, for a root
        // below the lowest bit of the exponent.
        let above = bits - significand - u32::from(root);
        self.m.lanes_shift_imm(Shift::Shl, bits, M::V0, a, above);
        self.m
            .lanes_shift_imm(Shift::Shr, bits, M::V0, M::V0, bits - ESTIMATE_BITS);
        let table = if root {
            &RECIPROCAL_ROOTS
        } else {
            &RECIPROCALS
        };
        self.look_up_estimates(table);
        // The bytes above the estimate in each lane are not used.
        self.m
            .lanes_shift_imm(Shift::Shl, bits, M::V3, M::V3, bits - 8);
        let place = significand - ESTIMATE_BITS;
        self.m
            .lanes_shift_imm(Shift::Shr, bits, M::V3, M::V3, bits - 8 - place);
        self.m.fload(M::V0, M::FRAME, frame::OUTGOING, 16);
        self.m.lanes(Lane::Or, 64, M::V3, M::V3, M::V0);
    }

    /// `V3` = the bytes of `table` whose numbers are in `V0`. Changes `V0`, `V1`
    /// and `V2`.
    fn look_up_estimates(&mut self, table: &'static Table) {
        self.m.splat_constant(8, M::V1, 16);
        self.m.imm(M::T1, table.0.as_ptr() as u64);
        self.m.fload(M::V3, M::T1, 0, 16);
        self.m.table_bytes(M::V3, M::V3, M::V0);
        for part in 1..table.0.len() / 16 {
            self.m.lanes(Lane::Sub, 8, M::V0, M::V0, M::V1);
            self.m.fload(M::V2, M::T1, 16 * part as i32, 16);
            self.m.table_bytes(M::V2, M::V2, M::V0);
            self.m.lanes(Lane::Or, 64, M::V3, M::V3, M::V2);
        }
    }
}
