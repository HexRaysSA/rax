//! Classes of floating-point numbers and the estimates of `vfrec7.v` and
//! `vfrsqrt7.v`. All three are integer operations on the encodings, so they
//! raise no host flag and serve binary16 too.

use rax_model_riscv::float::{REC7_TABLE, RSQRT7_TABLE};

use super::masm::{Cc, Label, Lane, Masm, Shift, Simd};
use super::vector_plan::Work;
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
        self.splat_constant(bits, M::V2, 4);
        for magnitude in limits {
            self.splat_constant(bits, M::V3, magnitude);
            self.m.lanes(Lane::CmpGtS, bits, M::V3, M::V1, M::V3);
            self.m.lanes(Lane::Sub, bits, M::V2, M::V2, M::V3);
        }
        // It is 7 minus that for a negative number. As integers these are
        // smaller than any NaN.
        self.splat_constant(bits, M::V3, (format.sign() | infinity) + 1);
        self.m.lanes(Lane::CmpGtS, bits, M::V3, M::V3, a);
        self.m
            .lanes_shift_imm(Shift::Shr, bits, M::V3, M::V3, bits - 3);
        self.m.lanes(Lane::Xor, 64, M::V2, M::V2, M::V3);
        self.splat_constant(bits, M::V3, 1);
        self.m.lanes_shift(Shift::Shl, bits, out, M::V3, M::V2);
    }

    /// Compute register `i` of a reciprocal estimate, or with `root` of the
    /// estimate for the square root, in `V3`. Continues at `slow` when the
    /// operand or the result of an active element is not a normal number, or
    /// the operand of a root is negative. `masked` and the changed registers
    /// follow the rules of `compute_floats`.
    pub(super) fn compute_estimates(
        &mut self,
        work: &Work<'a>,
        root: bool,
        i: u32,
        masked: bool,
        slow: Label,
    ) {
        let bits = work.bits();
        let format = Format::new(bits);
        let significand = format.significand;
        let bias = format.bias();
        let mut a = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
        if masked {
            self.splat_constant(bits, M::V1, bias << significand);
            self.m.vselect(M::V0, M::V2, a, M::V1);
            a = M::V0;
        }

        // Accepted operands are the smallest normal number plus less than
        // `range`, both twice as large when the sign is shifted out.
        let (magnitude, least, range) = if root {
            let least = format.smallest_normal();
            (a, least, format.infinity() - least)
        } else {
            self.m.lanes_shift_imm(Shift::Shl, bits, M::V3, a, 1);
            let normal_results = (2 * bias - 2) << significand;
            (M::V3, 2 * format.smallest_normal(), 2 * normal_results)
        };
        self.splat_constant(bits, M::V1, least);
        self.m.lanes(Lane::Sub, bits, M::V3, magnitude, M::V1);
        self.splat_constant(bits, M::V1, range - 1);
        self.m.lanes(Lane::CmpGtU, bits, M::V3, M::V3, M::V1);
        self.m.narrow(bits / 2, M::V3, M::V3, M::V3);
        self.m.fmov_to_gpr(true, M::T1, M::V3);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, slow);

        // Sign and exponent of the result. The significand of the operand does
        // not influence them.
        self.m
            .lanes_shift_imm(Shift::Shr, bits, M::V3, a, significand);
        if root {
            self.splat_constant(bits, M::V1, 3 * bias - 1);
            self.m.lanes(Lane::Sub, bits, M::V3, M::V1, M::V3);
            self.m.lanes_shift_imm(Shift::Shr, bits, M::V3, M::V3, 1);
            self.m
                .lanes_shift_imm(Shift::Shl, bits, M::V3, M::V3, significand);
        } else {
            // Subtracting the sign bit changes the sign bit only.
            self.m
                .lanes_shift_imm(Shift::Shl, bits, M::V3, M::V3, significand);
            self.splat_constant(bits, M::V1, (2 * bias - 1) << significand);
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
        if masked {
            self.active_lanes(bits, M::V2, i);
        }
    }

    /// `V3` = the bytes of `table` whose numbers are in `V0`. Changes `V0`, `V1`
    /// and `V2`.
    fn look_up_estimates(&mut self, table: &'static Table) {
        self.splat_constant(8, M::V1, 16);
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
