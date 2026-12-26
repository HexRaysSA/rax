//! Vector floating-point instructions between formats, conversions and
//! reductions, and the results of zero operands.

use super::analysis::FCSR;
use super::masm::{Alu, Cc, Farith, Fcmp, Fsz, Label, Lane, Masm, Round, Shift, Simd};
use super::vector_plan::{Kind, WideFloat, Work, conversion_widths, float_size};
use super::{Engine, frame, unsupported};
use crate::lower::LowerError;

/// Frame slots for the result and the shared operand while a cold path uses
/// every scratch register.
const SAVED_RESULT: i32 = frame::OUTGOING;
const SAVED_OPERAND: i32 = frame::OUTGOING + 16;
/// Frame slot for a scratch register that holds the active elements.
const SAVED_INTEGER: i32 = frame::OUTGOING;

impl<'a, M: Masm> Engine<'a, M> {
    /// Continue at `accept` when every result of register `i` that is not
    /// ordinary comes from a zero factor, dividend or only operand. Such a
    /// result is exact unless it is a NaN. Other small results are accepted
    /// when the host reports no underflow. The rest continues at `slow`.
    pub(super) fn accept_zero_operands(
        &mut self,
        work: Work<'a>,
        i: u32,
        masked: bool,
        accept: Label,
        slow: Label,
    ) -> Label {
        self.cold(move |e| {
            let bits = work.bits();
            let size = float_size(bits);
            e.m.fstore(M::V3, M::FRAME, SAVED_RESULT, 16);
            if work.has_scalar() {
                e.m.fstore(M::V1, M::FRAME, SAVED_OPERAND, 16);
            }
            e.zero_operands(&work, i)?;
            e.m.float_lanes_compare(Fcmp::Eq, size, M::V2, M::V3, M::V3);
            e.m.lanes(Lane::And, 64, M::V0, M::V0, M::V2);
            e.m.imm(M::T1, one(size));
            e.m.splat_gpr(bits, M::V2, M::T1);
            e.m.vselect(M::V3, M::V0, M::V2, M::V3);
            let exact = e.m.new_label();
            if M::EXACT_FLAGS {
                let small = e.cold(move |e| {
                    e.m.jump_if_nan_lanes(size, M::V3, M::V3, M::V0, slow);
                    e.m.jump_unless_underflow(exact);
                    e.m.jump(slow);
                    Ok(())
                });
                e.m.jump_unless_ordinary_lanes(size, false, M::V3, M::V0, small);
            } else {
                e.m.jump_unless_ordinary_lanes(size, false, M::V3, M::V0, slow);
            }
            e.m.bind(exact);
            e.m.fload(M::V3, M::FRAME, SAVED_RESULT, 16);
            if work.has_scalar() {
                e.m.fload(M::V1, M::FRAME, SAVED_OPERAND, 16);
            }
            if masked {
                e.active_lanes(bits, M::V2, i);
            }
            e.m.jump(accept);
            Ok(())
        })
    }

    /// `V0` = lanes in which an operand that makes the result exact is zero.
    /// Changes `V1` and `V2`.
    fn zero_operands(&mut self, work: &Work<'a>, i: u32) -> Result<(), LowerError> {
        let bits = work.bits();
        let vs2 = work.insn.rs2 + i as u8;
        let vd = work.insn.rd + i as u8;
        self.m.vzero(M::V2);
        match work.plan.kind {
            Kind::FloatBinary(Farith::Mul, _) => {
                self.zero_lanes(bits, vs2, M::V0);
                self.zero_second_operand(work, i);
            }
            Kind::FloatBinary(Farith::Div, false) | Kind::FloatRoot => {
                self.zero_lanes(bits, vs2, M::V0);
            }
            Kind::FloatBinary(Farith::Div, true) => {
                self.m.vzero(M::V0);
                self.zero_second_operand(work, i);
            }
            Kind::FloatMulAdd(_, _, product_has_vd) => {
                let factor = if product_has_vd { vd } else { vs2 };
                self.zero_lanes(bits, factor, M::V0);
                self.zero_second_operand(work, i);
            }
            Kind::FloatNarrow(_) => {
                let first = work.insn.rs2 + 2 * i as u8;
                self.zero_lanes(2 * bits, first, M::V0);
                if work.fills_registers() {
                    self.zero_lanes(2 * bits, first + 1, M::V1);
                } else {
                    self.m.vmov(M::V1, M::V0);
                }
                self.m.narrow(bits, M::V0, M::V0, M::V1);
            }
            other => return unsupported(format_args!("zero operands of {other:?}")),
        }
        Ok(())
    }

    /// `out` = lanes of register `n` that hold a zero. `V2` is zero.
    fn zero_lanes(&mut self, bits: u32, n: u8, out: Simd) {
        let value = self.vector_operand(n, out);
        self.m.lanes_shift_imm(Shift::Shl, bits, out, value, 1);
        self.m.lanes(Lane::CmpEq, bits, out, out, M::V2);
    }

    /// Add the lanes in which the second operand is zero to `V0`.
    fn zero_second_operand(&mut self, work: &Work<'a>, i: u32) {
        let bits = work.bits();
        let value = self.second_operand(work, i);
        self.m.lanes_shift_imm(Shift::Shl, bits, M::V1, value, 1);
        self.m.lanes(Lane::CmpEq, bits, M::V1, M::V1, M::V2);
        self.m.lanes(Lane::Or, 64, M::V0, M::V0, M::V1);
    }

    /// Compute register `i` of a result in the format of twice the element size
    /// under the rules of `compute_floats`. The operands are exact, and so is
    /// every result below the normal range, because it is a multiple of the
    /// smallest subnormal number.
    pub(super) fn compute_widened_floats(
        &mut self,
        work: &Work<'a>,
        form: WideFloat,
        i: u32,
        masked: bool,
        slow: Label,
    ) {
        let bits = work.bits();
        let (size, wide_size) = (float_size(bits), float_size(2 * bits));
        let high = i % 2 == 1;
        let wide_mask = masked.then_some(M::V2);
        // Widening a signaling NaN raises a flag, so narrow elements are
        // selected before. Both halves of this mask describe the register.
        let narrow_mask = masked.then_some(M::V3);
        if masked {
            self.m.narrow(bits, M::V3, M::V2, M::V2);
        }
        let a = if matches!(form, WideFloat::Binary(_, true)) {
            let source = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
            self.selected_lanes(wide_mask, source, M::V0)
        } else {
            let source = self.vector_operand(work.insn.rs2 + (i / 2) as u8, M::V0);
            let source = self.selected_lanes(narrow_mask, source, M::V0);
            self.m.float_widen(size, high, M::V0, source);
            M::V0
        };
        // Without a mask the shared scalar is already wide.
        if form != WideFloat::Convert && (masked || !work.has_scalar()) {
            let source = self.second_operand(work, i / 2);
            let source = self.selected_lanes(narrow_mask, source, M::V1);
            self.m.float_widen(size, high, M::V1, source);
        }
        match form {
            WideFloat::Binary(op, _) => self.m.float_lanes(op, wide_size, M::V3, a, M::V1),
            WideFloat::MulAdd(product, addend) => {
                let c = self.vector_operand(work.insn.rd + i as u8, M::V3);
                let c = self.selected_lanes(wide_mask, c, M::V3);
                self.m
                    .float_lanes_fma(wide_size, product, addend, M::V3, a, M::V1, c);
            }
            WideFloat::Convert => self.m.vmov(M::V3, a),
        }
        self.check_floats(wide_size, true, masked, slow);
    }

    /// Compute register `i` of a result from elements of twice the size, rounded
    /// to odd if `odd` is set.
    pub(super) fn compute_narrowed_floats(
        &mut self,
        work: &Work<'a>,
        odd: bool,
        i: u32,
        masked: bool,
        slow: Label,
    ) {
        let sources = self.wide_sources(work, i, masked);
        let low = sources[0];
        let high = sources.get(1).copied().unwrap_or(low);
        let size = float_size(work.bits());
        self.m.float_narrow(odd, size, M::V3, low, high);
        let accept = self.m.new_label();
        let special = self.accept_zero_operands(*work, i, masked, accept, slow);
        self.check_floats(size, false, masked, special);
        self.m.bind(accept);
    }

    /// Registers holding the elements of twice the result width that belong to
    /// result register `i`, in `V0` and `V3` unless they are pinned. With
    /// `masked` the elements `V2` does not select are 0. Changes `V1`.
    fn wide_sources(&mut self, work: &Work<'a>, i: u32, masked: bool) -> Vec<Simd> {
        let bits = work.result_bits();
        let first = work.insn.rs2 + 2 * i as u8;
        let halves = if work.fills_registers() { 2 } else { 1 };
        let mut sources = Vec::with_capacity(halves);
        for (half, scratch) in [M::V0, M::V3].into_iter().enumerate().take(halves) {
            let mut value = self.vector_operand(first + half as u8, scratch);
            if masked {
                self.m.widen(bits, true, half == 1, M::V1, M::V2);
                self.m.lanes(Lane::And, 64, scratch, value, M::V1);
                value = scratch;
            }
            sources.push(value);
        }
        sources
    }

    /// Direction of a conversion to integers. The mode is named when it is
    /// known, so the host does not have to select it.
    pub(super) fn conversion_round(&self, truncate: bool) -> Round {
        match self.state.rounding.known {
            _ if truncate => Round::Zero,
            Some(0) => Round::Nearest,
            Some(1) => Round::Zero,
            Some(2) => Round::Down,
            Some(3) => Round::Up,
            Some(4) => Round::Away,
            _ => Round::Current,
        }
    }

    /// Compute register `i` of a conversion to integers in `V3`. Elements that
    /// are not selected are converted from 0, which is exact.
    pub(super) fn compute_integers(
        &mut self,
        work: &Work<'a>,
        [signed, truncate]: [bool; 2],
        i: u32,
        masked: bool,
        slow: Label,
    ) {
        let (source_bits, bits) = conversion_widths(&work.insn, work.bits());
        let round = self.conversion_round(truncate);
        if source_bits > bits {
            let size = float_size(source_bits);
            let sources = self.wide_sources(work, i, masked);
            let mut results = [M::V0; 2];
            for (n, (&source, result)) in sources.iter().zip([M::V0, M::V3]).enumerate() {
                self.m
                    .float_lanes_to_int(round, signed, bits, size, result, source, M::V1, slow);
                results[n] = result;
            }
            self.m.narrow(bits, M::V3, results[0], results[1]);
            return;
        }
        let size = float_size(bits);
        let source = if source_bits < bits {
            let narrow = self.vector_operand(work.insn.rs2 + (i / 2) as u8, M::V0);
            if masked {
                // Widening a signaling NaN raises a flag.
                self.m.narrow(source_bits, M::V1, M::V2, M::V2);
            }
            let narrow = self.selected_lanes(masked.then_some(M::V1), narrow, M::V0);
            let from = float_size(source_bits);
            self.m.float_widen(from, i % 2 == 1, M::V0, narrow);
            M::V0
        } else {
            let source = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
            self.selected_lanes(masked.then_some(M::V2), source, M::V0)
        };
        self.m
            .float_lanes_to_int(round, signed, bits, size, M::V3, source, M::V1, slow);
    }

    /// Compute register `i` of a conversion from integers in `V3`. Elements
    /// that are not selected are converted from 0, which is exact.
    pub(super) fn compute_floats_from_integers(
        &mut self,
        work: &Work<'a>,
        signed: bool,
        i: u32,
        masked: bool,
        slow: Label,
    ) {
        let (source_bits, bits) = conversion_widths(&work.insn, work.bits());
        self.convert_from_integers(work, signed, i, masked);
        if bits == 16 && source_bits >= 16 && !M::EXACT_FLAGS {
            // An integer can exceed the largest binary16 number.
            self.m
                .jump_unless_ordinary_lanes(Fsz::H, true, M::V3, M::V0, slow);
        }
    }

    fn convert_from_integers(&mut self, work: &Work<'a>, signed: bool, i: u32, masked: bool) {
        let (source_bits, bits) = conversion_widths(&work.insn, work.bits());
        if source_bits > bits {
            // Only the conversion to the narrow format rounds. Binary32 also
            // rounds integers above 2^24, which all exceed binary16.
            let sources = self.wide_sources(work, i, masked);
            let wide_size = float_size(source_bits);
            let mut results = [M::V0; 2];
            for (n, (&source, result)) in sources.iter().zip([M::V0, M::V3]).enumerate() {
                if result != source {
                    self.m.vmov(result, source);
                }
                if wide_size == Fsz::D {
                    self.fit_doubles(signed, result);
                }
                self.m.int_lanes_to_float(signed, wide_size, result, result);
                results[n] = result;
            }
            self.m
                .float_narrow(false, float_size(bits), M::V3, results[0], results[1]);
            return;
        }
        let mut source;
        if source_bits < bits {
            source = self.vector_operand(work.insn.rs2 + (i / 2) as u8, M::V0);
            self.m.widen(source_bits, signed, i % 2 == 1, M::V0, source);
            source = M::V0;
        } else {
            source = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
        }
        if masked {
            self.m.lanes(Lane::And, 64, M::V0, source, M::V2);
            source = M::V0;
        }
        self.m
            .int_lanes_to_float(signed, float_size(bits), M::V3, source);
    }

    /// Replace 64-bit integers in `lanes` that binary64 cannot hold by others
    /// that round to the same binary32 numbers. Changes `V1`.
    fn fit_doubles(&mut self, signed: bool, lanes: Simd) {
        let ready = self.m.new_label();
        let large = self.cold(move |e| {
            e.m.store(M::T0, M::FRAME, SAVED_INTEGER, 8);
            for lane in 0..2 {
                e.fit_double(signed, lanes, lane);
            }
            e.m.load(M::T0, M::FRAME, SAVED_INTEGER, 8, false);
            e.m.jump(ready);
            Ok(())
        });
        // Magnitudes of up to 2^53 are exact.
        let mut value = lanes;
        let mut accepted = 53;
        if signed {
            self.m.imm(M::T1, 1 << 53);
            self.m.splat_gpr(64, M::V1, M::T1);
            self.m.lanes(Lane::Add, 64, M::V1, M::V1, lanes);
            value = M::V1;
            accepted = 54;
        }
        self.m
            .lanes_shift_imm(Shift::Shr, 64, M::V1, value, accepted);
        self.m.narrow(32, M::V1, M::V1, M::V1);
        self.m.fmov_to_gpr(true, M::T1, M::V1);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Ne, large);
        self.m.bind(ready);
    }

    /// Move the 11 lowest bits of a large integer into a sticky bit, which lies
    /// below the last place of its binary32 number. Changes `T0` and `T1`.
    fn fit_double(&mut self, signed: bool, lanes: Simd, lane: u32) {
        const DROPPED: i64 = 0x7ff;
        let exact = self.m.new_label();
        self.m.extract_lane(64, M::T0, lanes, lane);
        if signed {
            // Only the sign remains of a magnitude below 2^53.
            self.m.shift_imm(Shift::Sar, true, M::T1, M::T0, 53);
            self.m.alu_imm(Alu::Add, true, M::T1, M::T1, 1);
            self.m.cmp_imm(true, M::T1, 1);
        } else {
            self.m.shift_imm(Shift::Shr, true, M::T1, M::T0, 53);
            self.m.cmp_imm(true, M::T1, 0);
        }
        self.m.jump_if(Cc::Ule, exact);
        self.m.alu_imm(Alu::And, true, M::T1, M::T0, DROPPED);
        self.m.alu_imm(Alu::Add, true, M::T1, M::T1, DROPPED);
        self.m.alu(Alu::Or, true, M::T1, M::T1, M::T0);
        self.m.alu_imm(Alu::And, true, M::T1, M::T1, !DROPPED);
        self.m.insert_lane(64, lanes, lane, M::T1);
        self.m.bind(exact);
    }

    /// Path for sums that need the runtime. An intermediate NaN or infinity
    /// persists in a sum rounded to nearest, and a small intermediate sum is
    /// exact, so checking the final sum covers every step. In the other
    /// rounding modes an overflow can end at the largest finite number.
    pub(super) fn require_rounding_to_nearest(
        &mut self,
        work: Work<'a>,
    ) -> Result<Label, LowerError> {
        let slow = self.runtime_path(work, 0);
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return unsupported("vector sum without a pinned fcsr");
        };
        self.m.test_imm(fcsr, 0xe0);
        self.m.jump_if(Cc::Ne, slow);
        Ok(slow)
    }

    /// Add the elements in order to a sum in the format of twice their size.
    pub(super) fn reduce_widened_floats(
        &mut self,
        work: Work<'a>,
        masked: bool,
    ) -> Result<(), LowerError> {
        let bits = work.bits();
        let (size, wide_size) = (float_size(bits), float_size(2 * bits));
        let slow = self.require_rounding_to_nearest(work)?;
        let seed = self.vector_operand(work.insn.rs1, M::V2);
        self.m.vmov(M::V2, seed);
        for i in 0..work.registers() {
            let mut source = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
            if masked {
                // Adding -0 changes no number.
                self.active_lanes(bits, M::V3, i);
                self.m.imm(M::T1, 1 << (bits - 1));
                self.m.splat_gpr(bits, M::V1, M::T1);
                self.m.vselect(M::V0, M::V3, source, M::V1);
                source = M::V0;
            }
            for high in [false, true] {
                self.m.float_widen(size, high, M::V3, source);
                for lane in 0..128 / wide_size.bits() {
                    if lane != 0 {
                        self.m
                            .extract_bytes(M::V3, M::V3, M::V3, wide_size.bits() / 8);
                    }
                    self.m.farith(Farith::Add, wide_size, M::V2, M::V2, M::V3);
                }
            }
        }
        self.check_sum(wide_size, M::V2, slow);
        self.insert_element(2 * bits, work.insn.rd, M::V2);
        self.note_vector_flags();
        Ok(())
    }

    /// Minimum or maximum of the elements and element 0 of `vs1`. The runtime
    /// handles NaNs.
    pub(super) fn reduce_float_extremum(&mut self, work: Work<'a>, op: Farith, masked: bool) {
        let bits = work.bits();
        let size = float_size(bits);
        let slow = self.runtime_path(work, 0);
        if masked {
            // The infinity that changes no other number.
            let infinity = match size {
                Fsz::D => f64::INFINITY.to_bits(),
                Fsz::S => u64::from(f32::INFINITY.to_bits()),
                Fsz::H => 0x7c00,
            };
            let sign = if op == Farith::Max {
                1 << (bits - 1)
            } else {
                0
            };
            self.m.imm(M::T1, infinity | sign);
            self.m.splat_gpr(bits, M::V1, M::T1);
        }
        for i in 0..work.registers() {
            let mut value = self.vector_operand(work.insn.rs2 + i as u8, M::V3);
            if masked {
                self.active_lanes(bits, M::V2, i);
                self.m.vselect(M::V3, M::V2, value, M::V1);
                value = M::V3;
            }
            self.m.jump_if_nan_lanes(size, value, value, M::V2, slow);
            if i == 0 {
                self.m.vmov(M::V0, value);
            } else {
                self.m.float_lanes(op, size, M::V0, M::V0, value);
            }
        }
        let mut distance = 8;
        while distance * 8 >= bits {
            self.m.extract_bytes(M::V1, M::V0, M::V0, distance);
            self.m.float_lanes(op, size, M::V0, M::V0, M::V1);
            distance /= 2;
        }
        let seed = self.vector_operand(work.insn.rs1, M::V1);
        self.m.jump_if_nan(size, seed, seed, slow);
        // The other elements of `vs1` may be NaNs that raise a flag.
        self.m.farith(op, size, M::V0, M::V0, seed);
        self.insert_element(bits, work.insn.rd, M::V0);
    }
}

/// Bits of the number 1.
pub(super) fn one(size: Fsz) -> u64 {
    match size {
        Fsz::D => 1f64.to_bits(),
        Fsz::S => u64::from(1f32.to_bits()),
        Fsz::H => 0x3c00,
    }
}
