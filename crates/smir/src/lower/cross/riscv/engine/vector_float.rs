//! Vector floating-point instructions between formats, conversions and
//! reductions.

use super::analysis::FCSR;
use super::fp::{INEXACT, INVALID, OVERFLOW, UNDERFLOW};
use super::masm::{Alu, Cc, Farith, Fsz, Label, Lane, Masm, Round, Shift, Simd};
use super::vector_plan::{WideFloat, Work, conversion_widths, float_size};
use super::{Engine, frame, unsupported};
use crate::lower::LowerError;

/// Frame slot for a scratch register that holds the active elements.
const SAVED_INTEGER: i32 = frame::OUTGOING;

impl<'a, M: Masm> Engine<'a, M> {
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
        let fused = matches!(form, WideFloat::MulAdd(..));
        self.canonicalize_lanes(wide_size, vec![M::V3], move |e| {
            if fused {
                e.m.raise_invalid_products(wide_size, a, M::V1, M::V0);
            }
        });
    }

    /// Compute register `i` of a result from elements of twice the size, rounded
    /// to odd if `odd` is set.
    pub(super) fn compute_narrowed_floats(
        &mut self,
        work: &Work<'a>,
        odd: bool,
        i: u32,
        masked: bool,
    ) {
        let sources = self.wide_sources(work, i, masked);
        let low = sources[0];
        let high = sources.get(1).copied().unwrap_or(low);
        let size = float_size(work.bits());
        if odd && size == Fsz::H {
            self.narrow_to_odd_halves(sources);
            if masked {
                self.active_lanes(size.bits(), M::V2, i);
            }
            return;
        }
        self.m.float_narrow(odd, size, M::V3, low, high);
        self.complete_underflow(work, i, masked);
        self.canonicalize_lanes(size, vec![M::V3], |_| ());
    }

    /// `V3` = the binary32 numbers in one or two registers as binary16 numbers,
    /// rounded to odd. Changes `T1`, `T2` and `V0` to `V2`.
    fn narrow_to_odd_halves(&mut self, sources: Vec<Simd>) {
        /// Bits of a significand that binary16 lacks.
        const LOST: u64 = (1 << 13) - 1;
        /// Smallest normal and largest number of binary16.
        const LEAST: u64 = 0x3880_0000;
        const LARGEST: u64 = 0x477f_e000;
        let size = Fsz::S;
        let ready = self.m.new_label();
        let registers = sources.clone();
        // Numbers that are neither zero nor in the normal range of binary16.
        let special = self.cold(move |e| {
            e.narrow_each_to_odd_half(&registers);
            e.m.jump(ready);
            Ok(())
        });
        self.m.imm(M::T2, 0);
        for &source in &sources {
            // The shift moves the sign out of the lane. One is subtracted for the
            // second comparison, which makes zero the largest number.
            self.m
                .lanes_shift_imm(Shift::Shl, size.bits(), M::V1, source, 1);
            self.m.splat_constant(size.bits(), M::V2, 2 * LARGEST);
            self.m.lanes(Lane::CmpGtU, size.bits(), M::V2, M::V1, M::V2);
            self.collect_lanes(size.bits(), M::V2);
            self.m.splat_constant(size.bits(), M::V2, 1);
            self.m.lanes(Lane::Sub, size.bits(), M::V1, M::V1, M::V2);
            self.m.splat_constant(size.bits(), M::V2, 2 * LEAST - 1);
            self.m.lanes(Lane::CmpGtU, size.bits(), M::V2, M::V2, M::V1);
            self.collect_lanes(size.bits(), M::V2);
        }
        self.m.cmp_imm(true, M::T2, 0);
        self.m.jump_if(Cc::Ne, special);

        // This conversion only raises the inexact flag.
        let low = sources[0];
        let high = sources.get(1).copied().unwrap_or(low);
        self.m.float_narrow(false, Fsz::H, M::V1, low, high);
        // The last bit that binary16 has becomes 1 if one of the others is. The
        // results are numbers of binary16.
        self.m.splat_constant(size.bits(), M::V1, LOST);
        for (&source, out) in sources.iter().zip([M::V0, M::V3]) {
            self.m.lanes(Lane::And, 64, M::V2, source, M::V1);
            self.m.lanes(Lane::Add, size.bits(), M::V2, M::V2, M::V1);
            self.m.lanes(Lane::Or, 64, M::V2, M::V2, source);
            self.m.lanes(Lane::AndNot, 64, out, M::V2, M::V1);
        }
        let high = if sources.len() > 1 { M::V3 } else { M::V0 };
        self.m.float_narrow(false, Fsz::H, M::V3, M::V0, high);
        self.m.bind(ready);
    }

    /// [`Self::narrow_to_odd_halves`] for all numbers, one after the other. Adds
    /// their flags to `fflags`.
    fn narrow_each_to_odd_half(&mut self, sources: &[Simd]) {
        /// The numbers and then the results, each of which overwrites numbers
        /// that have been converted.
        const BUFFER: i32 = frame::OUTGOING;
        const INDEX: i32 = frame::BYTES;
        /// The register that holds the active elements.
        const SAVED: i32 = frame::NEXT_PAGE;
        self.m.store(M::T0, M::FRAME, SAVED, 8);
        for (&source, offset) in sources.iter().zip([BUFFER, BUFFER + 16]) {
            self.m.fstore(source, M::FRAME, offset, 16);
        }
        let head = self.m.new_label();
        self.m.imm(M::T1, 0);
        self.m.bind(head);
        self.m.store(M::T1, M::FRAME, INDEX, 8);
        self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, 2);
        self.m.load_indexed(M::T0, M::FRAME, M::T1, 4, false);
        self.round_to_odd_half();
        self.m.load(M::T1, M::FRAME, INDEX, 8, false);
        self.m.shift_imm(Shift::Shl, true, M::T2, M::T1, 1);
        self.m.store_indexed(M::T0, M::FRAME, M::T2, 2);
        self.m.alu_imm(Alu::Add, true, M::T1, M::T1, 1);
        self.m.cmp_imm(true, M::T1, 4 * sources.len() as i64);
        self.m.jump_if(Cc::Ult, head);
        self.m.fload(M::V3, M::FRAME, BUFFER, 16);
        self.m.load(M::T0, M::FRAME, SAVED, 8, false);
    }

    /// Replace the binary32 number in `T0` by a binary16 number, rounded to odd,
    /// and add its flags to `fflags`. Changes `T1` and `T2`.
    fn round_to_odd_half(&mut self) {
        /// Binary32 encodings of the smallest normal number of binary16 and of
        /// the number above its range, and the difference between the encodings
        /// of the same number.
        const LEAST: i64 = 0x3880_0000;
        const ABOVE: i64 = 0x4780_0000;
        const REBIAS: i64 = 0x3800_0000;
        const FRACTION: i64 = 0x7f_ffff;
        const QUIET: u64 = 0x40_0000;
        /// Bits of a fraction that binary16 lacks.
        const LOST: i64 = 0x1fff;
        /// The number and its sign.
        const SIGN: i32 = frame::HOST_ADDRESS;
        let [small, large, signed, done] = std::array::from_fn(|_| self.m.new_label());
        self.m.store(M::T0, M::FRAME, SIGN, 8);
        self.m
            .alu_imm(Alu::And, false, M::T0, M::T0, i64::from(i32::MAX));
        self.m.cmp_imm(false, M::T0, LEAST);
        self.m.jump_if(Cc::Ult, small);
        self.m.cmp_imm(false, M::T0, ABOVE);
        self.m.jump_if(Cc::Uge, large);

        self.m.alu_imm(Alu::And, false, M::T1, M::T0, LOST);
        self.m.alu_imm(Alu::Sub, false, M::T0, M::T0, REBIAS);
        self.m.shift_imm(Shift::Shr, false, M::T0, M::T0, 13);
        self.set_odd(INEXACT);
        self.m.jump(signed);

        // The unit of a subnormal number is 2^-24, and the one of the significand
        // is 2^(e-150) for the exponent field e.
        self.m.bind(small);
        let is_subnormal = self.m.new_label();
        self.m.shift_imm(Shift::Shr, false, M::T1, M::T0, 23);
        self.m.alu_imm(Alu::And, false, M::T0, M::T0, FRACTION);
        self.m.cmp_imm(false, M::T1, 0);
        self.m.jump_if(Cc::Eq, is_subnormal);
        self.m.alu_imm(Alu::Or, false, M::T0, M::T0, FRACTION + 1);
        self.m.bind(is_subnormal);
        self.m.imm(M::T2, 126);
        self.m.alu(Alu::Sub, false, M::T2, M::T2, M::T1);
        // All digits are lost by this distance.
        self.m.imm(M::T1, 25);
        self.m.cmp(false, M::T2, M::T1);
        self.m.select(Cc::Ult, M::T2, M::T2, M::T1);
        // The lower half receives the digits that the result lacks.
        self.m.shift_imm(Shift::Shl, true, M::T0, M::T0, 32);
        self.m.shift(Shift::Shr, true, M::T0, M::T0, M::T2);
        self.m.extend(M::T1, M::T0, 32, false);
        self.m.shift_imm(Shift::Shr, true, M::T0, M::T0, 32);
        self.set_odd(INEXACT | UNDERFLOW);
        self.m.jump(signed);

        self.m.bind(large);
        let [infinite, quiet] = std::array::from_fn(|_| self.m.new_label());
        self.m.cmp_imm(false, M::T0, Fsz::S.infinity() as i64);
        self.m.jump_if(Cc::Uge, infinite);
        self.record_flags(INEXACT | OVERFLOW);
        self.m.imm(M::T0, Fsz::H.infinity() - 1);
        self.m.jump(signed);
        self.m.bind(infinite);
        self.m.mov(M::T1, M::T0);
        self.m.imm(M::T0, Fsz::H.infinity());
        self.m.jump_if(Cc::Eq, signed);
        self.m.test_imm(M::T1, QUIET);
        self.m.jump_if(Cc::Ne, quiet);
        self.record_flags(INVALID);
        self.m.bind(quiet);
        self.m.imm(M::T0, Fsz::H.canonical_nan());
        self.m.jump(done);

        self.m.bind(signed);
        self.m.load(M::T1, M::FRAME, SIGN, 8, false);
        self.m.shift_imm(Shift::Shr, false, M::T1, M::T1, 31);
        self.m.shift_imm(Shift::Shl, false, M::T1, M::T1, 15);
        self.m.alu(Alu::Or, false, M::T0, M::T0, M::T1);
        self.m.bind(done);
    }

    /// Make the number in `T0` odd and add `flags` to `fflags` if `T1` is not
    /// zero. Changes `T2`.
    fn set_odd(&mut self, flags: i64) {
        let exact = self.m.new_label();
        self.m.cmp_imm(false, M::T1, 0);
        self.m.jump_if(Cc::Eq, exact);
        self.m.alu_imm(Alu::Or, false, M::T0, M::T0, 1);
        self.record_flags(flags);
        self.m.bind(exact);
    }

    /// Add the lane masks in `value`, which changes, to the ones in `T2`. Changes
    /// `T1`.
    fn collect_lanes(&mut self, bits: u32, value: Simd) {
        self.m.narrow(bits / 2, value, value, value);
        self.m.fmov_to_gpr(true, M::T1, value);
        self.m.alu(Alu::Or, true, M::T2, M::T2, M::T1);
    }

    /// Registers holding the elements of twice the result width that belong to
    /// result register `i`, in `V0` and `V3` unless they are pinned. With
    /// `masked` the elements `V2` does not select are 0. Changes `V1`.
    pub(super) fn wide_sources(&mut self, work: &Work<'a>, i: u32, masked: bool) -> Vec<Simd> {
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
    ) {
        let (source_bits, bits) = conversion_widths(&work.insn, work.bits());
        let round = self.conversion_round(truncate);
        if source_bits > bits {
            let size = float_size(source_bits);
            let sources = self.wide_sources(work, i, masked);
            let mut results = [M::V0; 2];
            for (n, (&source, result)) in sources.iter().zip([M::V0, M::V3]).enumerate() {
                self.convert_to_integers(round, signed, bits, size, result, source);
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
        self.convert_to_integers(round, signed, bits, size, M::V3, source);
    }

    /// Convert lanes to integers of `bits` bits. Changes `V1`.
    fn convert_to_integers(
        &mut self,
        round: Round,
        signed: bool,
        bits: u32,
        size: Fsz,
        result: Simd,
        source: Simd,
    ) {
        let ready = self.m.new_label();
        let special = if self.m.converts_all_lanes(round, signed, bits, size) {
            ready
        } else {
            self.cold(move |e| {
                e.m.special_float_lanes_to_int(round, signed, bits, size, result, source, M::V1);
                e.m.jump(ready);
                Ok(())
            })
        };
        self.m
            .float_lanes_to_int(round, signed, bits, size, result, source, M::V1, special);
        self.m.bind(ready);
    }

    /// Compute register `i` of a conversion from integers in `V3`. Elements
    /// that are not selected are converted from 0, which is exact.
    pub(super) fn compute_floats_from_integers(
        &mut self,
        work: &Work<'a>,
        signed: bool,
        i: u32,
        masked: bool,
    ) {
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
                e.m.extract_lane(64, M::T0, lanes, lane);
                e.fit_double(signed);
                e.m.insert_lane(64, lanes, lane, M::T0);
            }
            e.m.load(M::T0, M::FRAME, SAVED_INTEGER, 8, false);
            e.m.jump(ready);
            Ok(())
        });
        // Magnitudes of up to 2^53 are exact.
        let mut value = lanes;
        let mut accepted = 53;
        if signed {
            self.m.splat_constant(64, M::V1, 1 << 53);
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

    /// Prepare the sum of the elements. With `masked` the element in `T2`
    /// replaces the others in the sum. Changes `T1`.
    pub(super) fn start_float_sum(
        &mut self,
        work: &Work<'a>,
        masked: bool,
    ) -> Result<(), LowerError> {
        /// `frm` for rounding down.
        const DOWN: u8 = 2;
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return unsupported("vector sum without a pinned fcsr");
        };
        if !masked {
            return Ok(());
        }
        // Adding -0 changes no number. When the host rounds down it changes +0,
        // and adding +0 changes no number.
        let negative_zero = 1 << (work.bits() - 1);
        match self.state.rounding.known {
            Some(DOWN) => self.m.imm(M::T2, 0),
            Some(_) => self.m.imm(M::T2, negative_zero),
            None => {
                self.extract_mode(M::T1, fcsr);
                self.m.cmp_imm(false, M::T1, i64::from(DOWN));
                self.m.imm(M::T1, 0);
                self.m.imm(M::T2, negative_zero);
                self.m.select(Cc::Eq, M::T2, M::T1, M::T2);
            }
        }
        Ok(())
    }

    /// Add the elements in order to a sum in the format of twice their size.
    pub(super) fn reduce_widened_floats(
        &mut self,
        work: Work<'a>,
        masked: bool,
    ) -> Result<(), LowerError> {
        let bits = work.bits();
        let (size, wide_size) = (float_size(bits), float_size(2 * bits));
        self.start_float_sum(&work, masked)?;
        let seed = self.vector_operand(work.insn.rs1, M::V2);
        self.m.vmov(M::V2, seed);
        for i in 0..work.registers() {
            let mut source = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
            if masked {
                self.active_lanes(bits, M::V3, i);
                self.m.splat_gpr(bits, M::V1, M::T2);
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
        self.canonicalize(wide_size, M::V2);
        self.insert_element(2 * bits, work.insn.rd, M::V2);
        self.note_vector_flags();
        Ok(())
    }

    /// Minimum or maximum of the elements and element 0 of `vs1`. The latter
    /// replaces inactive elements, because it is an operand in any case.
    pub(super) fn reduce_float_extremum(&mut self, work: Work<'a>, op: Farith, masked: bool) {
        let bits = work.bits();
        let size = float_size(bits);
        if masked {
            let seed = self.vector_operand(work.insn.rs1, M::V1);
            self.m.splat_lane(bits, M::V1, seed);
        }
        for i in 0..work.registers() {
            let mut value = self.vector_operand(work.insn.rs2 + i as u8, M::V3);
            if masked {
                self.active_lanes(bits, M::V2, i);
                self.m.vselect(M::V3, M::V2, value, M::V1);
                value = M::V3;
            }
            if i == 0 {
                self.m.vmov(M::V0, value);
            } else {
                self.float_extremum(op, size, M::V0, M::V0, value);
            }
        }
        let mut distance = 8;
        while distance * 8 >= bits {
            self.m.extract_bytes(M::V1, M::V0, M::V0, distance);
            self.float_extremum(op, size, M::V0, M::V0, M::V1);
            distance /= 2;
        }
        // The other elements of `vs1` may be NaNs that raise a flag.
        let seed = self.vector_operand(work.insn.rs1, M::V1);
        self.m.splat_lane(bits, M::V1, seed);
        self.float_extremum(op, size, M::V0, M::V0, M::V1);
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
