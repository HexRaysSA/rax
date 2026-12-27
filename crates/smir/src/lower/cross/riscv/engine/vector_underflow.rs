//! Underflows of vector results on a host with [`Masm::EARLY_UNDERFLOW`].
//!
//! The host decides about an underflow before it rounds. RISC-V decides after
//! that, as if the exponent were not bounded, so the two differ for an inexact
//! result that rounding has raised to the smallest normal number. The host has
//! one flag for all lanes. When one of the results is that number, the
//! operation runs again for some of the lanes:
//!
//! - with results of twice the size for the lanes with that number, which shows
//!   what rounding makes of them away from the end of the range, and then
//! - for the lanes with smaller numbers, whose underflows are ones in RISC-V.

use super::Engine;
use super::frame;
use super::masm::{Cc, Farith, Fsz, Label, Lane, Masm, Shift, Simd, repeated_lane};
use super::vector_plan::{Kind, Work, float_size};
use crate::lower::LowerError;

/// Lanes that an operation computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lanes {
    All,
    /// The ones that `V2` selects. The operands of the others become 0, or 1
    /// for a divisor, so they raise no flag.
    Selected,
    /// [`Self::Selected`] with operands that make every result twice as large.
    Doubled,
}

impl Lanes {
    pub(super) fn selected(masked: bool) -> Self {
        if masked { Self::Selected } else { Self::All }
    }

    pub(super) fn are_selected(self) -> bool {
        self != Self::All
    }
}

/// Frame slot of a scratch register, which calls do not use.
fn slot(register: Simd) -> i32 {
    frame::SIMD + i32::from(register) * 16
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Complete the underflow flag of register `i` of the results, which is in
    /// `V3`. With `masked` the lanes that `V2` does not select become 2, because
    /// a result of 0 would not pass the check. Changes `V0`.
    pub(super) fn complete_underflow(&mut self, work: &Work<'a>, i: u32, masked: bool) {
        if !M::EARLY_UNDERFLOW {
            return;
        }
        let size = float_size(work.bits());
        if masked {
            let two = match size {
                Fsz::D => 2f64.to_bits(),
                Fsz::S => u64::from(2f32.to_bits()),
                Fsz::H => 0x4000,
            };
            self.m.splat_constant(size.bits(), M::V0, two);
            self.m.vselect(M::V3, M::V2, M::V3, M::V0);
        }
        self.record_tiny_results(work, i, vec![M::V3]);
    }

    /// Add the underflow flag for the one or two registers of results from
    /// `first`, which are in `values`. Changes `V0`.
    pub(super) fn record_tiny_results(&mut self, work: &Work<'a>, first: u32, values: Vec<Simd>) {
        let size = float_size(work.bits());
        let accept = self.m.new_label();
        let work = *work;
        let results = values.clone();
        let tiny = self.cold(move |e| {
            e.accept_recorded_underflow(accept);
            // Rounding to odd never raises a number to the smallest normal one.
            if work.plan.kind != Kind::FloatNarrow(true) {
                let least = results.clone();
                let raised = e.cold(move |e| e.repeat_tiny_lanes(&work, first, &least, accept));
                e.m.jump_if_least_lanes(size, &results, M::V0, raised);
            }
            e.m.jump_unless_underflow(accept);
            e.record_underflow();
            e.m.jump(accept);
            Ok(())
        });
        self.m.jump_if_tiny_lanes(size, &values, M::V0, tiny);
        self.m.bind(accept);
    }

    /// Decide about the underflow that the host reports for `values` if one of
    /// these is the smallest normal number. Continues at `accept` and changes
    /// `T1` and `V0`.
    fn repeat_tiny_lanes(
        &mut self,
        work: &Work<'a>,
        first: u32,
        values: &[Simd],
        accept: Label,
    ) -> Result<(), LowerError> {
        let size = float_size(work.bits());
        let bits = size.bits();
        let [record, ready] = std::array::from_fn(|_| self.m.new_label());
        self.m.jump_unless_underflow(accept);
        // The slot of `V1` can hold the scalar for the other registers.
        let saved = [
            (M::V1, slot(M::V0)),
            (M::V2, slot(M::V2)),
            (M::V3, slot(M::V3)),
        ];
        for (register, slot) in saved {
            self.m.fstore(register, M::FRAME, slot, 16);
        }

        let exponent_unit = size.infinity() & size.infinity().wrapping_neg();
        for (i, &value) in (first..).zip(values) {
            self.select_magnitudes(Lane::CmpEq, size, value);
            self.repeat_lanes(work, i, Lanes::Doubled)?;
            // The exponent field is 1 for twice a number below the normal range
            // and 2 for twice a number in that range.
            self.m.fmov_to_gpr(true, M::T1, M::V3);
            self.m.test_imm(M::T1, repeated_lane(bits, exponent_unit));
            self.m.jump_if(Cc::Ne, record);
            self.m.extract_lane(64, M::T1, M::V3, 1);
            self.m.test_imm(M::T1, repeated_lane(bits, exponent_unit));
            self.m.jump_if(Cc::Ne, record);
        }
        self.m.float_drop_underflow();
        for (i, &value) in (first..).zip(values) {
            let next = self.m.new_label();
            self.select_magnitudes(Lane::CmpGtU, size, value);
            self.m.lane_mask_to_gpr(bits, M::T1, M::V2);
            self.m.cmp_imm(false, M::T1, 0);
            self.m.jump_if(Cc::Eq, next);
            self.repeat_lanes(work, i, Lanes::Selected)?;
            self.m.jump_unless_underflow(next);
            self.m.jump(record);
            self.m.bind(next);
        }
        self.m.jump(ready);

        self.m.bind(record);
        self.record_underflow();
        self.m.bind(ready);
        for (register, slot) in saved {
            self.m.fload(register, M::FRAME, slot, 16);
        }
        self.m.jump(accept);
        Ok(())
    }

    /// `V2` = the lanes in which the smallest normal number and the magnitude of
    /// the saved result `value` fulfil `comparison`. Changes `V0` and `V3`.
    fn select_magnitudes(&mut self, comparison: Lane, size: Fsz, value: Simd) {
        let bits = size.bits();
        let least_normal = size.infinity() & size.infinity().wrapping_neg();
        self.m.fload(M::V3, M::FRAME, slot(value), 16);
        self.m.lanes_shift_imm(Shift::Shl, bits, M::V3, M::V3, 1);
        self.m.splat_constant(bits, M::V0, 2 * least_normal);
        self.m.lanes(comparison, bits, M::V2, M::V0, M::V3);
    }

    /// `V3` = results `i` in the lanes that `V2` selects, and 0 in the others.
    /// Changes `V0` and `V1`.
    fn repeat_lanes(&mut self, work: &Work<'a>, i: u32, lanes: Lanes) -> Result<(), LowerError> {
        if work.has_scalar() {
            self.m.fload(M::V1, M::FRAME, slot(M::V0), 16);
        }
        match work.plan.kind {
            Kind::FloatNarrow(_) => {
                let sources = self.wide_sources(work, i, true);
                if lanes == Lanes::Doubled {
                    for &source in &sources {
                        self.double_lanes(float_size(2 * work.bits()), source);
                    }
                }
                let (low, high) = (sources[0], sources[sources.len() - 1]);
                self.m
                    .float_narrow(false, float_size(work.bits()), M::V3, low, high);
                Ok(())
            }
            Kind::FloatMulAdd(_, _, product_has_vd) if lanes == Lanes::Doubled => {
                let factor = if product_has_vd {
                    work.insn.rd
                } else {
                    work.insn.rs2
                };
                self.drop_large_lanes(float_size(work.bits()), factor + i as u8);
                self.apply_floats(work, i, lanes, M::V3)
            }
            _ => self.apply_floats(work, i, lanes, M::V3),
        }
    }

    /// Remove the lanes from `V2` in which the factor of a sum is too large to
    /// be doubled. Its products are multiples of a number so large that a sum
    /// next to the smallest normal number is exact. Changes `V0` and `V3`.
    fn drop_large_lanes(&mut self, size: Fsz, factor: u8) {
        let bits = size.bits();
        let exponent_unit = size.infinity() & size.infinity().wrapping_neg();
        let largest_exponent = size.infinity() - exponent_unit;
        let value = self.vector_operand(factor, M::V0);
        self.m.lanes_shift_imm(Shift::Shl, bits, M::V0, value, 1);
        self.m.splat_constant(bits, M::V3, 2 * largest_exponent);
        self.m.lanes(Lane::CmpGtU, bits, M::V3, M::V3, M::V0);
        self.m.lanes(Lane::And, 64, M::V2, M::V2, M::V3);
    }

    pub(super) fn double_lanes(&mut self, size: Fsz, value: Simd) {
        self.m.float_lanes(Farith::Add, size, value, value, value);
    }
}
