//! Vector register-to-register instructions.
//!
//! An unmasked instruction with the longest vector length writes whole
//! registers. Other lengths and masks compute the same registers and merge the
//! active elements, because the model leaves inactive and tail elements
//! unchanged. The main path of a masked instruction is for the longest length
//! too, with which the bits of `v0` alone select the lanes.

use rax_model_riscv::Insn;
use rax_model_riscv::vector::sext5;

use super::analysis::FCSR;
use super::masm::{Alu, Cc, Farith, Fsz, Label, Lane, Masm, Round, Shift, Simd};
use super::values::csr;
use super::vector::group_registers;
use super::vector_float::one;
use super::vector_plan::{
    FixedRounding, Kind, Plan, WideFloat, Work, float_size, funct3, is_float,
};
use super::{Engine, frame, unsupported};
use crate::ir::ops::RvVectorState;
use crate::ir::types::{ArchReg, RiscVReg, VReg};
use crate::lower::LowerError;

/// Element numbers for each element size.
#[repr(C, align(16))]
pub(super) struct ElementNumbers(pub [[u8; 16]; 4]);

pub(super) static ELEMENT_NUMBERS: ElementNumbers = ElementNumbers([
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0],
    [0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
]);

impl<'a, M: Masm> Engine<'a, M> {
    /// Compile an instruction. Returns false without emitting code when the
    /// host lacks an operation it needs.
    pub(super) fn lower_vector_operation(
        &mut self,
        plan: Plan,
        insn: Insn,
        xlen: u8,
        state: &'a RvVectorState,
    ) -> Result<bool, LowerError> {
        let work = Work {
            plan,
            insn,
            xlen,
            state,
            done: self.m.new_label(),
            rounding: FixedRounding::NearestUp,
        };
        if !self.supports(&work) {
            return Ok(false);
        }
        if funct3(&insn) == 5 && float_size(work.bits()) != Fsz::S {
            // Boxing changes the register, so it precedes every branch.
            self.box_singles(self.state.unboxed & (1 << (insn.rs1 & 31)));
        }
        if is_float(&insn) {
            self.require_rounding_mode(work)?;
        }
        match plan.kind {
            Kind::Compare(_) | Kind::FloatCompare(..) | Kind::CarryOut(_) => {
                self.lower_mask_result(work)?;
            }
            Kind::FirstBit(form) => self.lower_first_bit(&work, form)?,
            Kind::MaskLogic(lane, swap, invert) => {
                self.lower_mask_logic(&work, lane, [swap, invert])?;
            }
            Kind::Population | Kind::First => self.lower_mask_scan(&work)?,
            Kind::Reduce(_)
            | Kind::WidenSum(_)
            | Kind::FloatSum
            | Kind::FloatWidenSum
            | Kind::FloatExtremum(_) => self.lower_reduction(work)?,
            Kind::MoveGroup => {
                // Groups with the same alignment are equal or disjoint.
                for i in 0..=insn.rs1 {
                    let value = self.vector_operand(insn.rs2 + i, M::V3);
                    self.define_vector(insn.rd + i, value);
                }
                self.finish_vector()?;
            }
            Kind::ToInteger | Kind::FromInteger | Kind::ToFloat | Kind::FromFloat => {
                self.lower_element_move(&work)?;
            }
            _ => self.lower_registers(work)?,
        }
        self.m.bind(work.done);
        Ok(true)
    }

    /// Run the instruction in the runtime, starting at `element`, and continue
    /// after it.
    pub(super) fn runtime_path(&mut self, work: Work<'a>, element: u32) -> Label {
        self.cold(move |e| {
            e.call_vector_from(element, &work.insn, work.xlen, work.state)?;
            e.m.jump(work.done);
            Ok(())
        })
    }

    fn supports(&self, work: &Work<'a>) -> bool {
        let is_fused = matches!(
            work.plan.kind,
            Kind::FloatMulAdd(..) | Kind::FloatWiden(WideFloat::MulAdd(..))
        );
        self.m.has_vectors()
            && (self.m.has_fma() || !is_fused)
            && (self.inline.half || !work.uses_half())
    }

    /// Load the operand all registers share into `V1`.
    pub(super) fn prepare_scalar(&mut self, work: &Work<'a>) -> Result<(), LowerError> {
        if !work.has_scalar() {
            return Ok(());
        }
        let bits = work.bits();
        let rs1 = work.insn.rs1;
        match work.plan.kind {
            Kind::Gather => return self.prepare_gathered(work),
            Kind::SlideBy(up) => return self.prepare_slide(work, up),
            _ => {}
        }
        match funct3(&work.insn) {
            5 => {
                self.prepare_float_scalar(work);
                return Ok(());
            }
            3 => {
                let unsigned = matches!(
                    work.plan.kind,
                    Kind::Shift(_) | Kind::NarrowShift(_) | Kind::RoundShift(_) | Kind::Clip(_)
                );
                let value = if unsigned { u64::from(rs1) } else { sext5(rs1) };
                self.m.imm(M::T0, value);
            }
            _ => {
                let source = work.state.x_srcs[usize::from(rs1)];
                let value = self.vector_source(source, rs1)?;
                if work.xlen == 32 && bits == 64 {
                    self.m.extend(M::T0, value, 32, true);
                } else if value != M::T0 {
                    self.m.mov(M::T0, value);
                }
            }
        }
        let bits = match work.plan.kind {
            Kind::WidenBinary(_, signed, _) => {
                self.m.extend(M::T0, M::T0, bits, signed);
                2 * bits
            }
            Kind::NarrowShift(_) | Kind::Clip(_) => 2 * bits,
            _ => bits,
        };
        self.m.splat_gpr(bits, M::V1, M::T0);
        Ok(())
    }

    /// `V1` = the scalar floating-point operand in every lane. A register that
    /// is not NaN-boxed stands for the canonical NaN. Changes `T0` and `T1`.
    fn prepare_float_scalar(&mut self, work: &Work<'a>) {
        let bits = work.bits();
        let size = float_size(bits);
        let n = usize::from(work.insn.rs1 & 31);
        if self.holds_float(n, size) {
            self.splat_float_scalar(work);
            return;
        }
        let ready = self.m.new_label();
        let unboxed = self.cold(move |e| {
            e.raw_float(n, M::T0);
            e.unbox_value(size);
            e.m.splat_gpr(bits, M::V1, M::T0);
            e.m.jump(ready);
            Ok(())
        });
        self.require_boxed(n, size, unboxed);
        self.splat_float_scalar(work);
        self.m.bind(ready);
    }

    /// `V1` = the scalar floating-point operand in every lane.
    fn splat_float_scalar(&mut self, work: &Work<'a>) {
        let bits = work.bits();
        let n = usize::from(work.insn.rs1 & 31);
        let value = self.float_operand(n, float_size(bits), M::V1);
        self.m.splat_lane(bits, M::V1, value);
    }

    /// Instructions that compute whole registers.
    pub(super) fn lower_registers(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        let plan = work.plan;
        let most = work.most();
        let full = work.fills_registers();
        let masked = plan.masked && !plan.kind.reads_mask_operand();
        let float = plan.kind.is_float_arithmetic();
        let saturates = plan.kind.saturates();
        // A slide towards higher elements keeps the lowest ones, and a prefix
        // count starts with the elements that count.
        let needs_elements = matches!(plan.kind, Kind::SlideUp(amount) if amount != 0)
            || matches!(plan.kind, Kind::SlideBy(true) | Kind::PrefixCount);

        if plan.kind.uses_fixed_rounding() && work.rounding == FixedRounding::NearestUp {
            self.select_rounding(work)?;
        }
        let active = move |e: &mut Self| {
            if float {
                e.lower_active_floats(work, masked)
            } else {
                e.lower_active_registers(&work, masked)
            }
        };
        if !full || needs_elements {
            return active(self);
        }
        if masked {
            // These need the bits of the elements in an integer register.
            let needs_bits = saturates || plan.kind == Kind::SlideOne(true) || most > 64;
            if needs_bits {
                return active(self);
            }
            let whole = move |e: &mut Self| {
                e.state.lanes_from_mask = true;
                active(e)?;
                e.state.lanes_from_mask = false;
                Ok(())
            };
            return self.lower_lengths(&work, whole, active);
        }
        let whole = move |e: &mut Self| {
            if float {
                e.lower_all_floats(work)
            } else {
                e.lower_all_registers(&work)
            }
        };
        self.lower_lengths(&work, whole, active)
    }

    /// Compile `whole` for the largest `vl` and `partial` for all others, with
    /// the main path for `whole`.
    pub(super) fn lower_lengths(
        &mut self,
        work: &Work<'a>,
        whole: impl FnOnce(&mut Self) -> Result<(), LowerError>,
        partial: impl FnOnce(&mut Self) -> Result<(), LowerError> + 'a,
    ) -> Result<(), LowerError> {
        let most = work.most();
        match self.state.facts.vl {
            Some(length) if u32::from(length) == most => return whole(self),
            Some(_) => return partial(self),
            None => {}
        }
        let done = work.done;
        let other = self.cold(move |e| {
            partial(e)?;
            e.m.jump(done);
            Ok(())
        });
        self.require_full_length(most, other)?;
        self.state.facts.vl = u8::try_from(most).ok();
        whole(self)?;
        self.state.facts.vl = None;
        Ok(())
    }

    /// Compute registers whose lanes are all active.
    fn lower_all_registers(&mut self, work: &Work<'a>) -> Result<(), LowerError> {
        let saturates = work.plan.kind.saturates();
        self.prepare_scalar(work)?;
        if saturates {
            self.start_saturation(work.most(), false);
        }
        for i in 0..work.registers() {
            let vd = work.insn.rd + i as u8;
            let home = self.regions.vector_pins[usize::from(vd & 31)].unwrap_or(M::V3);
            self.compute(work, i, home)?;
            self.define_vector(vd, home);
        }
        if saturates {
            self.finish_saturation(work.most(), false)?;
        }
        self.finish_vector()
    }

    /// Compute registers of floating-point results whose lanes are all active.
    fn lower_all_floats(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        let kind = work.plan.kind;
        let registers = work.registers();
        self.prepare_scalar(&work)?;
        if matches!(kind, Kind::FloatWiden(_)) && work.has_scalar() {
            let size = float_size(work.bits());
            self.m.float_widen(size, false, M::V1, M::V1);
        }
        // Pairs share the check for NaNs or for underflows.
        let checked = !M::CANONICAL_NANS || (M::EARLY_UNDERFLOW && kind.may_underflow());
        let paired = if kind.keeps_float_format() && checked {
            registers & !1
        } else {
            0
        };
        for i in (0..paired).step_by(2) {
            self.write_float_registers(work, i, 2)?;
        }
        for i in paired..registers {
            self.write_floats(work, i)?;
        }
        self.finish_vector()
    }

    /// Compute every register and merge its active elements.
    fn lower_active_registers(&mut self, work: &Work<'a>, masked: bool) -> Result<(), LowerError> {
        let bits = work.result_bits();
        let lanes = 128 / bits;
        let saturates = work.plan.kind.saturates();
        let takes_scalar = work.plan.kind == Kind::SlideOne(true);
        self.prepare_scalar(work)?;
        if !self.state.lanes_from_mask {
            self.active_elements(work.most(), masked)?;
        }
        match work.plan.kind {
            Kind::SlideUp(amount) => {
                let below = 1u64
                    .checked_shl(amount)
                    .map_or(u64::MAX, |bit| bit.wrapping_sub(1));
                self.m.alu_imm(Alu::And, true, M::T0, M::T0, !below as i64);
            }
            Kind::SlideBy(true) => self.exclude_elements_below_slide(work)?,
            Kind::PrefixCount => self.start_prefix_count(work),
            // The scalar becomes the last element below `vl`. Without such an
            // element nothing is written.
            Kind::SlideOne(true) if work.most() <= 64 => {
                let vl = self.value(csr(0xc20), M::T1)?;
                self.m.alu_imm(Alu::Sub, true, M::T1, vl, 1);
                self.m.imm(M::T2, 1);
                self.m.shift(Shift::Shl, true, M::T2, M::T2, M::T1);
            }
            _ if saturates => self.start_saturation(work.most(), true),
            _ => {}
        }
        for i in 0..work.registers() {
            let vd = work.insn.rd + i as u8;
            self.compute(work, i, M::V3)?;
            if takes_scalar {
                if work.most() <= 64 {
                    self.lanes_of_bits(bits, M::V2, M::T2, i * lanes);
                } else {
                    // `T2` describes the upper active elements.
                    self.last_element_lanes(i)?;
                }
                self.m.vselect(M::V3, M::V2, M::V1, M::V3);
            }
            self.active_lanes(bits, M::V2, i);
            let old = self.vector_operand(vd, M::V0);
            self.m.vselect(M::V3, M::V2, M::V3, old);
            self.define_vector(vd, M::V3);
        }
        if saturates {
            self.finish_saturation(work.most(), true)?;
        }
        self.finish_vector()
    }

    /// Compute destination register `i` in `out`, the last register it changes.
    /// Uses `V0` to `V3` and `T1`, keeps the shared operand in `V1` and
    /// preserves `T0`.
    fn compute(&mut self, work: &Work<'a>, i: u32, out: Simd) -> Result<(), LowerError> {
        let insn = work.insn;
        let bits = work.bits();
        let at = |base: u8, offset: u32| base + offset as u8;
        match work.plan.kind {
            Kind::Binary(lane, reversed) => {
                let a = self.vector_operand(at(insn.rs2, i), M::V0);
                let b = self.second_operand(work, i);
                if reversed {
                    self.m.lanes(lane, bits, out, b, a);
                } else {
                    self.m.lanes(lane, bits, out, a, b);
                }
            }
            Kind::MulAdd(negated, product_has_vd) => {
                let source = self.vector_operand(at(insn.rs2, i), M::V0);
                let old = self.vector_operand(at(insn.rd, i), M::V2);
                let multiplier = self.second_operand(work, i);
                let (factor, addend) = if product_has_vd {
                    (old, source)
                } else {
                    (source, old)
                };
                self.m
                    .lanes_mul_add(negated, bits, out, multiplier, factor, addend);
            }
            Kind::Shift(op) => {
                let a = self.vector_operand(at(insn.rs2, i), M::V0);
                if funct3(&insn) == 3 {
                    let amount = u32::from(insn.rs1) & (bits - 1);
                    self.m.lanes_shift_imm(op, bits, out, a, amount);
                } else {
                    let b = self.second_operand(work, i);
                    self.m.lanes_shift(op, bits, out, a, b);
                }
            }
            Kind::Merge => {
                self.mask_operand(bits, i, M::V2);
                let a = self.vector_operand(at(insn.rs2, i), M::V0);
                let b = self.second_operand(work, i);
                self.m.vselect(M::V2, M::V2, b, a);
                self.m.vmov(out, M::V2);
            }
            Kind::Move => {
                let b = self.second_operand(work, i);
                self.m.vmov(out, b);
            }
            Kind::ElementNumbers => {
                let table = &ELEMENT_NUMBERS.0[bits.trailing_zeros() as usize - 3];
                self.m.imm(M::T1, table.as_ptr() as u64);
                self.m.fload(M::V0, M::T1, 0, 16);
                self.m.imm(M::T1, u64::from(i * (128 / bits)));
                self.m.splat_gpr(bits, M::V2, M::T1);
                self.m.lanes(Lane::Add, bits, out, M::V0, M::V2);
            }
            Kind::FloatSign(invert, xor) => {
                let a = self.vector_operand(at(insn.rs2, i), M::V0);
                let b = self.second_operand(work, i);
                self.m.splat_constant(bits, M::V2, 1 << (bits - 1));
                self.compute_signs(invert, xor, out, a, b);
            }
            Kind::FloatClass => {
                let a = self.vector_operand(at(insn.rs2, i), M::V0);
                self.compute_classes(bits, out, a);
            }
            Kind::SlideDown(amount) => {
                let shift = amount * bits / 8;
                let group = work.most() * bits / 8;
                if group < 16 {
                    self.slide_fraction_down(insn.rs2, group, shift, out);
                    return Ok(());
                }
                let (skip, rest) = (i + shift / 16, shift % 16);
                let low = self.source_or_zero(work, skip, M::V0);
                if rest == 0 {
                    self.m.vmov(out, low);
                } else {
                    let high = self.source_or_zero(work, skip + 1, M::V2);
                    self.m.extract_bytes(out, low, high, rest);
                }
            }
            Kind::SlideUp(amount) => {
                let shift = amount * bits / 8;
                let (skip, rest) = (shift / 16, shift % 16);
                let high = match i.checked_sub(skip) {
                    Some(n) => self.source_or_zero(work, n, M::V0),
                    None => self.source_or_zero(work, u32::MAX, M::V0),
                };
                if rest == 0 {
                    self.m.vmov(out, high);
                } else {
                    let below = i.checked_sub(skip + 1).unwrap_or(u32::MAX);
                    let low = self.source_or_zero(work, below, M::V2);
                    self.m.extract_bytes(out, low, high, 16 - rest);
                }
            }
            Kind::SlideOne(down) => {
                let a = self.vector_operand(at(insn.rs2, i), M::V0);
                let size = bits / 8;
                if down {
                    let high = if i + 1 == work.registers() {
                        M::V1
                    } else {
                        self.vector_operand(at(insn.rs2, i + 1), M::V2)
                    };
                    self.m.extract_bytes(out, a, high, size);
                } else {
                    let low = if i == 0 {
                        M::V1
                    } else {
                        self.vector_operand(at(insn.rs2, i - 1), M::V2)
                    };
                    self.m.extract_bytes(out, low, a, 16 - size);
                }
            }
            Kind::Extend(signed, factor) => {
                let source = self.vector_operand(at(insn.rs2, i / factor), M::V0);
                let part = i % factor;
                let mut value = source;
                let mut step = factor / 2;
                while step != 1 {
                    let high = part & step != 0;
                    self.m.widen(bits / (2 * step), signed, high, M::V0, value);
                    value = M::V0;
                    step /= 2;
                }
                self.m.widen(bits / 2, signed, part & 1 == 1, out, value);
            }
            Kind::WidenBinary(lane, signed, wide_first) => {
                let high = i % 2 == 1;
                let a = if wide_first {
                    self.vector_operand(at(insn.rs2, i), M::V0)
                } else {
                    let source = self.vector_operand(at(insn.rs2, i / 2), M::V0);
                    self.m.widen(bits, signed, high, M::V0, source);
                    M::V0
                };
                let b = if work.has_scalar() {
                    M::V1
                } else {
                    let source = self.vector_operand(at(insn.rs1, i / 2), M::V2);
                    self.m.widen(bits, signed, high, M::V2, source);
                    M::V2
                };
                self.m.lanes(lane, 2 * bits, out, a, b);
            }
            Kind::WidenMul(signed, accumulate) => {
                let high = i % 2 == 1;
                let a = self.vector_operand(at(insn.rs2, i / 2), M::V0);
                let b = if work.has_scalar() {
                    M::V1
                } else {
                    self.vector_operand(at(insn.rs1, i / 2), M::V2)
                };
                if accumulate {
                    self.m.widen_mul(bits, signed, high, M::V0, a, b);
                    let vd = self.vector_operand(at(insn.rd, i), M::V2);
                    self.m.lanes(Lane::Add, 2 * bits, out, vd, M::V0);
                } else {
                    self.m.widen_mul(bits, signed, high, out, a, b);
                }
            }
            Kind::NarrowShift(op) => self.compute_narrowed(work, op, i, out)?,
            Kind::Gather | Kind::GatherHalf => self.compute_gathered(work, i, out),
            Kind::SlideBy(up) => self.compute_slide(work, up, i, out),
            Kind::PrefixCount => self.compute_prefix_count(work, i, out),
            _ => self.compute_fixed(work, i, out)?,
        }
        Ok(())
    }

    /// Move the low `group` bytes of register `n` down by `shift` bytes. The
    /// bytes of the register above a fractional group are not elements, so
    /// zeros move in.
    fn slide_fraction_down(&mut self, n: u8, group: u32, shift: u32, out: Simd) {
        self.m.vzero(M::V2);
        if shift >= group {
            self.m.vmov(out, M::V2);
            return;
        }
        let source = self.vector_operand(n, M::V0);
        self.m.extract_bytes(M::V0, M::V2, source, group);
        self.m.extract_bytes(out, M::V0, M::V2, 16 - group + shift);
    }

    fn compute_narrowed(
        &mut self,
        work: &Work<'a>,
        op: Shift,
        i: u32,
        out: Simd,
    ) -> Result<(), LowerError> {
        let insn = work.insn;
        let bits = work.bits();
        let fractional = work.most() * bits < 128;
        for (part, scratch) in [(0, M::V0), (1, M::V2)] {
            if part == 1 && fractional {
                self.m.vmov(M::V2, M::V0);
                break;
            }
            let a = self.vector_operand(insn.rs2 + (2 * i + part) as u8, scratch);
            if funct3(&insn) == 3 {
                let amount = u32::from(insn.rs1) & (2 * bits - 1);
                self.m.lanes_shift_imm(op, 2 * bits, scratch, a, amount);
            } else if work.has_scalar() {
                self.m.lanes_shift(op, 2 * bits, scratch, a, M::V1);
            } else {
                // Shift amounts are single-width elements of vs1.
                let amounts = self.vector_operand(insn.rs1 + i as u8, M::V1);
                self.m.widen(bits, false, part == 1, M::V1, amounts);
                self.m.lanes_shift(op, 2 * bits, scratch, a, M::V1);
            }
        }
        self.m.narrow(bits, out, M::V0, M::V2);
        Ok(())
    }

    /// `out` = magnitude of `a` with the sign `b` selects. `V2` holds the sign
    /// bit of every lane.
    fn compute_signs(&mut self, invert: bool, xor: bool, out: Simd, a: Simd, b: Simd) {
        if xor {
            self.m.lanes(Lane::And, 64, M::V2, b, M::V2);
            self.m.lanes(Lane::Xor, 64, out, a, M::V2);
            return;
        }
        // Differences in the sign bit are applied to `a`.
        self.m.lanes(Lane::Xor, 64, M::V3, a, b);
        if invert {
            self.m.lanes(Lane::AndNot, 64, M::V3, M::V2, M::V3);
        } else {
            self.m.lanes(Lane::And, 64, M::V3, M::V3, M::V2);
        }
        self.m.lanes(Lane::Xor, 64, out, a, M::V3);
    }

    /// Register `i` of the operand next to `vs2`: the shared scalar or `vs1`.
    pub(super) fn second_operand(&mut self, work: &Work<'a>, i: u32) -> Simd {
        if work.has_scalar() {
            M::V1
        } else {
            self.vector_operand(work.insn.rs1 + i as u8, M::V1)
        }
    }

    /// Register `n` of the `vs2` group, or zero beyond it.
    fn source_or_zero(&mut self, work: &Work<'a>, n: u32, scratch: Simd) -> Simd {
        if n < group_registers(work.plan.vtype) {
            self.vector_operand(work.insn.rs2 + n as u8, scratch)
        } else {
            self.m.vzero(scratch);
            scratch
        }
    }

    /// Send the instruction to the runtime when `frm` is not usable. Every
    /// floating-point encoding is illegal with a reserved mode, even one that
    /// does not round. Most regions that do not write `frm` have checked it at
    /// their entry.
    fn require_rounding_mode(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        let kind = work.plan.kind;
        let uses_host_mode = match kind {
            Kind::FloatToInteger(_, truncate) => self.conversion_round(truncate) == Round::Current,
            _ => kind.rounds(),
        };
        let mut largest = 4;
        if uses_host_mode {
            self.settle_rounding();
            // The host has no ties away from zero. It rounds to nearest then,
            // and estimates that overflow are the same in both modes.
            if !matches!(kind, Kind::FloatEstimate(_)) {
                largest = 3;
            }
        }
        if self.rounding_is_usable(largest) {
            return Ok(());
        }
        let Some(fcsr) = self.regions.int_pins[FCSR] else {
            return unsupported("vector arithmetic without a pinned fcsr");
        };
        let slow = self.runtime_path(work, 0);
        self.require_mode(fcsr, largest == 4, slow);
        Ok(())
    }

    /// Compute the active elements of a floating-point instruction and merge
    /// them into the destination.
    fn lower_active_floats(&mut self, work: Work<'a>, masked: bool) -> Result<(), LowerError> {
        let bits = work.result_bits();
        let lanes = 128 / bits;
        self.prepare_scalar(&work)?;
        // The mask changes `V1`, and a register that is not NaN-boxed does not
        // contain the operand.
        let keeps_scalar = work.has_scalar() && work.registers() > 1;
        // Calls do not use the slot of a scratch register.
        let slot = frame::SIMD + i32::from(M::V1) * 16;
        if keeps_scalar {
            self.m.fstore(M::V1, M::FRAME, slot, 16);
        }
        if !self.state.lanes_from_mask {
            self.active_elements(work.most(), masked)?;
        }
        for i in 0..work.registers() {
            let vd = work.insn.rd + i as u8;
            let slow = self.float_runtime_path(work, i * lanes);
            if i != 0 && keeps_scalar {
                self.m.fload(M::V1, M::FRAME, slot, 16);
            }
            self.active_lanes(bits, M::V2, i);
            self.compute_floats(&work, i, true, slow)?;
            let old = self.vector_operand(vd, M::V0);
            self.m.vselect(M::V3, M::V2, M::V3, old);
            self.define_vector(vd, M::V3);
            self.note_vector_flags();
        }
        self.finish_vector()
    }

    /// [`Self::runtime_path`] for the results that the host cannot complete, or
    /// the end of the instruction when it completes every result.
    fn float_runtime_path(&mut self, work: Work<'a>, element: u32) -> Label {
        let kind = work.plan.kind;
        let underflow = M::EARLY_UNDERFLOW && kind.may_underflow();
        let half_to_odd = matches!(kind, Kind::FloatNarrow(true)) && work.bits() == 16;
        if !underflow && !half_to_odd {
            return work.done;
        }
        self.runtime_path(work, element)
    }

    /// Compute register `i` of a floating-point instruction in `V3`. A result
    /// that may need another flag or a canonical NaN continues at `slow`, which
    /// repeats the instruction from the first element of this register.
    ///
    /// With `masked` only the lanes selected by `V2` count. The operands of the
    /// other lanes become 0, or 1 for a divisor, so they raise no flag. Changes
    /// `V0` and `V1`. A shared scalar operand stays in `V1` without `masked`.
    fn compute_floats(
        &mut self,
        work: &Work<'a>,
        i: u32,
        masked: bool,
        slow: Label,
    ) -> Result<(), LowerError> {
        match work.plan.kind {
            Kind::FloatWiden(form) => {
                self.compute_widened_floats(work, form, i, masked);
                return Ok(());
            }
            Kind::FloatNarrow(odd) => {
                self.compute_narrowed_floats(work, odd, i, masked, slow);
                return Ok(());
            }
            Kind::FloatEstimate(root) => {
                self.compute_estimates(work, root, i, masked);
                return Ok(());
            }
            Kind::FloatToInteger(signed, truncate) => {
                self.compute_integers(work, [signed, truncate], i, masked);
                return Ok(());
            }
            Kind::IntegerToFloat(signed) => {
                self.compute_floats_from_integers(work, signed, i, masked);
                return Ok(());
            }
            _ => {}
        }
        let size = float_size(work.bits());
        match work.plan.kind {
            Kind::FloatBinary(op @ (Farith::Min | Farith::Max), _) => {
                let a = self.float_register(work.insn.rs2 + i as u8, masked, M::V0);
                let b = self.second_float(work, i, masked);
                self.float_extremum(op, size, M::V3, a, b);
            }
            kind => {
                self.apply_floats(work, i, masked, M::V3)?;
                if kind.may_underflow() {
                    self.complete_underflow(size, masked, slow);
                }
                let work = *work;
                self.canonicalize_lanes(size, vec![M::V3], move |e| {
                    e.raise_invalid_factors(&work, i, masked);
                });
            }
        }
        Ok(())
    }

    /// `out` = result register `i` of an operation on lanes of one format,
    /// under the rules of `compute_floats`.
    fn apply_floats(
        &mut self,
        work: &Work<'a>,
        i: u32,
        masked: bool,
        out: Simd,
    ) -> Result<(), LowerError> {
        let size = float_size(work.bits());
        let vd = work.insn.rd + i as u8;
        let vs2 = work.insn.rs2 + i as u8;
        match work.plan.kind {
            Kind::FloatBinary(Farith::Div, reversed) if masked => {
                let (a, b) = if reversed {
                    let divisor = self.vector_operand(vs2, M::V0);
                    let b = self.active_divisor(size, divisor, M::V0);
                    (self.second_float(work, i, true), b)
                } else {
                    let divisor = self.second_operand(work, i);
                    let b = self.active_divisor(size, divisor, M::V1);
                    (self.float_register(vs2, true, M::V0), b)
                };
                self.m.float_lanes(Farith::Div, size, out, a, b);
            }
            Kind::FloatBinary(op, reversed) => {
                let a = self.float_register(vs2, masked, M::V0);
                let b = self.second_float(work, i, masked);
                let (a, b) = if reversed { (b, a) } else { (a, b) };
                self.m.float_lanes(op, size, out, a, b);
            }
            Kind::FloatMulAdd(product, addend, product_has_vd) => {
                let (factor, term) = if product_has_vd { (vd, vs2) } else { (vs2, vd) };
                let a = self.float_register(factor, masked, M::V0);
                let b = self.second_float(work, i, masked);
                let c = self.float_register(term, masked, out);
                self.m.float_lanes_fma(size, product, addend, out, a, b, c);
            }
            Kind::FloatRoot => {
                let a = self.float_register(vs2, masked, M::V0);
                self.m.float_lanes_sqrt(size, out, a);
            }
            other => return unsupported(format_args!("vector arithmetic {other:?}")),
        }
        Ok(())
    }

    /// Compute the complete result register `i` and write it.
    fn write_floats(&mut self, work: Work<'a>, i: u32) -> Result<(), LowerError> {
        let kind = work.plan.kind;
        if kind.keeps_float_format() {
            return self.write_float_registers(work, i, 1);
        }
        let slow = self.float_runtime_path(work, i * (128 / work.result_bits()));
        self.compute_floats(&work, i, false, slow)?;
        self.define_vector(work.insn.rd + i as u8, M::V3);
        self.note_vector_flags();
        Ok(())
    }

    /// Compute one or two complete result registers from `first` with one check
    /// and write them.
    fn write_float_registers(
        &mut self,
        work: Work<'a>,
        first: u32,
        count: usize,
    ) -> Result<(), LowerError> {
        let size = float_size(work.bits());
        let may_repeat = M::EARLY_UNDERFLOW && work.plan.kind.may_underflow();
        // The operation may replace an operand that nothing reads again.
        let in_place = !may_repeat
            && match work.plan.kind {
                Kind::FloatMulAdd(_, _, product_has_vd) => {
                    let vd = work.insn.rd;
                    !product_has_vd
                        && vd != work.insn.rs2
                        && (work.has_scalar() || vd != work.insn.rs1)
                }
                _ => true,
            };
        let slow = self.float_runtime_path(work, first * (128 / work.result_bits()));
        let registers = first..first + count as u32;
        let mut results = vec![M::V2, M::V3].split_off(2 - count);
        for (i, out) in registers.clone().zip(&mut results) {
            let vd = work.insn.rd + i as u8;
            if in_place && let Some(home) = self.regions.vector_pins[usize::from(vd & 31)] {
                *out = home;
            }
            self.apply_floats(&work, i, false, *out)?;
        }
        if may_repeat {
            self.record_tiny_results(size, results.clone(), slow);
        }
        let computed = registers.clone();
        self.canonicalize_lanes(size, results.clone(), move |e| {
            for i in computed {
                e.raise_invalid_factors(&work, i, false);
            }
        });
        for (i, result) in registers.zip(results) {
            self.define_vector(work.insn.rd + i as u8, result);
        }
        self.note_vector_flags();
        Ok(())
    }

    /// Replace the NaNs in one or two registers with results by the canonical
    /// one. `prepare` runs before that if there is a NaN and must not change
    /// the results.
    pub(super) fn canonicalize_lanes(
        &mut self,
        size: Fsz,
        values: Vec<Simd>,
        prepare: impl FnOnce(&mut Self) + 'a,
    ) {
        if M::CANONICAL_NANS {
            return;
        }
        let ready = self.m.new_label();
        let results = values.clone();
        let nan = self.cold(move |e| {
            prepare(e);
            for value in results {
                e.m.canonicalize_lanes(size, value);
            }
            e.m.jump(ready);
            Ok(())
        });
        self.m.jump_if_nan_results(size, &values, nan);
        self.m.bind(ready);
    }

    /// Raise invalid when register `i` of a fused operation multiplies an
    /// infinity by zero. Its destination may already hold the result unless it
    /// is a factor. Changes `V0`, and `V1` as [`Self::second_float`] does.
    fn raise_invalid_factors(&mut self, work: &Work<'a>, i: u32, masked: bool) {
        let Kind::FloatMulAdd(_, _, product_has_vd) = work.plan.kind else {
            return;
        };
        let factor = if product_has_vd {
            work.insn.rd
        } else {
            work.insn.rs2
        };
        let a = self.float_register(factor + i as u8, masked, M::V0);
        let b = self.second_float(work, i, masked);
        self.m
            .raise_invalid_products(float_size(work.bits()), a, b, M::V0);
    }

    /// `out` = lanewise minimum or maximum by the rules of RISC-V.
    pub(super) fn float_extremum(&mut self, op: Farith, size: Fsz, out: Simd, a: Simd, b: Simd) {
        if M::CANONICAL_NANS {
            self.m.float_lanes_extremum(op, size, out, a, b);
            return;
        }
        let ready = self.m.new_label();
        let special = self.cold(move |e| {
            e.m.float_lanes_extremum(op, size, out, a, b);
            e.m.jump(ready);
            Ok(())
        });
        self.m.jump_if_nan_lanes(size, a, b, special);
        self.m.float_lanes(op, size, out, a, b);
        self.m.bind(ready);
    }

    /// Vector register `n`. With `masked` the result is in `scratch` and has 0
    /// in the lanes `V2` does not select.
    fn float_register(&mut self, n: u8, masked: bool, scratch: Simd) -> Simd {
        let value = self.vector_operand(n, scratch);
        self.selected_lanes(masked.then_some(M::V2), value, scratch)
    }

    /// Register `i` of the second operand under the rules of
    /// [`Self::float_register`].
    fn second_float(&mut self, work: &Work<'a>, i: u32, masked: bool) -> Simd {
        let value = self.second_operand(work, i);
        self.selected_lanes(masked.then_some(M::V2), value, M::V1)
    }

    /// `value`, or a copy in `out` with 0 in the lanes `mask` does not select.
    pub(super) fn selected_lanes(&mut self, mask: Option<Simd>, value: Simd, out: Simd) -> Simd {
        let Some(mask) = mask else {
            return value;
        };
        self.m.lanes(Lane::And, 64, out, value, mask);
        out
    }

    /// `out` = `divisor` with 1 in the lanes `V2` does not select. Changes `V3`.
    fn active_divisor(&mut self, size: Fsz, divisor: Simd, out: Simd) -> Simd {
        self.m.splat_constant(size.bits(), M::V3, one(size));
        self.m.vselect(out, M::V2, divisor, M::V3);
        out
    }

    /// Complete the underflow flag of the results in `V3`. A host with
    /// [`Masm::EARLY_UNDERFLOW`] may leave that to the runtime at `slow`.
    /// Changes `V0`.
    pub(super) fn complete_underflow(&mut self, size: Fsz, masked: bool, slow: Label) {
        if !M::EARLY_UNDERFLOW {
            return;
        }
        if masked {
            // The results of 0 in the other lanes would not pass the check.
            let two = match size {
                Fsz::D => 2f64.to_bits(),
                Fsz::S => u64::from(2f32.to_bits()),
                Fsz::H => 0x4000,
            };
            self.m.splat_constant(size.bits(), M::V0, two);
            self.m.vselect(M::V3, M::V2, M::V3, M::V0);
        }
        self.record_tiny_results(size, vec![M::V3], slow);
    }

    /// Add the underflow flag for the results in one or two registers. The host
    /// also reports an underflow for a result that rounding has raised to a
    /// normal number, which is one in RISC-V if a number of the same precision
    /// is between the exact result and that number. The runtime decides that at
    /// `slow`. Changes `V0`.
    fn record_tiny_results(&mut self, size: Fsz, values: Vec<Simd>, slow: Label) {
        let accept = self.m.new_label();
        let results = values.clone();
        let tiny = self.cold(move |e| {
            e.accept_known_underflow(accept);
            e.m.jump_if_least_lanes(size, &results, M::V0, slow);
            e.record_underflow();
            e.m.jump(accept);
            Ok(())
        });
        self.m.jump_if_tiny_lanes(size, &values, M::V0, tiny);
        self.m.bind(accept);
    }

    pub(super) fn note_vector_flags(&mut self) {
        if self.regions.int_pins[FCSR].is_some() {
            self.state.dirty.g |= 1 << FCSR;
        }
    }

    /// Run a reduction in the form for all elements when `vl` allows it. The
    /// other form replaces inactive elements with the identity.
    fn lower_reduction(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        let active = move |e: &mut Self| {
            e.reduce_active(work)?;
            e.finish_vector()
        };
        if work.plan.masked || !work.fills_registers() {
            return active(self);
        }
        let whole = move |e: &mut Self| {
            e.reduce(work, false)?;
            e.finish_vector()
        };
        self.lower_lengths(&work, whole, active)
    }

    fn reduce_active(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        self.skip_without_elements(&work)?;
        self.active_elements(work.most(), work.plan.masked)?;
        if work.plan.masked && is_float(&work.insn) {
            // Without an active element the result is a copy that raises no
            // flag, even if it is a signaling NaN.
            let copy = self.cold(move |e| {
                let widens = work.plan.kind == Kind::FloatWidenSum;
                let bits = work.bits() * if widens { 2 } else { 1 };
                let seed = e.vector_operand(work.insn.rs1, M::V1);
                e.insert_element(bits, work.insn.rd, seed);
                e.m.jump(work.done);
                Ok(())
            });
            self.m.cmp_imm(true, M::T0, 0);
            self.m.jump_if(Cc::Eq, copy);
        }
        self.reduce(work, true)
    }

    fn reduce(&mut self, work: Work<'a>, masked: bool) -> Result<(), LowerError> {
        match work.plan.kind {
            Kind::Reduce(lane) => self.reduce_integers(&work, lane, masked),
            Kind::WidenSum(signed) => self.reduce_widened_integers(&work, signed, masked),
            Kind::FloatSum => self.reduce_floats(work, masked)?,
            Kind::FloatWidenSum => self.reduce_widened_floats(work, masked)?,
            Kind::FloatExtremum(op) => self.reduce_float_extremum(work, op, masked),
            other => return unsupported(format_args!("vector reduction {other:?}")),
        }
        Ok(())
    }

    /// Continue after the instruction when `vl` is 0, which leaves element 0 of
    /// the destination unchanged.
    fn skip_without_elements(&mut self, work: &Work<'a>) -> Result<(), LowerError> {
        if self.state.facts.vl.unwrap_or(0) == 0 {
            let vl = self.value(csr(0xc20), M::T0)?;
            self.m.cmp_imm(true, vl, 0);
            self.m.jump_if(Cc::Eq, work.done);
        }
        Ok(())
    }

    fn reduce_integers(&mut self, work: &Work<'a>, lane: Lane, masked: bool) {
        let bits = work.bits();
        if masked {
            let ones = u64::MAX >> (64 - bits);
            let identity = match lane {
                Lane::And | Lane::MinU => ones,
                Lane::MinS => ones >> 1,
                Lane::MaxS => (ones >> 1) + 1,
                _ => 0,
            };
            self.m.splat_constant(bits, M::V1, identity);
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
                self.m.lanes(lane, bits, M::V0, M::V0, value);
            }
        }
        if lane == Lane::Add {
            self.m.reduce_add(bits, M::V0, M::V0);
        } else {
            let mut distance = 8;
            while distance * 8 >= bits {
                self.m.extract_bytes(M::V1, M::V0, M::V0, distance);
                self.m.lanes(lane, bits, M::V0, M::V0, M::V1);
                distance /= 2;
            }
        }
        let seed = self.vector_operand(work.insn.rs1, M::V1);
        self.m.lanes(lane, bits, M::V0, M::V0, seed);
        self.insert_element(bits, work.insn.rd, M::V0);
    }

    /// Replace element 0 of `vd`.
    pub(super) fn insert_element(&mut self, bits: u32, vd: u8, value: Simd) {
        let old = self.vector_operand(vd, M::V3);
        self.m.insert_low(bits, old, value);
        self.define_vector(vd, old);
    }

    /// Add the elements in order.
    fn reduce_floats(&mut self, work: Work<'a>, masked: bool) -> Result<(), LowerError> {
        let bits = work.bits();
        let size = float_size(bits);
        self.start_float_sum(&work, masked)?;
        let seed = self.vector_operand(work.insn.rs1, M::V2);
        self.m.vmov(M::V2, seed);
        let lanes = 128 / bits;
        for i in 0..work.registers() {
            let mut source = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
            if masked {
                self.active_lanes(bits, M::V3, i);
                self.m.splat_gpr(bits, M::V1, M::T2);
                self.m.vselect(M::V0, M::V3, source, M::V1);
                source = M::V0;
            }
            self.m.farith(Farith::Add, size, M::V2, M::V2, source);
            for lane in 1..lanes {
                self.m.extract_bytes(M::V1, source, source, lane * bits / 8);
                self.m.farith(Farith::Add, size, M::V2, M::V2, M::V1);
            }
        }
        self.canonicalize(size, M::V2);
        self.insert_element(bits, work.insn.rd, M::V2);
        self.note_vector_flags();
        Ok(())
    }

    /// Moves between element 0 and scalar registers.
    fn lower_element_move(&mut self, work: &Work<'a>) -> Result<(), LowerError> {
        let bits = work.bits();
        let insn = work.insn;
        match work.plan.kind {
            Kind::ToInteger => {
                let source = self.vector_operand(insn.rs2, M::V0);
                self.m.extract_lane(bits, M::T0, source, 0);
                if bits < 64 {
                    self.m.extend(M::T0, M::T0, bits, true);
                }
                if work.xlen == 32 {
                    self.m.mov_w(false, M::T0, M::T0);
                }
                let rd = VReg::Arch(ArchReg::RiscV(RiscVReg::X(insn.rd)));
                self.define(rd, M::T0)?;
            }
            Kind::ToFloat => {
                let source = self.vector_operand(insn.rs2, M::V0);
                self.m.extract_lane(bits, M::T0, source, 0);
                if bits < 64 {
                    // NaN-box the number.
                    let ones = u64::MAX << bits;
                    self.m.alu_imm(Alu::Or, true, M::T0, M::T0, ones as i64);
                }
                let fd = VReg::Arch(ArchReg::RiscV(RiscVReg::F(insn.rd)));
                self.define(fd, M::T0)?;
            }
            Kind::FromInteger | Kind::FromFloat => {
                let value = if work.plan.kind == Kind::FromFloat {
                    self.prepare_float_scalar(work);
                    M::V1
                } else {
                    let source = work.state.x_srcs[usize::from(insn.rs1)];
                    let mut value = self.vector_source(source, insn.rs1)?;
                    if work.xlen == 32 && bits == 64 {
                        self.m.extend(M::T0, value, 32, true);
                        value = M::T0;
                    }
                    self.m.fmov_from_gpr(true, M::V1, value);
                    M::V1
                };
                self.skip_without_elements(work)?;
                self.insert_element(bits, insn.rd, value);
            }
            other => return unsupported(format_args!("vector element move {other:?}")),
        }
        self.finish_vector()
    }
}
