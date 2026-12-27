//! Comparisons, carries and other vector instructions on the bits of a mask.

use super::masm::{Alu, Cc, Fcmp, Lane, Masm, Shift, Unary};
use super::vector_plan::{Comparison, Kind, Work, float_size};
use super::{Engine, frame, unsupported};
use crate::ir::types::{ArchReg, RiscVReg, VReg};
use crate::lower::LowerError;

impl<'a, M: Masm> Engine<'a, M> {
    /// Comparisons write one bit per element.
    pub(super) fn lower_mask_result(&mut self, work: Work<'a>) -> Result<(), LowerError> {
        if let Kind::FloatCompare(op, swap, invert) = work.plan.kind {
            return self.lower_float_comparison(work, op, [swap, invert]);
        }
        let compare = move |e: &mut Self| e.compare_integers(&work);
        self.lower_lengths(&work, compare, compare)
    }

    fn compare_integers(&mut self, work: &Work<'a>) -> Result<(), LowerError> {
        let bits = work.bits();
        let most = work.most();
        self.prepare_scalar(work)?;
        // A carry changes `V2`.
        let in_lanes = !matches!(work.plan.kind, Kind::CarryOut(_)) && Self::adds_bits(work);
        self.start_mask_bits(in_lanes);
        for i in 0..work.registers() {
            let a = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
            let b = self.second_operand(work, i);
            let invert = match work.plan.kind {
                Kind::Compare(Comparison { lane, swap, invert }) => {
                    let (a, b) = if swap { (b, a) } else { (a, b) };
                    self.m.lanes(lane, bits, M::V3, a, b);
                    invert
                }
                Kind::CarryOut(subtract) => {
                    self.compute_carry(work, subtract, i, a, b);
                    false
                }
                other => return unsupported(format_args!("vector comparison {other:?}")),
            };
            self.append_mask_bits(bits, i, invert, in_lanes);
        }
        self.finish_mask_bits(bits, most, in_lanes);
        let masked = work.plan.masked && !work.plan.kind.reads_mask_operand();
        self.write_mask_bits(work.insn.rd, most, masked)?;
        self.finish_vector()
    }

    fn lower_float_comparison(
        &mut self,
        work: Work<'a>,
        op: Fcmp,
        form: [bool; 2],
    ) -> Result<(), LowerError> {
        let active = move |e: &mut Self| e.compare_floats(&work, op, form, true);
        if !work.fills_registers() {
            return active(self);
        }
        let whole = move |e: &mut Self| {
            let masked = work.plan.masked;
            e.state.lanes_from_mask = masked;
            e.compare_floats(&work, op, form, masked)?;
            e.state.lanes_from_mask = false;
            Ok(())
        };
        self.lower_lengths(&work, whole, active)
    }

    /// With `partial` the elements that are not active are compared as 0, which
    /// raises no flag.
    fn compare_floats(
        &mut self,
        work: &Work<'a>,
        op: Fcmp,
        [swap, invert]: [bool; 2],
        partial: bool,
    ) -> Result<(), LowerError> {
        let bits = work.bits();
        let size = float_size(bits);
        let most = work.most();
        let masked = work.plan.masked;
        self.prepare_scalar(work)?;
        // At most 64 elements have 16 bits, so `T0` describes all of them.
        let has_bits = partial && !self.state.lanes_from_mask;
        if has_bits {
            self.active_elements(most, masked)?;
        }
        let in_lanes = !partial && Self::adds_bits(work);
        self.start_mask_bits(in_lanes);
        for i in 0..work.registers() {
            let mut a = self.vector_operand(work.insn.rs2 + i as u8, M::V0);
            let mut b = self.second_operand(work, i);
            if partial {
                self.active_lanes(bits, M::V2, i);
                a = self.selected_lanes(Some(M::V2), a, M::V0);
                b = self.selected_lanes(Some(M::V2), b, M::V3);
            }
            let (a, b) = if swap { (b, a) } else { (a, b) };
            self.m.float_lanes_compare(op, size, M::V3, a, b);
            self.append_mask_bits(bits, i, invert, in_lanes);
        }
        self.finish_mask_bits(bits, most, in_lanes);
        if has_bits {
            self.merge_mask_bits(work.insn.rd, most);
        } else {
            self.write_mask_bits(work.insn.rd, most, masked)?;
        }
        self.finish_vector()
    }

    /// Whether a sum of lanes collects the results of a comparison, which `V2`
    /// contains until then.
    fn adds_bits(work: &Work<'a>) -> bool {
        M::ADDS_LANES && work.bits() > 8 && work.registers() * 128 / work.bits() <= work.bits()
    }

    /// Prepare for [`Self::append_mask_bits`].
    fn start_mask_bits(&mut self, in_lanes: bool) {
        if !in_lanes {
            self.m.imm(M::T2, 0);
        }
    }

    /// Add the lane mask in `V3`, inverted if `invert` is set, to the result
    /// bits for register `i`, which are in `V2` with `in_lanes` and otherwise in
    /// `T2`. Changes `V0` and `T1`.
    fn append_mask_bits(&mut self, bits: u32, i: u32, invert: bool, in_lanes: bool) {
        let lanes = 128 / bits;
        if in_lanes {
            self.m.load_lane_weights(bits, M::V0, i * lanes);
            let select = if invert { Lane::AndNot } else { Lane::And };
            if i == 0 {
                self.m.lanes(select, 64, M::V2, M::V0, M::V3);
            } else {
                self.m.lanes(select, 64, M::V3, M::V0, M::V3);
                self.m.lanes(Lane::Or, 64, M::V2, M::V2, M::V3);
            }
            return;
        }
        self.m.lane_mask_to_gpr(bits, M::T1, M::V3);
        if invert {
            let all = (1u64 << lanes) - 1;
            self.m.alu_imm(Alu::Xor, true, M::T1, M::T1, all as i64);
        }
        let first = i * lanes % 64;
        if first != 0 {
            self.m.shift_imm(Shift::Shl, true, M::T1, M::T1, first);
        } else if i != 0 {
            // The first 64 bits are complete.
            self.m.store(M::T2, M::FRAME, frame::OUTGOING, 8);
            self.m.imm(M::T2, 0);
        }
        self.m.alu(Alu::Or, true, M::T2, M::T2, M::T1);
    }

    /// `V3` = the bits that [`Self::append_mask_bits`] collected.
    fn finish_mask_bits(&mut self, bits: u32, most: u32, in_lanes: bool) {
        if in_lanes {
            self.m.reduce_add(bits, M::V3, M::V2);
        } else if most > 64 {
            self.m.fload(M::V3, M::FRAME, frame::OUTGOING, 8);
            self.m.insert_lane(64, M::V3, 1, M::T2);
        } else {
            self.m.fmov_from_gpr(true, M::V3, M::T2);
        }
    }

    /// Replace the bits of `vd` for the active elements with those of `V3`.
    fn write_mask_bits(&mut self, vd: u8, most: u32, masked: bool) -> Result<(), LowerError> {
        let whole = self.state.facts.vl.map(u32::from) == Some(most);
        if !whole || (masked && most > 64) {
            self.active_elements(most, masked)?;
            self.merge_mask_bits(vd, most);
            return Ok(());
        }
        if !masked && most == 128 {
            self.define_vector(vd, M::V3);
            return Ok(());
        }
        if !masked && most >= 8 {
            let old = self.vector_operand(vd, M::V0);
            self.m.insert_low(most, old, M::V3);
            self.define_vector(vd, old);
            return Ok(());
        }
        self.m.imm(M::T0, u64::MAX >> (64 - most));
        self.m.fmov_from_gpr(true, M::V2, M::T0);
        if masked {
            let mask = self.vector_operand(0, M::V0);
            self.m.lanes(Lane::And, 64, M::V2, M::V2, mask);
        }
        self.merge_lanes(vd);
        Ok(())
    }

    /// Replace the bits of `vd` for the active elements in `T0` and `T2` with
    /// those of `V3`.
    pub(super) fn merge_mask_bits(&mut self, vd: u8, most: u32) {
        self.m.fmov_from_gpr(true, M::V2, M::T0);
        if most > 64 {
            self.m.insert_lane(64, M::V2, 1, M::T2);
        }
        self.merge_lanes(vd);
    }

    /// Replace the bits of `vd` that `V2` selects with those of `V3`.
    fn merge_lanes(&mut self, vd: u8) {
        let old = self.vector_operand(vd, M::V0);
        self.m.vselect(M::V3, M::V2, M::V3, old);
        self.define_vector(vd, M::V3);
    }

    pub(super) fn lower_mask_logic(
        &mut self,
        work: &Work<'a>,
        lane: Lane,
        [swap, invert]: [bool; 2],
    ) -> Result<(), LowerError> {
        let work = *work;
        let combine = move |e: &mut Self| {
            // vs2 & !vs1 and vs2 | !vs1 = !(vs1 & !vs2).
            let a = e.vector_operand(work.insn.rs2, M::V0);
            let b = e.vector_operand(work.insn.rs1, M::V1);
            let (a, b) = if swap { (b, a) } else { (a, b) };
            e.m.lanes(lane, 64, M::V3, a, b);
            if invert {
                e.m.splat_constant(64, M::V2, u64::MAX);
                e.m.lanes(Lane::Xor, 64, M::V3, M::V3, M::V2);
            }
            e.write_mask_bits(work.insn.rd, work.most(), false)?;
            e.finish_vector()
        };
        self.lower_lengths(&work, combine, combine)
    }

    /// `vcpop.m` and `vfirst.m`.
    pub(super) fn lower_mask_scan(&mut self, work: &Work<'a>) -> Result<(), LowerError> {
        self.active_elements(work.most(), work.plan.masked)?;
        let source = self.vector_operand(work.insn.rs2, M::V0);
        self.m.fmov_to_gpr(true, M::T1, source);
        self.m.alu(Alu::And, true, M::T0, M::T0, M::T1);
        let two_words = work.most() > 64;
        if two_words {
            self.m.extract_lane(64, M::T1, source, 1);
            self.m.alu(Alu::And, true, M::T2, M::T2, M::T1);
        }
        if work.plan.kind == Kind::Population {
            self.m.unary(Unary::Popcnt, true, M::T0, M::T0);
            if two_words {
                self.m.unary(Unary::Popcnt, true, M::T1, M::T2);
                self.m.alu(Alu::Add, true, M::T0, M::T0, M::T1);
            }
        } else {
            // `T2` = result without a bit in the first word.
            if two_words {
                self.m.unary(Unary::Ctz, true, M::T1, M::T2);
                self.m.alu_imm(Alu::Add, true, M::T1, M::T1, 64);
                self.m.cmp_imm(true, M::T2, 0);
                self.m.imm(M::T2, work.xlen_mask());
                self.m.select(Cc::Eq, M::T2, M::T2, M::T1);
            } else {
                self.m.imm(M::T2, work.xlen_mask());
            }
            self.m.unary(Unary::Ctz, true, M::T1, M::T0);
            self.m.cmp_imm(true, M::T0, 0);
            self.m.select(Cc::Eq, M::T0, M::T2, M::T1);
        }
        let rd = VReg::Arch(ArchReg::RiscV(RiscVReg::X(work.insn.rd)));
        self.define(rd, M::T0)?;
        self.finish_vector()
    }
}
