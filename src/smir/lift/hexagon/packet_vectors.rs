//! Buffer ordinary HVX results until packet end. A subsequent arithmetic
//! slot sees the original V and Q operands, even if a preceding instruction
//! wrote the same architectural register. Explicit forwarding is separate.
use super::*;
use crate::isa::hexagon::decode::VLoadMode;

/// A full HVX move is 32 words. The generic VMov width tops out at 512 bits.
/// Repeating the input of a lane OR preserves all 1024 bits without changing
/// USR or depending on any host-specific widening of a narrower move.
pub(super) fn vector_copy(dst: VReg, src: VReg) -> OpKind {
    OpKind::VLane {
        dst,
        src1: src,
        src2: src,
        elem: VecElementType::I32,
        lanes: 32,
        op: VLaneOp::Or,
        signed: false,
        set_ovf: false,
    }
}

fn copy(ops: &mut Vec<SmirOp>, pc: GuestAddr, dst: VReg, src: VReg) {
    let kind = if [dst, src]
        .iter()
        .any(|reg| matches!(reg, VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(_)))))
    {
        OpKind::VMov {
            dst,
            src,
            width: VecWidth::V128,
        }
    } else {
        vector_copy(dst, src)
    };
    ops.push(SmirOp::new(OpId(ops.len() as u16), pc, kind));
}

fn vector(reg: u8) -> VReg {
    VReg::Arch(ArchReg::Hexagon(HexagonReg::V(reg)))
}

#[derive(Default)]
pub(super) struct PacketVectors {
    pending: Vec<(VReg, VReg)>,
    // A later word may request a forwarded load using packet-entry
    // GPRs and predicates. Emit its sole memory read before the body,
    // preserving the relative order and PCs of all other packet effects.
    inputs: Vec<SmirOp>,
    delayed: Vec<SmirOp>,
    renames: Vec<(VReg, VReg)>,
    pub(super) histogram_input: Option<VReg>,
    /// Emit the gather only if its slot-zero store selects it.
    pub(super) gather: Option<(GuestAddr, crate::smir::ir::ops::HvxIndexedOp)>,
}

impl PacketVectors {
    pub(super) fn result(&self, reg: u8) -> Option<VReg> {
        self.pending
            .iter()
            .rev()
            .find(|(dst, _)| *dst == vector(reg))
            .map(|&(_, result)| result)
    }

    pub(super) fn forward_load(&mut self, op: SmirOp, reg: VReg, result: VReg, mode: VLoadMode) {
        self.inputs.push(op);
        self.renames.push((reg, result));
        // Forwarding feeds consumers even when the load is encoded after
        // them. Its architectural write, if any, stays in slot order.
        if mode == VLoadMode::Temporary {
            self.histogram_input = Some(result);
        }
    }

    /// A cancelled move retains the previous real result. A temporary
    /// overlay is an input to an enabled move only. Capture the original
    /// register before installing any overlay, even one encoded later.
    fn conditional_result(&mut self, dst: &mut VReg, pc: GuestAddr, ctx: &mut LiftContext) {
        let reg = *dst;
        let result = ctx.alloc_vreg();
        if let Some((_, previous)) = self.pending.iter_mut().find(|(r, _)| *r == reg) {
            copy(&mut self.delayed, pc, result, *previous);
            *previous = result;
        } else {
            copy(&mut self.inputs, pc, result, reg);
            self.pending.push((reg, result));
        }
        *dst = result;
    }

    pub(super) fn rewrite(
        &mut self,
        insn: &DecodedInsn,
        mut ops: Vec<SmirOp>,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        final_slot: bool,
    ) -> Vec<SmirOp> {
        if let DecodedInsn::VTemp { dst, low, high } = *insn {
            self.histogram_input = high.is_none().then_some(vector(low));
            self.renames.push((vector(dst), vector(low)));
            if let Some(high) = high {
                self.renames.push((vector(dst ^ 1), vector(high)));
            }
        }
        if final_slot
            && self.pending.is_empty()
            && self.delayed.is_empty()
            && self.renames.is_empty()
        {
            return ops;
        }
        // Each decoded slot contributes at most one conditional move.
        // Its sources must still see the packet input view. Redirect
        // just its destinations to the values used at retirement.
        for op in &mut ops {
            if let OpKind::VCondMove { dst_lo, dst_hi, .. } = &mut op.kind {
                self.conditional_result(dst_lo, pc, ctx);
                if let Some(hi) = dst_hi {
                    self.conditional_result(hi, pc, ctx);
                }
            }
        }
        let mut writes = Vec::new();
        for dst in ops.iter().flat_map(|op| op.kind.dests()) {
            if matches!(
                dst,
                VReg::Arch(ArchReg::Hexagon(HexagonReg::V(_) | HexagonReg::Q(_)))
            ) && !writes.contains(&dst)
            {
                writes.push(dst);
            }
        }
        if final_slot {
            return self.finish(ops, &writes, pc, ctx);
        }
        let mut saved = Vec::with_capacity(writes.len());
        for reg in writes {
            let old = ctx.alloc_vreg();
            copy(&mut self.delayed, pc, old, reg);
            saved.push((reg, old));
        }
        self.delayed.extend(ops);
        for (reg, old) in saved {
            let computed = ctx.alloc_vreg();
            copy(&mut self.delayed, pc, computed, reg);
            copy(&mut self.delayed, pc, reg, old);
            self.pending.retain(|(previous, _)| *previous != reg);
            self.pending.push((reg, computed));
        }
        Vec::new()
    }

    fn finish(
        &mut self,
        ops: Vec<SmirOp>,
        writes: &[VReg],
        pc: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Vec<SmirOp> {
        let mut result = std::mem::take(&mut self.inputs);
        if !self.renames.is_empty() && (!self.delayed.is_empty() || !ops.is_empty()) {
            // Capture both original destinations before changing either.
            // A source can name the other half of the same pair. In that
            // case it reads this snapshot even for V30:31.
            let mut saved = Vec::new();
            for &(dst, _) in &self.renames {
                let old = ctx.alloc_vreg();
                copy(&mut result, pc, old, dst);
                saved.push((dst, old));
            }
            for (dst, src) in self.renames.drain(..) {
                let input = saved
                    .iter()
                    .find(|(reg, _)| *reg == src)
                    .map_or(src, |&(_, old)| old);
                copy(&mut result, pc, dst, input);
            }
            // An ordinary result for a renamed register wins at retirement,
            // regardless of the relative order of the two encoded slots.
            for (reg, old) in saved {
                if !self.pending.iter().any(|&(dst, _)| dst == reg) {
                    self.pending.push((reg, old));
                }
            }
        }
        result.append(&mut self.delayed);
        result.extend(ops);
        for (reg, new) in self.pending.drain(..) {
            if !writes.contains(&reg) {
                copy(&mut result, pc, reg, new);
            }
        }
        result
    }
}
