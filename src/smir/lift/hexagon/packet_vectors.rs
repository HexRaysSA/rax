//! Buffer ordinary HVX results until packet end. A subsequent arithmetic
//! slot sees the original V and Q operands, even if a preceding instruction
//! wrote the same architectural register. Explicit forwarding is separate.
use super::*;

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

#[derive(Default)]
pub(super) struct PacketVectors {
    pending: Vec<(VReg, VReg)>,
}

impl PacketVectors {
    pub(super) fn rewrite(
        &mut self,
        ops: Vec<SmirOp>,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        final_slot: bool,
    ) -> Vec<SmirOp> {
        if final_slot && self.pending.is_empty() {
            return ops;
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
            let mut result = ops;
            for (reg, new) in self.pending.drain(..) {
                if !writes.contains(&reg) {
                    copy(&mut result, pc, reg, new);
                }
            }
            return result;
        }
        if writes.is_empty() {
            return ops;
        }
        let mut result = Vec::with_capacity(ops.len() + 3 * writes.len());
        let mut saved = Vec::with_capacity(writes.len());
        for reg in writes {
            let old = ctx.alloc_vreg();
            copy(&mut result, pc, old, reg);
            saved.push((reg, old));
        }
        result.extend(ops);
        for (reg, old) in saved {
            let computed = ctx.alloc_vreg();
            copy(&mut result, pc, computed, reg);
            copy(&mut result, pc, reg, old);
            self.pending.retain(|(previous, _)| *previous != reg);
            self.pending.push((reg, computed));
        }
        result
    }
}
