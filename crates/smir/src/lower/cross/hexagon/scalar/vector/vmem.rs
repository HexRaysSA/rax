//! Materialize the address, scalar guard and store mask before lending
//! one vector span to the CPU. Cancelled loads use the original input.
use super::*;
use crate::ir::ops::{HvxAccess, HvxMemoryOp};

impl<H: Host> Compiler<'_, H> {
    pub(super) fn vector_memory(&mut self, op: HvxMemoryOp) -> Option<()> {
        if !matches!(
            op.base,
            VReg::Arch(ArchReg::Hexagon(HexagonReg::R(0..=31))) | VReg::Virtual(_) | VReg::Imm(_)
        ) {
            return None;
        }
        let line = match op.access {
            HvxAccess::Load {
                dst,
                merge,
                histogram,
            } => {
                let out = self.vectors.allocate(Vector)?;
                if op.pred.is_some() && !histogram {
                    // This is the ordinary source on cancellation. A separate
                    // conditional move controls publication to the destination.
                    let old = self.vectors.read(merge, Vector)?;
                    if !self.copy_blocks(out, old, false)? {
                        Expr::default().emit_chunks(self, &[(out, Chunk(old))])?;
                    }
                }
                self.bind_vector(dst, out)?;
                memory::Line::load(op.aligned, out, histogram)
            }
            HvxAccess::Store { src, mask } => {
                let source = self.vectors.read(src, Vector)?;
                let enables = if let Some((q, sense)) = mask {
                    let predicate = self.vectors.read(q, Predicate)?;
                    Some(if sense {
                        predicate
                    } else {
                        let inverse = self.vectors.allocate(Predicate)?;
                        if !self.copy_blocks(inverse, predicate, true)? {
                            let e = Expr::default();
                            let value = e.bin(Xor, Chunk(predicate), u64::MAX);
                            e.emit_chunks(self, &[(inverse, value)])?;
                        }
                        inverse
                    })
                } else {
                    None
                };
                memory::Line::store(op.aligned, source, enables)
            }
        };
        self.read(A, op.base)?;
        self.constant(Add, op.offset as i64 as u64);
        self.constant(And, u64::from(if op.aligned { !127u32 } else { u32::MAX }));
        self.host.store(memory::ADDRESS, A);
        if let Some((pred, sense)) = op.pred {
            if !matches!(
                pred,
                VReg::Arch(ArchReg::Hexagon(HexagonReg::P(0..=3)))
                    | VReg::Virtual(_)
                    | VReg::Imm(_)
            ) {
                return None;
            }
            self.read(A, pred)?;
            self.constant(And, 1);
            if !sense {
                self.constant(Xor, 1);
            }
        } else {
            self.host.immediate(A, 1);
        }
        self.host.store(memory::ENABLED, A);
        let kind = TransferKind::Vector(line);
        let resume = self.host.boundary(kind);
        self.transfers.vector(kind, resume)
    }
}
