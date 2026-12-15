//! VMEM accesses are one 128-byte operation, even when predicated. Compute
//! the post-increment with the original base and the same scalar guard.
use super::*;
use crate::isa::hexagon::decode::{PredCond, VLoadMode, VectorSource};
use crate::smir::ir::ops::{HvxAccess, HvxIndexedAccess, HvxIndexedOp, HvxMemoryOp, HvxOffsets};

impl HexagonLifter {
    pub(super) fn lift_vector_memory(
        &mut self,
        insn: &DecodedInsn,
        pc: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let mut ops = Vec::new();
        let (base, offset, aligned, pred, increment, modifier, access, forwarding) = match *insn {
            DecodedInsn::VLoad {
                dst,
                base,
                offset,
                aligned,
                mode,
                pred,
                post_inc,
                post_inc_mod,
            } => {
                let reg = self.hex_v(dst);
                let result = if mode == VLoadMode::Normal && pred.is_none() {
                    reg
                } else {
                    ctx.alloc_vreg()
                };
                (
                    base,
                    offset,
                    aligned,
                    pred,
                    post_inc,
                    post_inc_mod,
                    HvxAccess::Load {
                        dst: result,
                        merge: reg,
                        histogram: false,
                    },
                    (mode != VLoadMode::Normal).then_some((reg, result, mode)),
                )
            }
            DecodedInsn::VStore { srls: true, .. } => {
                // A scatter_release never transfers a vector or increments Rx.
                return Ok((ops, ControlFlow::Fallthrough));
            }
            DecodedInsn::VStore {
                src,
                base,
                offset,
                aligned,
                pred,
                post_inc,
                post_inc_mod,
                qmask,
                new_value,
                ..
            } => {
                let (source, mask) = if new_value {
                    match self.packet_flow.rules.vector_source() {
                        Some(VectorSource::Register(reg)) => {
                            let value = self.packet_vectors.result(reg).ok_or_else(|| {
                                LiftError::Unsupported {
                                    addr: pc,
                                    mnemonic: "missing selected HVX vector result".into(),
                                }
                            })?;
                            (value, None)
                        }
                        Some(VectorSource::Gather) => {
                            let Some((origin, gather)) = self.packet_vectors.gather.take() else {
                                return Err(LiftError::Unsupported {
                                    addr: pc,
                                    mnemonic: "missing HVX gather".into(),
                                });
                            };
                            let HvxIndexedAccess::Gather { dst, valid } = gather.access else {
                                return Err(LiftError::Unsupported {
                                    addr: pc,
                                    mnemonic: "invalid HVX gather result".into(),
                                });
                            };
                            ops.push(SmirOp::new(OpId(0), origin, OpKind::HvxIndexed(gather)));
                            (dst, Some((valid, true)))
                        }
                        None => {
                            return Err(LiftError::Unsupported {
                                addr: pc,
                                mnemonic: "unresolved HVX new-value store".into(),
                            });
                        }
                    }
                } else {
                    (
                        self.hex_v(src),
                        qmask.map(|(q, sense)| (self.hex_q(q), sense)),
                    )
                };
                (
                    base,
                    offset,
                    aligned,
                    pred,
                    post_inc,
                    post_inc_mod,
                    HvxAccess::Store { src: source, mask },
                    None,
                )
            }
            _ => {
                return Err(LiftError::Unsupported {
                    addr: pc,
                    mnemonic: "unresolved HVX new-value store".into(),
                });
            }
        };
        let base = self.hex_reg(base);
        let kind = OpKind::HvxMemory(HvxMemoryOp {
            base,
            offset,
            aligned,
            pred: pred.map(|p| (self.hex_pred(p.pred), p.sense)),
            access,
        });
        let op = SmirOp::new(OpId(0), pc, kind);
        if let Some((reg, result, mode)) = forwarding {
            self.packet_vectors.forward_load(op, reg, result, mode);
        } else {
            ops.push(op);
        }
        // A cancelled load leaves its ordinary input unchanged, but
        // retirement must retain any earlier enabled write to this V.
        // Keep the forwarded input and the conditional write separate.
        if let HvxAccess::Load { dst, merge, .. } = access
            && dst != merge
            && !matches!(forwarding, Some((_, _, VLoadMode::Temporary)))
        {
            let publish = match pred {
                Some(guard) => OpKind::VCondMove {
                    dst_lo: merge,
                    dst_hi: None,
                    src_lo: dst,
                    src_hi: dst,
                    pred: self.hex_pred(guard.pred),
                    negate: !guard.sense,
                },
                None => packet_vectors::vector_copy(merge, dst),
            };
            ops.push(SmirOp::new(OpId(ops.len() as u16), pc, publish));
        }
        let amount = increment
            .map(|n| SrcOperand::Imm(i64::from(n)))
            .or_else(|| modifier.map(|m| SrcOperand::Reg(self.hex_mod(m))));
        if let Some(amount) = amount {
            self.vector_post_increment(&mut ops, pc, ctx, base, pred, amount);
        }
        Ok((ops, ControlFlow::Fallthrough))
    }

    pub(super) fn lift_indexed_memory(
        &mut self,
        insn: &DecodedInsn,
        pc: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let (base, modifier, first, width, pair, mask, access) = match *insn {
            DecodedInsn::VScatter {
                base,
                modsel,
                offsets,
                esz,
                off_pair,
                pred,
                data,
                add,
            } => (
                base,
                modsel,
                offsets,
                esz,
                off_pair,
                pred,
                HvxIndexedAccess::Scatter {
                    data: self.hex_v(data),
                    accumulate: add,
                },
            ),
            DecodedInsn::VGather {
                base,
                modsel,
                offsets,
                esz,
                off_pair,
                pred,
            } => (
                base,
                modsel,
                offsets,
                esz,
                off_pair,
                pred,
                HvxIndexedAccess::Gather {
                    dst: ctx.alloc_vreg(),
                    valid: ctx.alloc_vreg(),
                },
            ),
            _ => {
                return Err(LiftError::Unsupported {
                    addr: pc,
                    mnemonic: "invalid HVX indexed access".into(),
                });
            }
        };
        let offsets = match (width, pair) {
            (2, false) => HvxOffsets::Halfwords(self.hex_v(first)),
            (4, false) => HvxOffsets::Words(self.hex_v(first)),
            (2, true) => HvxOffsets::WideHalfwords {
                even: self.hex_v(first),
                odd: self.hex_v(first ^ 1),
            },
            _ => {
                return Err(LiftError::Unsupported {
                    addr: pc,
                    mnemonic: "invalid HVX indexed element".into(),
                });
            }
        };
        let op = HvxIndexedOp {
            base: self.hex_reg(base),
            modifier: self.hex_mod(modifier),
            offsets,
            mask: mask.map(|q| self.hex_q(q)),
            access,
        };
        let ops = if matches!(access, HvxIndexedAccess::Gather { .. }) {
            self.packet_vectors.gather = Some((pc, op));
            Vec::new()
        } else {
            vec![SmirOp::new(OpId(0), pc, OpKind::HvxIndexed(op))]
        };
        Ok((ops, ControlFlow::Fallthrough))
    }

    fn vector_post_increment(
        &self,
        ops: &mut Vec<SmirOp>,
        pc: GuestAddr,
        ctx: &mut LiftContext,
        base: VReg,
        pred: Option<PredCond>,
        amount: SrcOperand,
    ) {
        let dst = if pred.is_some() {
            ctx.alloc_vreg()
        } else {
            base
        };
        ops.push(SmirOp::new(
            OpId(ops.len() as u16),
            pc,
            OpKind::Add {
                dst,
                src1: base,
                src2: amount,
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        ));
        if let Some(pred) = pred {
            let mut id = ops.len() as u16;
            let cond = self.emit_pred_truth(ops, &mut id, pc, ctx, pred.pred, pred.sense);
            ops.push(SmirOp::new(
                OpId(id),
                pc,
                OpKind::Select {
                    dst: base,
                    cond,
                    src_true: dst,
                    src_false: base,
                    width: OpWidth::W32,
                },
            ));
        }
    }
}
