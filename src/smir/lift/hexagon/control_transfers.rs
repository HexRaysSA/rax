//! Control and guest register transfers. PC is packet-relative and read-only.
use super::*;
use crate::isa::hexagon::status;

impl HexagonLifter {
    /// V68 Table 2-4 and p.221. Apply the scalar contract independently to
    /// each half, while retaining one instruction for packet write guards,
    /// predicate dependencies and fault rollback.
    pub(super) fn lift_control_pair(
        &self,
        control: u8,
        gpr: u8,
        read: bool,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        if (control | gpr) & 1 != 0 || gpr >= 32 || (control >= 20 && control != 30) {
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: if read { "tfrcpp" } else { "tfrpcp" }.into(),
            });
        }
        let mut ops = Vec::new();
        for half in 0..2 {
            let c = control + half;
            let r = gpr + half;
            let transfer = if read {
                DecodedInsn::TfrCrR { dst: r, src: c }
            } else {
                DecodedInsn::TfrRrCr { dst: c, src: r }
            };
            let (part, _) = self.lift_control_transfer(&transfer, addr, ctx)?;
            for mut op in part {
                op.id = OpId(ops.len() as u16);
                ops.push(op);
            }
        }
        Ok((ops, ControlFlow::Fallthrough))
    }

    pub(super) fn lift_control_transfer(
        &self,
        insn: &DecodedInsn,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let mut ops = Vec::new();
        let mut op_id = 0;
        let mut push = |kind| {
            ops.push(SmirOp::new(OpId(op_id), addr, kind));
            op_id += 1;
        };
        match *insn {
            DecodedInsn::Rte => {
                let target = ctx.alloc_vreg();
                push(OpKind::HexagonSupervisor(
                    crate::smir::ir::ops::HexagonSupervisorOp::Return { dst: target },
                ));
                return Ok((ops, ControlFlow::IndirectBranch { target }));
            }
            DecodedInsn::Breakpoint => push(OpKind::HexagonBreak),
            DecodedInsn::Trace(trace) => push(OpKind::HexagonTrace(trace)),
            DecodedInsn::Trap1 { reg, imm } => {
                // Preserve both register-mapped variants and the distinction from trap0.
                push(OpKind::Swi {
                    imm: crate::isa::hexagon::hvm::trap_word(reg, imm),
                });
                return Ok((ops, ControlFlow::Syscall));
            }
            DecodedInsn::Trap0 { imm } => {
                push(OpKind::Swi {
                    imm: u32::from(imm),
                });
                return Ok((ops, ControlFlow::Syscall));
            }
            DecodedInsn::System(op) => push(OpKind::HexagonSystem(
                op.map(|r| self.hex_reg(r), |p| self.hex_pred(p)),
            )),
            DecodedInsn::SupervisorTransfer(access) => {
                use crate::isa::hexagon::decode::SupervisorOperation;
                use crate::smir::ir::ops::HexagonSupervisorOp::{Read, Write};
                if let SupervisorOperation::SetPriority { predicate } = access.operation {
                    let index = access.system;
                    let old = ctx.alloc_vreg();
                    let merged = ctx.alloc_vreg();
                    let result = ctx.alloc_vreg();
                    push(OpKind::HexagonSupervisor(Read { index, dst: old }));
                    push(OpKind::Bfi {
                        dst: merged,
                        dst_in: old,
                        src: self.hex_reg(access.gpr),
                        lsb: 16,
                        width_bits: 8,
                        op_width: OpWidth::W32,
                    });
                    push(OpKind::Select {
                        dst: result,
                        cond: self.hex_pred(predicate),
                        src_true: old,
                        src_false: merged,
                        width: OpWidth::W32,
                    });
                    push(OpKind::HexagonSupervisor(Write { index, src: result }));
                    return Ok((ops, ControlFlow::Fallthrough));
                }
                if let SupervisorOperation::Interrupt(command) = access.operation {
                    self.lift_interrupt(access, command, ctx, push);
                    return Ok((ops, ControlFlow::Fallthrough));
                }
                for half in 0..=u8::from(access.pair) {
                    let index = access.system + half;
                    let gpr = self.hex_reg(access.gpr + half);
                    // CRSWAP takes both inputs at packet entry.
                    if access.operation != SupervisorOperation::Read {
                        push(OpKind::HexagonSupervisor(Write { index, src: gpr }));
                    }
                    if access.writes_gpr() {
                        push(OpKind::HexagonSupervisor(Read { index, dst: gpr }));
                    }
                }
            }
            DecodedInsn::GuestTransfer(access) => {
                for half in 0..=u8::from(access.pair) {
                    let index = access.guest + half;
                    let gpr = self.hex_reg(access.gpr + half);
                    push(if access.to_guest {
                        OpKind::HexagonGuestWrite { index, src: gpr }
                    } else {
                        OpKind::HexagonGuestRead { index, dst: gpr }
                    });
                }
            }
            DecodedInsn::TfrCrR { dst, src: 8 } => push(OpKind::And {
                dst: self.hex_reg(dst),
                src1: VReg::Arch(ArchReg::Hexagon(HexagonReg::Usr)),
                src2: SrcOperand::Imm(i64::from(status::readable(self.isa))),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            }),
            DecodedInsn::TfrRrCr { dst: 8, src } => {
                let usr = VReg::Arch(ArchReg::Hexagon(HexagonReg::Usr));
                let pfa = ctx.alloc_vreg();
                let fields = ctx.alloc_vreg();
                for (dst, src1, mask) in [
                    (pfa, usr, status::PFA),
                    (fields, self.hex_reg(src), status::writable(self.isa)),
                ] {
                    push(OpKind::And {
                        dst,
                        src1,
                        src2: SrcOperand::Imm(i64::from(mask)),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
                push(OpKind::Or {
                    dst: usr,
                    src1: pfa,
                    src2: SrcOperand::Reg(fields),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
            }
            DecodedInsn::TfrCrR { dst, src: 9 } => push(OpKind::Mov {
                dst: self.hex_reg(dst),
                src: SrcOperand::Imm(self.packet_start_pc as u32 as i64),
                width: OpWidth::W32,
            }),
            DecodedInsn::TfrCrR { dst, src: 4 } => {
                let mut packed = None;
                for index in 0..4 {
                    let byte = ctx.alloc_vreg();
                    push(OpKind::And {
                        dst: byte,
                        src1: self.hex_pred(index),
                        src2: SrcOperand::Imm(0xff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    let shifted = if index == 0 {
                        byte
                    } else {
                        let shifted = ctx.alloc_vreg();
                        push(OpKind::Shl {
                            dst: shifted,
                            src: byte,
                            amount: SrcOperand::Imm(i64::from(index) * 8),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        shifted
                    };
                    packed = Some(if let Some(previous) = packed {
                        let combined = ctx.alloc_vreg();
                        push(OpKind::Or {
                            dst: combined,
                            src1: previous,
                            src2: SrcOperand::Reg(shifted),
                            width: OpWidth::W32,
                            flags: FlagUpdate::None,
                        });
                        combined
                    } else {
                        shifted
                    });
                }
                push(OpKind::Mov {
                    dst: self.hex_reg(dst),
                    src: SrcOperand::Reg(packed.unwrap()),
                    width: OpWidth::W32,
                });
            }
            DecodedInsn::TfrCrR { dst, src } => {
                let source = self
                    .hex_creg_value(src)
                    .ok_or_else(|| LiftError::Unsupported {
                        addr,
                        mnemonic: format!("Hexagon control-register read C{src}"),
                    })?;
                push(OpKind::Mov {
                    dst: self.hex_reg(dst),
                    src: SrcOperand::Reg(source),
                    width: OpWidth::W32,
                });
            }
            DecodedInsn::TfrRrCr {
                dst: 9 | 14 | 15 | 30 | 31,
                ..
            } => {}
            DecodedInsn::TfrRrCr {
                dst: c @ (18 | 19),
                src,
            } => push(OpKind::HexagonWritePacketCount {
                high: c == 19,
                src: self.hex_reg(src),
            }),
            DecodedInsn::TfrRrCr { dst: 4, src } => {
                for index in 0..4 {
                    let shifted = ctx.alloc_vreg();
                    push(OpKind::Shr {
                        dst: shifted,
                        src: self.hex_reg(src),
                        amount: SrcOperand::Imm(i64::from(index) * 8),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                    push(OpKind::And {
                        dst: self.hex_pred(index),
                        src1: shifted,
                        src2: SrcOperand::Imm(0xff),
                        width: OpWidth::W32,
                        flags: FlagUpdate::None,
                    });
                }
            }
            DecodedInsn::TfrRrCr { dst, src } => {
                let destination =
                    self.hex_creg_value(dst)
                        .ok_or_else(|| LiftError::Unsupported {
                            addr,
                            mnemonic: format!("Hexagon control-register write C{dst}"),
                        })?;
                drop(push);
                self.emit_creg_value_write(
                    &mut ops,
                    &mut op_id,
                    addr,
                    ctx,
                    destination,
                    self.hex_reg(src),
                );
            }
            _ => unreachable!("only system exits and control transfers dispatch here"),
        }
        Ok((ops, ControlFlow::Fallthrough))
    }
}
