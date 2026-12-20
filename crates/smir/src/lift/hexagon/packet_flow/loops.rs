//! V68 §§8.2, 10.6 and the loopN/endloopN operation definitions.
//! SA, LC, P3 and USR are explicit registers. All updates are inside the
//! packet transaction and all body instructions observe the pre-end state.

use super::*;

fn reg(name: HexagonReg) -> VReg {
    VReg::Arch(ArchReg::Hexagon(name))
}

impl Emitter<'_> {
    fn compare_imm(&mut self, value: VReg, imm: i64, cond: Condition) -> VReg {
        self.emit(OpKind::Cmp {
            src1: value,
            src2: SrcOperand::Imm(imm),
            width: OpWidth::W32,
        });
        let dst = self.ctx.alloc_vreg();
        self.emit(OpKind::SetCC {
            dst,
            cond,
            width: OpWidth::W32,
        });
        dst
    }

    fn subtract(&mut self, value: VReg, amount: i64) -> VReg {
        let dst = self.ctx.alloc_vreg();
        self.emit(OpKind::Sub {
            dst,
            src1: value,
            src2: SrcOperand::Imm(amount),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        });
        dst
    }

    fn write_if(&mut self, dst: VReg, cond: VReg, value: VReg) {
        self.emit(OpKind::Select {
            dst,
            cond,
            src_true: value,
            src_false: dst,
            width: OpWidth::W32,
        });
    }

    fn advance_pipeline(&mut self) {
        let usr = reg(HexagonReg::Usr);
        let config = self.ctx.alloc_vreg();
        self.emit(OpKind::And {
            dst: config,
            src1: usr,
            src2: SrcOperand::Imm(0x300),
            width: OpWidth::W32,
            flags: FlagUpdate::None,
        });
        let last = self.compare_imm(config, 0x100, Condition::Eq);
        let yes = self.constant(0xff);
        self.write_if(reg(HexagonReg::P(3)), last, yes);
        // Subtract from the positioned field only when nonzero. This
        // preserves sticky status bits, rounding mode and every other field.
        let active = self.compare_imm(config, 0, Condition::Ne);
        let next = self.subtract(usr, 0x100);
        self.write_if(usr, active, next);
    }

    pub(super) fn end_loops(&mut self, inner: bool, outer: bool, end: GuestAddr) -> ControlFlow {
        let mut target = self.constant(end);
        let mut inner_taken = None;
        if inner {
            self.advance_pipeline();
            let count = reg(HexagonReg::Lc0);
            let take = self.compare_imm(count, 1, Condition::Ugt);
            let next = self.subtract(count, 1);
            self.write_if(count, take, next);
            target = self.select(take, reg(HexagonReg::Sa0), target);
            inner_taken = Some(take);
        }
        if outer {
            let count = reg(HexagonReg::Lc1);
            let mut take = self.compare_imm(count, 1, Condition::Ugt);
            if let Some(inner_taken) = inner_taken {
                let no = self.constant(0);
                take = self.select(inner_taken, no, take);
            }
            let next = self.subtract(count, 1);
            self.write_if(count, take, next);
            target = self.select(take, reg(HexagonReg::Sa1), target);
        }
        ControlFlow::IndirectBranch { target }
    }
}

impl HexagonLifter {
    pub(crate) fn lift_loop_setup(
        &self,
        insn: &DecodedInsn,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let (id, offset, count, pipeline) = match *insn {
            DecodedInsn::LoopStartImm {
                loop_id,
                start_offset,
                count,
                lpcfg,
            } => (
                loop_id,
                start_offset,
                SrcOperand::Imm(i64::from(count)),
                lpcfg,
            ),
            DecodedInsn::LoopStartReg {
                loop_id,
                start_offset,
                count_reg,
                lpcfg,
            } => (
                loop_id,
                start_offset,
                SrcOperand::Reg(self.hex_reg(count_reg)),
                lpcfg,
            ),
            _ => return Err(LiftError::Internal("expected Hexagon loop setup".into())),
        };
        let (sa, lc) = if id == 0 {
            (HexagonReg::Sa0, HexagonReg::Lc0)
        } else {
            (HexagonReg::Sa1, HexagonReg::Lc1)
        };
        let start = self.pcrel_target(ctx, addr, offset);
        let mut ops = Vec::new();
        let mut e = Emitter {
            addr,
            ctx,
            ops: &mut ops,
        };
        e.emit(OpKind::Mov {
            dst: reg(sa),
            src: SrcOperand::Imm(start as i64),
            width: OpWidth::W32,
        });
        e.emit(OpKind::Mov {
            dst: reg(lc),
            src: count,
            width: OpWidth::W32,
        });
        // Ordinary loop0 clears LPCFG and leaves P3 alone. Only spNloop0
        // initializes P3. Loop1 does not touch either.
        if id == 0 {
            let usr = reg(HexagonReg::Usr);
            e.emit(OpKind::And {
                dst: usr,
                src1: usr,
                src2: SrcOperand::Imm(!0x300i64),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            });
            if let Some(n) = pipeline {
                e.emit(OpKind::Or {
                    dst: usr,
                    src1: usr,
                    src2: SrcOperand::Imm(i64::from(n & 3) << 8),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                });
                e.emit(OpKind::Mov {
                    dst: reg(HexagonReg::P(3)),
                    src: SrcOperand::Imm(0),
                    width: OpWidth::W32,
                });
            }
        }
        Ok((ops, ControlFlow::Fallthrough))
    }
}
