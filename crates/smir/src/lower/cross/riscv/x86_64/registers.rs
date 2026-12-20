use super::*;

impl RiscVX86_64Lowerer {
    pub(super) fn collect_virtuals(&mut self, func: &SmirFunction) {
        let mut ids = HashSet::new();
        for block in &func.blocks {
            for phi in &block.phis {
                if let VReg::Virtual(id) = phi.dst {
                    ids.insert(id);
                }
                for (_, src) in &phi.sources {
                    if let VReg::Virtual(id) = *src {
                        ids.insert(id);
                    }
                }
            }
            for op in &block.ops {
                for reg in op.kind.dests().into_iter().chain(op.kind.source_vregs()) {
                    if let VReg::Virtual(id) = reg {
                        ids.insert(id);
                    }
                }
            }
            match &block.terminator {
                Terminator::CondBranch { cond, .. }
                | Terminator::IndirectBranch { target: cond, .. }
                | Terminator::Switch { index: cond, .. } => {
                    if let VReg::Virtual(id) = *cond {
                        ids.insert(id);
                    }
                }
                Terminator::IndirectBranchMem { addr, .. } => {
                    for reg in addr.regs() {
                        if let VReg::Virtual(id) = reg {
                            ids.insert(id);
                        }
                    }
                }
                Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
                    for reg in target.regs().into_iter().chain(args.iter().copied()) {
                        if let VReg::Virtual(id) = reg {
                            ids.insert(id);
                        }
                    }
                }
                Terminator::Return { values } => {
                    for value in values {
                        if let VReg::Virtual(id) = *value {
                            ids.insert(id);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut ids: Vec<_> = ids.into_iter().collect();
        ids.sort_by_key(|id| id.0);
        self.virtual_slots.clear();
        for (index, id) in ids.into_iter().enumerate() {
            self.virtual_slots.insert(id, -8 * (index as i32 + 1));
        }
        self.frame_size = align16(self.virtual_slots.len() * 8);
    }

    fn virtual_slot(&self, id: VirtualId) -> Result<i32, LowerError> {
        self.virtual_slots
            .get(&id)
            .copied()
            .ok_or_else(|| LowerError::RegisterAllocationFailed {
                reason: format!("missing stack slot for virtual {id:?}"),
            })
    }

    pub(super) fn emit_prologue(&mut self) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(PhysReg::Rbp);
        e.emit_mov_rr(PhysReg::Rbp, PhysReg::Rsp, OpWidth::W64);
        if self.frame_size != 0 {
            e.emit_sub_ri(PhysReg::Rsp, self.frame_size as i64, OpWidth::W64);
        }
        // Canonicalize the externally visible backing slot as well as
        // hard-wiring generated x0 reads and discarding generated writes.
        e.emit_xor_rr(ACC, ACC, OpWidth::W32);
        e.emit_mov_mr(STATE, Regs::X_OFFSET, ACC, OpWidth::W64);
    }

    pub(super) fn emit_epilogue(&mut self) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rr(PhysReg::Rsp, PhysReg::Rbp, OpWidth::W64);
        e.emit_pop(PhysReg::Rbp);
        e.emit_ret();
    }

    pub(super) fn emit_mov_imm(&mut self, dst: PhysReg, value: i64, width: OpWidth) {
        let mut e = X86Emitter::new(&mut self.code);
        if width == OpWidth::W64 {
            e.emit_mov_ri_imm64(dst, value);
        } else {
            e.emit_mov_ri(dst, value, width);
        }
    }

    fn arch_offset(reg: RiscVReg) -> Result<Option<i32>, LowerError> {
        match reg {
            RiscVReg::X(0) => Ok(None),
            RiscVReg::X(n @ 1..=31) => Ok(Some(Regs::X_OFFSET + i32::from(n) * 8)),
            RiscVReg::F(n @ 0..=31) => Ok(Some(Regs::F_OFFSET + i32::from(n) * 8)),
            RiscVReg::Pc => Ok(Some(Regs::PC_OFFSET)),
            RiscVReg::Csr(0x003) => Ok(Some(Regs::FCSR_OFFSET)),
            RiscVReg::Csr(0xc20) => Ok(Some(Regs::VL_OFFSET)),
            RiscVReg::Csr(0xc21) => Ok(Some(Regs::VTYPE_OFFSET)),
            RiscVReg::Csr(0x008) => Ok(Some(Regs::VSTART_OFFSET)),
            RiscVReg::Csr(0x00f) => Ok(Some(Regs::VCSR_OFFSET)),
            RiscVReg::Csr(0x017) => Ok(Some(Regs::JVT_OFFSET)),
            other => Err(LowerError::InvalidRegister(format!(
                "unsupported state-backed RISC-V register {other:?}"
            ))),
        }
    }

    pub(super) fn load_vreg_to(
        &mut self,
        reg: VReg,
        dst: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        match reg {
            VReg::Imm(value) => self.emit_mov_imm(dst, value, width),
            VReg::Virtual(id) => {
                let offset = self.virtual_slot(id)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(dst, PhysReg::Rbp, offset, OpWidth::W64);
            }
            VReg::Arch(ArchReg::RiscV(rv)) => {
                if rv == RiscVReg::Csr(0xc22) {
                    self.emit_mov_imm(dst, RV_VLENB, width);
                } else if let Some(offset) = Self::arch_offset(rv)? {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_rm(dst, STATE, offset, OpWidth::W64);
                } else {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_xor_rr(dst, dst, OpWidth::W32);
                }
            }
            VReg::Arch(other) => {
                return Err(LowerError::InvalidRegister(format!(
                    "non-RISC-V register in RISC-V lowerer: {other:?}"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn load_src_to(
        &mut self,
        src: &SrcOperand,
        dst: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        match src {
            SrcOperand::Reg(reg) => self.load_vreg_to(*reg, dst, width),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                self.emit_mov_imm(dst, *value, width);
                Ok(())
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("RISC-V scalar source {other:?}"),
            }),
        }
    }

    fn normalize_scalar(&mut self, reg: PhysReg, width: OpWidth) -> Result<(), LowerError> {
        let mut e = X86Emitter::new(&mut self.code);
        match width {
            OpWidth::W8 | OpWidth::W16 => e.emit_movzx(reg, reg, width, OpWidth::W64),
            OpWidth::W32 => e.emit_mov_rr(reg, reg, OpWidth::W32),
            OpWidth::W64 => {}
            OpWidth::W128 => {
                return Err(LowerError::UnsupportedOp {
                    op: "RISC-V scalar W128 result".into(),
                });
            }
        }
        Ok(())
    }

    pub(super) fn store_reg_to(
        &mut self,
        dst: VReg,
        src: PhysReg,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.normalize_scalar(src, width)?;
        match dst {
            VReg::Imm(_) => {}
            VReg::Virtual(id) => {
                let offset = self.virtual_slot(id)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_mr(PhysReg::Rbp, offset, src, OpWidth::W64);
            }
            VReg::Arch(ArchReg::RiscV(rv)) => {
                if let Some(offset) = Self::arch_offset(rv)? {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_mr(STATE, offset, src, OpWidth::W64);
                }
            }
            VReg::Arch(other) => {
                return Err(LowerError::InvalidRegister(format!(
                    "non-RISC-V destination in RISC-V lowerer: {other:?}"
                )));
            }
        }
        Ok(())
    }

    pub(super) fn require_no_flags(flags: FlagUpdate, op: &'static str) -> Result<(), LowerError> {
        if flags == FlagUpdate::None {
            Ok(())
        } else {
            Err(LowerError::UnsupportedOp {
                op: format!("RISC-V {op} requests non-architectural flags {flags:?}"),
            })
        }
    }

    pub(super) fn require_scalar_width(width: OpWidth, op: &'static str) -> Result<(), LowerError> {
        if matches!(
            width,
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
        ) {
            Ok(())
        } else {
            Err(LowerError::UnsupportedOp {
                op: format!("RISC-V {op} width {width:?}"),
            })
        }
    }
}
