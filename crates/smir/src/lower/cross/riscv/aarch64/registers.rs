use super::*;

impl RiscVAarch64Lowerer {
    pub(super) fn collect_virtuals(&mut self, func: &SmirFunction) -> Result<(), LowerError> {
        let mut ids = HashSet::new();
        for block in &func.blocks {
            for phi in &block.phis {
                if let VReg::Virtual(id) = phi.dst {
                    ids.insert(id);
                }
                for (_, source) in &phi.sources {
                    if let VReg::Virtual(id) = *source {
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
            let offset = u32::try_from(index * 8).map_err(|_| LowerError::StackOverflow {
                required: usize::MAX,
                limit: 0xfff * 8,
            })?;
            self.virtual_slots.insert(id, offset);
        }
        self.frame_size = align16(self.virtual_slots.len() * 8);
        if self.frame_size > 0xfff {
            return Err(LowerError::StackOverflow {
                required: self.frame_size,
                limit: 0xfff,
            });
        }
        Ok(())
    }

    fn virtual_slot(&self, id: VirtualId) -> Result<u32, LowerError> {
        self.virtual_slots
            .get(&id)
            .copied()
            .ok_or_else(|| LowerError::RegisterAllocationFailed {
                reason: format!("missing AArch64 stack slot for virtual {id:?}"),
            })
    }

    fn arch_offset(reg: RiscVReg) -> Result<Option<u32>, LowerError> {
        match reg {
            RiscVReg::X(0) => Ok(None),
            RiscVReg::X(n @ 1..=31) => Ok(Some(Regs::X_OFFSET as u32 + u32::from(n) * 8)),
            RiscVReg::F(n @ 0..=31) => Ok(Some(Regs::F_OFFSET as u32 + u32::from(n) * 8)),
            RiscVReg::Pc => Ok(Some(Regs::PC_OFFSET as u32)),
            RiscVReg::Csr(0x003) => Ok(Some(Regs::FCSR_OFFSET as u32)),
            RiscVReg::Csr(0xc20) => Ok(Some(Regs::VL_OFFSET as u32)),
            RiscVReg::Csr(0xc21) => Ok(Some(Regs::VTYPE_OFFSET as u32)),
            RiscVReg::Csr(0x008) => Ok(Some(Regs::VSTART_OFFSET as u32)),
            RiscVReg::Csr(0x00f) => Ok(Some(Regs::VCSR_OFFSET as u32)),
            RiscVReg::Csr(0x017) => Ok(Some(Regs::JVT_OFFSET as u32)),
            other => Err(LowerError::InvalidRegister(format!(
                "unsupported state-backed RISC-V register {other:?}"
            ))),
        }
    }

    pub(super) fn load_vreg_to(
        &mut self,
        reg: VReg,
        dst: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        match reg {
            VReg::Imm(value) => self.emit_mov_imm(dst, value, width)?,
            VReg::Virtual(id) => {
                self.emit_ldst_unsigned(dst, 31, true, self.virtual_slot(id)?);
            }
            VReg::Arch(ArchReg::RiscV(rv)) => {
                if rv == RiscVReg::Csr(0xc22) {
                    self.emit_mov_imm(dst, RV_VLENB, width)?;
                } else if let Some(offset) = Self::arch_offset(rv)? {
                    self.emit_ldst_unsigned(dst, STATE, true, offset);
                } else {
                    self.emit_mov_imm(dst, 0, width)?;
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
        dst: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        match src {
            SrcOperand::Reg(reg) => self.load_vreg_to(*reg, dst, width),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                self.emit_mov_imm(dst, *value, width)
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 source {other:?}"),
            }),
        }
    }

    fn normalize_scalar(&mut self, reg: u8, width: OpWidth) -> Result<(), LowerError> {
        match width {
            OpWidth::W8 | OpWidth::W16 => {
                self.emit_bitfield(reg, reg, false, 0, width.bits() - 1, OpWidth::W32)
            }
            OpWidth::W32 => self.emit_mov_reg(reg, reg, OpWidth::W32),
            OpWidth::W64 => Ok(()),
            OpWidth::W128 => Err(LowerError::UnsupportedOp {
                op: "RISC-V AArch64 normalize W128".into(),
            }),
        }
    }

    pub(super) fn store_reg_to(
        &mut self,
        dst: VReg,
        src: u8,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        self.normalize_scalar(src, width)?;
        match dst {
            VReg::Imm(_) => {}
            VReg::Virtual(id) => {
                self.emit_ldst_unsigned(src, 31, false, self.virtual_slot(id)?);
            }
            VReg::Arch(ArchReg::RiscV(rv)) => {
                if let Some(offset) = Self::arch_offset(rv)? {
                    self.emit_ldst_unsigned(src, STATE, false, offset);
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

    pub(super) fn require_no_flags(
        flags: FlagUpdate,
        name: &'static str,
    ) -> Result<(), LowerError> {
        if flags == FlagUpdate::None {
            Ok(())
        } else {
            Err(LowerError::UnsupportedOp {
                op: format!("RISC-V {name} requests non-architectural flags {flags:?}"),
            })
        }
    }
}
