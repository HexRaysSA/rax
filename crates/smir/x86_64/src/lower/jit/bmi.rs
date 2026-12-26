//! Helper-backed x86 VEX/APX scalar BMI memory-source lowering.

use std::collections::HashMap;

use super::super::*;
use super::scratch::SCRATCH_BYTES;

#[derive(Clone, Copy)]
enum JitMemBmiKind {
    AndNot {
        other: u8,
        defined_rflags_mask: Option<i64>,
    },
    Bls {
        kind: X86BlsKind,
        defined_rflags_mask: Option<i64>,
    },
    Bzhi {
        control: u8,
        defined_rflags_mask: Option<i64>,
    },
    Bextr {
        control: u8,
        defined_rflags_mask: Option<i64>,
    },
    Pdep {
        source: u8,
    },
    Pext {
        source: u8,
    },
    Rorx {
        amount: u8,
    },
}

impl X86_64Lowerer {
    /// Fuse the exact scalar `Load` + BMI consumer pair emitted by the VEX/APX
    /// lifters. The access stages a zero-extended scalar in a 16-byte
    /// caller-owned stack frame. The consumer computes in saved scratch
    /// registers and reads all operands before committing its destination, which
    /// makes every destination/source alias and the full 32-register APX GPR
    /// namespace safe.
    ///
    /// A load fault removes the caller-owned frame and exits at the load's
    /// precise guest PC before the destination or RFLAGS change.
    pub(crate) fn try_lower_jit_mem_bmi_source(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = crate::admission::x86_jit_mem_bmi_source_sequence_len(
            block,
            idx,
            true,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };

        let load = &block.ops[idx];
        let (addr, mem_width) = match &load.kind {
            OpKind::Load {
                addr,
                width,
                sign: SignExtend::Zero,
                ..
            } => (addr, *width),
            _ => unreachable!("validated BMI memory source starts with Load"),
        };
        let consumer = &block.ops[idx + 1];
        let (dst, width, kind) = match &consumer.kind {
            OpKind::AndNot {
                dst,
                src2: SrcOperand::Reg(other),
                width,
                flags,
                ..
            } => (
                *dst,
                *width,
                JitMemBmiKind::AndNot {
                    other: Self::x86_gpr_index(*other)
                        .expect("validated ANDN second source is an x86 GPR"),
                    defined_rflags_mask: match flags {
                        FlagUpdate::None => None,
                        FlagUpdate::Specific(_) => Some(0x8C1),
                        _ => unreachable!("validated ANDN has exact flag policy"),
                    },
                },
            ),
            OpKind::X86Bls {
                dst,
                width,
                kind,
                flags,
                ..
            } => (
                *dst,
                *width,
                JitMemBmiKind::Bls {
                    kind: *kind,
                    defined_rflags_mask: match flags {
                        FlagUpdate::None => None,
                        FlagUpdate::Specific(_) => Some(0x8C1),
                        _ => unreachable!("validated BLS has exact flag policy"),
                    },
                },
            ),
            OpKind::Bzhi {
                dst,
                index,
                width,
                flags,
                ..
            } => (
                *dst,
                *width,
                JitMemBmiKind::Bzhi {
                    control: Self::x86_gpr_index(*index)
                        .expect("validated BZHI index is an x86 GPR"),
                    defined_rflags_mask: match flags {
                        FlagUpdate::None => None,
                        FlagUpdate::Specific(_) => Some(0x8C1),
                        _ => unreachable!("validated BZHI has exact flag policy"),
                    },
                },
            ),
            OpKind::Bextr {
                dst,
                control,
                width,
                flags,
                ..
            } => (
                *dst,
                *width,
                JitMemBmiKind::Bextr {
                    control: Self::x86_gpr_index(*control)
                        .expect("validated BEXTR control is an x86 GPR"),
                    defined_rflags_mask: match flags {
                        FlagUpdate::None => None,
                        FlagUpdate::Specific(_) => Some(0x841),
                        _ => unreachable!("validated BEXTR has exact flag policy"),
                    },
                },
            ),
            OpKind::Pdep {
                dst, src, width, ..
            } => (
                *dst,
                *width,
                JitMemBmiKind::Pdep {
                    source: Self::x86_gpr_index(*src).expect("validated PDEP source is an x86 GPR"),
                },
            ),
            OpKind::Pext {
                dst, src, width, ..
            } => (
                *dst,
                *width,
                JitMemBmiKind::Pext {
                    source: Self::x86_gpr_index(*src).expect("validated PEXT source is an x86 GPR"),
                },
            ),
            OpKind::Ror {
                dst,
                amount: SrcOperand::Imm(amount),
                width,
                ..
            } => (
                *dst,
                *width,
                JitMemBmiKind::Rorx {
                    amount: u8::try_from(*amount)
                        .expect("validated RORX immediate is an unsigned byte"),
                },
            ),
            _ => unreachable!("validated BMI memory source has an exact consumer"),
        };
        let dst_index = Self::x86_gpr_index(dst).expect("validated BMI destination is an x86 GPR");

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            load.guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            mem_width,
            SignExtend::Zero,
            16,
        )?;

        // The operand of memory goes to RDI or R8, and the other one, if there is
        // one, to the other of the two. The result comes from RDX.
        self.emit_begin_scratch();
        let (staged, other) = match kind {
            JitMemBmiKind::Bls { .. } | JitMemBmiKind::Rorx { .. } => (PhysReg::Rdi, None),
            JitMemBmiKind::AndNot { other, .. }
            | JitMemBmiKind::Bzhi { control: other, .. }
            | JitMemBmiKind::Bextr { control: other, .. } => {
                (PhysReg::Rdi, Some((PhysReg::R8, other)))
            }
            JitMemBmiKind::Pdep { source } | JitMemBmiKind::Pext { source } => {
                (PhysReg::R8, Some((PhysReg::Rdi, source)))
            }
        };
        X86Emitter::new(&mut self.code).emit_mov_rm(staged, PhysReg::Rsp, SCRATCH_BYTES, width);
        if let Some((register, index)) = other {
            self.emit_scratch_read(register, index, width);
        }

        let use_sw = match kind {
            JitMemBmiKind::Bls { .. } | JitMemBmiKind::Bextr { .. } => !self.host_scalar_caps.bmi1,
            JitMemBmiKind::Bzhi { .. }
            | JitMemBmiKind::Pdep { .. }
            | JitMemBmiKind::Pext { .. } => !self.host_scalar_caps.bmi2,
            JitMemBmiKind::AndNot { .. } | JitMemBmiKind::Rorx { .. } => false,
        };
        if use_sw {
            match kind {
                JitMemBmiKind::Bls {
                    kind,
                    defined_rflags_mask,
                } => {
                    self.emit_sw_x86_bls(
                        PhysReg::Rdx,
                        PhysReg::Rdi,
                        width,
                        kind,
                        defined_rflags_mask,
                    );
                }
                JitMemBmiKind::Bzhi {
                    defined_rflags_mask,
                    ..
                } => {
                    self.emit_sw_bzhi(
                        PhysReg::Rdx,
                        PhysReg::Rdi,
                        PhysReg::R8,
                        width,
                        defined_rflags_mask,
                    )?;
                }
                JitMemBmiKind::Bextr {
                    defined_rflags_mask,
                    ..
                } => {
                    self.emit_sw_bextr(
                        PhysReg::Rdx,
                        PhysReg::Rdi,
                        PhysReg::R8,
                        width,
                        defined_rflags_mask,
                    )?;
                }
                JitMemBmiKind::Pdep { .. } => {
                    self.emit_sw_pdep_pext(PhysReg::Rdx, PhysReg::Rdi, PhysReg::R8, width, false)?;
                }
                JitMemBmiKind::Pext { .. } => {
                    self.emit_sw_pdep_pext(PhysReg::Rdx, PhysReg::Rdi, PhysReg::R8, width, true)?;
                }
                JitMemBmiKind::AndNot { .. } | JitMemBmiKind::Rorx { .. } => unreachable!(),
            }
        } else {
            self.code.emit_u8(0x9C); // pushfq: preserve undefined or all status flags
            {
                let mut emitter = X86Emitter::new(&mut self.code);
                match kind {
                    JitMemBmiKind::AndNot { .. } => {
                        emitter.emit_mov_rr(PhysReg::Rdx, PhysReg::R8, width);
                        emitter.emit_not(PhysReg::Rdx, width);
                        emitter.emit_and_rr(PhysReg::Rdx, PhysReg::Rdi, width);
                    }
                    JitMemBmiKind::Bls { kind, .. } => {
                        emitter.emit_vex_bls_rr(kind, PhysReg::Rdx, PhysReg::Rdi, width);
                    }
                    JitMemBmiKind::Bzhi { .. } => {
                        emitter.emit_vex_bmi_rr(
                            0xF5,
                            PhysReg::Rdx,
                            PhysReg::Rdi,
                            PhysReg::R8,
                            width,
                        );
                    }
                    JitMemBmiKind::Bextr { .. } => {
                        emitter.emit_vex_bmi_rr(
                            0xF7,
                            PhysReg::Rdx,
                            PhysReg::Rdi,
                            PhysReg::R8,
                            width,
                        );
                    }
                    JitMemBmiKind::Pdep { .. } => {
                        emitter.emit_vex_bmi_rr_pp(
                            0xF5,
                            X86SsePrefix::Repne,
                            PhysReg::Rdx,
                            PhysReg::R8,
                            PhysReg::Rdi,
                            width,
                        );
                    }
                    JitMemBmiKind::Pext { .. } => {
                        emitter.emit_vex_bmi_rr_pp(
                            0xF5,
                            X86SsePrefix::Rep,
                            PhysReg::Rdx,
                            PhysReg::R8,
                            PhysReg::Rdi,
                            width,
                        );
                    }
                    JitMemBmiKind::Rorx { amount } => {
                        emitter.emit_mov_rr(PhysReg::Rdx, PhysReg::Rdi, width);
                        emitter.emit_ror_ri(PhysReg::Rdx, amount, width);
                    }
                }
            }
            match kind {
                JitMemBmiKind::AndNot {
                    defined_rflags_mask,
                    ..
                }
                | JitMemBmiKind::Bls {
                    defined_rflags_mask,
                    ..
                }
                | JitMemBmiKind::Bzhi {
                    defined_rflags_mask,
                    ..
                }
                | JitMemBmiKind::Bextr {
                    defined_rflags_mask,
                    ..
                } => self.finish_bmi_flags(PhysReg::Rdx, defined_rflags_mask),
                JitMemBmiKind::Pdep { .. }
                | JitMemBmiKind::Pext { .. }
                | JitMemBmiKind::Rorx { .. } => self.code.emit_u8(0x9D),
            }
        }

        self.emit_scratch_write(dst_index, PhysReg::Rdx);
        self.emit_end_scratch();
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }

        Ok(Some(consumed))
    }
}
