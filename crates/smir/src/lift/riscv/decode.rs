//! Instruction fields, extension configuration and 32-bit dispatch.

use crate::ir::ops::{OpKind, SmirOp};
use crate::lift::riscv::*;
use rax_model_riscv::{Isa as RvIsa, Op as RvOp, Xlen as RvXlen, decode as rv_decode};

use crate::lift::{ControlFlow, LiftContext, LiftError};

impl RiscVLifter {
    /// Create a new RV64 lifter with specified extensions
    pub fn new_rv64(extensions: RiscVExtensions) -> Self {
        Self {
            xlen: 64,
            extensions,
        }
    }

    /// Create a new RV32 lifter with specified extensions
    pub fn new_rv32(extensions: RiscVExtensions) -> Self {
        Self {
            xlen: 32,
            extensions,
        }
    }

    /// Create a standard RV64GC lifter
    pub fn rv64gc() -> Self {
        Self::new_rv64(RiscVExtensions::rv64gc())
    }

    /// Get the operation width for this XLEN
    pub(super) fn op_width(&self) -> OpWidth {
        if self.xlen == 64 {
            OpWidth::W64
        } else {
            OpWidth::W32
        }
    }

    pub(super) fn rv_xlen(&self) -> RvXlen {
        if self.xlen == 64 {
            RvXlen::Rv64
        } else {
            RvXlen::Rv32
        }
    }

    pub(super) fn decoder_isa(&self) -> RvIsa {
        RvIsa {
            m: self.extensions.m,
            a: self.extensions.a,
            f: self.extensions.f,
            d: self.extensions.d,
            q: self.extensions.q,
            c: self.extensions.c,
            zicsr: self.extensions.zicsr,
            zifencei: self.extensions.zifencei,
            zihintpause: self.extensions.zihintpause,
            zihintntl: self.extensions.zihintntl,
            zacas: self.extensions.zacas,
            zawrs: self.extensions.zawrs,
            zicbom: self.extensions.zicbom,
            zicboz: self.extensions.zicboz,
            zicbop: self.extensions.zicbop,
            zba: self.extensions.zba,
            zbb: self.extensions.zbb,
            zbc: self.extensions.zbc,
            zbs: self.extensions.zbs,
            zicond: self.extensions.zicond,
            zfa: self.extensions.zfa,
            zbkb: self.extensions.zbkb,
            zfh: self.extensions.zfh,
            zbkx: self.extensions.zbkx,
            zknh: self.extensions.zknh,
            zksh: self.extensions.zksh,
            zksed: self.extensions.zksed,
            zkne: self.extensions.zkne,
            zknd: self.extensions.zknd,
            zcb: self.extensions.zcb,
            zcmp: self.extensions.zcmp,
            zcmt: self.extensions.zcmt,
            zclsd: self.extensions.zclsd,
            zilsd: self.extensions.zilsd,
            h: self.extensions.h,
            svinval: self.extensions.svinval,
            v: self.extensions.v,
            // `lift_vendor` adds the vendor extensions. Only their custom
            // opcodes are lifted.
            xsoteria: false,
            xandes: false,
            xthead: false,
            xhazard3: false,
            xida_sltw: self.extensions.xida_sltw,
        }
    }

    /// Get a VReg for an integer register (x0 returns Imm(0))
    pub(super) fn get_x_reg(&self, reg: u8, _ctx: &mut LiftContext) -> VReg {
        if reg == 0 {
            VReg::Imm(0)
        } else {
            VReg::Arch(ArchReg::RiscV(RiscVReg::X(reg)))
        }
    }

    /// Define a new value for an integer register (x0 writes are ignored)
    pub(super) fn def_x_reg(&self, reg: u8, _ctx: &mut LiftContext) -> Option<VReg> {
        if reg == 0 {
            None
        } else {
            Some(VReg::Arch(ArchReg::RiscV(RiscVReg::X(reg))))
        }
    }

    // ========================================================================
    // Instruction Format Extraction
    // ========================================================================

    /// Extract rd field (bits 11:7)
    pub(super) fn rd(insn: u32) -> u8 {
        ((insn >> 7) & 0x1F) as u8
    }

    /// Extract rs1 field (bits 19:15)
    pub(super) fn rs1(insn: u32) -> u8 {
        ((insn >> 15) & 0x1F) as u8
    }

    /// Extract rs2 field (bits 24:20)
    pub(super) fn rs2(insn: u32) -> u8 {
        ((insn >> 20) & 0x1F) as u8
    }

    /// Extract funct3 field (bits 14:12)
    pub(super) fn funct3(insn: u32) -> u8 {
        ((insn >> 12) & 0x7) as u8
    }

    /// Extract funct7 field (bits 31:25)
    pub(super) fn funct7(insn: u32) -> u8 {
        ((insn >> 25) & 0x7F) as u8
    }

    /// Extract I-type immediate (bits 31:20, sign-extended)
    pub(super) fn imm_i(insn: u32) -> i64 {
        ((insn as i32) >> 20) as i64
    }

    /// Extract S-type immediate (bits 31:25 | 11:7, sign-extended)
    pub(super) fn imm_s(insn: u32) -> i64 {
        let hi = ((insn >> 25) & 0x7F) as i32;
        let lo = ((insn >> 7) & 0x1F) as i32;
        let imm = (hi << 5) | lo;
        // Sign-extend from bit 11
        ((imm << 20) >> 20) as i64
    }

    /// Extract B-type immediate (bits 31|7|30:25|11:8, sign-extended, shifted left by 1)
    pub(super) fn imm_b(insn: u32) -> i64 {
        let bit12 = ((insn >> 31) & 1) as i32;
        let bit11 = ((insn >> 7) & 1) as i32;
        let bits10_5 = ((insn >> 25) & 0x3F) as i32;
        let bits4_1 = ((insn >> 8) & 0xF) as i32;
        let imm = (bit12 << 12) | (bit11 << 11) | (bits10_5 << 5) | (bits4_1 << 1);
        // Sign-extend from bit 12
        ((imm << 19) >> 19) as i64
    }

    /// Extract U-type immediate (bits 31:12, shifted left by 12)
    pub(super) fn imm_u(insn: u32) -> i64 {
        ((insn & 0xFFFF_F000) as i32) as i64
    }

    /// Extract J-type immediate (bits 31|19:12|20|30:21, sign-extended, shifted left by 1)
    pub(super) fn imm_j(insn: u32) -> i64 {
        let bit20 = ((insn >> 31) & 1) as i32;
        let bits19_12 = ((insn >> 12) & 0xFF) as i32;
        let bit11 = ((insn >> 20) & 1) as i32;
        let bits10_1 = ((insn >> 21) & 0x3FF) as i32;
        let imm = (bit20 << 20) | (bits19_12 << 12) | (bit11 << 11) | (bits10_1 << 1);
        // Sign-extend from bit 20
        ((imm << 11) >> 11) as i64
    }

    // ========================================================================
    // Instruction Lifting
    // ========================================================================

    /// Lift a single 32-bit RISC-V instruction
    pub(super) fn lift_insn32(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let opcode = insn & 0x7F;

        match opcode {
            0x37 => self.lift_lui(insn, addr, ctx),
            0x17 => self.lift_auipc(insn, addr, ctx),
            0x6F => self.lift_jal(insn, addr, ctx),
            0x67 => self.lift_jalr(insn, addr, ctx),
            0x63 => self.lift_branch(insn, addr, ctx),
            0x03 => self.lift_load(insn, addr, ctx),
            0x23 => self.lift_store(insn, addr, ctx),
            0x13 => self.lift_op_imm(insn, addr, ctx),
            0x1B if self.xlen == 64 => self.lift_op_imm32(insn, addr, ctx),
            0x33 => self.lift_op(insn, addr, ctx),
            0x3B if self.xlen == 64 => self.lift_op32(insn, addr, ctx),
            0x0F => self.lift_fence(insn, addr, ctx),
            0x73 => self.lift_system(insn, addr, ctx),
            0x2F if self.extensions.a || self.extensions.zacas => self.lift_atomic(insn, addr, ctx),
            // FP and RVV load/store share major opcodes 0x07 and 0x27. Gate on
            // `f || v` matching the direct decoder so RVV memory ops lift even
            // when F is disabled (while FP forms stay illegal without F).
            0x07 if self.extensions.f || self.extensions.v => self.lift_fp_ldst(insn, addr, ctx),
            0x27 if self.extensions.f || self.extensions.v => self.lift_fp_ldst(insn, addr, ctx),
            0x53 if self.extensions.f => self.lift_op_fp(insn, addr, ctx),
            // Fused multiply-add family (FMADD/FMSUB/FNMSUB/FNMADD .S/.D/.H).
            0x43 | 0x47 | 0x4b | 0x4f if self.extensions.f => self.lift_fp_fma(insn, addr, ctx),
            // OP-V (0x57): vector arithmetic + vset{i}vl{i} configuration. All
            // RVV ops route to the opaque RvVector engine.
            0x57 => self.lift_vector(insn, addr, ctx),
            // Custom-0, custom-1 and custom-2 hold the vendor extensions.
            0x0b | 0x2b | 0x5b => self.lift_vendor(insn, addr, ctx),
            _ => Err(LiftError::InvalidEncoding {
                addr,
                bytes: insn.to_le_bytes().to_vec(),
            }),
        }
    }

    /// LUI: Load Upper Immediate
    pub(super) fn lift_lui(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let imm = Self::imm_u(insn);

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            ops.push(SmirOp::new(
                ctx.next_op_id(),
                addr,
                OpKind::Mov {
                    dst,
                    src: SrcOperand::Imm(imm),
                    width: self.op_width(),
                },
            ));
        }

        Ok((ops, ControlFlow::NextInsn))
    }

    /// AUIPC: Add Upper Immediate to PC
    pub(super) fn lift_auipc(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let rd = Self::rd(insn);
        let imm = Self::imm_u(insn);
        let result = (addr as i64).wrapping_add(imm);

        let mut ops = Vec::new();

        if let Some(dst) = self.def_x_reg(rd, ctx) {
            ops.push(SmirOp::new(
                ctx.next_op_id(),
                addr,
                OpKind::Mov {
                    dst,
                    src: SrcOperand::Imm(result),
                    width: self.op_width(),
                },
            ));
        }

        Ok((ops, ControlFlow::NextInsn))
    }

    /// Hypervisor memory instructions (HLV*/HSV*) are modeled like direct
    /// loads/stores in the local RISC-V interpreter.
    pub(super) fn lift_hypervisor_mem(
        &mut self,
        insn: u32,
        addr: GuestAddr,
        ctx: &mut LiftContext,
    ) -> Result<(Vec<SmirOp>, ControlFlow), LiftError> {
        let d = rv_decode(insn, self.rv_xlen(), &self.decoder_isa());
        if d.is_illegal() {
            return Err(LiftError::InvalidEncoding {
                addr,
                bytes: insn.to_le_bytes().to_vec(),
            });
        }

        let base = self.get_x_reg(d.rs1, ctx);
        let mut ops = Vec::new();

        match d.op {
            RvOp::HlvB
            | RvOp::HlvBu
            | RvOp::HlvH
            | RvOp::HlvHu
            | RvOp::HlvxHu
            | RvOp::HlvW
            | RvOp::HlvWu
            | RvOp::HlvxWu
            | RvOp::HlvD => {
                let (width, sign) = match d.op {
                    RvOp::HlvB => (MemWidth::B1, SignExtend::Sign),
                    RvOp::HlvBu => (MemWidth::B1, SignExtend::Zero),
                    RvOp::HlvH => (MemWidth::B2, SignExtend::Sign),
                    RvOp::HlvHu | RvOp::HlvxHu => (MemWidth::B2, SignExtend::Zero),
                    RvOp::HlvW => (MemWidth::B4, SignExtend::Sign),
                    RvOp::HlvWu | RvOp::HlvxWu => (MemWidth::B4, SignExtend::Zero),
                    RvOp::HlvD => (MemWidth::B8, SignExtend::Sign),
                    _ => unreachable!(),
                };
                // x0 suppresses only the register write, not the access.
                let dst = self
                    .def_x_reg(d.rd, ctx)
                    .unwrap_or_else(|| ctx.alloc_vreg());
                ops.push(SmirOp::new(
                    ctx.next_op_id(),
                    addr,
                    OpKind::Load {
                        dst,
                        addr: Address::Direct(base),
                        width,
                        sign,
                    },
                ));
            }
            RvOp::HsvB | RvOp::HsvH | RvOp::HsvW | RvOp::HsvD => {
                let width = match d.op {
                    RvOp::HsvB => MemWidth::B1,
                    RvOp::HsvH => MemWidth::B2,
                    RvOp::HsvW => MemWidth::B4,
                    RvOp::HsvD => MemWidth::B8,
                    _ => unreachable!(),
                };
                let src = self.get_x_reg(d.rs2, ctx);
                ops.push(SmirOp::new(
                    ctx.next_op_id(),
                    addr,
                    OpKind::Store {
                        src,
                        addr: Address::Direct(base),
                        width,
                    },
                ));
            }
            _ => {
                return Err(LiftError::InvalidEncoding {
                    addr,
                    bytes: insn.to_le_bytes().to_vec(),
                });
            }
        }

        Ok((ops, ControlFlow::NextInsn))
    }
}
