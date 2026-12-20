//! State-backed RISC-V-to-AArch64 SMIR lowerer.
//!
//! Lowered code uses the AAPCS64 `extern "C" fn(*mut RiscVGuestRegs)` ABI.
//! X19 is the persistent guest-state pointer, architectural registers are
//! loaded/stored through that state, and SSA temporaries occupy stack slots.
//! The initial backend deliberately admits the scalar I/M/C/Zb-shaped SMIR
//! primitives plus precise helper-backed loads and stores. Operations outside
//! that boundary return [`LowerError`] and remain interpreter-exact.

mod atomics;
mod encoding;
mod helpers;
mod integer;
mod memory;
mod registers;

use std::collections::{HashMap, HashSet};

use crate::abi::riscv::helpers::{
    RISCV_FP_RESULT_INVALID, RiscVAtomicOpCode, RiscVFpOpCode, RiscVIntCryptoOpCode,
    RiscVMemoryOrderCode,
};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{
    Address, ArchReg, AtomicOp, BlockId, Condition, MemWidth, MemoryOrder, OpWidth, RiscVReg,
    SignExtend, SrcOperand, VReg, VirtualId,
};
use crate::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, TrapKind};
use crate::lower::{CodeBuffer, LowerError, LowerResult, Relocation, SmirLowerer};
use rax_model_riscv::Op as RvOp;

// AAPCS64: X19 is callee-saved. All arithmetic registers below are caller-saved
// and may be destroyed by helper calls. Virtual values are therefore always
// materialized in the frame rather than retained across operations.
const STATE: u8 = 19;
const ACC: u8 = 9;
const RHS: u8 = 10;
const TMP0: u8 = 11;
const TMP1: u8 = 12;
const HI: u8 = 13;
const TARGET: u8 = 16;
const ADDR: u8 = 1;

const RV_VLENB: i64 = 16;

const EXIT_RETURN: i64 = 0;
const EXIT_TRAP: i64 = 1;
const EXIT_SYSCALL: i64 = 2;
const EXIT_BREAKPOINT: i64 = 3;
const EXIT_BUDGET: i64 = 4;

#[derive(Clone, Copy)]
enum BinOp {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shift {
    Lsl,
    Lsr,
    Asr,
    Ror,
    Rol,
}

#[derive(Clone, Copy)]
struct BranchFixup {
    offset: usize,
    target: BlockId,
    nonzero_reg: Option<u8>,
}

/// Lower scalar RISC-V SMIR to AArch64 using an explicit state pointer.
pub struct RiscVAarch64Lowerer {
    code: CodeBuffer,
    block_offsets: HashMap<BlockId, usize>,
    branch_fixups: Vec<BranchFixup>,
    virtual_slots: HashMap<VirtualId, u32>,
    frame_size: usize,
    relocations: Vec<Relocation>,
    return_pcs: HashMap<BlockId, u64>,
    fast_tlb: bool,
    block_insn_counts: HashMap<BlockId, u64>,
    backedges: HashMap<(BlockId, BlockId), u64>,
}

impl RiscVAarch64Lowerer {
    pub fn new() -> Self {
        Self {
            code: CodeBuffer::with_capacity(4096),
            block_offsets: HashMap::new(),
            branch_fixups: Vec::new(),
            virtual_slots: HashMap::new(),
            frame_size: 0,
            relocations: Vec::new(),
            return_pcs: HashMap::new(),
            fast_tlb: false,
            block_insn_counts: HashMap::new(),
            backedges: HashMap::new(),
        }
    }

    /// Set exact dispatcher resume PCs for blocks whose terminator returns.
    pub fn set_return_pcs(&mut self, pcs: HashMap<BlockId, u64>) {
        self.return_pcs = pcs;
    }

    /// Enable inline 1024-entry direct-mapped fast-TLB probes for scalar loads/stores.
    pub fn set_fast_tlb(&mut self, on: bool) {
        self.fast_tlb = on;
    }

    /// Set pre-optimization guest instruction counts retired upon completing each block.
    pub fn set_block_insn_counts(&mut self, counts: HashMap<BlockId, u64>) {
        self.block_insn_counts = counts;
    }

    /// Mark `(from, to) -> target_guest_pc` edges as budgeted loop backedges.
    pub fn set_backedges(&mut self, backedges: HashMap<(BlockId, BlockId), u64>) {
        self.backedges = backedges;
    }

    fn emit_cond_branch_placeholder(&mut self, cond: u32) -> usize {
        let offset = self.code.position();
        self.emit(0x5400_0000 | cond);
        offset
    }

    fn patch_cond_branch_to_current(&mut self, offset: usize, cond: u32) -> Result<(), LowerError> {
        let target = self.code.position();
        let delta = target as i64 - offset as i64;
        if delta % 4 != 0 || !(-(1 << 20)..(1 << 20)).contains(&delta) {
            return Err(LowerError::RelocationOutOfRange { offset, target });
        }
        let imm19 = ((delta / 4) as u32) & 0x7ffff;
        self.code
            .patch_i32(offset, (0x5400_0000 | (imm19 << 5) | cond) as i32);
        Ok(())
    }

    fn emit_arch_exit(&mut self, pc: u64, reason: i64) -> Result<(), LowerError> {
        self.emit_mov_imm(ACC, pc as i64, OpWidth::W64)?;
        self.emit_mov_imm(RHS, reason, OpWidth::W64)?;
        self.emit_ldst_unsigned(ACC, STATE, false, Regs::PC_OFFSET as u32);
        self.emit_ldst_unsigned(RHS, STATE, false, Regs::EXIT_REASON_OFFSET as u32);
        self.emit_epilogue()
    }

    fn emit_trap_unless_one(&mut self, status: u8, pc: u64) -> Result<(), LowerError> {
        self.emit_addsub_imm(31, status, 1, true, true, OpWidth::W64)?; // cmp status,#1
        let success = self.emit_cond_branch_placeholder(0); // b.eq
        self.emit_arch_exit(pc, EXIT_TRAP)?;
        self.patch_cond_branch_to_current(success, 0)
    }

    fn emit_uncond_branch_placeholder(&mut self) -> usize {
        let offset = self.code.position();
        self.emit(0x1400_0000);
        offset
    }

    fn patch_uncond_branch_to_current(&mut self, offset: usize) -> Result<(), LowerError> {
        let target = self.code.position();
        let delta = target as i64 - offset as i64;
        let imm = delta / 4;
        if delta % 4 != 0 || !(-(1 << 25)..(1 << 25)).contains(&imm) {
            return Err(LowerError::RelocationOutOfRange { offset, target });
        }
        self.code
            .patch_i32(offset, (0x1400_0000 | ((imm as u32) & 0x03ff_ffff)) as i32);
        Ok(())
    }

    fn lower_op(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        match &op.kind {
            OpKind::Nop => self.emit(0xd503_201f),
            OpKind::SpinHint => self.emit(0xd503_203f), // YIELD
            OpKind::Fence { .. } => self.emit(0xd503_3bbf), // dmb ish
            OpKind::Mov { dst, src, width } => {
                self.load_src_to(src, ACC, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_binop(*dst, *src1, src2, *width, *flags, BinOp::Add)?,
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_binop(*dst, *src1, src2, *width, *flags, BinOp::Sub)?,
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_binop(*dst, *src1, src2, *width, *flags, BinOp::And)?,
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_binop(*dst, *src1, src2, *width, *flags, BinOp::Or)?,
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_binop(*dst, *src1, src2, *width, *flags, BinOp::Xor)?,
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::require_no_flags(*flags, "AndNot")?;
                self.load_vreg_to(*src1, ACC, *width)?;
                self.load_src_to(src2, RHS, *width)?;
                self.emit_logic_reg(ACC, ACC, RHS, 0, true, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Not { dst, src, width } => {
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_logic_reg(ACC, 31, ACC, 0b01, true, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                Self::require_no_flags(*flags, "Neg")?;
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_addsub_reg(ACC, 31, ACC, true, false, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, Shift::Lsl)?,
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, Shift::Lsr)?,
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, Shift::Asr)?,
            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, Shift::Ror)?,
            OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, Shift::Rol)?,
            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.lower_mul(*dst_lo, *dst_hi, *src1, src2, *width, *flags, false)?,
            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.lower_mul(*dst_lo, *dst_hi, *src1, src2, *width, *flags, true)?,
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            } => self.lower_div(*quot, *rem, *src1, src2, *width, *flags, false)?,
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            } => self.lower_div(*quot, *rem, *src1, src2, *width, *flags, true)?,
            OpKind::Cmp { src1, src2, width } => {
                self.load_vreg_to(*src1, ACC, *width)?;
                self.load_src_to(src2, RHS, *width)?;
                if matches!(width, OpWidth::W8 | OpWidth::W16) {
                    // Top-align narrow operands into W32 so SUBS produces exact
                    // N, Z, C, and V flags for both signed and unsigned tests.
                    let shift = 32 - width.bits();
                    self.emit_bitfield(ACC, ACC, false, 32 - shift, 31 - shift, OpWidth::W32)?;
                    self.emit_bitfield(RHS, RHS, false, 32 - shift, 31 - shift, OpWidth::W32)?;
                }
                self.emit_addsub_reg(31, ACC, RHS, true, true, *width)?;
            }
            OpKind::SetCC { dst, cond, .. } | OpKind::TestCondition { dst, cond } => {
                if *cond == Condition::Always {
                    self.emit_mov_imm(ACC, 1, OpWidth::W64)?;
                } else {
                    let code = Self::condition_code(*cond)?;
                    self.emit_cond_select(ACC, 31, 31, code ^ 1, true, OpWidth::W64)?;
                }
                self.store_reg_to(*dst, ACC, OpWidth::W64)?;
            }
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                self.load_vreg_to(*src_false, ACC, *width)?;
                self.load_vreg_to(*src_true, RHS, *width)?;
                self.load_vreg_to(*cond, TMP0, OpWidth::W64)?;
                self.emit_addsub_imm(31, TMP0, 0, true, true, OpWidth::W64)?;
                self.emit_cond_select(ACC, RHS, ACC, 1, false, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::sf(*from_width)?;
                Self::sf(*to_width)?;
                self.load_vreg_to(*src, ACC, *to_width)?;
                if from_width.bits() < to_width.bits() {
                    self.emit_bitfield(ACC, ACC, false, 0, from_width.bits() - 1, *to_width)?;
                }
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::sf(*from_width)?;
                Self::sf(*to_width)?;
                self.load_vreg_to(*src, ACC, *to_width)?;
                if from_width.bits() < to_width.bits() {
                    self.emit_bitfield(ACC, ACC, true, 0, from_width.bits() - 1, *to_width)?;
                }
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::Truncate {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::sf(*from_width)?;
                Self::sf(*to_width)?;
                self.load_vreg_to(*src, ACC, *to_width)?;
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::Clz { dst, src, width } => {
                if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V AArch64 CLZ width {width:?}"),
                    });
                }
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_dp1(ACC, ACC, 0b000100, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Ctz { dst, src, width } => {
                if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V AArch64 CTZ width {width:?}"),
                    });
                }
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_dp1(ACC, ACC, 0b000000, *width)?;
                self.emit_dp1(ACC, ACC, 0b000100, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Popcnt { dst, src, width } => self.lower_popcnt(*dst, *src, *width)?,
            OpKind::Bswap { dst, src, width } => {
                if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V AArch64 BSWAP width {width:?}"),
                    });
                }
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_dp1(
                    ACC,
                    ACC,
                    if *width == OpWidth::W32 {
                        0b000010
                    } else {
                        0b000011
                    },
                    *width,
                )?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Rbit { dst, src, width } => {
                if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V AArch64 RBIT width {width:?}"),
                    });
                }
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_dp1(ACC, ACC, 0b000000, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => self.lower_load(*dst, addr, *width, *sign, op.guest_pc)?,
            OpKind::Store { src, addr, width } => {
                self.lower_store(*src, addr, *width, op.guest_pc)?
            }
            OpKind::AtomicRmw {
                dst,
                addr,
                src,
                op: atomic_op,
                width,
                order,
            } => {
                self.lower_atomic_rmw(*dst, addr, *src, *atomic_op, *width, *order, op.guest_pc)?
            }
            OpKind::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                order,
            } => self.lower_cas(
                *dst,
                *success,
                addr,
                *expected,
                *new_val,
                *width,
                *order,
                op.guest_pc,
            )?,
            OpKind::CasPair {
                dst_lo,
                dst_hi,
                success,
                addr,
                expected_lo,
                expected_hi,
                new_lo,
                new_hi,
                order,
                failure_order,
            } => self.lower_cas_pair(
                *dst_lo,
                *dst_hi,
                *success,
                addr,
                *expected_lo,
                *expected_hi,
                *new_lo,
                *new_hi,
                *order,
                *failure_order,
                op.guest_pc,
            )?,
            OpKind::LoadExclusive {
                dst,
                addr,
                width,
                order,
            } => {
                self.lower_load_exclusive(*dst, addr, *width, op.guest_pc)?;
                if matches!(
                    order,
                    MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
                ) {
                    self.emit(0xd503_3bbf); // dmb ish
                }
            }
            OpKind::StoreExclusive {
                status,
                src,
                addr,
                width,
                order,
            } => {
                if matches!(
                    order,
                    MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
                ) {
                    self.emit(0xd503_3bbf); // dmb ish
                }
                self.lower_store_exclusive(*status, *src, addr, *width, op.guest_pc)?;
                if matches!(
                    order,
                    MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
                ) {
                    self.emit(0xd503_3bbf); // dmb ish
                }
            }
            OpKind::ClearExclusive => self.lower_clear_exclusive()?,
            OpKind::RvIntCrypto {
                dst,
                src1,
                src2,
                op,
                imm,
                xlen,
            } => self.lower_int_crypto(*dst, *src1, *src2, *op, *imm, *xlen)?,
            OpKind::RvFp {
                dst,
                fcsr_dst,
                src1,
                src2,
                src3,
                fcsr_src,
                op: fp_op,
                rm_field,
                xlen,
            } => self.lower_rv_fp(
                *dst,
                *fcsr_dst,
                *src1,
                *src2,
                *src3,
                *fcsr_src,
                *fp_op,
                *rm_field,
                *xlen,
                op.guest_pc,
            )?,
            OpKind::RvVector {
                insn, xlen, state, ..
            } => self.lower_rv_vector(*insn, *xlen, state, op.guest_pc)?,
            OpKind::Breakpoint => self.emit_arch_exit(op.guest_pc, EXIT_BREAKPOINT)?,
            OpKind::Syscall { .. } => self.emit_arch_exit(op.guest_pc, EXIT_SYSCALL)?,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V state-backed AArch64 lowering for {other:?}"),
                });
            }
        }
        Ok(())
    }

    fn return_pc(&self, block: &SmirBlock) -> u64 {
        self.return_pcs.get(&block.id).copied().unwrap_or_else(|| {
            block
                .ops
                .last()
                .map(|op| op.guest_pc.wrapping_add(4))
                .unwrap_or(block.guest_pc)
        })
    }

    fn emit_branch_or_backedge(
        &mut self,
        from: BlockId,
        target: BlockId,
    ) -> Result<(), LowerError> {
        if let Some(&target_pc) = self.backedges.get(&(from, target)) {
            self.emit_ldst_unsigned(TMP0, STATE, true, Regs::EXIT_REQUEST_PTR_OFFSET as u32);
            let null_kick = self.code.position();
            self.emit(0xb400_0000 | u32::from(TMP0)); // cbz tmp0, skip_kick
            // ldr w(TMP0), [TMP0] (zero-extends to x(TMP0))
            self.emit(0xb940_0000 | (u32::from(TMP0) << 5) | u32::from(TMP0));
            let kicked = self.code.position();
            self.emit(0xb500_0000 | u32::from(TMP0)); // cbnz tmp0, exit
            // Patch null_kick to current position
            {
                let delta = ((self.code.position() as i64 - null_kick as i64) / 4) as i32;
                let word = 0xb400_0000 | (((delta as u32) & 0x7_ffff) << 5) | u32::from(TMP0);
                self.code.patch_u32(null_kick, word);
            }
            self.emit_ldst_unsigned(TMP0, STATE, true, Regs::LOOP_BUDGET_OFFSET as u32);
            self.emit_addsub_imm(TMP0, TMP0, 1, true, true, OpWidth::W64)?;
            self.emit_ldst_unsigned(TMP0, STATE, false, Regs::LOOP_BUDGET_OFFSET as u32);
            let exhausted_loop = self.emit_cond_branch_placeholder(9);
            self.emit_ldst_unsigned(TMP0, STATE, true, Regs::RETIRED_COUNT_OFFSET as u32);
            self.emit_ldst_unsigned(TMP1, STATE, true, Regs::RETIREMENT_BUDGET_OFFSET as u32);
            self.emit_addsub_reg(31, TMP0, TMP1, true, true, OpWidth::W64)?;
            let exhausted_ret = self.emit_cond_branch_placeholder(2);
            let offset = self.code.position();
            self.emit(0x1400_0000);
            self.branch_fixups.push(BranchFixup {
                offset,
                target,
                nonzero_reg: None,
            });
            // Patch kicked cbnz to current exit stub
            {
                let delta = ((self.code.position() as i64 - kicked as i64) / 4) as i32;
                let word = 0xb500_0000 | (((delta as u32) & 0x7_ffff) << 5) | u32::from(TMP0);
                self.code.patch_u32(kicked, word);
            }
            self.patch_cond_branch_to_current(exhausted_loop, 9)?;
            self.patch_cond_branch_to_current(exhausted_ret, 2)?;
            self.emit_arch_exit(target_pc, EXIT_BUDGET)
        } else {
            let offset = self.code.position();
            self.emit(0x1400_0000);
            self.branch_fixups.push(BranchFixup {
                offset,
                target,
                nonzero_reg: None,
            });
            Ok(())
        }
    }

    fn lower_terminator(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        match &block.terminator {
            Terminator::Branch { target } => {
                self.emit_branch_or_backedge(block.id, *target)?;
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                self.load_vreg_to(*cond, ACC, OpWidth::W64)?;
                if !self.backedges.contains_key(&(block.id, *true_target))
                    && !self.backedges.contains_key(&(block.id, *false_target))
                {
                    let cbnz = self.code.position();
                    self.emit(0xb500_0000 | u32::from(ACC));
                    self.branch_fixups.push(BranchFixup {
                        offset: cbnz,
                        target: *true_target,
                        nonzero_reg: Some(ACC),
                    });
                    let branch = self.code.position();
                    self.emit(0x1400_0000);
                    self.branch_fixups.push(BranchFixup {
                        offset: branch,
                        target: *false_target,
                        nonzero_reg: None,
                    });
                } else {
                    self.emit_addsub_imm(31, ACC, 0, true, true, OpWidth::W64)?;
                    let take_false = self.emit_cond_branch_placeholder(0); // b.eq
                    self.emit_branch_or_backedge(block.id, *true_target)?;
                    self.patch_cond_branch_to_current(take_false, 0)?;
                    self.emit_branch_or_backedge(block.id, *false_target)?;
                }
            }
            Terminator::Switch {
                index,
                targets,
                default,
            } => {
                self.load_vreg_to(*index, ACC, OpWidth::W64)?;
                for (case_val, target) in targets.iter().enumerate() {
                    self.emit_mov_imm(RHS, case_val as i64, OpWidth::W64)?;
                    self.emit_addsub_reg(31, ACC, RHS, true, true, OpWidth::W64)?;
                    let not_match = self.emit_cond_branch_placeholder(1); // b.ne
                    let offset = self.code.position();
                    self.emit(0x1400_0000);
                    self.branch_fixups.push(BranchFixup {
                        offset,
                        target: *target,
                        nonzero_reg: None,
                    });
                    self.patch_cond_branch_to_current(not_match, 1)?;
                }
                let offset = self.code.position();
                self.emit(0x1400_0000);
                self.branch_fixups.push(BranchFixup {
                    offset,
                    target: *default,
                    nonzero_reg: None,
                });
            }
            Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => match target {
                CallTarget::GuestAddr(addr) => self.emit_arch_exit(*addr, EXIT_RETURN)?,
                CallTarget::Indirect(reg) => {
                    self.load_vreg_to(*reg, ACC, OpWidth::W64)?;
                    self.emit_mov_imm(RHS, EXIT_RETURN, OpWidth::W64)?;
                    self.emit_ldst_unsigned(ACC, STATE, false, Regs::PC_OFFSET as u32);
                    self.emit_ldst_unsigned(RHS, STATE, false, Regs::EXIT_REASON_OFFSET as u32);
                    self.emit_epilogue()?;
                }
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V state-backed AArch64 call target {other:?}"),
                    });
                }
            },
            Terminator::IndirectBranch { target, .. } => {
                self.load_vreg_to(*target, ACC, OpWidth::W64)?;
                self.emit_mov_imm(RHS, EXIT_RETURN, OpWidth::W64)?;
                self.emit_ldst_unsigned(ACC, STATE, false, Regs::PC_OFFSET as u32);
                self.emit_ldst_unsigned(RHS, STATE, false, Regs::EXIT_REASON_OFFSET as u32);
                self.emit_epilogue()?;
            }
            Terminator::Return { .. } => {
                self.emit_arch_exit(self.return_pc(block), EXIT_RETURN)?;
            }
            Terminator::Trap { kind } => {
                let reason = match kind {
                    TrapKind::SystemCall => EXIT_SYSCALL,
                    TrapKind::Breakpoint => EXIT_BREAKPOINT,
                    _ => EXIT_TRAP,
                };
                let pc = block
                    .ops
                    .last()
                    .map(|op| op.guest_pc)
                    .unwrap_or(block.guest_pc);
                self.emit_arch_exit(pc, reason)?;
            }
            Terminator::Unreachable => self.emit_arch_exit(block.guest_pc, EXIT_TRAP)?,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V state-backed AArch64 terminator {other:?}"),
                });
            }
        }
        Ok(())
    }

    fn lower_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        if !block.phis.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V AArch64 block {:?} contains phi nodes", block.id),
            });
        }
        self.block_offsets.insert(block.id, self.code.position());
        for op in &block.ops {
            self.lower_op(op)?;
        }
        if let Some(&count) = self.block_insn_counts.get(&block.id)
            && count > 0
        {
            self.emit_mov_imm(TMP0, count as i64, OpWidth::W64)?;
            self.emit_ldst_unsigned(ACC, STATE, true, Regs::RETIRED_COUNT_OFFSET as u32);
            self.emit_addsub_reg(ACC, ACC, TMP0, false, false, OpWidth::W64)?;
            self.emit_ldst_unsigned(ACC, STATE, false, Regs::RETIRED_COUNT_OFFSET as u32);
        }
        self.lower_terminator(block)
    }

    fn fixup_branches(&mut self) -> Result<(), LowerError> {
        for fixup in self.branch_fixups.drain(..).collect::<Vec<_>>() {
            let Some(&target) = self.block_offsets.get(&fixup.target) else {
                return Err(LowerError::UndefinedLabel {
                    label: format!("block_{}", fixup.target.0),
                });
            };
            let delta = target as i64 - fixup.offset as i64;
            if delta % 4 != 0 {
                return Err(LowerError::RelocationOutOfRange {
                    offset: fixup.offset,
                    target,
                });
            }
            let word = if let Some(reg) = fixup.nonzero_reg {
                let imm = delta / 4;
                if !(-(1 << 18)..(1 << 18)).contains(&imm) {
                    return Err(LowerError::RelocationOutOfRange {
                        offset: fixup.offset,
                        target,
                    });
                }
                0xb500_0000 | (((imm as u32) & 0x7ffff) << 5) | u32::from(reg)
            } else {
                let imm = delta / 4;
                if !(-(1 << 25)..(1 << 25)).contains(&imm) {
                    return Err(LowerError::RelocationOutOfRange {
                        offset: fixup.offset,
                        target,
                    });
                }
                0x1400_0000 | ((imm as u32) & 0x03ff_ffff)
            };
            self.code.patch_i32(fixup.offset, word as i32);
        }
        Ok(())
    }
}

impl Default for RiscVAarch64Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl SmirLowerer for RiscVAarch64Lowerer {
    fn target_arch(&self) -> &'static str {
        "aarch64"
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        self.code.clear();
        self.block_offsets.clear();
        self.branch_fixups.clear();
        self.relocations.clear();
        self.collect_virtuals(func)?;

        let entry_offset = self.code.position();
        self.emit_prologue()?;
        let Some(entry) = func.get_block(func.entry) else {
            return Err(LowerError::UndefinedLabel {
                label: format!("entry block {}", func.entry.0),
            });
        };
        self.lower_block(entry)?;
        for block in &func.blocks {
            if block.id != func.entry {
                self.lower_block(block)?;
            }
        }
        self.fixup_branches()?;

        Ok(LowerResult {
            code_size: self.code.len(),
            entry_offset,
            block_offsets: self.block_offsets.clone(),
            relocations: self.relocations.clone(),
            stack_size: self.frame_size + 32,
        })
    }

    fn code_buffer(&self) -> &CodeBuffer {
        &self.code
    }

    fn finalize(&mut self) -> Result<Vec<u8>, LowerError> {
        Ok(self.code.as_slice().to_vec())
    }
}

fn align16(value: usize) -> usize {
    (value + 15) & !15
}
