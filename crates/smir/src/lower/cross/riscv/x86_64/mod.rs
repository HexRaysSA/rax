//! State-backed RISC-V-to-x86-64 SMIR lowerer.
//!
//! Lowered code uses the `extern "sysv64" fn(*mut RiscVGuestRegs)` ABI. RDI
//! remains the persistent guest-state pointer, architectural registers are
//! loaded/stored through that state, and SSA temporaries occupy stack slots.
//! This is intentionally separate from [`crate::lower::x86_64`], whose
//! execution ABI identity-maps an x86 guest register file onto the host GPRs.

mod atomics;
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
    ShiftOp, SignExtend, SrcOperand, VReg, VirtualId,
};
use crate::ir::{CallTarget, SmirBlock, SmirFunction, Terminator, TrapKind};
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::{X86Cond, X86Emitter};
use crate::lower::{CodeBuffer, LowerError, LowerResult, RelocKind, Relocation, SmirLowerer};
use rax_model_riscv::Op as RvOp;

const STATE: PhysReg = PhysReg::Rdi;
const ACC: PhysReg = PhysReg::Rax;
const HI: PhysReg = PhysReg::Rdx;
const RHS: PhysReg = PhysReg::Rcx;
const TMP0: PhysReg = PhysReg::R8;
const TMP1: PhysReg = PhysReg::R9;
const TMP2: PhysReg = PhysReg::R10;
const TARGET: PhysReg = PhysReg::R11;
const ADDR: PhysReg = PhysReg::Rsi;

/// `vlenb` is a read-only architectural constant for the 128-bit RVV state
/// represented by [`RiscVGuestRegs`](crate::abi::riscv::registers::RiscVGuestRegs).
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

/// Lower scalar RISC-V SMIR to x86-64 using an explicit state pointer.
pub struct RiscVX86_64Lowerer {
    code: CodeBuffer,
    block_offsets: HashMap<BlockId, usize>,
    pending_jumps: Vec<(usize, BlockId, RelocKind)>,
    virtual_slots: HashMap<VirtualId, i32>,
    frame_size: usize,
    relocations: Vec<Relocation>,
    /// Optional exact PC for a block that returns to the dispatcher.  This is
    /// required for compressed-instruction blocks because operation metadata
    /// records the instruction start but not its byte length.
    return_pcs: HashMap<BlockId, u64>,
    fast_tlb: bool,
    block_insn_counts: HashMap<BlockId, u64>,
    backedges: HashMap<(BlockId, BlockId), u64>,
}

impl RiscVX86_64Lowerer {
    pub fn new() -> Self {
        Self {
            code: CodeBuffer::with_capacity(4096),
            block_offsets: HashMap::new(),
            pending_jumps: Vec::new(),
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

    fn emit_jcc_placeholder(&mut self, cond: X86Cond) -> usize {
        let start = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jcc_rel32(cond, 0);
        start + 2
    }

    fn emit_jmp_placeholder(&mut self) -> usize {
        let start = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jmp_rel32(0);
        start + 1
    }

    fn patch_rel32_to_current(&mut self, offset: usize) -> Result<(), LowerError> {
        let target = self.code.position();
        let rel = target as i64 - offset as i64 - 4;
        if !(i32::MIN as i64..=i32::MAX as i64).contains(&rel) {
            return Err(LowerError::RelocationOutOfRange { offset, target });
        }
        self.code.patch_i32(offset, rel as i32);
        Ok(())
    }

    fn lower_op(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        match &op.kind {
            OpKind::Nop | OpKind::Fence { .. } => {
                let mut e = X86Emitter::new(&mut self.code);
                if matches!(op.kind, OpKind::Fence { .. }) {
                    e.emit_mfence();
                } else {
                    e.emit_nop();
                }
            }
            OpKind::SpinHint => {
                self.code.emit_bytes(&[0xF3, 0x90]); // PAUSE
            }
            OpKind::Mov { dst, src, width } => {
                Self::require_scalar_width(*width, "Mov")?;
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
                Self::require_scalar_width(*width, "AndNot")?;
                self.load_vreg_to(*src1, ACC, *width)?;
                self.load_src_to(src2, RHS, *width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_not(RHS, *width);
                    e.emit_and_rr(ACC, RHS, *width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Not { dst, src, width } => {
                Self::require_scalar_width(*width, "Not")?;
                self.load_vreg_to(*src, ACC, *width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_not(ACC, *width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                Self::require_no_flags(*flags, "Neg")?;
                Self::require_scalar_width(*width, "Neg")?;
                self.load_vreg_to(*src, ACC, *width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_neg(ACC, *width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, ShiftOp::Lsl, false)?,
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, ShiftOp::Lsr, false)?,
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, ShiftOp::Asr, false)?,
            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, ShiftOp::Ror, false)?,
            OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(*dst, *src, amount, *width, *flags, ShiftOp::Ror, true)?,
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
                Self::require_scalar_width(*width, "Cmp")?;
                self.load_vreg_to(*src1, ACC, *width)?;
                self.load_src_to(src2, RHS, *width)?;
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_cmp_rr(ACC, RHS, *width);
            }
            OpKind::SetCC { dst, cond, .. } | OpKind::TestCondition { dst, cond } => {
                let mut e = X86Emitter::new(&mut self.code);
                if *cond == Condition::Always {
                    e.emit_mov_ri(ACC, 1, OpWidth::W32);
                } else {
                    e.emit_setcc(X86Cond::from_condition(*cond), ACC);
                    e.emit_movzx(ACC, ACC, OpWidth::W8, OpWidth::W64);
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
                Self::require_scalar_width(*width, "Select")?;
                self.load_vreg_to(*src_false, ACC, *width)?;
                self.load_vreg_to(*src_true, RHS, *width)?;
                self.load_vreg_to(*cond, TMP0, OpWidth::W64)?;
                let cmov_width = if *width == OpWidth::W8 {
                    OpWidth::W16
                } else {
                    *width
                };
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_test_rr(TMP0, TMP0, OpWidth::W64);
                    e.emit_cmovcc(X86Cond::Ne, ACC, RHS, cmov_width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::require_scalar_width(*from_width, "ZeroExtend")?;
                Self::require_scalar_width(*to_width, "ZeroExtend")?;
                self.load_vreg_to(*src, ACC, *to_width)?;
                if from_width.bits() < to_width.bits() {
                    let mut e = X86Emitter::new(&mut self.code);
                    match from_width {
                        OpWidth::W8 | OpWidth::W16 => {
                            e.emit_movzx(ACC, ACC, *from_width, *to_width)
                        }
                        OpWidth::W32 => e.emit_mov_rr(ACC, ACC, OpWidth::W32),
                        OpWidth::W64 => {}
                        OpWidth::W128 => unreachable!("guarded above"),
                    }
                }
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::require_scalar_width(*from_width, "SignExtend")?;
                Self::require_scalar_width(*to_width, "SignExtend")?;
                self.load_vreg_to(*src, ACC, *to_width)?;
                if from_width.bits() < to_width.bits() {
                    let mut e = X86Emitter::new(&mut self.code);
                    match from_width {
                        OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => {
                            e.emit_movsx(ACC, ACC, *from_width, *to_width)
                        }
                        OpWidth::W64 => {}
                        OpWidth::W128 => unreachable!("guarded above"),
                    }
                }
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::Truncate {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::require_scalar_width(*from_width, "Truncate")?;
                Self::require_scalar_width(*to_width, "Truncate")?;
                self.load_vreg_to(*src, ACC, *to_width)?;
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::Clz { dst, src, width } => self.lower_clz(*dst, *src, *width)?,
            OpKind::Ctz { dst, src, width } => self.lower_ctz(*dst, *src, *width)?,
            OpKind::Popcnt { dst, src, width } => self.lower_popcnt(*dst, *src, *width)?,
            OpKind::Bswap { dst, src, width } => {
                if !matches!(width, OpWidth::W32 | OpWidth::W64) {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V BSWAP width {width:?}"),
                    });
                }
                self.load_vreg_to(*src, ACC, *width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_bswap(ACC, *width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Rbit { dst, src, width } => self.lower_rbit(*dst, *src, *width)?,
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
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mfence();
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
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mfence();
                }
                self.lower_store_exclusive(*status, *src, addr, *width, op.guest_pc)?;
                if matches!(
                    order,
                    MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
                ) {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mfence();
                }
            }
            OpKind::ClearExclusive => self.lower_clear_exclusive(),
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
            OpKind::Breakpoint => self.emit_arch_exit(op.guest_pc, EXIT_BREAKPOINT),
            OpKind::Syscall { .. } => self.emit_arch_exit(op.guest_pc, EXIT_SYSCALL),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V state-backed lowering for {other:?}"),
                });
            }
        }
        Ok(())
    }

    fn emit_arch_exit(&mut self, pc: u64, reason: i64) {
        self.emit_mov_imm(ACC, pc as i64, OpWidth::W64);
        self.emit_mov_imm(RHS, reason, OpWidth::W64);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_mr(STATE, Regs::PC_OFFSET, ACC, OpWidth::W64);
        e.emit_mov_mr(STATE, Regs::EXIT_REASON_OFFSET, RHS, OpWidth::W64);
        drop(e);
        self.emit_epilogue();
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
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, STATE, Regs::EXIT_REQUEST_PTR_OFFSET, OpWidth::W64);
                e.emit_test_rr(TMP0, TMP0, OpWidth::W64);
            }
            let null_kick = self.emit_jcc_placeholder(X86Cond::E);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, TMP0, 0, OpWidth::W32);
                e.emit_test_rr(TMP0, TMP0, OpWidth::W32);
            }
            let kicked = self.emit_jcc_placeholder(X86Cond::Ne);
            self.patch_rel32_to_current(null_kick)?;
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, STATE, Regs::LOOP_BUDGET_OFFSET, OpWidth::W64);
                e.emit_sub_ri(TMP0, 1, OpWidth::W64);
                e.emit_mov_mr(STATE, Regs::LOOP_BUDGET_OFFSET, TMP0, OpWidth::W64);
            }
            let exhausted_loop = self.emit_jcc_placeholder(X86Cond::Be);
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rm(TMP0, STATE, Regs::RETIRED_COUNT_OFFSET, OpWidth::W64);
                e.emit_mov_rm(TMP1, STATE, Regs::RETIREMENT_BUDGET_OFFSET, OpWidth::W64);
                e.emit_cmp_rr(TMP0, TMP1, OpWidth::W64);
            }
            let exhausted_ret = self.emit_jcc_placeholder(X86Cond::Ae);
            let offset = self.code.position();
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_jmp_rel32(0);
            }
            self.pending_jumps
                .push((offset + 1, target, RelocKind::PcRel32));
            self.patch_rel32_to_current(kicked)?;
            self.patch_rel32_to_current(exhausted_loop)?;
            self.patch_rel32_to_current(exhausted_ret)?;
            self.emit_arch_exit(target_pc, EXIT_BUDGET);
            Ok(())
        } else {
            let offset = self.code.position();
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_jmp_rel32(0);
            self.pending_jumps
                .push((offset + 1, target, RelocKind::PcRel32));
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
                    let jcc = self.code.position();
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_test_rr(ACC, ACC, OpWidth::W64);
                        e.emit_jcc_rel32(X86Cond::Ne, 0);
                    }
                    self.pending_jumps
                        .push((jcc + 5, *true_target, RelocKind::PcRel32));
                    let jmp = self.code.position();
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_jmp_rel32(0);
                    }
                    self.pending_jumps
                        .push((jmp + 1, *false_target, RelocKind::PcRel32));
                } else {
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_test_rr(ACC, ACC, OpWidth::W64);
                    }
                    let take_false = self.emit_jcc_placeholder(X86Cond::E);
                    self.emit_branch_or_backedge(block.id, *true_target)?;
                    self.patch_rel32_to_current(take_false)?;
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
                    self.emit_mov_imm(RHS, case_val as i64, OpWidth::W64);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_cmp_rr(ACC, RHS, OpWidth::W64);
                    }
                    let jcc = self.emit_jcc_placeholder(X86Cond::E);
                    self.pending_jumps.push((jcc, *target, RelocKind::PcRel32));
                }
                let jmp = self.emit_jmp_placeholder();
                self.pending_jumps.push((jmp, *default, RelocKind::PcRel32));
            }
            Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => match target {
                CallTarget::GuestAddr(addr) => self.emit_arch_exit(*addr, EXIT_RETURN),
                CallTarget::Indirect(reg) => {
                    self.load_vreg_to(*reg, ACC, OpWidth::W64)?;
                    self.emit_mov_imm(RHS, EXIT_RETURN, OpWidth::W64);
                    {
                        let mut e = X86Emitter::new(&mut self.code);
                        e.emit_mov_mr(STATE, Regs::PC_OFFSET, ACC, OpWidth::W64);
                        e.emit_mov_mr(STATE, Regs::EXIT_REASON_OFFSET, RHS, OpWidth::W64);
                    }
                    self.emit_epilogue();
                }
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V state-backed call target {other:?}"),
                    });
                }
            },
            Terminator::IndirectBranch { target, .. } => {
                self.load_vreg_to(*target, ACC, OpWidth::W64)?;
                self.emit_mov_imm(RHS, EXIT_RETURN, OpWidth::W64);
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mov_mr(STATE, Regs::PC_OFFSET, ACC, OpWidth::W64);
                    e.emit_mov_mr(STATE, Regs::EXIT_REASON_OFFSET, RHS, OpWidth::W64);
                }
                self.emit_epilogue();
            }
            Terminator::Return { .. } => {
                self.emit_arch_exit(self.return_pc(block), EXIT_RETURN);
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
                self.emit_arch_exit(pc, reason);
            }
            Terminator::Unreachable => self.emit_arch_exit(block.guest_pc, EXIT_TRAP),
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("RISC-V state-backed terminator {other:?}"),
                });
            }
        }
        Ok(())
    }

    fn lower_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        if !block.phis.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: format!("RISC-V block {:?} contains phi nodes", block.id),
            });
        }
        self.block_offsets.insert(block.id, self.code.position());
        for op in &block.ops {
            self.lower_op(op)?;
        }
        if let Some(&count) = self.block_insn_counts.get(&block.id)
            && count > 0
        {
            self.emit_mov_imm(TMP0, count as i64, OpWidth::W64);
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, STATE, Regs::RETIRED_COUNT_OFFSET, OpWidth::W64);
            e.emit_add_rr(ACC, TMP0, OpWidth::W64);
            e.emit_mov_mr(STATE, Regs::RETIRED_COUNT_OFFSET, ACC, OpWidth::W64);
        }
        self.lower_terminator(block)
    }

    fn fixup_jumps(&mut self) -> Result<(), LowerError> {
        for (offset, target, kind) in self.pending_jumps.drain(..).collect::<Vec<_>>() {
            let Some(&target_offset) = self.block_offsets.get(&target) else {
                return Err(LowerError::UndefinedLabel {
                    label: format!("block_{}", target.0),
                });
            };
            match kind {
                RelocKind::PcRel32 => {
                    let rel = target_offset as i64 - offset as i64 - 4;
                    if !(i32::MIN as i64..=i32::MAX as i64).contains(&rel) {
                        return Err(LowerError::RelocationOutOfRange {
                            offset,
                            target: target_offset,
                        });
                    }
                    self.code.patch_i32(offset, rel as i32);
                }
                other => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("RISC-V internal relocation {other:?}"),
                    });
                }
            }
        }
        Ok(())
    }
}

impl Default for RiscVX86_64Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl SmirLowerer for RiscVX86_64Lowerer {
    fn target_arch(&self) -> &'static str {
        "x86_64"
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        self.code.clear();
        self.block_offsets.clear();
        self.pending_jumps.clear();
        self.relocations.clear();
        self.collect_virtuals(func);

        let entry_offset = self.code.position();
        self.emit_prologue();
        if let Some(entry) = func.get_block(func.entry) {
            self.lower_block(entry)?;
        } else {
            return Err(LowerError::UndefinedLabel {
                label: format!("entry block {}", func.entry.0),
            });
        }
        for block in &func.blocks {
            if block.id != func.entry {
                self.lower_block(block)?;
            }
        }
        self.fixup_jumps()?;

        Ok(LowerResult {
            code_size: self.code.len(),
            entry_offset,
            block_offsets: self.block_offsets.clone(),
            relocations: self.relocations.clone(),
            stack_size: self.frame_size,
        })
    }

    fn code_buffer(&self) -> &CodeBuffer {
        &self.code
    }

    fn finalize(&mut self) -> Result<Vec<u8>, LowerError> {
        Ok(self.code.data().to_vec())
    }
}

fn align16(value: usize) -> usize {
    (value + 15) & !15
}
