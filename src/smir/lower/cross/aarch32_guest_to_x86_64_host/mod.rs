//! State-backed AArch32 / Thumb guest -> x86-64 host SMIR lowerer.
//!
//! Lowered code uses the `extern "sysv64" fn(*mut Aarch64GuestRegs)` ABI so it
//! reuses [`Aarch64GuestRegs`](crate::smir::lower::Aarch64GuestRegs) and
//! [`ExecMem::run_aarch64`](crate::smir::lower::runtime::ExecMem::run_aarch64)
//! with zero custom assembly trampolines.
//!
//! AArch32 architectural registers `r0..r14` map to `state.x[0..15]` (each
//! canonicalized as a zero-extended 32-bit value), `CPSR.NZCV` lives in bits
//! `31:28` of `state.nzcv`, and `state.pc` / `state.exit_flags` carry native
//! and interworking exits (`EXIT_VALID`, `EXIT_AARCH32_T`,
//! `EXIT_AARCH32_T_VALID`).

use std::collections::{HashMap, HashSet};

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{
    ArchReg, ArmReg, BlockId, Condition, OpWidth, ShiftOp, SrcOperand, VReg, VirtualId,
};
use crate::smir::ir::{CallTarget, SmirBlock, SmirFunction, Terminator};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};
use crate::smir::lower::{
    Aarch64GuestRegs, CodeBuffer, LowerError, LowerResult, RelocKind, Relocation, SmirLowerer,
};

mod alu;
mod control;
mod memory;
mod shifts;
pub(crate) mod slice;
#[cfg(test)]
mod tests;

pub(super) const STATE: PhysReg = PhysReg::Rdi;
pub(super) const ACC: PhysReg = PhysReg::Rax;
pub(super) const HI: PhysReg = PhysReg::Rdx;
pub(super) const RHS: PhysReg = PhysReg::Rcx;
pub(super) const ADDR: PhysReg = PhysReg::Rsi;
pub(super) const B0: PhysReg = PhysReg::R8;
pub(super) const B1: PhysReg = PhysReg::R9;
pub(super) const B2: PhysReg = PhysReg::R10;
pub(super) const B3: PhysReg = PhysReg::R11;

pub(super) const A64_X_OFFSET: i32 = Aarch64GuestRegs::X0_OFFSET;
pub(super) const A64_PC_OFFSET: i32 = Aarch64GuestRegs::PC_OFFSET;
pub(super) const A64_NZCV_OFFSET: i32 = Aarch64GuestRegs::NZCV_OFFSET;
pub(super) const A64_CTX_OFFSET: i32 = Aarch64GuestRegs::CTX_OFFSET;
pub(super) const A64_LOAD_FN_OFFSET: i32 = Aarch64GuestRegs::LOAD_FN_OFFSET;
pub(super) const A64_STORE_FN_OFFSET: i32 = Aarch64GuestRegs::STORE_FN_OFFSET;
pub(super) const A64_EXIT_FLAGS_OFFSET: i32 = Aarch64GuestRegs::EXIT_FLAGS_OFFSET;
pub(super) const A64_LOOP_BUDGET_OFFSET: i32 = Aarch64GuestRegs::LOOP_BUDGET_OFFSET;
pub(super) const A64_RETIRED_COUNT_OFFSET: i32 = Aarch64GuestRegs::RETIRED_COUNT_OFFSET;
pub(super) const A64_READ_TLB_PTR_OFFSET: i32 = Aarch64GuestRegs::READ_TLB_PTR_OFFSET;
pub(super) const A64_WRITE_TLB_PTR_OFFSET: i32 = Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET;
pub(super) const A64_EXIT_REASON_OFFSET: i32 = Aarch64GuestRegs::EXIT_REASON_OFFSET;

/// Lower AArch32 (A32) and Thumb (T16/T32) SMIR functions to x86-64 machine code.
pub struct Aarch32X86_64Lowerer {
    pub(super) code: CodeBuffer,
    pub(super) block_offsets: HashMap<BlockId, usize>,
    pub(super) pending_jumps: Vec<(usize, BlockId, RelocKind)>,
    pub(super) virtual_slots: HashMap<VirtualId, i32>,
    pub(super) frame_size: usize,
    pub(super) relocations: Vec<Relocation>,
    pub(super) native_exits: HashMap<BlockId, u64>,
    pub(super) native_exit_edges: HashMap<(BlockId, BlockId), u64>,
    pub(super) mem_helpers: bool,
    pub(super) require_word_aligned_pairs: bool,
    pub(super) fast_tlb: bool,
    pub(super) budgeted_native_exit_edges: bool,
    pub(super) block_insn_counts: HashMap<BlockId, u64>,
    slice_instructions: HashMap<BlockId, slice::Instruction>,
}

impl Default for Aarch32X86_64Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl Aarch32X86_64Lowerer {
    pub fn new() -> Self {
        Self {
            code: CodeBuffer::with_capacity(4096),
            block_offsets: HashMap::new(),
            pending_jumps: Vec::new(),
            virtual_slots: HashMap::new(),
            frame_size: 0,
            relocations: Vec::new(),
            native_exits: HashMap::new(),
            native_exit_edges: HashMap::new(),
            mem_helpers: false,
            require_word_aligned_pairs: false,
            fast_tlb: false,
            budgeted_native_exit_edges: false,
            block_insn_counts: HashMap::new(),
            slice_instructions: HashMap::new(),
        }
    }

    /// Enable inline 1024-entry `A64FastTlbEntry` probing ahead of MMU helpers.
    pub fn set_fast_tlb(&mut self, on: bool) {
        self.fast_tlb = on;
    }

    /// Lower edges in `native_exit_edges` as `loop_budget`-guarded native loops.
    pub fn set_budgeted_native_exit_edges(&mut self, on: bool) {
        self.budgeted_native_exit_edges = on;
    }

    /// Supply per-block guest instruction counts to accumulate into `retired_count`.
    pub fn set_block_insn_counts(&mut self, counts: HashMap<BlockId, u64>) {
        self.block_insn_counts = counts;
    }

    /// Map frontier block IDs to guest PCs emitted as clean native-exit stubs.
    pub fn set_native_exits(&mut self, exits: HashMap<BlockId, u64>) {
        self.native_exits = exits;
    }

    /// Map specific `(source_block, target_block)` edges to clean native exits.
    pub fn set_native_exit_edges(&mut self, edges: HashMap<(BlockId, BlockId), u64>) {
        self.native_exit_edges = edges;
    }

    /// Enable lowering `Load`/`Store`/`LoadPair`/`StorePair` via `load_fn`/`store_fn`.
    pub fn set_mem_helpers(&mut self, on: bool) {
        self.mem_helpers = on;
    }

    /// Require 4-byte alignment on `LoadPair`/`StorePair` (`LDRD`/`STRD`),
    /// bailing cleanly before touching memory if `addr & 3 != 0`.
    pub fn set_require_word_aligned_pairs(&mut self, on: bool) {
        self.require_word_aligned_pairs = on;
    }

    pub(super) fn partial_nz() -> FlagUpdate {
        FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF))
    }

    pub(super) fn partial_nzc() -> FlagUpdate {
        FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF).union(FlagSet::CF))
    }

    pub(super) fn is_full_nzcv(flags: FlagUpdate) -> bool {
        flags == FlagUpdate::All || flags == FlagUpdate::Specific(FlagSet::NZCV)
    }

    fn collect_virtuals(&mut self, func: &SmirFunction) {
        let mut ids = HashSet::new();
        for block in &func.blocks {
            if self.native_exits.contains_key(&block.id) {
                continue;
            }
            for op in &block.ops {
                for v in op.kind.dests() {
                    if let VReg::Virtual(id) = v {
                        ids.insert(id);
                    }
                }
                for v in op.kind.source_vregs() {
                    if let VReg::Virtual(id) = v {
                        ids.insert(id);
                    }
                }
            }
            match &block.terminator {
                Terminator::CondBranch { cond, .. } => {
                    if let VReg::Virtual(id) = *cond {
                        ids.insert(id);
                    }
                }
                Terminator::IndirectBranch { target, .. } => {
                    if let VReg::Virtual(id) = *target {
                        ids.insert(id);
                    }
                }
                Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
                    match target {
                        CallTarget::Indirect(v) | CallTarget::IndirectInterworking(v) => {
                            if let VReg::Virtual(id) = *v {
                                ids.insert(id);
                            }
                        }
                        _ => {}
                    }
                    for v in args {
                        if let VReg::Virtual(id) = *v {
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
        for (idx, id) in ids.into_iter().enumerate() {
            self.virtual_slots.insert(id, -8 * (idx as i32 + 1));
        }
        self.frame_size = align16(self.virtual_slots.len() * 8);
    }

    pub(super) fn emit_prologue(&mut self) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_push(PhysReg::Rbp);
        e.emit_mov_rr(PhysReg::Rbp, PhysReg::Rsp, OpWidth::W64);
        if self.frame_size != 0 {
            e.emit_sub_ri(PhysReg::Rsp, self.frame_size as i64, OpWidth::W64);
        }
    }

    pub(super) fn emit_epilogue(&mut self) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rr(PhysReg::Rsp, PhysReg::Rbp, OpWidth::W64);
        e.emit_pop(PhysReg::Rbp);
        e.emit_ret();
    }

    pub(super) fn emit_mov_imm64(&mut self, dst: PhysReg, imm: i64) {
        let mut e = X86Emitter::new(&mut self.code);
        if imm == 0 {
            e.emit_xor_rr(dst, dst, OpWidth::W32);
        } else if i32::try_from(imm).is_ok() {
            e.emit_mov_ri(dst, imm, OpWidth::W64);
        } else {
            e.emit_mov_ri_imm64(dst, imm);
        }
    }

    pub(super) fn emit_mov_imm32(&mut self, dst: PhysReg, imm: u32) {
        let mut e = X86Emitter::new(&mut self.code);
        if imm == 0 {
            e.emit_xor_rr(dst, dst, OpWidth::W32);
        } else {
            e.emit_mov_ri(dst, imm as i64, OpWidth::W32);
        }
    }

    pub(super) fn emit_jcc_placeholder(&mut self, cond: X86Cond) -> usize {
        let off = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jcc_rel32(cond, 0);
        off + 2
    }

    pub(super) fn emit_jmp_placeholder(&mut self) -> usize {
        let off = self.code.position();
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_jmp_rel32(0);
        off + 1
    }

    pub(super) fn patch_rel32_to_current(&mut self, offset: usize) -> Result<(), LowerError> {
        let target = self.code.position();
        let rel = target as i64 - offset as i64 - 4;
        if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
            return Err(LowerError::RelocationOutOfRange { offset, target });
        }
        self.code.patch_i32(offset, rel as i32);
        Ok(())
    }

    /// Exit cleanly at `guest_pc` with `EXIT_VALID` set (preserving `CPSR.T`).
    pub(super) fn emit_exit_to_guest_addr(&mut self, guest_pc: u64) {
        self.emit_exit_to_guest_addr_with_reason(guest_pc, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
    }

    /// Exit cleanly at `guest_pc` with `EXIT_VALID` and `exit_reason`.
    pub(super) fn emit_exit_to_guest_addr_with_reason(&mut self, guest_pc: u64, reason: u64) {
        self.emit_mov_imm64(ACC, (guest_pc as u32) as i64);
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_mr(STATE, A64_PC_OFFSET, ACC, OpWidth::W64);
        e.emit_mov_ri(B2, Aarch64GuestRegs::EXIT_VALID as i64, OpWidth::W64);
        e.emit_mov_mr(STATE, A64_EXIT_FLAGS_OFFSET, B2, OpWidth::W64);
        e.emit_mov_ri(B2, reason as i64, OpWidth::W64);
        e.emit_mov_mr(STATE, A64_EXIT_REASON_OFFSET, B2, OpWidth::W64);
        drop(e);
        self.emit_epilogue();
    }

    /// Exit cleanly to a direct interworking target (`addr`, `thumb`).
    pub(super) fn emit_interworking_const_exit(
        &mut self,
        addr: u64,
        thumb: bool,
    ) -> Result<(), LowerError> {
        if addr > u64::from(u32::MAX) || (thumb && addr & 1 != 0) || (!thumb && addr & 3 != 0) {
            return Err(LowerError::InvalidOperand {
                op: "AArch32 direct interworking exit".into(),
                operand: format!("PC={addr:#x}, Thumb={thumb}"),
            });
        }
        self.emit_mov_imm64(ACC, addr as i64);
        let flags = Aarch64GuestRegs::EXIT_VALID
            | Aarch64GuestRegs::EXIT_AARCH32_T_VALID
            | if thumb {
                Aarch64GuestRegs::EXIT_AARCH32_T
            } else {
                0
            };
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(STATE, A64_PC_OFFSET, ACC, OpWidth::W64);
            e.emit_mov_ri(B2, flags as i64, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_EXIT_FLAGS_OFFSET, B2, OpWidth::W64);
        }
        self.emit_epilogue();
        Ok(())
    }

    /// Exit cleanly to a register/virtual BX-style interworking target in `ACC`.
    /// Sets `state.pc = (ACC as u32) & !1`, `EXIT_VALID | EXIT_AARCH32_T_VALID | ((ACC & 1) << 1)`.
    pub(super) fn emit_interworking_acc_exit(&mut self) {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(B2, ACC, OpWidth::W32);
            e.emit_and_ri(ACC, !1i64, OpWidth::W32);
            e.emit_mov_mr(STATE, A64_PC_OFFSET, ACC, OpWidth::W64);
            e.emit_and_ri(B2, 1, OpWidth::W32);
            e.emit_shl_ri(B2, 1, OpWidth::W32);
            e.emit_or_ri(
                B2,
                (Aarch64GuestRegs::EXIT_VALID | Aarch64GuestRegs::EXIT_AARCH32_T_VALID) as i64,
                OpWidth::W64,
            );
            e.emit_mov_mr(STATE, A64_EXIT_FLAGS_OFFSET, B2, OpWidth::W64);
        }
        self.emit_epilogue();
    }

    pub(super) fn gpr_offset(reg: VReg) -> Result<Option<i32>, LowerError> {
        match reg {
            VReg::Arch(ArchReg::Arm(ArmReg::X(idx))) if idx < 15 => {
                Ok(Some(A64_X_OFFSET + i32::from(idx) * 8))
            }
            VReg::Virtual(_) | VReg::Imm(_) => Ok(None),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch32-to-x86 unsupported register {other:?}"),
            }),
        }
    }

    pub(super) fn ensure_w32(op: &'static str, width: OpWidth) -> Result<(), LowerError> {
        if width == OpWidth::W32 {
            Ok(())
        } else {
            Err(LowerError::UnsupportedOp {
                op: format!("AArch32-to-x86 {op} requires W32, got {width:?}"),
            })
        }
    }

    fn lower_op(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        let guest_pc = op.guest_pc;
        match &op.kind {
            OpKind::Nop => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_nop();
            }
            OpKind::SpinHint => {
                self.code.emit_bytes(&[0xF3, 0x90]); // PAUSE
            }
            OpKind::Mov { dst, src, width } => {
                Self::ensure_w32("Mov", *width)?;
                self.load_src_w32(src, ACC)?;
                self.store_reg_w32(*dst, ACC)?;
            }
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("Add", *width)?;
                self.lower_add_sub(*dst, *src1, src2, *flags, false)?;
            }
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("Sub", *width)?;
                self.lower_add_sub(*dst, *src1, src2, *flags, true)?;
            }
            OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("Adc", *width)?;
                self.lower_adc_sbc(*dst, *src1, src2, *flags, false)?;
            }
            OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("Sbb", *width)?;
                self.lower_adc_sbc(*dst, *src1, src2, *flags, true)?;
            }
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                Self::ensure_w32("Neg", *width)?;
                self.lower_neg(*dst, *src, *flags)?;
            }
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("And", *width)?;
                self.lower_logic(*dst, *src1, src2, *flags, alu::LogicOp::And)?;
            }
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("Or", *width)?;
                self.lower_logic(*dst, *src1, src2, *flags, alu::LogicOp::Or)?;
            }
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("Xor", *width)?;
                self.lower_logic(*dst, *src1, src2, *flags, alu::LogicOp::Xor)?;
            }
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("AndNot", *width)?;
                self.lower_logic(*dst, *src1, src2, *flags, alu::LogicOp::AndNot)?;
            }
            OpKind::Not { dst, src, width } => {
                Self::ensure_w32("Not", *width)?;
                self.load_vreg_w32(*src, ACC)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_not(ACC, OpWidth::W32);
                }
                self.store_reg_w32(*dst, ACC)?;
            }
            OpKind::Cmp { src1, src2, width } => {
                Self::ensure_w32("Cmp", *width)?;
                self.lower_cmp_cmn_test(*src1, src2, alu::CmpKind::Cmp)?;
            }
            OpKind::Cmn { src1, src2, width } => {
                Self::ensure_w32("Cmn", *width)?;
                self.lower_cmp_cmn_test(*src1, src2, alu::CmpKind::Cmn)?;
            }
            OpKind::Test { src1, src2, width } => {
                Self::ensure_w32("Test", *width)?;
                self.lower_cmp_cmn_test(*src1, src2, alu::CmpKind::Test)?;
            }
            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("MulU", *width)?;
                self.lower_mul(*dst_lo, *dst_hi, *src1, src2, false, *flags)?;
            }
            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => {
                Self::ensure_w32("MulS", *width)?;
                self.lower_mul(*dst_lo, *dst_hi, *src1, src2, true, *flags)?;
            }
            OpKind::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                Self::ensure_w32("MulAdd", *width)?;
                self.lower_mul_acc(*dst, *acc, *src1, *src2, false)?;
            }
            OpKind::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                Self::ensure_w32("MulSub", *width)?;
                self.lower_mul_acc(*dst, *acc, *src1, *src2, true)?;
            }
            OpKind::DivU {
                quot,
                rem: None,
                src1,
                src2,
                width,
                flags: FlagUpdate::None,
            } => {
                Self::ensure_w32("DivU", *width)?;
                self.lower_div(*quot, *src1, src2, false)?;
            }
            OpKind::DivS {
                quot,
                rem: None,
                src1,
                src2,
                width,
                flags: FlagUpdate::None,
            } => {
                Self::ensure_w32("DivS", *width)?;
                self.lower_div(*quot, *src1, src2, true)?;
            }
            OpKind::Clz { dst, src, width } => {
                Self::ensure_w32("Clz", *width)?;
                self.lower_clz(*dst, *src)?;
            }
            OpKind::Rbit { dst, src, width } => {
                Self::ensure_w32("Rbit", *width)?;
                self.lower_rbit(*dst, *src)?;
            }
            OpKind::Bswap { dst, src, width } => {
                Self::ensure_w32("Bswap", *width)?;
                self.load_vreg_w32(*src, ACC)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_bswap(ACC, OpWidth::W32);
                }
                self.store_reg_w32(*dst, ACC)?;
            }
            OpKind::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend,
                op_width,
            } => {
                Self::ensure_w32("Bfx", *op_width)?;
                self.lower_bfx(*dst, *src, *lsb, *width_bits, *sign_extend)?;
            }
            OpKind::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width,
            } => {
                Self::ensure_w32("Bfi", *op_width)?;
                self.lower_bfi(*dst, *dst_in, *src, *lsb, *width_bits)?;
            }
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::ensure_w32("SignExtend", *to_width)?;
                self.lower_extend(*dst, *src, *from_width, true)?;
            }
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                Self::ensure_w32("ZeroExtend", *to_width)?;
                self.lower_extend(*dst, *src, *from_width, false)?;
            }
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                Self::ensure_w32("Shl", *width)?;
                self.lower_imm_shift(*dst, *src, amount, ShiftOp::Lsl, *flags)?;
            }
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                Self::ensure_w32("Shr", *width)?;
                self.lower_imm_shift(*dst, *src, amount, ShiftOp::Lsr, *flags)?;
            }
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                Self::ensure_w32("Sar", *width)?;
                self.lower_imm_shift(*dst, *src, amount, ShiftOp::Asr, *flags)?;
            }
            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                Self::ensure_w32("Ror", *width)?;
                self.lower_imm_shift(*dst, *src, amount, ShiftOp::Ror, *flags)?;
            }
            OpKind::ArmRegShift {
                dst,
                src,
                amount,
                shift,
                width,
                flags,
            } => {
                Self::ensure_w32("ArmRegShift", *width)?;
                self.lower_arm_reg_shift(*dst, *src, amount, *shift, *flags)?;
            }
            OpKind::ArmDpRegShift {
                kind,
                dst,
                rn,
                rm,
                rs,
                shift,
                flags,
            } => self.lower_arm_dp_reg_shift(*kind, *dst, *rn, *rm, *rs, *shift, *flags)?,
            OpKind::TestCondition { dst, cond } => {
                self.emit_condition_to_reg(*cond, ACC)?;
                self.store_reg_w32(*dst, ACC)?;
            }
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                Self::ensure_w32("Select", *width)?;
                self.load_vreg_w32(*src_false, ACC)?;
                self.load_vreg_w32(*src_true, RHS)?;
                self.load_vreg_w32(*cond, B0)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_test_rr(B0, B0, OpWidth::W32);
                    e.emit_cmovcc(X86Cond::Ne, ACC, RHS, OpWidth::W32);
                }
                self.store_reg_w32(*dst, ACC)?;
            }
            OpKind::CMove {
                dst,
                src,
                cond,
                width,
            } => {
                Self::ensure_w32("CMove", *width)?;
                self.emit_condition_to_reg(*cond, B0)?;
                self.load_vreg_w32(*dst, ACC)?;
                self.load_vreg_w32(*src, RHS)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_test_rr(B0, B0, OpWidth::W32);
                    e.emit_cmovcc(X86Cond::Ne, ACC, RHS, OpWidth::W32);
                }
                self.store_reg_w32(*dst, ACC)?;
            }
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => self.lower_load(guest_pc, *dst, addr, *width, *sign)?,
            OpKind::Store { src, addr, width } => self.lower_store(guest_pc, *src, addr, *width)?,
            OpKind::LoadPair {
                dst1,
                dst2,
                addr,
                width,
            } => self.lower_load_pair(guest_pc, *dst1, *dst2, addr, *width)?,
            OpKind::StorePair {
                src1,
                src2,
                addr,
                width,
            } => self.lower_store_pair(guest_pc, *src1, *src2, addr, *width)?,
            other => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch32-to-x86 unsupported op {other:?}"),
                });
            }
        }
        Ok(())
    }

    fn lower_block(&mut self, block: &SmirBlock) -> Result<(), LowerError> {
        let offset = self.code.position();
        self.block_offsets.insert(block.id, offset);
        if let Some(&resume_pc) = self.native_exits.get(&block.id) {
            self.emit_exit_to_guest_addr(resume_pc);
            return Ok(());
        }
        if !block.phis.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32-to-x86 phi nodes".into(),
            });
        }
        let instruction = self.slice_instructions.get(&block.id).copied();
        let skip = if let Some(instruction) = instruction {
            self.begin_slice_instruction(block.guest_pc, instruction)?
        } else {
            None
        };
        for op in &block.ops {
            self.lower_op(op)?;
        }
        if let Some(instruction) = instruction {
            self.finish_slice_instruction(instruction, skip)?;
        }
        if let Some(&count) = self.block_insn_counts.get(&block.id)
            && count > 0
        {
            self.emit_mov_imm64(B0, count as i64);
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, STATE, A64_RETIRED_COUNT_OFFSET, OpWidth::W64);
            e.emit_add_rr(ACC, B0, OpWidth::W64);
            e.emit_mov_mr(STATE, A64_RETIRED_COUNT_OFFSET, ACC, OpWidth::W64);
        }
        self.lower_terminator(block)
    }

    fn fixup_jumps(&mut self) -> Result<(), LowerError> {
        for &(offset, target_block, kind) in &self.pending_jumps {
            let target_offset = *self.block_offsets.get(&target_block).ok_or_else(|| {
                LowerError::UndefinedLabel {
                    label: format!("block {}", target_block.0),
                }
            })?;
            match kind {
                RelocKind::PcRel32 => {
                    let rel = (target_offset as i64) - (offset as i64) - 4;
                    if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                        return Err(LowerError::RelocationOutOfRange {
                            offset,
                            target: target_offset,
                        });
                    }
                    self.code.patch_i32(offset, rel as i32);
                }
                _ => {
                    return Err(LowerError::UnsupportedOp {
                        op: format!("AArch32-to-x86 relocation {kind:?}"),
                    });
                }
            }
        }
        Ok(())
    }
}

impl SmirLowerer for Aarch32X86_64Lowerer {
    fn target_arch(&self) -> &'static str {
        "x86_64"
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        if !func.locals.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch32-to-x86 function locals".into(),
            });
        }
        self.code.clear();
        self.block_offsets.clear();
        self.pending_jumps.clear();
        self.relocations.clear();
        self.collect_virtuals(func);

        let entry_offset = self.code.position();
        self.emit_prologue();

        let entry = func
            .get_block(func.entry)
            .ok_or_else(|| LowerError::UndefinedLabel {
                label: format!("entry block {}", func.entry.0),
            })?;
        self.lower_block(entry)?;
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

fn align16(size: usize) -> usize {
    (size + 15) & !15
}
