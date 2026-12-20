//! State-backed AArch64-to-x86_64 SMIR lowerer.
//!
//! Lowers AArch64-lifted scalar, memory, atomic, floating-point, and NEON SMIR
//! into standard x86-64 SysV/host-ABI functions. RDI is the persistent
//! `*mut Aarch64GuestRegs` state pointer; guest X/SP/PC/NZCV/FPCR/FPSR/V are
//! accessed through that struct, while SMIR virtual temporaries live in 16-byte
//! aligned stack slots in the native frame.

use std::collections::{HashMap, HashSet};

use crate::smir::ir::ops::{OpKind, SmirOp};
use crate::smir::ir::types::{
    Address, ArchReg, ArmReg, BlockId, MemoryOrder, OpWidth, ShiftOp, SrcOperand, VReg, VirtualId,
};
use crate::smir::ir::{SmirBlock, SmirFunction, Terminator};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::{X86Cond, X86Emitter};
use crate::smir::lower::{
    Aarch64GuestRegs, CodeBuffer, LowerError, LowerResult, RelocKind, Relocation, SmirLowerer,
};

mod alu;
mod atomics;
mod comparisons;
mod control;
mod fast_tlb;
mod fp;
mod insn_fallback;
mod memory;
mod memory_address;
mod pauth;
mod reg_cache;
mod register_state;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
mod slice;
#[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
pub(crate) use slice::Aarch64NativeSlice;
mod simd;
#[cfg(test)]
mod tests;

use fast_tlb::DeferredA64X86SlowPath;
use reg_cache::{CachedArmGpr, CachedGprMap};

pub(super) const STATE: PhysReg = PhysReg::Rdi;
pub(super) const ACC: PhysReg = PhysReg::Rax;
pub(super) const HI: PhysReg = PhysReg::Rdx;
pub(super) const RHS: PhysReg = PhysReg::Rcx;
pub(super) const B0: PhysReg = PhysReg::R8;
pub(super) const B1: PhysReg = PhysReg::R9;
pub(super) const B2: PhysReg = PhysReg::R10;
pub(super) const B3: PhysReg = PhysReg::R11;
pub(super) const ADDR: PhysReg = PhysReg::Rsi;

pub(super) const NZCV_N: i64 = 1_i64 << 31;
pub(super) const NZCV_Z: i64 = 1_i64 << 30;
pub(super) const NZCV_C: i64 = 1_i64 << 29;
pub(super) const NZCV_V: i64 = 1_i64 << 28;

pub(super) const A64_X0_OFFSET: i32 = Aarch64GuestRegs::X0_OFFSET;
pub(super) const A64_SP_OFFSET: i32 = Aarch64GuestRegs::SP_OFFSET;
pub(super) const A64_PC_OFFSET: i32 = Aarch64GuestRegs::PC_OFFSET;
pub(super) const A64_NZCV_OFFSET: i32 = Aarch64GuestRegs::NZCV_OFFSET;
pub(super) const A64_FPCR_OFFSET: i32 = Aarch64GuestRegs::FPCR_OFFSET;
pub(super) const A64_FPSR_OFFSET: i32 = Aarch64GuestRegs::FPSR_OFFSET;
pub(super) const A64_V_OFFSET: i32 = Aarch64GuestRegs::V_OFFSET;
pub(super) const A64_CTX_OFFSET: i32 = Aarch64GuestRegs::CTX_OFFSET;
pub(super) const A64_LOAD_FN_OFFSET: i32 = Aarch64GuestRegs::LOAD_FN_OFFSET;
pub(super) const A64_STORE_FN_OFFSET: i32 = Aarch64GuestRegs::STORE_FN_OFFSET;
pub(super) const A64_EXCLUSIVE_ADDR_OFFSET: i32 = Aarch64GuestRegs::EXCLUSIVE_ADDR_OFFSET;
pub(super) const A64_EXCLUSIVE_SIZE_OFFSET: i32 = Aarch64GuestRegs::EXCLUSIVE_SIZE_OFFSET;
pub(super) const A64_EXCLUSIVE_VALID_OFFSET: i32 = Aarch64GuestRegs::EXCLUSIVE_VALID_OFFSET;
pub(super) const A64_VEC_LOAD_FN_OFFSET: i32 = Aarch64GuestRegs::VEC_LOAD_FN_OFFSET;
pub(super) const A64_VEC_STORE_FN_OFFSET: i32 = Aarch64GuestRegs::VEC_STORE_FN_OFFSET;
pub(super) const A64_EXIT_FLAGS_OFFSET: i32 = Aarch64GuestRegs::EXIT_FLAGS_OFFSET;
pub(super) const A64_ATOMIC_RMW_FN_OFFSET: i32 = Aarch64GuestRegs::ATOMIC_RMW_FN_OFFSET;
pub(super) const A64_CAS_FN_OFFSET: i32 = Aarch64GuestRegs::CAS_FN_OFFSET;
pub(super) const A64_CAS_PAIR_FN_OFFSET: i32 = Aarch64GuestRegs::CAS_PAIR_FN_OFFSET;
pub(super) const A64_FP_OP_FN_OFFSET: i32 = Aarch64GuestRegs::FP_OP_FN_OFFSET;
pub(super) const A64_SIMD_OP_FN_OFFSET: i32 = Aarch64GuestRegs::SIMD_OP_FN_OFFSET;
pub(super) const A64_PAIR_LOAD_FN_OFFSET: i32 = Aarch64GuestRegs::PAIR_LOAD_FN_OFFSET;
pub(super) const A64_PAIR_STORE_FN_OFFSET: i32 = Aarch64GuestRegs::PAIR_STORE_FN_OFFSET;
pub(super) const A64_LOAD_EXCL_FN_OFFSET: i32 = Aarch64GuestRegs::LOAD_EXCL_FN_OFFSET;
pub(super) const A64_STORE_EXCL_FN_OFFSET: i32 = Aarch64GuestRegs::STORE_EXCL_FN_OFFSET;
pub(super) const A64_CLEAR_EXCL_FN_OFFSET: i32 = Aarch64GuestRegs::CLEAR_EXCL_FN_OFFSET;

#[derive(Clone, Copy, Debug)]
pub(super) enum FlagForm {
    Add,
    Sub,
    Logic,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum LogicForm {
    And,
    Or,
    Xor,
}

/// Lower AArch64 SMIR to x86-64 code using an explicit AArch64 state pointer.
pub struct Aarch64X86_64Lowerer {
    pub(super) code: CodeBuffer,
    pub(super) block_offsets: HashMap<BlockId, usize>,
    pub(super) pending_jumps: Vec<(usize, BlockId, RelocKind)>,
    pub(super) virtual_slots: HashMap<VirtualId, i32>,
    pub(super) frame_size: usize,
    omit_frame: bool,
    pub(super) relocations: Vec<Relocation>,
    pub(super) native_exits: HashMap<BlockId, u64>,
    pub(super) native_exit_edges: HashMap<(BlockId, BlockId), u64>,
    pub(super) fallback_blocks: HashMap<BlockId, crate::smir::lower::A64FallbackBlock>,
    pub(super) block_insn_counts: HashMap<BlockId, u64>,
    pub(super) budgeted_native_exit_edges: bool,
    pub(super) retirement_budget_checks: bool,
    pub(super) fast_tlb_enabled: bool,
    pub(super) deferred_mem_slow_paths: Vec<DeferredA64X86SlowPath>,
    pub(super) hot_gpr_cache_enabled: bool,
    pub(super) cached_gprs: Vec<CachedArmGpr>,
    pub(super) cached_gpr_map: CachedGprMap,
    pub(super) pauth_helpers: bool,
    pub(super) atomic_helpers: bool,
    pub(super) atomic_pair_helpers: bool,
    #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
    slice_words: Option<(HashMap<BlockId, u32>, bool)>,
}

impl Aarch64X86_64Lowerer {
    pub fn new() -> Self {
        Self {
            code: CodeBuffer::with_capacity(4096),
            block_offsets: HashMap::new(),
            pending_jumps: Vec::new(),
            virtual_slots: HashMap::new(),
            frame_size: 0,
            omit_frame: false,
            relocations: Vec::new(),
            native_exits: HashMap::new(),
            native_exit_edges: HashMap::new(),
            fallback_blocks: HashMap::new(),
            block_insn_counts: HashMap::new(),
            budgeted_native_exit_edges: false,
            retirement_budget_checks: false,
            fast_tlb_enabled: false,
            deferred_mem_slow_paths: Vec::new(),
            hot_gpr_cache_enabled: true,
            cached_gprs: Vec::new(),
            cached_gpr_map: HashMap::new(),
            pauth_helpers: false,
            atomic_helpers: false,
            atomic_pair_helpers: false,
            #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
            slice_words: None,
        }
    }

    /// Configure frontier blocks whose bodies are replaced by native-exit stubs
    /// recording the given guest resume PC.
    pub fn set_native_exits(&mut self, exits: HashMap<BlockId, u64>) {
        self.native_exits = exits;
    }

    /// Configure per-edge native exits `(from_block, target_block) -> resume_pc`.
    pub fn set_native_exit_edges(&mut self, edges: HashMap<(BlockId, BlockId), u64>) {
        self.native_exit_edges = edges;
    }

    /// Enable lowering of `AtomicRmw`, `Cas`, and `CasPair` via the
    /// `atomic_rmw_fn` / `cas_fn` / `cas_pair_fn` helper slots.
    pub fn set_atomic_helpers(&mut self, enabled: bool) {
        self.atomic_helpers = enabled;
    }

    fn collect_virtuals(&mut self, func: &SmirFunction) {
        let mut ids = HashSet::new();
        for block in &func.blocks {
            if self.native_exits.contains_key(&block.id)
                || self.fallback_blocks.contains_key(&block.id)
            {
                continue;
            }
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
                for v in op.kind.dests().into_iter().chain(op.kind.source_vregs()) {
                    if let VReg::Virtual(id) = v {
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
                Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
                    for reg in target.regs() {
                        if let VReg::Virtual(id) = reg {
                            ids.insert(id);
                        }
                    }
                    for v in args {
                        if let VReg::Virtual(id) = *v {
                            ids.insert(id);
                        }
                    }
                }
                Terminator::Return { values } => {
                    for v in values {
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
        // Allocate 16-byte aligned slots so both scalar and 128-bit vector
        // virtual temporaries share a uniform frame layout.
        for (idx, id) in ids.into_iter().enumerate() {
            self.virtual_slots.insert(id, -16 * (idx as i32 + 1));
        }
        self.frame_size = align16(self.virtual_slots.len() * 16);
    }

    pub(super) fn emit_prologue(&mut self) {
        if self.omit_frame {
            return;
        }
        let total = self.total_stack_frame_size();
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_push(PhysReg::Rbp);
            e.emit_mov_rr(PhysReg::Rbp, PhysReg::Rsp, OpWidth::W64);
            if total != 0 {
                e.emit_sub_ri(PhysReg::Rsp, total as i64, OpWidth::W64);
            }
        }
        self.emit_enter_cached_gprs();
    }

    pub(super) fn emit_epilogue(&mut self) {
        self.emit_exit_cached_gprs();
        let mut e = X86Emitter::new(&mut self.code);
        if !self.omit_frame {
            e.emit_mov_rr(PhysReg::Rsp, PhysReg::Rbp, OpWidth::W64);
            e.emit_pop(PhysReg::Rbp);
        }
        e.emit_ret();
    }

    pub(super) fn emit_mark_exit_valid(&mut self) {
        let mut e = X86Emitter::new(&mut self.code);
        e.emit_mov_rm(B2, STATE, A64_EXIT_FLAGS_OFFSET, OpWidth::W64);
        e.emit_or_ri(B2, Aarch64GuestRegs::EXIT_VALID as i64, OpWidth::W64);
        e.emit_mov_mr(STATE, A64_EXIT_FLAGS_OFFSET, B2, OpWidth::W64);
    }

    pub(super) fn emit_exit_to_acc(&mut self) {
        self.emit_exit_to_acc_with_reason(Aarch64GuestRegs::EXIT_REASON_FRONTIER);
    }

    pub(super) fn emit_exit_to_guest_addr(&mut self, addr: u64) {
        self.emit_exit_to_guest_addr_with_reason(addr, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
    }

    /// Cleanly exit at `guest_pc` on a helper fault or missing helper callback.
    /// `emit_epilogue` restores `RSP` from `RBP`, discarding any active stack
    /// scratch allocations.
    pub(super) fn emit_fault_bail(&mut self, guest_pc: u64) {
        self.emit_exit_to_guest_addr_with_reason(guest_pc, Aarch64GuestRegs::EXIT_REASON_FAULT);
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

    fn lower_op(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        let guest_pc = op.guest_pc;
        match &op.kind {
            OpKind::ArmInstructionBegin { raw, features } => {
                self.lower_pauth_helper(0, *raw, guest_pc, *features)?
            }
            OpKind::ArmInstructionCommit { raw } => {
                self.lower_pauth_helper(2, *raw, guest_pc, 0)?
            }
            OpKind::ArmPauth(operation) if operation.valid() => {
                self.lower_pauth_helper(1, operation.raw, guest_pc, 0)?
            }
            OpKind::ArmPauth(..) => {
                return Err(LowerError::UnsupportedOp {
                    op: "invalid AArch64 PAuth descriptor".into(),
                });
            }
            OpKind::Nop => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_nop();
            }
            OpKind::SpinHint => {
                self.code.emit_bytes(&[0xF3, 0x90]); // PAUSE
            }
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
            } => self.lower_binop(*dst, *src1, src2, *width, *flags, FlagForm::Add)?,
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_binop(*dst, *src1, src2, *width, *flags, FlagForm::Sub)?,
            OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_carry_binop(*dst, *src1, src2, *width, *flags, false)?,
            OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_carry_binop(*dst, *src1, src2, *width, *flags, true)?,
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                self.load_vreg_to(*src, ACC, *width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_neg(ACC, *width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
                if flags.updates_any() {
                    self.emit_nzcv_from_flags(FlagForm::Sub);
                }
            }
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
            OpKind::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            } => self.lower_mul_acc(*dst, *acc, *src1, *src2, *width, false)?,
            OpKind::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } => self.lower_mul_acc(*dst, *acc, *src1, *src2, *width, true)?,
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.lower_divu(*quot, *rem, *src1, src2, *width)?,
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.lower_divs(*quot, *rem, *src1, src2, *width)?,
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_logic(*dst, *src1, src2, *width, *flags, LogicForm::And)?,
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_logic(*dst, *src1, src2, *width, *flags, LogicForm::Or)?,
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_logic(*dst, *src1, src2, *width, *flags, LogicForm::Xor)?,
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                self.load_vreg_to(*src1, ACC, *width)?;
                self.load_src_to(src2, RHS, *width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_not(RHS, *width);
                    e.emit_and_rr(ACC, RHS, *width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
                if flags.updates_any() {
                    self.emit_nzcv_from_flags(FlagForm::Logic);
                }
            }
            OpKind::Not { dst, src, width } => {
                self.load_vreg_to(*src, ACC, *width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_not(ACC, *width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::Cmp { src1, src2, width } => {
                self.lower_flag_only_comparison(*src1, src2, *width, FlagForm::Sub)?;
            }
            OpKind::Cmn { src1, src2, width } => {
                self.lower_flag_only_comparison(*src1, src2, *width, FlagForm::Add)?;
            }
            OpKind::Test { src1, src2, width } => {
                self.lower_flag_only_comparison(*src1, src2, *width, FlagForm::Logic)?;
            }
            OpKind::Clz { dst, src, width } => self.lower_clz(*dst, *src, *width)?,
            OpKind::Ctz { dst, src, width } => self.lower_ctz(*dst, *src, *width)?,
            OpKind::Popcnt { dst, src, width } => self.lower_popcnt(*dst, *src, *width)?,
            OpKind::Bswap { dst, src, width } => self.lower_bswap(*dst, *src, *width)?,
            OpKind::Rbit { dst, src, width } => self.lower_rbit(*dst, *src, *width)?,
            OpKind::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend,
                op_width,
            } => self.lower_bfx(*dst, *src, *lsb, *width_bits, *sign_extend, *op_width)?,
            OpKind::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width,
            } => self.lower_bfi(*dst, *dst_in, *src, *lsb, *width_bits, *op_width)?,
            OpKind::Crc32C {
                dst,
                crc,
                data,
                data_width,
            } => self.lower_crc32c(*dst, *crc, *data, *data_width)?,
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_shift_src(ACC, amount, ShiftOp::Lsl, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
                if flags.updates_any() {
                    self.emit_nzcv_from_flags(FlagForm::Logic);
                }
            }
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_shift_src(ACC, amount, ShiftOp::Lsr, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
                if flags.updates_any() {
                    self.emit_nzcv_from_flags(FlagForm::Logic);
                }
            }
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_shift_src(ACC, amount, ShiftOp::Asr, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
                if flags.updates_any() {
                    self.emit_nzcv_from_flags(FlagForm::Logic);
                }
            }
            OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_rol(*dst, *src, amount, *width, *flags)?,
            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => {
                self.load_vreg_to(*src, ACC, *width)?;
                self.emit_shift_src(ACC, amount, ShiftOp::Ror, *width)?;
                self.store_reg_to(*dst, ACC, *width)?;
                if flags.updates_any() {
                    self.emit_nzcv_from_flags(FlagForm::Logic);
                }
            }
            OpKind::Rcl { .. } | OpKind::Rcr { .. } => {
                return Err(LowerError::UnsupportedOp {
                    op: "AArch64-to-x86 RCL/RCR".to_string(),
                });
            }
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                self.load_vreg_to(*src, ACC, *to_width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    match from_width {
                        OpWidth::W8 | OpWidth::W16 => {
                            e.emit_movzx(ACC, ACC, *from_width, *to_width)
                        }
                        OpWidth::W32 => e.emit_mov_rr(ACC, ACC, OpWidth::W32),
                        OpWidth::W64 | OpWidth::W128 => {}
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
                self.load_vreg_to(*src, ACC, *to_width)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    match from_width {
                        OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => {
                            e.emit_movsx(ACC, ACC, *from_width, *to_width)
                        }
                        OpWidth::W64 | OpWidth::W128 => {}
                    }
                }
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::Truncate {
                dst, src, to_width, ..
            } => {
                self.load_vreg_to(*src, ACC, *to_width)?;
                self.store_reg_to(*dst, ACC, *to_width)?;
            }
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                let cmov_width = match width {
                    OpWidth::W8 | OpWidth::W16 => OpWidth::W16,
                    OpWidth::W32 | OpWidth::W64 => *width,
                    OpWidth::W128 => {
                        return Err(LowerError::UnsupportedOp {
                            op: "AArch64 scalar Select width W128".into(),
                        });
                    }
                };
                self.load_vreg_to(*src_false, ACC, *width)?;
                self.load_vreg_to(*src_true, RHS, *width)?;
                self.load_vreg_to(*cond, B0, OpWidth::W64)?;
                {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_test_rr(B0, B0, OpWidth::W64);
                    e.emit_cmovcc(X86Cond::Ne, ACC, RHS, cmov_width);
                }
                self.store_reg_to(*dst, ACC, *width)?;
            }
            OpKind::CMove {
                dst,
                src,
                cond,
                width,
            } => self.lower_cmove(*dst, *src, *cond, *width)?,
            OpKind::ReadSysReg { dst, reg } => self.lower_read_sysreg(*dst, *reg)?,
            OpKind::WriteSysReg { reg, src } => self.lower_write_sysreg(*reg, *src)?,
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => self.lower_load(guest_pc, *dst, addr, *width, *sign)?,
            OpKind::LoadPair {
                dst1,
                dst2,
                addr,
                width,
            } => self.lower_load_pair(guest_pc, *dst1, *dst2, addr, *width)?,
            OpKind::LoadExclusive {
                dst,
                addr,
                width,
                order,
            } => {
                self.lower_load_exclusive(guest_pc, *dst, addr, *width)?;
                if matches!(
                    order,
                    MemoryOrder::Acquire | MemoryOrder::AcqRel | MemoryOrder::SeqCst
                ) {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mfence();
                }
            }
            OpKind::Store { src, addr, width } => self.lower_store(guest_pc, *src, addr, *width)?,
            OpKind::StorePair {
                src1,
                src2,
                addr,
                width,
            } => self.lower_store_pair(guest_pc, *src1, *src2, addr, *width)?,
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
                self.lower_store_exclusive(guest_pc, *status, *src, addr, *width)?;
                if matches!(
                    order,
                    MemoryOrder::Release | MemoryOrder::AcqRel | MemoryOrder::SeqCst
                ) {
                    let mut e = X86Emitter::new(&mut self.code);
                    e.emit_mfence();
                }
            }
            OpKind::ClearExclusive => {
                self.lower_clear_exclusive()?;
            }
            OpKind::VLoad { dst, addr, width } => self.lower_vload(guest_pc, *dst, addr, *width)?,
            OpKind::VStore { src, addr, width } => {
                self.lower_vstore(guest_pc, *src, addr, *width)?
            }
            OpKind::Prefetch { .. } => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_nop();
            }
            OpKind::AtomicLoad {
                dst,
                addr,
                width,
                order,
            } => self.lower_atomic_load(guest_pc, *dst, addr, *width, *order)?,
            OpKind::AtomicStore {
                src,
                addr,
                width,
                order,
            } => self.lower_atomic_store(guest_pc, *src, addr, *width, *order)?,
            OpKind::AtomicRmw {
                dst,
                addr,
                src,
                op,
                width,
                order,
            } => self.lower_atomic_rmw(guest_pc, *dst, addr, *src, *op, *width, *order)?,
            OpKind::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                order,
            } => self.lower_cas(
                guest_pc, *dst, *success, addr, *expected, *new_val, *width, *order,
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
                failure_order: _,
            } => self.lower_cas_pair(
                guest_pc,
                *dst_lo,
                *dst_hi,
                *success,
                addr,
                *expected_lo,
                *expected_hi,
                *new_lo,
                *new_hi,
                *order,
            )?,
            OpKind::Fence { .. } => {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mfence();
            }
            OpKind::TestCondition { dst, cond } | OpKind::SetCC { dst, cond, .. } => {
                self.emit_condition_to_reg(*cond, ACC)?;
                self.store_reg_to(*dst, ACC, OpWidth::W64)?;
            }
            // Scalar FP (15 ops)
            OpKind::FAdd { .. }
            | OpKind::FSub { .. }
            | OpKind::FMul { .. }
            | OpKind::FDiv { .. }
            | OpKind::FFma { .. }
            | OpKind::FSqrt { .. }
            | OpKind::FAbs { .. }
            | OpKind::FNeg { .. }
            | OpKind::FMin { .. }
            | OpKind::FMax { .. }
            | OpKind::FCmp { .. }
            | OpKind::FConvert { .. }
            | OpKind::IntToFp { .. }
            | OpKind::FpToInt { .. }
            | OpKind::FRound { .. } => self.lower_fp_op(guest_pc, &op.kind)?,
            // Vector / NEON SIMD
            OpKind::VMov { .. }
            | OpKind::VAnd { .. }
            | OpKind::VAndNot { .. }
            | OpKind::VOr { .. }
            | OpKind::VXor { .. }
            | OpKind::VBitSelect { .. }
            | OpKind::VAdd { .. }
            | OpKind::VSub { .. }
            | OpKind::VAddSubSat { .. }
            | OpKind::VMul { .. }
            | OpKind::VDiv { .. }
            | OpKind::VMax { .. }
            | OpKind::VMin { .. }
            | OpKind::VFMinMaxNm { .. }
            | OpKind::VFma { .. }
            | OpKind::VUnary { .. }
            | OpKind::VReduce { .. }
            | OpKind::VPermute2 { .. }
            | OpKind::VTableLookup { .. }
            | OpKind::VInterleave { .. }
            | OpKind::VShuffle { .. }
            | OpKind::VByteShuffle { .. }
            | OpKind::VHorizontalBin { .. }
            | OpKind::VLane { .. }
            | OpKind::VNavg { .. }
            | OpKind::VShift { .. }
            | OpKind::VShiftAcc { .. }
            | OpKind::VCmp { .. }
            | OpKind::VBroadcast { .. }
            | OpKind::VInsertLane { .. }
            | OpKind::VExtractLane { .. }
            | OpKind::ArmSimdSaturating(_)
            | OpKind::ArmSimdLong(_)
            | OpKind::ArmSimdNarrow(_) => self.lower_simd_op(guest_pc, &op.kind)?,
            _ => {
                return Err(LowerError::UnsupportedOp {
                    op: format!("AArch64 state-backed lowering for {:?}", op.kind),
                });
            }
        }
        Ok(())
    }

    fn lower_block(&mut self, block: &SmirBlock, _next: Option<BlockId>) -> Result<(), LowerError> {
        if let Some(&exit_pc) = self.native_exits.get(&block.id) {
            self.block_offsets.insert(block.id, self.code.position());
            self.emit_exit_to_guest_addr(exit_pc);
            return Ok(());
        }
        if let Some(&fb) = self.fallback_blocks.get(&block.id) {
            self.block_offsets.insert(block.id, self.code.position());
            return self.emit_jit_insn_fallback(fb);
        }
        if !block.phis.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 state-backed lowering does not admit phi nodes".into(),
            });
        }
        if self.pauth_helpers {
            crate::smir::ir::validate_aarch64_instructions(block).map_err(|operation| {
                LowerError::UnsupportedOp {
                    op: operation.into(),
                }
            })?;
        }
        self.block_offsets.insert(block.id, self.code.position());
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
        if self.slice_words.is_some() {
            self.emit_slice_entry(block)?;
            return self.lower_slice_body(block, _next);
        }
        for op in &block.ops {
            self.lower_op(op)?;
        }
        if let Some(&insn_count) = self.block_insn_counts.get(&block.id) {
            self.emit_block_retirement(insn_count);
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
                    if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                        return Err(LowerError::RelocationOutOfRange {
                            offset,
                            target: target_offset,
                        });
                    }
                    self.code.patch_i32(offset, rel as i32);
                }
                RelocKind::PcRel8 => {
                    let rel = target_offset as i64 - offset as i64 - 1;
                    if rel < -128 || rel > 127 {
                        return Err(LowerError::RelocationOutOfRange {
                            offset,
                            target: target_offset,
                        });
                    }
                    self.code.patch_u8(offset, rel as i8 as u8);
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl Default for Aarch64X86_64Lowerer {
    fn default() -> Self {
        Self::new()
    }
}

impl SmirLowerer for Aarch64X86_64Lowerer {
    fn target_arch(&self) -> &'static str {
        "x86_64"
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        if !func.locals.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 state-backed lowering does not admit stack locals".into(),
            });
        }
        self.code.clear();
        self.block_offsets.clear();
        self.pending_jumps.clear();
        self.relocations.clear();
        self.deferred_mem_slow_paths.clear();
        self.omit_frame = false;
        self.collect_virtuals(func);
        #[cfg(all(target_os = "linux", target_arch = "x86_64", feature = "smir-jit"))]
        {
            // Only the private scalar slice contract excludes helper calls
            // other than checked memory and the optional boundary guard.
            self.omit_frame = self.frame_size == 0
                && self
                    .slice_words
                    .as_ref()
                    .is_some_and(|(_, guarded)| !guarded)
                && !func
                    .blocks
                    .iter()
                    .flat_map(|block| &block.ops)
                    .any(|op| op.kind.reads_memory() || op.kind.writes_memory());
        }
        self.plan_hot_gpr_cache(func);

        let entry_offset = self.code.position();
        self.emit_prologue();

        let mut blocks = func
            .get_block(func.entry)
            .into_iter()
            .chain(func.blocks.iter().filter(|block| block.id != func.entry))
            .peekable();
        while let Some(block) = blocks.next() {
            self.lower_block(block, blocks.peek().map(|next| next.id))?;
        }
        self.emit_deferred_mem_slow_paths()?;
        self.fixup_jumps()?;

        Ok(LowerResult {
            code_size: self.code.len(),
            entry_offset,
            block_offsets: self.block_offsets.clone(),
            relocations: self.relocations.clone(),
            stack_size: self.total_stack_frame_size(),
        })
    }

    fn code_buffer(&self) -> &CodeBuffer {
        &self.code
    }

    fn finalize(&mut self) -> Result<Vec<u8>, LowerError> {
        Ok(self.code.data().to_vec())
    }
}

fn align16(n: usize) -> usize {
    (n + 15) & !15
}
