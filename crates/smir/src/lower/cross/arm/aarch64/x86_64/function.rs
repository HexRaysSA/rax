//! Functions, blocks and the dispatch of operations.

use crate::ir::ops::{ArmRuntimeOp, OpKind, SmirOp};
use crate::ir::types::{ArchReg, ArmReg, BlockId, Condition, ShiftOp, VReg, VirtualId};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::{LowerError, LowerResult, positions};
use crate::optimize::page_loops::{PageLoops, Role};

use super::Aarch64X86_64Lowerer;
use super::block_registers::BlockRegisters;
use super::exclusive::{ExclusiveValue, uses_monitor};
use super::flag_plan::FlagOptions;
use super::homes::Homes;
use super::integer::{AddSub, Logic};
use super::region::{Exits, Fused, RegionPlan, Temporary, may_exit};
use super::stubs::PointerSlots;
use super::system::writes_fpcr;
use super::tlb::TlbTable;

const NZCV: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Nzcv));
const FPSR: VReg = VReg::Arch(ArchReg::Arm(ArmReg::Fpsr));

impl Aarch64X86_64Lowerer {
    fn reset(&mut self) {
        self.code.clear();
        self.constants.clear();
        self.block_offsets.clear();
        self.pending_jumps.clear();
        self.stub_uses.clear();
        self.cold_paths.clear();
        self.frame_size = 0;
        self.frame_size_patches.clear();
        self.omit_frame = false;
        self.virtual_slots.clear();
        self.pointers = PointerSlots::default();
        self.call_block = None;
        self.sse2_block = None;
        self.monitor = None;
        self.armed_blocks.clear();
        self.open_loads.clear();
        self.homes = Homes::default();
        self.active_runs.clear();
        self.free_address_slots.clear();
        self.recent_misses.clear();
        self.renaming = None;
        self.host_nzcv = None;
        self.next_condition = None;
        self.waiting_compare = None;
        self.hot_helper_calls = 0;
    }

    pub(super) fn exits(&self) -> Exits<'_> {
        Exits {
            blocks: &self.native_exits,
            edges: &self.native_exit_edges,
            fallbacks: &self.fallback_blocks,
        }
    }

    /// Whether any operation of a block that is lowered from its operations
    /// satisfies `test`.
    fn any_operation(&self, func: &SmirFunction, test: impl Fn(&OpKind) -> bool) -> bool {
        let exits = self.exits();
        func.blocks
            .iter()
            .filter(|block| exits.has_operations(block.id))
            .flat_map(|block| &block.ops)
            .any(|op| test(&op.kind))
    }

    pub(super) fn compile(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        if !func.locals.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 state-backed lowering does not admit stack locals".into(),
            });
        }
        self.reset();
        let pages = self.begin_page_loops(func);
        let func = pages.as_deref().map_or(func, |pages| &pages.func);
        let result = self.compile_blocks(func, pages.as_deref());
        self.end_page_loops();
        result
    }

    /// Compile `func`, some of whose loops have the second copies `copies`.
    fn compile_blocks(
        &mut self,
        func: &SmirFunction,
        copies: Option<&PageLoops>,
    ) -> Result<LowerResult, LowerError> {
        if self.any_operation(func, writes_fpcr) {
            self.controls.forget();
        }
        let flags = FlagOptions {
            compares_again: self.linked.is_some(),
            has_markers: self.captures_nzcv(),
        };
        self.region = RegionPlan::new(func, &self.exits(), copies, flags);
        self.plan_retirement(func);
        self.omit_frame = self.needs_no_frame(func);
        self.uses_host_fp = self.any_operation(func, |kind| self.uses_float_environment(kind));
        self.find_runs(func);
        self.assign_homes(func);
        self.reserve_pointers(func);

        let entry_offset = self.code.position();
        self.emit_prologue();

        // Exits and fallbacks follow the blocks with operations, so that those
        // continue into each other.
        let exits = self.exits();
        let (mut blocks, leaving): (Vec<&SmirBlock>, Vec<&SmirBlock>) = func
            .get_block(func.entry)
            .into_iter()
            .chain(func.blocks.iter().filter(|block| block.id != func.entry))
            .filter(|block| !self.is_counted_edge(block.id))
            .partition(|block| block.id == func.entry || exits.has_operations(block.id));
        blocks.extend(leaving);
        for (index, block) in blocks.iter().enumerate() {
            let next = blocks.get(index + 1).map(|next| next.id);
            self.lower_block(block, next)?;
        }
        positions::note(self.code.position(), positions::Position::Cold);
        self.emit_cold_paths()?;
        self.emit_stubs()?;
        self.emit_constants()?;
        self.resolve_jumps()?;
        self.finish_frame();

        Ok(LowerResult {
            code_size: self.code.len(),
            entry_offset,
            block_offsets: self.block_offsets.clone(),
            relocations: Vec::new(),
            stack_size: self.frame_size,
        })
    }

    /// Whether `func` keeps every value in the guest state and calls nothing.
    /// Only a slice can be small enough for the frame to matter. The sequences for
    /// instructions that an older host lacks use it.
    fn needs_no_frame(&self, func: &SmirFunction) -> bool {
        if !self.host.avx2 || !self.lowers_unguarded_slice() || self.any_operation(func, may_exit) {
            return false;
        }
        let exits = self.exits();
        func.blocks
            .iter()
            .filter(|block| exits.has_operations(block.id))
            .all(|block| {
                let plan = self.region.blocks.get(&block.id);
                let needs_slot = |vreg: &VReg| {
                    let VReg::Virtual(id) = vreg else {
                        return false;
                    };
                    plan.is_none_or(|plan| {
                        !plan.fused.contains_key(id)
                            && plan
                                .temporaries
                                .get(id)
                                .is_none_or(|range| range.last_use != range.defined)
                    })
                };
                !block
                    .ops
                    .iter()
                    .any(|op| op.kind.dests().iter().any(needs_slot))
            })
    }

    fn reserve_pointers(&mut self, func: &SmirFunction) {
        if self.omit_frame {
            return;
        }
        let inline_exclusives = self.fast_tlb_enabled && self.atomic_helpers;
        if inline_exclusives && self.any_operation(func, uses_monitor) {
            self.reserve_monitor();
        }
        self.find_armed_monitors(func);
        if self.linked.is_some() {
            // The pointers in the guest state are not null.
            return;
        }
        if self.fast_tlb_enabled {
            for (index, table) in TlbTable::ALL.into_iter().enumerate() {
                if self.any_operation(func, |kind| table.used_by(kind)) {
                    self.pointers.tlbs[index] = Some(self.frame_slot(8));
                }
            }
        }
        if self.budgeted_native_exit_edges && !self.native_exit_edges.is_empty() {
            self.pointers.exit_request = Some(self.frame_slot(8));
        }
    }

    fn lower_block(&mut self, block: &SmirBlock, next: Option<BlockId>) -> Result<(), LowerError> {
        self.block_offsets.insert(block.id, self.code.position());
        self.block = block.id;
        self.block_pc = block.guest_pc;
        let position = positions::Position::Instruction(block.guest_pc);
        positions::note(self.code.position(), position);
        self.operation = 0;
        self.host_nzcv = None;
        self.monitor_may_be_armed = self.armed_blocks.contains(&block.id);
        if let Some(&exit_pc) = self.native_exits.get(&block.id) {
            self.emit_exit_to_guest_addr(exit_pc);
            return Ok(());
        }
        if let Some(&fallback) = self.fallback_blocks.get(&block.id) {
            return self.lower_fallback(fallback, next);
        }
        if let Some(Role::Guard(index)) = self.page_role(block.id) {
            if self.monitor_may_be_armed && self.guards_shared_memory(block.id) {
                self.emit_tested_hand_off();
            }
            return self.lower_page_guard(index, next);
        }
        if !block.phis.is_empty() {
            return Err(LowerError::UnsupportedOp {
                op: "AArch64 state-backed lowering does not admit phi nodes".into(),
            });
        }
        if self.pauth_helpers {
            crate::ir::validate_aarch64_instructions(block).map_err(|operation| {
                LowerError::UnsupportedOp {
                    op: operation.into(),
                }
            })?;
        }
        self.emit_slice_entry(block)?;
        let registers = self
            .region
            .blocks
            .get_mut(&block.id)
            .map_or_else(BlockRegisters::default, |plan| {
                std::mem::take(&mut plan.registers)
            });
        let mut index = 0;
        while let Some(op) = block.ops.get(index) {
            self.operation = index;
            let position = positions::Position::Instruction(op.guest_pc);
            positions::note(self.code.position(), position);
            let lowered = self.lower_conditional_compare(block)?;
            if lowered == 0 {
                self.next_condition = next_condition(&block.ops[index + 1..]);
                self.lower_operation(op, registers.dests(index), registers.sources(index))?;
            }
            index += lowered.max(1);
            self.release_temporaries(index - 1);
            self.release_runs(index - 1);
        }
        self.operation = block.ops.len();
        let faults = matches!(
            block.terminator,
            Terminator::Trap { .. } | Terminator::Unreachable
        );
        // The exit of a fault counts the instructions of a linked region.
        let pending = if self.linked.is_none() || !faults {
            self.emit_retirement(block)
        } else {
            0
        };
        self.emit_request_check(block.id);
        self.lower_terminator(block, pending, next)?;
        self.release_temporaries(usize::MAX);
        Ok(())
    }

    /// Temporaries that get a register when the current operation defines them.
    fn defined_temporaries(&self, dests: &[VReg]) -> Vec<(VirtualId, Temporary)> {
        let Some(plan) = self.block_plan() else {
            return Vec::new();
        };
        dests
            .iter()
            .filter_map(|dst| {
                let VReg::Virtual(id) = dst else { return None };
                let range = plan.temporaries.get(id)?;
                let starts = range.defined == self.operation && range.last_use > range.defined;
                starts.then_some((*id, *range))
            })
            .collect()
    }

    /// Lower `op`, which writes `dests` and reads `sources`.
    pub(super) fn lower_operation(
        &mut self,
        op: &SmirOp,
        dests: &[VReg],
        sources: &[VReg],
    ) -> Result<(), LowerError> {
        if let [dst @ VReg::Virtual(_)] = *dests
            && self.fused_value(dst).is_some()
        {
            return Ok(());
        }
        let names = |register: &VReg| dests.contains(register) || sources.contains(register);
        // These name FPSR because they add exceptions, which stay in MXCSR.
        let adds_exceptions = matches!(
            op.kind,
            OpKind::ArmHost(_) | OpKind::ArmRuntime(ArmRuntimeOp::Sequence(_))
        );
        let accesses_fpsr = self.uses_host_fp && names(&FPSR) && !adds_exceptions;
        if names(&NZCV) || accesses_fpsr || !self.handles_host_flags(&op.kind) {
            self.release_host_flags();
        }
        if accesses_fpsr {
            self.emit_synchronize_fpsr();
        }
        self.emit_hand_off_before(&op.kind);
        let defined = self.defined_temporaries(dests);
        self.assign_temporaries(&defined, self.operation);
        self.dispatch(op)
    }

    /// Whether the lowering of `kind` leaves RFLAGS alone, or uses NZCV in it.
    fn handles_host_flags(&self, kind: &OpKind) -> bool {
        match kind {
            OpKind::Nop
            | OpKind::SpinHint
            | OpKind::Prefetch { .. }
            | OpKind::TestCondition { .. }
            | OpKind::SetCC { .. }
            | OpKind::CMove { .. }
            | OpKind::Adc { .. }
            | OpKind::Sbb { .. }
            | OpKind::Not { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
            | OpKind::VMov { .. }
            | OpKind::VAnd { .. }
            | OpKind::VAndNot { .. }
            | OpKind::VOr { .. }
            | OpKind::VXor { .. }
            | OpKind::VBitSelect { .. }
            | OpKind::VBroadcast { .. }
            | OpKind::VInsertLane { .. }
            | OpKind::VExtractLane { .. }
            | OpKind::FAbs { .. }
            | OpKind::FNeg { .. }
            | OpKind::ArmRuntime(
                ArmRuntimeOp::Load { .. }
                | ArmRuntimeOp::Store { .. }
                | ArmRuntimeOp::SelectLevel { .. }
                | ArmRuntimeOp::SelectRegions { .. },
            ) => true,
            OpKind::Select { cond, .. } => {
                matches!(self.fused_value(*cond), Some(Fused::Condition(_)))
            }
            OpKind::Mov { src, .. } => Self::is_plain(src),
            OpKind::Add {
                src2, flags, width, ..
            } => !flags.updates_any() && AddSub::Add.fits_lea(src2, *width),
            OpKind::Sub {
                src2, flags, width, ..
            } => !flags.updates_any() && AddSub::Sub.fits_lea(src2, *width),
            _ => false,
        }
    }

    fn dispatch(&mut self, op: &SmirOp) -> Result<(), LowerError> {
        let guest_pc = op.guest_pc;
        match &op.kind {
            OpKind::ArmInstructionBegin { raw, features } => {
                self.lower_pauth_helper(0, *raw, guest_pc, *features)
            }
            OpKind::ArmInstructionCommit { raw } => self.lower_pauth_helper(2, *raw, guest_pc, 0),
            OpKind::ArmPauth(operation) if operation.valid() => {
                self.lower_pauth_helper(1, operation.raw, guest_pc, 0)
            }
            OpKind::ArmPauth(..) => Err(LowerError::UnsupportedOp {
                op: "invalid AArch64 PAuth descriptor".into(),
            }),
            OpKind::ArmRuntime(operation) => self.lower_runtime(guest_pc, operation),
            OpKind::ArmHostAccess(access) => self.lower_encoded_access(guest_pc, access),
            OpKind::ArmHost(operation) => self.lower_encoded_instruction(guest_pc, operation),
            // The interpreter ignores prefetches too.
            OpKind::Nop | OpKind::Prefetch { .. } => Ok(()),
            OpKind::SpinHint => {
                self.asm().emit_pause();
                Ok(())
            }
            OpKind::Fence { kind } => {
                self.lower_fence(*kind);
                Ok(())
            }
            OpKind::Mov { dst, src, width } => self.lower_mov(*dst, src, *width),
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_add_sub(AddSub::Add, *dst, *src1, src2, *width, *flags),
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_add_sub(AddSub::Sub, *dst, *src1, src2, *width, *flags),
            OpKind::Cmp { src1, src2, width } => {
                self.lower_comparison(AddSub::Sub, *src1, src2, *width)
            }
            OpKind::Cmn { src1, src2, width } => {
                self.lower_comparison(AddSub::Add, *src1, src2, *width)
            }
            OpKind::Test { src1, src2, width } => self.lower_test(*src1, src2, *width),
            OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_add_sub_carry(AddSub::Add, *dst, *src1, src2, *width, *flags),
            OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_add_sub_carry(AddSub::Sub, *dst, *src1, src2, *width, *flags),
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } => self.lower_neg(*dst, *src, *width, *flags),
            OpKind::Not { dst, src, width } => self.lower_not(*dst, *src, *width),
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_logic(Logic::And, *dst, *src1, src2, *width, *flags),
            OpKind::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_and_not(*dst, *src1, src2, *width, *flags),
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_logic(Logic::Or, *dst, *src1, src2, *width, *flags),
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.lower_logic(Logic::Xor, *dst, *src1, src2, *width, *flags),
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(ShiftOp::Lsl, *dst, *src, amount, *width, *flags),
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(ShiftOp::Lsr, *dst, *src, amount, *width, *flags),
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(ShiftOp::Asr, *dst, *src, amount, *width, *flags),
            OpKind::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_shift(ShiftOp::Ror, *dst, *src, amount, *width, *flags),
            OpKind::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.lower_rol(*dst, *src, amount, *width, *flags),
            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.lower_mul(*dst_lo, *dst_hi, *src1, src2, *width, *flags, false),
            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.lower_mul(*dst_lo, *dst_hi, *src1, src2, *width, *flags, true),
            OpKind::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            } => self.lower_mul_acc(*dst, *acc, *src1, *src2, *width, false),
            OpKind::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } => self.lower_mul_acc(*dst, *acc, *src1, *src2, *width, true),
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.lower_div(*quot, *rem, *src1, src2, *width, false),
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                ..
            } => self.lower_div(*quot, *rem, *src1, src2, *width, true),
            OpKind::Clz { dst, src, width } => self.lower_clz(*dst, *src, *width),
            OpKind::Ctz { dst, src, width } => self.lower_ctz(*dst, *src, *width),
            OpKind::Popcnt { dst, src, width } => self.lower_popcnt(*dst, *src, *width),
            OpKind::Bswap { dst, src, width } => self.lower_bswap(*dst, *src, *width),
            OpKind::Rbit { dst, src, width } => self.lower_rbit(*dst, *src, *width),
            OpKind::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend,
                op_width,
            } => self.lower_bfx(*dst, *src, *lsb, *width_bits, *sign_extend, *op_width),
            OpKind::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width,
            } => self.lower_bfi(*dst, *dst_in, *src, *lsb, *width_bits, *op_width),
            OpKind::Crc32C {
                dst,
                crc,
                data,
                data_width,
            } => self.lower_crc32c(*dst, *crc, *data, *data_width),
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => self.lower_extend(*dst, *src, *from_width, *to_width, false),
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => self.lower_extend(*dst, *src, *from_width, *to_width, true),
            OpKind::Truncate {
                dst, src, to_width, ..
            } => self.lower_extend(*dst, *src, *to_width, *to_width, false),
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => self.lower_select(*dst, *cond, *src_true, *src_false, *width),
            OpKind::CMove {
                dst,
                src,
                cond,
                width,
            } => self.lower_cmove(*dst, *src, *cond, *width),
            OpKind::TestCondition { dst, cond } | OpKind::SetCC { dst, cond, .. } => {
                self.lower_condition_value(*dst, *cond)
            }
            OpKind::ReadSysReg { dst, reg } => self.lower_read_sysreg(*dst, *reg),
            OpKind::WriteSysReg { reg, src } => self.lower_write_sysreg(*reg, *src),
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => self.lower_load(guest_pc, *dst, addr, *width, *sign),
            OpKind::LoadPair {
                dst1,
                dst2,
                addr,
                width,
            } => self.lower_load_pair(guest_pc, [*dst1, *dst2], addr, *width),
            OpKind::Store { src, addr, width } => self.lower_store(guest_pc, *src, addr, *width),
            OpKind::StorePair {
                src1,
                src2,
                addr,
                width,
            } => self.lower_store_pair(guest_pc, [*src1, *src2], addr, *width),
            OpKind::VLoad { dst, addr, width } => self.lower_vload(guest_pc, *dst, addr, *width),
            OpKind::VStore { src, addr, width } => self.lower_vstore(guest_pc, *src, addr, *width),
            OpKind::LoadExclusive {
                dst, addr, width, ..
            } => {
                let (_, size) = Self::scalar_mem_width(*width)?;
                self.lower_load_exclusive(guest_pc, ExclusiveValue::Single(*dst), addr, size)
            }
            OpKind::StoreExclusive {
                status,
                src,
                addr,
                width,
                order,
            } => {
                let (_, size) = Self::scalar_mem_width(*width)?;
                let value = ExclusiveValue::Single(*src);
                self.lower_store_exclusive(guest_pc, Some(*status), value, addr, size, *order)
            }
            OpKind::ClearExclusive => self.lower_clear_exclusive(),
            OpKind::AtomicLoad {
                dst,
                addr,
                width,
                order,
            } => self.lower_atomic_load(guest_pc, *dst, addr, *width, *order),
            OpKind::AtomicStore {
                src,
                addr,
                width,
                order,
            } => self.lower_atomic_store(guest_pc, *src, addr, *width, *order),
            OpKind::AtomicRmw {
                dst,
                addr,
                src,
                op,
                width,
                order,
            } => self.lower_atomic_rmw(guest_pc, *dst, addr, *src, *op, *width, *order),
            OpKind::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                order,
            } => self.lower_cas(
                guest_pc,
                [*dst, *success],
                addr,
                [*expected, *new_val],
                *width,
                *order,
            ),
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
                [*dst_lo, *dst_hi],
                *success,
                addr,
                [*expected_lo, *expected_hi],
                [*new_lo, *new_hi],
                *order,
            ),
            kind if Self::is_scalar_float(kind) => self.lower_float(guest_pc, kind),
            kind if Self::is_vector(kind) => self.lower_vector(guest_pc, kind),
            kind => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 state-backed lowering for {kind:?}"),
            }),
        }
    }

    fn resolve_jumps(&mut self) -> Result<(), LowerError> {
        for (displacement, target) in std::mem::take(&mut self.pending_jumps) {
            let Some(&position) = self.block_offsets.get(&target) else {
                return Err(LowerError::UndefinedLabel {
                    label: format!("block_{}", target.0),
                });
            };
            self.patch_rel32(displacement, position)?;
        }
        Ok(())
    }
}

/// The first condition that `ops` test for NZCV as it is before them.
fn next_condition(ops: &[SmirOp]) -> Option<Condition> {
    for op in ops {
        match &op.kind {
            OpKind::TestCondition { cond, .. }
            | OpKind::SetCC { cond, .. }
            | OpKind::CMove { cond, .. } => return Some(*cond),
            OpKind::FCmp { .. } => return None,
            kind if !kind.flags_written().is_empty() => return None,
            _ => {}
        }
    }
    None
}
