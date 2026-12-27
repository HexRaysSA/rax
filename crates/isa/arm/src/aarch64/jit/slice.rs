//! Bounded, same-page AArch64 slices compiled for the Linux x86-64 host.

use super::*;
use crate::aarch64::system::SystemPreparation;
use rax_model_arm::common::fp_access::FpAccessRequirements;
use rax_smir::abi::aarch64::slice::Aarch64NativeSlice;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{ArchReg, ArmReg, BlockId, FunctionId, VReg};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::lower::SmirLowerer;
use rax_smir::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;
use rax_smir::runtime::admission::is_aarch64_x86_64_native_safe_excluding;
use rax_smir::runtime::executable_memory::ExecutableMemory;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

const MAX_WORDS: usize = 32;
const MAX_RETIRE: u64 = 64;

fn slice_hot_threshold() -> u32 {
    static THRESHOLD: OnceLock<u32> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("RAX_A64_JIT_SLICE_HOT_THRESHOLD")
            .ok()
            .and_then(|value| value.parse::<u32>().ok())
            .filter(|&value| value != 0)
            .unwrap_or(A64_JIT_HOT_THRESHOLD)
    })
}

struct NativeSlice {
    code: ExecutableMemory,
    entry: usize,
    source: Box<[u8]>,
    physical: u64,
}

struct VmGuard<'a> {
    cpu: *mut AArch64Cpu,
    region: &'a NativeSlice,
    start: u64,
    first: bool,
    should_stop: &'a dyn Fn() -> bool,
    continuation: Option<Result<SystemPreparation, ArmError>>,
}

unsafe extern "sysv64" fn check_vm_boundary(
    slice: *mut Aarch64NativeSlice,
    pc: u64,
    word: u32,
) -> u64 {
    // SAFETY: Both pointers belong to the synchronous slice entry and
    // generated code releases its access while calling this guard.
    let slice = unsafe { &mut *slice };
    let guard = unsafe { &mut *slice.guard_context.cast::<VmGuard<'_>>() };
    let cpu = unsafe { &mut *guard.cpu };
    let preparation = if std::mem::replace(&mut guard.first, false) {
        Ok(SystemPreparation::Ready)
    } else {
        if (guard.should_stop)() {
            return 0;
        }
        cpu.prepare_system_instruction()
    };
    if matches!(preparation, Ok(SystemPreparation::Ready)) {
        cpu.clear_bounded_fetch_metadata();
        let mut bytes = [0; 4];
        if let Ok(pa) = cpu.translate_address(pc, false, true)
            && pc
                .checked_sub(guard.start)
                .and_then(|offset| guard.region.physical.checked_add(offset))
                == Some(pa)
            && cpu.memory.jit_ram_snapshot(pa, &mut bytes)
            && u32::from_le_bytes(bytes) == word
        {
            cpu.note_bounded_pc(pc);
            return 1;
        }
        // The prepared attempt must re-enter the interpreter at this word.
        // Preserve the currently executing mapping through the owning Arc.
        cpu.jit.slices = SliceCache::default();
    }
    guard.continuation = Some(preparation);
    0
}

#[derive(Default)]
pub(in super::super) struct SliceCache {
    regions: HashMap<u64, (JitModeTag, bool, Option<Arc<NativeSlice>>)>,
    hot: HashMap<u64, u32>,
}

fn scalar_operand(value: &VReg) -> bool {
    matches!(
        value,
        VReg::Virtual(_)
            | VReg::Imm(_)
            | VReg::Arch(ArchReg::Arm(ArmReg::X(_) | ArmReg::Sp | ArmReg::Nzcv))
    )
}

fn scalar_op(op: &OpKind) -> bool {
    matches!(
        op,
        OpKind::Nop
            | OpKind::SpinHint
            | OpKind::Mov { .. }
            | OpKind::Add { .. }
            | OpKind::Sub { .. }
            | OpKind::Adc { .. }
            | OpKind::Sbb { .. }
            | OpKind::MulAdd { .. }
            | OpKind::MulSub { .. }
            | OpKind::Neg { .. }
            | OpKind::And { .. }
            | OpKind::Or { .. }
            | OpKind::Xor { .. }
            | OpKind::AndNot { .. }
            | OpKind::Not { .. }
            | OpKind::Cmp { .. }
            | OpKind::Cmn { .. }
            | OpKind::Test { .. }
            | OpKind::TestCondition { .. }
            | OpKind::Select { .. }
            | OpKind::CMove { .. }
            | OpKind::Shl { .. }
            | OpKind::Shr { .. }
            | OpKind::Sar { .. }
            | OpKind::Ror { .. }
            | OpKind::Clz { .. }
            | OpKind::Bfx { .. }
            | OpKind::Bfi { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
    )
}

impl AArch64Cpu {
    pub(crate) fn native_slices_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_none())
    }

    fn compile_native_slice(&self, user: bool) -> Option<NativeSlice> {
        let start = self.pc;
        let pa = self.translate_address(start, false, true).ok()?;
        let available = (4096 - (start as usize & 0xfff)).min(MAX_WORDS * 4);
        let mut source = [0; MAX_WORDS * 4];
        if !self.memory.jit_ram_snapshot(pa, &mut source[..available]) {
            return None;
        }
        let mut instructions = Vec::new();
        for (index, bytes) in source[..available].chunks_exact(4).enumerate() {
            let pc = start.checked_add((index * 4) as u64)?;
            let raw = u32::from_le_bytes(bytes.try_into().unwrap());
            let mut fp = FpAccessRequirements::default();
            fp.observe(raw);
            let scalar_memory = user && raw & 0x3f00_0000 == 0x3900_0000;
            if fp.data
                || fp.system
                || fp.sve
                || (matches!((raw >> 25) & 15, 4 | 6 | 12 | 14) && !scalar_memory)
            {
                break;
            }
            // Entry checks remain valid across the slice: admitted words
            // cannot change the execution mode, features, IL, or BTYPE.
            if self.check_instruction_entry(raw).is_err() {
                break;
            }
            let Some(mut graph) = self.lift_native_instruction(pc, raw) else {
                break;
            };
            if !self.config.features.contains(graph.fp_features)
                || graph.fp_access.data
                || graph.fp_access.system
                || graph.fp_access.sve
                || !is_aarch64_x86_64_native_safe_excluding(&graph.function, &graph.exits, user)
            {
                break;
            }
            let block = graph.function.blocks.remove(0);
            let memory_ops = block
                .ops
                .iter()
                .filter(|op| op.kind.reads_memory() || op.kind.writes_memory())
                .count();
            // Unsigned-immediate scalar loads and stores have no base
            // writeback. All computations ahead of their helper must be
            // temporary so a failed access cannot affect guest registers.
            let memory_allowed = scalar_memory && memory_ops == 1 && !self.sp_alignment_enabled();
            if !block.ops.iter().all(|op| {
                op.kind.dests().iter().all(scalar_operand)
                    && op.kind.source_vregs().iter().all(scalar_operand)
                    && if memory_allowed {
                        matches!(op.kind, OpKind::Load { .. } | OpKind::Store { .. })
                            || (scalar_op(&op.kind)
                                && op
                                    .kind
                                    .dests()
                                    .iter()
                                    .all(|v| matches!(v, VReg::Virtual(_))))
                    } else {
                        scalar_op(&op.kind)
                    }
            }) {
                break;
            }
            let stops = block.ops.iter().any(|op| op.kind.writes_memory())
                || !matches!(block.terminator, Terminator::Branch { target }
                    if graph.exits.get(&target) == Some(&pc.wrapping_add(4)));
            instructions.push((block, graph.exits, raw));
            if stops {
                break;
            }
        }
        if instructions.len() < 2 {
            return None;
        }
        if user && instructions.len() < 4 {
            // A short looping slice pays the entry cost once per batch.
            // Short prefixes that exit after one pass stay interpreted.
            let (block, targets, _) = instructions.last()?;
            let loops = |target| {
                targets
                    .get(&target)
                    .is_some_and(|pc| (start..=block.guest_pc).contains(pc))
            };
            match block.terminator {
                Terminator::Branch { target } if loops(target) => {}
                Terminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } if loops(true_target) || loops(false_target) => {}
                _ => return None,
            }
        }
        let length = instructions.len();
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), start);
        let mut exits = HashMap::new();
        let mut words = HashMap::new();
        let mut next_exit = length as u32;
        for (index, (mut block, targets, raw)) in instructions.into_iter().enumerate() {
            block.id = BlockId(index as u32);
            let terminal_store = block.ops.iter().any(|op| op.kind.writes_memory());
            let mut target_for = |target| -> Option<BlockId> {
                let pc = *targets.get(&target)?;
                let position = pc.checked_sub(start).filter(|delta| delta % 4 == 0);
                if !terminal_store
                    && let Some(position) = position.filter(|p| *p / 4 < length as u64)
                {
                    return Some(BlockId((position / 4) as u32));
                }
                let id = BlockId(next_exit);
                next_exit += 1;
                exits.insert(id, pc);
                Some(id)
            };
            block.terminator = match block.terminator {
                Terminator::Branch { target } => Terminator::Branch {
                    target: target_for(target)?,
                },
                Terminator::CondBranch {
                    cond,
                    true_target,
                    false_target,
                } => Terminator::CondBranch {
                    cond,
                    true_target: target_for(true_target)?,
                    false_target: target_for(false_target)?,
                },
                _ => return None,
            };
            words.insert(block.id, raw);
            function.add_block(block);
        }
        for (&id, &pc) in &exits {
            let mut block = SmirBlock::new(id, pc);
            block.terminator = Terminator::Return { values: vec![] };
            function.add_block(block);
        }
        let mut lowerer = Aarch64X86_64Lowerer::new();
        lowerer.set_native_exits(exits);
        lowerer.set_native_slice(words, !user);
        let lower = lowerer.lower_function(&function).ok()?;
        if !lower.relocations.is_empty() {
            return None;
        }
        Some(NativeSlice {
            code: ExecutableMemory::new(&lowerer.finalize().ok()?).ok()?,
            entry: lower.entry_offset,
            source: source[..length * 4].into(),
            physical: pa,
        })
    }

    fn native_slice(
        &mut self,
        budget: u64,
        user: bool,
        backedge: bool,
    ) -> Option<Arc<NativeSlice>> {
        let cached = self.jit.slices.regions.get(&self.pc);
        if budget < 2
            || self.pc & 3 != 0
            || (!backedge && cached.is_none())
            || matches!(cached, Some((_, cached_user, None)) if *cached_user == user)
            || self.native_code_is_off()
            || self.execution.native_fault.is_some()
            || self.aarch32.is_some()
            || self.il
            || self.btype != 0
            || self.halted
            || self.wfi
            || self.wfe
            || !self.pending_exceptions.is_empty()
            || !self.breakpoints.is_empty()
            || !self.watchpoints.is_empty()
            || self.instruction_debug_armed()
            || self.fp_traps_enabled()
            || self.alternates_fp()
        {
            return None;
        }
        let mode = cached.map(|_| self.jit_mode_tag());
        if let Some((cached_mode, cached_user, region)) = cached
            && Some(*cached_mode) == mode
            && *cached_user == user
        {
            return region.clone();
        }
        if !backedge {
            return None;
        }
        let hot = self.jit.slices.hot.entry(self.pc).or_insert(0);
        *hot = hot.saturating_add(1);
        if *hot < slice_hot_threshold() {
            return None;
        }
        self.jit.slices.hot.remove(&self.pc);
        let mode = mode.unwrap_or_else(|| self.jit_mode_tag());
        let region = self.compile_native_slice(user).map(Arc::new);
        if self.jit.slices.regions.len() >= 4096 {
            self.jit.slices = SliceCache::default();
        }
        self.jit
            .slices
            .regions
            .insert(self.pc, (mode, user, region.clone()));
        region
    }

    pub(crate) fn run_user_native_slice(
        &mut self,
        budget: u64,
        backedge: bool,
    ) -> Option<(u64, Option<ArmError>)> {
        if self.current_el != 0 || self.sp_alignment_enabled() {
            return None;
        }
        let region = self.native_slice(budget, true, backedge)?;
        let mut current = [0; MAX_WORDS * 4];
        let current = &mut current[..region.source.len()];
        self.clear_bounded_fetch_metadata();
        let pa = self.translate_address(self.pc, false, true).ok()?;
        if pa != region.physical
            || !self.memory.jit_ram_snapshot(pa, current)
            || current != &*region.source
        {
            self.jit.slices = SliceCache::default();
            return None;
        }
        let limit = budget.min(MAX_RETIRE);
        let mut call = Aarch64NativeSlice {
            regs: self.jit_marshal_with_fp(false),
            remaining: limit,
            guard: None,
            guard_context: std::ptr::null_mut(),
        };
        self.jit.bounded_active = true;
        call.regs.ctx = (&raw mut *self) as u64;
        // SAFETY: This executable uses the private unguarded ABI, and helper
        // callbacks can access the CPU only for the duration of this call.
        unsafe { region.code.run_aarch64_slice(region.entry, &mut call) };
        self.jit.bounded_active = false;
        let retired = limit - call.remaining;
        self.finish_native_slice(&call, retired);
        let mut fault = self.execution.native_fault.take();
        if let Some(ArmError::MemoryError(info)) = fault.as_mut() {
            self.retag_fault_address(info);
        }
        Some((retired, fault))
    }

    /// Execute at most the requested number of scheduler attempts, including
    /// an interrupt or interpreter handoff at an already prepared boundary.
    pub(crate) fn step_system_native_slice(
        &mut self,
        budget: u64,
        backedge: bool,
        should_stop: &dyn Fn() -> bool,
    ) -> (Result<CpuExit, ArmError>, u64) {
        if self.execution.native_fault.is_some()
            || (!backedge && !self.jit.slices.regions.contains_key(&self.pc))
        {
            return (self.step_system(), 1);
        }
        let preparation = match self.prepare_system_instruction() {
            Ok(preparation) => preparation,
            Err(error) => return (Err(error), 1),
        };
        if !matches!(preparation, SystemPreparation::Ready) {
            return (self.finish_system_preparation(preparation, false, true), 1);
        }
        let Some(region) = self.native_slice(budget, false, backedge) else {
            return (self.finish_system_preparation(preparation, false, true), 1);
        };
        let limit = budget.min(MAX_RETIRE);
        let regs = self.jit_marshal_with_fp(false);
        let start = self.pc;
        self.jit.bounded_active = true;
        let mut guard = VmGuard {
            cpu: &raw mut *self,
            region: &region,
            start,
            first: true,
            should_stop,
            continuation: None,
        };
        let mut call = Aarch64NativeSlice {
            regs,
            remaining: limit,
            guard: Some(check_vm_boundary),
            guard_context: (&mut guard as *mut VmGuard<'_>).cast(),
        };
        // SAFETY: The guard and CPU are live for this synchronous invocation.
        // The guarded executable and callback use the same private slice ABI.
        unsafe { region.code.run_aarch64_slice(region.entry, &mut call) };
        self.jit.bounded_active = false;
        let retired = limit - call.remaining;
        if retired != 0 {
            self.finish_native_slice(&call, retired);
        }
        if let Some(preparation) = guard.continuation {
            let result = preparation
                .and_then(|preparation| self.finish_system_preparation(preparation, false, false));
            (result, retired + 1)
        } else {
            (Ok(CpuExit::Continue), retired)
        }
    }

    fn finish_native_slice(&mut self, call: &Aarch64NativeSlice, retired: u64) {
        self.jit_publish_with_fp(&call.regs, false);
        self.last_instruction_size = 4;
        self.btype = 0;
        self.insn_count = self.insn_count.wrapping_add(retired);
        self.cycle_count = self.cycle_count.wrapping_add(retired);
        self.jit.bounded_runs = self.jit.bounded_runs.wrapping_add(u64::from(retired != 0));
    }
}
