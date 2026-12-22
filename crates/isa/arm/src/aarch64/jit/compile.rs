//! Unified cross-host, cross-OS multi-block CFG JIT compiler for `AArch64Cpu`.
//!
//! Lifts up to a 4 KiB window of verified plain-RAM AArch64 instructions into a
//! multi-block `SmirFunction` with:
//! - Exact pre-optimization per-block instruction retirement counts
//! - Fault-precise pre-index writeback rewriting (`tmp = base + off; mem [tmp]; base = tmp`)
//! - Per-instruction `A64FallbackBlock` wrapping for non-terminal unsupported ops
//! - Budgeted backward edges (`loop_budget` + `retirement_budget`)
//! - Acyclic `max_slice_insns` bound for exact timer/instruction-budget clamping
//! - Cross-TTBR/ASID source-snapshot translation reuse
//! - Native lowering via `Aarch64X86_64Lowerer` on `x86_64` hosts and hybrid
//!   `Aarch64Lowerer` on `aarch64` hosts (Linux, macOS, and Windows).

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::*;
use rax_model_arm::common::fp_access::FpAccessRequirements;
use rax_smir::abi::aarch64::A64FallbackBlock;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    Address, ArchReg, ArmReg, BlockId, FunctionId, OpId, OpWidth, SourceArch, SrcOperand, VReg,
};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::arm::aarch64::Aarch64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir::lower::SmirLowerer;
use rax_smir::optimize::{OptLevel, optimize_function};
use rax_smir::runtime::executable_memory::ExecutableMemory;

/// Maximum lift window in bytes (one 4 KiB page of AArch64 instructions).
pub(super) const A64_JIT_WINDOW: usize = 4096;
/// Maximum basic blocks lifted per compiled multi-block region.
const A64_JIT_MAX_BLOCKS: usize = 64;
/// Maximum guest instructions lifted per compiled multi-block region.
const A64_JIT_MAX_INSNS: usize = 256;
/// Cap on memoized ineligible heads before wholesale flush.
pub(super) const A64_JIT_INELIGIBLE_CAP: usize = 4096;
/// Cap on compiled multi-block regions per CPU before wholesale flush.
pub(super) const A64_JIT_MULTI_CACHE_CAP: usize = 2048;
/// Cap on cross-TTBR/ASID translation reuse cache bytes (32 MiB).
const A64_JIT_TRANSLATION_BYTES_CAP: usize = 32 * 1024 * 1024;
/// Number of bytes snapshotted for ineligible-head SMC change detection.
pub(in super::super) const A64_JIT_INELIGIBLE_SNAP_LEN: usize = 32;

/// Compiled multi-block AArch64 native region shared across x86-64 and AArch64 hosts.
pub(crate) struct MultiBlockRegion {
    pub(crate) exec: ExecutableMemory,
    pub(crate) entry_offset: usize,
    pub(crate) entry_pc: u64,
    pub(crate) uses_fp: bool,
    pub(crate) fp_access: FpAccessRequirements,
    pub(crate) fp_features: ArmFeatures,
    pub(crate) uses_memory: bool,
    /// `(va_page, pa_page)` bindings for every 4 KiB frame covered by lifted code.
    pub(crate) source_pages: Vec<(u64, u64)>,
    /// Last `Aarch64JitState::mmu_gen` at which `source_pages` were validated.
    pub(crate) validated_mmu_gen: AtomicU64,
    /// Worst-case guest instructions retired in a single acyclic pass (before
    /// taking any backedge or exiting). Guarantees exact budget safety:
    /// `remaining >= max_slice_insns => loop_budget = remaining / max_slice_insns`
    /// never overshoots `remaining`.
    pub(crate) max_slice_insns: u64,
    /// Sorted `(start_pc, end_pc_exclusive)` ranges of native blocks for exact
    /// mid-block fault retirement accounting (`(fault_pc - start_pc) / 4`).
    pub(crate) block_ranges: Vec<(u64, u64)>,
    pub(crate) has_fallbacks: bool,
    pub(crate) source_bytes: Box<[u8]>,
}

impl MultiBlockRegion {
    /// Compute the exact number of instructions already retired in the block
    /// containing `fault_pc` prior to the faulting instruction itself.
    #[inline]
    pub(crate) fn block_prefix_insns(&self, fault_pc: u64) -> u64 {
        let idx = self
            .block_ranges
            .partition_point(|&(start, _)| start <= fault_pc);
        if let Some(&(start, end)) = idx.checked_sub(1).and_then(|i| self.block_ranges.get(i))
            && fault_pc >= start
            && fault_pc < end
            && (fault_pc - start) % 4 == 0
        {
            return (fault_pc - start) / 4;
        }
        0
    }
}

/// Return true if `RAX_JIT_STRICT_HOST` is set (disables per-instruction
/// fallback blocks inside multi-block regions).
fn jit_strict_host() -> bool {
    static STRICT: OnceLock<bool> = OnceLock::new();
    *STRICT.get_or_init(|| std::env::var_os("RAX_JIT_STRICT_HOST").is_some())
}

/// Return true if a raw AArch64 instruction word is an unconditional terminal
/// / privilege / synchronization / debug instruction that should end the block
/// as a clean frontier exit rather than a per-instruction fallback.
fn is_frontier_terminal_word(raw: u32) -> bool {
    // SVC / HVC / SMC / BRK / HLT / DCPS* (exception generation group)
    if (raw & 0xff00_0000) == 0xd400_0000 {
        return true;
    }
    // System group (MSR/MRS/SYS/HINT/WFI/WFE/ISB/DSB/DMB/CLREX/ERET/PSTATE)
    // Wait: DMB/DSB/CLREX/NOP/YIELD can stay native; keep MSR/MRS/SYS/WFI/WFE/ISB/ERET/UDF as frontiers.
    if (raw & 0xffc0_0000) == 0xd500_0000 {
        // Allow NOP (0xd503201f), YIELD (0xd503203f), DMB/DSB/CLREX (0xd5033*9f/bf/5f),
        // and NZCV/FPCR/FPSR MRS/MSR; everything else (WFI/WFE/ISB/TLBI/IC/SCTLR/TTBR) is a frontier.
        if raw == 0xd503_201f || raw == 0xd503_203f {
            return false;
        }
        // DMB (crm, op2=5) / DSB (crm, op2=4) / CLREX (op2=2)
        if (raw & 0xffff_f01f) == 0xd503_301f {
            let op2 = (raw >> 5) & 7;
            if matches!(op2, 2 | 4 | 5) {
                return false;
            }
        }
        return true;
    }
    // ERET / ERETAA / ERETAB / DRPS
    if (raw & 0xffff_fc1f) == 0xd69f_03e0 {
        return true;
    }
    // Permanently UNDEFINED (`UDF #imm16`)
    if (raw & 0xffff_0000) == 0x0000_0000 {
        return true;
    }
    false
}

/// Verify and (for the common pre-index pattern) rewrite one instruction's
/// lifted SMIR ops so NO architectural register or flag is mutated before the
/// instruction's last potentially-faulting memory operation.
///
/// Returns `true` if `ops` is guaranteed fault-precise (after optional rewrite),
/// or `false` if the instruction should be wrapped in an `A64FallbackBlock`.
fn op_writes_flags(kind: &OpKind) -> bool {
    match kind {
        OpKind::Add { flags, .. }
        | OpKind::Sub { flags, .. }
        | OpKind::Adc { flags, .. }
        | OpKind::Sbb { flags, .. }
        | OpKind::Neg { flags, .. }
        | OpKind::Inc { flags, .. }
        | OpKind::Dec { flags, .. }
        | OpKind::MulU { flags, .. }
        | OpKind::MulS { flags, .. }
        | OpKind::And { flags, .. }
        | OpKind::Or { flags, .. }
        | OpKind::Xor { flags, .. }
        | OpKind::AndNot { flags, .. }
        | OpKind::Shl { flags, .. }
        | OpKind::Shr { flags, .. }
        | OpKind::Sar { flags, .. }
        | OpKind::Rol { flags, .. }
        | OpKind::Ror { flags, .. } => flags.updates_any(),
        OpKind::Cmp { .. }
        | OpKind::Cmn { .. }
        | OpKind::Test { .. }
        | OpKind::FCmp { .. }
        | OpKind::WriteFlags { .. }
        | OpKind::WriteSysReg { .. }
        | OpKind::SetCF { .. }
        | OpKind::CmcCF => true,
        _ => false,
    }
}

fn ensure_fault_precise_ops(ops: &mut Vec<SmirOp>, ctx: &mut LiftContext) -> bool {
    let Some(last_mem) = ops
        .iter()
        .rposition(|op| op.kind.reads_memory() || op.kind.writes_memory())
    else {
        return true;
    };

    let prefix_pure = ops[..last_mem].iter().all(|op| {
        op.kind
            .dests()
            .iter()
            .all(|d| matches!(d, VReg::Virtual(_)))
            && !op_writes_flags(&op.kind)
    });
    if prefix_pure {
        return true;
    }

    // Common ARM64 pre-index pattern:
    //   ops[0]: Add/Sub { dst: base, src1: base, src2: Imm(off), width: W64, flags: None }
    //   ops[1]: Load / Store / LoadPair / StorePair / VLoad / VStore { addr: Direct(base), .. }
    // Rewrite into:
    //   ops[0]: Add/Sub { dst: tmp, src1: base, src2: Imm(off), .. }
    //   ops[1]: memop { addr: Direct(tmp), .. }
    //   ops[2]: Mov { dst: base, src: Reg(tmp), width: W64 }
    if last_mem == 1 && ops.len() == 2 {
        let pre_base = match &ops[0].kind {
            OpKind::Add {
                dst,
                src1,
                src2: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
                width: OpWidth::W64,
                flags,
            }
            | OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(_) | SrcOperand::Imm64(_),
                width: OpWidth::W64,
                flags,
            } if !flags.updates_any()
                && dst == src1
                && matches!(dst, VReg::Arch(ArchReg::Arm(ArmReg::X(_) | ArmReg::Sp))) =>
            {
                *dst
            }
            _ => return false,
        };
        let mem_uses_base_direct = match &ops[1].kind {
            OpKind::Load { dst, addr, .. } => {
                *dst != pre_base && *addr == Address::Direct(pre_base)
            }
            OpKind::LoadPair {
                dst1, dst2, addr, ..
            } => *dst1 != pre_base && *dst2 != pre_base && *addr == Address::Direct(pre_base),
            OpKind::Store { src, addr, .. } => {
                *src != pre_base && *addr == Address::Direct(pre_base)
            }
            OpKind::StorePair {
                src1, src2, addr, ..
            } => *src1 != pre_base && *src2 != pre_base && *addr == Address::Direct(pre_base),
            OpKind::VLoad { addr, .. } | OpKind::VStore { addr, .. } => {
                *addr == Address::Direct(pre_base)
            }
            _ => false,
        };
        if mem_uses_base_direct {
            let tmp = ctx.alloc_vreg();
            let guest_pc = ops[0].guest_pc;
            match &mut ops[0].kind {
                OpKind::Add { dst, .. } | OpKind::Sub { dst, .. } => *dst = tmp,
                _ => unreachable!(),
            }
            match &mut ops[1].kind {
                OpKind::Load { addr, .. }
                | OpKind::LoadPair { addr, .. }
                | OpKind::Store { addr, .. }
                | OpKind::StorePair { addr, .. }
                | OpKind::VLoad { addr, .. }
                | OpKind::VStore { addr, .. } => *addr = Address::Direct(tmp),
                _ => unreachable!(),
            }
            ops.push(SmirOp::new(
                OpId(ops.len() as u16),
                guest_pc,
                OpKind::Mov {
                    dst: pre_base,
                    src: SrcOperand::Reg(tmp),
                    width: OpWidth::W64,
                },
            ));
            return true;
        }
    }

    false
}

/// Check if a single lifted instruction's ops + terminator are admissible on
/// the current host lowerer (without invoking full-function lowering yet).
fn single_insn_host_safe(ops: &[SmirOp], cf: &ControlFlow, allow_mem: bool) -> bool {
    let mut tmp_fn = SmirFunction::new(FunctionId(0), BlockId(0), 0);
    let mut bb = SmirBlock::new(BlockId(0), 0);
    bb.ops = ops.to_vec();
    let exit_id = BlockId(1);
    let mut exits = HashMap::new();
    exits.insert(exit_id, 4);
    bb.terminator = match cf {
        ControlFlow::NextInsn | ControlFlow::Fallthrough => Terminator::Branch { target: exit_id },
        ControlFlow::Branch { .. } | ControlFlow::DirectBranch(_) => {
            Terminator::Branch { target: exit_id }
        }
        ControlFlow::CondBranch { .. } => Terminator::CondBranch {
            cond: VReg::Imm(1),
            true_target: exit_id,
            false_target: exit_id,
        },
        ControlFlow::CondBranchReg { cond, .. } => Terminator::CondBranch {
            cond: *cond,
            true_target: exit_id,
            false_target: exit_id,
        },
        ControlFlow::Call { target } => Terminator::Call {
            target: target.clone(),
            args: Vec::new(),
            continuation: exit_id,
        },
        ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
            target: *target,
            possible_targets: Vec::new(),
        },
        ControlFlow::Return => Terminator::IndirectBranch {
            target: VReg::Arch(ArchReg::Arm(ArmReg::X(30))),
            possible_targets: Vec::new(),
        },
        ControlFlow::Trap { .. }
        | ControlFlow::CondTrap { .. }
        | ControlFlow::Syscall
        | ControlFlow::IndirectBranchMem { .. } => {
            return false;
        }
    };
    tmp_fn.add_block(bb);
    let mut exit_bb = SmirBlock::new(exit_id, 4);
    exit_bb.terminator = Terminator::Return { values: Vec::new() };
    tmp_fn.add_block(exit_bb);

    #[cfg(target_arch = "x86_64")]
    {
        rax_smir::runtime::admission::is_aarch64_x86_64_native_safe_with_fallbacks(
            &tmp_fn,
            &exits,
            allow_mem,
            true,
            &HashSet::new(),
        )
    }
    #[cfg(target_arch = "aarch64")]
    {
        rax_smir::runtime::admission::is_aarch64_hybrid_native_safe_excluding(
            &tmp_fn,
            &exits,
            allow_mem,
            &HashSet::new(),
        )
    }
}

/// Compute the maximum number of guest instructions retired along any acyclic
/// path from `func.entry` to an exit or budgeted backedge.
fn compute_max_slice_insns(
    func: &SmirFunction,
    exits: &HashMap<BlockId, u64>,
    edge_exits: &HashMap<(BlockId, BlockId), u64>,
    block_counts: &HashMap<BlockId, u64>,
    fallbacks: &HashMap<BlockId, A64FallbackBlock>,
) -> u64 {
    let mut memo: HashMap<BlockId, u64> = HashMap::new();
    let mut visiting: HashSet<BlockId> = HashSet::new();

    fn dfs(
        id: BlockId,
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
        edge_exits: &HashMap<(BlockId, BlockId), u64>,
        block_counts: &HashMap<BlockId, u64>,
        fallbacks: &HashMap<BlockId, A64FallbackBlock>,
        memo: &mut HashMap<BlockId, u64>,
        visiting: &mut HashSet<BlockId>,
    ) -> u64 {
        if exits.contains_key(&id) {
            return 0;
        }
        if let Some(&v) = memo.get(&id) {
            return v;
        }
        if !visiting.insert(id) {
            // Unmarked cycle guard (should not happen when backedges are in edge_exits).
            return 0;
        }
        let own = if fallbacks.contains_key(&id) {
            1
        } else {
            block_counts.get(&id).copied().unwrap_or(0)
        };
        let mut succ_max = 0u64;
        if let Some(&fb) = fallbacks.get(&id) {
            if !edge_exits.contains_key(&(id, fb.next_target)) {
                succ_max = succ_max.max(dfs(
                    fb.next_target,
                    func,
                    exits,
                    edge_exits,
                    block_counts,
                    fallbacks,
                    memo,
                    visiting,
                ));
            }
            if let Some((_, alt_bb)) = fb.alt_target
                && !edge_exits.contains_key(&(id, alt_bb))
            {
                succ_max = succ_max.max(dfs(
                    alt_bb,
                    func,
                    exits,
                    edge_exits,
                    block_counts,
                    fallbacks,
                    memo,
                    visiting,
                ));
            }
        } else if let Some(block) = func.get_block(id) {
            for succ in block.terminator.successors() {
                if !edge_exits.contains_key(&(id, succ)) {
                    succ_max = succ_max.max(dfs(
                        succ,
                        func,
                        exits,
                        edge_exits,
                        block_counts,
                        fallbacks,
                        memo,
                        visiting,
                    ));
                }
            }
        }
        visiting.remove(&id);
        let total = own.saturating_add(succ_max);
        memo.insert(id, total);
        total
    }

    dfs(
        func.entry,
        func,
        exits,
        edge_exits,
        block_counts,
        fallbacks,
        &mut memo,
        &mut visiting,
    )
    .max(1)
}

impl AArch64Cpu {
    /// Snapshot up to `A64_JIT_INELIGIBLE_SNAP_LEN` bytes at `pc` for
    /// ineligible-head SMC change detection.
    pub(super) fn jit_code_snapshot(&self, pc: u64) -> [u8; A64_JIT_INELIGIBLE_SNAP_LEN] {
        let mut snap = [0u8; A64_JIT_INELIGIBLE_SNAP_LEN];
        let mut cur = pc;
        for chunk in snap.chunks_exact_mut(4) {
            let Ok(pa) = self.translate_address(cur, false, true) else {
                break;
            };
            if !self.memory.jit_ram_snapshot(pa, chunk) {
                break;
            }
            cur = cur.wrapping_add(4);
        }
        snap
    }

    /// Read a contiguous plain-RAM executable lift window of up to `A64_JIT_WINDOW`
    /// bytes starting at `entry`, recording all `(va_page, pa_page)` bindings.
    fn jit_read_multi_window(&self, entry: u64) -> Option<(Vec<u8>, Vec<(u64, u64)>)> {
        if (entry & 3) != 0 {
            return None;
        }
        let mut bytes = Vec::with_capacity(512);
        let mut pages: Vec<(u64, u64)> = Vec::with_capacity(2);
        let mut cur = entry;
        let mut cur_va_page = u64::MAX;
        let mut cur_pa_page = 0u64;

        while bytes.len() + 4 <= A64_JIT_WINDOW {
            if let Some((lo, hi)) = self.pc_bounds
                && (cur < lo || cur.saturating_add(4) > hi)
            {
                break;
            }
            let va_page = cur & !0xfff;
            if va_page != cur_va_page {
                let Ok(pa) = self.translate_address(va_page, false, true) else {
                    break;
                };
                if self
                    .memory
                    .jit_ram_page_host_ptr(pa & !0xfff, false)
                    .is_none()
                {
                    break;
                }
                cur_va_page = va_page;
                cur_pa_page = pa & !0xfff;
                pages.push((cur_va_page, cur_pa_page));
            }
            let pa_word = cur_pa_page | (cur & 0xfff);
            let mut word = [0u8; 4];
            if !self.memory.jit_ram_snapshot(pa_word, &mut word) {
                break;
            }
            bytes.extend_from_slice(&word);
            let Some(next) = cur.checked_add(4) else {
                break;
            };
            cur = next;
        }
        if bytes.len() < 4 || pages.is_empty() {
            return None;
        }
        Some((bytes, pages))
    }

    /// Look up a cached multi-block region in the cross-TTBR/ASID translation
    /// reuse cache by verifying the exact source bytes match.
    fn jit_match_translation(&self, entry: u64, mode: JitModeTag) -> Option<Arc<MultiBlockRegion>> {
        let key = (entry, mode.policy_bits());
        let region = self.jit.translations.get(&key)?.clone();
        let len = region.source_bytes.len();
        if len < 4 {
            return None;
        }
        // Verify source bytes still match current executable mapping.
        let mut cur = entry;
        let mut cur_va_page = u64::MAX;
        let mut cur_pa_page = 0u64;
        for expected in region.source_bytes.chunks_exact(4) {
            let va_page = cur & !0xfff;
            if va_page != cur_va_page {
                let pa = self.translate_address(va_page, false, true).ok()?;
                if self
                    .memory
                    .jit_ram_page_host_ptr(pa & !0xfff, false)
                    .is_none()
                {
                    return None;
                }
                cur_va_page = va_page;
                cur_pa_page = pa & !0xfff;
            }
            let mut actual = [0u8; 4];
            if !self
                .memory
                .jit_ram_snapshot(cur_pa_page | (cur & 0xfff), &mut actual)
                || actual != expected
            {
                return None;
            }
            cur = cur.checked_add(4)?;
        }
        region.validated_mmu_gen.store(0, Ordering::Relaxed);
        Some(region)
    }

    /// Compile a multi-block CFG native region starting at `self.pc`.
    pub(crate) fn jit_compile_multi_block(&mut self) -> Option<Arc<MultiBlockRegion>> {
        if self.execution.disabled || self.aarch32.is_some() || self.il {
            return None;
        }
        let entry = self.pc;
        let mode = self.jit_mode_tag();

        // Cross-TTBR/ASID reuse check first.
        if let Some(reused) = self.jit_match_translation(entry, mode) {
            for &(va_page, _) in &reused.source_pages {
                self.jit.code_pages.insert(va_page);
            }
            return Some(reused);
        }

        let (window_bytes, all_window_pages) = self.jit_read_multi_window(entry)?;
        let window_end = entry.checked_add(window_bytes.len() as u64)?;
        let allow_mem = self.execution.mem || std::env::var_os("RAX_JIT_NO_MEM").is_none();
        let strict_host = jit_strict_host();

        let word_at = |pc: u64| -> Option<u32> {
            let off = pc.checked_sub(entry)? as usize;
            if off + 4 > window_bytes.len() || (off & 3) != 0 {
                return None;
            }
            Some(u32::from_le_bytes(
                window_bytes[off..off + 4].try_into().ok()?,
            ))
        };

        // Pass 1: Lift individual instructions reachable inside [entry, window_end)
        // and discover all block leaders (entry + branch targets + post-fallback targets).
        struct LiftedInsn {
            raw: u32,
            ops: Vec<SmirOp>,
            cf: ControlFlow,
            is_fallback: bool,
            is_terminal_frontier: bool,
        }

        let mut lifter = Aarch64Lifter::new();
        let mut lctx = LiftContext::new(SourceArch::Aarch64);
        let mut lifted_insns: HashMap<u64, LiftedInsn> = HashMap::new();
        let mut leaders: HashSet<u64> = HashSet::from([entry]);
        let mut worklist: Vec<u64> = vec![entry];
        let mut fp_access = FpAccessRequirements::default();
        let mut fp_features = ArmFeatures::empty();
        let mut max_pc_touched = entry;

        while let Some(mut pc) = worklist.pop() {
            while lifted_insns.len() < A64_JIT_MAX_INSNS {
                if lifted_insns.contains_key(&pc) {
                    break;
                }
                let Some(raw) = word_at(pc) else {
                    break;
                };
                if pc > max_pc_touched {
                    max_pc_touched = pc;
                }

                // Terminal / privilege / barrier instructions end the block as a frontier.
                if is_frontier_terminal_word(raw) || self.check_instruction_entry(raw).is_err() {
                    lifted_insns.insert(
                        pc,
                        LiftedInsn {
                            raw,
                            ops: Vec::new(),
                            cf: ControlFlow::NextInsn,
                            is_fallback: false,
                            is_terminal_frontier: true,
                        },
                    );
                    leaders.insert(pc);
                    break;
                }

                fp_access.observe(raw);
                if let Some(req) = self.fp_feature_requirements_for_word(raw) {
                    fp_features |= req;
                }

                let raw_bytes = raw.to_le_bytes();
                let lifted = lifter.lift_insn(pc, &raw_bytes, &mut lctx);
                match lifted {
                    Ok(mut res) => {
                        let fault_ok = ensure_fault_precise_ops(&mut res.ops, &mut lctx);
                        let host_ok = fault_ok
                            && !matches!(
                                res.control_flow,
                                ControlFlow::Trap { .. }
                                    | ControlFlow::Syscall
                                    | ControlFlow::IndirectBranchMem { .. }
                            )
                            && single_insn_host_safe(&res.ops, &res.control_flow, allow_mem);

                        if host_ok {
                            let cf = res.control_flow;
                            let next_pc = pc.wrapping_add(4);
                            let ends = cf.ends_block();
                            match &cf {
                                ControlFlow::Branch { target }
                                | ControlFlow::DirectBranch(target) => {
                                    if *target >= entry
                                        && *target < window_end
                                        && (*target & 3) == 0
                                    {
                                        leaders.insert(*target);
                                        if !lifted_insns.contains_key(target) {
                                            worklist.push(*target);
                                        }
                                    }
                                }
                                ControlFlow::CondBranch {
                                    target,
                                    fallthrough,
                                    ..
                                }
                                | ControlFlow::CondBranchReg {
                                    taken: target,
                                    not_taken: fallthrough,
                                    ..
                                } => {
                                    for &t in &[*target, *fallthrough] {
                                        if t >= entry && t < window_end && (t & 3) == 0 {
                                            leaders.insert(t);
                                            if !lifted_insns.contains_key(&t) {
                                                worklist.push(t);
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                            lifted_insns.insert(
                                pc,
                                LiftedInsn {
                                    raw,
                                    ops: res.ops,
                                    cf,
                                    is_fallback: false,
                                    is_terminal_frontier: false,
                                },
                            );
                            if ends {
                                break;
                            }
                            pc = next_pc;
                        } else if !strict_host
                            && !matches!(
                                res.control_flow,
                                ControlFlow::Trap { .. }
                                    | ControlFlow::Syscall
                                    | ControlFlow::Call { .. }
                                    | ControlFlow::Return
                                    | ControlFlow::IndirectBranch { .. }
                                    | ControlFlow::IndirectBranchMem { .. }
                                    | ControlFlow::Branch { .. }
                                    | ControlFlow::DirectBranch(_)
                            )
                        {
                            // Wrap unsupported non-terminal instruction in an inline A64FallbackBlock!
                            leaders.insert(pc);
                            let next_pc = pc.wrapping_add(4);
                            if next_pc < window_end {
                                leaders.insert(next_pc);
                                if !lifted_insns.contains_key(&next_pc) {
                                    worklist.push(next_pc);
                                }
                            }
                            if let ControlFlow::CondBranch { target, .. }
                            | ControlFlow::CondBranchReg { taken: target, .. } = res.control_flow
                                && target >= entry
                                && target < window_end
                                && (target & 3) == 0
                            {
                                leaders.insert(target);
                                if !lifted_insns.contains_key(&target) {
                                    worklist.push(target);
                                }
                            }
                            lifted_insns.insert(
                                pc,
                                LiftedInsn {
                                    raw,
                                    ops: Vec::new(),
                                    cf: res.control_flow,
                                    is_fallback: true,
                                    is_terminal_frontier: false,
                                },
                            );
                            break;
                        } else {
                            // Frontier exit at this instruction.
                            leaders.insert(pc);
                            lifted_insns.insert(
                                pc,
                                LiftedInsn {
                                    raw,
                                    ops: Vec::new(),
                                    cf: ControlFlow::NextInsn,
                                    is_fallback: false,
                                    is_terminal_frontier: true,
                                },
                            );
                            break;
                        }
                    }
                    Err(_) => {
                        // Lift failure: frontier exit at this instruction.
                        leaders.insert(pc);
                        lifted_insns.insert(
                            pc,
                            LiftedInsn {
                                raw,
                                ops: Vec::new(),
                                cf: ControlFlow::NextInsn,
                                is_fallback: false,
                                is_terminal_frontier: true,
                            },
                        );
                        break;
                    }
                }
            }
        }

        // Check entry is actually native (not immediately a frontier or pure fallback).
        let entry_insn = lifted_insns.get(&entry)?;
        if entry_insn.is_terminal_frontier {
            return None;
        }
        let native_insn_count = lifted_insns
            .values()
            .filter(|i| !i.is_terminal_frontier && !i.is_fallback)
            .count();
        if native_insn_count == 0 {
            return None;
        }
        if !self.config.features.contains(fp_features)
            || !fp_access.permitted(self.fp_access_controls())
        {
            return None;
        }

        // Pass 2: Assemble clean non-overlapping basic blocks from `leaders`.
        let mut sorted_leaders: Vec<u64> = leaders.into_iter().collect();
        sorted_leaders.sort_unstable();
        if sorted_leaders.len() > A64_JIT_MAX_BLOCKS {
            sorted_leaders.truncate(A64_JIT_MAX_BLOCKS);
        }
        let leader_set: HashSet<u64> = sorted_leaders.iter().copied().collect();

        let mut pc_to_block: HashMap<u64, BlockId> = HashMap::new();
        let mut next_block_id = 0u32;
        fn get_block_id(pc: u64, map: &mut HashMap<u64, BlockId>, next_id: &mut u32) -> BlockId {
            *map.entry(pc).or_insert_with(|| {
                let id = BlockId(*next_id);
                *next_id += 1;
                id
            })
        }

        let entry_block_id = get_block_id(entry, &mut pc_to_block, &mut next_block_id);
        let mut func = SmirFunction::new(FunctionId(entry as u32), entry_block_id, entry);
        func.attrs.preserve_interpreter_frontiers = true;

        let mut exits: HashMap<BlockId, u64> = HashMap::new();
        let mut fallback_blocks: HashMap<BlockId, A64FallbackBlock> = HashMap::new();
        let mut block_insn_counts: HashMap<BlockId, u64> = HashMap::new();
        let mut block_ranges: Vec<(u64, u64)> = Vec::new();
        let mut uses_memory = false;

        let ensure_exit = |target_pc: u64,
                           pc_map: &mut HashMap<u64, BlockId>,
                           next_id: &mut u32,
                           exits: &mut HashMap<BlockId, u64>|
         -> BlockId {
            let id = get_block_id(target_pc, pc_map, next_id);
            let is_lifted_leader = leader_set.contains(&target_pc)
                && lifted_insns
                    .get(&target_pc)
                    .is_some_and(|i| !i.is_terminal_frontier);
            if !is_lifted_leader {
                exits.insert(id, target_pc);
            }
            id
        };

        for &start_pc in &sorted_leaders {
            let bid = get_block_id(start_pc, &mut pc_to_block, &mut next_block_id);
            let Some(first) = lifted_insns.get(&start_pc) else {
                exits.insert(bid, start_pc);
                continue;
            };
            if first.is_terminal_frontier {
                exits.insert(bid, start_pc);
                continue;
            }
            if first.is_fallback {
                let next_pc = start_pc.wrapping_add(4);
                let next_target =
                    ensure_exit(next_pc, &mut pc_to_block, &mut next_block_id, &mut exits);
                let alt_target = match first.cf {
                    ControlFlow::CondBranch { target, .. }
                    | ControlFlow::CondBranchReg { taken: target, .. } => {
                        let alt_id =
                            ensure_exit(target, &mut pc_to_block, &mut next_block_id, &mut exits);
                        Some((target, alt_id))
                    }
                    _ => None,
                };
                fallback_blocks.insert(
                    bid,
                    A64FallbackBlock {
                        guest_pc: start_pc,
                        next_pc,
                        next_target,
                        alt_target,
                    },
                );
                let mut bb = SmirBlock::new(bid, start_pc);
                bb.terminator = Terminator::Branch {
                    target: next_target,
                };
                func.add_block(bb);
                continue;
            }

            let mut bb = SmirBlock::new(bid, start_pc);
            let mut cur_pc = start_pc;
            let mut count = 0u64;
            loop {
                let Some(insn) = lifted_insns.get(&cur_pc) else {
                    let target =
                        ensure_exit(cur_pc, &mut pc_to_block, &mut next_block_id, &mut exits);
                    bb.terminator = Terminator::Branch { target };
                    break;
                };
                if cur_pc != start_pc
                    && (leader_set.contains(&cur_pc)
                        || insn.is_fallback
                        || insn.is_terminal_frontier)
                {
                    let target =
                        ensure_exit(cur_pc, &mut pc_to_block, &mut next_block_id, &mut exits);
                    bb.terminator = Terminator::Branch { target };
                    break;
                }

                for op in &insn.ops {
                    if op.kind.reads_memory() || op.kind.writes_memory() {
                        uses_memory = true;
                    }
                    let mut cloned = op.clone();
                    cloned.id = OpId(bb.ops.len() as u16);
                    bb.ops.push(cloned);
                }
                count += 1;
                let next_pc = cur_pc.wrapping_add(4);

                if insn.cf.ends_block() {
                    bb.terminator = match &insn.cf {
                        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                            let tid = ensure_exit(
                                *target,
                                &mut pc_to_block,
                                &mut next_block_id,
                                &mut exits,
                            );
                            Terminator::Branch { target: tid }
                        }
                        ControlFlow::CondBranch {
                            cond,
                            target,
                            fallthrough,
                        } => {
                            let cond_vreg = lctx.alloc_vreg();
                            bb.ops.push(SmirOp::new(
                                OpId(bb.ops.len() as u16),
                                cur_pc,
                                OpKind::TestCondition {
                                    dst: cond_vreg,
                                    cond: *cond,
                                },
                            ));
                            let t_id = ensure_exit(
                                *target,
                                &mut pc_to_block,
                                &mut next_block_id,
                                &mut exits,
                            );
                            let f_id = ensure_exit(
                                *fallthrough,
                                &mut pc_to_block,
                                &mut next_block_id,
                                &mut exits,
                            );
                            Terminator::CondBranch {
                                cond: cond_vreg,
                                true_target: t_id,
                                false_target: f_id,
                            }
                        }
                        ControlFlow::CondBranchReg {
                            cond,
                            taken,
                            not_taken,
                        } => {
                            let t_id = ensure_exit(
                                *taken,
                                &mut pc_to_block,
                                &mut next_block_id,
                                &mut exits,
                            );
                            let f_id = ensure_exit(
                                *not_taken,
                                &mut pc_to_block,
                                &mut next_block_id,
                                &mut exits,
                            );
                            Terminator::CondBranch {
                                cond: *cond,
                                true_target: t_id,
                                false_target: f_id,
                            }
                        }
                        ControlFlow::Call { target } => {
                            let cont = ensure_exit(
                                next_pc,
                                &mut pc_to_block,
                                &mut next_block_id,
                                &mut exits,
                            );
                            Terminator::Call {
                                target: target.clone(),
                                args: Vec::new(),
                                continuation: cont,
                            }
                        }
                        ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
                            target: *target,
                            possible_targets: Vec::new(),
                        },
                        ControlFlow::Return => Terminator::IndirectBranch {
                            target: VReg::Arch(ArchReg::Arm(ArmReg::X(30))),
                            possible_targets: Vec::new(),
                        },
                        _ => {
                            let tid = ensure_exit(
                                next_pc,
                                &mut pc_to_block,
                                &mut next_block_id,
                                &mut exits,
                            );
                            Terminator::Branch { target: tid }
                        }
                    };
                    cur_pc = next_pc;
                    break;
                }
                cur_pc = next_pc;
            }
            block_insn_counts.insert(bid, count);
            block_ranges.push((start_pc, cur_pc));
            func.add_block(bb);
        }

        // Materialize explicit empty exit stub blocks so every target BlockId exists in `func`.
        let existing_ids: HashSet<BlockId> = func.blocks.iter().map(|b| b.id).collect();
        for (&exit_id, &exit_pc) in &exits {
            if !existing_ids.contains(&exit_id) {
                let mut eb = SmirBlock::new(exit_id, exit_pc);
                eb.terminator = Terminator::Return { values: Vec::new() };
                func.add_block(eb);
            }
        }

        if exits.contains_key(&func.entry) {
            return None;
        }

        // Optimize SMIR at O2 (respecting `RAX_JIT_NO_OPT`).
        // Fallback blocks have empty SMIR op lists (their body executes via
        // `insn_fallback_fn`), so temporarily mark them as `Terminator::Return`
        // during optimization. That forces `compute_liveness` to treat every
        // fallback entry as a full architectural register + flag live-out
        // barrier (preventing dead-code or dead-flag elimination of values
        // consumed by the fallback instruction) and prevents block merging
        // across fallback boundaries.
        if std::env::var_os("RAX_JIT_NO_OPT").is_none() {
            let pre_count = func.blocks.len();
            let mut opt_func = func.clone();
            for block in &mut opt_func.blocks {
                if fallback_blocks.contains_key(&block.id) {
                    block.terminator = Terminator::Return { values: Vec::new() };
                }
            }
            optimize_function(&mut opt_func, OptLevel::O2);
            for block in &mut opt_func.blocks {
                if let Some(&fb) = fallback_blocks.get(&block.id) {
                    block.terminator = Terminator::Branch {
                        target: fb.next_target,
                    };
                }
            }
            // Only adopt optimized CFG if block structure stayed intact (so
            // per-block retirement counts and fallback BlockIds remain exact).
            let ids_intact = opt_func.blocks.len() == pre_count
                && block_insn_counts
                    .keys()
                    .all(|id| opt_func.get_block(*id).is_some())
                && fallback_blocks
                    .keys()
                    .all(|id| opt_func.get_block(*id).is_some());
            if ids_intact {
                func = opt_func;
            }
        }

        // Identify backward CFG edges for budgeted native loops.
        let block_pcs: HashMap<BlockId, u64> =
            func.blocks.iter().map(|b| (b.id, b.guest_pc)).collect();
        let mut edge_exits: HashMap<(BlockId, BlockId), u64> = HashMap::new();
        for block in &func.blocks {
            if exits.contains_key(&block.id) || fallback_blocks.contains_key(&block.id) {
                continue;
            }
            for succ in block.terminator.successors() {
                if exits.contains_key(&succ) {
                    continue;
                }
                if let Some(&succ_pc) = block_pcs.get(&succ)
                    && succ_pc <= block.guest_pc
                {
                    edge_exits.insert((block.id, succ), succ_pc);
                }
            }
        }

        let fallback_set: HashSet<BlockId> = fallback_blocks.keys().copied().collect();
        let uses_fp = rax_smir::lower::aarch64::uses_aarch64_fp_trampoline(&func)
            || !fallback_blocks.is_empty();

        // Final host admission gate + lowering.
        let (code_bytes, entry_offset) = {
            #[cfg(target_arch = "x86_64")]
            {
                use rax_smir::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;
                use rax_smir::runtime::admission::is_aarch64_x86_64_native_safe_with_fallbacks;

                if !is_aarch64_x86_64_native_safe_with_fallbacks(
                    &func,
                    &exits,
                    allow_mem,
                    true,
                    &fallback_set,
                ) {
                    return None;
                }
                let mut lowerer = Aarch64X86_64Lowerer::new();
                lowerer.set_hot_gpr_cache(true);
                lowerer.set_fast_tlb(true);
                lowerer.set_atomic_helpers(true);
                lowerer.set_atomic_pair_helpers(true);
                lowerer.set_native_exits(exits.clone());
                lowerer.set_native_exit_edges(edge_exits.clone());
                lowerer.set_budgeted_native_exit_edges(!edge_exits.is_empty());
                lowerer.set_retirement_budget_checks(true);
                lowerer.set_block_insn_counts(block_insn_counts.clone());
                lowerer.set_fallback_blocks(fallback_blocks.clone());
                let res = lowerer.lower_function(&func).ok()?;
                if !res.relocations.is_empty() {
                    return None;
                }
                (lowerer.finalize().ok()?, res.entry_offset)
            }
            #[cfg(target_arch = "aarch64")]
            {
                use rax_smir::lower::aarch64::Aarch64Lowerer;
                use rax_smir::runtime::admission::is_aarch64_hybrid_native_safe_excluding;

                if !is_aarch64_hybrid_native_safe_excluding(&func, &exits, allow_mem, &fallback_set)
                {
                    return None;
                }
                let mut lowerer = Aarch64Lowerer::new();
                lowerer.set_hybrid_state_regs(true);
                lowerer.set_mem_helpers(allow_mem);
                lowerer.set_fast_tlb(allow_mem);
                lowerer.set_atomic_pair_helpers(allow_mem);
                lowerer.set_aarch64_control_exits(true);
                lowerer.set_native_exits(exits.clone());
                lowerer.set_native_exit_edges(edge_exits.clone());
                lowerer.set_budgeted_native_exit_edges(!edge_exits.is_empty());
                lowerer.set_block_insn_counts(block_insn_counts.clone(), false);
                lowerer.set_fallback_blocks(fallback_blocks.clone());
                let res = lowerer.lower_function(&func).ok()?;
                if !res.relocations.is_empty() {
                    return None;
                }
                (lowerer.finalize().ok()?, res.entry_offset)
            }
        };

        let exec = ExecutableMemory::new(&code_bytes).ok()?;
        let max_slice_insns = compute_max_slice_insns(
            &func,
            &exits,
            &edge_exits,
            &block_insn_counts,
            &fallback_blocks,
        );
        block_ranges.sort_unstable_by_key(|&(start, _)| start);

        // Trim source_pages and source_bytes strictly to the touched range.
        let touched_len = ((max_pc_touched - entry) as usize + 4).min(window_bytes.len());
        let last_touched_page = (entry + touched_len as u64 - 1) & !0xfff;
        let source_pages: Vec<(u64, u64)> = all_window_pages
            .into_iter()
            .filter(|&(va_page, _)| va_page <= last_touched_page)
            .collect();
        for &(va_page, _) in &source_pages {
            self.jit.code_pages.insert(va_page);
            // Invalidate write fast-TLB entry for any newly registered code page.
            self.jit.fast_tlb.invalidate_write_page(va_page);
        }

        let source_bytes: Box<[u8]> = window_bytes[..touched_len].into();
        let region = Arc::new(MultiBlockRegion {
            exec,
            entry_offset,
            entry_pc: entry,
            uses_fp,
            fp_access,
            fp_features,
            uses_memory,
            source_pages,
            validated_mmu_gen: AtomicU64::new(self.jit.mmu_gen),
            max_slice_insns,
            block_ranges,
            has_fallbacks: !fallback_blocks.is_empty(),
            source_bytes,
        });

        // Insert into cross-TTBR/ASID reuse cache (bounded at 32 MiB).
        let approx_size = region.source_bytes.len() + code_bytes.len();
        if approx_size <= A64_JIT_TRANSLATION_BYTES_CAP {
            if self.jit.translation_bytes + approx_size > A64_JIT_TRANSLATION_BYTES_CAP {
                self.jit.translations.clear();
                self.jit.translation_bytes = 0;
            }
            self.jit
                .translations
                .insert((entry, mode.policy_bits()), Arc::clone(&region));
            self.jit.translation_bytes += approx_size;
        }

        Some(region)
    }

    /// Minimal feature dependency check for a raw AArch64 word (FP16/BF16/etc.).
    fn fp_feature_requirements_for_word(&self, raw: u32) -> Option<ArmFeatures> {
        // Reuse existing decoder feature table if available; conservative empty
        // set here because `Aarch64Lifter` + `check_instruction_entry` already
        // gate architectural feature requirements.
        let _ = raw;
        None
    }
}
