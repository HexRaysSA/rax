//! Multi-block CFG JIT compiler, 1024-entry direct-mapped fast TLB, lazy
//! FP/Vector marshaling, 128-hop region chaining, and `RAX_JIT_VERIFY=1`
//! lockstep differential verification for RISC-V user-mode execution.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use super::{
    JitContext, admit_lifted_instruction, decoded_native_boundary, extensions_for_isa,
    jit_atomic_rmw, jit_cbo_zero, jit_clear_exclusive, jit_compare_and_swap,
    jit_compare_and_swap_pair, jit_int_crypto, jit_load, jit_load_exclusive, jit_scalar_fp,
    jit_store, jit_store_exclusive, jit_vector, rewrite_cbo_zero_for_jit,
};
use crate::cpu::RiscVCpu;
use crate::memory::Access;
use rax_model_riscv::vector::VLENB;
use rax_model_riscv::{Insn, Memory, Op, RiscVConfig, RiscVExit, Trap, Xlen, decode_at};
use rax_smir::abi::riscv::registers::RiscVGuestRegs;
use rax_smir::abi::riscv::{RV_FAST_TLB_MASK, RV_FAST_TLB_SIZE, RvFastTlbEntry};
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{ArchReg, BlockId, FunctionId, OpId, RiscVReg, SourceArch, VReg};
use rax_smir::ir::{CallingConv, SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::riscv::RiscVLifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir::lower::SmirLowerer;
#[cfg(target_arch = "aarch64")]
use rax_smir::lower::cross::riscv::aarch64::RiscVAarch64Lowerer;
#[cfg(target_arch = "x86_64")]
use rax_smir::lower::cross::riscv::x86_64::RiscVX86_64Lowerer;
use rax_smir::optimize::{OptLevel, optimize_function};
use rax_smir::runtime::executable_memory::ExecutableMemory;

/// Maximum lift window in bytes (one 4 KiB page of RISC-V instructions).
const RV_JIT_WINDOW: usize = 4096;
/// Maximum basic blocks per compiled multi-block region.
const RV_JIT_MAX_BLOCKS: usize = 64;
/// Maximum guest instructions lifted per compiled multi-block region.
const RV_JIT_MAX_INSNS: usize = 256;
/// Maximum compiled multi-block regions cached per hart before flush.
const RV_JIT_MULTI_CACHE_CAP: usize = 2048;
/// Maximum memoized ineligible heads before flush.
const RV_JIT_INELIGIBLE_CAP: usize = 4096;
/// Maximum consecutive cached regions chained inside one marshalled burst.
const RV_JIT_MAX_CHAIN_HOPS: u32 = 128;
/// Maximum internal loop-backedge iterations per region call.
const RV_JIT_MAX_LOOP_BUDGET: u64 = 4096;
/// Default backward-branch hotness promotion threshold.
const RV_JIT_HOT_THRESHOLD: u32 = 32;
/// Promotion threshold for non-sequential forward jump/call targets.
const RV_JIT_FORWARD_HOT_THRESHOLD: u32 = 16;

/// Process-global kill switch `RAX_NO_JIT` (cached once).
pub(super) fn rv_jit_globally_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_none())
}

fn rv_jit_verify_enabled() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
}

fn rv_hot_threshold() -> u32 {
    static THRESHOLD: OnceLock<u32> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        std::env::var("RAX_RV_JIT_HOT_THRESHOLD")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v != 0)
            .unwrap_or(RV_JIT_HOT_THRESHOLD)
    })
}

/// Direct-mapped 1024-entry read and write fast TLBs for RISC-V JIT memory ops.
pub(super) struct RvFastTlb {
    read: Box<[RvFastTlbEntry; RV_FAST_TLB_SIZE]>,
    write: Box<[RvFastTlbEntry; RV_FAST_TLB_SIZE]>,
}

impl Default for RvFastTlb {
    fn default() -> Self {
        Self {
            read: vec![RvFastTlbEntry::INVALID; RV_FAST_TLB_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("fast TLB size matches constant"),
            write: vec![RvFastTlbEntry::INVALID; RV_FAST_TLB_SIZE]
                .into_boxed_slice()
                .try_into()
                .expect("fast TLB size matches constant"),
        }
    }
}

impl RvFastTlb {
    #[inline]
    pub(super) fn read_ptr(&self) -> u64 {
        self.read.as_ptr() as u64
    }

    #[inline]
    pub(super) fn write_ptr(&self) -> u64 {
        self.write.as_ptr() as u64
    }

    #[inline]
    pub(super) fn invalidate_all(&mut self) {
        self.read.fill(RvFastTlbEntry::INVALID);
        self.write.fill(RvFastTlbEntry::INVALID);
    }

    #[inline]
    pub(super) fn invalidate_write_page(&mut self, va: u64) {
        let idx = ((va >> 12) & RV_FAST_TLB_MASK) as usize;
        if self.write[idx].vpage_tag == (va & !0xfff) {
            self.write[idx] = RvFastTlbEntry::INVALID;
        }
    }

    #[inline]
    pub(super) fn insert_read(&mut self, va_page: u64, host_page: *mut u8) {
        debug_assert_eq!(va_page & 0xfff, 0);
        let idx = ((va_page >> 12) & RV_FAST_TLB_MASK) as usize;
        self.read[idx] = RvFastTlbEntry {
            vpage_tag: va_page,
            host_addend: (host_page as u64).wrapping_sub(va_page),
        };
    }

    #[inline]
    pub(super) fn insert_write(&mut self, va_page: u64, host_page: *mut u8) {
        debug_assert_eq!(va_page & 0xfff, 0);
        let idx = ((va_page >> 12) & RV_FAST_TLB_MASK) as usize;
        self.write[idx] = RvFastTlbEntry {
            vpage_tag: va_page,
            host_addend: (host_page as u64).wrapping_sub(va_page),
        };
    }
}

/// Compiled multi-block RISC-V native region.
pub(super) struct RvMultiRegion {
    pub(super) exec: ExecutableMemory,
    pub(super) entry_offset: usize,
    pub(super) entry_pc: u64,
    pub(super) uses_fp: bool,
    pub(super) uses_vector: bool,
    pub(super) source_bytes: Box<[u8]>,
    pub(super) validated_mmu_gen: AtomicU64,
    pub(super) max_slice_insns: u64,
    /// Sorted `(insn_pc, prefix_insns_in_block)` for exact mid-block fault
    /// retirement accounting across mixed 16-bit and 32-bit parcels.
    pub(super) insn_prefixes: Box<[(u64, u32)]>,
}

impl RvMultiRegion {
    #[inline]
    pub(super) fn block_prefix_insns(&self, fault_pc: u64) -> u64 {
        match self
            .insn_prefixes
            .binary_search_by_key(&fault_pc, |&(pc, _)| pc)
        {
            Ok(idx) => u64::from(self.insn_prefixes[idx].1),
            Err(_) => 0,
        }
    }
}

/// Multi-block CFG JIT runtime state owned by [`super::RiscVJitCache`].
pub(super) struct RvCfgJitState {
    pub(super) multi_cache: HashMap<u64, Arc<RvMultiRegion>>,
    pub(super) multi_hot: HashMap<u64, u32>,
    pub(super) ineligible: HashMap<u64, [u8; 32]>,
    pub(super) code_pages: HashSet<u64>,
    pub(super) smc_dirty: bool,
    pub(super) mmu_gen: u64,
    pub(super) fast_tlb: RvFastTlb,
    pub(super) guest_regs_pool: Option<Box<RiscVGuestRegs>>,
    pub(super) verify_undo: Option<Vec<(u64, u8, [u8; 64])>>,
}

impl Default for RvCfgJitState {
    fn default() -> Self {
        Self {
            multi_cache: HashMap::new(),
            multi_hot: HashMap::new(),
            ineligible: HashMap::new(),
            code_pages: HashSet::new(),
            smc_dirty: false,
            mmu_gen: 1,
            fast_tlb: RvFastTlb::default(),
            guest_regs_pool: None,
            verify_undo: None,
        }
    }
}

impl RvCfgJitState {
    pub(super) fn clear_cache(&mut self) {
        self.multi_cache.clear();
        self.multi_hot.clear();
        self.ineligible.clear();
        self.code_pages.clear();
        self.smc_dirty = false;
        self.fast_tlb.invalidate_all();
        self.mmu_gen = self.mmu_gen.wrapping_add(1).max(1);
    }
}

/// Return true if `insn` should terminate a multi-block basic block BEFORE
/// executing `insn`, handing control cleanly back to the direct interpreter.
fn is_cfg_frontier_insn(cfg: RiscVConfig, insn: &Insn) -> bool {
    if !decoded_native_boundary(cfg, insn) {
        return true;
    }
    matches!(
        insn.op,
        Op::Ecall
            | Op::Ebreak
            | Op::Mret
            | Op::Sret
            | Op::Wfi
            | Op::WrsNto
            | Op::WrsSto
            | Op::FenceI
            | Op::CboInval
            | Op::CboClean
            | Op::CboFlush
            | Op::SfenceVma
            | Op::SinvalVma
            | Op::HfenceGvma
            | Op::HinvalGvma
            | Op::SfenceWInval
            | Op::SfenceInvalIr
            | Op::HfenceVvma
            | Op::HinvalVvma
            | Op::CmJt
            | Op::CmJalt
    )
}

fn block_has_trapping_op(ops: &[SmirOp]) -> bool {
    ops.iter().any(|op| {
        matches!(
            op.kind,
            OpKind::Load { .. }
                | OpKind::Store { .. }
                | OpKind::AtomicRmw { .. }
                | OpKind::Cas { .. }
                | OpKind::CasPair { .. }
                | OpKind::LoadExclusive { .. }
                | OpKind::StoreExclusive { .. }
                | OpKind::RvFp { .. }
                | OpKind::RvVector { .. }
        )
    })
}

fn terminator_vreg_uses(term: &Terminator) -> Vec<VReg> {
    let mut uses = Vec::new();
    match term {
        Terminator::CondBranch { cond, .. } => uses.push(*cond),
        Terminator::Switch { index, .. } => uses.push(*index),
        Terminator::IndirectBranch { target, .. } => uses.push(*target),
        Terminator::IndirectBranchMem { addr, .. } => uses.extend(addr.regs()),
        Terminator::Return { values } => uses.extend(values.iter().copied()),
        Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
            uses.extend(target.regs());
            uses.extend(args.iter().copied());
        }
        _ => {}
    }
    uses
}

fn vreg_uses_fp(v: VReg) -> bool {
    matches!(
        v,
        VReg::Arch(ArchReg::RiscV(
            RiscVReg::F(_) | RiscVReg::Csr(0x001..=0x003)
        ))
    )
}

fn vreg_uses_vector(v: VReg) -> bool {
    matches!(
        v,
        VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(
            0x008 | 0x009 | 0x00a | 0x00f | 0xc20 | 0xc21
        )))
    )
}

fn analyze_fp_and_vector_usage(func: &SmirFunction) -> (bool, bool) {
    let mut uses_fp = false;
    let mut uses_vec = false;
    for block in &func.blocks {
        for op in &block.ops {
            match &op.kind {
                OpKind::RvFp { .. } => uses_fp = true,
                OpKind::RvVector { .. } => {
                    uses_fp = true;
                    uses_vec = true;
                }
                _ => {}
            }
            for reg in op.kind.dests().into_iter().chain(op.kind.source_vregs()) {
                if vreg_uses_fp(reg) {
                    uses_fp = true;
                }
                if vreg_uses_vector(reg) {
                    uses_vec = true;
                }
            }
        }
    }
    (uses_fp, uses_vec)
}

/// Detect DFS backedges reachable from `entry` and compute the worst-case
/// acyclic instruction count `max_slice_insns` across the backedge-removed DAG.
fn compute_backedges_and_max_slice(
    func: &SmirFunction,
    block_insn_counts: &HashMap<BlockId, u64>,
) -> (HashMap<(BlockId, BlockId), u64>, u64) {
    let block_map: HashMap<BlockId, &SmirBlock> = func.blocks.iter().map(|b| (b.id, b)).collect();
    let mut state: HashMap<BlockId, u8> = HashMap::with_capacity(func.blocks.len());
    let mut backedges: HashMap<(BlockId, BlockId), u64> = HashMap::new();
    let mut postorder: Vec<BlockId> = Vec::with_capacity(func.blocks.len());

    fn dfs(
        u: BlockId,
        block_map: &HashMap<BlockId, &SmirBlock>,
        state: &mut HashMap<BlockId, u8>,
        backedges: &mut HashMap<(BlockId, BlockId), u64>,
        postorder: &mut Vec<BlockId>,
    ) {
        state.insert(u, 1); // Visiting
        if let Some(block) = block_map.get(&u) {
            for v in block.terminator.successors() {
                let Some(target_block) = block_map.get(&v) else {
                    continue;
                };
                match state.get(&v).copied().unwrap_or(0) {
                    0 => dfs(v, block_map, state, backedges, postorder),
                    1 => {
                        backedges.insert((u, v), target_block.guest_pc);
                    }
                    _ => {}
                }
            }
        }
        state.insert(u, 2); // Visited
        postorder.push(u);
    }

    dfs(
        func.entry,
        &block_map,
        &mut state,
        &mut backedges,
        &mut postorder,
    );

    // `postorder` is reverse topological order of the backedge-removed DAG:
    // computing longest paths in `postorder` visits all DAG successors of `u`
    // before `u`.
    let mut longest: HashMap<BlockId, u64> = HashMap::with_capacity(postorder.len());
    let mut max_slice = 1u64;
    for &u in &postorder {
        let own = block_insn_counts.get(&u).copied().unwrap_or(0);
        let mut best_succ = 0u64;
        if let Some(block) = block_map.get(&u) {
            for v in block.terminator.successors() {
                if backedges.contains_key(&(u, v)) {
                    continue;
                }
                if let Some(&sub) = longest.get(&v) {
                    best_succ = best_succ.max(sub);
                }
            }
        }
        let total = own.saturating_add(best_succ).max(1);
        longest.insert(u, total);
        max_slice = max_slice.max(total);
    }
    (backedges, max_slice)
}

#[derive(Clone, PartialEq, Eq)]
struct RvVerifySnapshot {
    x: [u64; 32],
    f: [u64; 32],
    pc: u64,
    fcsr: u32,
    vl: u64,
    vtype: u64,
    vstart: u64,
    vxrm: u64,
    vxsat: u64,
    jvt: u64,
    v: [u8; 32 * VLENB as usize],
}

impl RvVerifySnapshot {
    fn capture(cpu: &RiscVCpu) -> Self {
        Self {
            x: cpu.x,
            f: cpu.f,
            pc: cpu.pc,
            fcsr: cpu.fcsr,
            vl: cpu.vl,
            vtype: cpu.vtype,
            vstart: cpu.vstart,
            vxrm: cpu.vxrm,
            vxsat: cpu.vxsat,
            jvt: cpu.jvt,
            v: cpu.v,
        }
    }

    fn restore(&self, cpu: &mut RiscVCpu) {
        cpu.x = self.x;
        cpu.f = self.f;
        cpu.pc = self.pc;
        cpu.fcsr = self.fcsr;
        cpu.vl = self.vl;
        cpu.vtype = self.vtype;
        cpu.vstart = self.vstart;
        cpu.vxrm = self.vxrm;
        cpu.vxsat = self.vxsat;
        cpu.jvt = self.jvt;
        cpu.v = self.v;
    }
}

impl RiscVCpu {
    /// Return true unless `RAX_NO_JIT` is set in the environment.
    pub fn jit_cfg_globally_enabled() -> bool {
        rv_jit_globally_enabled()
    }

    /// Flush inline fast-TLB entries and bump `mmu_gen` across user-mode slice
    /// boundaries so `mmap`/`munmap`/`mprotect`/COW and out-of-band code writes
    /// are observed immediately while keeping compiled regions cached.
    pub fn invalidate_jit_fast_tlb(&mut self) {
        self.jit.cfg.fast_tlb.invalidate_all();
        self.jit.cfg.mmu_gen = self.jit.cfg.mmu_gen.wrapping_add(1).max(1);
    }

    #[cold]
    fn new_pooled_guest_regs() -> Box<RiscVGuestRegs> {
        let mut gr = Box::new(RiscVGuestRegs::default());
        gr.load_fn = jit_load as *const () as usize as u64;
        gr.store_fn = jit_store as *const () as usize as u64;
        gr.atomic_rmw_fn = jit_atomic_rmw as *const () as usize as u64;
        gr.cas_fn = jit_compare_and_swap as *const () as usize as u64;
        gr.cas_pair_fn = jit_compare_and_swap_pair as *const () as usize as u64;
        gr.load_exclusive_fn = jit_load_exclusive as *const () as usize as u64;
        gr.store_exclusive_fn = jit_store_exclusive as *const () as usize as u64;
        gr.clear_exclusive_fn = jit_clear_exclusive as *const () as usize as u64;
        gr.int_crypto_fn = jit_int_crypto as *const () as usize as u64;
        gr.fp_fn = jit_scalar_fp as *const () as usize as u64;
        gr.vector_fn = jit_vector as *const () as usize as u64;
        gr.cbo_zero_fn = jit_cbo_zero as *const () as usize as u64;
        gr
    }

    fn drain_cfg_smc(&mut self) {
        if self.jit.cfg.smc_dirty {
            self.jit.cfg.clear_cache();
        }
    }

    fn cfg_code_snapshot(&self, pc: u64) -> [u8; 32] {
        let mut snap = [0u8; 32];
        let mut off = 0usize;
        while off + 2 <= 32 {
            let Ok(half) = self.mem.fetch_u16(pc.wrapping_add(off as u64)) else {
                break;
            };
            snap[off..off + 2].copy_from_slice(&half.to_le_bytes());
            off += 2;
        }
        snap
    }

    /// Read a contiguous plain-RAM executable window of up to `RV_JIT_WINDOW`
    /// bytes starting at `entry`.
    fn read_cfg_window(&self, entry: u64) -> Option<(Vec<u8>, Vec<u64>)> {
        if entry & 1 != 0 {
            return None;
        }
        let mut bytes = Vec::with_capacity(512);
        let mut pages = Vec::with_capacity(2);
        let mut cur = entry;
        let mut cur_page = u64::MAX;
        let mut cur_host: *const u8 = std::ptr::null();

        while bytes.len() + 2 <= RV_JIT_WINDOW {
            let va_page = cur & !0xfff;
            if va_page != cur_page {
                let Some(host_ptr) = self.mem.jit_ram_page_host_ptr(va_page, false) else {
                    break;
                };
                // Verify execute permission on the first parcel in this page.
                if self.mem.fetch_u16(cur).is_err() {
                    break;
                }
                cur_page = va_page;
                cur_host = host_ptr as *const u8;
                pages.push(va_page);
            }
            let page_off = (cur & 0xfff) as usize;
            let chunk = (4096 - page_off).min(RV_JIT_WINDOW - bytes.len());
            // SAFETY: `jit_ram_page_host_ptr` guarantees a valid 4 KiB host RAM
            // slice and `page_off + chunk <= 4096`.
            let slice = unsafe { std::slice::from_raw_parts(cur_host.add(page_off), chunk) };
            bytes.extend_from_slice(slice);
            let Some(next) = cur.checked_add(chunk as u64) else {
                break;
            };
            cur = next;
        }
        if bytes.len() < 2 || pages.is_empty() {
            return None;
        }
        Some((bytes, pages))
    }

    fn validate_cfg_region(&self, region: &RvMultiRegion) -> bool {
        let cur_gen = self.jit.cfg.mmu_gen;
        if cur_gen != 0 && region.validated_mmu_gen.load(Ordering::Relaxed) == cur_gen {
            return true;
        }
        let mut offset = 0usize;
        let total = region.source_bytes.len();
        while offset < total {
            let cur = region.entry_pc.wrapping_add(offset as u64);
            let va_page = cur & !0xfff;
            let page_off = (cur & 0xfff) as usize;
            let chunk_len = (4096 - page_off).min(total - offset);
            let Some(host_ptr) = self.mem.jit_ram_page_host_ptr(va_page, false) else {
                return false;
            };
            if self.mem.fetch_u16(cur).is_err() {
                return false;
            }
            // SAFETY: `jit_ram_page_host_ptr` guarantees a valid 4 KiB host slice.
            let live = unsafe { std::slice::from_raw_parts(host_ptr.add(page_off), chunk_len) };
            if live != &region.source_bytes[offset..offset + chunk_len] {
                return false;
            }
            offset += chunk_len;
        }
        if cur_gen != 0 {
            region.validated_mmu_gen.store(cur_gen, Ordering::Relaxed);
        }
        true
    }

    fn lookup_cfg_region(&mut self, pc: u64) -> Option<Arc<RvMultiRegion>> {
        let region = self.jit.cfg.multi_cache.get(&pc)?.clone();
        if !self.validate_cfg_region(&region) {
            self.jit.cfg.multi_cache.remove(&pc);
            return None;
        }
        Some(region)
    }

    fn sample_cfg_target(&mut self, pc_before: u64) {
        if !rv_jit_globally_enabled() {
            return;
        }
        let head = self.pc;
        let threshold = if head <= pc_before {
            rv_hot_threshold()
        } else if head > pc_before.saturating_add(4) {
            RV_JIT_FORWARD_HOT_THRESHOLD
        } else {
            return;
        };
        if self.jit.cfg.multi_cache.contains_key(&head) {
            return;
        }
        if let Some(&snap) = self.jit.cfg.ineligible.get(&head)
            && self.cfg_code_snapshot(head) == snap
        {
            return;
        }
        let count = {
            if self.jit.cfg.multi_hot.len() >= RV_JIT_INELIGIBLE_CAP
                && !self.jit.cfg.multi_hot.contains_key(&head)
            {
                self.jit.cfg.multi_hot.clear();
            }
            let c = self.jit.cfg.multi_hot.entry(head).or_insert(0);
            *c = c.saturating_add(1);
            *c
        };
        if count < threshold {
            return;
        }
        self.jit.cfg.multi_hot.remove(&head);
        self.promote_cfg_head(head);
    }

    fn promote_cfg_head(&mut self, head: u64) -> Option<Arc<RvMultiRegion>> {
        if let Some(region) = self.compile_cfg_region(head) {
            if self.jit.cfg.multi_cache.len() >= RV_JIT_MULTI_CACHE_CAP {
                self.jit.cfg.multi_cache.clear();
            }
            self.jit.cfg.multi_cache.insert(head, Arc::clone(&region));
            self.jit.cfg.ineligible.remove(&head);
            Some(region)
        } else {
            if self.jit.cfg.ineligible.len() >= RV_JIT_INELIGIBLE_CAP {
                self.jit.cfg.ineligible.clear();
            }
            let snap = self.cfg_code_snapshot(head);
            self.jit.cfg.ineligible.insert(head, snap);
            None
        }
    }

    /// Lift, optimize, and lower a multi-block CFG native region starting at `entry`.
    fn compile_cfg_region(&mut self, entry: u64) -> Option<Arc<RvMultiRegion>> {
        let (window_bytes, all_pages) = self.read_cfg_window(entry)?;
        let window_end = entry.checked_add(window_bytes.len() as u64)?;
        let extensions = extensions_for_isa(&self.cfg.isa);
        let source_arch = match self.cfg.xlen {
            Xlen::Rv32 => SourceArch::RiscV32,
            Xlen::Rv64 => SourceArch::RiscV64,
        };
        let address_mask = self.xmask();

        let in_window = |addr: u64, len: u64| -> bool {
            addr >= entry
                && (addr & 1) == 0
                && addr.checked_add(len).is_some_and(|e| e <= window_end)
        };

        // Pass 1: Discover reachable basic-block heads inside `[entry, window_end)`.
        let mut heads: BTreeSet<u64> = BTreeSet::new();
        let mut worklist: Vec<u64> = vec![entry];
        let mut scanned: HashSet<u64> = HashSet::new();
        heads.insert(entry);

        let mut lifter = match self.cfg.xlen {
            Xlen::Rv32 => RiscVLifter::new_rv32(extensions),
            Xlen::Rv64 => RiscVLifter::new_rv64(extensions),
        };
        let mut disc_ctx = LiftContext::new(source_arch);

        while let Some(head) = worklist.pop() {
            if !scanned.insert(head) {
                continue;
            }
            let mut pc = head;
            let mut steps = 0usize;
            while steps < 64 && in_window(pc, 2) {
                let Ok(insn) = decode_at(self.mem.as_ref(), pc, self.cfg.xlen, &self.cfg.isa)
                else {
                    break;
                };
                let len = u64::from(insn.len);
                if !in_window(pc, len) || is_cfg_frontier_insn(self.cfg, &insn) {
                    break;
                }
                let raw = insn.raw.to_le_bytes();
                let Ok(mut lifted) =
                    lifter.lift_insn(pc, &raw[..usize::from(insn.len)], &mut disc_ctx)
                else {
                    break;
                };
                rewrite_cbo_zero_for_jit(self.cfg, pc, &insn, &mut lifted, &mut disc_ctx);
                if !admit_lifted_instruction(&insn, &lifted) {
                    break;
                }
                steps += 1;
                match lifted.control_flow {
                    ControlFlow::Fallthrough | ControlFlow::NextInsn => {
                        pc = pc.wrapping_add(len) & address_mask;
                        if heads.contains(&pc) {
                            break;
                        }
                    }
                    ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                        let t = target & address_mask;
                        if heads.len() < RV_JIT_MAX_BLOCKS && in_window(t, 2) && heads.insert(t) {
                            worklist.push(t);
                        }
                        break;
                    }
                    ControlFlow::CondBranchReg {
                        taken, not_taken, ..
                    } => {
                        for raw_t in [taken, not_taken] {
                            let t = raw_t & address_mask;
                            if heads.len() < RV_JIT_MAX_BLOCKS && in_window(t, 2) && heads.insert(t)
                            {
                                worklist.push(t);
                            }
                        }
                        break;
                    }
                    ControlFlow::IndirectBranch { .. } => break,
                    _ => break,
                }
            }
        }

        // Assign stable BlockIds (`BlockId(0)` = `entry`).
        let mut head_to_block: BTreeMap<u64, BlockId> = BTreeMap::new();
        head_to_block.insert(entry, BlockId(0));
        let mut next_id = 1u32;
        for &h in &heads {
            if h != entry {
                head_to_block.insert(h, BlockId(next_id));
                next_id += 1;
            }
        }

        // Pass 2: Build disjoint `SmirBlock`s, exit stub blocks, and exact
        // instruction-prefix tables.
        let mut context = LiftContext::new(source_arch);
        let mut blocks: Vec<SmirBlock> = Vec::with_capacity(head_to_block.len() + 8);
        let mut return_pcs: HashMap<BlockId, u64> = HashMap::new();
        let mut block_insn_counts: HashMap<BlockId, u64> = HashMap::new();
        let mut insn_prefixes: Vec<(u64, u32)> = Vec::new();
        let mut exit_stubs: HashMap<u64, BlockId> = HashMap::new();
        let mut total_insns = 0usize;
        let mut max_end_pc = entry;

        let heads_vec: Vec<u64> = head_to_block.keys().copied().collect();
        for (h_idx, &head) in heads_vec.iter().enumerate() {
            let block_id = head_to_block[&head];
            let next_head_bound = heads_vec.get(h_idx + 1).copied().unwrap_or(window_end);

            let mut ops: Vec<SmirOp> = Vec::new();
            let mut pc = head;
            let mut block_insns = 0u32;
            let mut terminator: Option<Terminator> = None;

            while total_insns < RV_JIT_MAX_INSNS && pc < next_head_bound && in_window(pc, 2) {
                let Ok(insn) = decode_at(self.mem.as_ref(), pc, self.cfg.xlen, &self.cfg.isa)
                else {
                    break;
                };
                let len = u64::from(insn.len);
                if pc.saturating_add(len) > next_head_bound || !in_window(pc, len) {
                    break;
                }
                if is_cfg_frontier_insn(self.cfg, &insn) {
                    break;
                }
                let raw = insn.raw.to_le_bytes();
                let Ok(mut lifted) =
                    lifter.lift_insn(pc, &raw[..usize::from(insn.len)], &mut context)
                else {
                    break;
                };
                rewrite_cbo_zero_for_jit(self.cfg, pc, &insn, &mut lifted, &mut context);
                if !admit_lifted_instruction(&insn, &lifted) {
                    break;
                }

                insn_prefixes.push((pc, block_insns));
                block_insns += 1;
                total_insns += 1;
                max_end_pc = max_end_pc.max(pc + len);
                let next_pc = pc.wrapping_add(len) & address_mask;
                ops.extend(lifted.ops);

                match lifted.control_flow {
                    ControlFlow::Fallthrough | ControlFlow::NextInsn => {
                        pc = next_pc;
                        if pc == next_head_bound {
                            if let Some(&target_bid) = head_to_block.get(&pc) {
                                terminator = Some(Terminator::Branch { target: target_bid });
                            } else {
                                return_pcs.insert(block_id, pc);
                                terminator = Some(Terminator::Return { values: Vec::new() });
                            }
                            break;
                        }
                    }
                    ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                        let t = target & address_mask;
                        if let Some(&target_bid) = head_to_block.get(&t) {
                            terminator = Some(Terminator::Branch { target: target_bid });
                        } else {
                            return_pcs.insert(block_id, t);
                            terminator = Some(Terminator::Return { values: Vec::new() });
                        }
                        break;
                    }
                    ControlFlow::CondBranchReg {
                        cond,
                        taken,
                        not_taken,
                    } => {
                        let mut resolve_edge = |raw_t: u64| -> BlockId {
                            let t = raw_t & address_mask;
                            if let Some(&bid) = head_to_block.get(&t) {
                                bid
                            } else if let Some(&stub_id) = exit_stubs.get(&t) {
                                stub_id
                            } else {
                                let stub_id = BlockId(next_id);
                                next_id += 1;
                                exit_stubs.insert(t, stub_id);
                                return_pcs.insert(stub_id, t);
                                block_insn_counts.insert(stub_id, 0);
                                blocks.push(SmirBlock {
                                    id: stub_id,
                                    guest_pc: t,
                                    phis: Vec::new(),
                                    ops: Vec::new(),
                                    terminator: Terminator::Return { values: Vec::new() },
                                    exec_count: 0,
                                });
                                stub_id
                            }
                        };
                        let true_target = resolve_edge(taken);
                        let false_target = resolve_edge(not_taken);
                        terminator = Some(Terminator::CondBranch {
                            cond,
                            true_target,
                            false_target,
                        });
                        break;
                    }
                    ControlFlow::IndirectBranch { target } => {
                        terminator = Some(Terminator::IndirectBranch {
                            target,
                            possible_targets: Vec::new(),
                        });
                        break;
                    }
                    _ => {
                        return None;
                    }
                }
            }

            if block_id == BlockId(0) && block_insns == 0 {
                return None;
            }
            let term = terminator.unwrap_or_else(|| {
                return_pcs.insert(block_id, pc);
                Terminator::Return { values: Vec::new() }
            });
            for (idx, op) in ops.iter_mut().enumerate() {
                op.id = OpId(idx as u16);
            }
            block_insn_counts.insert(block_id, u64::from(block_insns));
            blocks.push(SmirBlock {
                id: block_id,
                guest_pc: head,
                phis: Vec::new(),
                ops,
                terminator: term,
                exec_count: 0,
            });
        }

        // Ensure `BlockId(0)` is first and keep only reachable blocks.
        blocks.sort_by_key(|b| b.id.0);
        if blocks.first().map(|b| b.id) != Some(BlockId(0)) {
            return None;
        }
        let mut func = SmirFunction::new(FunctionId(0), BlockId(0), entry);
        func.blocks = blocks;
        func.guest_range = (entry, max_end_pc);
        func.calling_convention = CallingConv::RiscVStd;
        func.attrs.yield_backward_edges = true;

        // Optimize intra-block temporaries while treating blocks with trapping
        // memory/FP/vector ops as full architectural register live-out frontiers.
        if std::env::var_os("RAX_JIT_NO_OPT").is_none() {
            let pre_count = func.blocks.len();
            let mut opt_func = func.clone();
            let mut saved_terms: Vec<(usize, Terminator)> = Vec::new();
            for (idx, block) in opt_func.blocks.iter_mut().enumerate() {
                if block_has_trapping_op(&block.ops)
                    && !matches!(block.terminator, Terminator::Return { .. })
                {
                    let uses = terminator_vreg_uses(&block.terminator);
                    let orig = std::mem::replace(
                        &mut block.terminator,
                        Terminator::Return { values: uses },
                    );
                    saved_terms.push((idx, orig));
                }
            }
            optimize_function(&mut opt_func, OptLevel::O1);
            for (idx, orig) in saved_terms {
                if let Some(block) = opt_func.blocks.get_mut(idx) {
                    block.terminator = orig;
                }
            }
            let ids_intact = opt_func.blocks.len() == pre_count
                && func
                    .blocks
                    .iter()
                    .zip(opt_func.blocks.iter())
                    .all(|(a, b)| a.id == b.id);
            if ids_intact {
                func = opt_func;
            }
        }

        let (backedges, max_slice_insns) =
            compute_backedges_and_max_slice(&func, &block_insn_counts);
        let (uses_fp, uses_vector) = analyze_fp_and_vector_usage(&func);

        #[cfg(target_arch = "x86_64")]
        let mut lowerer = RiscVX86_64Lowerer::new();
        #[cfg(target_arch = "aarch64")]
        let mut lowerer = RiscVAarch64Lowerer::new();

        lowerer.set_return_pcs(return_pcs);
        lowerer.set_fast_tlb(self.cfg.xlen == Xlen::Rv64);
        lowerer.set_block_insn_counts(block_insn_counts);
        lowerer.set_backedges(backedges);

        let lowered = lowerer.lower_function(&func).ok()?;
        if !lowered.relocations.is_empty() {
            return None;
        }
        let code_bytes = lowerer.finalize().ok()?;
        let exec = ExecutableMemory::new(&code_bytes).ok()?;

        insn_prefixes.sort_unstable_by_key(|&(pc, _)| pc);
        let touched_len = ((max_end_pc - entry) as usize).min(window_bytes.len());
        let last_touched_page = (entry + touched_len.saturating_sub(1) as u64) & !0xfff;
        let source_pages: Vec<u64> = all_pages
            .into_iter()
            .filter(|&p| p <= last_touched_page)
            .collect();
        for &va_page in &source_pages {
            self.jit.cfg.code_pages.insert(va_page);
            self.jit.cfg.fast_tlb.invalidate_write_page(va_page);
        }

        Some(Arc::new(RvMultiRegion {
            exec,
            entry_offset: lowered.entry_offset,
            entry_pc: entry,
            uses_fp,
            uses_vector,
            source_bytes: window_bytes[..touched_len].into(),
            validated_mmu_gen: AtomicU64::new(self.jit.cfg.mmu_gen),
            max_slice_insns,
            insn_prefixes: insn_prefixes.into_boxed_slice(),
        }))
    }

    #[inline]
    fn marshal_cfg_fp(&self, gr: &mut RiscVGuestRegs) {
        gr.f = self.f;
        gr.fcsr = u64::from(self.fcsr);
    }

    #[inline]
    fn marshal_cfg_vector(&self, gr: &mut RiscVGuestRegs) {
        gr.vl = self.vl;
        gr.vtype = self.vtype;
        gr.vstart = self.vstart;
        gr.vcsr = self.vcsr();
        for register in 0..32 {
            let start = register * VLENB as usize;
            gr.v[register].copy_from_slice(&self.v[start..start + VLENB as usize]);
        }
    }

    #[inline]
    fn publish_cfg_state(&mut self, gr: &RiscVGuestRegs, include_fp: bool, include_vec: bool) {
        let mask = self.xmask();
        if mask == u64::MAX {
            self.x = gr.x;
        } else {
            self.x = gr.x.map(|v| v & mask);
        }
        self.x[0] = 0;
        self.pc = gr.pc & mask;
        self.jvt = gr.jvt & !0x3f & mask;
        if include_fp {
            self.f = gr.f;
            self.fcsr = gr.fcsr as u32 & 0xff;
        }
        if include_vec {
            self.vl = gr.vl;
            self.vtype = gr.vtype;
            self.vstart = gr.vstart;
            self.set_vcsr(gr.vcsr);
            for register in 0..32 {
                let start = register * VLENB as usize;
                self.v[start..start + VLENB as usize].copy_from_slice(&gr.v[register]);
            }
        }
    }

    /// Execute one single-pass native run of `region` (used by `RAX_JIT_VERIFY=1`).
    fn run_single_cfg_region_native(
        &mut self,
        region: &Arc<RvMultiRegion>,
        loop_budget: u64,
        retirement_budget: u64,
        allow_fast_tlb: bool,
    ) -> (u64, u64, Option<Trap>) {
        let mut gr = self
            .jit
            .cfg
            .guest_regs_pool
            .take()
            .unwrap_or_else(Self::new_pooled_guest_regs);
        gr.x = self.x;
        gr.pc = self.pc;
        gr.jvt = self.jvt;
        if region.uses_fp {
            self.marshal_cfg_fp(&mut gr);
        }
        if region.uses_vector {
            self.marshal_cfg_vector(&mut gr);
        }
        gr.retired_count = 0;
        gr.retirement_budget = retirement_budget;
        gr.loop_budget = loop_budget.max(1);
        gr.exit_request_ptr = self.kick.bits_ptr() as u64;
        gr.exit_reason = 0;
        if allow_fast_tlb && self.cfg.xlen == Xlen::Rv64 {
            gr.read_tlb_ptr = self.jit.cfg.fast_tlb.read_ptr();
            gr.write_tlb_ptr = self.jit.cfg.fast_tlb.write_ptr();
        } else {
            gr.read_tlb_ptr = 0;
            gr.write_tlb_ptr = 0;
        }

        let memory = self.mem.as_mut() as *mut dyn Memory;
        let reservation = &mut self.reservation as *mut Option<u64>;
        let mut context = JitContext {
            memory,
            reservation,
            address_mask: self.xmask(),
            cfg: self.cfg,
            fault: None,
            fast_tlb: if allow_fast_tlb && self.cfg.xlen == Xlen::Rv64 {
                &mut self.jit.cfg.fast_tlb as *mut RvFastTlb
            } else {
                std::ptr::null_mut()
            },
            code_pages: &self.jit.cfg.code_pages as *const HashSet<u64>,
            smc_dirty: &mut self.jit.cfg.smc_dirty as *mut bool,
            verify_undo: &mut self.jit.cfg.verify_undo as *mut Option<Vec<(u64, u8, [u8; 64])>>,
        };
        gr.ctx = (&mut context as *mut JitContext) as usize as u64;

        // SAFETY: The host lowerer produced this entry and its mapping together.
        // The register file and helper context stay live until the block returns.
        unsafe {
            region.exec.run_riscv(region.entry_offset, &mut gr);
        }
        self.jit.native_executions = self.jit.native_executions.wrapping_add(1);

        let exit_reason = gr.exit_reason;
        let mut retired = gr.retired_count;
        if matches!(
            exit_reason,
            RiscVGuestRegs::EXIT_TRAP
                | RiscVGuestRegs::EXIT_SYSCALL
                | RiscVGuestRegs::EXIT_BREAKPOINT
        ) {
            retired = retired.saturating_add(region.block_prefix_insns(gr.pc & self.xmask()));
        }
        self.publish_cfg_state(&gr, region.uses_fp, region.uses_vector);
        self.jit.cfg.guest_regs_pool = Some(gr);
        (retired, exit_reason, context.fault)
    }

    /// Lockstep `RAX_JIT_VERIFY=1` single-pass store-undo verifier.
    fn run_cfg_region_verified(&mut self, region: &Arc<RvMultiRegion>) -> (u64, RiscVExit) {
        let pre = RvVerifySnapshot::capture(self);
        let pre_cycle = self.cycle;
        let pre_instret = self.instret;

        self.jit.cfg.verify_undo = Some(Vec::new());
        let (retired, exit_reason, fault) =
            self.run_single_cfg_region_native(region, 1, region.max_slice_insns, false);
        let undo = self.jit.cfg.verify_undo.take().unwrap_or_default();

        // On traps/syscalls/breakpoints, commit directly through the architectural
        // exit handler without replaying side-effecting traps.
        if exit_reason != RiscVGuestRegs::EXIT_RETURN && exit_reason != RiscVGuestRegs::EXIT_BUDGET
        {
            return self.finish_cfg_non_continue_exit(retired, exit_reason, fault);
        }
        if retired == 0 {
            for (addr, len, old) in undo.into_iter().rev() {
                let _ = self.mem.write(addr, &old[..usize::from(len)]);
            }
            pre.restore(self);
            self.cycle = pre_cycle;
            self.instret = pre_instret;
            return (0, RiscVExit::Continue);
        }

        let post_native = RvVerifySnapshot::capture(self);

        // Undo every guest memory write performed during the native pass.
        for (addr, len, old) in undo.into_iter().rev() {
            let _ = self.mem.write(addr, &old[..usize::from(len)]);
        }
        pre.restore(self);
        self.cycle = pre_cycle;
        self.instret = pre_instret;
        self.clear_reservation();

        for step_idx in 0..retired {
            let step_exit = self.step();
            if step_exit != RiscVExit::Continue {
                panic!(
                    "[RAX_JIT_VERIFY] RISC-V interpreter diverged with {step_exit:?} at step {step_idx}/{retired} (entry={:#x})",
                    region.entry_pc
                );
            }
        }

        let post_interp = RvVerifySnapshot::capture(self);
        if post_native != post_interp {
            let mut diffs = Vec::new();
            if post_native.pc != post_interp.pc {
                diffs.push(format!(
                    "pc: native={:#x} interp={:#x}",
                    post_native.pc, post_interp.pc
                ));
            }
            for i in 0..32 {
                if post_native.x[i] != post_interp.x[i] {
                    diffs.push(format!(
                        "x{i}: native={:#x} interp={:#x}",
                        post_native.x[i], post_interp.x[i]
                    ));
                }
            }
            for i in 0..32 {
                if post_native.f[i] != post_interp.f[i] {
                    diffs.push(format!(
                        "f{i}: native={:#x} interp={:#x}",
                        post_native.f[i], post_interp.f[i]
                    ));
                }
            }
            if post_native.fcsr != post_interp.fcsr {
                diffs.push(format!(
                    "fcsr: native={:#x} interp={:#x}",
                    post_native.fcsr, post_interp.fcsr
                ));
            }
            if post_native.v != post_interp.v {
                diffs.push("v[0..32] mismatch".to_string());
            }
            panic!(
                "[RAX_JIT_VERIFY] RISC-V JIT state mismatch at entry={:#x} after {retired} insns:\n  {}",
                region.entry_pc,
                diffs.join("\n  ")
            );
        }
        (retired, RiscVExit::Continue)
    }

    fn finish_cfg_non_continue_exit(
        &mut self,
        retired: u64,
        exit_reason: u64,
        fault: Option<Trap>,
    ) -> (u64, RiscVExit) {
        let exit_pc = self.pc;
        match (exit_reason, fault) {
            (RiscVGuestRegs::EXIT_SYSCALL, _) => {
                self.cycle = self.cycle.wrapping_add(retired + 1);
                self.instret = self.instret.wrapping_add(retired + 1);
                (retired + 1, RiscVExit::Ecall)
            }
            (RiscVGuestRegs::EXIT_BREAKPOINT, _) => {
                self.cycle = self.cycle.wrapping_add(retired + 1);
                self.instret = self.instret.wrapping_add(retired + 1);
                (retired + 1, RiscVExit::Ebreak)
            }
            (RiscVGuestRegs::EXIT_TRAP, Some(trap)) => {
                self.cycle = self.cycle.wrapping_add(retired + 1);
                self.instret = self.instret.wrapping_add(retired);
                self.deliver_trap(trap, exit_pc);
                (retired + 1, RiscVExit::Trap(trap))
            }
            (RiscVGuestRegs::EXIT_TRAP, None) => {
                // Dynamic non-memory trap (e.g. illegal dynamic `frm` in `fcsr`
                // or `vill` in `vtype`): prior instructions are already committed
                // and `self.pc == exit_pc`, so step strictly the trapping parcel.
                self.cycle = self.cycle.wrapping_add(retired);
                self.instret = self.instret.wrapping_add(retired);
                let exit = self.step();
                (retired + 1, exit)
            }
            _ => {
                self.cycle = self.cycle.wrapping_add(retired);
                self.instret = self.instret.wrapping_add(retired);
                (retired, RiscVExit::Continue)
            }
        }
    }

    /// Execute up to `RV_JIT_MAX_CHAIN_HOPS` consecutive cached multi-block
    /// regions in one marshalled burst without re-marshaling `RiscVGuestRegs`.
    fn run_cfg_fast_chain(
        &mut self,
        initial: Arc<RvMultiRegion>,
        max_insns: u64,
    ) -> (u64, RiscVExit) {
        if rv_jit_verify_enabled() {
            return self.run_cfg_region_verified(&initial);
        }

        let mut gr = self
            .jit
            .cfg
            .guest_regs_pool
            .take()
            .unwrap_or_else(Self::new_pooled_guest_regs);
        gr.x = self.x;
        gr.pc = self.pc;
        gr.jvt = self.jvt;
        let mut fp_marshalled = initial.uses_fp;
        let mut vec_marshalled = initial.uses_vector;
        if fp_marshalled {
            self.marshal_cfg_fp(&mut gr);
        }
        if vec_marshalled {
            self.marshal_cfg_vector(&mut gr);
        }

        let use_tlb = self.cfg.xlen == Xlen::Rv64;
        if use_tlb {
            gr.read_tlb_ptr = self.jit.cfg.fast_tlb.read_ptr();
            gr.write_tlb_ptr = self.jit.cfg.fast_tlb.write_ptr();
        } else {
            gr.read_tlb_ptr = 0;
            gr.write_tlb_ptr = 0;
        }

        let memory = self.mem.as_mut() as *mut dyn Memory;
        let reservation = &mut self.reservation as *mut Option<u64>;
        let mut context = JitContext {
            memory,
            reservation,
            address_mask: self.xmask(),
            cfg: self.cfg,
            fault: None,
            fast_tlb: if use_tlb {
                &mut self.jit.cfg.fast_tlb as *mut RvFastTlb
            } else {
                std::ptr::null_mut()
            },
            code_pages: &self.jit.cfg.code_pages as *const HashSet<u64>,
            smc_dirty: &mut self.jit.cfg.smc_dirty as *mut bool,
            verify_undo: std::ptr::null_mut(),
        };
        gr.ctx = (&mut context as *mut JitContext) as usize as u64;

        let mut region = initial;
        let mut remaining = max_insns;
        let mut total_retired = 0u64;
        let mut hops = 0u32;
        let mut last_exit_reason = RiscVGuestRegs::EXIT_RETURN;

        loop {
            if remaining < region.max_slice_insns {
                break;
            }
            if region.uses_fp && !fp_marshalled {
                self.marshal_cfg_fp(&mut gr);
                fp_marshalled = true;
            }
            if region.uses_vector && !vec_marshalled {
                self.marshal_cfg_vector(&mut gr);
                vec_marshalled = true;
            }

            let loop_budget = (remaining / region.max_slice_insns).clamp(1, RV_JIT_MAX_LOOP_BUDGET);
            gr.retired_count = 0;
            gr.retirement_budget = remaining;
            gr.loop_budget = loop_budget;
            gr.exit_request_ptr = self.kick.bits_ptr() as u64;
            gr.exit_reason = 0;

            // SAFETY: The host lowerer produced this entry and its mapping together.
            // The register file and helper context stay live until the block returns.
            unsafe {
                region.exec.run_riscv(region.entry_offset, &mut gr);
            }
            self.jit.native_executions = self.jit.native_executions.wrapping_add(1);

            last_exit_reason = gr.exit_reason;
            let mut retired = gr.retired_count;
            if matches!(
                last_exit_reason,
                RiscVGuestRegs::EXIT_TRAP
                    | RiscVGuestRegs::EXIT_SYSCALL
                    | RiscVGuestRegs::EXIT_BREAKPOINT
            ) {
                retired = retired.saturating_add(region.block_prefix_insns(gr.pc & self.xmask()));
            }
            total_retired = total_retired.saturating_add(retired);
            remaining = remaining.saturating_sub(retired);
            hops += 1;

            if last_exit_reason != RiscVGuestRegs::EXIT_RETURN
                || context.fault.is_some()
                || self.jit.cfg.smc_dirty
                || self.kick.is_pending()
                || retired == 0
                || hops >= RV_JIT_MAX_CHAIN_HOPS
                || remaining == 0
            {
                break;
            }

            let next_pc = gr.pc & self.xmask();
            let Some(next) = self.jit.cfg.multi_cache.get(&next_pc).cloned() else {
                break;
            };
            if remaining < next.max_slice_insns || !self.validate_cfg_region(&next) {
                break;
            }
            region = next;
        }

        let fault = context.fault;
        self.publish_cfg_state(&gr, fp_marshalled, vec_marshalled);
        self.jit.cfg.guest_regs_pool = Some(gr);

        if matches!(
            last_exit_reason,
            RiscVGuestRegs::EXIT_RETURN | RiscVGuestRegs::EXIT_BUDGET
        ) && fault.is_none()
        {
            self.cycle = self.cycle.wrapping_add(total_retired);
            self.instret = self.instret.wrapping_add(total_retired);
            (total_retired, RiscVExit::Continue)
        } else {
            self.finish_cfg_non_continue_exit(total_retired, last_exit_reason, fault)
        }
    }

    /// Execute up to `budget` instructions using the multi-block CFG JIT (with
    /// hotness sampling, fast-TLB, lazy FP/Vector marshaling, and 128-hop
    /// chaining), falling back cleanly to `self.step()` for cold/system parcels.
    pub fn run_user_jit(&mut self, budget: u64) -> RiscVExit {
        if budget == 0 {
            return RiscVExit::Continue;
        }
        if !rv_jit_globally_enabled()
            || self.active_translation(Access::Fetch).is_some()
            || self.active_translation(Access::Load).is_some()
        {
            return self.run(budget);
        }

        let mut remaining = budget;
        let mut sampled_jump = false;
        while remaining > 0 {
            if self.take_pending_interrupt() {
                remaining -= 1;
                continue;
            }
            self.drain_cfg_smc();
            let pc = self.pc;

            if remaining > 1 && (sampled_jump || remaining == budget) {
                let cold_entry = self.jit.cfg.multi_cache.is_empty()
                    && !self.jit.cfg.ineligible.contains_key(&pc);
                let region = self.lookup_cfg_region(pc).or_else(|| {
                    if cold_entry {
                        self.promote_cfg_head(pc)
                    } else if sampled_jump {
                        self.sample_cfg_target(pc);
                        self.lookup_cfg_region(pc)
                    } else {
                        None
                    }
                });
                if let Some(region) = region
                    && remaining >= region.max_slice_insns
                {
                    let (consumed, exit) = self.run_cfg_fast_chain(region, remaining);
                    if exit != RiscVExit::Continue {
                        return exit;
                    }
                    if consumed > 0 {
                        remaining = remaining.saturating_sub(consumed);
                        let after_pc = self.pc;
                        sampled_jump = after_pc <= pc || after_pc > pc.saturating_add(4);
                        continue;
                    }
                }
            }

            let step_exit = self.step();
            remaining -= 1;
            if step_exit != RiscVExit::Continue {
                return step_exit;
            }
            self.sample_cfg_target(pc);
            let after_pc = self.pc;
            sampled_jump = after_pc <= pc || after_pc > pc.saturating_add(4);
        }
        RiscVExit::Continue
    }
}
