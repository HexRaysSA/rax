//! Multi-block CFG JIT compiler and fast-TLB runtime for AArch32 (A32) and
//! Thumb-2 (T16/T32) user-mode execution on `x86_64` and `aarch64` hosts.

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod imp {
    use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock};

    use crate::config::Aarch32Isa;
    use crate::error::GuestMemoryFault;
    use crate::isa::arm::decoder::ThumbDecoder;
    use crate::isa::arm::{Armv7Cpu, Decoder, ExecutionState, Mnemonic, Psr};
    use crate::smir::ir::ops::{OpKind, SmirOp};
    use crate::smir::ir::types::{BlockId, FunctionId, OpId, SourceArch, VReg};
    use crate::smir::ir::{SmirBlock, SmirFunction, Terminator};
    use crate::smir::lift::aarch32::Aarch32Lifter;
    use crate::smir::lift::thumb::ThumbLifter;
    use crate::smir::lift::{ControlFlow, LiftContext, SmirLifter};
    use crate::smir::lower::SmirLowerer;
    #[cfg(target_arch = "aarch64")]
    use crate::smir::lower::aarch64::Aarch64Lowerer;
    #[cfg(target_arch = "x86_64")]
    use crate::smir::lower::cross::aarch32_guest_to_x86_64_host::Aarch32X86_64Lowerer;
    #[cfg(target_arch = "aarch64")]
    use crate::smir::lower::runtime::is_aarch32_aarch64_native_clobber_safe_excluding_with_mem;
    #[cfg(target_arch = "x86_64")]
    use crate::smir::lower::runtime::is_aarch32_x86_64_native_safe_excluding_with_mem;
    use crate::smir::lower::runtime::{
        A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64FastTlbEntry, A64LoadRet, Aarch64GuestRegs,
        ExecMem, is_aarch32_host_insn_admitted,
    };
    use crate::smir::optimize::{OptLevel, optimize_function};
    use crate::user::cpu::AccessFault;

    use super::super::{A32AddressSpace, A32Exit, A32UserCpu, UserA32Memory, is_setend};

    const A32_JIT_WINDOW_BYTES: usize = 4096;
    const A32_JIT_MAX_BLOCKS: usize = 64;
    const A32_JIT_MAX_INSNS: usize = 256;
    const A32_JIT_DEFAULT_HOT_THRESHOLD: u32 = 8;
    const A32_JIT_MULTI_CACHE_CAP: usize = 4096;
    const A32_JIT_INELIGIBLE_CAP: usize = 4096;
    const A32_JIT_MAX_LOOP_BUDGET: u64 = 1024;
    const A32_JIT_MAX_CHAIN_HOPS: u32 = 128;

    fn a32_jit_globally_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var_os("RAX_NO_JIT").is_none())
    }

    fn a32_jit_verify_enabled() -> bool {
        static VERIFY: OnceLock<bool> = OnceLock::new();
        *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
    }

    fn a32_jit_hot_threshold() -> u32 {
        static THRESH: OnceLock<u32> = OnceLock::new();
        *THRESH.get_or_init(|| {
            std::env::var("RAX_A32_JIT_HOT_THRESHOLD")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(A32_JIT_DEFAULT_HOT_THRESHOLD)
                .max(1)
        })
    }

    struct A32FastTlb {
        read: Box<[A64FastTlbEntry; A64_FAST_TLB_SIZE]>,
        write: Box<[A64FastTlbEntry; A64_FAST_TLB_SIZE]>,
    }

    impl Default for A32FastTlb {
        fn default() -> Self {
            Self {
                read: Box::new([A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE]),
                write: Box::new([A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE]),
            }
        }
    }

    impl A32FastTlb {
        #[inline]
        fn read_ptr(&self) -> u64 {
            self.read.as_ptr() as usize as u64
        }

        #[inline]
        fn write_ptr(&self) -> u64 {
            self.write.as_ptr() as usize as u64
        }

        #[inline]
        fn invalidate_all(&mut self) {
            self.read.fill(A64FastTlbEntry::INVALID);
            self.write.fill(A64FastTlbEntry::INVALID);
        }

        #[inline]
        fn invalidate_write_page(&mut self, addr: u64) {
            let vpage = addr & !0xfff;
            let idx = ((vpage >> 12) & A64_FAST_TLB_MASK) as usize;
            if self.write[idx].vpage_tag == vpage {
                self.write[idx] = A64FastTlbEntry::INVALID;
            }
        }

        #[inline]
        fn insert_read(&mut self, va_page: u64, host_ptr: *mut u8) {
            let idx = ((va_page >> 12) & A64_FAST_TLB_MASK) as usize;
            self.read[idx] = A64FastTlbEntry {
                vpage_tag: va_page,
                host_addend: (host_ptr as usize as u64).wrapping_sub(va_page),
            };
        }

        #[inline]
        fn insert_write(&mut self, va_page: u64, host_ptr: *mut u8) {
            let idx = ((va_page >> 12) & A64_FAST_TLB_MASK) as usize;
            self.write[idx] = A64FastTlbEntry {
                vpage_tag: va_page,
                host_addend: (host_ptr as usize as u64).wrapping_sub(va_page),
            };
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    struct A32JitKey {
        pc: u32,
        thumb: bool,
        isa: Option<Aarch32Isa>,
    }

    struct A32MultiRegion {
        key: A32JitKey,
        end_pc: u32,
        exec: ExecMem,
        entry_offset: usize,
        max_slice_insns: u64,
        code_pages: Vec<u64>,
        source_bytes: Vec<u8>,
        insn_prefixes: Vec<(u32, u32)>,
        pair_mem_pcs: HashSet<u32>,
        validated_mmu_gen: AtomicU64,
    }

    impl A32MultiRegion {
        #[inline]
        fn block_prefix_insns(&self, fault_pc: u32) -> u64 {
            match self
                .insn_prefixes
                .binary_search_by_key(&fault_pc, |&(pc, _)| pc)
            {
                Ok(idx) => u64::from(self.insn_prefixes[idx].1),
                Err(_) => 0,
            }
        }

        #[inline]
        fn overlaps_span(&self, start: u64, len: u64) -> bool {
            let end = start.saturating_add(len);
            u64::from(self.key.pc) < end && start < u64::from(self.end_pc)
        }
    }

    pub(in crate::user::cpu::arm) struct A32UserJit {
        enabled: bool,
        multi_cache: HashMap<A32JitKey, Arc<A32MultiRegion>>,
        multi_hot: HashMap<A32JitKey, u32>,
        ineligible: HashMap<A32JitKey, [u8; 16]>,
        code_pages: HashSet<u64>,
        smc_dirty: bool,
        mmu_gen: u64,
        fast_tlb: A32FastTlb,
        guest_regs_pool: Option<Box<Aarch64GuestRegs>>,
        native_executions: u64,
    }

    impl A32UserJit {
        pub(in crate::user::cpu::arm) fn new() -> Self {
            Self {
                enabled: true,
                multi_cache: HashMap::new(),
                multi_hot: HashMap::new(),
                ineligible: HashMap::new(),
                code_pages: HashSet::new(),
                smc_dirty: false,
                mmu_gen: 1,
                fast_tlb: A32FastTlb::default(),
                guest_regs_pool: None,
                native_executions: 0,
            }
        }

        #[inline]
        pub(in crate::user::cpu::arm) fn enabled(&self) -> bool {
            self.enabled
        }

        #[inline]
        pub(in crate::user::cpu::arm) fn is_active(&self) -> bool {
            self.enabled && a32_jit_globally_enabled()
        }

        pub(in crate::user::cpu::arm) fn set_enabled(&mut self, enable: bool) {
            self.enabled = enable;
            if !enable {
                self.clear_all();
            }
        }

        #[inline]
        pub(in crate::user::cpu::arm) fn native_executions(&self) -> u64 {
            self.native_executions
        }

        #[inline]
        pub(in crate::user::cpu::arm) fn cache_entries(&self) -> usize {
            self.multi_cache.len()
        }

        pub(in crate::user::cpu::arm) fn clear_all(&mut self) {
            self.multi_cache.clear();
            self.multi_hot.clear();
            self.ineligible.clear();
            self.code_pages.clear();
            self.smc_dirty = false;
            self.fast_tlb.invalidate_all();
            self.mmu_gen = self.mmu_gen.wrapping_add(1).max(1);
        }

        pub(in crate::user::cpu::arm) fn invalidate_fast_tlb(&mut self) {
            self.fast_tlb.invalidate_all();
            self.mmu_gen = self.mmu_gen.wrapping_add(1).max(1);
        }

        pub(in crate::user::cpu::arm) fn invalidate_ranges(&mut self, ranges: &[(u64, u64)]) {
            if ranges.is_empty() {
                return;
            }
            self.multi_cache.retain(|_, region| {
                !ranges
                    .iter()
                    .any(|&(start, len)| region.overlaps_span(start, len))
            });
            self.ineligible.retain(|k, _| {
                let k_start = u64::from(k.pc);
                let k_end = k_start.saturating_add(16);
                !ranges.iter().any(|&(start, len)| {
                    let end = start.saturating_add(len);
                    k_start < end && start < k_end
                })
            });
            self.rebuild_code_pages();
            self.invalidate_fast_tlb();
        }

        fn rebuild_code_pages(&mut self) {
            self.code_pages.clear();
            for region in self.multi_cache.values() {
                for &page in &region.code_pages {
                    self.code_pages.insert(page);
                }
            }
        }
    }

    struct A32JitContext<M: A32AddressSpace> {
        mem: *mut UserA32Memory<M>,
        fault: Option<GuestMemoryFault>,
        fast_tlb: *mut A32FastTlb,
        code_pages: *const HashSet<u64>,
        smc_dirty: *mut bool,
        verify_undo: *mut Vec<(u32, u8, [u8; 4])>,
    }

    extern "C" fn a32_jit_load<M: A32AddressSpace>(
        ctx: *mut u8,
        addr: u64,
        size: u32,
        signed: u32,
    ) -> A64LoadRet {
        // SAFETY: `ctx` points to a live stack-allocated `A32JitContext<M>`
        // for the synchronous duration of the native region call.
        let c = unsafe { &mut *(ctx as *mut A32JitContext<M>) };
        let Ok(va) = u32::try_from(addr) else {
            return A64LoadRet { value: 0, ok: 0 };
        };
        let sz = size as usize;
        if !matches!(sz, 1 | 2 | 4) {
            return A64LoadRet { value: 0, ok: 0 };
        }
        let mut buf = [0u8; 4];
        // SAFETY: `c.mem` is exclusively borrowed by `A32UserCpu` across the call.
        let mem = unsafe { &*c.mem };
        if let Err(fault) = mem.space.read(u64::from(va), &mut buf[..sz]) {
            c.fault = Some(fault);
            return A64LoadRet { value: 0, ok: 0 };
        }
        if !c.fast_tlb.is_null() && c.verify_undo.is_null() && ((va as usize & 0xfff) + sz <= 4096)
        {
            let va_page = u64::from(va) & !0xfff;
            if let Some(host_ptr) = mem.space.a32_jit_ram_page_host_ptr(va_page, false) {
                // SAFETY: `c.fast_tlb` points to `self.jit.fast_tlb`.
                unsafe { (*c.fast_tlb).insert_read(va_page, host_ptr) };
            }
        }
        let value = match (sz, signed != 0) {
            (1, false) => u64::from(buf[0]),
            (1, true) => (buf[0] as i8) as i64 as u64,
            (2, false) => u64::from(u16::from_le_bytes([buf[0], buf[1]])),
            (2, true) => (i16::from_le_bytes([buf[0], buf[1]])) as i64 as u64,
            (4, _) => u64::from(u32::from_le_bytes(buf)),
            _ => unreachable!(),
        };
        A64LoadRet { value, ok: 1 }
    }

    extern "C" fn a32_jit_store<M: A32AddressSpace>(
        ctx: *mut u8,
        addr: u64,
        value: u64,
        size: u32,
    ) -> u64 {
        // SAFETY: `ctx` points to a live stack-allocated `A32JitContext<M>`.
        let c = unsafe { &mut *(ctx as *mut A32JitContext<M>) };
        let Ok(va) = u32::try_from(addr) else {
            return 0;
        };
        let sz = size as usize;
        if !matches!(sz, 1 | 2 | 4) {
            return 0;
        }
        // SAFETY: `c.mem` is exclusively owned across the call.
        let mem = unsafe { &mut *c.mem };
        let mut prev = [0u8; 4];
        let have_prev = if !c.verify_undo.is_null() {
            mem.space.read(u64::from(va), &mut prev[..sz]).is_ok()
        } else {
            false
        };
        let bytes = (value as u32).to_le_bytes();
        if let Err(fault) = mem.space.write(u64::from(va), &bytes[..sz]) {
            c.fault = Some(fault);
            return 0;
        }
        if have_prev {
            // SAFETY: `c.verify_undo` is live during `run_region_verified`.
            unsafe { (*c.verify_undo).push((va, sz as u8, prev)) };
        }

        let page0 = u64::from(va) & !0xfff;
        let page1 = u64::from(va.wrapping_add(size - 1)) & !0xfff;
        // SAFETY: `c.code_pages` points to `self.jit.code_pages`.
        let touches_code = unsafe {
            (*c.code_pages).contains(&page0) || (page1 != page0 && (*c.code_pages).contains(&page1))
        };
        if touches_code {
            // SAFETY: `c.smc_dirty` points to `self.jit.smc_dirty`.
            unsafe { *c.smc_dirty = true };
            if !c.fast_tlb.is_null() {
                unsafe {
                    (*c.fast_tlb).invalidate_write_page(page0);
                    if page1 != page0 {
                        (*c.fast_tlb).invalidate_write_page(page1);
                    }
                }
            }
        } else if !c.fast_tlb.is_null()
            && c.verify_undo.is_null()
            && ((va as usize & 0xfff) + sz <= 4096)
        {
            if let Some(host_ptr) = mem.space.a32_jit_ram_page_host_ptr(page0, true) {
                unsafe { (*c.fast_tlb).insert_write(page0, host_ptr) };
            }
        }
        1
    }

    fn block_has_trapping_op(ops: &[SmirOp]) -> bool {
        ops.iter().any(|op| {
            op.kind.reads_memory()
                || op.kind.writes_memory()
                || op.kind.has_side_effects()
                || matches!(
                    op.kind,
                    OpKind::Load { .. }
                        | OpKind::Store { .. }
                        | OpKind::LoadPair { .. }
                        | OpKind::StorePair { .. }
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

    fn host_gate_admits(func: &SmirFunction, exits: &HashMap<BlockId, u64>) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            is_aarch32_x86_64_native_safe_excluding_with_mem(func, exits, true)
        }
        #[cfg(target_arch = "aarch64")]
        {
            is_aarch32_aarch64_native_clobber_safe_excluding_with_mem(func, exits, true)
        }
    }

    fn compute_backedges_and_max_slice(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
        block_insn_counts: &HashMap<BlockId, u64>,
    ) -> (HashMap<(BlockId, BlockId), u64>, u64) {
        let block_map: HashMap<BlockId, &SmirBlock> =
            func.blocks.iter().map(|b| (b.id, b)).collect();
        let mut state: HashMap<BlockId, u8> = HashMap::with_capacity(func.blocks.len());
        let mut backedges: HashMap<(BlockId, BlockId), u64> = HashMap::new();
        let mut postorder: Vec<BlockId> = Vec::with_capacity(func.blocks.len());

        fn dfs(
            u: BlockId,
            exits: &HashMap<BlockId, u64>,
            block_map: &HashMap<BlockId, &SmirBlock>,
            state: &mut HashMap<BlockId, u8>,
            backedges: &mut HashMap<(BlockId, BlockId), u64>,
            postorder: &mut Vec<BlockId>,
        ) {
            if exits.contains_key(&u) {
                return;
            }
            state.insert(u, 1);
            if let Some(block) = block_map.get(&u) {
                for v in block.terminator.successors() {
                    if exits.contains_key(&v) {
                        continue;
                    }
                    match state.get(&v).copied().unwrap_or(0) {
                        0 => dfs(v, exits, block_map, state, backedges, postorder),
                        1 => {
                            if let Some(target_blk) = block_map.get(&v) {
                                backedges.insert((u, v), target_blk.guest_pc);
                            }
                        }
                        _ => {}
                    }
                }
            }
            state.insert(u, 2);
            postorder.push(u);
        }

        dfs(
            func.entry,
            exits,
            &block_map,
            &mut state,
            &mut backedges,
            &mut postorder,
        );

        let mut longest: HashMap<BlockId, u64> = HashMap::with_capacity(postorder.len());
        let mut max_slice = 1u64;
        for &u in &postorder {
            let own = block_insn_counts.get(&u).copied().unwrap_or(0);
            let mut best_succ = 0u64;
            if let Some(block) = block_map.get(&u) {
                for v in block.terminator.successors() {
                    if exits.contains_key(&v) || backedges.contains_key(&(u, v)) {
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

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct A32VerifySnapshot {
        regs: [u32; 16],
        cpsr: u32,
    }

    impl A32VerifySnapshot {
        fn capture(cpu: &Armv7Cpu) -> Self {
            Self {
                regs: cpu.regs,
                cpsr: cpu.cpsr.to_u32(),
            }
        }

        fn restore(&self, cpu: &mut Armv7Cpu) {
            cpu.regs = self.regs;
            cpu.cpsr = Psr::from_u32(self.cpsr);
        }
    }

    impl<M: A32AddressSpace> A32UserCpu<M> {
        fn fetch_jit_window(&self, entry: u32) -> Option<(Vec<u8>, Vec<u64>)> {
            let max_bytes =
                (0x1_0000_0000u64 - u64::from(entry)).min(A32_JIT_WINDOW_BYTES as u64) as usize;
            if max_bytes < 2 {
                return None;
            }
            let mut buf = Vec::with_capacity(max_bytes);
            let mut pages = Vec::with_capacity(2);
            let mut cur = u64::from(entry);
            let mut left = max_bytes;
            while left > 0 {
                let page = cur & !0xfff;
                let in_page = (4096 - (cur as usize & 0xfff)).min(left);
                let prev_len = buf.len();
                buf.resize(prev_len + in_page, 0);
                if self.mem.space.fetch(cur, &mut buf[prev_len..]).is_ok() {
                    pages.push(page);
                    cur += in_page as u64;
                    left -= in_page;
                } else {
                    buf.truncate(prev_len);
                    break;
                }
            }
            if buf.len() < 2 {
                return None;
            }
            Some((buf, pages))
        }

        fn code_snapshot_16(&self, pc: u32) -> [u8; 16] {
            let mut snap = [0u8; 16];
            for (idx, slot) in snap.iter_mut().enumerate() {
                if let Some(addr) = u64::from(pc).checked_add(idx as u64)
                    && addr <= u64::from(u32::MAX)
                {
                    let mut b = [0u8; 1];
                    if self.mem.space.fetch(addr, &mut b).is_ok() {
                        *slot = b[0];
                    }
                }
            }
            snap
        }

        fn validate_region(&self, region: &A32MultiRegion) -> bool {
            let cur_gen = self.jit.mmu_gen;
            if region.validated_mmu_gen.load(Ordering::Relaxed) == cur_gen {
                return true;
            }
            let len = region.source_bytes.len();
            let mut scratch = [0u8; 256];
            let mut offset = 0usize;
            while offset < len {
                let chunk = (len - offset).min(scratch.len());
                let va = u64::from(region.key.pc) + offset as u64;
                if self.mem.space.fetch(va, &mut scratch[..chunk]).is_err()
                    || scratch[..chunk] != region.source_bytes[offset..offset + chunk]
                {
                    return false;
                }
                offset += chunk;
            }
            region.validated_mmu_gen.store(cur_gen, Ordering::Relaxed);
            true
        }

        fn drain_smc(&mut self) {
            if self.jit.smc_dirty {
                self.jit.clear_all();
            }
        }

        fn lookup_region(&mut self, key: A32JitKey) -> Option<Arc<A32MultiRegion>> {
            let region = self.jit.multi_cache.get(&key)?.clone();
            if self.validate_region(&region) {
                Some(region)
            } else {
                self.jit.multi_cache.remove(&key);
                self.jit.rebuild_code_pages();
                None
            }
        }

        fn sample_hot_head(&mut self, key: A32JitKey) {
            if (key.thumb && (key.pc & 1) != 0) || (!key.thumb && (key.pc & 3) != 0) {
                return;
            }
            if self.jit.multi_cache.contains_key(&key) {
                return;
            }
            if let Some(&prev) = self.jit.ineligible.get(&key) {
                if self.code_snapshot_16(key.pc) == prev {
                    return;
                }
                self.jit.ineligible.remove(&key);
            }
            let threshold = a32_jit_hot_threshold();
            let count = {
                let slot = self.jit.multi_hot.entry(key).or_insert(0);
                *slot = slot.saturating_add(1);
                *slot
            };
            if count < threshold {
                return;
            }
            self.jit.multi_hot.remove(&key);
            self.promote_head(key);
        }

        fn promote_head(&mut self, key: A32JitKey) -> Option<Arc<A32MultiRegion>> {
            if let Some(region) = self.compile_a32_region(key) {
                if self.jit.multi_cache.len() >= A32_JIT_MULTI_CACHE_CAP {
                    self.jit.multi_cache.clear();
                    self.jit.code_pages.clear();
                }
                for &p in &region.code_pages {
                    self.jit.code_pages.insert(p);
                }
                self.jit.multi_cache.insert(key, Arc::clone(&region));
                self.jit.ineligible.remove(&key);
                Some(region)
            } else {
                if self.jit.ineligible.len() >= A32_JIT_INELIGIBLE_CAP {
                    self.jit.ineligible.clear();
                }
                let snap = self.code_snapshot_16(key.pc);
                self.jit.ineligible.insert(key, snap);
                None
            }
        }

        fn decode_and_lift_one(
            window: &[u8],
            entry: u32,
            pc: u32,
            thumb: bool,
            configured_isa: Option<Aarch32Isa>,
            decoder: &mut Decoder,
            a32_lifter: &mut Aarch32Lifter,
            thumb_lifter: &mut ThumbLifter,
            ctx: &mut LiftContext,
        ) -> Option<(u32, crate::smir::lift::LiftResult, bool)> {
            let off = (pc.checked_sub(entry)?) as usize;
            let thumb1_only = configured_isa.is_some_and(|isa| !isa.has_thumb2());
            let (len, raw_insn): (u32, u32) = if thumb {
                if (pc & 1) != 0 || off + 2 > window.len() {
                    return None;
                }
                let hw1 = u16::from_le_bytes([window[off], window[off + 1]]);
                if !thumb1_only && ThumbDecoder::is_32bit_instruction(hw1) {
                    if off + 4 > window.len() {
                        return None;
                    }
                    let hw2 = u16::from_le_bytes([window[off + 2], window[off + 3]]);
                    (4, (u32::from(hw1) << 16) | u32::from(hw2))
                } else {
                    (2, u32::from(hw1))
                }
            } else {
                if (pc & 3) != 0 || off + 4 > window.len() {
                    return None;
                }
                let word = u32::from_le_bytes([
                    window[off],
                    window[off + 1],
                    window[off + 2],
                    window[off + 3],
                ]);
                (4, word)
            };

            let slice = &window[off..off + len as usize];
            let decoded = match configured_isa {
                Some(isa) => decoder.decode_for_isa(slice, isa).ok()?,
                None => decoder.decode(slice).ok()?,
            };
            if decoded.mnemonic == Mnemonic::SWP
                || decoded.mnemonic == Mnemonic::IT
                || is_setend(raw_insn, thumb, len)
            {
                return None;
            }

            let lifted = if thumb {
                thumb_lifter.lift_insn(u64::from(pc), slice, ctx).ok()?
            } else {
                a32_lifter.lift_insn(u64::from(pc), slice, ctx).ok()?
            };
            if lifted.bytes_consumed != len as usize {
                return None;
            }

            let mut mem_ops = 0usize;
            let mut has_pair = false;
            for op in &lifted.ops {
                match op.kind {
                    OpKind::Load { .. } | OpKind::Store { .. } => mem_ops += 1,
                    OpKind::LoadPair { .. } | OpKind::StorePair { .. } => {
                        mem_ops += 1;
                        has_pair = true;
                    }
                    _ => {}
                }
            }
            if mem_ops > 1 {
                return None;
            }
            if !is_aarch32_host_insn_admitted(pc, len, thumb, &lifted.ops, &lifted.control_flow) {
                return None;
            }
            Some((len, lifted, has_pair))
        }

        fn compile_a32_region(&mut self, key: A32JitKey) -> Option<Arc<A32MultiRegion>> {
            let entry = key.pc;
            let thumb = key.thumb;
            let configured_isa = key.isa;
            if thumb && configured_isa == Some(Aarch32Isa::V4) {
                return None;
            }
            if (thumb && (entry & 1) != 0) || (!thumb && (entry & 3) != 0) {
                return None;
            }
            let (window_bytes, all_pages) = self.fetch_jit_window(entry)?;
            let window_end_u64 = u64::from(entry) + window_bytes.len() as u64;
            let arch = if thumb {
                SourceArch::Thumb
            } else {
                SourceArch::Aarch32
            };

            let in_window = |addr: u64, min_len: u64| -> Option<u32> {
                if addr < u64::from(entry)
                    || addr.checked_add(min_len)? > window_end_u64
                    || addr > u64::from(u32::MAX)
                {
                    return None;
                }
                if (thumb && (addr & 1) != 0) || (!thumb && (addr & 3) != 0) {
                    return None;
                }
                Some(addr as u32)
            };

            let min_insn = if thumb { 2u64 } else { 4u64 };
            let mut decoder = Decoder::new(if thumb {
                ExecutionState::Thumb
            } else {
                ExecutionState::Arm
            });
            let mut a32_lifter = match configured_isa {
                Some(isa) => Aarch32Lifter::with_isa(isa),
                None => Aarch32Lifter::new(),
            };
            let mut thumb_lifter = match configured_isa {
                Some(isa) => ThumbLifter::with_isa(isa),
                None => ThumbLifter::new(),
            };

            // Pass 1: Discover reachable basic-block heads inside `[entry, window_end)`.
            let mut heads: BTreeSet<u32> = BTreeSet::new();
            let mut worklist: Vec<u32> = vec![entry];
            let mut scanned: HashSet<u32> = HashSet::new();
            heads.insert(entry);
            let mut disc_ctx = LiftContext::new(arch);

            while let Some(head) = worklist.pop() {
                if !scanned.insert(head) {
                    continue;
                }
                let mut pc = head;
                let mut steps = 0usize;
                while steps < 64 && in_window(u64::from(pc), min_insn).is_some() {
                    let Some((len, lifted, _)) = Self::decode_and_lift_one(
                        &window_bytes,
                        entry,
                        pc,
                        thumb,
                        configured_isa,
                        &mut decoder,
                        &mut a32_lifter,
                        &mut thumb_lifter,
                        &mut disc_ctx,
                    ) else {
                        break;
                    };
                    steps += 1;
                    match lifted.control_flow {
                        ControlFlow::Fallthrough | ControlFlow::NextInsn => {
                            let Some(next) = pc.checked_add(len) else {
                                break;
                            };
                            pc = next;
                            if heads.contains(&pc) {
                                break;
                            }
                        }
                        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                            if heads.len() < A32_JIT_MAX_BLOCKS
                                && let Some(t) = in_window(target, min_insn)
                                && heads.insert(t)
                            {
                                worklist.push(t);
                            }
                            break;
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
                            for raw_t in [target, fallthrough] {
                                if heads.len() < A32_JIT_MAX_BLOCKS
                                    && let Some(t) = in_window(raw_t, min_insn)
                                    && heads.insert(t)
                                {
                                    worklist.push(t);
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
            }

            let mut head_to_block: BTreeMap<u32, BlockId> = BTreeMap::new();
            head_to_block.insert(entry, BlockId(0));
            let mut next_id = 1u32;
            for &h in &heads {
                if h != entry {
                    head_to_block.insert(h, BlockId(next_id));
                    next_id += 1;
                }
            }

            // Pass 2: Build disjoint `SmirBlock`s and explicit frontier exit blocks.
            let mut context = LiftContext::new(arch);
            let mut real_blocks: Vec<SmirBlock> = Vec::with_capacity(head_to_block.len());
            let mut exit_blocks: Vec<SmirBlock> = Vec::new();
            let mut exits: HashMap<BlockId, u64> = HashMap::new();
            let mut empty_head_exits: Vec<(BlockId, u64)> = Vec::new();
            let mut exit_by_pc: HashMap<u64, BlockId> = HashMap::new();
            let mut block_insn_counts: HashMap<BlockId, u64> = HashMap::new();
            let mut insn_prefixes: Vec<(u32, u32)> = Vec::new();
            let mut pair_mem_pcs: HashSet<u32> = HashSet::new();
            let mut total_insns = 0usize;
            let mut max_end_u64 = u64::from(entry);

            let mut get_or_add_exit = |target_pc: u64| -> BlockId {
                if let Some(&id) = exit_by_pc.get(&target_pc) {
                    return id;
                }
                let id = BlockId(next_id);
                next_id += 1;
                let mut blk = SmirBlock::new(id, target_pc);
                blk.set_terminator(Terminator::Return { values: Vec::new() });
                exit_blocks.push(blk);
                exits.insert(id, target_pc);
                exit_by_pc.insert(target_pc, id);
                id
            };

            let heads_vec: Vec<u32> = head_to_block.keys().copied().collect();
            for (h_idx, &head) in heads_vec.iter().enumerate() {
                let block_id = head_to_block[&head];
                let next_head_bound = heads_vec
                    .get(h_idx + 1)
                    .map(|&h| u64::from(h))
                    .unwrap_or(window_end_u64);

                let mut ops: Vec<SmirOp> = Vec::new();
                let mut pc = head;
                let mut block_insns = 0u32;
                let mut terminator: Option<Terminator> = None;

                while total_insns < A32_JIT_MAX_INSNS
                    && u64::from(pc) < next_head_bound
                    && in_window(u64::from(pc), min_insn).is_some()
                {
                    let Some((len, lifted, has_pair)) = Self::decode_and_lift_one(
                        &window_bytes,
                        entry,
                        pc,
                        thumb,
                        configured_isa,
                        &mut decoder,
                        &mut a32_lifter,
                        &mut thumb_lifter,
                        &mut context,
                    ) else {
                        break;
                    };
                    if u64::from(pc) + u64::from(len) > next_head_bound {
                        break;
                    }

                    insn_prefixes.push((pc, block_insns));
                    if has_pair {
                        pair_mem_pcs.insert(pc);
                    }
                    block_insns += 1;
                    total_insns += 1;
                    max_end_u64 = max_end_u64.max(u64::from(pc) + u64::from(len));
                    let next_pc_u32 = pc.wrapping_add(len);
                    ops.extend(lifted.ops);

                    match lifted.control_flow {
                        ControlFlow::Fallthrough | ControlFlow::NextInsn => {
                            if u64::from(pc) + u64::from(len) == next_head_bound {
                                let target_bid = head_to_block
                                    .get(&next_pc_u32)
                                    .copied()
                                    .unwrap_or_else(|| get_or_add_exit(u64::from(next_pc_u32)));
                                terminator = Some(Terminator::Branch { target: target_bid });
                                pc = next_pc_u32;
                                break;
                            }
                            pc = next_pc_u32;
                        }
                        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                            let target_bid = u32::try_from(target)
                                .ok()
                                .and_then(|t32| head_to_block.get(&t32).copied())
                                .unwrap_or_else(|| get_or_add_exit(target));
                            terminator = Some(Terminator::Branch { target: target_bid });
                            break;
                        }
                        ControlFlow::CondBranch {
                            cond,
                            target,
                            fallthrough,
                        } => {
                            let cond_v = context.alloc_vreg();
                            ops.push(SmirOp::new(
                                OpId(ops.len() as u16),
                                u64::from(pc),
                                OpKind::TestCondition { dst: cond_v, cond },
                            ));
                            let t_bid = u32::try_from(target)
                                .ok()
                                .and_then(|t32| head_to_block.get(&t32).copied())
                                .unwrap_or_else(|| get_or_add_exit(target));
                            let f_bid = u32::try_from(fallthrough)
                                .ok()
                                .and_then(|t32| head_to_block.get(&t32).copied())
                                .unwrap_or_else(|| get_or_add_exit(fallthrough));
                            terminator = Some(Terminator::CondBranch {
                                cond: cond_v,
                                true_target: t_bid,
                                false_target: f_bid,
                            });
                            break;
                        }
                        ControlFlow::CondBranchReg {
                            cond,
                            taken,
                            not_taken,
                        } => {
                            let t_bid = u32::try_from(taken)
                                .ok()
                                .and_then(|t32| head_to_block.get(&t32).copied())
                                .unwrap_or_else(|| get_or_add_exit(taken));
                            let f_bid = u32::try_from(not_taken)
                                .ok()
                                .and_then(|t32| head_to_block.get(&t32).copied())
                                .unwrap_or_else(|| get_or_add_exit(not_taken));
                            terminator = Some(Terminator::CondBranch {
                                cond,
                                true_target: t_bid,
                                false_target: f_bid,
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
                        ControlFlow::Call { target } => {
                            let cont = get_or_add_exit(u64::from(next_pc_u32));
                            terminator = Some(Terminator::Call {
                                target,
                                args: Vec::new(),
                                continuation: cont,
                            });
                            break;
                        }
                        _ => return None,
                    }
                }

                if block_id == BlockId(0) && block_insns == 0 {
                    return None;
                }
                if block_insns == 0 {
                    // Non-entry block hit a frontier at its first parcel: turn
                    // this BlockId itself into an explicit frontier exit stub!
                    let mut stub = SmirBlock::new(block_id, u64::from(head));
                    stub.set_terminator(Terminator::Return { values: Vec::new() });
                    empty_head_exits.push((block_id, u64::from(head)));
                    real_blocks.push(stub);
                    continue;
                }

                let term = terminator.unwrap_or_else(|| {
                    let exit_bid = get_or_add_exit(u64::from(pc));
                    Terminator::Branch { target: exit_bid }
                });
                for (idx, op) in ops.iter_mut().enumerate() {
                    op.id = OpId(idx as u16);
                }
                block_insn_counts.insert(block_id, u64::from(block_insns));
                real_blocks.push(SmirBlock {
                    id: block_id,
                    guest_pc: u64::from(head),
                    phis: Vec::new(),
                    ops,
                    terminator: term,
                    exec_count: 0,
                });
            }

            drop(get_or_add_exit);
            for (bid, pc_val) in empty_head_exits {
                exits.insert(bid, pc_val);
            }

            let mut blocks = real_blocks;
            blocks.extend(exit_blocks);
            blocks.sort_by_key(|b| b.id.0);
            if blocks.first().map(|b| b.id) != Some(BlockId(0)) || exits.contains_key(&BlockId(0)) {
                return None;
            }

            let mut func = SmirFunction::new(FunctionId(0), BlockId(0), u64::from(entry));
            func.blocks = blocks;
            func.guest_range = (u64::from(entry), max_end_u64);
            func.attrs.yield_backward_edges = true;

            if !host_gate_admits(&func, &exits) {
                return None;
            }

            if std::env::var_os("RAX_JIT_NO_OPT").is_none() {
                let pre_count = func.blocks.len();
                let mut opt_func = func.clone();
                let mut saved_terms: Vec<(usize, Terminator)> = Vec::new();
                for (idx, block) in opt_func.blocks.iter_mut().enumerate() {
                    if !exits.contains_key(&block.id)
                        && block_has_trapping_op(&block.ops)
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
                if ids_intact && host_gate_admits(&opt_func, &exits) {
                    func = opt_func;
                }
            }

            let (backedges, max_slice_insns) =
                compute_backedges_and_max_slice(&func, &exits, &block_insn_counts);

            #[cfg(target_arch = "x86_64")]
            let (exec, entry_offset) = {
                let mut lowerer = Aarch32X86_64Lowerer::new();
                lowerer.set_native_exits(exits);
                lowerer.set_native_exit_edges(backedges);
                lowerer.set_budgeted_native_exit_edges(true);
                lowerer.set_block_insn_counts(block_insn_counts);
                lowerer.set_mem_helpers(true);
                lowerer.set_fast_tlb(true);
                lowerer.set_require_word_aligned_pairs(true);
                let lowered = lowerer.lower_function(&func).ok()?;
                if !lowered.relocations.is_empty() {
                    return None;
                }
                let code = lowerer.finalize().ok()?;
                (ExecMem::new(&code).ok()?, lowered.entry_offset)
            };

            #[cfg(target_arch = "aarch64")]
            let (exec, entry_offset) = {
                use crate::smir::ir::types::OpWidth;
                let mut lowerer = Aarch64Lowerer::new();
                lowerer.set_native_exits(exits);
                lowerer.set_native_exit_edges(backedges);
                lowerer.set_budgeted_native_exit_edges(true);
                lowerer.set_block_insn_counts(block_insn_counts, false);
                lowerer.set_guest_indirect_exits(true);
                lowerer.set_guest_interworking_call_exits(true);
                lowerer.set_guest_call_exits(true);
                lowerer.set_mem_helpers(true);
                lowerer.set_mem_helper_addr_width(OpWidth::W32);
                lowerer.set_fast_tlb(true);
                lowerer.set_require_word_aligned_pairs(true);
                let lowered = lowerer.lower_function(&func).ok()?;
                if !lowered.relocations.is_empty() {
                    return None;
                }
                let code = lowerer.finalize().ok()?;
                (ExecMem::new(&code).ok()?, lowered.entry_offset)
            };

            insn_prefixes.sort_by_key(|&(pc, _)| pc);
            insn_prefixes.dedup_by_key(|entry| entry.0);

            let used_len =
                ((max_end_u64.saturating_sub(u64::from(entry))) as usize).min(window_bytes.len());
            if used_len == 0 {
                return None;
            }
            let source_bytes = window_bytes[..used_len].to_vec();
            let last_byte = max_end_u64.saturating_sub(1);
            let code_pages: Vec<u64> = all_pages
                .into_iter()
                .filter(|&p| p <= (last_byte & !0xfff))
                .collect();
            let end_pc = (max_end_u64.min(u64::from(u32::MAX))) as u32;

            Some(Arc::new(A32MultiRegion {
                key,
                end_pc,
                exec,
                entry_offset,
                max_slice_insns,
                code_pages,
                source_bytes,
                insn_prefixes,
                pair_mem_pcs,
                validated_mmu_gen: AtomicU64::new(self.jit.mmu_gen),
            }))
        }

        #[inline]
        fn marshal_in(&self, state: &mut Aarch64GuestRegs) {
            const NZCV: u32 = 0xf000_0000;
            for (dst, &src) in state.x[..16].iter_mut().zip(&self.cpu.regs) {
                *dst = u64::from(src);
            }
            state.nzcv = u64::from(self.cpu.cpsr.to_u32() & NZCV);
            state.pc = u64::from(self.cpu.regs[15]);
        }

        #[inline]
        fn publish_out(&mut self, state: &Aarch64GuestRegs) {
            const NZCV: u32 = 0xf000_0000;
            const CPSR_T: u32 = 1 << 5;
            for (dst, &src) in self.cpu.regs[..15].iter_mut().zip(&state.x[..15]) {
                *dst = src as u32;
            }
            if state.exit_flags & Aarch64GuestRegs::EXIT_VALID != 0 {
                self.cpu.regs[15] = state.pc as u32;
            }
            let mut cpsr = (self.cpu.cpsr.to_u32() & !NZCV) | ((state.nzcv as u32) & NZCV);
            if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T_VALID != 0 {
                cpsr &= !CPSR_T;
                if state.exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T != 0 {
                    cpsr |= CPSR_T;
                }
            }
            self.cpu.cpsr = Psr::from_u32(cpsr);
        }

        #[inline]
        fn invoke_native(region: &A32MultiRegion, state: &mut Aarch64GuestRegs) {
            #[cfg(target_arch = "x86_64")]
            region.exec.run_aarch64(region.entry_offset, state);
            #[cfg(target_arch = "aarch64")]
            region.exec.run_aarch64_identity(region.entry_offset, state);
        }

        fn run_region_verified(&mut self, region: &A32MultiRegion) -> (u64, Option<A32Exit>, bool) {
            let before = A32VerifySnapshot::capture(&self.cpu);
            let mut undo: Vec<(u32, u8, [u8; 4])> = Vec::new();

            let mut state = self
                .jit
                .guest_regs_pool
                .take()
                .unwrap_or_else(|| Box::new(Aarch64GuestRegs::default()));
            self.marshal_in(&mut state);
            state.load_fn = a32_jit_load::<M> as usize as u64;
            state.store_fn = a32_jit_store::<M> as usize as u64;
            state.read_tlb_ptr = 0;
            state.write_tlb_ptr = 0;
            state.retired_count = 0;
            state.loop_budget = 1;
            state.exit_flags = 0;
            state.exit_reason = 0;

            let mut context = A32JitContext::<M> {
                mem: &mut self.mem as *mut UserA32Memory<M>,
                fault: None,
                fast_tlb: std::ptr::null_mut(),
                code_pages: &self.jit.code_pages as *const HashSet<u64>,
                smc_dirty: &mut self.jit.smc_dirty as *mut bool,
                verify_undo: &mut undo as *mut Vec<(u32, u8, [u8; 4])>,
            };
            state.ctx = (&mut context as *mut A32JitContext<M>) as usize as u64;

            Self::invoke_native(region, &mut state);
            self.jit.native_executions = self.jit.native_executions.wrapping_add(1);

            let fault = context.fault;
            let exit_pc = state.pc as u32;
            let exit_reason = state.exit_reason;
            let mut retired = state.retired_count;
            let align_bail = fault.is_none()
                && exit_reason != Aarch64GuestRegs::EXIT_REASON_BUDGET
                && region.pair_mem_pcs.contains(&exit_pc)
                && (retired == 0 || exit_pc != region.key.pc);
            if fault.is_some() || align_bail {
                retired = retired.saturating_add(region.block_prefix_insns(exit_pc));
            }

            self.publish_out(&state);
            self.jit.guest_regs_pool = Some(state);
            let jit_after = A32VerifySnapshot::capture(&self.cpu);

            // Roll back guest memory writes and restore pre-region CPU state.
            for (va, sz, prev) in undo.into_iter().rev() {
                self.mem
                    .space
                    .write(u64::from(va), &prev[..sz as usize])
                    .expect("RAX_JIT_VERIFY A32 store rollback must succeed");
            }
            before.restore(&mut self.cpu);

            for step_idx in 0..retired {
                let ie = self.step();
                assert!(
                    ie.is_none(),
                    "RAX_JIT_VERIFY A32: interpreter exited early at step {step_idx}/{retired}: {ie:?}"
                );
            }

            let interp_after = A32VerifySnapshot::capture(&self.cpu);
            assert_eq!(
                interp_after, jit_after,
                "RAX_JIT_VERIFY A32 state divergence at entry {:#x} (thumb={}):\n  interp: {:?}\n  jit:    {:?}",
                region.key.pc, region.key.thumb, interp_after, jit_after
            );

            if let Some(f) = fault {
                let fault_exit = A32Exit::Fault(AccessFault::from_memory(f, u64::from(exit_pc)));
                let interp_fault = self.step();
                assert_eq!(
                    interp_fault.as_ref(),
                    Some(&fault_exit),
                    "RAX_JIT_VERIFY A32 fault mismatch at pc={exit_pc:#x}"
                );
                return (retired + 1, Some(fault_exit), false);
            }
            (retired, None, align_bail)
        }

        fn run_fast_chain(
            &mut self,
            initial: Arc<A32MultiRegion>,
            max_insns: u64,
        ) -> (u64, Option<A32Exit>, bool) {
            if a32_jit_verify_enabled() {
                return self.run_region_verified(&initial);
            }

            let mut state = self
                .jit
                .guest_regs_pool
                .take()
                .unwrap_or_else(|| Box::new(Aarch64GuestRegs::default()));
            self.marshal_in(&mut state);
            state.load_fn = a32_jit_load::<M> as usize as u64;
            state.store_fn = a32_jit_store::<M> as usize as u64;
            state.read_tlb_ptr = self.jit.fast_tlb.read_ptr();
            state.write_tlb_ptr = self.jit.fast_tlb.write_ptr();

            let mut context = A32JitContext::<M> {
                mem: &mut self.mem as *mut UserA32Memory<M>,
                fault: None,
                fast_tlb: &mut self.jit.fast_tlb as *mut A32FastTlb,
                code_pages: &self.jit.code_pages as *const HashSet<u64>,
                smc_dirty: &mut self.jit.smc_dirty as *mut bool,
                verify_undo: std::ptr::null_mut(),
            };
            state.ctx = (&mut context as *mut A32JitContext<M>) as usize as u64;

            let mut region = initial;
            let mut cur_thumb = self.cpu.cpsr.t;
            let mut remaining = max_insns;
            let mut total_retired = 0u64;
            let mut hops = 0u32;
            let mut force_step = false;

            loop {
                if remaining < region.max_slice_insns {
                    break;
                }
                let loop_budget =
                    (remaining / region.max_slice_insns).clamp(1, A32_JIT_MAX_LOOP_BUDGET);
                state.retired_count = 0;
                state.loop_budget = loop_budget;
                state.exit_flags = 0;
                state.exit_reason = 0;

                Self::invoke_native(&region, &mut state);
                self.jit.native_executions = self.jit.native_executions.wrapping_add(1);

                let exit_pc = state.pc as u32;
                let exit_flags = state.exit_flags;
                let exit_reason = state.exit_reason;
                if exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T_VALID != 0 {
                    cur_thumb = (exit_flags & Aarch64GuestRegs::EXIT_AARCH32_T) != 0;
                }

                let mut retired = state.retired_count;
                let align_bail = context.fault.is_none()
                    && exit_reason != Aarch64GuestRegs::EXIT_REASON_BUDGET
                    && region.pair_mem_pcs.contains(&exit_pc)
                    && (retired == 0 || exit_pc != region.key.pc);
                if context.fault.is_some() || align_bail {
                    retired = retired.saturating_add(region.block_prefix_insns(exit_pc));
                }
                total_retired = total_retired.saturating_add(retired);
                remaining = remaining.saturating_sub(retired);
                hops += 1;

                if align_bail {
                    force_step = true;
                    break;
                }
                if context.fault.is_some()
                    || (exit_flags & Aarch64GuestRegs::EXIT_VALID) == 0
                    || self.jit.smc_dirty
                    || retired == 0
                    || hops >= A32_JIT_MAX_CHAIN_HOPS
                    || remaining == 0
                {
                    break;
                }

                let next_key = A32JitKey {
                    pc: exit_pc,
                    thumb: cur_thumb,
                    isa: self.configured_isa,
                };
                let Some(next) = self.jit.multi_cache.get(&next_key).cloned() else {
                    break;
                };
                if remaining < next.max_slice_insns || !self.validate_region(&next) {
                    break;
                }
                region = next;
            }

            let fault = context.fault;
            let fault_pc = state.pc as u32;
            self.publish_out(&state);
            self.jit.guest_regs_pool = Some(state);

            if let Some(f) = fault {
                return (
                    total_retired.saturating_add(1),
                    Some(A32Exit::Fault(AccessFault::from_memory(
                        f,
                        u64::from(fault_pc),
                    ))),
                    false,
                );
            }
            (total_retired, None, force_step)
        }

        pub(in crate::user::cpu::arm) fn run_jit_slice(&mut self, budget: u64) -> A32Exit {
            let mut remaining = budget;
            let mut sampled_jump = false;
            let mut force_single_step = false;

            while remaining > 0 {
                self.drain_smc();
                let pc = self.cpu.regs[15];
                let thumb = self.cpu.cpsr.t;
                let isa = self.configured_isa;
                let can_enter_jit = !force_single_step
                    && remaining > 1
                    && !self.cpu.cpsr.in_it_block()
                    && !self.cpu.cpsr.j
                    && self.monitor.address.is_none()
                    && !(0xFFFF_0F60..0xFFFF_1000).contains(&pc)
                    && ((thumb && (pc & 1) == 0) || (!thumb && (pc & 3) == 0));
                force_single_step = false;

                if can_enter_jit && (sampled_jump || remaining == budget) {
                    let key = A32JitKey { pc, thumb, isa };
                    let cold_entry =
                        self.jit.multi_cache.is_empty() && !self.jit.ineligible.contains_key(&key);
                    let region = self.lookup_region(key).or_else(|| {
                        if cold_entry {
                            self.promote_head(key)
                        } else if sampled_jump {
                            self.sample_hot_head(key);
                            self.lookup_region(key)
                        } else {
                            None
                        }
                    });

                    if let Some(region) = region
                        && remaining >= region.max_slice_insns
                    {
                        let (consumed, exit, force_step) = self.run_fast_chain(region, remaining);
                        if let Some(exit) = exit {
                            return exit;
                        }
                        force_single_step = force_step;
                        if consumed > 0 {
                            remaining = remaining.saturating_sub(consumed);
                            let after_pc = self.cpu.regs[15];
                            let after_t = self.cpu.cpsr.t;
                            sampled_jump = after_t != thumb
                                || after_pc <= pc
                                || after_pc > pc.saturating_add(4);
                            continue;
                        }
                    }
                }

                if let Some(exit) = self.step() {
                    return exit;
                }
                remaining -= 1;
                if !self.cpu.cpsr.in_it_block() && !self.cpu.cpsr.j {
                    self.sample_hot_head(A32JitKey { pc, thumb, isa });
                }
                let after_pc = self.cpu.regs[15];
                let after_t = self.cpu.cpsr.t;
                sampled_jump =
                    after_t != thumb || after_pc <= pc || after_pc > pc.saturating_add(4);
            }
            A32Exit::Yield
        }
    }
}

#[cfg(not(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
mod imp {
    use super::super::{A32AddressSpace, A32Exit, A32UserCpu};

    pub(in crate::user::cpu::arm) struct A32UserJit {
        enabled: bool,
    }

    impl A32UserJit {
        pub(in crate::user::cpu::arm) fn new() -> Self {
            Self { enabled: false }
        }
        pub(in crate::user::cpu::arm) fn enabled(&self) -> bool {
            self.enabled
        }
        pub(in crate::user::cpu::arm) fn is_active(&self) -> bool {
            false
        }
        pub(in crate::user::cpu::arm) fn set_enabled(&mut self, enable: bool) {
            self.enabled = enable;
        }
        pub(in crate::user::cpu::arm) fn native_executions(&self) -> u64 {
            0
        }
        pub(in crate::user::cpu::arm) fn cache_entries(&self) -> usize {
            0
        }
        pub(in crate::user::cpu::arm) fn clear_all(&mut self) {}
        pub(in crate::user::cpu::arm) fn invalidate_fast_tlb(&mut self) {}
        pub(in crate::user::cpu::arm) fn invalidate_ranges(&mut self, _ranges: &[(u64, u64)]) {}
    }

    impl<M: A32AddressSpace> A32UserCpu<M> {
        pub(in crate::user::cpu::arm) fn run_jit_slice(&mut self, budget: u64) -> A32Exit {
            (0..budget)
                .find_map(|_| self.step())
                .unwrap_or(A32Exit::Yield)
        }
    }
}

pub(super) use imp::A32UserJit;
