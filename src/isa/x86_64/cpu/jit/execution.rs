use super::*;

impl X86_64Vcpu {
    /// Attempt to JIT-compile and natively execute the hot region at the current
    /// RIP, handing control back to the interpreter at the region's exit.
    /// Returns `Ok(true)` if it ran natively (guest registers updated and RIP
    /// advanced to the exit address — the caller should continue interpreting
    /// from there), or `Ok(false)` if the region is ineligible (caller falls
    /// back to `step()`).
    ///
    /// The region is the CFG reachable from RIP up to "frontier" terminals
    /// (HLT / RET / CALL / indirect / syscall / switch); internal Branch and
    /// CondBranch edges (loop back-edges, if/else) execute natively. Each
    /// frontier block lowers to an exit stub that records its guest PC into
    /// `exit_pc`; the JIT runs UP TO but not THROUGH it, so the interpreter
    /// resumes there and re-executes that block. Eligibility: the entry block
    /// must not itself be a frontier (else there is no native work), every
    /// block must be clobber-safe (writes only architectural registers, with
    /// state-backed lowering for admitted RSP/RBP forms and validated fusions
    /// for selected virtuals), and the region must lower with no unresolved
    /// relocations. An uneliminated virtual
    /// temporary would corrupt a guest GPR under the identity register map.
    ///
    /// CAVEAT: a guest infinite loop with no reachable frontier would spin in
    /// native code uninterruptibly — callers should only invoke this for
    /// regions known to terminate (e.g. promoted hot loops with an exit edge).
    pub fn jit_try_block(&mut self) -> Result<bool> {
        if self.interrupt_inhibit || self.jit_disabled_for_debugger() {
            return Ok(false);
        }

        match self.jit_compile_region()? {
            Some(region) => {
                if std::env::var_os("RAX_JIT_LOG").is_some() {
                    eprintln!(
                        "[JIT] compiled hot region @ {:#x} (regions cached: {})",
                        self.regs.rip,
                        self.jit_region_count()
                    );
                }
                self.jit_run_region(&region);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Compile the hot region at the current RIP into a native [`JitRegion`], or
    /// return `Ok(None)` if it is ineligible (see [`Self::jit_try_block`] for the
    /// eligibility rules). This is the cacheable half — the returned region is
    /// register-state-independent and may be re-run for any later entry to the
    /// same RIP (until the underlying guest code changes; see SMC invalidation).
    pub(in crate::isa::x86_64) fn jit_compile_region(&mut self) -> Result<Option<JitRegion>> {
        if self.jit_disabled_for_debugger() {
            return Ok(None);
        }

        self.jit_compile_region_with_edge_exits(false)
    }

    /// Read the largest contiguous guest-code prefix, up to `max_len`, that is
    /// currently accessible. JIT compilation must not require an entire fixed
    /// lookahead window to be mapped: the lifter can terminate at the readable
    /// boundary and return to the interpreter there.
    ///
    /// Guest prefix readability is monotonic in `len`, so binary search needs
    /// O(log(max_len)) MMU probes and retains the bytes from the largest
    /// successful probe without an additional read.
    pub(super) fn jit_read_lift_window(&mut self, entry: u64, max_len: usize) -> Option<Vec<u8>> {
        let mut readable = 0usize;
        let mut unreadable = max_len;
        let mut best = None;

        // Compilation lookahead is not a retired guest data access. Suppress
        // memory tracing for every probe, as the ordinary instruction-fetch
        // path does around decoder lookahead.
        #[cfg(target_arch = "x86_64")]
        if let Some(bytes) = self.jit_read_plain_lift_window(entry, max_len) {
            return Some(bytes);
        }
        self.mmu.set_fetch_active(true);
        while readable < unreadable {
            let len = readable + (unreadable - readable).div_ceil(2);
            match self.read_bytes(entry, len) {
                Ok(bytes) => {
                    readable = len;
                    best = Some(bytes);
                }
                Err(_) => unreadable = len - 1,
            }
        }
        self.mmu.set_fetch_active(false);

        best
    }

    pub(super) fn jit_backward_native_exit_edges(
        func: &crate::smir::ir::SmirFunction,
        exits: &std::collections::HashMap<BlockId, u64>,
    ) -> std::collections::HashMap<(BlockId, BlockId), u64> {
        use crate::smir::ir::Terminator;
        use std::collections::HashMap;

        let guest_pcs: HashMap<_, _> = func.blocks.iter().map(|b| (b.id, b.guest_pc)).collect();
        let mut edge_exits = HashMap::new();

        for block in &func.blocks {
            if exits.contains_key(&block.id) {
                continue;
            }

            // O2 may merge a forward setup block with a later loop body while
            // retaining the setup block's original `guest_pc`. The terminator
            // is then located after that entry address; classifying against the
            // stale block start misses edges that are backward from the actual
            // branch (and lets a yielded native slice run extra iterations).
            // The final semantic op carries the terminator boundary PC emitted
            // by the lifter and follows the terminator across block merging.
            let terminator_pc = block
                .ops
                .last()
                .map(|op| op.guest_pc)
                .unwrap_or(block.guest_pc);
            let mut add_backward_edge = |target| {
                if exits.contains_key(&target) {
                    return;
                }
                if let Some(&target_pc) = guest_pcs.get(&target) {
                    // A distinct fallthrough block may start at the same guest
                    // PC as the source block's final condition-materialization
                    // op. Equality is backward only for a genuine self-loop.
                    if target_pc < terminator_pc || target == block.id {
                        edge_exits.insert((block.id, target), target_pc);
                    }
                }
            };

            match &block.terminator {
                Terminator::Branch { target } => add_backward_edge(*target),
                Terminator::CondBranch {
                    true_target,
                    false_target,
                    ..
                } => {
                    add_backward_edge(*true_target);
                    add_backward_edge(*false_target);
                }
                Terminator::Switch {
                    targets, default, ..
                } => {
                    for &target in targets {
                        add_backward_edge(target);
                    }
                    add_backward_edge(*default);
                }
                _ => {}
            }
        }

        edge_exits
    }

    /// Execute a (possibly cached) compiled region with the current guest state,
    /// then resume at the recorded exit PC. Marshals guest GPRs+flags and, when
    /// required, the complete vector/opmask state into the native file, runs,
    /// and bridges the result back. The trampoline never loads guest RSP into
    /// hardware RSP; admitted RSP updates occur through `GuestRegs`.
    pub(in crate::isa::x86_64) fn jit_run_region(&mut self, region: &JitRegion) {
        self.jit_run_region_with_budget(region, 1);
    }

    /// Execute a compiled region with an explicit per-invocation backward-edge
    /// iteration budget (`loop_budget >= 1`). Under `RAX_JIT_VERIFY=1`, each
    /// region runs with single-iteration backedge verification (`loop_budget = 1`).
    pub(in crate::isa::x86_64) fn jit_run_region_with_budget(
        &mut self,
        region: &JitRegion,
        loop_budget: u64,
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::sync::OnceLock;
            static VERIFY: OnceLock<bool> = OnceLock::new();
            if *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some()) {
                self.jit_run_region_verified(region);
                return;
            }
            self.jit_run_region_native_with_budget(region, loop_budget);
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.jit_run_region_native_with_budget(region, loop_budget);
        }
    }

    /// Native-only execution of a compiled region (single-iteration backedge budget).
    #[cfg(target_arch = "x86_64")]
    pub(in crate::isa::x86_64) fn jit_run_region_native(
        &mut self,
        region: &JitRegion,
    ) -> (u64, u64) {
        self.jit_run_region_native_with_budget(region, 1)
    }

    /// Allocate one reusable `GuestRegs` frame with all 36 constant runtime
    /// helper function pointers initialized once.
    #[cfg(target_arch = "x86_64")]
    #[cold]
    pub(super) fn new_jit_guest_regs() -> Box<crate::smir::lower::runtime::GuestRegs> {
        let mut gr = Box::new(crate::smir::lower::runtime::GuestRegs::default());
        gr.retirement_active = 1;
        gr.load_fn = rax_jit_mem_load as usize as u64;
        gr.store_fn = rax_jit_mem_store as usize as u64;
        gr.atomic_rmw_fn = rax_jit_mem_atomic_rmw as usize as u64;
        gr.cas_fn = rax_jit_mem_cas as usize as u64;
        gr.vec_load_fn = rax_jit_vec_load as usize as u64;
        gr.vec_store_fn = rax_jit_vec_store as usize as u64;
        gr.pair_load_fn = rax_jit_pair_load as usize as u64;
        gr.pair_store_fn = rax_jit_pair_store as usize as u64;
        gr.cmpccxadd_fn = rax_jit_cmpccxadd as usize as u64;
        gr.io_fn = rax_jit_io as usize as u64;
        gr.enter_fn = rax_jit_enter as usize as u64;
        gr.stack_flags_fn = rax_jit_stack_flags as usize as u64;
        gr.call_fn = rax_jit_call as usize as u64;
        gr.cpuid_fn = rax_jit_cpuid as usize as u64;
        gr.tsc_fn = rax_jit_tsc as usize as u64;
        gr.control_write_fn = rax_jit_write_control as usize as u64;
        gr.control_read_fn = rax_jit_read_cr8 as usize as u64;
        gr.x87_op_fn = rax_jit_x87_op as usize as u64;
        gr.cmpxchg8b16b_fn = rax_jit_cmpxchg8b16b as usize as u64;
        gr.xsave_fn = rax_jit_xsave as usize as u64;
        gr.cache_control_fn = rax_jit_cache_control as usize as u64;
        gr.insn_fallback_fn = rax_jit_exec_fallback_insn as usize as u64;
        gr.string_op_fn = rax_jit_string_op as usize as u64;
        gr.msr_fn = rax_jit_msr as usize as u64;
        gr.pmc_fn = rax_jit_pmc as usize as u64;
        gr.descriptor_store_fn = rax_jit_descriptor_table_store as usize as u64;
        gr.descriptor_load_fn = rax_jit_descriptor_table_load as usize as u64;
        gr.system_selector_fn = rax_jit_system_selector as usize as u64;
        gr.system_selector_load_fn = rax_jit_system_selector_load as usize as u64;
        gr.far_jump_fn = rax_jit_far_jump as usize as u64;
        gr.far_call_fn = rax_jit_far_call as usize as u64;
        gr.far_return_fn = rax_jit_far_return as usize as u64;
        gr.fast_system_transfer_fn = rax_jit_fast_system_transfer as usize as u64;
        gr.cli_fn = rax_jit_cli as usize as u64;
        gr.sti_fn = rax_jit_sti as usize as u64;
        gr.invlpg_fn = rax_jit_invlpg as usize as u64;
        gr.invpcid_fn = rax_jit_invpcid as usize as u64;
        gr
    }

    /// Synchronize MMU data-access controls and inline JIT fast-TLB context,
    /// then arm or clear `gr.jit_read_tlb` / `gr.jit_write_tlb`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(in crate::isa::x86_64) fn refresh_jit_fast_tlb_ptrs(
        &mut self,
        gr: &mut crate::smir::lower::runtime::GuestRegs,
        allow_fast_tlb: bool,
    ) {
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.mmu
            .sync_jit_fast_tlb_context(&self.sregs, self.regs.rflags, self.pkru);
        let enable_read = allow_fast_tlb
            && self.sregs.cs.l
            && !self.mmu.mem_rec_on()
            && (self.mmu.has_flat_translation() || self.mmu.user_tables.is_none())
            && self.jit_mem_trace.is_none();
        gr.jit_read_tlb = if enable_read {
            self.mmu.jit_read_tlb_ptr()
        } else {
            0
        };
        gr.jit_write_tlb = if enable_read
            && self.jit_mem_log.is_none()
            && !crate::vm::memory::reservations::write_watches_active()
        {
            self.mmu.jit_write_tlb_ptr()
        } else {
            0
        };
    }

    /// Native-only execution of a compiled region with an explicit backward-edge
    /// iteration budget (`loop_budget >= 1`).
    #[cfg(target_arch = "x86_64")]
    pub(in crate::isa::x86_64) fn jit_run_fast_chain(
        &mut self,
        first: &JitRegion,
        first_rip: u64,
        mode_tag: u64,
        batch: &mut u64,
        max_hops: usize,
        poll_stride: u64,
    ) -> Option<(bool, bool)> {
        use crate::smir::lower::runtime::GuestRegs;
        use std::sync::OnceLock;

        static VERIFY: OnceLock<bool> = OnceLock::new();
        static TRACE: OnceLock<bool> = OnceLock::new();
        if !self.sregs.cs.l
            || self.apx_enabled()
            || self.mmu.mem_rec_on()
            || self.jit_mem_trace.is_some()
            || self.jit_mem_log.is_some()
            || *VERIFY.get_or_init(|| std::env::var_os("RAX_JIT_VERIFY").is_some())
            || *TRACE.get_or_init(|| std::env::var_os("RAX_JIT_TRACE").is_some())
        {
            return None;
        }
        // The dispatcher validated this region and pins it across the chain.
        debug_assert!(first.fast_chainable);

        self.jit_vsib_resume_pc = None;
        self.materialize_flags();
        let pre_rflags = self.regs.rflags;

        let mut gr = self
            .jit_guest_regs_pool
            .pop()
            .unwrap_or_else(Self::new_jit_guest_regs);
        gr.retired_count = self.insn_count;
        gr.retirement_active = 1;
        gr.ctx = self as *mut X86_64Vcpu as u64;
        gr.stack_flags_rflags_valid = 0;
        gr.x86_vsib_frontier_lane_plus_one = 0;
        gr.x86_vsib_instruction_ordinal = 0;
        gr.io_request = 0;
        gr.vector_active = 0;
        gr.mmx_active = 0;
        gr.x87_state_active = 0;
        gr.x87_payload_active = 0;
        gr.xmm_state_active = 0;
        gr.mxcsr_state_active = 0;
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        gr.pkru = self.pkru;
        gr.cr0 = self.sregs.cr0;
        gr.cr4 = self.sregs.cr4;
        gr.efer = self.sregs.efer;
        gr.cs_l = 1;
        gr.cpl = u64::from(self.sregs.cs.selector & 3);
        gr.apx_enabled = 0;
        gr.gpr[0] = self.regs.rax;
        gr.gpr[1] = self.regs.rcx;
        gr.gpr[2] = self.regs.rdx;
        gr.gpr[3] = self.regs.rbx;
        gr.gpr[4] = self.regs.rsp;
        gr.gpr[5] = self.regs.rbp;
        gr.gpr[6] = self.regs.rsi;
        gr.gpr[7] = self.regs.rdi;
        gr.gpr[8] = self.regs.r8;
        gr.gpr[9] = self.regs.r9;
        gr.gpr[10] = self.regs.r10;
        gr.gpr[11] = self.regs.r11;
        gr.gpr[12] = self.regs.r12;
        gr.gpr[13] = self.regs.r13;
        gr.gpr[14] = self.regs.r14;
        gr.gpr[15] = self.regs.r15;
        gr.rflags = self.regs.rflags & !flags::bits::AC;
        gr.ac_flag = u64::from(self.regs.rflags & flags::bits::AC != 0);
        gr.interrupt_flags = self.regs.rflags
            & crate::isa::x86_64::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
        gr.interrupt_inhibit = 0;

        self.refresh_jit_fast_tlb_ptrs(&mut gr, true);
        gr.exit_request_ptr = self.kick.bits_ptr() as u64;
        let gr_ptr: *mut GuestRegs = &mut *gr;
        let prev_guest_regs = self.jit_active_guest_regs;
        self.jit_active_guest_regs = ActiveGuestRegsPtr::from_ptr(gr_ptr);

        let mut cur_ptr: *const JitRegion = first;
        let mut cur_rip = first_rip;
        let mut deopted_at_current_rip = false;
        let mut missed_chain_target = false;

        for hop in 0..max_hops {
            // SAFETY: `cur_ptr` points to a live `Arc<JitRegion>` pinned inside
            // `self.jit_cache`, which is never mutated during this loop.
            let region = unsafe { &*cur_ptr };
            self.jit_enter_region(region);
            gr.exit_pc = cur_rip;
            gr.loop_budget = JIT_DEFAULT_LOOP_BUDGET;
            let before_insns = gr.retired_count;
            // SAFETY: `gr_ptr` points to the uniquely owned heap `GuestRegs`
            // alive across this synchronous native execution.
            unsafe {
                region.exec.run_ptr(region.entry_offset, gr_ptr);
            }
            self.jit_leave_region();
            let delta = gr.retired_count.wrapping_sub(before_insns);
            *batch = batch.saturating_add(delta);

            if self.jit_callout_exit.is_some()
                || self.user_trap_pending().is_some()
                || self.mmu.has_smc_dirty()
                || self.kick.is_pending()
                || gr.stack_flags_rflags_valid != 0
                || gr.interrupt_inhibit != 0
            {
                break;
            }
            let next_rip = gr.exit_pc;
            if delta == 0 && next_rip == cur_rip {
                deopted_at_current_rip = true;
                break;
            }
            if *batch >= poll_stride || hop + 1 >= max_hops {
                break;
            }
            #[cfg(feature = "debug")]
            if !self.single_step && self.debug_breakpoints.contains(&next_rip) {
                break;
            }
            let Some(next_ptr) = self
                .jit_cache
                .get(&(next_rip, mode_tag))
                .and_then(|entry| entry.as_ref())
                .filter(|r| r.fast_chainable)
                .map(std::sync::Arc::as_ptr)
            else {
                if !self.jit_cache.contains_key(&(next_rip, mode_tag)) {
                    missed_chain_target = true;
                }
                break;
            };
            // SAFETY: `next_ptr` is pinned in `self.jit_cache`, which is unmodified.
            let next_ref = unsafe { &*next_ptr };
            if !self.jit_source_pages_accessible(next_ref) {
                break;
            }
            cur_ptr = next_ptr;
            cur_rip = next_rip;
        }

        self.jit_active_guest_regs = prev_guest_regs;
        self.insn_count = gr.retired_count;
        if self.jit_callout_exit.is_some() {
            self.jit_guest_regs_pool.push(gr);
            self.lazy_flags = LazyFlags {
                op: LazyFlagOp::None,
                ..Default::default()
            };
            return Some((false, false));
        }
        self.regs.rax = gr.gpr[0];
        self.regs.rcx = gr.gpr[1];
        self.regs.rdx = gr.gpr[2];
        self.regs.rbx = gr.gpr[3];
        self.regs.rsp = gr.gpr[4];
        self.regs.rbp = gr.gpr[5];
        self.regs.rsi = gr.gpr[6];
        self.regs.rdi = gr.gpr[7];
        self.regs.r8 = gr.gpr[8];
        self.regs.r9 = gr.gpr[9];
        self.regs.r10 = gr.gpr[10];
        self.regs.r11 = gr.gpr[11];
        self.regs.r12 = gr.gpr[12];
        self.regs.r13 = gr.gpr[13];
        self.regs.r14 = gr.gpr[14];
        self.regs.r15 = gr.gpr[15];
        self.regs.rflags = if gr.stack_flags_rflags_valid == 1 {
            gr.stack_flags_rflags
        } else {
            merge_native_rflags(pre_rflags, gr.rflags, gr.ac_flag != 0, gr.interrupt_flags)
        };
        self.interrupt_inhibit = gr.interrupt_inhibit != 0;
        self.regs.rip = gr.exit_pc;
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..Default::default()
        };
        self.jit_guest_regs_pool.push(gr);
        Some((deopted_at_current_rip, missed_chain_target))
    }

    /// Native-only execution of a compiled region with an explicit backward-edge
    /// iteration budget (`loop_budget >= 1`).
    #[cfg(target_arch = "x86_64")]
    pub(in crate::isa::x86_64) fn jit_run_region_native_with_budget(
        &mut self,
        region: &JitRegion,
        loop_budget: u64,
    ) -> (u64, u64) {
        use crate::smir::lower::runtime::GuestRegs;

        self.jit_vsib_resume_pc = None;
        self.jit_enter_region(region);

        // Crash diagnostic (RAX_JIT_TRACE=1): record the region entry about to run
        // natively and install a SIGSEGV/SIGBUS/SIGILL handler that prints it + the
        // faulting address. Lets a host crash IN native JIT code be traced to the
        // exact guest region. Opt-in, so default runs are untouched.
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            use std::sync::OnceLock;
            use std::sync::atomic::Ordering;
            static TRACE: OnceLock<bool> = OnceLock::new();
            if *TRACE.get_or_init(|| std::env::var_os("RAX_JIT_TRACE").is_some()) {
                // The handler uses POSIX signals; other hosts have no native regions.
                #[cfg(unix)]
                jit_install_crash_handler();
                let (host_base, host_len) = region.exec.mapping_bounds();
                let rip = self.regs.rip;
                JIT_CRASH_SLOT.with(|slot| {
                    slot.entry.store(rip, Ordering::Relaxed);
                    slot.host_base.store(host_base as u64, Ordering::Relaxed);
                    slot.host_len.store(host_len as u64, Ordering::Relaxed);
                });
                static DUMP_AT: OnceLock<Option<u64>> = OnceLock::new();
                let dump_at = *DUMP_AT.get_or_init(|| {
                    std::env::var("RAX_JIT_DUMP")
                        .ok()
                        .and_then(|s| u64::from_str_radix(s.trim_start_matches("0x"), 16).ok())
                });
                if dump_at == Some(self.regs.rip) {
                    static DONE: OnceLock<()> = OnceLock::new();
                    if DONE.set(()).is_ok() {
                        let rip = self.regs.rip;
                        eprintln!("[JIT-DUMP] region {rip:#x}:\n{}", self.jit_dump_region(rip));
                    }
                }
            }
        }

        // The interpreter keeps RFLAGS LAZY: `self.regs.rflags` is stale while a
        // lazy op is pending (the truth lives in `self.lazy_flags`). Materialize
        // it first so the value bridged into the native region is the real
        // architectural RFLAGS (the region's entry may read CF/etc., and the
        // trampoline `popfq`s `gr.rflags`).
        self.materialize_flags();
        // Guest RFLAGS before the region — every bit except the six status flags
        // and DF must be preserved across the native region: admitted operations
        // can change only those fields, and the trampoline's
        // user-mode `popfq`/`pushfq` does NOT round-trip IF/IOPL/etc. (`pushfq`
        // returns the HOST's IF=1), so taking those bits from the native result
        // would spuriously ENABLE guest interrupts mid-boot and crash the kernel.
        let pre_rflags = self.regs.rflags;

        let mut gr = self
            .jit_guest_regs_pool
            .pop()
            .unwrap_or_else(Self::new_jit_guest_regs);
        gr.retired_count = self.insn_count;
        gr.retirement_active = 1;
        gr.ctx = self as *mut X86_64Vcpu as u64;
        // Reset per-invocation output / active markers without zeroing the full
        // 3.5 KiB `GuestRegs` struct or rewriting its 36 constant fn pointers.
        gr.stack_flags_rflags_valid = 0;
        gr.x86_vsib_frontier_lane_plus_one = 0;
        gr.x86_vsib_instruction_ordinal = 0;
        gr.io_request = 0;
        gr.vector_active = 0;
        gr.mmx_active = 0;
        gr.x87_state_active = 0;
        gr.x87_payload_active = 0;
        gr.fs_base = self.sregs.fs.base;
        gr.gs_base = self.sregs.gs.base;
        if !self.sregs.cs.l {
            gr.cs_base = self.sregs.cs.base;
            gr.ds_base = self.sregs.ds.base;
            gr.es_base = self.sregs.es.base;
            gr.ss_base = self.sregs.ss.base;
        }
        gr.pkru = self.pkru;
        gr.cr0 = self.sregs.cr0;
        gr.cr4 = self.sregs.cr4;
        gr.efer = self.sregs.efer;
        gr.cs_l = u64::from(self.sregs.cs.l);
        gr.cpl = if self.regs.rflags & flags::bits::VM != 0 {
            3
        } else {
            u64::from(self.sregs.cs.selector & 3)
        };
        let apx_on = self.apx_enabled();
        gr.apx_enabled = u64::from(apx_on);
        if region.uses_system_state {
            gr.kernel_gs_base = self.kernel_gs_base;
            gr.tsc_adjust = self.tsc_adjust;
            gr.tsc_aux = self.tsc_aux;
            gr.misc_enable = self.misc_enable;
            gr.pat = self.pat;
            gr.umwait_control = self.umwait_control;
            gr.star = self.sregs.star;
            gr.lstar = self.sregs.lstar;
            gr.cstar = self.sregs.cstar;
            gr.fmask = self.sregs.fmask;
            gr.sysenter_cs = self.sregs.sysenter_cs;
            gr.sysenter_esp = self.sregs.sysenter_esp;
            gr.sysenter_eip = self.sregs.sysenter_eip;
            gr.xcr0 = self.xcr0;
            gr.xgetbv1 = self.xgetbv1_value;
            gr.cr2 = self.sregs.cr2;
            gr.cr3 = self.sregs.cr3;
            gr.dr0 = self.sregs.dr0;
            gr.dr1 = self.sregs.dr1;
            gr.dr2 = self.sregs.dr2;
            gr.dr3 = self.sregs.dr3;
            gr.dr6 = self.sregs.dr6;
            gr.dr7 = self.sregs.dr7;
            gr.tr_type = u64::from(self.sregs.tr.type_ & 0x0F);
            gr.cpuid_xeon_phi_avx512 = u64::from(self.xeon_phi_avx512_enabled());
            gr.cpuid_vp2intersect = u64::from(self.vp2intersect_enabled());
            gr.cpuid_sse4a = u64::from(self.sse4a_enabled());
            gr.cpuid_tbm = u64::from(self.tbm_enabled());
            gr.cpuid_xop = u64::from(self.xop_enabled());
        }
        if region.uses_cr8 {
            gr.cr8 = match self.mmu.task_priority() {
                Ok(tpr) => u64::from(tpr >> 4),
                Err(_) => {
                    self.jit_guest_regs_pool.push(gr);
                    self.jit_leave_region();
                    return (0, 0);
                }
            };
        }
        gr.gpr[0] = self.regs.rax;
        gr.gpr[1] = self.regs.rcx;
        gr.gpr[2] = self.regs.rdx;
        gr.gpr[3] = self.regs.rbx;
        gr.gpr[4] = self.regs.rsp;
        gr.gpr[5] = self.regs.rbp;
        gr.gpr[6] = self.regs.rsi;
        gr.gpr[7] = self.regs.rdi;
        gr.gpr[8] = self.regs.r8;
        gr.gpr[9] = self.regs.r9;
        gr.gpr[10] = self.regs.r10;
        gr.gpr[11] = self.regs.r11;
        gr.gpr[12] = self.regs.r12;
        gr.gpr[13] = self.regs.r13;
        gr.gpr[14] = self.regs.r14;
        gr.gpr[15] = self.regs.r15;
        if apx_on || region.uses_system_state {
            gr.gpr[16] = self.regs.r16;
            gr.gpr[17] = self.regs.r17;
            gr.gpr[18] = self.regs.r18;
            gr.gpr[19] = self.regs.r19;
            gr.gpr[20] = self.regs.r20;
            gr.gpr[21] = self.regs.r21;
            gr.gpr[22] = self.regs.r22;
            gr.gpr[23] = self.regs.r23;
            gr.gpr[24] = self.regs.r24;
            gr.gpr[25] = self.regs.r25;
            gr.gpr[26] = self.regs.r26;
            gr.gpr[27] = self.regs.r27;
            gr.gpr[28] = self.regs.r28;
            gr.gpr[29] = self.regs.r29;
            gr.gpr[30] = self.regs.r30;
            gr.gpr[31] = self.regs.r31;
        }
        gr.rflags = self.regs.rflags & !flags::bits::AC;
        gr.ac_flag = u64::from(self.regs.rflags & flags::bits::AC != 0);
        gr.interrupt_flags = self.regs.rflags
            & crate::isa::x86_64::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
        gr.interrupt_inhibit = u64::from(self.interrupt_inhibit);
        gr.exit_pc = self.regs.rip; // fallback (an exit stub overwrites this)
        if region.uses_vector || region.uses_xmm_state || region.uses_fallback_insns {
            for index in 0..16 {
                gr.set_zmm(
                    index,
                    [
                        self.regs.xmm[index][0],
                        self.regs.xmm[index][1],
                        self.regs.ymm_high[index][0],
                        self.regs.ymm_high[index][1],
                        self.regs.zmm_high[index][0],
                        self.regs.zmm_high[index][1],
                        self.regs.zmm_high[index][2],
                        self.regs.zmm_high[index][3],
                    ],
                );
                gr.set_zmm(index + 16, self.regs.zmm_ext[index]);
            }
        }
        if region.uses_vector || region.uses_fallback_insns {
            gr.k = self.regs.k;
        }
        if region.uses_vector {
            gr.vector_active = if region.sse_xmm16_vector_state {
                crate::smir::lower::runtime::X86_VECTOR_STATE_XMM16
            } else if region.avx_ymm16_vector_state {
                crate::smir::lower::runtime::X86_VECTOR_STATE_YMM16
            } else if region.narrow_vector_opmasks {
                crate::smir::lower::runtime::X86_VECTOR_STATE_K16
            } else {
                crate::smir::lower::runtime::X86_VECTOR_STATE_K64
            };
        }
        if region.uses_vector || region.uses_mxcsr_state || region.uses_fallback_insns {
            gr.mxcsr = self.mxcsr;
        }
        gr.xmm_state_active = u64::from(region.uses_xmm_state || region.uses_fallback_insns);
        gr.mxcsr_state_active = u64::from(region.uses_mxcsr_state || region.uses_fallback_insns);
        if region.uses_mmx || region.uses_fallback_insns {
            gr.mm = self.regs.mm;
        }
        if region.uses_mmx {
            gr.mmx_active = 1;
        }
        if region.uses_x87_tag_state
            || region.uses_x87_environment_state
            || region.uses_fallback_insns
        {
            self.marshal_x87_to_jit_entry(&mut gr);
        }

        gr.loop_budget = loop_budget.max(1);
        gr.exit_request_ptr = self.kick.bits_ptr() as u64;
        self.refresh_jit_fast_tlb_ptrs(&mut gr, !region.mutates_paging_controls);
        let gr_ptr: *mut GuestRegs = &mut *gr;
        let prev_guest_regs = self.jit_active_guest_regs;
        self.jit_active_guest_regs = ActiveGuestRegsPtr::from_ptr(gr_ptr);
        // SAFETY: `gr_ptr` points to the uniquely owned heap-allocated
        // `GuestRegs` frame popped from `jit_guest_regs_pool` and alive for
        // the entire synchronous native execution; `jit_active_guest_regs` is
        // restored immediately upon return.
        unsafe {
            region.exec.run_ptr(region.entry_offset, gr_ptr);
        }
        self.jit_active_guest_regs = prev_guest_regs;
        self.insn_count = gr.retired_count;

        // Lift-through-calls: if a call-out bailed (a callee yielded a VMM-bound
        // exit or errored), the helper already synced the vcpu's full
        // architectural state — RIP = exit_pc, complete RFLAGS, all GPRs. Do NOT
        // re-marshal `gr` here: the status-only flag merge below would drop the
        // callee's IF/DF changes. Leave the vcpu exactly as the helper left it
        // (the run loop reads `jit_callout_exit` and returns the stashed exit).
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if self.jit_callout_exit.is_some() {
            self.jit_guest_regs_pool.push(gr);
            self.jit_leave_region();
            self.lazy_flags = LazyFlags {
                op: LazyFlagOp::None,
                ..Default::default()
            };
            return (0, 0);
        }

        // Stateful control instructions and interpreter callouts commit through
        // the marshalled ABI before returning at a precise next-instruction PC.
        if region.uses_system_state {
            self.xcr0 = gr.xcr0;
            self.pkru = gr.pkru;
            self.tsc_adjust = gr.tsc_adjust;
            self.tsc_aux = gr.tsc_aux;
            self.misc_enable = gr.misc_enable;
            self.pat = gr.pat;
            self.umwait_control = gr.umwait_control;
            self.sregs.cr0 = gr.cr0;
            self.sregs.cr2 = gr.cr2;
            self.sregs.cr3 = gr.cr3;
            self.sregs.cr4 = gr.cr4;
            if region.uses_cr8 {
                self.sregs.cr8 = gr.cr8;
                if let Ok(tpr) = self.mmu.task_priority() {
                    self.sregs.cr8 = u64::from(tpr >> 4);
                }
            }
            self.sregs.dr0 = gr.dr0;
            self.sregs.dr1 = gr.dr1;
            self.sregs.dr2 = gr.dr2;
            self.sregs.dr3 = gr.dr3;
            self.sregs.dr6 = gr.dr6;
            self.sregs.dr7 = gr.dr7;
            self.sregs.efer = gr.efer;
            self.sregs.star = gr.star;
            self.sregs.lstar = gr.lstar;
            self.sregs.cstar = gr.cstar;
            self.sregs.fmask = gr.fmask;
            self.sregs.sysenter_cs = gr.sysenter_cs;
            self.sregs.sysenter_esp = gr.sysenter_esp;
            self.sregs.sysenter_eip = gr.sysenter_eip;
            self.sregs.fs.base = gr.fs_base;
            self.sregs.gs.base = gr.gs_base;
            self.kernel_gs_base = gr.kernel_gs_base;
        }

        self.regs.rax = gr.gpr[0];
        self.regs.rcx = gr.gpr[1];
        self.regs.rdx = gr.gpr[2];
        self.regs.rbx = gr.gpr[3];
        self.regs.rsp = gr.gpr[4];
        self.regs.rbp = gr.gpr[5];
        self.regs.rsi = gr.gpr[6];
        self.regs.rdi = gr.gpr[7];
        self.regs.r8 = gr.gpr[8];
        self.regs.r9 = gr.gpr[9];
        self.regs.r10 = gr.gpr[10];
        self.regs.r11 = gr.gpr[11];
        self.regs.r12 = gr.gpr[12];
        self.regs.r13 = gr.gpr[13];
        self.regs.r14 = gr.gpr[14];
        self.regs.r15 = gr.gpr[15];
        if apx_on || region.uses_system_state {
            self.regs.r16 = gr.gpr[16];
            self.regs.r17 = gr.gpr[17];
            self.regs.r18 = gr.gpr[18];
            self.regs.r19 = gr.gpr[19];
            self.regs.r20 = gr.gpr[20];
            self.regs.r21 = gr.gpr[21];
            self.regs.r22 = gr.gpr[22];
            self.regs.r23 = gr.gpr[23];
            self.regs.r24 = gr.gpr[24];
            self.regs.r25 = gr.gpr[25];
            self.regs.r26 = gr.gpr[26];
            self.regs.r27 = gr.gpr[27];
            self.regs.r28 = gr.gpr[28];
            self.regs.r29 = gr.gpr[29];
            self.regs.r30 = gr.gpr[30];
            self.regs.r31 = gr.gpr[31];
        }
        if region.uses_vector || region.uses_xmm_state || region.uses_fallback_insns {
            for index in 0..16 {
                let low = gr.get_zmm(index);
                self.regs.xmm[index] = [low[0], low[1]];
                self.regs.ymm_high[index] = [low[2], low[3]];
                self.regs.zmm_high[index] = [low[4], low[5], low[6], low[7]];
                self.regs.zmm_ext[index] = gr.get_zmm(index + 16);
            }
            if region.uses_vector || region.uses_fallback_insns {
                self.regs.k = gr.k;
            }
        }
        if region.uses_vector || region.uses_mxcsr_state || region.uses_fallback_insns {
            self.mxcsr = gr.mxcsr;
        }
        if region.uses_mmx || region.uses_fallback_insns {
            self.regs.mm = gr.mm;
        }
        if region.uses_x87_tag_state
            || region.uses_x87_environment_state
            || region.uses_fallback_insns
        {
            self.marshal_x87_from_jit_exit(&gr);
        }
        // Merge status flags and DF from the host-safe native image, AC and
        // virtualized interrupt controls from their dedicated shadows, and
        // preserve every other architectural bit from the pre-region value.
        self.regs.rflags = if gr.stack_flags_rflags_valid == 1 {
            gr.stack_flags_rflags
        } else {
            merge_native_rflags(pre_rflags, gr.rflags, gr.ac_flag != 0, gr.interrupt_flags)
        };
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.interrupt_inhibit = gr.interrupt_inhibit != 0;
        self.regs.rip = gr.exit_pc;
        let vsib_guard_deferred = !region.vsib_instructions.is_empty()
            && region
                .vsib_instructions
                .binary_search_by_key(&gr.exit_pc, |&(pc, _)| pc)
                .ok()
                .and_then(|index| {
                    region.vsib_instructions[index]
                        .1
                        .evex_vsib_memory_encoding()
                })
                .is_some_and(|encoding| {
                    gr.cs_l == 0 || (encoding.requires_apx && gr.apx_enabled == 0)
                });
        self.jit_vsib_resume_pc =
            (gr.x86_vsib_frontier_lane_plus_one != 0 || vsib_guard_deferred).then_some(gr.exit_pc);
        // The native region produced fully-materialized RFLAGS. Mark the lazy
        // state as materialized so the interpreter, on resume, reads
        // `self.regs.rflags` (the JIT result) instead of recomputing from a
        // STALE lazy op left over from before the region — the desync that
        // corrupted kernel state across the JIT/interp boundary.
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..Default::default()
        };
        self.jit_leave_region();
        if region.uses_io {
            self.complete_jit_io_request(&mut gr);
        }
        let vsib_ret = (
            gr.x86_vsib_frontier_lane_plus_one,
            gr.x86_vsib_instruction_ordinal,
        );
        self.jit_guest_regs_pool.push(gr);
        vsib_ret
    }

    /// Execute x86-lifted scalar + memory SMIR as AArch64 identity-mapped code.
    /// Legacy x86 GPR encodings map one-to-one onto X0-X15; the AArch64
    /// trampoline keeps its state pointer/link/stack in X28/X30/SP, outside
    /// that guest set.
    #[cfg(target_arch = "aarch64")]
    pub(in crate::isa::x86_64) fn jit_run_region_native(&mut self, region: &JitRegion) {
        self.jit_run_region_native_with_budget(region, 1);
    }

    #[cfg(target_arch = "aarch64")]
    pub(in crate::isa::x86_64) fn jit_run_region_native_with_budget(
        &mut self,
        region: &JitRegion,
        loop_budget: u64,
    ) {
        use crate::smir::lower::runtime::{
            Aarch64GuestRegs, merge_aarch64_nzcv_into_x86_rflags, x86_rflags_to_aarch64_nzcv,
        };

        #[repr(C)]
        struct X86A64LoadRet {
            value: u64,
            ok: u64,
        }

        unsafe extern "C" fn rax_x86_a64_mem_load(
            ctx: *mut X86_64Vcpu,
            addr: u64,
            size: u32,
            signed: u32,
        ) -> X86A64LoadRet {
            let vcpu = unsafe { &mut *ctx };
            let addr = vcpu.jit_normalize_linear(addr);
            if !matches!(size, 1 | 2 | 4 | 8) {
                return X86A64LoadRet { value: 0, ok: 0 };
            }
            if !vcpu
                .mmu
                .read_range_is_plain_ram(addr, size as usize, &vcpu.sregs)
            {
                return X86A64LoadRet { value: 0, ok: 0 };
            }
            let val = match vcpu.read_mem(addr, size as u8) {
                Ok(v) => v,
                Err(_) => return X86A64LoadRet { value: 0, ok: 0 },
            };
            let value = if signed != 0 {
                match size {
                    1 => val as u8 as i8 as i64 as u64,
                    2 => val as u16 as i16 as i64 as u64,
                    4 => val as u32 as i32 as i64 as u64,
                    _ => val,
                }
            } else {
                val
            };
            X86A64LoadRet { value, ok: 1 }
        }

        unsafe extern "C" fn rax_x86_a64_mem_store(
            ctx: *mut X86_64Vcpu,
            addr: u64,
            value: u64,
            size: u32,
        ) -> u64 {
            let vcpu = unsafe { &mut *ctx };
            let addr = vcpu.jit_normalize_linear(addr);
            let Some(last) = (match size {
                1 | 2 | 4 | 8 => addr.checked_add(u64::from(size) - 1),
                _ => None,
            }) else {
                return 0;
            };
            if vcpu.mmu.is_code_page(addr) || vcpu.mmu.is_code_page(last) {
                return 0;
            }
            match vcpu.write_mem(addr, value, size as u8) {
                Ok(()) => 1,
                Err(_) => 0,
            }
        }

        self.jit_enter_region(region);

        // The interpreter defers flag computation. Materialize before exporting
        // CF/ZF/SF/OF into NZCV and retain the complete snapshot so PF/AF and all
        // control/reserved bits survive the four-flag bridge exactly.
        self.materialize_flags();
        let pre_rflags = self.regs.rflags;

        let mut state = Aarch64GuestRegs {
            pc: self.regs.rip,
            x86_retired_count: self.insn_count,
            nzcv: x86_rflags_to_aarch64_nzcv(pre_rflags),
            x86_apx_enabled: u64::from(self.apx_enabled()),
            x86_tbm_enabled: u64::from(self.tbm_enabled()),
            x86_tbm_mode_valid: u64::from(
                self.sregs.cr0 & 1 != 0
                    && self.sregs.cs.l
                    && self.regs.rflags & flags::bits::VM == 0,
            ),
            ctx: (self as *mut X86_64Vcpu) as u64,
            load_fn: rax_x86_a64_mem_load as usize as u64,
            store_fn: rax_x86_a64_mem_store as usize as u64,
            loop_budget: loop_budget.max(1),
            x86_fs_base: self.sregs.fs.base,
            x86_gs_base: self.sregs.gs.base,
            ..Default::default()
        };
        for index in 0_u8..16 {
            state.x[usize::from(index)] = self.get_reg(index, 8);
        }

        region
            .exec
            .run_aarch64_identity(region.entry_offset, &mut state);

        for index in 0_u8..16 {
            self.set_reg(index, state.x[usize::from(index)], 8);
        }
        self.regs.rflags = merge_aarch64_nzcv_into_x86_rflags(pre_rflags, state.nzcv);
        self.regs.rip = state.pc;
        self.insn_count = state.x86_retired_count;
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..Default::default()
        };
        self.jit_leave_region();
    }

    /// Re-lift + optimize the region at `entry` and pretty-print its blocks/ops
    /// for the verify-mode divergence dump.
    pub fn jit_dump_region(&mut self, entry: u64) -> String {
        use crate::smir::ir::memory::MemoryError;
        use crate::smir::ir::types::SourceArch;
        use crate::smir::lift::x86_64::X86_64Lifter;
        use crate::smir::lift::{LiftContext, MemoryReader, SmirLifter};
        use crate::smir::optimize::{OptLevel, optimize_function};

        let Some(lift_mode) = self.jit_execution_mode() else {
            return "<ineligible mode>".to_string();
        };
        let fetch_entry = if self.sregs.cs.l {
            entry
        } else {
            self.segment_linear(self.sregs.cs.base, entry)
        };
        let bytes = match self.jit_read_lift_window(fetch_entry, JIT_LIFT_WINDOW) {
            Some(bytes) => bytes,
            None => return "<unreadable>".to_string(),
        };
        struct Win {
            base: u64,
            bytes: Vec<u8>,
        }
        impl MemoryReader for Win {
            fn read(&self, addr: u64, size: usize) -> core::result::Result<Vec<u8>, MemoryError> {
                let off = addr
                    .checked_sub(self.base)
                    .filter(|&o| (o as usize) < self.bytes.len())
                    .ok_or(MemoryError::OutOfBounds { addr })? as usize;
                let n = (self.bytes.len() - off).min(size);
                Ok(self.bytes[off..off + n].to_vec())
            }
        }
        let reader = Win { base: entry, bytes };
        let mut lifter = X86_64Lifter::strict();
        lifter.set_mode(lift_mode);
        lifter.set_segmented_addressing(self.jit_needs_segmented_addressing());
        lifter.set_stack_width_16(!self.sregs.cs.l && !self.sregs.ss.db);
        lifter.set_interpreter_frontiers(true);
        let mut lctx = LiftContext::new(SourceArch::X86_64);
        let mut func = match lifter.lift_function(entry, &reader, &mut lctx) {
            Ok(f) => f,
            Err(e) => return format!("<lift error: {e:?}>"),
        };
        optimize_function(&mut func, OptLevel::O2);
        let mut s = String::new();
        for b in &func.blocks {
            s.push_str(&format!("  block {:?} @ {:#x}:\n", b.id, b.guest_pc));
            for op in &b.ops {
                s.push_str(&format!("    {:#x}: {:?}\n", op.guest_pc, op.kind));
            }
            s.push_str(&format!("    term: {:?}\n", b.terminator));
        }
        s
    }

    /// Return whether an existing ineligible memo still applies. A clean key has
    /// observed no overlapping code-page write and returns without touching the
    /// MMU. A dirty key compares the exact lift-window snapshot once, eliminating
    /// both the former 16-byte blind suffix and hash-collision false matches.
    pub(in super::super) fn jit_ineligible_unchanged(&mut self, key: (u64, u64)) -> bool {
        if !self.jit_ineligible.contains_key(&key) {
            self.jit_ineligible_dirty.remove(&key);
            return false;
        }
        if !self.jit_ineligible_dirty.remove(&key) {
            return true;
        }

        let linear_entry = if (key.1 & 1) == 0 {
            ((key.0 >> 32).wrapping_add(key.0 & 0xFFFF_FFFF)) & 0xFFFF_FFFF
        } else {
            key.0
        };
        let current = self.jit_code_snapshot(linear_entry);
        if self
            .jit_ineligible
            .get(&key)
            .is_some_and(|saved| saved == &current)
        {
            return true;
        }

        self.jit_ineligible.remove(&key);
        false
    }

    /// Snapshot the exact largest readable prefix used for JIT lifting. An empty
    /// vector is the stable representation of an unreadable entry address.
    pub(in super::super) fn jit_code_snapshot(&mut self, head: u64) -> Vec<u8> {
        self.jit_read_lift_window(head, JIT_LIFT_WINDOW)
            .unwrap_or_default()
    }

    /// Number of distinct regions the JIT has compiled (cache entries that
    /// produced runnable native code). For tests / diagnostics.
    pub fn jit_region_count(&self) -> usize {
        self.jit_cache.values().filter(|v| v.is_some()).count()
    }

    /// Enable/disable JIT of memory-touching regions (Load/Store via MMU helper
    /// calls). For tests; production defaults on unless `RAX_JIT_NO_MEM` is set.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_mem(&mut self, on: bool) {
        self.jit_mem = on;
    }

    /// Enable lift-through-calls for tests. Callouts require the MMU helper path
    /// for the guest return-address push, so enabling calls also enables memory
    /// helpers.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_call(&mut self, on: bool) {
        self.jit_call = on;
        if on {
            self.jit_mem = true;
        }
    }

    /// Require strict whole-region host ISA feature support (disabling
    /// per-instruction runtime fallback helpers). Equivalent to
    /// `RAX_JIT_STRICT_HOST=1`.
    #[cfg(target_arch = "x86_64")]
    pub fn set_jit_strict_host(&mut self, strict: bool) {
        self.jit_strict_host = strict;
    }
}
