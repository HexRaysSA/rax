//! Entry into native regions: guest state transfer and resume.

#[cfg(target_arch = "x86_64")]
use super::diagnostics::JIT_CRASH_SLOT;
#[cfg(all(target_arch = "x86_64", unix))]
use super::diagnostics::jit_install_crash_handler;
use super::diagnostics::jit_promotion_log;
use super::*;
#[cfg(target_arch = "x86_64")]
use rax_core::sync::kick::kick_bits;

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
                if jit_promotion_log() {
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

    /// Execute a (possibly cached) compiled region with the current guest state,
    /// then resume at the recorded exit PC. Marshals guest GPRs+flags and, when
    /// required, the complete vector/opmask state into the native file, runs,
    /// and bridges the result back. The trampoline never loads guest RSP into
    /// hardware RSP; admitted RSP updates occur through `GuestRegs`.
    pub(crate) fn jit_run_region(&mut self, region: &JitRegion) {
        self.jit_run_region_with_budget(region, 1);
    }

    /// Execute a compiled region with an explicit per-invocation backward-edge
    /// iteration budget (`loop_budget >= 1`). Under `RAX_JIT_VERIFY=1`, each
    /// region runs with single-iteration backedge verification (`loop_budget = 1`).
    pub(crate) fn jit_run_region_with_budget(&mut self, region: &JitRegion, loop_budget: u64) {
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
    pub(crate) fn jit_run_region_native(&mut self, region: &JitRegion) -> (u64, u64) {
        self.jit_run_region_native_with_budget(region, 1)
    }

    /// Allocate one reusable `GuestRegs` frame with all 36 constant runtime
    /// helper function pointers initialized once.
    #[cfg(target_arch = "x86_64")]
    #[cold]
    pub(super) fn new_jit_guest_regs() -> Box<rax_smir::abi::x86_64::GuestRegs> {
        let mut gr = Box::new(rax_smir::abi::x86_64::GuestRegs::default());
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
    /// then arm or disable `gr.jit_read_tlb` / `gr.jit_write_tlb`.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn refresh_jit_fast_tlb_ptrs(
        &mut self,
        gr: &mut rax_smir::abi::x86_64::GuestRegs,
        allow_fast_tlb: bool,
    ) {
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        gr.tlbs_by_ac = self.prepare_jit_fast_tlbs(self.regs.rflags, self.pkru);
        let enable_read = allow_fast_tlb
            && !self.mmu.mem_rec_on()
            && (self.mmu.has_flat_translation() || self.mmu.user_tables.is_none())
            && self.jit_mem_trace.is_none();
        let enable_write = enable_read
            && self.jit_mem_log.is_none()
            && !rax_memory::reservations::write_watches_active();
        for [read, write] in &mut gr.tlbs_by_ac {
            if !enable_read {
                *read = rax_smir::abi::x86_64::x86_disabled_tlb();
            }
            if !enable_write {
                *write = rax_smir::abi::x86_64::x86_disabled_tlb();
            }
        }
        let current = usize::from(self.regs.rflags & flags::bits::AC != 0);
        [gr.jit_read_tlb, gr.jit_write_tlb] = gr.tlbs_by_ac[current];
    }

    /// Announce to the other CPUs that native code stores through the pointers of
    /// the inline TLB from now on. It does not look at their requests in front of
    /// each store. A CPU that has compiled code in one of these pages then
    /// compares it again until this one has dropped the pointers.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_begin_direct_stores(&mut self) {
        if self.kick.begin_direct_stores() & kick_bits::TLB != 0 {
            // The request of a CPU that has possibly missed the announcement.
            self.kick.take(kick_bits::TLB);
            self.mmu.flush_tlb();
        }
    }

    /// End what [`Self::jit_begin_direct_stores`] has announced, unless other
    /// native code continues behind the helper that has run this one.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn jit_end_direct_stores(&self) {
        if self.jit_active_guest_regs.as_const_ptr().is_null() {
            self.kick.end_direct_stores();
        }
    }

    /// Native-only execution of a compiled region with an explicit backward-edge
    /// iteration budget (`loop_budget >= 1`).
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn jit_run_region_native_with_budget(
        &mut self,
        region: &JitRegion,
        loop_budget: u64,
    ) -> (u64, u64) {
        use rax_smir::abi::x86_64::GuestRegs;

        self.jit_vsib_resume_pc = None;
        // Native MMX instructions do not check for a pending x87 exception.
        // The interpreter raises its #MF. No instruction leaves an exception
        // pending within a region.
        if region.uses_x87_tag_state && self.fpu.has_pending_error() {
            return (0, 0);
        }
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
                        // SAFETY: the region owns a readable mapping of
                        // `host_len` initialized bytes and outlives this block.
                        let code = unsafe { std::slice::from_raw_parts(host_base, host_len) };
                        let hex: String = code.iter().map(|byte| format!("{byte:02x}")).collect();
                        eprintln!("[JIT-DUMP] host code {hex}");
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
        gr.kernel_gs_base = self.kernel_gs_base;
        if region.uses_system_state {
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
        load_native_rflags(&mut gr, self.regs.rflags);
        self.load_interrupt_shadow(&mut gr);
        gr.exit_pc = self.regs.rip; // fallback (an exit stub overwrites this)
        // Only the register classes of the native code move into the region. An
        // interpreter callout exchanges exactly these and finds the others in
        // the CPU (see `state/transfer.rs`).
        if region.uses_vector || region.uses_xmm_state {
            self.load_vector_lanes(&mut gr);
        }
        if region.uses_vector {
            gr.k = self.regs.k;
        }
        gr.vector_active = region.vector_state();
        if region.uses_vector || region.uses_mxcsr_state {
            gr.mxcsr = self.mxcsr;
        }
        gr.xmm_state_active = u64::from(region.uses_xmm_state);
        gr.mxcsr_state_active = u64::from(region.uses_mxcsr_state);
        if region.uses_mmx {
            gr.mm = self.regs.mm;
            gr.mmx_active = 1;
        }
        if region.uses_x87_tag_state || region.uses_x87_environment_state {
            self.marshal_x87_to_jit_entry(&mut gr);
        }

        gr.loop_budget = loop_budget.max(1);
        gr.chain_limit = 0;
        gr.exit_request_ptr = self.kick.bits_ptr() as u64;
        gr.source_checks = self.mmu.native_source_checks();
        self.jit_begin_direct_stores();
        self.refresh_jit_fast_tlb_ptrs(&mut gr, !region.mutates_paging_controls);
        let gr_ptr: *mut GuestRegs = &mut *gr;
        let prev_guest_regs = self.jit_active_guest_regs;
        self.jit_active_guest_regs = ActiveGuestRegsPtr::from_ptr(gr_ptr);
        // SAFETY: `gr_ptr` points to the uniquely owned heap-allocated
        // `GuestRegs` frame popped from `jit_guest_regs_pool` and alive for
        // the entire synchronous native execution; `jit_active_guest_regs` is
        // restored immediately upon return.
        unsafe {
            region
                .exec
                .run_ptr(region.entry_offset_at(self.regs.rip), gr_ptr);
        }
        self.jit_active_guest_regs = prev_guest_regs;
        self.jit_end_direct_stores();
        self.insn_count = gr.retired_count;
        // The code leaves the region behind a serializing instruction that
        // needs this. One that it has not reached does no harm here.
        if region.serializes {
            self.serialize_instructions();
        }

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
        }
        self.sregs.gs.base = gr.gs_base;
        self.kernel_gs_base = gr.kernel_gs_base;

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
        if region.uses_vector || region.uses_xmm_state {
            self.store_vector_lanes(&gr);
        }
        if region.uses_vector {
            self.regs.k = gr.k;
        }
        if region.uses_vector || region.uses_mxcsr_state {
            self.mxcsr = gr.mxcsr;
        }
        if region.uses_mmx {
            self.regs.mm = gr.mm;
        }
        if region.uses_x87_tag_state || region.uses_x87_environment_state {
            self.marshal_x87_from_jit_exit(&gr);
        }
        // Merge status flags and DF from the host-safe native image, AC and
        // virtualized interrupt controls from their dedicated shadows. The
        // region leaves every other bit as it was at the entry or behind the
        // last guest CALL or interpreted instruction.
        self.regs.rflags = if gr.stack_flags_rflags_valid == 1 {
            gr.stack_flags_rflags
        } else {
            merge_native_rflags(
                gr.fixed_rflags,
                gr.rflags,
                gr.ac_flag != 0,
                gr.interrupt_flags,
            )
        };
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.interrupt_inhibit = gr.inhibits_interrupts();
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
                .is_some_and(|encoding| encoding.requires_apx && gr.apx_enabled == 0);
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

    /// Number of distinct regions the JIT has compiled (cache entries that
    /// produced runnable native code). For tests / diagnostics.
    pub fn jit_region_count(&self) -> usize {
        // A region has an entry for each guest PC that it can start at.
        let regions = self.jit_cache.values().flatten();
        let distinct: std::collections::HashSet<_> = regions.map(std::sync::Arc::as_ptr).collect();
        distinct.len()
    }
}
