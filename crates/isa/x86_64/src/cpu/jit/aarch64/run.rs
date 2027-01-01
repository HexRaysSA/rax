//! Entry into native regions.

use std::sync::Arc;
use std::sync::atomic::AtomicU32;

use rax_core::sync::kick::kick_bits;
use rax_core::timing;

use super::super::JitRegion;
use super::context::NativeContext;
use crate::cpu::X86_64Vcpu;

/// Stands in for the request bits of a vCPU that already has a request.
static NO_REQUEST: AtomicU32 = AtomicU32::new(0);

impl X86_64Vcpu {
    /// Run `region` until it ends or reaches a backward edge.
    pub(crate) fn jit_run_region_native(&mut self, region: &JitRegion) {
        self.jit_run_region_native_with_budget(region, 1);
    }

    /// Run `region` for at most `iterations` times its longest path without a
    /// backward edge. The caller has to interpret the next instruction, which
    /// also repeats one that has faulted.
    pub(crate) fn jit_run_region_native_with_budget(
        &mut self,
        region: &JitRegion,
        iterations: u64,
    ) {
        let slice = region.max_slice_insns.unwrap_or(1);
        self.jit_run_native(region, None, slice.saturating_mul(iterations.max(1)));
        let _ = self.jit_take_fault();
    }

    /// Run a region of the region table and the regions that it reaches, for at
    /// most `limit` instructions. Nothing runs if its longest path without a
    /// backward edge exceeds the limit. The caller has to deliver a fault with
    /// [`Self::step_or_take_fault`].
    pub(in crate::cpu) fn jit_run_cached_region(&mut self, region: &Arc<JitRegion>, limit: u64) {
        self.jit_run_native(region, Some(region), limit);
    }

    fn jit_run_native(&mut self, region: &JitRegion, cached: Option<&Arc<JitRegion>>, limit: u64) {
        if self.jit_must_verify() {
            self.jit_run_verified(region, cached, limit);
        } else {
            self.jit_enter_native(region, cached, limit);
        }
    }

    /// Run `region` and the regions behind it for at most `limit` instructions.
    /// Nothing runs while the host pointers of the fast TLB are out of date.
    pub(in crate::cpu::jit) fn jit_enter_native(
        &mut self,
        region: &JitRegion,
        cached: Option<&Arc<JitRegion>>,
        mut limit: u64,
    ) {
        if self.kick.begin_direct_stores() & kick_bits::TLB != 0 {
            // Another CPU has possibly found nobody that stores with them. They
            // are dropped before the next instruction.
            self.kick.end_direct_stores();
            return;
        }
        self.jit_enter_region(region);
        self.jit_clear_resume_flag();
        self.materialize_flags();
        let entry = self.regs.rip;
        let counted = self.jit_host.stats.is_some();
        let context = self.jit_host.context.take();
        let mut context = context.unwrap_or_else(|| NativeContext::new(counted));
        let epoch = self.jit_chain_epoch();
        if let Some(stats) = &mut self.jit_host.stats {
            stats.count_entry(context.miss_cause(epoch, entry));
        }
        context.entry_count = self.insn_count;
        context.recorded = 0;
        context.prepare_jump_cache(self, epoch, cached.map(|region| (entry, region)));
        // The first vector instruction gets the vector state.
        self.jit_export_state(&mut context);
        self.jit_prepare_levels(&mut context);

        let mut requests = self.kick.bits_ptr();
        if self.kick.is_pending() {
            // Make progress before the run loop returns to its caller.
            limit = limit.min(region.max_slice_insns.unwrap_or(1));
            requests = &raw const NO_REQUEST;
        }
        let regs = &mut context.regs;
        regs.pc = entry;
        // Regions keep the translation tables and the count in host registers.
        regs.x[25] = regs.read_tlb_ptr;
        regs.x[26] = regs.write_tlb_ptr;
        regs.x[27] = self.insn_count;
        regs.allow_x86_retirement(limit);
        regs.exit_request_ptr = requests as u64;
        regs.ctx = &raw mut *self as u64;

        let started = self.jit_timer();
        let context = Box::into_raw(context);
        // SAFETY: `context` is a valid allocation that this function owns. The
        // region was compiled for the current mode of the vCPU, whose state the
        // context holds. The callbacks use the context and the vCPU through
        // raw pointers, and neither is used here before native code returns.
        // The regions of the jump cache stay alive in the context.
        let mut context = unsafe {
            (*context).ext.runtime_context = context as u64;
            region
                .exec
                .run_x86_region(region.entry_offset, &raw mut (*context).regs);
            Box::from_raw(context)
        };
        self.kick.end_direct_stores();
        debug_assert_eq!(context.ext.vectors_live, 0);

        self.jit_follow_level(&mut context);
        self.jit_import_state(&mut context);
        self.regs.rip = context.regs.pc;
        self.insn_count = context.regs.x[27];
        if let (Some(started), Some(stats)) = (started, &mut self.jit_host.stats) {
            let retired = self.insn_count.wrapping_sub(context.entry_count);
            stats.count_run(entry, retired, context.regs.exit_reason, started.elapsed());
        }
        self.jit_host.recorded_retirement = context.recorded;
        self.jit_look_at_distances(&mut context.ext);
        self.jit_look_at_page_changes(&mut context.regs);
        self.jit_host.context = Some(context);
        self.jit_leave_region();
    }

    /// Publish instructions that a native run has retired, except those that a
    /// callout has published already.
    pub(in crate::cpu) fn jit_publish_retirement(&mut self, retired: u64) {
        let recorded = std::mem::take(&mut self.jit_host.recorded_retirement);
        timing::record_retirement(retired.saturating_sub(recorded));
    }
}
