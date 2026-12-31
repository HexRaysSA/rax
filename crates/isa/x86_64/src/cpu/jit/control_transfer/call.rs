//! Interpreter callout used by x86-64 lift-through-call JIT regions.

use crate::cpu::jit::admission::jit_default_enabled;
use crate::cpu::jit::state::{
    has_vector_registers, jit_mxcsr_masks_all_exceptions, merge_native_rflags,
};
use crate::cpu::jit::{JIT_DEFAULT_LOOP_BUDGET, JIT_LOOP_INSTRUCTIONS};
use crate::cpu::{LAPIC_POLL_STRIDE, X86_64Vcpu};
use crate::execute::control::near_branch_target;
use crate::flags;
use rax_contracts::VcpuExit;

/// Run the interpreter for a guest near CALL's callee.
///
/// The native caller publishes its live architectural state in `gr`. This
/// helper performs the remaining CALL effect (the 8-byte return-address push),
/// executes the callee in the interpreter, and republishes the post-call state
/// before native execution resumes at `return_pc`.
///
/// Returns `1` after a clean return. Returns `0` and writes `gr.exit_pc` when
/// the stack push faults, the callee yields a VMM-bound exit, interpretation
/// fails, or the callee modifies a source page of the active native region. A
/// push fault or a target that raises #GP leaves guest RSP unchanged and
/// deoptimizes at `call_pc`; active
/// source-page modification preserves completed callee state and resumes at
/// the callee's current guest PC without entering a stale native continuation.
///
/// # Safety
///
/// `gr` must point to the live [`rax_smir::abi::x86_64::GuestRegs`] for
/// the owning [`X86_64Vcpu`], and `gr.ctx` must contain that vCPU's address.
pub(in crate::cpu) unsafe extern "C" fn rax_jit_call(
    gr: *mut rax_smir::abi::x86_64::GuestRegs,
    target_pc: u64,
    return_pc: u64,
    call_pc: u64,
) -> u64 {
    let gr_ptr = gr;
    let gr = unsafe { &mut *gr };
    let vcpu = unsafe { &mut *(gr.ctx as *mut X86_64Vcpu) };
    let allow_fast_tlb = gr.has_read_tlb();
    // The caller was compiled from the pages of this generation. A callee can
    // map others there and flush the TLB without another value in CR3, and a
    // serializing instruction in it can require another comparison.
    let caller_code = vcpu.mmu.code_generations();
    const MAX_JIT_CALL_DEPTH: u8 = 16;

    // Outside 64-bit mode the instruction pointer has 32 bits.
    let wide = vcpu.sregs.cs.l;
    let (target_pc, return_pc) = if wide {
        (target_pc, return_pc)
    } else {
        (target_pc & 0xFFFF_FFFF, return_pc & 0xFFFF_FFFF)
    };

    // Fast in-place callee execution path: when executing in 64-bit mode or
    // with flat 32-bit segments, with the fast TLB armed, scalar-only caller
    // state already synchronized with `vcpu`, and a `fast_chainable` cached
    // callee at `target_pc`, push `return_pc` directly via `jit_write_tlb` and
    // execute up to 128 `fast_chainable` callee hops directly on `gr` with zero
    // GPR/system-reg marshalling or `Arc<JitRegion>` cloning. If the callee
    // returns cleanly to `return_pc`, return `1` immediately; if it stops early
    // (non-chainable nested call, cache miss, SMC dirty, deopt, or budget),
    // fall through into the general slow loop from the exact post-fast-callee
    // state in `gr`.
    let mut fast_already_pushed = false;
    let mut fast_resume_rip = 0u64;
    if (wide || !vcpu.jit_needs_segmented_addressing())
        && !vcpu.apx_enabled()
        && allow_fast_tlb
        && gr.has_write_tlb()
        && gr.retirement_active != 0
        && vcpu.jit_call_depth < MAX_JIT_CALL_DEPTH
        && !vcpu.interrupt_inhibit
        && !gr.inhibits_interrupts()
        && !vcpu.jit_disabled_for_debugger()
        && {
            #[cfg(feature = "debug")]
            {
                vcpu.debug_breakpoints.is_empty()
            }
            #[cfg(not(feature = "debug"))]
            {
                true
            }
        }
        && vcpu.jit_mem_log.is_none()
        && vcpu.jit_mem_trace.is_none()
        && !vcpu.mmu.records_everything()
        && gr.vector_active == 0
        && gr.xmm_state_active == 0
        && gr.mxcsr_state_active == 0
        && gr.mmx_active == 0
        && gr.x87_state_active == 0
        && gr.x87_payload_active == 0
        && gr.stack_flags_rflags_valid == 0
        && gr.cr0 == vcpu.sregs.cr0
        && gr.cr3 == vcpu.sregs.cr3
        && gr.cr4 == vcpu.sregs.cr4
        && gr.efer == vcpu.sregs.efer
        && gr.pkru == vcpu.pkru
        && gr.fs_base == vcpu.sregs.fs.base
        && gr.gs_base == vcpu.sregs.gs.base
        && gr.cr8 == vcpu.sregs.cr8
        && gr.ac_flag == u64::from(vcpu.regs.rflags & flags::bits::AC != 0)
        && vcpu.jit_vsib_resume_pc != Some(target_pc)
    {
        let mode_tag = vcpu.jit_mode_tag();
        let first_candidate = vcpu
            .jit_cache
            .get(&(target_pc, mode_tag))
            .and_then(|entry| entry.as_ref())
            .filter(|r| {
                r.scalar_call_chainable && r.native_block_pcs.binary_search(&return_pc).is_err()
            })
            .map(|r| {
                (
                    std::sync::Arc::as_ptr(r),
                    (!r.fast_chainable).then(|| std::sync::Arc::clone(r)),
                )
            });
        if let Some((first_ptr, first_pin)) = first_candidate {
            // SAFETY: Either `first_pin` holds a live `Arc<JitRegion>` pin (for
            // regions that may call nested `rax_jit_call`) or `fast_chainable`
            // guarantees `vcpu.jit_cache` is never mutated during `run_ptr`.
            let first_ref = unsafe { &*first_ptr };
            let new_rsp = if wide {
                gr.gpr[4].wrapping_sub(8)
            } else {
                u64::from((gr.gpr[4] as u32).wrapping_sub(4))
            };
            // CLAC and STAC in the caller select tables only for native code.
            vcpu.mmu.select_jit_fast_tlb(&vcpu.sregs, vcpu.regs.rflags);
            if vcpu.jit_source_pages_accessible(first_ref)
                && vcpu.mmu.jit_fast_tlb_push(new_rsp, return_pc, wide)
            {
                let pre_cr0 = gr.cr0;
                let pre_cr3 = gr.cr3;
                let pre_efer = gr.efer;
                let pre_cs_l = vcpu.sregs.cs.l;
                let pre_cs_db = vcpu.sregs.cs.db;
                let pre_cs_base = vcpu.sregs.cs.base;
                let pre_ss_db = vcpu.sregs.ss.db;
                let pre_flat = !vcpu.jit_needs_segmented_addressing();
                gr.gpr[4] = new_rsp;
                gr.retired_count = gr.retired_count.wrapping_add(1);
                let mut cur_ptr = first_ptr;
                let mut cur_pin = first_pin;
                let mut cur_rip = target_pc;
                let mut fast_steps = 0u64;
                let caller_loop_end = gr.loop_end;
                vcpu.jit_call_depth += 1;
                for hop in 0..128usize {
                    let had_callouts = cur_pin.is_some();
                    // SAFETY: Either `cur_pin` keeps the `Arc<JitRegion>` alive
                    // across nested callouts, or `fast_chainable` guarantees
                    // `vcpu.jit_cache` is unmodified during `run_ptr`.
                    let region = unsafe { &*cur_ptr };
                    vcpu.jit_enter_region(region);
                    gr.exit_pc = cur_rip;
                    gr.permit_loops(JIT_LOOP_INSTRUCTIONS, vcpu.kick.is_pending());
                    let before_insns = gr.retired_count;
                    // SAFETY: `gr_ptr` is the uniquely-owned live `GuestRegs`.
                    unsafe {
                        region.exec.run_ptr(region.entry_offset_at(cur_rip), gr_ptr);
                    }
                    vcpu.jit_leave_region();
                    // The caller looks for a request at its next loop edge.
                    gr.loop_limit = gr.retired_count;
                    gr.loop_end = caller_loop_end;
                    drop(cur_pin);
                    let delta = gr.retired_count.wrapping_sub(before_insns);
                    fast_steps = fast_steps.saturating_add(delta);

                    // Another CPU can have replaced the code of the caller. The
                    // loop below takes the report.
                    if vcpu.kick.is_pending()
                        || vcpu.mmu.has_smc_dirty()
                        || vcpu.jit_active_region_stale
                        || vcpu.jit_callout_exit.is_some()
                        || vcpu.must_report()
                        || gr.stack_flags_rflags_valid != 0
                        || gr.interrupt_inhibit != 0
                        || (had_callouts
                            && (vcpu.mmu.code_generations() != caller_code
                                || gr.cr0 != pre_cr0
                                || gr.cr3 != pre_cr3
                                || gr.efer != pre_efer
                                || vcpu.sregs.cr0 != pre_cr0
                                || vcpu.sregs.cr3 != pre_cr3
                                || vcpu.sregs.efer != pre_efer
                                || vcpu.sregs.cs.l != pre_cs_l
                                || vcpu.sregs.cs.db != pre_cs_db
                                || vcpu.sregs.cs.base != pre_cs_base
                                || vcpu.sregs.ss.db != pre_ss_db
                                || (!vcpu.jit_needs_segmented_addressing()) != pre_flat
                                || vcpu.jit_mode_tag() != mode_tag))
                    {
                        break;
                    }
                    let next_rip = gr.exit_pc;
                    if next_rip == return_pc && delta > 0 {
                        vcpu.jit_call_depth -= 1;
                        return 1;
                    }
                    if (delta == 0 && next_rip == cur_rip)
                        || fast_steps >= LAPIC_POLL_STRIDE
                        || hop + 1 >= 128
                    {
                        break;
                    }
                    let Some((next_ptr, next_pin)) = vcpu
                        .jit_cache
                        .get(&(next_rip, mode_tag))
                        .and_then(|entry| entry.as_ref())
                        .filter(|r| {
                            r.scalar_call_chainable
                                && r.native_block_pcs.binary_search(&return_pc).is_err()
                        })
                        .map(|r| {
                            (
                                std::sync::Arc::as_ptr(r),
                                (!r.fast_chainable).then(|| std::sync::Arc::clone(r)),
                            )
                        })
                    else {
                        break;
                    };
                    // SAFETY: Either `next_pin` holds the `Arc` or `jit_cache` is unmodified.
                    let next_ref = unsafe { &*next_ptr };
                    if !vcpu.jit_source_pages_accessible(next_ref) {
                        drop(next_pin);
                        break;
                    }
                    cur_ptr = next_ptr;
                    cur_pin = next_pin;
                    cur_rip = next_rip;
                }
                vcpu.jit_call_depth -= 1;
                fast_already_pushed = true;
                fast_resume_rip = gr.exit_pc;
            }
        }
    }

    // The direct callee observes prior native state, and later native reads
    // observe every register write that the callee commits.
    vcpu.publish_native_state(gr);
    vcpu.regs.rflags = merge_native_rflags(
        gr.fixed_rflags,
        gr.rflags,
        gr.ac_flag != 0,
        gr.interrupt_flags,
    );

    let pre_cr0 = vcpu.sregs.cr0;
    let pre_cr3 = vcpu.sregs.cr3;
    let pre_efer = vcpu.sregs.efer;
    let pre_cs_l = vcpu.sregs.cs.l;
    let pre_cs_db = vcpu.sregs.cs.db;
    let pre_cs_base = vcpu.sregs.cs.base;
    let pre_ss_db = vcpu.sregs.ss.db;
    let pre_flat = !vcpu.jit_needs_segmented_addressing();
    let pre_virtual_8086 = vcpu.in_virtual_8086_mode();
    let pre_x87_error = vcpu.fpu.has_pending_error();

    // The target operand, if memory-indirect, has already been read by the
    // lowered MMU helper. The CALL checks the target and pushes its return
    // address then. push64 updates RSP only after a successful write, so both
    // error paths are precise.
    vcpu.mmu.set_data_access_state(vcpu.regs.rflags, vcpu.pkru);
    if gr.retirement_active != 0 {
        vcpu.insn_count = gr.retired_count;
    }
    let prev_step_undo = vcpu.jit_step_undo_log;
    vcpu.jit_step_undo_log = vcpu.jit_mem_log.is_some();
    let (pushed, effective_target) = if fast_already_pushed {
        (true, fast_resume_rip)
    } else {
        let is_64_bit = vcpu.sregs.cs.l;
        match near_branch_target(vcpu, target_pc, if is_64_bit { 8 } else { 4 }) {
            Ok(target) if is_64_bit => (vcpu.push64(return_pc).is_ok(), target),
            Ok(target) => (vcpu.push32(return_pc as u32).is_ok(), target),
            Err(_) => (false, target_pc),
        }
    };
    let mut ok = if pushed {
        if !fast_already_pushed && gr.retirement_active != 0 {
            vcpu.insn_count = vcpu.insn_count.wrapping_add(1);
        }
        vcpu.regs.rip = effective_target;
        1
    } else {
        vcpu.regs.rip = call_pc;
        0
    };

    if ok != 0 {
        // Run the callee to completion. Hot callees execute cached native
        // regions up to `MAX_JIT_CALL_DEPTH` while preserving outer SMC checks
        // and caller `return_pc` stop precision.
        let mut start_time: Option<rax_core::time::Instant> = None;
        let mut steps: u64 = 0;
        let mut next_poll: u64 = LAPIC_POLL_STRIDE;
        let mut sample_cache_miss = true;
        loop {
            // The CALL push or previous callee instruction may have written a
            // source page of the active native region. Drain before recognizing
            // return_pc so CALL $+5 and a final store cannot bypass the stale-
            // region escape. Unrelated code-page writes leave this region live.
            vcpu.drain_smc();
            if vcpu.jit_active_region_stale || vcpu.jit_callout_exit.is_some() || vcpu.must_report()
            {
                ok = 0;
                break;
            }
            if vcpu.regs.rip == return_pc {
                break;
            }
            if steps >= 500_000_000 {
                ok = 0;
                break;
            }
            if steps >= next_poll {
                next_poll = steps.saturating_add(LAPIC_POLL_STRIDE);
                let t0 = *start_time.get_or_insert_with(rax_core::time::Instant::now);
                if vcpu.poll_periodic_housekeeping(&t0) {
                    vcpu.jit_callout_exit = Some(VcpuExit::Hlt);
                    ok = 0;
                    break;
                }
            }
            // Callee JIT fast path: run cached native callee regions when
            // depth/mode/debugger allow and the callee cannot fly past
            // `return_pc` (skipped under outer `RAX_JIT_VERIFY=1` undo logging).
            if vcpu.jit_call_depth < MAX_JIT_CALL_DEPTH
                && !vcpu.interrupt_inhibit
                && !vcpu.jit_disabled_for_debugger()
                && vcpu.jit_mem_log.is_none()
            {
                let rip = vcpu.regs.rip;
                let direct_vsib_restart = vcpu.jit_vsib_resume_pc.take() == Some(rip);
                if !direct_vsib_restart {
                    let key = vcpu.jit_cache_key(rip);
                    if let Some(Some(region)) = vcpu.jit_cache.get(&key).cloned() {
                        if region.native_block_pcs.binary_search(&return_pc).is_err()
                            && vcpu.jit_source_pages_accessible(&region)
                        {
                            let before_insns = vcpu.insn_count;
                            vcpu.jit_call_depth += 1;
                            vcpu.jit_run_region_native_with_budget(
                                &region,
                                JIT_DEFAULT_LOOP_BUDGET,
                            );
                            vcpu.jit_call_depth -= 1;
                            let delta = vcpu.insn_count.wrapping_sub(before_insns);
                            steps = steps.saturating_add(delta.max(1));
                            if vcpu.jit_callout_exit.is_some() || vcpu.must_report() {
                                ok = 0;
                                break;
                            }
                            if delta > 0 {
                                sample_cache_miss = true;
                                continue;
                            }
                            // Immediate entry deopt: fall through to one interpreter step.
                        }
                    } else if sample_cache_miss {
                        // Hot leaf/straight-line callees and native-exit targets
                        // have no internal backedge; sample them so they promote
                        // to native JIT instead of interpreting forever.
                        vcpu.jit_sample_native_exit_target();
                    }
                }
            }
            sample_cache_miss = false;
            steps = steps.saturating_add(1);
            let rip_before = vcpu.regs.rip;
            match vcpu.step() {
                Ok(None) => {
                    if vcpu.must_report() {
                        ok = 0;
                        break;
                    }
                    if vcpu.jit_call_depth < MAX_JIT_CALL_DEPTH
                        && vcpu.jit_mem_log.is_none()
                        && !vcpu.jit_disabled_for_debugger()
                        && vcpu.regs.rip != return_pc
                    {
                        vcpu.jit_sample_backedge_compile_only(rip_before);
                    }
                }
                Ok(Some(exit)) => {
                    vcpu.jit_callout_exit = Some(exit);
                    ok = 0;
                    break;
                }
                Err(_) => {
                    ok = 0;
                    break;
                }
            }
        }
    }
    vcpu.jit_step_undo_log = prev_step_undo;

    // A vector call-through region entered with all SIMD exceptions masked,
    // but its interpreted callee may execute LDMXCSR. Native continuation
    // cannot translate a subsequent host #XM/SIGFPE into a precise guest exit,
    // so deopt at the already-completed CALL's return PC before reloading that
    // MXCSR into native execution. The state synchronization below publishes
    // the callee's complete result and records the exact continuation in
    // `exit_pc`.
    if ok != 0 && has_vector_registers(gr) && !jit_mxcsr_masks_all_exceptions(vcpu.mxcsr) {
        ok = 0;
    }
    // Native MMX instructions after the CALL do not check for an x87 exception
    // that the callee left pending.
    if ok != 0 && !pre_x87_error && vcpu.fpu.has_pending_error() {
        ok = 0;
    }
    if ok != 0 {
        let mode_changed = vcpu.mmu.code_generations() != caller_code
            || vcpu.sregs.cr0 != pre_cr0
            || vcpu.sregs.cr3 != pre_cr3
            || vcpu.sregs.efer != pre_efer
            || vcpu.sregs.cs.l != pre_cs_l
            || vcpu.sregs.cs.db != pre_cs_db
            || vcpu.sregs.cs.base != pre_cs_base
            || vcpu.sregs.ss.db != pre_ss_db
            || (!vcpu.jit_needs_segmented_addressing()) != pre_flat
            || vcpu.in_virtual_8086_mode() != pre_virtual_8086;
        if mode_changed {
            ok = 0;
        }
    }

    // Sync vcpu state back into the marshalled file. Materialize flags first so
    // the native reload or trampoline sees current architectural RFLAGS.
    vcpu.materialize_flags();
    vcpu.reload_native_state(gr);
    if ok == 0 {
        gr.exit_pc = vcpu.regs.rip;
    } else {
        vcpu.refresh_jit_fast_tlb_ptrs(gr, allow_fast_tlb);
    }
    if gr.retirement_active != 0 {
        gr.retired_count = vcpu.insn_count;
    }
    ok
}

/// Lift-through-calls is enabled by default. `RAX_JIT_NO_CALL=1` restores
/// call-as-frontier behavior; the CPU additionally restricts callouts to
/// 64-bit code segments.
pub(in crate::cpu) fn jit_call_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| jit_default_enabled(std::env::var_os("RAX_JIT_NO_CALL").is_some()))
}

/// Whether a region ends at its guest calls and the callee runs behind it, in
/// its own regions. `RAX_JIT_NO_CHAIN=1` runs the callee through
/// [`rax_jit_call`] and keeps the caller in native code.
pub(in crate::cpu) fn jit_chained_calls_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAX_JIT_NO_CHAIN").is_none())
}

/// Whether the x86-64 callout lowerer can resolve this target without an
/// allocator-owned virtual address component.
pub(in crate::cpu::jit) fn jit_call_target_supported(
    target: &rax_smir::ir::CallTarget,
    mem_helpers: bool,
    long_mode: bool,
) -> bool {
    use rax_smir::ir::CallTarget;
    use rax_smir::ir::types::{ArchReg, VReg};

    match target {
        CallTarget::GuestAddr(_) => true,
        CallTarget::Indirect(reg) => {
            matches!(reg, VReg::Arch(ArchReg::X86(x)) if x.gpr_index().is_some())
        }
        CallTarget::IndirectMem(addr) => {
            let _ = long_mode;
            mem_helpers && addr.is_x86_state_backed_shape()
        }
        CallTarget::X86IndirectMemAddr32(addr) => {
            let _ = long_mode;
            mem_helpers && addr.is_x86_addr32_state_backed_shape()
        }
        _ => false,
    }
}
