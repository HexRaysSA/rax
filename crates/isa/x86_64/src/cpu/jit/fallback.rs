//! Interpreter callout for one guest instruction of a native region.
//!
//! An instruction without a native lowering on this host is executed by the
//! direct interpreter while its neighbours stay native. `planner` chooses the
//! blocks that call [`rax_jit_exec_fallback_insn`].

use super::decoded::{DecodedCall, Scope};
use super::state::{JIT_TAG_MXCSR_MASKED, X86_NATIVE_RFLAGS_MASK, has_vector_registers};
use super::*;

/// Whether a region needs native code for every instruction by default
/// (`RAX_JIT_STRICT_HOST=1`).
pub(in super::super) fn jit_strict_host_enabled() -> bool {
    std::env::var_os("RAX_JIT_STRICT_HOST").is_some()
}

/// State that native code of the running region was compiled for. A callout
/// that changes it must leave the region.
///
/// A load of a segment register or of a descriptor table does not end the region
/// otherwise. Native code outside of 64-bit mode depends on descriptors through
/// these words of [`GuestRegs`](rax_smir::abi::x86_64::GuestRegs) only, and reads each of them again where it
/// needs it:
///
/// - `ds_base`, `es_base`, `ss_base`, `fs_base` and `gs_base` for the address of
///   an operand, unless `tag` says that the first three are 0,
/// - `cs_base` and `near_target_limit` for a computed target,
/// - `cpl` for a privilege check.
///
/// [`X86_64Vcpu::reload_native_state`] writes all of them behind the callout.
/// What native code contains as a constant is in `tag`: whether the segments are
/// flat, and the default sizes of CS and SS. Helpers read the access rights and
/// the tables themselves in the CPU. Data accesses have no limit, neither here
/// nor in the interpreter.
#[derive(PartialEq, Eq)]
struct CompiledMode {
    control: [u64; 4],
    code_base: u64,
    tag: u64,
    /// An instruction that invalidates translations can put other code behind
    /// itself, and a serializing instruction makes stores of the owner visible.
    code: (u64, u32),
}

impl CompiledMode {
    fn of(vcpu: &X86_64Vcpu) -> Self {
        let sregs = &vcpu.sregs;
        Self {
            control: [sregs.cr0, sregs.cr3, sregs.cr4, sregs.efer],
            code_base: sregs.cs.base,
            // The caller checks MXCSR, which matters only to vector code.
            tag: vcpu.jit_mode_tag() & !JIT_TAG_MXCSR_MASKED,
            code: vcpu.mmu.code_generations(),
        }
    }
}

/// Execute exactly one guest instruction at `guest_pc` via the direct
/// interpreter on behalf of a compiled native region. `decoded` is that
/// instruction, or null if it has to be fetched and decoded.
///
/// Returns:
/// - `1` when the instruction retired cleanly, landed at `expected_next_pc`,
///   and preserved all native mode/MXCSR/RFLAGS-control/SMC invariants;
/// - `2` when `has_alt != 0`, the instruction retired cleanly, landed at
///   `alt_next_pc`, and preserved all invariants (conditional-branch callout);
/// - `0` after publishing `gr.exit_pc` when the instruction faulted, yielded a
///   VMM-bound exit, branched elsewhere, modified a source page (SMC),
///   unmasked MXCSR exceptions while mask-dependent native vectors are active,
///   left an x87 exception pending, for which native MMX instructions do not
///   check, changed the paging, the mode, whether the segments are flat or
///   non-native RFLAGS bits, set `TF`, set interrupt inhibit, or recorded a
///   pending user trap.
///
/// # Safety
///
/// `gr` must point to the live [`rax_smir::abi::x86_64::GuestRegs`] for
/// the owning [`X86_64Vcpu`], and `gr.ctx` must contain that vCPU's address.
/// `decoded` must be null or an instruction of the region with the call, which
/// lives until native code has returned.
pub(in super::super) unsafe extern "C" fn rax_jit_exec_fallback_insn(
    gr: *mut rax_smir::abi::x86_64::GuestRegs,
    guest_pc: u64,
    expected_next_pc: u64,
    alt_next_pc: u64,
    has_alt: u64,
    decoded: *const DecodedCall,
) -> u64 {
    // SAFETY: Caller emitted by `X86_64Lowerer::emit_jit_insn_fallback` passes
    // the live `GuestRegs` pointer whose `ctx` points to the active `X86_64Vcpu`,
    // and `decoded` as described above.
    let (vcpu, gr, decoded) = unsafe {
        let gr = &mut *gr;
        (&mut *(gr.ctx as *mut X86_64Vcpu), gr, decoded.as_ref())
    };
    let next_pcs = (expected_next_pc, (has_alt != 0).then_some(alt_next_pc));
    run_instruction(vcpu, gr, guest_pc, next_pcs, decoded, false)
}

/// Markers of the vector, MMX and x87 registers in the register file.
struct ExtendedRegisters([u64; 5]);

impl ExtendedRegisters {
    fn markers(gr: &mut rax_smir::abi::x86_64::GuestRegs) -> [&mut u64; 5] {
        [
            &mut gr.vector_active,
            &mut gr.xmm_state_active,
            &mut gr.mmx_active,
            &mut gr.x87_state_active,
            &mut gr.x87_payload_active,
        ]
    }

    /// Let the callout for an instruction that does not concern the registers
    /// leave them where they are. The end of the chain stores them.
    fn hide(gr: &mut rax_smir::abi::x86_64::GuestRegs) -> Self {
        Self(Self::markers(gr).map(std::mem::take))
    }

    fn show(self, gr: &mut rax_smir::abi::x86_64::GuestRegs) {
        for (marker, value) in Self::markers(gr).into_iter().zip(self.0) {
            *marker = value;
        }
    }
}

/// Like [`rax_jit_exec_fallback_insn`] for a region of the chain.
///
/// The guest gets the exception of the instruction. The chain also goes on if the
/// instruction branches elsewhere, raises an exception or changes the mode. It
/// ends for changed code, whose regions it can be running.
///
/// # Safety
///
/// As for [`rax_jit_exec_fallback_insn`], and the register file belongs to
/// `jit_run_fast_chain` and has the system registers.
pub(super) unsafe extern "C" fn rax_jit_exec_chained_insn(
    gr: *mut rax_smir::abi::x86_64::GuestRegs,
    guest_pc: u64,
    expected_next_pc: u64,
    alt_next_pc: u64,
    has_alt: u64,
    decoded: *const DecodedCall,
) -> u64 {
    // SAFETY: The contract of the caller.
    let (vcpu, gr, decoded) = unsafe {
        let gr = &mut *gr;
        (&mut *(gr.ctx as *mut X86_64Vcpu), gr, decoded.as_ref())
    };
    if vcpu.mmu.has_smc_dirty() || vcpu.kick.is_pending() {
        gr.exit_pc = guest_pc;
        return 0;
    }
    gr.cr8 = vcpu.task_priority_class();
    let is_extended = decoded
        .is_none_or(|decoded| matches!(decoded.scope(), Scope::Extended | Scope::Everything));
    let hidden = (!is_extended).then(|| ExtendedRegisters::hide(gr));
    let next_pcs = (expected_next_pc, (has_alt != 0).then_some(alt_next_pc));
    let result = run_instruction(vcpu, gr, guest_pc, next_pcs, decoded, true);
    if vcpu.jit_callout_exit.is_some() || vcpu.jit_has_fault() {
        // The end of the chain stores the register file into the CPU.
        vcpu.reload_native_state(gr);
        gr.stack_flags_rflags = vcpu.regs.rflags;
        gr.stack_flags_rflags_valid = 1;
    }
    if let Some(hidden) = hidden {
        hidden.show(gr);
    }
    result
}

/// Body of both callouts. `next_pcs` are the addresses at which native code goes
/// on.
fn run_instruction(
    vcpu: &mut X86_64Vcpu,
    gr: &mut rax_smir::abi::x86_64::GuestRegs,
    guest_pc: u64,
    next_pcs: (u64, Option<u64>),
    decoded: Option<&DecodedCall>,
    in_chain: bool,
) -> u64 {
    let allow_fast_tlb = gr.has_read_tlb();

    vcpu.publish_native_state(gr);
    vcpu.regs.rip = guest_pc;
    vcpu.regs.rflags = merge_native_rflags(
        vcpu.regs.rflags,
        gr.rflags,
        gr.ac_flag != 0,
        gr.interrupt_flags,
    );
    if gr.retirement_active != 0 {
        vcpu.insn_count = gr.retired_count;
    }

    if !in_chain {
        // Drain SMC before executing: a previous native store may have modified a
        // source page of this region.
        vcpu.drain_smc();
        if vcpu.jit_active_region_stale {
            gr.exit_pc = guest_pc;
            return 0;
        }
    }

    // A chain does not repeat the instruction.
    let saved = (!in_chain).then(|| (vcpu.regs.clone(), vcpu.fpu.clone()));
    let pre_rcx = vcpu.regs.rcx;
    let pre_rflags = vcpu.regs.rflags;
    let had_x87_error = vcpu.fpu.has_pending_error();
    let pre_mxcsr = vcpu.mxcsr;
    let pre_cr2 = vcpu.sregs.cr2;
    let pre_mode = CompiledMode::of(vcpu);
    let pre_insn_count = vcpu.insn_count;
    let pre_log_len = vcpu.jit_mem_log.as_ref().map(Vec::len);
    let pre_trace_len = vcpu.jit_mem_trace.as_ref().map(Vec::len);

    vcpu.jit_count_callout(guest_pc);
    vcpu.jit_step_undo_log = vcpu.jit_mem_log.is_some();
    // Nothing has changed the code or the mode since the region was entered.
    let step_result = match decoded {
        Some(call) => call.step(vcpu),
        None => vcpu.step(),
    };
    vcpu.jit_step_undo_log = false;
    let step_result = match step_result {
        Err(error) if in_chain && vcpu.jit_deliver_fault(&error) => Ok(None),
        result => result,
    };

    match step_result {
        Ok(None) => {
            let retired = vcpu.insn_count != pre_insn_count;
            if !retired {
                // The guest has received an exception.
                vcpu.exception_entries = vcpu.exception_entries.wrapping_add(1);
            }
            vcpu.materialize_flags();
            if !in_chain {
                vcpu.drain_smc();
            }
            vcpu.reload_native_state(gr);
            if gr.retirement_active != 0 {
                gr.retired_count = vcpu.insn_count;
            }
            let mut has_shadow = vcpu.interrupt_inhibit;
            if in_chain {
                // The chain ends the shadow behind the next instruction.
                vcpu.load_interrupt_shadow(gr);
                has_shadow = false;
            }

            let owned_rflags = X86_NATIVE_RFLAGS_MASK
                | flags::bits::AC
                | crate::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
            let extra_rflags_changed = (vcpu.regs.rflags ^ pre_rflags) & !owned_rflags != 0;
            // Other masks select other regions of the chain.
            let mxcsr_unsafe = (in_chain || has_vector_registers(gr))
                && jit_mxcsr_masks_all_exceptions(pre_mxcsr)
                && !jit_mxcsr_masks_all_exceptions(vcpu.mxcsr);
            let x87_error_raised = !had_x87_error && vcpu.fpu.has_pending_error();
            let code_changed = in_chain && vcpu.mmu.has_smc_dirty();
            // Whether native code can go on somewhere. A chain chooses its next
            // region with a pending x87 exception in mind.
            let is_undisturbed = !vcpu.jit_active_region_stale
                && !code_changed
                && (in_chain || !x87_error_raised)
                && !has_shadow
                && !vcpu.must_report()
                && (vcpu.regs.rflags & flags::bits::TF) == 0;
            let invariants_ok = is_undisturbed
                && !x87_error_raised
                && !extra_rflags_changed
                && CompiledMode::of(vcpu) == pre_mode
                && !mxcsr_unsafe;

            let rip = vcpu.regs.rip;
            if invariants_ok && rip == next_pcs.0 {
                vcpu.refresh_jit_fast_tlb_ptrs(gr, allow_fast_tlb);
                1
            } else if invariants_ok && next_pcs.1 == Some(rip) {
                vcpu.refresh_jit_fast_tlb_ptrs(gr, allow_fast_tlb);
                2
            } else if in_chain && is_undisturbed {
                if !(invariants_ok && retired) {
                    vcpu.jit_chain.note_changed_state();
                }
                vcpu.refresh_jit_fast_tlb_ptrs(gr, allow_fast_tlb);
                gr.exit_pc = rip;
                0
            } else {
                gr.stack_flags_rflags = vcpu.regs.rflags;
                gr.stack_flags_rflags_valid = 1;
                gr.exit_pc = vcpu.regs.rip;
                0
            }
        }
        Ok(Some(exit)) => {
            vcpu.materialize_flags();
            vcpu.jit_callout_exit = Some(exit);
            if gr.retirement_active != 0 {
                gr.retired_count = vcpu.insn_count;
            }
            gr.exit_pc = vcpu.regs.rip;
            0
        }
        Err(error) if in_chain => {
            // The run loop reports the fault. The attempt has possibly read a
            // device, so the state behind it stays.
            vcpu.materialize_flags();
            vcpu.jit_fault = Some(error);
            gr.retired_count = vcpu.insn_count;
            gr.exit_pc = vcpu.regs.rip;
            0
        }
        Err(_) => {
            // Fault before instruction retirement: revert any partial side
            // effects and deoptimize cleanly at `guest_pc` so the run loop
            // re-executes the instruction and delivers the exact exception.
            let progress = [vcpu.regs.rcx, vcpu.regs.rsi, vcpu.regs.rdi];
            if let Some((regs, fpu)) = saved {
                vcpu.regs = regs;
                vcpu.fpu = fpu;
            }
            if pre_rcx != progress[0] && pre_log_len.is_none() {
                // A repeated string instruction faults with its completed
                // iterations committed. Repeating them could read memory that
                // they have already overwritten.
                [vcpu.regs.rcx, vcpu.regs.rsi, vcpu.regs.rdi] = progress;
                [gr.gpr[1], gr.gpr[6], gr.gpr[7]] = progress;
            }
            vcpu.mxcsr = pre_mxcsr;
            vcpu.sregs.cr2 = pre_cr2;
            vcpu.insn_count = pre_insn_count;
            let _ = vcpu.take_user_trap();
            if let (Some(prev_len), Some(log)) = (pre_log_len, vcpu.jit_mem_log.as_mut()) {
                let extra: Vec<_> = log.drain(prev_len..).collect();
                for (addr, size, old) in extra.into_iter().rev() {
                    let _ = match size {
                        1 => vcpu.mmu.write_u8(addr, old as u8, &vcpu.sregs),
                        2 => vcpu.mmu.write_u16(addr, old as u16, &vcpu.sregs),
                        4 => vcpu.mmu.write_u32(addr, old as u32, &vcpu.sregs),
                        8 => vcpu.mmu.write_u64(addr, old, &vcpu.sregs),
                        _ => Ok(()),
                    };
                }
            }
            if let (Some(prev_len), Some(trace)) = (pre_trace_len, vcpu.jit_mem_trace.as_mut()) {
                trace.truncate(prev_len);
            }
            if gr.retirement_active != 0 {
                gr.retired_count = pre_insn_count;
            }
            gr.exit_pc = guest_pc;
            0
        }
    }
}
