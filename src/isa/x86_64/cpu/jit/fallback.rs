//! Per-instruction runtime fallback helper and region planner for x86-64 JIT.
//!
//! When a guest region contains an instruction whose required host ISA
//! extension is absent on the running CPU (for example guest AVX-512, AVX10.2,
//! SHA512, SM3, SM4, FMA4, or XOP on an AVX2 host), that individual retirement
//! block is lowered as a state-synced callout to [`rax_jit_exec_fallback_insn`]
//! instead of rejecting the entire region to 100% interpreter execution.

use super::state::X86_NATIVE_RFLAGS_MASK;
use super::*;
use crate::smir::ir::types::{BlockId, VReg, VirtualId};
use crate::smir::ir::{SmirFunction, Terminator};
use std::collections::{HashMap, HashSet};

/// System / long-mode-only operations whose dedicated lowerers assume `CS.L=1`
/// (64-bit operand/descriptor widths or 64-bit-only semantics). In Mode32
/// (`CS.L=0`), a single-instruction region containing only these ops fails
/// closed, while a multi-instruction region delegates just the individual
/// retirement block through `rax_jit_exec_fallback_insn`.
pub(in super::super) fn is_x86_mode32_long_mode_only_system_op(
    kind: &crate::smir::ir::ops::OpKind,
) -> bool {
    use crate::smir::ir::ops::OpKind;
    matches!(
        kind,
        OpKind::AtomicCmpXadd { .. }
            | OpKind::X86CacheMaintenance { .. }
            | OpKind::X86FsGsBase { .. }
            | OpKind::X86SwapGs { .. }
            | OpKind::X86MonitorMwait(..)
            | OpKind::X86WaitPkg(..)
            | OpKind::X86LoadMxcsr { .. }
            | OpKind::X86StoreMxcsr { .. }
            | OpKind::X86Msr(..)
            | OpKind::X86ReadControl { .. }
            | OpKind::X86Smsw(..)
            | OpKind::X86Lmsw(..)
            | OpKind::X86DescriptorTableStore(..)
            | OpKind::X86DescriptorTableLoad(..)
            | OpKind::X86Invlpg(..)
            | OpKind::X86Invpcid(..)
            | OpKind::X86SystemSelectorStore(..)
            | OpKind::X86SystemSelectorLoad(..)
            | OpKind::X86SelectorVerify(..)
            | OpKind::X86SelectorQuery(..)
            | OpKind::X86FarJump(..)
            | OpKind::X86FarCall(..)
            | OpKind::X86FarReturn(..)
            | OpKind::X86FastSystemTransfer(..)
            | OpKind::X86WriteControl { .. }
            | OpKind::X86ReadDebug { .. }
            | OpKind::X86WriteDebug { .. }
    )
}

/// Whether strict whole-region host-feature rejection is enabled by default
/// (`RAX_JIT_STRICT_HOST=1`).
pub(in super::super) fn jit_strict_host_enabled() -> bool {
    std::env::var_os("RAX_JIT_STRICT_HOST").is_some()
}

/// Execute exactly one guest instruction at `guest_pc` via the direct
/// interpreter on behalf of a compiled native region.
///
/// Returns:
/// - `1` when the instruction retired cleanly, landed at `expected_next_pc`,
///   and preserved all native mode/MXCSR/RFLAGS-control/SMC invariants;
/// - `2` when `has_alt != 0`, the instruction retired cleanly, landed at
///   `alt_next_pc`, and preserved all invariants (conditional-branch fallback);
/// - `0` after publishing `gr.exit_pc` when the instruction faulted, yielded a
///   VMM-bound exit, branched elsewhere, modified a source page (SMC),
///   unmasked MXCSR exceptions while mask-dependent native vectors are active,
///   changed paging/mode/segment/non-native RFLAGS bits, set `TF`, set
///   interrupt inhibit, or recorded a pending user trap.
///
/// # Safety
///
/// `gr` must point to the live [`crate::smir::lower::runtime::GuestRegs`] for
/// the owning [`X86_64Vcpu`], and `gr.ctx` must contain that vCPU's address.
pub(in super::super) unsafe extern "C" fn rax_jit_exec_fallback_insn(
    gr: *mut crate::smir::lower::runtime::GuestRegs,
    guest_pc: u64,
    expected_next_pc: u64,
    alt_next_pc: u64,
    has_alt: u64,
) -> u64 {
    // SAFETY: Caller emitted by `X86_64Lowerer::emit_jit_insn_fallback` passes
    // the live `GuestRegs` pointer whose `ctx` points to the active `X86_64Vcpu`.
    let gr = unsafe { &mut *gr };
    let vcpu = unsafe { &mut *(gr.ctx as *mut X86_64Vcpu) };
    let allow_fast_tlb = gr.jit_read_tlb != 0;

    // Sync full GuestRegs -> vcpu before stepping.
    vcpu.regs.rax = gr.gpr[0];
    vcpu.regs.rcx = gr.gpr[1];
    vcpu.regs.rdx = gr.gpr[2];
    vcpu.regs.rbx = gr.gpr[3];
    vcpu.regs.rsp = gr.gpr[4];
    vcpu.regs.rbp = gr.gpr[5];
    vcpu.regs.rsi = gr.gpr[6];
    vcpu.regs.rdi = gr.gpr[7];
    vcpu.regs.r8 = gr.gpr[8];
    vcpu.regs.r9 = gr.gpr[9];
    vcpu.regs.r10 = gr.gpr[10];
    vcpu.regs.r11 = gr.gpr[11];
    vcpu.regs.r12 = gr.gpr[12];
    vcpu.regs.r13 = gr.gpr[13];
    vcpu.regs.r14 = gr.gpr[14];
    vcpu.regs.r15 = gr.gpr[15];
    vcpu.regs.r16 = gr.gpr[16];
    vcpu.regs.r17 = gr.gpr[17];
    vcpu.regs.r18 = gr.gpr[18];
    vcpu.regs.r19 = gr.gpr[19];
    vcpu.regs.r20 = gr.gpr[20];
    vcpu.regs.r21 = gr.gpr[21];
    vcpu.regs.r22 = gr.gpr[22];
    vcpu.regs.r23 = gr.gpr[23];
    vcpu.regs.r24 = gr.gpr[24];
    vcpu.regs.r25 = gr.gpr[25];
    vcpu.regs.r26 = gr.gpr[26];
    vcpu.regs.r27 = gr.gpr[27];
    vcpu.regs.r28 = gr.gpr[28];
    vcpu.regs.r29 = gr.gpr[29];
    vcpu.regs.r30 = gr.gpr[30];
    vcpu.regs.r31 = gr.gpr[31];
    vcpu.regs.rip = guest_pc;
    vcpu.regs.rflags = merge_native_rflags(
        vcpu.regs.rflags,
        gr.rflags,
        gr.ac_flag != 0,
        gr.interrupt_flags,
    );
    vcpu.interrupt_inhibit = gr.interrupt_inhibit != 0;
    vcpu.sregs.fs.base = gr.fs_base;
    vcpu.sregs.gs.base = gr.gs_base;
    vcpu.kernel_gs_base = gr.kernel_gs_base;
    vcpu.tsc_adjust = gr.tsc_adjust;
    vcpu.tsc_aux = gr.tsc_aux;
    vcpu.misc_enable = gr.misc_enable;
    vcpu.pat = gr.pat;
    vcpu.umwait_control = gr.umwait_control;
    vcpu.pkru = gr.pkru;
    vcpu.xcr0 = gr.xcr0;
    vcpu.xgetbv1_value = gr.xgetbv1;
    vcpu.sregs.cr0 = gr.cr0;
    vcpu.sregs.cr2 = gr.cr2;
    vcpu.sregs.cr3 = gr.cr3;
    vcpu.sregs.cr4 = gr.cr4;
    vcpu.sregs.cr8 = gr.cr8;
    vcpu.sregs.efer = gr.efer;
    vcpu.sregs.star = gr.star;
    vcpu.sregs.lstar = gr.lstar;
    vcpu.sregs.cstar = gr.cstar;
    vcpu.sregs.fmask = gr.fmask;
    vcpu.sregs.sysenter_cs = gr.sysenter_cs;
    vcpu.sregs.sysenter_esp = gr.sysenter_esp;
    vcpu.sregs.sysenter_eip = gr.sysenter_eip;
    vcpu.sregs.dr0 = gr.dr0;
    vcpu.sregs.dr1 = gr.dr1;
    vcpu.sregs.dr2 = gr.dr2;
    vcpu.sregs.dr3 = gr.dr3;
    vcpu.sregs.dr6 = gr.dr6;
    vcpu.sregs.dr7 = gr.dr7;
    vcpu.lazy_flags = LazyFlags {
        op: LazyFlagOp::None,
        ..Default::default()
    };

    for index in 0..16 {
        let low = gr.get_zmm(index);
        vcpu.regs.xmm[index] = [low[0], low[1]];
        vcpu.regs.ymm_high[index] = [low[2], low[3]];
        vcpu.regs.zmm_high[index] = [low[4], low[5], low[6], low[7]];
        vcpu.regs.zmm_ext[index] = gr.get_zmm(index + 16);
    }
    vcpu.regs.k = gr.k;
    vcpu.mxcsr = gr.mxcsr;
    vcpu.regs.mm = gr.mm;
    if gr.x87_state_active != 0 {
        vcpu.marshal_x87_environment_from_guest_regs(gr);
    }
    if gr.x87_payload_active != 0 {
        vcpu.marshal_x87_payload_from_guest_regs(gr);
    }
    if gr.retirement_active != 0 {
        vcpu.insn_count = gr.retired_count;
    }

    // Drain SMC before executing: a previous native store may have modified a
    // source page of this region.
    vcpu.drain_smc();
    if vcpu.jit_active_region_stale {
        gr.exit_pc = guest_pc;
        return 0;
    }

    let pre_regs = vcpu.regs.clone();
    let pre_fpu = vcpu.fpu.clone();
    let pre_mxcsr = vcpu.mxcsr;
    let pre_cr0 = vcpu.sregs.cr0;
    let pre_cr2 = vcpu.sregs.cr2;
    let pre_cr3 = vcpu.sregs.cr3;
    let pre_cr4 = vcpu.sregs.cr4;
    let pre_efer = vcpu.sregs.efer;
    let pre_cs_l = vcpu.sregs.cs.l;
    let pre_cs_db = vcpu.sregs.cs.db;
    let pre_cs_base = vcpu.sregs.cs.base;
    let pre_ds = (
        vcpu.sregs.ds.base,
        vcpu.sregs.ds.limit,
        vcpu.sregs.ds.selector,
    );
    let pre_es = (
        vcpu.sregs.es.base,
        vcpu.sregs.es.limit,
        vcpu.sregs.es.selector,
    );
    let pre_ss = (
        vcpu.sregs.ss.base,
        vcpu.sregs.ss.limit,
        vcpu.sregs.ss.db,
        vcpu.sregs.ss.selector,
    );
    let pre_rflags = vcpu.regs.rflags;
    let pre_insn_count = vcpu.insn_count;
    let pre_log_len = vcpu.jit_mem_log.as_ref().map(Vec::len);
    let pre_trace_len = vcpu.jit_mem_trace.as_ref().map(Vec::len);

    vcpu.jit_step_undo_log = vcpu.jit_mem_log.is_some();
    let step_result = vcpu.step();
    vcpu.jit_step_undo_log = false;

    match step_result {
        Ok(None) => {
            vcpu.materialize_flags();
            vcpu.drain_smc();

            for index in 0..16 {
                gr.set_zmm(
                    index,
                    [
                        vcpu.regs.xmm[index][0],
                        vcpu.regs.xmm[index][1],
                        vcpu.regs.ymm_high[index][0],
                        vcpu.regs.ymm_high[index][1],
                        vcpu.regs.zmm_high[index][0],
                        vcpu.regs.zmm_high[index][1],
                        vcpu.regs.zmm_high[index][2],
                        vcpu.regs.zmm_high[index][3],
                    ],
                );
                gr.set_zmm(index + 16, vcpu.regs.zmm_ext[index]);
            }
            gr.k = vcpu.regs.k;
            gr.mxcsr = vcpu.mxcsr;
            gr.mm = vcpu.regs.mm;
            if gr.x87_state_active != 0 {
                vcpu.marshal_x87_environment_to_guest_regs(gr);
            }
            if gr.x87_payload_active != 0 {
                vcpu.marshal_x87_payload_to_guest_regs(gr);
            }
            gr.gpr[0] = vcpu.regs.rax;
            gr.gpr[1] = vcpu.regs.rcx;
            gr.gpr[2] = vcpu.regs.rdx;
            gr.gpr[3] = vcpu.regs.rbx;
            gr.gpr[4] = vcpu.regs.rsp;
            gr.gpr[5] = vcpu.regs.rbp;
            gr.gpr[6] = vcpu.regs.rsi;
            gr.gpr[7] = vcpu.regs.rdi;
            gr.gpr[8] = vcpu.regs.r8;
            gr.gpr[9] = vcpu.regs.r9;
            gr.gpr[10] = vcpu.regs.r10;
            gr.gpr[11] = vcpu.regs.r11;
            gr.gpr[12] = vcpu.regs.r12;
            gr.gpr[13] = vcpu.regs.r13;
            gr.gpr[14] = vcpu.regs.r14;
            gr.gpr[15] = vcpu.regs.r15;
            gr.gpr[16] = vcpu.regs.r16;
            gr.gpr[17] = vcpu.regs.r17;
            gr.gpr[18] = vcpu.regs.r18;
            gr.gpr[19] = vcpu.regs.r19;
            gr.gpr[20] = vcpu.regs.r20;
            gr.gpr[21] = vcpu.regs.r21;
            gr.gpr[22] = vcpu.regs.r22;
            gr.gpr[23] = vcpu.regs.r23;
            gr.gpr[24] = vcpu.regs.r24;
            gr.gpr[25] = vcpu.regs.r25;
            gr.gpr[26] = vcpu.regs.r26;
            gr.gpr[27] = vcpu.regs.r27;
            gr.gpr[28] = vcpu.regs.r28;
            gr.gpr[29] = vcpu.regs.r29;
            gr.gpr[30] = vcpu.regs.r30;
            gr.gpr[31] = vcpu.regs.r31;

            let interrupt_control =
                crate::isa::x86_64::execute::system::X86_INTERRUPT_CONTROL_RFLAGS_MASK;
            gr.rflags = vcpu.regs.rflags & !flags::bits::AC;
            gr.ac_flag = u64::from(vcpu.regs.rflags & flags::bits::AC != 0);
            gr.interrupt_flags = vcpu.regs.rflags & interrupt_control;
            gr.interrupt_inhibit = u64::from(vcpu.interrupt_inhibit);
            gr.fs_base = vcpu.sregs.fs.base;
            gr.gs_base = vcpu.sregs.gs.base;
            gr.cs_base = vcpu.sregs.cs.base;
            gr.ds_base = vcpu.sregs.ds.base;
            gr.es_base = vcpu.sregs.es.base;
            gr.ss_base = vcpu.sregs.ss.base;
            gr.kernel_gs_base = vcpu.kernel_gs_base;
            gr.tsc_adjust = vcpu.tsc_adjust;
            gr.tsc_aux = vcpu.tsc_aux;
            gr.misc_enable = vcpu.misc_enable;
            gr.pat = vcpu.pat;
            gr.umwait_control = vcpu.umwait_control;
            gr.pkru = vcpu.pkru;
            gr.xcr0 = vcpu.xcr0;
            gr.xgetbv1 = vcpu.xgetbv1_value;
            gr.cr0 = vcpu.sregs.cr0;
            gr.cr2 = vcpu.sregs.cr2;
            gr.cr3 = vcpu.sregs.cr3;
            gr.cr4 = vcpu.sregs.cr4;
            gr.cr8 = vcpu.sregs.cr8;
            gr.efer = vcpu.sregs.efer;
            gr.star = vcpu.sregs.star;
            gr.lstar = vcpu.sregs.lstar;
            gr.cstar = vcpu.sregs.cstar;
            gr.fmask = vcpu.sregs.fmask;
            gr.sysenter_cs = vcpu.sregs.sysenter_cs;
            gr.sysenter_esp = vcpu.sregs.sysenter_esp;
            gr.sysenter_eip = vcpu.sregs.sysenter_eip;
            gr.cs_l = u64::from(vcpu.sregs.cs.l);
            gr.tr_type = u64::from(vcpu.sregs.tr.type_ & 0x0F);
            gr.dr0 = vcpu.sregs.dr0;
            gr.dr1 = vcpu.sregs.dr1;
            gr.dr2 = vcpu.sregs.dr2;
            gr.dr3 = vcpu.sregs.dr3;
            gr.dr6 = vcpu.sregs.dr6;
            gr.dr7 = vcpu.sregs.dr7;
            gr.cpl = if vcpu.regs.rflags & flags::bits::VM != 0 {
                3
            } else {
                u64::from(vcpu.sregs.cs.selector & 3)
            };
            gr.apx_enabled = u64::from(vcpu.apx_enabled());
            gr.cpuid_xeon_phi_avx512 = u64::from(vcpu.xeon_phi_avx512_enabled());
            gr.cpuid_vp2intersect = u64::from(vcpu.vp2intersect_enabled());
            gr.cpuid_sse4a = u64::from(vcpu.sse4a_enabled());
            gr.cpuid_tbm = u64::from(vcpu.tbm_enabled());
            gr.cpuid_xop = u64::from(vcpu.xop_enabled());
            if gr.retirement_active != 0 {
                gr.retired_count = vcpu.insn_count;
            }

            let owned_rflags = X86_NATIVE_RFLAGS_MASK | flags::bits::AC | interrupt_control;
            let extra_rflags_changed = (vcpu.regs.rflags ^ pre_rflags) & !owned_rflags != 0;
            let mode_changed = vcpu.sregs.cr0 != pre_cr0
                || vcpu.sregs.cr3 != pre_cr3
                || vcpu.sregs.cr4 != pre_cr4
                || vcpu.sregs.efer != pre_efer
                || vcpu.sregs.cs.l != pre_cs_l
                || vcpu.sregs.cs.db != pre_cs_db
                || vcpu.sregs.cs.base != pre_cs_base
                || (
                    vcpu.sregs.ds.base,
                    vcpu.sregs.ds.limit,
                    vcpu.sregs.ds.selector,
                ) != pre_ds
                || (
                    vcpu.sregs.es.base,
                    vcpu.sregs.es.limit,
                    vcpu.sregs.es.selector,
                ) != pre_es
                || (
                    vcpu.sregs.ss.base,
                    vcpu.sregs.ss.limit,
                    vcpu.sregs.ss.db,
                    vcpu.sregs.ss.selector,
                ) != pre_ss;
            let mxcsr_unsafe = gr.vector_active != 0
                && jit_mxcsr_masks_all_exceptions(pre_mxcsr)
                && !jit_mxcsr_masks_all_exceptions(vcpu.mxcsr);
            let invariants_ok = !vcpu.jit_active_region_stale
                && !extra_rflags_changed
                && !mode_changed
                && !mxcsr_unsafe
                && !vcpu.interrupt_inhibit
                && vcpu.user_trap_pending().is_none()
                && (vcpu.regs.rflags & flags::bits::TF) == 0;

            if invariants_ok && vcpu.regs.rip == expected_next_pc {
                vcpu.refresh_jit_fast_tlb_ptrs(gr, allow_fast_tlb);
                1
            } else if invariants_ok && has_alt != 0 && vcpu.regs.rip == alt_next_pc {
                vcpu.refresh_jit_fast_tlb_ptrs(gr, allow_fast_tlb);
                2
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
        Err(_) => {
            // Fault before instruction retirement: revert any partial side
            // effects and deoptimize cleanly at `guest_pc` so the run loop
            // re-executes the instruction and delivers the exact exception.
            vcpu.regs = pre_regs;
            vcpu.fpu = pre_fpu;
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

/// Plan per-instruction runtime fallback blocks for a lifted x86-64 region
/// when strict native-only compilation failed on the current host.
///
/// Returns `Some(fallback_blocks)` mapping each fallback `BlockId` to its
/// [`crate::smir::lower::x86_64::X86FallbackBlock`] descriptor when:
/// 1. Every failing non-exit block is a self-contained single-instruction
///    retirement block (straight-line `Branch`, conditional trap, or general
///    two-way `CondBranch` without target phis) with no escaping
///    `VReg::Virtual`s and no `OpKind::X86ThreeDNow`.
/// 2. At least one non-exit, non-fallback block has genuine native ops
///    (`!block.ops.is_empty()`), so single-instruction unsupported blocks are
///    not wrapped in unnecessary JIT trampoline overhead.
pub(in super::super) fn plan_x86_fallback_blocks(
    func: &SmirFunction,
    exits: &HashMap<BlockId, u64>,
    allow_mem: bool,
    long_mode: bool,
    mxcsr_masks_all: bool,
    avx10_guest_caps: (bool, bool, bool),
) -> Option<HashMap<BlockId, crate::smir::lower::x86_64::X86FallbackBlock>> {
    use crate::smir::ir::ops::OpKind;
    use crate::smir::lower::runtime::{
        is_native_clobber_safe_excluding, uses_x86_native_mmx_excluding,
        x86_native_mmx_features_supported_excluding, x86_native_mmx_pairs_valid_excluding,
        x86_native_scalar_features_supported_with_sw_excluding,
        x86_native_unmasked_mxcsr_supported, x86_native_vector_mask_independent_excluding,
        x86_native_vector_mode_features_supported_excluding,
        x86_native_vector_state_mode_excluding,
    };
    use crate::smir::lower::x86_64::X86FallbackBlock;

    if !allow_mem {
        return None;
    }

    let block_pcs: HashMap<BlockId, u64> = func.blocks.iter().map(|b| (b.id, b.guest_pc)).collect();
    let block_has_phis: HashMap<BlockId, bool> = func
        .blocks
        .iter()
        .map(|b| (b.id, !b.phis.is_empty()))
        .collect();

    // Map each retirement block to its single source instruction `(pc, next_pc)`.
    let mut sources: HashMap<BlockId, (u64, u64)> = HashMap::new();
    for (&(block_id, pc), insn) in &func.x86_instruction_bytes {
        let len = insn.as_slice().len() as u64;
        if len == 0 {
            return None;
        }
        let next_pc = pc.checked_add(len)?;
        if sources.insert(block_id, (pc, next_pc)).is_some() {
            return None;
        }
    }

    // Track every block in which each `VirtualId` is referenced so we never
    // assign a block with escaping virtuals to the fallback helper.
    let mut virtual_blocks: HashMap<VirtualId, HashSet<BlockId>> = HashMap::new();
    for block in &func.blocks {
        for op in &block.ops {
            for vreg in op.kind.dests().into_iter().chain(op.kind.source_vregs()) {
                if let VReg::Virtual(id) = vreg {
                    virtual_blocks.entry(id).or_default().insert(block.id);
                }
            }
        }
        match &block.terminator {
            Terminator::CondBranch { cond, .. }
            | Terminator::Switch { index: cond, .. }
            | Terminator::IndirectBranch { target: cond, .. } => {
                if let VReg::Virtual(id) = *cond {
                    virtual_blocks.entry(id).or_default().insert(block.id);
                }
            }
            _ => {}
        }
    }

    let empty_exits: HashMap<BlockId, u64> = HashMap::new();
    let mut fallback_blocks: HashMap<BlockId, X86FallbackBlock> = HashMap::new();
    let mut genuine_native_blocks = 0usize;

    for block in &func.blocks {
        if exits.contains_key(&block.id) {
            continue;
        }
        // Check this single block in isolation in O(1) instead of scanning the
        // entire function for every block (O(B^2)). The caller validates the
        // full combined function with `evaluate_native(&eff)` afterwards.
        let mut single_func = SmirFunction::new(func.id, block.id, block.guest_pc);
        single_func.attrs = func.attrs;
        single_func.blocks.push(block.clone());
        if let Some(&(pc, _)) = sources.get(&block.id)
            && let Some(&insn) = func.x86_instruction_bytes.get(&(block.id, pc))
        {
            single_func
                .x86_instruction_bytes
                .insert((block.id, pc), insn);
        }

        let block_clobber_ok = is_native_clobber_safe_excluding(&single_func, &empty_exits, true);
        let block_scalar_ok =
            x86_native_scalar_features_supported_with_sw_excluding(&single_func, &empty_exits);
        let block_vec_mode = x86_native_vector_state_mode_excluding(&single_func, &empty_exits);
        let block_vec_ok = !block_vec_mode.is_active()
            || x86_native_vector_mode_features_supported_excluding(
                &single_func,
                &empty_exits,
                block_vec_mode,
            );
        let block_mxcsr_ok = !block_vec_mode.is_active()
            || mxcsr_masks_all
            || (x86_native_unmasked_mxcsr_supported()
                && x86_native_vector_mask_independent_excluding(&single_func, &empty_exits));
        let block_mmx_ok = (!uses_x86_native_mmx_excluding(&single_func, &empty_exits)
            || x86_native_mmx_features_supported_excluding(&single_func, &empty_exits))
            && x86_native_mmx_pairs_valid_excluding(&single_func, &empty_exits);
        let block_vsib_ok =
            JitRegion::collect_vsib_instructions_excluding(&single_func, &empty_exits).is_some();
        let (avx10_media, avx10_vminmax, avx10_sat_convert) = avx10_guest_caps;
        let block_avx10_ok = !block.ops.iter().any(|op| match &op.kind {
            OpKind::VMinMax { .. } => !avx10_vminmax,
            OpKind::VDotProductExt { .. }
                if matches!(
                    op.x86_hint,
                    Some(crate::smir::ir::ops::X86OpHint::EvexOp { .. })
                ) =>
            {
                !avx10_media
            }
            OpKind::VCvtFpToIntSat { .. } | OpKind::X86ScalarFpToIntSat { .. } => {
                !avx10_sat_convert
            }
            _ => false,
        });

        let block_mode32_ok = long_mode
            || !block
                .ops
                .iter()
                .any(|op| is_x86_mode32_long_mode_only_system_op(&op.kind));

        if block_clobber_ok
            && block_scalar_ok
            && block_vec_ok
            && block_mxcsr_ok
            && block_mmx_ok
            && block_vsib_ok
            && block_avx10_ok
            && block_mode32_ok
        {
            if !block.ops.is_empty() {
                genuine_native_blocks += 1;
            }
            continue;
        }

        // Check whether this single-instruction block can safely execute via
        // `rax_jit_exec_fallback_insn`. Admit straight-line / direct `Branch`,
        // conditional-trap (`CondBranch` where `true_target` is a same-PC trap
        // exit and `false_target` is `next_pc`, e.g. `BOUND`/`INTO`), and
        // general two-way `CondBranch` blocks whose targets have no phis.
        let &(pc, fallthrough_pc) = sources.get(&block.id)?;
        let (expected_next_pc, next_target, alt_target) = match block.terminator {
            Terminator::Branch { target } => {
                let target_pc = block_pcs.get(&target).copied()?;
                (target_pc, target, None)
            }
            Terminator::CondBranch {
                true_target,
                false_target,
                ..
            } if exits.get(&true_target) == Some(&pc)
                && block_pcs.get(&false_target) == Some(&fallthrough_pc) =>
            {
                (fallthrough_pc, false_target, None)
            }
            Terminator::CondBranch {
                true_target,
                false_target,
                ..
            } => {
                let false_pc = block_pcs.get(&false_target).copied()?;
                let true_pc = block_pcs.get(&true_target).copied()?;
                if block_has_phis.get(&true_target).copied().unwrap_or(true) {
                    return None;
                }
                (false_pc, false_target, Some((true_pc, true_target)))
            }
            _ => return None,
        };
        if block.ops.is_empty()
            || !block.phis.is_empty()
            || block_has_phis.get(&next_target).copied().unwrap_or(true)
        {
            return None;
        }
        if pc != block.guest_pc {
            return None;
        }
        if block
            .ops
            .iter()
            .any(|op| op.guest_pc != pc || matches!(op.kind, OpKind::X86ThreeDNow { .. }))
        {
            return None;
        }
        let has_escaping_virtual = block.ops.iter().any(|op| {
            op.kind
                .dests()
                .into_iter()
                .chain(op.kind.source_vregs())
                .any(|vreg| {
                    matches!(vreg, VReg::Virtual(id) if virtual_blocks.get(&id).is_some_and(|s| s.len() > 1))
                })
        });
        if has_escaping_virtual {
            return None;
        }

        fallback_blocks.insert(
            block.id,
            X86FallbackBlock {
                guest_pc: pc,
                next_pc: expected_next_pc,
                next_target,
                alt_target,
            },
        );
    }

    if fallback_blocks.is_empty() || genuine_native_blocks == 0 {
        return None;
    }
    Some(fallback_blocks)
}
