//! Guest state in the layout of native code.

use std::mem::offset_of;
use std::sync::Arc;

use rax_smir::abi::aarch64::x86_guest::{
    X86A64EnterVectors, X86A64ExtState, merge_mxcsr_status, mxcsr_to_fpcr, rflags_from_regs,
    set_regs_rflags,
};
use rax_smir::abi::aarch64::{A64_FAST_TLB_SIZE, A64FastTlbEntry, Aarch64GuestRegs};
use rax_smir::abi::recent_pages::{RecentPages, RecentPagesTable};
use rax_smir::ir::context::X86X87State;
use rax_smir::lower::aarch64::host_has_afp;
use rax_smir::runtime::page_changes::CHANGES_PER_REPORT;
use rax_smir_interpreter::runtime::X86_ESTIMATE_TABLE;

use super::super::JitRegion;
use super::jump_cache::{ChainEpoch, JumpCaches};
use super::levels::Levels;
use super::{callout, jump_cache, memory};
use crate::cpu::{LazyFlagOp, LazyFlags, X86_64Vcpu};
use crate::flags;

/// Fast TLB of a CPU whose data accesses must all reach the runtime. Native
/// code only reads it.
pub(super) static CLOSED_TLB: RecentPagesTable<[A64FastTlbEntry; A64_FAST_TLB_SIZE]> = {
    let mut table = [A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE];
    let mut index = 0;
    while index < A64_FAST_TLB_SIZE {
        table[index] = A64FastTlbEntry::empty(index);
        index += 1;
    }
    RecentPagesTable {
        recent: RecentPages::EMPTY,
        table,
    }
};

/// Buffers that a vCPU reuses for all of its native regions.
#[repr(C)]
pub(in crate::cpu) struct NativeContext {
    pub(super) regs: Aarch64GuestRegs,
    pub(super) ext: X86A64ExtState,
    /// Instruction count of the vCPU at the current entry.
    pub(super) entry_count: u64,
    /// Instructions of the current entry that the retirement clock has seen.
    pub(super) recorded: u64,
    pub(super) jumps: JumpCaches,
    pub(super) levels: Levels,
}

// Native code finds the extension state at this distance from the registers.
const _: () = assert!(
    offset_of!(NativeContext, ext) - offset_of!(NativeContext, regs) == X86A64ExtState::DISTANCE
);

impl NativeContext {
    /// A context whose helper calls are counted if `counted` is set.
    pub(super) fn new(counted: bool) -> Box<Self> {
        let mut ext = X86A64ExtState::default();
        ext.read_bytes_fn = memory::rax_x86_a64_read_bytes as usize as u64;
        ext.write_bytes_fn = memory::rax_x86_a64_write_bytes as usize as u64;
        ext.probe_bytes_fn = memory::rax_x86_a64_probe_bytes as usize as u64;
        ext.host_address_fn = memory::rax_x86_a64_host_address as usize as u64;
        ext.op_helper_fn = memory::operation_helper(counted);
        ext.estimate_table = X86_ESTIMATE_TABLE.as_ptr() as u64;
        let enter_vectors: X86A64EnterVectors = rax_x86_a64_enter_vectors;
        ext.enter_vectors_fn = enter_vectors as usize as u64;
        ext.find_region_fn = jump_cache::rax_x86_a64_find_region as usize as u64;
        let mut context = Box::new(Self {
            regs: Aarch64GuestRegs {
                load_fn: memory::rax_x86_a64_load as usize as u64,
                store_fn: memory::rax_x86_a64_store as usize as u64,
                insn_fallback_fn: callout::rax_x86_a64_callout as usize as u64,
                page_changes_left: CHANGES_PER_REPORT,
                ..Default::default()
            },
            ext,
            entry_count: 0,
            recorded: 0,
            jumps: JumpCaches::new(),
            levels: Levels::default(),
        });
        // The state points to its parts, which stay in place inside the box.
        context.regs.x86_ext_ptr = &raw const context.ext as u64;
        context
    }

    /// Give native code the jump cache of `epoch`, which is the environment of
    /// `cpu`, and add `region` to it.
    pub(super) fn prepare_jump_cache(
        &mut self,
        cpu: &mut X86_64Vcpu,
        epoch: Option<ChainEpoch>,
        region: Option<(u64, &Arc<JitRegion>)>,
    ) {
        self.jumps
            .select(epoch, &mut |page| cpu.jit_code_address(page));
        self.jumps.enter(region);
        self.ext.jump_table = self.jumps.jump_table();
        self.ext.return_table = self.jumps.return_table();
    }

    /// Why native code did not reach the region at `guest_pc` by itself.
    pub(super) fn miss_cause(&self, epoch: Option<ChainEpoch>, guest_pc: u64) -> &'static str {
        self.jumps.miss_cause(epoch, guest_pc)
    }
}

/// Implements [`X86A64EnterVectors`] for the first vector instruction of a run
/// or behind an instruction of the interpreter.
///
/// # Safety
///
/// `state` is the register state in the [`NativeContext`] of a region that this
/// thread is running.
unsafe extern "C" fn rax_x86_a64_enter_vectors(state: *mut Aarch64GuestRegs) {
    // SAFETY: see the function contract.
    let (cpu, context) = unsafe { running(state) };
    context.ext.vectors_active = 1;
    cpu.jit_export_vectors(context);
    #[cfg(test)]
    {
        cpu.jit_host.vector_entries += 1;
    }
}

/// The vCPU and the context of the native code that called the runtime. The vCPU
/// has the current privilege level and value of RFLAGS.AC.
///
/// # Safety
///
/// `state` is the register state in the [`NativeContext`] of a region that this
/// thread is running, and the caller holds no other reference to the vCPU or the
/// context.
pub(super) unsafe fn running<'a>(
    state: *mut Aarch64GuestRegs,
) -> (&'a mut X86_64Vcpu, &'a mut NativeContext) {
    // SAFETY: the runner passes the state inside its boxed context, stores the
    // context address there and uses neither the context nor the vCPU before
    // native code has returned. Native code holds no Rust references.
    let (cpu, context) = unsafe {
        let ext = (*state).x86_ext_ptr as *const X86A64ExtState;
        let context = (*ext).runtime_context as *mut NativeContext;
        (&mut *((*state).ctx as *mut X86_64Vcpu), &mut *context)
    };
    cpu.jit_follow_level(context);
    cpu.jit_import_alignment_check(&context.regs);
    (cpu, context)
}

/// The general-purpose registers in encoding order.
macro_rules! general_registers {
    ($regs:expr) => {
        [
            $regs.rax, $regs.rcx, $regs.rdx, $regs.rbx, $regs.rsp, $regs.rbp, $regs.rsi, $regs.rdi,
            $regs.r8, $regs.r9, $regs.r10, $regs.r11, $regs.r12, $regs.r13, $regs.r14, $regs.r15,
        ]
    };
}

macro_rules! extended_registers {
    ($regs:expr) => {
        [
            $regs.r16, $regs.r17, $regs.r18, $regs.r19, $regs.r20, $regs.r21, $regs.r22, $regs.r23,
            $regs.r24, $regs.r25, $regs.r26, $regs.r27, $regs.r28, $regs.r29, $regs.r30, $regs.r31,
        ]
    };
}

impl X86_64Vcpu {
    /// Move the guest state that native code owns into its layout besides the
    /// vector state, which native code requests. The flags must be materialized.
    pub(super) fn jit_export_state(&mut self, context: &mut NativeContext) {
        self.jit_export_registers(context);
        context.ext.vectors_active = 0;
        self.jit_export_environment(context);
    }

    /// Move the general-purpose registers and the flags into the layout of native
    /// code. The flags must be materialized.
    pub(super) fn jit_export_registers(&self, context: &mut NativeContext) {
        let NativeContext { regs, ext, .. } = context;
        regs.x[..16].copy_from_slice(&general_registers!(self.regs));
        if self.apx {
            ext.egpr = extended_registers!(self.regs);
        }
        set_regs_rflags(regs, self.regs.rflags);
        regs.x86_flags_shadow = self.regs.rflags;
    }

    /// Move the flags and what depends on the mode and privilege level of the
    /// CPU into the layout of native code. The flags must be materialized.
    pub(super) fn jit_export_environment(&mut self, context: &mut NativeContext) {
        self.jit_export_system(context);
        let NativeContext { regs, ext, .. } = context;
        set_regs_rflags(regs, self.regs.rflags);
        regs.x86_apx_enabled = u64::from(self.apx_enabled());
        regs.x86_tbm_enabled = u64::from(self.tbm_enabled());
        regs.x86_tbm_mode_valid = u64::from(
            self.sregs.cr0 & 1 != 0 && self.sregs.cs.l && self.regs.rflags & flags::bits::VM == 0,
        );
        let sregs = &self.sregs;
        ext.segment_bases = [sregs.es.base, sregs.cs.base, sregs.ss.base, sregs.ds.base];
        if ext.vectors_active != 0 {
            self.jit_export_vector_rights(ext);
        }
        self.jit_refresh_fast_tlb(context);
    }

    /// What decides whether vector instructions exist, besides XCR0.
    fn jit_export_vector_rights(&self, ext: &mut X86A64ExtState) {
        ext.efer = self.sregs.efer;
        ext.rflags = self.regs.rflags;
        ext.cpl = u64::from(self.cpl());
    }

    /// Reverse of [`Self::jit_export_state`].
    pub(super) fn jit_import_state(&mut self, context: &mut NativeContext) {
        self.jit_import_registers(context);
        if std::mem::take(&mut context.ext.vectors_active) != 0 {
            self.jit_import_vectors(context);
        }
    }

    /// The part of [`Self::jit_import_state`] besides the vector state.
    pub(super) fn jit_import_registers(&mut self, context: &NativeContext) {
        self.jit_import_system(context);
        let regs = &context.regs;
        self.jit_import_alignment_check(regs);
        let values = &regs.x;
        general_registers!(self.regs) = [
            values[0], values[1], values[2], values[3], values[4], values[5], values[6], values[7],
            values[8], values[9], values[10], values[11], values[12], values[13], values[14],
            values[15],
        ];
        self.regs.rflags = rflags_from_regs(regs, regs.x86_flags_shadow);
        self.lazy_flags = LazyFlags {
            op: LazyFlagOp::None,
            ..Default::default()
        };
        if self.apx {
            extended_registers!(self.regs) = context.ext.egpr;
        }
    }

    /// Move the vector, mask, MMX and x87 registers and MXCSR into the layout of
    /// native code.
    pub(super) fn jit_export_vectors(&self, context: &mut NativeContext) {
        let NativeContext { regs, ext, .. } = context;
        for (slots, xmm) in regs.v.chunks_exact_mut(2).zip(&self.regs.xmm) {
            slots.copy_from_slice(xmm);
        }
        ext.ymm_high = self.regs.ymm_high;
        ext.zmm_high = self.regs.zmm_high;
        ext.zmm_ext = self.regs.zmm_ext;
        ext.k = self.regs.k;
        ext.mm = self.regs.mm;
        ext.mxcsr = self.mxcsr;
        regs.fpcr = mxcsr_to_fpcr(self.mxcsr, host_has_afp());
        regs.fpsr = 0;
        ext.set_x87(&X86X87State {
            control_word: self.fpu.control_word,
            status_word: self.fpu.status_word,
            tag_word: self.fpu.tag_word,
            data_ptr: self.fpu.data_ptr,
            instr_ptr: self.fpu.instr_ptr,
            last_opcode: self.fpu.last_opcode,
            regs: self.fpu.st,
        });
        self.jit_export_vector_rights(ext);
        ext.features = [
            (self.sse4a, X86A64ExtState::FEATURE_SSE4A),
            (self.xop, X86A64ExtState::FEATURE_XOP),
            (self.tbm, X86A64ExtState::FEATURE_TBM),
            (self.apx, X86A64ExtState::FEATURE_APX),
        ]
        .into_iter()
        .filter_map(|(present, bit)| present.then_some(bit))
        .fold(0, |bits, bit| bits | bit);
    }

    fn jit_import_vectors(&mut self, context: &mut NativeContext) {
        let NativeContext { regs, ext, .. } = context;
        merge_mxcsr_status(regs, ext);
        for (xmm, slots) in self.regs.xmm.iter_mut().zip(regs.v.chunks_exact(2)) {
            xmm.copy_from_slice(slots);
        }
        self.regs.ymm_high = ext.ymm_high;
        self.regs.zmm_high = ext.zmm_high;
        self.regs.zmm_ext = ext.zmm_ext;
        self.regs.k = ext.k;
        self.regs.mm = ext.mm;
        self.mxcsr = ext.mxcsr;
        let x87 = ext.x87_state();
        self.fpu.control_word = x87.control_word;
        self.fpu.status_word = x87.status_word;
        self.fpu.tag_word = x87.tag_word;
        self.fpu.data_ptr = x87.data_ptr;
        self.fpu.instr_ptr = x87.instr_ptr;
        self.fpu.last_opcode = x87.last_opcode;
        self.fpu.st = x87.regs;
        self.fpu.top = (x87.status_word >> 11) as u8 & 7;
    }

    /// Point native code at the inline translation tables, or at an empty table
    /// if every access has to reach the runtime.
    pub(super) fn jit_refresh_fast_tlb(&mut self, context: &mut NativeContext) {
        let rflags = self.regs.rflags;
        self.mmu.set_data_access_state(rflags, self.pkru);
        let mut tables = self.prepare_jit_fast_tlbs(rflags, self.pkru);
        // Alignment checks exist at CPL 3 only, where STAC raises #UD.
        let readable = !self.mmu.records_everything()
            && (self.mmu.has_flat_translation() || self.mmu.user_tables.is_none())
            && !self.jit_checks_alignment();
        let writable = readable && !rax_memory::reservations::write_watches_active();
        for [read, write] in &mut tables {
            if !readable {
                *read = CLOSED_TLB.address();
            }
            if !writable {
                *write = CLOSED_TLB.address();
            }
        }
        context.ext.tlbs_by_ac = tables;
        let current = tables[usize::from(rflags & flags::bits::AC != 0)];
        [context.regs.read_tlb_ptr, context.regs.write_tlb_ptr] = current;
    }

    /// Whether data accesses without natural alignment fault.
    pub(super) fn jit_checks_alignment(&self) -> bool {
        self.alignment_checks_enabled()
    }
}
