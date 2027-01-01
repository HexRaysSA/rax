//! Software-vCPU construction and reset, with attached memory retained.
use super::{
    DECODE_CACHE_SIZE, DecodeCacheEntry, FpuState, GuestMemoryMmap, LazyFlags, Mmu, X86_64Vcpu,
    execute,
};
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use super::{JitHashMap, JitHashSet};
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
use super::{jit_call_enabled, jit_mem_enabled, jit_strict_host_enabled};
use crate::identity;
use rax_state::snapshot::{Registers, SystemRegisters};
use std::sync::Arc;

impl X86_64Vcpu {
    pub fn new(id: u32, mem: Arc<GuestMemoryMmap>) -> Self {
        // Use vec! to heap-allocate the cache, then convert to boxed array
        let cache_vec = vec![DecodeCacheEntry::default(); DECODE_CACHE_SIZE];
        let decode_cache: Box<[DecodeCacheEntry; DECODE_CACHE_SIZE]> =
            cache_vec.into_boxed_slice().try_into().unwrap();

        let kick = Arc::new(rax_core::sync::kick::VcpuKick::new());
        let mut mmu = Mmu::new_for_cpu(mem, id);
        mmu.attach_kick(kick.clone());

        X86_64Vcpu {
            id,
            apic_base: identity::initial_apic_base(id),
            insn_count: 0,
            instruction_faulted: false,
            regs: Registers::default(),
            sregs: SystemRegisters {
                // Intel SDM086 Vol.3A Table11-1: RESET sets CD, NW and ET.
                cr0: 0x6000_0010,
                ..SystemRegisters::default()
            },
            mmu,
            fpu: FpuState::default(),
            halted: false,
            interrupt_inhibit: false,
            irq_window_requested: false,
            nmi_blocked: false,
            io_pending: None,
            kernel_gs_base: 0,
            tsc_adjust: 0,
            tsc_aux: 0,
            misc_enable: execute::system::IA32_MISC_ENABLE_RESET,
            pat: execute::system::IA32_PAT_RESET,
            umwait_control: 0,
            mtrr: rax_model_x86_64::system::X86MtrrState::default(),
            pkru: 0,
            mxcsr: 0x1F80,
            xcr0: 1, // x87 state component always enabled
            xgetbv1_value: 0,
            xeon_phi_avx512: false,
            vp2intersect: false,
            sse4a: false,
            checks_vector_enables: false,
            tbm: false,
            xop: false,
            avx10_media: false,
            avx10_vminmax: false,
            avx10_sat_convert: false,
            apx: false,

            decode_cache,
            lazy_flags: LazyFlags::default(),
            #[cfg(feature = "debug")]
            single_step: false,
            #[cfg(feature = "debug")]
            debugger_active: false,
            #[cfg(feature = "debug")]
            debug_breakpoints: std::collections::HashSet::new(),
            bios_cdrom: None,
            bios_mem_bytes: 0,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_cache: JitHashMap::default(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_translations: Default::default(),
            #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
            jit_host: Default::default(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_hot: JitHashMap::default(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_ineligible: JitHashMap::default(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_ineligible_dirty: JitHashSet::default(),
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_active_source_range: None,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_active_region_stale: false,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_active_frames: Vec::new(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_active_guest_regs: Default::default(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_guest_regs_pool: Vec::new(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_call_depth: 0,
            jit_mem: {
                #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
                {
                    jit_mem_enabled()
                }
                #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
                {
                    super::jit::native_memory_enabled()
                }
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                {
                    true
                }
            },
            jit_call: {
                #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
                {
                    jit_call_enabled()
                }
                #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
                {
                    super::jit::native_calls_enabled()
                }
                #[cfg(not(all(
                    feature = "smir-jit",
                    any(target_arch = "x86_64", target_arch = "aarch64")
                )))]
                {
                    true
                }
            },
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_chained_calls: super::jit_chained_calls_enabled(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_chain: Default::default(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_stats: super::jit::NativeStats::from_environment(),
            jit_callout_exit: None,
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            jit_fault: None,
            jit_strict_host: {
                #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
                {
                    jit_strict_host_enabled()
                }
                #[cfg(not(all(feature = "smir-jit", target_arch = "x86_64")))]
                {
                    false
                }
            },
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_step_undo_log: false,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_mem_log: None,
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_mem_log_places: Vec::new(),
            #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
            jit_mem_trace: None,
            #[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
            jit_verify_vsib_stop: None,
            jit_vsib_resume_pc: None,
            user: None,
            jit_disabled_by_embedder: false,
            jit_pc_bounds: None,
            stop_ranges: Arc::default(),
            attempted_rip: 0,
            attempts: Default::default(),
            exception_entries: 0,
            #[cfg(test)]
            interpreted: 0,
            #[cfg(all(test, feature = "smir-jit"))]
            run_loop_steps: 0,
            #[cfg(all(test, feature = "smir-jit"))]
            jit_vector_calls: 0,
            #[cfg(test)]
            ordinary_executions: 0,
            #[cfg(test)]
            string_blocks: 0,
            kick,
        }
    }

    /// Reset architectural CPU state to power-on defaults, preserving the
    /// attached guest memory. Mirrors the field initialisation in [`Self::new`] for
    /// every architectural and cache field touched by execution.
    pub fn reset_state(&mut self) {
        self.apic_base = identity::initial_apic_base(self.id);
        let _ = self.mmu.set_task_priority(0);
        self.jit_vsib_resume_pc = None;
        self.jit_callout_exit = None;
        self.insn_count = 0;
        self.instruction_faulted = false;
        self.regs = Registers::default();
        self.sregs = SystemRegisters {
            cr0: 0x6000_0010,
            ..SystemRegisters::default()
        };
        self.fpu = FpuState::default();
        self.lazy_flags = LazyFlags::default();
        self.halted = false;
        self.interrupt_inhibit = false;
        self.irq_window_requested = false;
        self.nmi_blocked = false;
        self.io_pending = None;
        self.kernel_gs_base = 0;
        self.tsc_adjust = 0;
        self.tsc_aux = 0;
        self.misc_enable = execute::system::IA32_MISC_ENABLE_RESET;
        self.pat = execute::system::IA32_PAT_RESET;
        self.umwait_control = 0;
        self.mtrr = rax_model_x86_64::system::X86MtrrState::default();
        self.pkru = 0;
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.xcr0 = 1;
        self.xgetbv1_value = 0;
        self.invalidate_translation_dependent_caches();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.reset_active_jit_regions();
    }
}
