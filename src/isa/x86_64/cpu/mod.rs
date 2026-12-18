//! x86_64 CPU state and core execution loop.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::atomic::{AtomicU64, AtomicUsize};

#[cfg(feature = "trace")]
use crate::observability::trace;

#[cfg(feature = "profiling")]
use crate::observability::profiling;

/// Global tracker for current RIP (for debugging write watchpoints)
pub static CURRENT_RIP: AtomicU64 = AtomicU64::new(0);

/// Circular buffer of last 16 RIPs for debugging crashes
pub static RIP_HISTORY: [AtomicU64; 16] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];
pub static RIP_IDX: AtomicUsize = AtomicUsize::new(0);

/// Log an IF state transition with context (disabled for performance)
#[inline]
pub fn log_if_transition(_rip: u64, _old_if: bool, _new_if: bool, _source: &str) {
    // Disabled - IF flag logic verified working correctly
}

use vm_memory::GuestMemoryMmap;

use super::decode::Decoder;
use super::execute;
use super::mmu::Mmu;
use crate::isa::x86_64::flags;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
use crate::smir::ir::types::BlockId;
use crate::vm::vcpu::{CpuState, Registers, SystemRegisters, VCpu, VcpuExit, X86_64CpuState};

/// Byte offset of each GPR field within `Registers`, indexed by x86 register
/// encoding (0=rax,1=rcx,2=rdx,3=rbx,4=rsp,5=rbp,6=rsi,7=rdi, 8..=15 = r8..=r15,
/// 16..=31 = r16..=r31). Built with `offset_of!`, so it reflects the actual
/// field layout for any `repr` and lets `get_reg`/`set_reg` index a register
/// branchlessly instead of via a 32-arm match (which the profiler showed as a
/// hot jump table inside every ALU handler).
const GPR_OFFSETS: [usize; 32] = [
    std::mem::offset_of!(Registers, rax),
    std::mem::offset_of!(Registers, rcx),
    std::mem::offset_of!(Registers, rdx),
    std::mem::offset_of!(Registers, rbx),
    std::mem::offset_of!(Registers, rsp),
    std::mem::offset_of!(Registers, rbp),
    std::mem::offset_of!(Registers, rsi),
    std::mem::offset_of!(Registers, rdi),
    std::mem::offset_of!(Registers, r8),
    std::mem::offset_of!(Registers, r9),
    std::mem::offset_of!(Registers, r10),
    std::mem::offset_of!(Registers, r11),
    std::mem::offset_of!(Registers, r12),
    std::mem::offset_of!(Registers, r13),
    std::mem::offset_of!(Registers, r14),
    std::mem::offset_of!(Registers, r15),
    std::mem::offset_of!(Registers, r16),
    std::mem::offset_of!(Registers, r17),
    std::mem::offset_of!(Registers, r18),
    std::mem::offset_of!(Registers, r19),
    std::mem::offset_of!(Registers, r20),
    std::mem::offset_of!(Registers, r21),
    std::mem::offset_of!(Registers, r22),
    std::mem::offset_of!(Registers, r23),
    std::mem::offset_of!(Registers, r24),
    std::mem::offset_of!(Registers, r25),
    std::mem::offset_of!(Registers, r26),
    std::mem::offset_of!(Registers, r27),
    std::mem::offset_of!(Registers, r28),
    std::mem::offset_of!(Registers, r29),
    std::mem::offset_of!(Registers, r30),
    std::mem::offset_of!(Registers, r31),
];
use crate::error::{Error, Result};

/// x87 FPU state.
#[derive(Clone, Debug)]
pub struct FpuState {
    /// FPU control word (default 0x037F)
    pub control_word: u16,
    /// FPU status word (default 0x0000)
    pub status_word: u16,
    /// FPU tag word (default 0xFFFF - all empty)
    pub tag_word: u16,
    /// FPU data pointer
    pub data_ptr: u64,
    /// FPU instruction pointer
    pub instr_ptr: u64,
    /// FPU last opcode
    pub last_opcode: u16,
    /// Physical registers R0-R7 in the exact 80-bit memory encoding: the
    /// significand (with its explicit integer bit) in bytes 0..8, the sign
    /// and biased exponent in bytes 8..10. Logical ST(i) is R[(TOP + i) & 7].
    pub st: [[u8; 10]; 8],
    /// Top of stack pointer (0-7), stored in status word bits 11-13
    pub top: u8,
}

impl Default for FpuState {
    fn default() -> Self {
        FpuState {
            control_word: 0x037F, // Round to nearest, all exceptions masked, 64-bit precision
            status_word: 0x0000,
            tag_word: 0xFFFF, // All registers empty
            data_ptr: 0,
            instr_ptr: 0,
            last_opcode: 0,
            st: [[0; 10]; 8],
            top: 0,
        }
    }
}

impl FpuState {
    /// Initialize FPU to default state (FINIT/FNINIT)
    pub fn init(&mut self) {
        self.control_word = 0x037F;
        self.status_word = 0x0000;
        self.tag_word = 0xFFFF;
        self.data_ptr = 0;
        self.instr_ptr = 0;
        self.last_opcode = 0;
        self.top = 0;
        // Note: register values are preserved, just tagged as empty
    }

    /// Get physical register index from stack-relative index
    #[inline]
    pub fn st_index(&self, i: u8) -> usize {
        ((self.top.wrapping_add(i)) & 7) as usize
    }

    /// This state in the form the shared x87 core
    /// (`SmirInterpreter::x86_x87_data_step`) executes on.
    pub(crate) fn to_x87(&self) -> crate::smir::X86X87State {
        crate::smir::X86X87State {
            control_word: self.control_word,
            status_word: (self.status_word & !0x3800) | (u16::from(self.top & 7) << 11),
            tag_word: self.tag_word,
            data_ptr: self.data_ptr,
            instr_ptr: self.instr_ptr,
            last_opcode: self.last_opcode,
            regs: self.st,
        }
    }

    /// Take every field from `state`, TOP from its status word.
    pub(crate) fn load_x87(&mut self, state: &crate::smir::X86X87State) {
        self.control_word = state.control_word;
        self.status_word = state.status_word;
        self.tag_word = state.tag_word;
        self.data_ptr = state.data_ptr;
        self.instr_ptr = state.instr_ptr;
        self.last_opcode = state.last_opcode;
        self.st = state.regs;
        self.top = state.top();
    }

    /// Rebuild the full tag word from the abridged FXSAVE/XSAVE form: a clear
    /// bit is an empty register, and a set bit takes the valid, zero, or
    /// special tag of the register's contents (load the registers first).
    pub fn restore_abridged_tag_word(&mut self, abridged: u8) {
        let mut state = self.to_x87();
        state.restore_abridged_tag_word(abridged);
        self.tag_word = state.tag_word;
    }

    /// ST(i) in its exact 80-bit encoding.
    #[inline]
    pub fn get_st_raw(&self, i: u8) -> [u8; 10] {
        self.st[self.st_index(i)]
    }

    /// Set ST(i) to an 80-bit value, tagging it by its class (the tag is
    /// valid, zero, or special; never empty).
    pub fn set_st_raw(&mut self, i: u8, raw: [u8; 10]) {
        let mut state = self.to_x87();
        state.set_logical_raw(i, raw);
        self.load_x87(&state);
    }

    /// ST(i) rounded to the nearest binary64 value: a view for diagnostics
    /// and tests. It loses the extra precision of an 80-bit value.
    #[inline]
    pub fn get_st(&self, i: u8) -> f64 {
        crate::smir::interpret::SmirInterpreter::x86_x87_to_f64(&self.get_st_raw(i))
    }

    /// Push `value` as `FLD m64fp` does (stack overflow included), leaving
    /// FIP, FDP, and FOP as they were: a test convenience.
    #[cfg(test)]
    pub(crate) fn push(&mut self, value: f64) {
        use crate::smir::interpret::{SmirInterpreter, X87Memory};
        use crate::smir::ir::memory::MemoryError;
        struct Source([u8; 8]);
        impl X87Memory for Source {
            fn read_x87(&mut self, _: u64, buf: &mut [u8]) -> std::result::Result<(), MemoryError> {
                buf.copy_from_slice(&self.0[..buf.len()]);
                Ok(())
            }
            fn write_x87(&mut self, addr: u64, _: &[u8]) -> std::result::Result<(), MemoryError> {
                Err(MemoryError::AccessViolation { addr, write: true })
            }
        }
        let mut state = self.to_x87();
        let (fip, fdp, fop) = (state.instr_ptr, state.data_ptr, state.last_opcode);
        SmirInterpreter::x86_x87_data_step(
            &mut state,
            &mut Source(value.to_bits().to_le_bytes()),
            fip,
            crate::smir::ir::ops::X86X87DataKind::LoadDouble,
            Some(0),
            0,
            fop,
            None,
        )
        .expect("FLD m64fp reads its source");
        state.instr_ptr = fip;
        state.data_ptr = fdp;
        state.last_opcode = fop;
        self.load_x87(&state);
    }

    /// Set ST(i) to the exact 80-bit value of `value`, tagging it.
    pub fn set_st(&mut self, i: u8, value: f64) {
        self.set_st_raw(
            i,
            crate::smir::interpret::SmirInterpreter::x86_x87_from_f64(value),
        );
    }
}

/// Type of lazy flag operation - determines how to compute flags on demand
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum LazyFlagOp {
    /// No lazy flags - rflags is valid
    None,
    /// Add operation: CF = result < a, OF = signed overflow
    Add,
    /// Sub/CMP operation: CF = a < b (borrow), OF = signed overflow
    Sub,
    /// Logic operation (AND/OR/XOR/TEST): CF=OF=0
    Logic,
    /// Inc operation: like Add but CF preserved
    Inc,
    /// Dec operation: like Sub but CF preserved
    Dec,
}

/// Lazy flag state - stores operands to compute flags on demand
#[derive(Clone, Copy, Debug)]
pub(super) struct LazyFlags {
    pub op: LazyFlagOp,
    pub result: u64,
    pub src: u64, // First operand (a)
    pub dst: u64, // Second operand (b) - only used for Add/Sub
    pub size: u8,
}

impl Default for LazyFlags {
    fn default() -> Self {
        LazyFlags {
            op: LazyFlagOp::None,
            result: 0,
            src: 0,
            dst: 0,
            size: 4,
        }
    }
}

/// Emulated x86_64 vCPU.
pub struct X86_64Vcpu {
    id: u32,
    pub(super) apic_base: u64,
    /// Per-vCPU retired-instruction counter. Published to the global counter
    /// only at run() yield boundaries so the hot loop stays atomic-free. The
    /// architectural TSC uses the selected guest clock in [`Self::tsc`].
    pub(super) insn_count: u64,
    /// Transient classification of an inline synchronous fault during step().
    /// The step wrapper consumes it before publishing a retirement boundary.
    pub(super) instruction_faulted: bool,
    pub(super) regs: Registers,
    pub(super) sregs: SystemRegisters,
    pub(super) mmu: Mmu,
    pub(super) fpu: FpuState,
    pub(super) halted: bool,
    /// STI/MOV-SS maskable-interrupt shadow. When true, external maskable
    /// interrupt injection remains blocked through the next instruction
    /// boundary. The direct `step()` wrapper consumes the prior shadow before
    /// attempting that instruction; a qualifying instruction can establish a
    /// fresh shadow while it executes.
    pub(super) interrupt_inhibit: bool,
    /// Non-architectural host coordinator hint: an external PIC/LAPIC IRQ is
    /// pending while `IF=0` (or inhibited). `run_loop` exits on the very first
    /// instruction boundary where `can_inject_interrupt()` becomes true.
    pub(super) irq_window_requested: bool,
    /// After accepting an NMI, block further NMIs until IRET starts.
    pub(super) nmi_blocked: bool,
    io_pending: Option<IoPending>,
    /// IA32_KERNEL_GS_BASE MSR (0xC0000102) for SWAPGS
    pub(super) kernel_gs_base: u64,
    /// IA32_TSC_ADJUST MSR (0x3B).
    pub(super) tsc_adjust: u64,
    /// IA32_TSC_AUX MSR (0xC0000103), consumed by RDPID and RDTSCP.
    pub(super) tsc_aux: u32,
    /// IA32_MISC_ENABLE MSR (0x1A0) for the deterministic Intel CPU profile.
    pub(super) misc_enable: u64,
    /// IA32_PAT MSR (0x277). The MMU currently treats memory types uniformly,
    /// but the architectural register remains validated and snapshot-visible.
    pub(super) pat: u64,
    /// IA32_UMWAIT_CONTROL MSR (0xE1), exposed with WAITPKG.
    pub(super) umwait_control: u64,
    /// Protection Key Rights Register (PKRU).
    pub(super) pkru: u32,
    /// SIMD floating-point control/status register used by LDMXCSR/STMXCSR and
    /// by the MXCSR slots in FXSAVE/FXRSTOR and XSAVE/XRSTOR.
    pub(super) mxcsr: u32,
    /// Extended control register XCR0 (XSAVE feature-enable mask): bit0 x87
    /// (always 1), bit1 SSE, bit2 AVX (YMM_Hi128). Written by XSETBV, read by
    /// XGETBV, and consulted by XSAVE/XRSTOR and CPUID leaf 0xD.
    pub(super) xcr0: u64,
    /// Value returned by XGETBV when ECX=1. This defaults to zero (matching
    /// IA32_XSS on the base KVM harness) but can be configured by harnesses
    /// that install XCRS state externally before guest execution.
    pub(super) xgetbv1_value: u64,
    /// Enable Xeon Phi-only AVX-512 subsets (AVX512ER, AVX512PF,
    /// AVX512_4FMAPS, and AVX512_4VNNIW). The default CPUID profile does not
    /// expose these bits, so their opcodes must #UD unless a semantic harness
    /// opts in explicitly.
    pub(super) xeon_phi_avx512: bool,
    /// Enable AVX512_VP2INTERSECT. The base emulated CPUID profile does not
    /// advertise this extension, so the opcode is disabled unless a semantic
    /// harness opts in explicitly.
    pub(super) vp2intersect: bool,
    /// Enable AMD SSE4A instructions. The base emulated CPUID profile does not
    /// advertise this extension, so its opcodes must #UD unless a semantic
    /// harness opts in explicitly.
    pub(super) sse4a: bool,
    /// Enable AMD TBM instructions. The base emulated CPUID profile does not
    /// advertise this extension, so its XOP encodings must #UD unless a
    /// semantic harness opts in explicitly.
    pub(super) tbm: bool,
    /// Enable AMD XOP packed-vector instructions. The base emulated CPUID
    /// profile does not advertise XOP, so its encodings must #UD unless a
    /// semantic harness opts in explicitly.
    pub(super) xop: bool,
    /// Enable AVX10.2 media dot-product instructions (AVX_VNNI_INT8 and
    /// AVX_VNNI_INT16 families). The base emulated CPUID profile does not
    /// advertise these extensions, so their opcodes must #UD unless a semantic
    /// harness opts in explicitly.
    pub(super) avx10_media: bool,
    /// Enable AVX10.2 VMINMAX floating-point min/max instructions. The base
    /// emulated CPUID profile does not advertise this extension, so its opcodes
    /// must #UD unless a semantic harness opts in explicitly.
    pub(super) avx10_vminmax: bool,
    /// Enable AVX10.2 saturation conversion instructions. The base emulated
    /// CPUID profile does not advertise this extension, so its opcodes must #UD
    /// unless a semantic harness opts in explicitly.
    pub(super) avx10_sat_convert: bool,
    /// Enable Intel APX instruction forms (REX2 and EVEX MAP4). The base
    /// emulated CPUID profile does not advertise APX, so its opcodes must #UD
    /// unless a semantic harness opts in explicitly.
    pub(super) apx: bool,
    /// Decoded instruction cache for avoiding re-decode in hot loops
    pub(super) decode_cache: Box<[DecodeCacheEntry; DECODE_CACHE_SIZE]>,
    /// Lazy flag state for deferred flag computation. A plain field (not a Cell):
    /// every writer holds `&mut self`, and the two `&self` readers
    /// (`compute_materialized_rflags`, `get_emulator_state`) only copy it out, so
    /// no interior mutability is needed. Keeping it inline lets the optimizer hold
    /// the hot lazy state in registers instead of routing through a Cell.
    pub(super) lazy_flags: LazyFlags,
    /// Single-step mode for GDB debugging.
    #[cfg(feature = "debug")]
    single_step: bool,
    /// True while the GDB stub is enabled for this vCPU. Debug execution must
    /// stay on the interpreter so breakpoints and single-step stops happen at
    /// exact guest instruction boundaries.
    #[cfg(feature = "debug")]
    debugger_active: bool,
    /// Internal debugger execute breakpoints. These are intentionally tracked
    /// out-of-band instead of patching guest memory with INT3, preserving guest
    /// code bytes and natural INT3/#BP behavior.
    #[cfg(feature = "debug")]
    debug_breakpoints: std::collections::HashSet<u64>,
    /// Per-vCPU El-Torito boot CD served by the real-mode mini-BIOS.
    pub(super) bios_cdrom: Option<Arc<Vec<u8>>>,
    /// Guest RAM size reported by real-mode BIOS memory-detection calls.
    pub(super) bios_mem_bytes: u64,
    /// SMIR hot-block JIT: compiled native regions keyed by (RIP, mode_tag);
    /// `Some` = runnable, `None` = known-ineligible (don't recompile). Evicted
    /// when the guest writes the corresponding code page (SMC).
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_cache: JitHashMap<(u64, u64), Option<std::sync::Arc<JitRegion>>>,
    /// Dormant Mode64 translations. Promotion validates the complete lift
    /// input again before installing any of these in the execution cache.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_translations: JitHashMap<(u64, u64, bool), (Box<[u8]>, std::sync::Arc<JitRegion>)>,
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_translation_bytes: usize,
    /// SMIR hot-block JIT: per-loop-head backward-branch hit counter; a head is
    /// promoted (compiled) once it crosses the hotness threshold.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_hot: JitHashMap<u64, u32>,
    /// SMIR hot-block JIT: known-ineligible heads memoized as `(head, mode_tag)
    /// -> exact bounded code snapshot`. UNLIKE `jit_cache`, this is NOT wiped by SMC: when a
    /// guest writes a page that merely shares a 4 KiB frame with code (common in
    /// TempleOS, whose compiler keeps data beside code), the cache+hotness wipe
    /// would otherwise re-promote the same ineligible head thousands of times,
    /// re-running the (futile) lift/optimize each time. An exact snapshot of the
    /// largest readable prefix in the JIT's lift window self-corrects the memo: a
    /// genuine code change re-triggers compilation; an unchanged head is skipped
    /// cheaply. Only
    /// ineligible verdicts are memoized here — compiled regions stay in
    /// `jit_cache` and are still SMC-invalidated for correctness.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_ineligible: JitHashMap<(u64, u64), Vec<u8>>,
    /// Ineligible memo keys whose bounded code windows overlap an SMC-invalidated
    /// page. Clean memos return in O(1); dirty memos compare their exact snapshot
    /// once before either remaining memoized or becoming eligible for re-lifting.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_ineligible_dirty: JitHashSet<(u64, u64)>,
    /// Inclusive virtual source-page range of the native region currently in
    /// flight. The bounded contiguous lift window makes this a compact exact
    /// representation without allocating on every region entry.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_active_source_range: Option<(u64, u64)>,
    /// Set when an interpreter callout invalidates a source page belonging to
    /// the in-flight native region. The callout then exits at its current guest
    /// PC instead of returning into a stale native continuation.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_active_region_stale: bool,
    /// Enclosing `(source_range, stale)` frames saved across nested JIT-aware
    /// `rax_jit_call` invocations so SMC inside a callee invalidates outer
    /// caller regions too.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_active_frames: Vec<((u64, u64), bool)>,
    /// Live `GuestRegs` pointer for the innermost executing x86-64 native
    /// region so `ctx`-only memory helpers can synchronize live `RFLAGS.AC`
    /// and `PKRU` under `CR4.SMAP`/`CR4.PKE`.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_active_guest_regs: ActiveGuestRegsPtr,
    /// Reusable pool of pre-initialized `GuestRegs` frames (all 36 constant
    /// helper function pointers populated once), avoiding 3.5 KiB `memset` and
    /// constant-table initialization on every native region entry while staying
    /// safely reentrant across nested `rax_jit_call` invocations.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_guest_regs_pool: Vec<Box<crate::smir::lower::runtime::GuestRegs>>,
    /// Current nesting depth of JIT-aware `rax_jit_call` callee execution.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_call_depth: u8,
    /// JIT of memory-touching regions (Load/Store via MMU helper calls). Enabled
    /// by default; `RAX_JIT_NO_MEM` disables it. Independently settable in tests.
    jit_mem: bool,
    /// Lift guest calls into interpreter callouts while retaining the native
    /// caller region. Enabled by default; `RAX_JIT_NO_CALL` disables it.
    /// Independently settable in regression tests.
    jit_call: bool,
    /// Set by [`rax_jit_call`] (the lift-through-calls helper) when a callee
    /// yields a VMM-bound exit (I/O, HLT, …): `jit_run_region_native` recovers it
    /// and propagates it so the run loop returns it to the VMM. `None` otherwise.
    jit_callout_exit: Option<VcpuExit>,
    /// When true, disable per-instruction runtime fallback (`insn_fallback_fn`)
    /// and require strict whole-region host ISA feature support. Controlled by
    /// `RAX_JIT_STRICT_HOST=1` or [`X86_64Vcpu::set_jit_strict_host`].
    jit_strict_host: bool,
    /// True only while [`rax_jit_exec_fallback_insn`] executes `vcpu.step()`
    /// under `RAX_JIT_VERIFY=1` so direct writes record undo entries in
    /// `jit_mem_log` without double-logging ordinary MMU helpers.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_step_undo_log: bool,
    /// When `Some`, the memory-JIT store helper logs each store's `(addr, size,
    /// old_value)` here so verify mode can UNDO the region's writes and re-run
    /// the interpreter for a store-sound differential. `None` in normal use.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_mem_log: Option<Vec<(u64, u8, u64)>>,
    /// When `Some`, every data memory access funnelled through `read_mem` /
    /// `write_mem` is appended as `(kind, addr, size, value)` (kind 0=load,
    /// 1=store). Verify mode captures the native run's trace and the interpreter
    /// re-run's trace, then diffs them to pinpoint the exact diverging access.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_mem_trace: Option<Vec<(u8, u64, u8, u64)>>,
    /// Verification-only intra-instruction frontier; absent during execution.
    #[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
    pub(in crate::isa::x86_64) jit_verify_vsib_stop: Option<JitVerifyVsibStop>,
    /// One-shot direct restart after a native VSIB lane/helper or mode guard
    /// defers at its instruction PC. This prevents cached-entry re-entry from
    /// retrying the same deferred access indefinitely.
    jit_vsib_resume_pc: Option<u64>,
    /// Process-level execution state; `None` for system emulation.
    pub(super) user: Option<Box<super::user_mode::UserMode>>,
    /// Set by [`X86_64Vcpu::set_jit_enabled`] when an embedder needs the
    /// interpreter's exact per-access behaviour (for example a memory trace).
    jit_disabled_by_embedder: bool,
    /// Optional half-open `[lo, hi)` PC clamp for bounded execution (used by
    /// Windows ARM64EC homogeneous code ranges so neither native regions nor
    /// budgeted interpreter steps execute across an ISA boundary).
    pub(super) jit_pc_bounds: Option<(u64, u64)>,
    /// Asynchronous cross-thread kick & JIT safepoint handle for this vCPU.
    pub(crate) kick: Arc<crate::vm::sync::kick::VcpuKick>,
}

/// Pending I/O operation.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
enum IoInTarget {
    Reg,
    Mem { addr: u64 },
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct IoPending {
    #[serde(skip)] // Port lives in the new context envelope, keeping the old body readable.
    port: Option<u16>,
    size: u8,
    target: IoInTarget,
    /// Element count: 1 for a normal IN, N for a batched `rep ins` block (the
    /// destination is then `count` consecutive `size`-byte elements starting at
    /// the `Mem` address).
    count: u32,
    #[serde(skip)]
    reply: Option<PortInputReply>,
    #[serde(skip)]
    completion_error: Option<String>,
}

#[derive(Clone, serde::Serialize, serde::Deserialize)]
struct PortInputReply {
    bytes: Vec<u8>,
    written: u32,
}

impl IoPending {
    fn byte_len(&self) -> Result<usize> {
        let bytes = u64::from(self.count) * u64::from(self.size);
        // Leave room in the private context for the CPU state and other fields.
        if !matches!(self.size, 1 | 2 | 4) || bytes == 0 || bytes > 1024 * 1024 {
            return Err(Error::InvalidConfig(
                "invalid software port input size".into(),
            ));
        }
        Ok(bytes as usize)
    }
}

/// Maximum instruction length in bytes.
pub const MAX_INSN_LEN: usize = 15;

/// Decode cache size (must be power of 2 for fast indexing)
const DECODE_CACHE_SIZE: usize = 4096;
const DECODE_PAGE_BANK_SIZE: usize = 512;

/// How often run() performs periodic housekeeping (LAPIC poll, VMM yield,
/// counter publish). Keeps clock reads and RefCell borrows off the per-insn path.
const LAPIC_POLL_STRIDE: u64 = 1024;

/// Uniform-signature instruction handler. Resolved once on a decode-cache miss
/// (see [`X86_64Vcpu::resolve_handler`]) and stored in the cache entry so a hit
/// can call the handler directly, skipping the big `execute` opcode match and
/// the escape/two-byte call chain. Opcode-/cc-derived arguments are recovered
/// from `InsnContext::opcode` by thin shim wrappers.
pub(super) type HandlerFn = fn(&mut X86_64Vcpu, &mut InsnContext) -> Result<Option<VcpuExit>>;

/// Cached decoded instruction entry
#[derive(Clone, Copy, Debug)]
pub(super) struct DecodeCacheEntry {
    /// RIP where this instruction lives (0 = invalid)
    pub(super) rip: u64,
    /// Primary opcode byte
    pub(super) opcode: u8,
    /// Decoded operand size
    pub(super) op_size: u8,
    /// Cursor position after prefix decode (start of opcode)
    pub(super) cursor: usize,
    /// REX prefix if present
    pub(super) rex: Option<u8>,
    /// REX2 prefix if present
    pub(super) rex2: Option<Rex2Prefix>,
    /// 0x66 prefix
    pub(super) operand_size_override: bool,
    /// 0x67 prefix
    pub(super) address_size_override: bool,
    /// REP/REPNE prefix
    pub(super) rep_prefix: Option<u8>,
    /// Segment override prefix (0x64=FS, 0x65=GS, etc.)
    pub(super) segment_override: Option<u8>,
    /// Address-space + CPU-mode tag: part of the key so a hit never reuses
    /// stale bytes/decode across a context or mode switch.
    pub(super) mode_tag: u64,
    /// Raw instruction bytes captured at fill time. Hits re-fetch and compare
    /// against this window before reusing the cached decode.
    pub(super) bytes: [u8; MAX_INSN_LEN],
    /// Number of valid bytes in `bytes`.
    pub(super) bytes_len: usize,
    /// Whether a LOCK (0xF0) prefix is present. Computed once on the fill path so
    /// the per-instruction hit path can skip the prefix-byte scan and only pay the
    /// (cold) legality check when LOCK is actually present.
    pub(super) has_lock: bool,
    /// Handler resolved on the fill (miss) path. On a hit it is called directly,
    /// skipping the `execute` opcode match. Invalidated with the rest of the
    /// entry (SMC / mode switch zero `rip`, so a stale handler can never run).
    pub(super) handler: HandlerFn,
}

/// Placeholder handler stored in freshly-defaulted (invalid, `rip == 0`) cache
/// entries. It can never actually run: an entry only dispatches after a key
/// match, which requires a non-zero `rip` installed by the fill path together
/// with a real resolved handler.
fn unreachable_handler(_vcpu: &mut X86_64Vcpu, _ctx: &mut InsnContext) -> Result<Option<VcpuExit>> {
    Err(Error::Emulator(
        "decode-cache handler invoked on an invalid entry".to_string(),
    ))
}

impl Default for DecodeCacheEntry {
    #[inline(always)]
    fn default() -> Self {
        DecodeCacheEntry {
            rip: 0,
            opcode: 0,
            op_size: 4,
            cursor: 0,
            rex: None,
            rex2: None,
            operand_size_override: false,
            address_size_override: false,
            rep_prefix: None,
            segment_override: None,
            mode_tag: 0,
            bytes: [0; MAX_INSN_LEN],
            bytes_len: 0,
            has_lock: false,
            handler: unreachable_handler,
        }
    }
}

/// Decoded instruction context passed to instruction handlers.
pub(super) struct InsnContext {
    /// Instruction bytes (fixed-size to avoid allocation)
    pub bytes: [u8; MAX_INSN_LEN],
    /// Actual number of valid bytes
    pub bytes_len: usize,
    pub cursor: usize,
    pub rex: Option<u8>,
    /// REX2 prefix state (if present) - APX extension
    pub rex2: Option<Rex2Prefix>,
    pub operand_size_override: bool,
    pub address_size_override: bool,
    pub rep_prefix: Option<u8>,
    pub op_size: u8,
    pub rip_relative_offset: usize,
    /// Segment override prefix (0x26=ES, 0x2E=CS, 0x36=SS, 0x3E=DS, 0x64=FS, 0x65=GS)
    pub segment_override: Option<u8>,
    /// EVEX prefix state (if present)
    pub evex: Option<EvexPrefix>,
    /// Primary opcode byte. Set by `step()` before dispatch so uniform-signature
    /// handler shims (resolved via the fn-pointer dispatch path) can recover the
    /// opcode-derived register / condition-code arguments without it being passed
    /// as a separate parameter.
    pub opcode: u8,
    /// True when the instruction carries a LOCK (0xF0) prefix.
    pub has_lock: bool,
    /// Set when `fetch` truncated the instruction-byte buffer because the
    /// instruction stream crossed from canonical into non-canonical linear space.
    /// When true, running past `bytes_len` surfaces #GP(0) — an architectural fault
    /// — instead of a fatal internal "instruction too short" error. See
    /// `out_of_bytes()`.
    pub boundary_gp: bool,
    pub boundary_fault: Option<fetch::DeferredFetchFault>,
}

/// REX2 prefix decoded fields (2-byte prefix for APX EGPR access)
/// Format: 0xD5 [M:R4:X4:B4:W:R:X:B]. Field names below preserve older
/// internal naming: r3/x3/b3 are the high (+16) extension bits, and r4/x4/b4
/// are the low (+8) extension bits.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rex2Prefix {
    /// M bit: opcode map select (0=legacy map, 1=0F map)
    pub m: bool,
    /// W bit: operand size (0=default, 1=64-bit)
    pub w: bool,
    /// High ModR/M reg extension bit (+16)
    pub r3: bool,
    /// High SIB index extension bit (+16)
    pub x3: bool,
    /// High ModR/M r/m or SIB base extension bit (+16)
    pub b3: bool,
    /// Low ModR/M reg extension bit (+8)
    pub r4: bool,
    /// Low SIB index extension bit (+8)
    pub x4: bool,
    /// Low ModR/M r/m extension bit (+8)
    pub b4: bool,
}

/// EVEX prefix decoded fields (4-byte prefix for AVX-512)
#[derive(Clone, Copy, Debug)]
pub(super) struct EvexPrefix {
    /// R bit (inverted, extends ModR/M reg field to 4 bits)
    pub r: bool,
    /// X bit (inverted, extends SIB index field)
    pub x: bool,
    /// B bit (inverted, extends ModR/M r/m or SIB base)
    pub b: bool,
    /// R' bit (inverted, extends reg field to 5 bits for ZMM16-31)
    pub r_prime: bool,
    /// mm field (opcode map: 1=0F, 2=0F38, 3=0F3A, 5=MAP5, 6=MAP6)
    pub mm: u8,
    /// W bit (operand size: 0=32-bit, 1=64-bit elements)
    pub w: bool,
    /// vvvv field (inverted, non-destructive source register)
    pub vvvv: u8,
    /// pp field (implied prefix: 0=none, 1=66, 2=F3, 3=F2)
    pub pp: u8,
    /// z bit (zeroing-masking: 0=merge, 1=zero)
    pub z: bool,
    /// L'L field (vector length: 0=128, 1=256, 2=512)
    pub ll: u8,
    /// b bit (broadcast/rounding control)
    pub broadcast: bool,
    /// V' bit (inverted, extends vvvv to 5 bits)
    pub v_prime: bool,
    /// aaa field (opmask register k0-k7)
    pub aaa: u8,
    // APX-specific fields
    /// B4 bit (APX MAP4 P0[3], extends r/m to EGPR R16-R31)
    pub b4: bool,
    /// X4 bit (inverted, extends SIB index to 5 bits for EGPR R16-R31)
    pub x4: bool,
    /// ND bit (New Data Destination - 3-operand form)
    pub nd: bool,
    /// NF bit (No Flags - suppress RFLAGS updates)
    pub nf: bool,
    /// APX mode indicator (for EVEX-encoded GPR instructions)
    pub apx_mode: bool,
}

impl InsnContext {
    /// Get REX.W flag.
    #[inline(always)]
    pub fn rex_w(&self) -> bool {
        self.rex.map_or(false, |r| r & 0x08 != 0)
    }

    /// Get REX.R flag (extends ModR/M reg field).
    #[inline(always)]
    pub fn rex_r(&self) -> u8 {
        self.rex.map_or(0, |r| (r & 0x04) << 1)
    }

    /// Get REX.B flag (extends ModR/M r/m field or opcode reg).
    #[inline(always)]
    pub fn rex_b(&self) -> u8 {
        self.rex.map_or(0, |r| (r & 0x01) << 3)
    }

    // =========================================================================
    // REX2 helper methods (APX)
    // =========================================================================

    /// Check if REX2 prefix is present
    #[inline(always)]
    pub fn has_rex2(&self) -> bool {
        self.rex2.is_some()
    }

    /// Check if any REX-type prefix is present (REX or REX2)
    #[inline(always)]
    pub fn has_any_rex(&self) -> bool {
        self.rex.is_some() || self.rex2.is_some()
    }

    /// Get REX2.W flag (64-bit operand size)
    #[inline(always)]
    pub fn rex2_w(&self) -> bool {
        self.rex2.map_or(false, |r| r.w)
    }

    /// Get W flag from either REX or REX2
    #[inline(always)]
    pub fn any_rex_w(&self) -> bool {
        self.rex_w() || self.rex2_w()
    }

    /// Get REX2.M flag (opcode map: 0=legacy, 1=0F map)
    #[inline(always)]
    pub fn rex2_m(&self) -> bool {
        self.rex2.map_or(false, |r| r.m)
    }

    /// Get full 5-bit reg extension from REX2.
    #[inline(always)]
    pub fn rex2_r(&self) -> u8 {
        self.rex2.map_or(0, |r| {
            let r3 = if r.r3 { 16 } else { 0 };
            let r4 = if r.r4 { 8 } else { 0 };
            r3 | r4
        })
    }

    /// Get full 5-bit r/m extension from REX2.
    #[inline(always)]
    pub fn rex2_b(&self) -> u8 {
        self.rex2.map_or(0, |r| {
            let b3 = if r.b3 { 16 } else { 0 };
            let b4 = if r.b4 { 8 } else { 0 };
            b3 | b4
        })
    }

    /// Get full 5-bit index extension from REX2.
    #[inline(always)]
    pub fn rex2_x(&self) -> u8 {
        self.rex2.map_or(0, |r| {
            let x3 = if r.x3 { 16 } else { 0 };
            let x4 = if r.x4 { 8 } else { 0 };
            x3 | x4
        })
    }

    /// Get combined reg extension from REX or REX2
    #[inline(always)]
    pub fn any_rex_r(&self) -> u8 {
        if self.rex2.is_some() {
            self.rex2_r()
        } else {
            self.rex_r()
        }
    }

    /// Get combined r/m extension from REX or REX2
    #[inline(always)]
    pub fn any_rex_b(&self) -> u8 {
        if self.rex2.is_some() {
            self.rex2_b()
        } else {
            self.rex_b()
        }
    }

    // =========================================================================
    // EVEX helper methods
    // =========================================================================

    /// Get full 5-bit destination register (ModR/M reg extended by EVEX.R and EVEX.R')
    pub fn evex_dest_reg(&self) -> u8 {
        if let Some(evex) = &self.evex {
            // reg field from ModR/M (3 bits) + R (bit 3) + R' (bit 4)
            let r_ext = if evex.r { 0 } else { 8 };
            let r_prime_ext = if evex.r_prime { 0 } else { 16 };
            r_ext | r_prime_ext
        } else {
            self.rex_r()
        }
    }

    /// Get full 5-bit source register (EVEX.vvvv extended by EVEX.V')
    pub fn evex_vvvv(&self) -> u8 {
        if let Some(evex) = &self.evex {
            // vvvv is inverted, V' extends to 5 bits
            let v_prime_ext = if evex.v_prime { 0 } else { 16 };
            (evex.vvvv ^ 0xF) | v_prime_ext
        } else {
            0
        }
    }

    /// Get full 5-bit r/m register (extended by EVEX.B and EVEX.X for certain encodings)
    /// For APX mode, uses B4 bit for EGPR extension
    pub fn evex_rm_reg(&self) -> u8 {
        if let Some(evex) = &self.evex {
            let b_ext = if evex.b { 0 } else { 8 };
            // For APX, P0[3] is the non-inverted B4 bit; for vector EVEX,
            // X is the inverted high extension bit used by some encodings.
            let high_ext = if evex.apx_mode {
                if evex.b4 { 16 } else { 0 }
            } else {
                if evex.x { 0 } else { 16 }
            };
            b_ext | high_ext
        } else {
            self.rex_b()
        }
    }

    /// Get full 5-bit SIB index register for APX (uses X4 for EGPR)
    pub fn evex_index_reg(&self) -> u8 {
        if let Some(evex) = &self.evex {
            let x_ext = if evex.x { 0 } else { 8 };
            if evex.apx_mode {
                let x4_ext = if evex.x4 { 0 } else { 16 };
                x_ext | x4_ext
            } else {
                x_ext
            }
        } else {
            // Fall back to REX.X
            self.rex.map_or(0, |r| (r & 0x02) << 2)
        }
    }

    /// Get vector length from EVEX.L'L (0=128, 1=256, 2=512 bits)
    pub fn evex_vl(&self) -> u16 {
        if let Some(evex) = &self.evex {
            match evex.ll {
                0 => 128,
                1 => 256,
                2 => 512,
                _ => 128,
            }
        } else {
            128
        }
    }

    /// Check if EVEX zeroing-masking is enabled
    pub fn evex_zeroing(&self) -> bool {
        self.evex.map_or(false, |e| e.z)
    }

    /// Get opmask register index (k0-k7)
    pub fn evex_mask(&self) -> u8 {
        self.evex.map_or(0, |e| e.aaa)
    }

    /// Check if EVEX broadcast is enabled
    pub fn evex_broadcast(&self) -> bool {
        self.evex.map_or(false, |e| e.broadcast)
    }

    /// Get EVEX.W bit (element width)
    pub fn evex_w(&self) -> bool {
        self.evex.map_or(false, |e| e.w)
    }

    // =========================================================================
    // APX-specific helper methods
    // =========================================================================

    /// Check if this is an APX (EVEX-encoded GPR) instruction
    #[inline(always)]
    pub fn is_apx(&self) -> bool {
        self.evex.map_or(false, |e| e.apx_mode)
    }

    /// Check if NDD (New Data Destination) mode is enabled
    /// In NDD mode, the vvvv field specifies a separate destination register
    #[inline(always)]
    pub fn apx_ndd(&self) -> bool {
        self.evex.map_or(false, |e| e.nd)
    }

    /// Check if NF (No Flags) mode is enabled
    /// In NF mode, arithmetic operations don't update RFLAGS
    #[inline(always)]
    pub fn apx_nf(&self) -> bool {
        self.evex.map_or(false, |e| e.nf)
    }

    /// Get the NDD destination register (from vvvv field with V4 extension)
    /// Only valid when apx_ndd() returns true
    #[inline(always)]
    pub fn apx_ndd_reg(&self) -> u8 {
        self.evex_vvvv()
    }

    /// Error to return when the decoder runs out of fetched instruction bytes.
    /// If `fetch` truncated the byte buffer at a canonical-address boundary
    /// (`boundary_gp`), the missing bytes are not an internal error: the
    /// instruction stream ran into non-canonical linear space, which is a #GP(0).
    /// The run loop then injects #GP instead of aborting the VM. (#PF truncation is
    /// returned eagerly by `fetch`, so a truncated fetch is always the #GP case.)
    #[inline]
    pub(super) fn out_of_bytes(&self) -> Error {
        if self.boundary_gp {
            Error::GeneralProtection { error_code: 0 }
        } else if let Some(fault) = self.boundary_fault {
            fault.error()
        } else {
            Error::Emulator("instruction too short".to_string())
        }
    }

    /// Consume and return the next byte.
    #[inline(always)]
    pub fn consume_u8(&mut self) -> Result<u8> {
        if self.cursor >= self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let b = self.bytes[self.cursor];
        self.cursor += 1;
        Ok(b)
    }

    /// Peek at the next byte without consuming.
    #[inline(always)]
    #[allow(dead_code)]
    pub fn peek_u8(&self) -> Result<u8> {
        if self.cursor >= self.bytes_len {
            return Err(self.out_of_bytes());
        }
        Ok(self.bytes[self.cursor])
    }

    /// Consume and return a little-endian u16.
    #[inline(always)]
    pub fn consume_u16(&mut self) -> Result<u16> {
        if self.cursor + 2 > self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let val = u16::from_le_bytes([self.bytes[self.cursor], self.bytes[self.cursor + 1]]);
        self.cursor += 2;
        Ok(val)
    }

    /// Consume and return a little-endian u32.
    #[inline(always)]
    pub fn consume_u32(&mut self) -> Result<u32> {
        if self.cursor + 4 > self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let val = u32::from_le_bytes([
            self.bytes[self.cursor],
            self.bytes[self.cursor + 1],
            self.bytes[self.cursor + 2],
            self.bytes[self.cursor + 3],
        ]);
        self.cursor += 4;
        Ok(val)
    }

    /// Consume and return a little-endian u64.
    #[inline(always)]
    pub fn consume_u64(&mut self) -> Result<u64> {
        if self.cursor + 8 > self.bytes_len {
            return Err(self.out_of_bytes());
        }
        let val = u64::from_le_bytes([
            self.bytes[self.cursor],
            self.bytes[self.cursor + 1],
            self.bytes[self.cursor + 2],
            self.bytes[self.cursor + 3],
            self.bytes[self.cursor + 4],
            self.bytes[self.cursor + 5],
            self.bytes[self.cursor + 6],
            self.bytes[self.cursor + 7],
        ]);
        self.cursor += 8;
        Ok(val)
    }

    /// Read an immediate value of the specified size.
    pub fn consume_imm(&mut self, size: u8) -> Result<u64> {
        match size {
            1 => Ok(self.consume_u8()? as u64),
            2 => Ok(self.consume_u16()? as u64),
            4 => Ok(self.consume_u32()? as u64),
            8 => Ok(self.consume_u64()?),
            _ => Err(Error::Emulator(format!("invalid immediate size: {}", size))),
        }
    }
}

impl X86_64Vcpu {
    /// Configure the value returned by `XGETBV` with `ECX=1`.
    ///
    /// KVM exposes this as part of externally installed extended-control state;
    /// regular guests leave it at the architectural zero default.
    pub fn set_xgetbv1_value(&mut self, value: u64) {
        self.xgetbv1_value = value;
    }

    /// Enable or disable native hot-region execution.
    ///
    /// Embedders that need one record per guest instruction, or one record per
    /// guest memory access, disable the JIT: native code performs its loads and
    /// stores inline and therefore cannot feed the MMU access stream.
    pub fn set_jit_enabled(&mut self, on: bool) {
        self.jit_disabled_by_embedder = !on;
    }

    /// Restrict bounded execution and JIT region admission to the half-open
    /// virtual address range `[lo, hi)`. When `RIP` leaves `[lo, hi)`,
    /// [`Self::run_retirement_budget`] stops cleanly with `BudgetExhausted`.
    pub fn set_jit_pc_bounds(&mut self, bounds: Option<(u64, u64)>) {
        self.jit_pc_bounds = bounds;
    }

    /// Enable or disable Xeon Phi-only AVX-512 subsets for semantic harnesses.
    pub fn set_xeon_phi_avx512_enabled(&mut self, enabled: bool) {
        self.xeon_phi_avx512 = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn xeon_phi_avx512_enabled(&self) -> bool {
        self.xeon_phi_avx512
    }

    /// Enable or disable AVX512_VP2INTERSECT for semantic harnesses.
    pub fn set_vp2intersect_enabled(&mut self, enabled: bool) {
        self.vp2intersect = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn vp2intersect_enabled(&self) -> bool {
        self.vp2intersect
    }

    /// Enable or disable AMD SSE4A instructions for semantic harnesses.
    pub fn set_sse4a_enabled(&mut self, enabled: bool) {
        self.sse4a = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn sse4a_enabled(&self) -> bool {
        self.sse4a
    }

    /// Enable or disable AMD TBM instructions for semantic harnesses.
    pub fn set_tbm_enabled(&mut self, enabled: bool) {
        self.tbm = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn tbm_enabled(&self) -> bool {
        self.tbm
    }

    /// Enable or disable AMD XOP packed-vector instructions for semantic
    /// harnesses.
    pub fn set_xop_enabled(&mut self, enabled: bool) {
        self.xop = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn xop_enabled(&self) -> bool {
        self.xop
    }

    /// Enable or disable AVX10.2 media dot-product instructions for semantic harnesses.
    pub fn set_avx10_media_enabled(&mut self, enabled: bool) {
        self.avx10_media = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn avx10_media_enabled(&self) -> bool {
        self.avx10_media
    }

    /// Enable or disable AVX10.2 VMINMAX instructions for semantic harnesses.
    pub fn set_avx10_vminmax_enabled(&mut self, enabled: bool) {
        self.avx10_vminmax = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn avx10_vminmax_enabled(&self) -> bool {
        self.avx10_vminmax
    }

    /// Enable or disable AVX10.2 saturation conversion instructions for semantic harnesses.
    pub fn set_avx10_sat_convert_enabled(&mut self, enabled: bool) {
        self.avx10_sat_convert = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn avx10_sat_convert_enabled(&self) -> bool {
        self.avx10_sat_convert
    }

    /// Enable or disable Intel APX instructions for semantic harnesses.
    pub fn set_apx_enabled(&mut self, enabled: bool) {
        self.apx = enabled;
    }

    #[inline]
    pub(in crate::isa::x86_64) fn apx_enabled(&self) -> bool {
        self.apx
    }

    #[cfg(feature = "debug")]
    #[inline]
    fn debug_breakpoint_at_current_rip(&self) -> Option<u64> {
        let rip = self.regs.rip;
        self.debug_breakpoints.contains(&rip).then_some(rip)
    }

    /// Run-loop periodic work shared by interpreter execution and JIT call-outs.
    /// Returns true when execution should yield back to the VMM.
    #[inline]
    fn poll_periodic_housekeeping(&mut self, start_time: &crate::host::time::Instant) -> bool {
        if let Some(vector) = self.mmu.tick_lapic_timer() {
            if self.can_inject_interrupt() && self.inject_interrupt(vector).unwrap_or(false) {
                self.mmu.clear_lapic_pending();
                self.halted = false;
            }
        }

        start_time.elapsed().as_millis() >= 1
    }

    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    #[inline]
    fn jit_callout_should_yield(
        &mut self,
        start_time: &crate::host::time::Instant,
        steps: u64,
    ) -> bool {
        steps % LAPIC_POLL_STRIDE == 0 && self.poll_periodic_housekeeping(start_time)
    }

    /// Inject a page fault exception (#PF, vector 14) into the guest.
    /// This allows the kernel's page fault handler to run and set up page tables on demand.
    pub(super) fn inject_page_fault(&mut self, vaddr: u64, error_code: u64) -> Result<()> {
        // Page fault logging disabled for performance

        // Set CR2 to the faulting virtual address
        self.sregs.cr2 = vaddr;
        self.inject_exception(14, Some(error_code))
    }
}

/// Spawn a one-shot background thread (when `RAX_MIPS` is set) that prints the
/// retired-instruction rate once a second. Reads the global counter published at
/// run-exit boundaries, so it reports interpreted throughput (native JIT regions
/// do not tick it). Used to A/B emulator-speed changes against a live boot.
#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
fn maybe_spawn_mips_reporter() {
    use std::sync::OnceLock;
    static STARTED: OnceLock<()> = OnceLock::new();
    if std::env::var_os("RAX_MIPS").is_none() {
        return;
    }
    STARTED.get_or_init(|| {
        std::thread::spawn(|| {
            let mut last = 0u64;
            let mut secs = 0u64;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(1));
                let now = get_total_instruction_count();
                secs += 1;
                let delta = now.saturating_sub(last);
                last = now;
                eprintln!(
                    "[MIPS] t={secs}s  +{:.2} MIPS  (total {} insns)",
                    delta as f64 / 1.0e6,
                    now
                );
            }
        });
    });
}

mod checkpoint;
mod dispatch;
mod emulator_state;
pub(super) mod fetch;
mod initialization;
mod jit;
mod lazy_flags;
mod memory_access;
mod port_io;
mod registers;
mod run_loop;
mod segments;
mod stack;
mod stepping;
mod timing;
mod vcpu_impl;

pub use checkpoint::X86_64Config;
pub(super) use jit::*;

/// Global instruction counter for snapshotting
static GLOBAL_INSN_COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Get the total instruction count
pub fn get_total_instruction_count() -> u64 {
    GLOBAL_INSN_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

/// Publish a vCPU's retired-instruction count to the global counter. Called at
/// run() exit boundaries (not per-instruction) for snapshot/diagnostic readers.
#[inline]
pub fn publish_instruction_count(count: u64) {
    GLOBAL_INSN_COUNT.store(count, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(test)]
mod stack_segment_tests;

#[cfg(test)]
mod decode_cache_invalidation_tests;

#[cfg(test)]
mod mmx_xmm_transfer_tests;

#[cfg(test)]
mod enter_tests;

#[cfg(test)]
mod leave_tests;

#[cfg(test)]
mod mxcsr_restore_tests;

#[cfg(test)]
mod waitpkg_tests;

#[cfg(test)]
mod ptwrite_tests;

#[cfg(test)]
mod xop_tests;

#[cfg(test)]
mod xop_vpcom_tests;

#[cfg(test)]
mod rex2_admission_tests;

#[cfg(test)]
mod sti_tests;

#[cfg(all(test, feature = "smir-jit", target_arch = "x86_64"))]
mod priority_tests;

#[cfg(test)]
mod identity_tests;

#[cfg(all(test, feature = "debug"))]
mod debugger_breakpoint_tests;

#[cfg(test)]
mod fault_retirement_tests;
