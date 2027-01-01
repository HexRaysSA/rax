//! x86_64 CPU state and core execution loop.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::sync::atomic::{AtomicU64, AtomicUsize};

#[cfg(feature = "trace")]
use rax_observability::trace;

#[cfg(feature = "profiling")]
use rax_observability::profiling;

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

/// Log an IF state transition with context (disabled for performance). The caller
/// passes `format_args!` for a source that has to be formatted.
#[inline]
pub fn log_if_transition(_rip: u64, _old_if: bool, _new_if: bool, _source: impl std::fmt::Display) {
    // Disabled - IF flag logic verified working correctly
}

use vm_memory::GuestMemoryMmap;

use super::decode::Decoder;
use super::execute;
use super::mmu::Mmu;
use crate::flags;
use rax_contracts::{StopRanges, VCpu, VcpuExit};
use rax_state::snapshot::{CpuState, Registers, SystemRegisters, X86_64CpuState};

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
use rax_core::attempt::AttemptLog;
use rax_core::error::{Error, MemoryAccessKind, Result};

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
    /// Bits of the opcode register. The bits above them in a saved image are
    /// reserved.
    pub(crate) const OPCODE_BITS: u16 = 0x7FF;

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

    /// Whether an unmasked exception is pending (FSW.ES). With CR0.NE set, the
    /// next waiting x87 or MMX instruction raises #MF for it.
    #[inline]
    pub(crate) fn has_pending_error(&self) -> bool {
        self.status_word & 1 << 7 != 0
    }

    /// Get physical register index from stack-relative index
    #[inline]
    pub fn st_index(&self, i: u8) -> usize {
        ((self.top.wrapping_add(i)) & 7) as usize
    }

    /// This state in the form the shared x87 core
    /// (`SmirInterpreter::x86_x87_data_step`) executes on.
    pub(crate) fn to_x87(&self) -> rax_smir::ir::context::X86X87State {
        rax_smir::ir::context::X86X87State {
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
    pub(crate) fn load_x87(&mut self, state: &rax_smir::ir::context::X86X87State) {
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
        rax_smir_interpreter::interpret::SmirInterpreter::x86_x87_to_f64(&self.get_st_raw(i))
    }

    /// Push `value` as `FLD m64fp` does (stack overflow included), leaving
    /// FIP, FDP, and FOP as they were: a test convenience.
    #[cfg(test)]
    pub(crate) fn push(&mut self, value: f64) {
        use rax_smir::ir::memory::MemoryError;
        use rax_smir_interpreter::interpret::{SmirInterpreter, X87Memory};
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
            rax_smir::ir::ops::X86X87DataKind::LoadDouble,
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
            rax_smir_interpreter::interpret::SmirInterpreter::x86_x87_from_f64(value),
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
    /// Architectural MTRR register bank (IA32_MTRR_DEF_TYPE, variable & fixed).
    pub(crate) mtrr: rax_model_x86_64::system::X86MtrrState,
    /// Protection Key Rights Register (PKRU).
    pub(super) pkru: u32,
    /// SIMD floating-point control/status register used by LDMXCSR/STMXCSR and
    /// by the MXCSR slots in FXSAVE/FXRSTOR and XSAVE/XRSTOR.
    pub(super) mxcsr: u32,
    /// Extended control register XCR0 (XSAVE feature-enable mask): bit0 x87
    /// (always 1), bit1 SSE, bit2 AVX (YMM_Hi128). Written by XSETBV, read by
    /// XGETBV, and consulted by XSAVE/XRSTOR and CPUID leaf 0xD.
    pub(super) xcr0: u64,
    /// Components that XGETBV reports as in use for ECX = 1 although their
    /// state is the initial one. See [`Self::set_xgetbv1_value`].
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
    /// Whether CR4.OSFXSR, CR4.OSXSAVE and XCR0 have to enable vector registers.
    /// See [`X86_64Vcpu::set_vector_enable_checks`].
    pub(super) checks_vector_enables: bool,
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
    /// Regions that can return to `jit_cache` once their code is known to be
    /// the same.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_translations: jit::Translations,
    /// Buffers and policy of native execution on an AArch64 host.
    #[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
    jit_host: jit::NativeHost,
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
    jit_guest_regs_pool: Vec<Box<rax_smir::abi::x86_64::GuestRegs>>,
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
    /// End a region at its guest calls instead of running the callee through
    /// [`rax_jit_call`], and continue in the next region without the run loop.
    /// Tests of the helper turn it off.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_chained_calls: bool,
    /// Regions that native code can continue in without the run loop.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_chain: NativeChain,
    /// Counters attached by `RAX_JIT_STATS`.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_stats: Option<Box<jit::NativeStats>>,
    /// Set by [`rax_jit_call`] (the lift-through-calls helper) when a callee
    /// yields a VMM-bound exit (I/O, HLT, …): `jit_run_region_native` recovers it
    /// and propagates it so the run loop returns it to the VMM. `None` otherwise.
    jit_callout_exit: Option<VcpuExit>,
    /// Fault of the instruction at RIP, which the runtime has attempted for
    /// native code. The run loop delivers it before anything else happens.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    jit_fault: Option<Error>,
    /// When true, disable per-instruction runtime fallback (`insn_fallback_fn`)
    /// and require strict whole-region host ISA feature support. Controlled by
    /// `RAX_JIT_STRICT_HOST=1` or [`X86_64Vcpu::set_jit_strict_host`].
    jit_strict_host: bool,
    /// True only while [`rax_jit_exec_fallback_insn`] executes `vcpu.step()`,
    /// or an x87 or XSAVE helper commits its stores, under `RAX_JIT_VERIFY=1`
    /// so direct writes record undo entries in `jit_mem_log` without
    /// double-logging ordinary MMU helpers.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(crate) jit_step_undo_log: bool,
    /// When `Some`, the memory-JIT store helper logs each store's `(addr, size,
    /// old_value)` here so verify mode can UNDO the region's writes and re-run
    /// the interpreter for a store-sound differential. `None` in normal use.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(crate) jit_mem_log: Option<Vec<(u64, u8, u64)>>,
    /// Where the stores of `jit_mem_log` are in the memory. Entries behind the end
    /// of the log have no meaning.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_mem_log_places: Vec<Option<jit::StoredPlace>>,
    /// When `Some`, every data memory access funnelled through `read_mem` /
    /// `write_mem` is appended as `(kind, addr, size, value)` (kind 0=load,
    /// 1=store). Verify mode captures the native run's trace and the interpreter
    /// re-run's trace, then diffs them to pinpoint the exact diverging access.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    jit_mem_trace: Option<Vec<(u8, u64, u8, u64)>>,
    /// Verification-only intra-instruction frontier; absent during execution.
    #[cfg(any(test, all(feature = "smir-jit", target_arch = "x86_64")))]
    pub(crate) jit_verify_vsib_stop: Option<JitVerifyVsibStop>,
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
    /// Addresses that a batch of the embedder does not run over.
    stop_ranges: Arc<StopRanges>,
    /// RIP of the last instruction that the interpreter attempted, or that left
    /// native code with an exit. An exit does not tell its instruction.
    attempted_rip: u64,
    /// What the interpreter attempts, for an owner that observes execution.
    attempts: AttemptLog,
    /// Steps of batches and of native code that entered an exception instead of
    /// retiring.
    exception_entries: u64,
    /// Instructions that the interpreter has attempted.
    #[cfg(test)]
    interpreted: u64,
    /// Instructions that the run loops have attempted because native code did not
    /// go on.
    #[cfg(all(test, feature = "smir-jit"))]
    run_loop_steps: u64,
    /// Loads and stores of vectors that native code has left to the runtime.
    #[cfg(all(test, feature = "smir-jit"))]
    pub(crate) jit_vector_calls: u64,
    /// Instructions of these that `simd::ordinary` has completed.
    #[cfg(test)]
    pub(crate) ordinary_executions: u64,
    /// Blocks of REP MOVS and REP STOS that `execute::string::blocks` has
    /// completed.
    #[cfg(test)]
    pub(crate) string_blocks: u64,
    /// Asynchronous cross-thread kick & JIT safepoint handle for this vCPU.
    pub(crate) kick: Arc<rax_core::sync::kick::VcpuKick>,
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

pub(super) use crate::decode::{EvexPrefix, InsnContext, MAX_INSN_LEN, Rex2Prefix};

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

impl X86_64Vcpu {
    /// Select state components that `XGETBV` with `ECX = 1` always reports as in
    /// use, as far as XCR0 enables them.
    ///
    /// The CPU finds out which components are in use. A processor may also
    /// report one whose state is the initial one (Intel SDM Vol. 1, 13.6), and
    /// comparisons with such a processor select those here. The default is 0.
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

    /// The bounds of [`Self::set_jit_pc_bounds`].
    pub fn jit_pc_bounds(&self) -> Option<(u64, u64)> {
        self.jit_pc_bounds
    }

    /// Enable or disable Xeon Phi-only AVX-512 subsets for semantic harnesses.
    pub fn set_xeon_phi_avx512_enabled(&mut self, enabled: bool) {
        self.xeon_phi_avx512 = enabled;
    }

    #[inline]
    pub(crate) fn xeon_phi_avx512_enabled(&self) -> bool {
        self.xeon_phi_avx512
    }

    /// Enable or disable AVX512_VP2INTERSECT for semantic harnesses.
    pub fn set_vp2intersect_enabled(&mut self, enabled: bool) {
        self.vp2intersect = enabled;
    }

    #[inline]
    pub(crate) fn vp2intersect_enabled(&self) -> bool {
        self.vp2intersect
    }

    /// Enable or disable AMD SSE4A instructions for semantic harnesses.
    pub fn set_sse4a_enabled(&mut self, enabled: bool) {
        self.sse4a = enabled;
    }

    #[inline]
    pub(crate) fn sse4a_enabled(&self) -> bool {
        self.sse4a
    }

    /// Enable or disable AMD TBM instructions for semantic harnesses.
    pub fn set_tbm_enabled(&mut self, enabled: bool) {
        self.tbm = enabled;
    }

    #[inline]
    pub(crate) fn tbm_enabled(&self) -> bool {
        self.tbm
    }

    /// Enable or disable AMD XOP packed-vector instructions for semantic
    /// harnesses.
    pub fn set_xop_enabled(&mut self, enabled: bool) {
        self.xop = enabled;
    }

    #[inline]
    pub(crate) fn xop_enabled(&self) -> bool {
        self.xop
    }

    /// Enable or disable AVX10.2 media dot-product instructions for semantic harnesses.
    pub fn set_avx10_media_enabled(&mut self, enabled: bool) {
        self.avx10_media = enabled;
    }

    /// Enable or disable AVX10.2 VMINMAX instructions for semantic harnesses.
    pub fn set_avx10_vminmax_enabled(&mut self, enabled: bool) {
        self.avx10_vminmax = enabled;
    }

    /// Enable or disable AVX10.2 saturation conversion instructions for semantic harnesses.
    pub fn set_avx10_sat_convert_enabled(&mut self, enabled: bool) {
        self.avx10_sat_convert = enabled;
    }

    #[inline]
    pub(crate) fn avx10_sat_convert_enabled(&self) -> bool {
        self.avx10_sat_convert
    }

    /// Enable or disable Intel APX instructions for semantic harnesses.
    pub fn set_apx_enabled(&mut self, enabled: bool) {
        if enabled && !self.apx {
            // Native code without APX uses the words of R16 to R31.
            self.invalidate_all_code();
        }
        self.apx = enabled;
    }

    #[inline]
    pub(crate) fn apx_enabled(&self) -> bool {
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
    fn poll_periodic_housekeeping(&mut self, start_time: &rax_core::time::Instant) -> bool {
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
        start_time: &rax_core::time::Instant,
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
    // Each exit to the owner of the CPU leads here again, and a search through
    // the environment takes longer than the rest of a short run.
    STARTED.get_or_init(|| {
        if std::env::var_os("RAX_MIPS").is_none() {
            return;
        }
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

mod attempts;
mod batch;
mod checkpoint;
mod dispatch;
mod emulator_state;
pub(super) mod fetch;
mod initialization;
mod invalidation;
mod jit;
mod lazy_flags;
mod memory_access;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod operation;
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
mod rex2_vector_tests;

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

#[cfg(test)]
mod user_fault_tests;
