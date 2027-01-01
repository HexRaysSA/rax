//! x86-64 guest-state ABI shared by native lowering and execution.

use super::X86_GUEST_GPR_COUNT;

/// Guest register file marshalled in/out of a lowered native block.
///
/// `gpr[i]` is indexed by x86 register *encoding*
/// (0=RAX, 1=RCX, 2=RDX, 3=RBX, 4=RSP, 5=RBP, 6=RSI, 7=RDI, 8..=15=R8..=R15,
/// 16..=31=R16..=R31). `rflags` holds the host-safe materialized flag image;
/// `ac_flag` separately carries guest RFLAGS.AC because host AC must remain
/// clear. `repr(C)` has a fixed layout — the trampoline reads/writes by byte
/// offset (`gpr[i]` at `i*8`, `rflags` at [`super::X86_GUEST_RFLAGS_OFFSET`]).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestRegs {
    /// General-purpose registers, indexed by x86 encoding.
    pub gpr: [u64; X86_GUEST_GPR_COUNT],
    /// Host-safe materialized RFLAGS image; `ac_flag` carries guest AC.
    pub rflags: u64,
    /// Resume guest PC, written by an exit stub when a block lowered with the
    /// general-exit ABI hands control back to the interpreter. Only meaningful
    /// for blocks run via `ExecMem::run_with_exit`. See
    /// the native entry trampoline (the R15-reserved trampoline) and the lowerer's
    /// `native_exit` mode.
    pub exit_pc: u64,
    /// Opaque context pointer passed as arg0 to the memory helpers (the
    /// `*mut X86_64Vcpu`). Set by the JIT before each run.
    pub ctx: u64,
    /// Address of the load helper `fn(ctx, addr, size, signed) -> (value, ok)`
    /// (SysV: value in RAX, ok in RDX).
    pub load_fn: u64,
    /// Address of the store helper `fn(ctx, addr, value, size) -> ok`.
    pub store_fn: u64,
    /// IA32_FS_BASE. The lowered code adds
    /// this to the effective address of an `fs:`-overridden memory operand
    /// ([`crate::ir::types::Address::SegmentRel`]). Set from
    /// `sregs.fs.base` before each run.
    pub fs_base: u64,
    /// IA32_GS_BASE. As `fs_base` but for
    /// `gs:`-overridden operands (per-CPU data in the Linux kernel).
    pub gs_base: u64,
    /// Address of the call helper
    /// `fn(gr, target_pc, return_pc, call_pc) -> ok`. Used by the
    /// lift-through-calls path (RAX_JIT_CALL): a guest CALL in a JIT region
    /// lowers to a call-out into this helper, which runs the interpreter for the
    /// callee until it returns to `return_pc`, then resumes native execution.
    /// `ok == 0` means the callee bailed to the interpreter (an exit/exception)
    /// and the region must return; the helper has set `exit_pc`. NOTE: arg0 is
    /// the `*mut GuestRegs` itself (not `ctx`), because the helper needs the
    /// full marshalled guest state, and `gr.ctx` carries the vcpu pointer.
    /// `call_pc` is the precise deoptimization PC if the architectural
    /// return-address push faults.
    pub call_fn: u64,
    /// Complete architectural ZMM0-ZMM31 state. XMM and YMM values occupy the
    /// corresponding low 128/256 bits. Kept in one canonical representation so
    /// the native trampoline can import/export the entire overlapping register
    /// file with one 64-byte transfer per physical register.
    pub zmm: [[u64; 8]; 32],
    /// AVX-512 architectural opmask registers K0-K7.
    pub k: [u64; 8],
    /// Vector register transfer mode at native entry and exit.
    ///
    /// - 0 leaves all vector registers in memory.
    /// - 1 transfers ZMM0-ZMM31 and all 64 opmask bits with KMOVQ.
    /// - 2 transfers ZMM0-ZMM31 and `K[15:0]` with AVX512F KMOVW.
    /// - 3 transfers YMM0-YMM15 through the AVX wrapper.
    /// - 4 transfers XMM0-XMM15 through the SSE wrapper.
    pub vector_active: u64,
    /// Guest architectural MXCSR control/status. Loaded before native vector
    /// execution and captured afterward.
    pub mxcsr: u32,
    /// Host-thread MXCSR saved by the trampoline. Helper call boundaries switch
    /// to this value so Rust code never executes under guest FP control state.
    pub host_mxcsr: u32,
    /// Guest IA32_TSC_AUX MSR. RDPID reads this state-backed value rather than
    /// exposing the host thread's processor identifier.
    pub tsc_aux: u32,
    /// Guest PKRU. RDPKRU/WRPKRU use this state-backed value rather than the
    /// host thread's protection-key rights register.
    pub pkru: u32,
    /// Guest XCR0 extended-state enable bitmap.
    pub xcr0: u64,
    /// Components that XGETBV reports as in use for ECX = 1 although their
    /// state is the initial one. The helper of the instruction finds out which
    /// others are in use.
    pub xgetbv1: u64,
    /// Guest CR4. XGETBV deoptimizes unless OSXSAVE (bit 18) is set, allowing
    /// the interpreter to deliver the architectural #UD precisely.
    pub cr4: u64,
    /// Guest CR0. XSETBV checks PE before enforcing CPL0; CLTS checks PE/CPL
    /// and clears TS (bit 3) in this state-backed value.
    pub cr0: u64,
    /// Effective current privilege level derived from CS.RPL, with virtual-8086
    /// mode represented as CPL3.
    pub cpl: u64,
    /// Non-zero when the emulator exposes APX and permits XCR0.APX_F.
    pub apx_enabled: u64,
    /// Address of `extern "C" fn(state, addr, dst_idx, size, zero_upper) -> ok`.
    /// Architectural indices write a complete post-load ZMM slot. The reserved
    /// internal index 32 writes a 1/2/4/8/16/32/64-byte operand to `vector_scratch`
    /// without modifying guest state.
    pub vec_load_fn: u64,
    /// Address of `extern "C" fn(state, addr, src_idx, size) -> ok`.
    /// Indices 0..=31 read ZMM state; reserved internal index 32 reads vector scratch.
    pub vec_store_fn: u64,
    /// Address of `extern "C" fn(state, dst_low, dst_high) -> ok`.
    /// The helper performs one complete APX POP2 stack transfer and commits the
    /// two destinations plus RSP only after the complete 16-byte read succeeds.
    pub pair_load_fn: u64,
    /// Address of `extern "C" fn(state, src_low, src_high) -> ok`.
    /// The helper performs one complete APX PUSH2 stack transfer and commits
    /// RSP only after the complete 16-byte write succeeds.
    pub pair_store_fn: u64,
    /// Architectural MM0-MM7 values. This native ABI carries the emulator's
    /// canonical MMX view used by lifted packed-integer operations.
    pub mm: [u64; 8],
    /// Non-zero only for a region containing admitted native MMX operations. With
    /// 1, the trampoline loads and stores `mm`. With [`X86_MMX_IN_STATE`], the
    /// region does so itself.
    ///
    /// [`X86_MMX_IN_STATE`]: super::X86_MMX_IN_STATE
    pub mmx_active: u64,
    /// Guest architectural x87 tag word. Native `EnterMmx` commits zero and
    /// native `EmptyMmx` commits `0xFFFF` at their exact instruction points;
    /// trampoline `EMMS` affects only host state and must not overwrite it.
    pub x87_tag_word: u64,
    /// Address of `extern "C" fn(state)` implementing the emulator's
    /// deterministic guest CPUID profile. The helper reads EAX/ECX and commits
    /// zero-extended EAX/EBX/ECX/EDX through this structure.
    pub cpuid_fn: u64,
    /// Non-zero when CPUID leaf 7 enumerates Xeon Phi AVX-512 extensions.
    pub cpuid_xeon_phi_avx512: u64,
    /// Non-zero when CPUID leaf 7 enumerates AVX512_VP2INTERSECT.
    pub cpuid_vp2intersect: u64,
    /// Non-zero when CPUID leaf 0x80000001 enumerates SSE4A.
    pub cpuid_sse4a: u64,
    /// IA32_KERNEL_GS_BASE. SWAPGS exchanges this with `gs_base` without ever
    /// executing the host's privileged SWAPGS instruction.
    pub kernel_gs_base: u64,
    /// Address of `extern "C" fn(state)` implementing the emulator's guest
    /// timestamp counter. The helper commits zero-extended EAX and EDX slots;
    /// RDTSCP lowering separately commits guest IA32_TSC_AUX to ECX.
    pub tsc_fn: u64,
    /// Authoritative guest RFLAGS.AC value (zero or one). Host AC is never
    /// loaded because CPL3 alignment checking would expose guest state to the
    /// emulator process as #AC/SIGBUS.
    pub ac_flag: u64,
    /// Guest CR2 page-fault linear-address state. Appended to preserve every
    /// pre-existing native helper ABI offset.
    pub cr2: u64,
    /// Guest CR3 paging-structure root and process-context state.
    pub cr3: u64,
    /// Guest CR8 task-priority state.
    pub cr8: u64,
    /// Guest breakpoint linear-address registers.
    pub dr0: u64,
    pub dr1: u64,
    pub dr2: u64,
    pub dr3: u64,
    /// Guest debug status register.
    pub dr6: u64,
    /// Guest debug control register.
    pub dr7: u64,
    /// Guest IA32_EFER, including processor-maintained LMA state.
    pub efer: u64,
    /// Nonzero when the current guest code segment has CS.L=1.
    pub cs_l: u64,
    /// Low four bits of the current task-register descriptor type.
    pub tr_type: u64,
    /// Address of `extern "C" fn(state, control, value) -> ok`, implementing
    /// canonical MOV-to-control-register validation and TLB synchronization.
    pub control_write_fn: u64,
    /// Address of `extern "C" fn(state, write) -> ok`, implementing the
    /// complete deterministic RDMSR/WRMSR profile.
    pub msr_fn: u64,
    /// IA32_TSC_ADJUST local timestamp-counter offset.
    pub tsc_adjust: u64,
    /// System-call and SYSENTER MSRs not otherwise represented by dedicated
    /// native state fields.
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub fmask: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    /// Address of `extern "C" fn(state) -> ok`, implementing the deterministic
    /// legacy-PMU RDPMC profile and committing EDX:EAX only on success.
    pub pmc_fn: u64,
    /// Address of `extern "C" fn(state, addr, table) -> ok`, implementing one
    /// fault-precise 10-byte SGDT/SIDT memory transfer. `table` is zero for
    /// GDTR and one for IDTR.
    pub descriptor_store_fn: u64,
    /// Address of `extern "C" fn(state, addr, table) -> ok`, implementing one
    /// fault-precise 10-byte LGDT/LIDT memory transfer and committing the
    /// selected implicit descriptor-table state only after the full read.
    pub descriptor_load_fn: u64,
    /// Address of `extern "C" fn(state, selector) -> value`, returning LDTR,
    /// TR, ES, CS, SS, DS, FS, or GS for selector IDs zero through seven after
    /// any prior interpreter callout.
    pub system_selector_fn: u64,
    /// Address of `extern "C" fn(state, operand, encoding) -> ok` for LLDT/LTR,
    /// MOV-Sreg, POP-FS/GS, and LSS/LFS/LGS. Bit zero marks memory, bit one
    /// records REX2/APX, bits 4:2 select the segment register, bit five marks an
    /// 8-byte selector source, and bit six marks a POP stack source. Bit seven
    /// marks a far pointer; then bits 12:8 select its GPR and bits 14:13 encode
    /// its 2-, 4-, or 8-byte offset. All architectural destinations commit only
    /// after source and descriptor effects succeed. Internal tagged namespaces
    /// additionally carry VERR/VERW and LAR/LSL queries through this helper;
    /// they return one for ZF=0, two for ZF=1, and zero for precise replay.
    pub system_selector_load_fn: u64,
    /// Address of `extern "C" fn(state, pointer_address, encoding) -> ok` for
    /// long-mode `FF /5`. Encoding bits 1:0 select W16/W32/W64 and bit two
    /// records a REX2/APX encoding; bit three records an SS-based memory
    /// operand for exact noncanonical-address fault selection. Success commits
    /// CS and dynamic `exit_pc`.
    pub far_jump_fn: u64,
    /// Address of `extern "C" fn(state, pointer_address, encoding, return_pc)
    /// -> ok` for long-mode `FF /3`. Success commits the complete far-CALL
    /// frame plus `CS:RIP:RSP[:SS]` and leaves the dynamic target in `exit_pc`.
    pub far_call_fn: u64,
    /// Address of `extern "C" fn(state, encoding) -> ok` for protected
    /// IA-32e `CA`/`CB`. Encoding bits 1:0 select W16/W32/W64, bit two records
    /// REX2/APX, and bits 31:16 carry the immediate parameter-release count.
    pub far_return_fn: u64,
    /// Guest RFLAGS.IF/IOPL/VM/VIF/VIP shadow. These control fields cannot be
    /// imported into or recovered from the host thread's user-mode RFLAGS.
    pub interrupt_flags: u64,
    /// Address of `extern "C" fn(state, requires_apx) -> ok`, implementing the
    /// architectural CLI privilege/virtualization decision and committing only
    /// IF or VIF in `interrupt_flags` on success.
    pub cli_fn: u64,
    /// Zero or one STI/MOV-SS maskable-interrupt shadow. This field is distinct
    /// from architectural RFLAGS and survives immediate native-to-direct
    /// handoff at a successful serializing frontier.
    pub interrupt_inhibit: u64,
    /// Address of `extern "C" fn(state, requires_apx) -> ok`, implementing the
    /// architectural STI privilege/VIP decision and committing IF/VIF plus the
    /// interrupt shadow only on success.
    pub sti_fn: u64,
    /// Address of `extern "C" fn(state, addr, requires_apx) -> ok`, applying
    /// INVLPG's dynamic validity checks and synchronizing every translation-
    /// dependent cache in the owning vCPU for a canonical linear address.
    pub invlpg_fn: u64,
    /// Address of `extern "C" fn(state, kind, operand64) -> ok` implementing
    /// Intel SYSENTER (`kind=0`) and SYSEXIT (`kind=1`). Success installs the
    /// fixed CS/SS caches through the owning vCPU and commits dynamic RSP/RIP
    /// through `gpr[4]` and `exit_pc`; failure requests exact direct replay.
    pub fast_system_transfer_fn: u64,
    /// Address of `extern "C" fn(state, addr, type, requires_apx) -> ok`.
    /// The helper reads and validates one complete 128-bit INVPCID descriptor,
    /// then synchronizes every translation-dependent cache in the owning vCPU.
    pub invpcid_fn: u64,
    /// Model MSRs are appended so every established native helper ABI offset
    /// above remains stable.
    pub misc_enable: u64,
    pub pat: u64,
    pub umwait_control: u64,
    /// Non-zero when a region reads or writes vector state directly through
    /// `zmm` without activating the host AVX-512 entry trampoline. Interpreter
    /// callouts use this marker to synchronize the same state-backed image. With
    /// [`X86_VECTORS_IN_STATE`], `k` has the opmasks as well.
    ///
    /// [`X86_VECTORS_IN_STATE`]: super::X86_VECTORS_IN_STATE
    pub xmm_state_active: u64,
    /// Non-zero when a region reads or writes architectural MXCSR without
    /// activating the native vector entry trampoline. Interpreter callouts use
    /// this marker to synchronize `mxcsr` independently of the vector file.
    pub mxcsr_state_active: u64,
    /// Nonarchitectural helper transfer slot used by exact fused vector-memory
    /// sequences. It is never imported or exported by the native trampoline.
    pub vector_scratch: [u64; 8],
    /// Non-zero when CPUID leaf 0x80000001 enumerates TBM. This field is
    /// append-only so every established native helper/state offset is stable.
    pub cpuid_tbm: u64,
    /// Non-zero when CPUID leaf 0x80000001 enumerates XOP. This field is
    /// append-only so every established native helper/state offset is stable.
    pub cpuid_xop: u64,
    /// Address of `extern "C" fn(state, addr, cmp, add, size, cc) -> ok`,
    /// implementing one original-VEX CMPccXADD transaction. This field is
    /// append-only so every established native helper/state offset is stable.
    pub cmpccxadd_fn: u64,
    /// Address of `extern "C" fn(state, port, size, transfer) -> ok`.
    /// The helper validates dynamic I/O permission and publishes one external
    /// exit through `io_request`; it never executes a host port instruction.
    /// Bit 0 of `transfer` is the output direction and bits 11:8 are the length
    /// of the instruction in bytes.
    pub io_fn: u64,
    /// Packed native-to-vCPU port-I/O request. Bits 15:0 are the port, bits
    /// 23:16 the byte width, bit 24 the output direction, bits 28:25 the length
    /// of the instruction, and bits 63:32 the zero-extended output value. Zero
    /// denotes no request.
    pub io_request: u64,
    /// Address of `extern "C" fn(state, allocation, nesting, width,
    /// requires_apx) -> ok`, implementing one complete long-mode ENTER stack
    /// transaction. This field is append-only so established offsets remain
    /// stable.
    pub enter_fn: u64,
    /// Address of `extern "C" fn(state, kind, width, requires_apx,
    /// native_rflags) -> ok`, implementing one complete long-mode PUSHF/POPF
    /// transaction. `kind` is zero for push and one for pop.
    pub stack_flags_fn: u64,
    /// Complete architectural post-POPF RFLAGS. This separate channel is
    /// required because host user-mode POPFQ cannot import guest IF/IOPL/TF/AC.
    pub stack_flags_rflags: u64,
    /// Exactly one after a successful POPF transaction; zero for every other
    /// native exit. The CPU marshal uses the complete image above only then.
    pub stack_flags_rflags_valid: u64,
    /// Exact x87 environment fields used by state-backed native operations.
    pub x87_control_word: u64,
    pub x87_status_word: u64,
    pub x87_data_ptr: u64,
    pub x87_instr_ptr: u64,
    pub x87_last_opcode: u64,
    /// Non-zero when a native region reads or writes the x87 environment or
    /// tag word. Interpreter callouts use it to synchronize the environment.
    pub x87_state_active: u64,
    /// Bits 63:0 (the significand, with its explicit integer bit) of the
    /// direct engine's eight physical x87 registers R0-R7 in their exact
    /// binary80 encoding; bits 79:64 are in `x87_payload_high`.
    pub x87_payload: [u64; 8],
    /// Non-zero when `x87_payload` participates in native execution or an
    /// interpreter callout. This separate append-only marker preserves the
    /// behavior of legacy manually constructed call frames that carry only the
    /// environment channel.
    pub x87_payload_active: u64,
    /// Exact partial-completion frontier for native EVEX gather/scatter.
    /// Zero denotes an ordinary instruction boundary; values 1..=16 encode
    /// the failed/deferred lane index plus one. Only a failed lane helper
    /// publishes this marker, after all lower active lanes have committed.
    /// It is execution metadata, never architectural state or a replay mask.
    pub x86_vsib_frontier_lane_plus_one: u64,
    /// Dynamic ordinal of the last native VSIB instruction entered in this
    /// region. Incremented after its mode/feature guards and before lane work;
    /// distinguishes repeated visits to one guest PC in a native loop.
    pub x86_vsib_instruction_ordinal: u64,
    /// Address of [`super::X86AtomicRmwFn`]. One call executes the entire
    /// admitted SeqCst scalar AtomicRmw transaction and returns its original
    /// memory value. Zero or callback failure deoptimizes before flags or
    /// register writeback; ordinary load/store callbacks are never substituted.
    /// Append-only execution metadata, not serialized architectural state.
    pub atomic_rmw_fn: u64,
    /// Bits 79:64 (the sign in bit 15 and the biased exponent) of each
    /// physical x87 register, in the low 16 bits of its slot; the rest of
    /// each slot is zero. Append-only; synchronized with `x87_payload`.
    pub x87_payload_high: [u64; 8],
    /// Absolute wrapping guest retirement count, synchronized at native entry,
    /// successful instruction boundaries, interpreter callouts, and exit.
    pub retired_count: u64,
    /// One for a runtime retirement-aware frame; legacy helper frames use zero.
    pub retirement_active: u64,
    /// Optional `extern "C" fn(state) -> CR8+1`; zero result deoptimizes.
    /// The real CPU supplies a live controller read. Zero pointer retains the
    /// standalone GuestRegs projection. Append-only, never serialized.
    pub control_read_fn: u64,
    /// Optional `extern "C" fn(state, addr, op_tag, st_fop, guest_pc) -> ok`
    /// executing helper-backed x87 control/data operations against plain RAM
    /// and the marshalled binary80 x87 state. Zero pointer or zero return
    /// deoptimizes cleanly at `guest_pc`. Append-only, never serialized.
    pub x87_op_fn: u64,
    /// Optional `extern "C" fn(state, addr, flags) -> ok` executing atomic
    /// `CMPXCHG8B`/`CMPXCHG16B` against plain RAM. Updates `RAX`, `RDX`, and
    /// `RFLAGS.ZF` on success; zero deoptimizes cleanly at `guest_pc`.
    /// Append-only, never serialized.
    pub cmpxchg8b16b_fn: u64,
    /// Optional `extern "C" fn(state, addr, op_tag) -> ok` executing
    /// `FXSAVE`/`FXRSTOR`/`XSAVE*`/`XRSTOR*` against plain RAM and marshalled
    /// x87/MXCSR/vector/EGPR state. Zero deoptimizes cleanly at `guest_pc`.
    /// Append-only, never serialized.
    pub xsave_fn: u64,
    /// Optional `extern "C" fn(state, addr, kind_tag) -> ok` validating
    /// `CLFLUSH`/`CLFLUSHOPT`/`CLWB` canonicality and read permissions against
    /// guest memory. Zero deoptimizes cleanly at `guest_pc`. Append-only.
    pub cache_control_fn: u64,
    /// Optional `extern "C" fn(state, guest_pc, expected_next_pc) -> ok`
    /// executing one guest instruction via the direct interpreter when the host
    /// lacks the required ISA extension. Returns `1` to resume native execution
    /// at `expected_next_pc`, or `0` after publishing `exit_pc`. Append-only.
    pub insn_fallback_fn: u64,
    /// Optional `extern "C" fn(state, tag) -> ok` executing one fault-precise,
    /// SMC-safe `MOVS`/`STOS`/`LODS`/`SCAS`/`CMPS` string operation (with
    /// optional `REP`/`REPE`/`REPNE`). Commits partial progress before deopt on
    /// fault or code-page collision. Append-only.
    pub string_op_fn: u64,
    /// Native code takes a guarded backward edge only while `retired_count` is
    /// below this number. Otherwise it looks for a request of the runtime and
    /// moves the limit on, up to `loop_end`. Zero in both leaves the region at
    /// the first such edge. See [`Self::permit_loops`]. Append-only.
    pub loop_limit: u64,
    /// Guest CS descriptor linear base for segmented non-64-bit addressing. Append-only.
    pub cs_base: u64,
    /// Guest DS descriptor linear base for segmented non-64-bit addressing. Append-only.
    pub ds_base: u64,
    /// Guest ES descriptor linear base for segmented non-64-bit addressing. Append-only.
    pub es_base: u64,
    /// Guest SS descriptor linear base for segmented non-64-bit addressing. Append-only.
    pub ss_base: u64,
    /// Pointer to `Mmu::jit_read_tlb` (`[JitFastTlbEntry; 1024]`), or
    /// [`x86_disabled_tlb`] when inline fast-TLB reads are disabled for this
    /// invocation. Native code reads the table without a test, so this is never
    /// null. Append-only.
    pub jit_read_tlb: u64,
    /// As `jit_read_tlb`, for `Mmu::jit_write_tlb` and writes. Append-only.
    pub jit_write_tlb: u64,
    /// Optional atomic compare-and-swap helper (`X86AtomicCasFn`) executing one
    /// indivisible host-atomic CAS on plain RAM for `OpKind::Cas` / `LOCK CMPXCHG`.
    /// Append-only.
    pub cas_fn: u64,
    /// Pointer to this vCPU's `VcpuKick` atomic bits (`*const AtomicU32`, or `0`
    /// in standalone frames). Checked on budgeted backward edges without touching
    /// guest RFLAGS for sub-microsecond asynchronous preemption. Append-only.
    pub exit_request_ptr: u64,
    /// Pointer to [`X86_CHAIN_ENTRIES`] of [`X86ChainEntry`], the regions that
    /// native code can continue in without the run loop. Used only while
    /// `chain_limit` is not zero. Append-only.
    pub chain_table: u64,
    /// Native code continues in another region only while `retired_count` is
    /// below this number. Zero returns to the run loop behind each region.
    /// Append-only.
    pub chain_limit: u64,
    /// Pointer to a word that is not zero while the run loop has to see a store
    /// to guest code before the next region starts. Used only while
    /// `chain_limit` is not zero. Append-only.
    pub chain_stop: u64,
    /// Pointer to 16 bits that are not zero while the CPU has to compare its
    /// native code with the guest memory behind the next serializing
    /// instruction. A region that continues behind such an instruction ends
    /// there then. Append-only.
    pub source_checks: u64,
    /// `retired_count` behind the last STI that has set RFLAGS.IF in native
    /// code. The interrupt shadow of that STI lasts while the two are equal.
    /// Append-only.
    pub interrupt_shadow: u64,
    /// Guest RFLAGS without the status flags, DF, AC and the bits of
    /// `interrupt_flags`. Native code never changes them. Append-only.
    pub fixed_rflags: u64,
    /// Values of `jit_read_tlb` and `jit_write_tlb` with RFLAGS.AC clear and
    /// set, from which CLAC and STAC select. Append-only.
    pub tlbs_by_ac: [[u64; 2]; 2],
    /// Highest target of a near transfer outside of 64-bit code: the limit of
    /// CS. Append-only.
    pub near_target_limit: u64,
    /// The CPL if native code can set RFLAGS.IF itself. `u64::MAX` while the run
    /// loop has to see that interrupts are possible again, so that a helper sets
    /// IF and the region ends. Append-only.
    pub interrupt_enable_cpl: u64,
    /// [`X86LevelChangeFn`](super::X86LevelChangeFn) for the entries of
    /// `chain_table` that are SYSCALL, SYSRET or IRETQ. Append-only.
    pub level_change_fn: u64,
    /// Highest value that native code can give `loop_limit`. Append-only.
    pub loop_end: u64,
    /// Zero if nothing depends on the order in which the CPU reads, because no other
    /// one of the guest runs at the same time. A repeated comparison then reads blocks
    /// of elements. Append-only.
    pub reads_in_order: u64,
    /// Values of the vector sequence in progress for which a host without AVX2
    /// has no register. They have no meaning at the end of an instruction.
    /// Append-only.
    pub vector_spill: X86VectorSpill,
}

/// Slots of [`X86VectorSpill`].
pub const X86_VECTOR_SPILL_SLOTS: usize = 96;

/// Memory for vectors of 128 bits, aligned as the memory operands of SSE
/// instructions require.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86VectorSpill(pub [[u64; 2]; X86_VECTOR_SPILL_SLOTS]);

/// Instructions between two looks of a native loop for a request of the runtime.
pub const X86_LOOP_SLICE: u64 = 4096;

/// For [`GuestRegs::source_checks`] in a frame without a CPU.
static NO_SOURCE_CHECKS: u16 = 0;

/// Slots of the table behind [`GuestRegs::chain_table`].
const X86_CHAIN_SLOTS: usize = 1 << (32 - X86_CHAIN_SLOT_SHIFT);

/// Entries of the table. A region can use the slot behind its own one.
pub const X86_CHAIN_ENTRIES: usize = X86_CHAIN_SLOTS + 1;

/// Factor and right shift that turn the low half of a guest PC into a slot.
pub const X86_CHAIN_SLOT_FACTOR: u32 = 0x9E37_79B1;
pub const X86_CHAIN_SLOT_SHIFT: u32 = 20;

/// Native entry of a region in [`GuestRegs::chain_table`]. It is in the slot
/// that [`x86_chain_slot`] assigns to its guest PC or in the one behind it.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86ChainEntry {
    /// Value that `exit_pc` has for the guest PC of the entry.
    pub guest_pc: u64,
    /// Host address to continue at. The code expects the machine state in which
    /// the native entry trampoline calls a region.
    pub host_address: u64,
    /// Host address of the region. It differs from `host_address` if code in
    /// front of the region has to load its vector registers. The entry of an
    /// [`X86LevelChange`](super::X86LevelChange) has its guest PC here.
    pub region_address: u64,
    /// Host address to continue at under the convention of
    /// [`chain_link`](super::chain_link), from a region that keeps its frame.
    pub linked_address: u64,
    /// The same from a region that also leaves the guest MXCSR in the host.
    pub mxcsr_address: u64,
}

impl X86ChainEntry {
    /// Content of an empty slot. No code runs at this PC, because it is not
    /// canonical with 48 or 57 address bits.
    pub const EMPTY: Self = Self {
        guest_pc: 1 << 62,
        host_address: 0,
        region_address: 0,
        linked_address: 0,
        mxcsr_address: 0,
    };
}

/// First slot of `guest_pc` in [`GuestRegs::chain_table`].
pub const fn x86_chain_slot(guest_pc: u64) -> usize {
    let product = (guest_pc as u32).wrapping_mul(X86_CHAIN_SLOT_FACTOR);
    (product >> X86_CHAIN_SLOT_SHIFT) as usize
}

/// Table for [`GuestRegs::jit_read_tlb`] and [`GuestRegs::jit_write_tlb`] in
/// which no address has an entry.
#[repr(C, align(64))]
struct DisabledTlb([[u64; 2]; 1024]);

/// Each entry has a tag that native code never compares with, because bits
/// 11:6 of the value it looks for are zero, and an unused distance.
static DISABLED_TLB: DisabledTlb = DisabledTlb([[u64::MAX, 0]; 1024]);

/// Address of a table that sends every access of native code to its helper.
#[inline(always)]
pub fn x86_disabled_tlb() -> u64 {
    &raw const DISABLED_TLB as u64
}

pub const X86_VECTOR_STATE_INACTIVE: u64 = 0;
pub const X86_VECTOR_STATE_K64: u64 = 1;
pub const X86_VECTOR_STATE_K16: u64 = 2;
pub const X86_VECTOR_STATE_YMM16: u64 = 3;
pub const X86_VECTOR_STATE_XMM16: u64 = 4;

impl Default for GuestRegs {
    fn default() -> Self {
        Self {
            gpr: [0; X86_GUEST_GPR_COUNT],
            rflags: 0,
            exit_pc: 0,
            ctx: 0,
            load_fn: 0,
            store_fn: 0,
            fs_base: 0,
            gs_base: 0,
            call_fn: 0,
            zmm: [[0; 8]; 32],
            k: [0; 8],
            vector_active: X86_VECTOR_STATE_INACTIVE,
            mxcsr: 0x1F80,
            host_mxcsr: 0,
            tsc_aux: 0,
            pkru: 0,
            xcr0: 1,
            xgetbv1: 0,
            cr4: 0,
            cr0: 0,
            cpl: 0,
            apx_enabled: 0,
            vec_load_fn: 0,
            vec_store_fn: 0,
            pair_load_fn: 0,
            pair_store_fn: 0,
            mm: [0; 8],
            mmx_active: 0,
            x87_tag_word: 0xFFFF,
            cpuid_fn: 0,
            cpuid_xeon_phi_avx512: 0,
            cpuid_vp2intersect: 0,
            cpuid_sse4a: 0,
            kernel_gs_base: 0,
            tsc_fn: 0,
            ac_flag: 0,
            cr2: 0,
            cr3: 0,
            cr8: 0,
            dr0: 0,
            dr1: 0,
            dr2: 0,
            dr3: 0,
            dr6: 0,
            dr7: 0,
            efer: 0,
            cs_l: 0,
            tr_type: 0,
            control_write_fn: 0,
            msr_fn: 0,
            tsc_adjust: 0,
            star: 0,
            lstar: 0,
            cstar: 0,
            fmask: 0,
            sysenter_cs: 0,
            sysenter_esp: 0,
            sysenter_eip: 0,
            pmc_fn: 0,
            descriptor_store_fn: 0,
            descriptor_load_fn: 0,
            system_selector_fn: 0,
            system_selector_load_fn: 0,
            far_jump_fn: 0,
            far_call_fn: 0,
            far_return_fn: 0,
            interrupt_flags: 0,
            cli_fn: 0,
            interrupt_inhibit: 0,
            sti_fn: 0,
            invlpg_fn: 0,
            fast_system_transfer_fn: 0,
            invpcid_fn: 0,
            misc_enable: rax_model_x86_64::system::IA32_MISC_ENABLE_RESET,
            pat: rax_model_x86_64::system::IA32_PAT_RESET,
            umwait_control: 0,
            xmm_state_active: 0,
            mxcsr_state_active: 0,
            vector_scratch: [0; 8],
            cpuid_tbm: 0,
            cpuid_xop: 0,
            cmpccxadd_fn: 0,
            io_fn: 0,
            io_request: 0,
            enter_fn: 0,
            stack_flags_fn: 0,
            stack_flags_rflags: 0,
            stack_flags_rflags_valid: 0,
            x87_control_word: 0x037F,
            x87_status_word: 0,
            x87_data_ptr: 0,
            x87_instr_ptr: 0,
            x87_last_opcode: 0,
            x87_state_active: 0,
            x87_payload: [0; 8],
            x87_payload_active: 0,
            x86_vsib_frontier_lane_plus_one: 0,
            x86_vsib_instruction_ordinal: 0,
            atomic_rmw_fn: 0,
            x87_payload_high: [0; 8],
            retired_count: 0,
            retirement_active: 0,
            control_read_fn: 0,
            x87_op_fn: 0,
            cmpxchg8b16b_fn: 0,
            xsave_fn: 0,
            cache_control_fn: 0,
            insn_fallback_fn: 0,
            string_op_fn: 0,
            loop_limit: 0,
            cs_base: 0,
            ds_base: 0,
            es_base: 0,
            ss_base: 0,
            jit_read_tlb: x86_disabled_tlb(),
            jit_write_tlb: x86_disabled_tlb(),
            cas_fn: 0,
            exit_request_ptr: 0,
            chain_table: 0,
            chain_limit: 0,
            chain_stop: 0,
            source_checks: &raw const NO_SOURCE_CHECKS as u64,
            interrupt_shadow: u64::MAX,
            fixed_rflags: 0x2,
            tlbs_by_ac: [[x86_disabled_tlb(); 2]; 2],
            near_target_limit: u64::MAX,
            interrupt_enable_cpl: u64::MAX,
            level_change_fn: 0,
            loop_end: 0,
            reads_in_order: 1,
            vector_spill: X86VectorSpill([[0; 2]; X86_VECTOR_SPILL_SLOTS]),
        }
    }
}

impl GuestRegs {
    const IO_OUTPUT_BIT: u64 = 1 << 24;
    const IO_LENGTH_SHIFT: u32 = 25;
    const IO_LENGTH_MASK: u64 = 0xF;
    const IO_RESERVED_MASK: u64 = 0xE000_0000;

    /// Let the native code that starts next take guarded backward edges while it
    /// has completed less than `instructions`. Each of them starts another pass,
    /// which completes at most as many instructions as the longest path between
    /// two such edges. `is_requested` says that the runtime has a request: then
    /// the first edge leaves the region.
    pub fn permit_loops(&mut self, instructions: u64, is_requested: bool) {
        let first_slice = if is_requested { 0 } else { X86_LOOP_SLICE };
        let count = self.retired_count;
        self.loop_limit = count.wrapping_add(instructions.min(first_slice));
        self.loop_end = count.wrapping_add(instructions);
    }

    /// Whether maskable interrupts wait for the next instruction, because the
    /// last one has set RFLAGS.IF or loaded SS.
    pub fn inhibits_interrupts(&self) -> bool {
        self.interrupt_inhibit != 0 || self.interrupt_shadow == self.retired_count
    }

    /// Whether native code completes reads with an inline table in this
    /// invocation.
    #[inline(always)]
    pub fn has_read_tlb(&self) -> bool {
        self.jit_read_tlb != x86_disabled_tlb()
    }

    /// Whether native code completes writes with an inline table in this
    /// invocation.
    #[inline(always)]
    pub fn has_write_tlb(&self) -> bool {
        self.jit_write_tlb != x86_disabled_tlb()
    }

    /// Install one complete architectural vector register.
    pub fn set_zmm(&mut self, index: usize, value: [u64; 8]) {
        self.zmm[index] = value;
    }

    /// Read one complete architectural vector register.
    pub fn get_zmm(&self, index: usize) -> [u64; 8] {
        self.zmm[index]
    }

    /// Publish one validated external port-I/O exit for post-trampoline
    /// delivery. The packed channel stays append-only and allocation-free.
    pub fn set_io_request(&mut self, port: u16, size: u8, output: bool, value: u32) {
        debug_assert!(matches!(size, 1 | 2 | 4));
        debug_assert!(output || value == 0);
        self.io_request = u64::from(port)
            | (u64::from(size) << 16)
            | (if output { Self::IO_OUTPUT_BIT } else { 0 })
            | (u64::from(value) << 32);
    }

    /// Add the length of the port instruction to the published request.
    pub fn set_io_instruction_length(&mut self, length: u8) {
        debug_assert!(u64::from(length) <= Self::IO_LENGTH_MASK);
        self.io_request |= (u64::from(length) & Self::IO_LENGTH_MASK) << Self::IO_LENGTH_SHIFT;
    }

    /// Length of the port instruction that published the current request, in
    /// bytes. Zero if it is not known.
    pub fn io_instruction_length(&self) -> u8 {
        (self.io_request >> Self::IO_LENGTH_SHIFT & Self::IO_LENGTH_MASK) as u8
    }

    /// Consume a packed I/O request, rejecting every reserved or malformed
    /// state. Tuple fields are `(port, size_bytes, output, output_value)`.
    pub fn take_io_request(&mut self) -> Option<(u16, u8, bool, u32)> {
        let request = std::mem::take(&mut self.io_request);
        let size = ((request >> 16) & 0xFF) as u8;
        let output = request & Self::IO_OUTPUT_BIT != 0;
        let value = (request >> 32) as u32;
        let value_fits_width = match size {
            1 => value <= u32::from(u8::MAX),
            2 => value <= u32::from(u16::MAX),
            4 => true,
            _ => false,
        };
        if request == 0
            || request & Self::IO_RESERVED_MASK != 0
            || !matches!(size, 1 | 2 | 4)
            || (!output && value != 0)
            || !value_fits_width
        {
            return None;
        }
        Some((request as u16, size, output, value))
    }
}

#[cfg(test)]
mod tests {
    use super::GuestRegs;

    #[test]
    fn port_io_consumes_each_request_even_when_malformed() {
        let mut registers = GuestRegs::default();

        registers.set_io_request(0xffff, 4, true, u32::MAX);
        assert_eq!(
            registers.take_io_request(),
            Some((0xffff, 4, true, u32::MAX))
        );
        assert_eq!(registers.take_io_request(), None);

        registers.set_io_request(0xffff, 4, true, u32::MAX);
        assert_eq!(registers.io_instruction_length(), 0);
        registers.set_io_instruction_length(15);
        assert_eq!(registers.io_instruction_length(), 15);
        assert_eq!(
            registers.take_io_request(),
            Some((0xffff, 4, true, u32::MAX))
        );

        registers.set_io_request(0, 1, true, 0x100);
        assert_eq!(registers.take_io_request(), None);
        assert_eq!(registers.io_request, 0);
    }
}
