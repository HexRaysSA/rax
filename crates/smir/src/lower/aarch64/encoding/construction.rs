use rax_core::extensions::aarch64::{self as extensions, Extensions};

use super::super::*;

/// The extensions that a new lowerer uses. On other hosts, where the code is only
/// examined, it has the instructions of all.
fn available_extensions() -> Extensions {
    if cfg!(target_arch = "aarch64") {
        extensions::host()
    } else {
        Extensions::ALL.without(extensions::hidden())
    }
}

impl Aarch64Lowerer {
    pub fn new() -> Self {
        let has = |extension| available_extensions().contains(extension);
        Self {
            code: CodeBuffer::with_capacity(1024),
            block_offsets: HashMap::new(),
            next_block: None,
            branch_fixups: Vec::new(),
            relocations: Vec::new(),
            native_exits: HashMap::new(),
            x86_instruction_retirement: false,
            native_exit_edges: HashMap::new(),
            guest_call_exits: false,
            guest_interworking_call_exits: false,
            guest_indirect_exits: false,
            x86_guest_state_guards: false,
            mem_helpers: false,
            mem_helper_fp_state: false,
            uses_fp_state: false,
            pauth_helpers: false,
            pauth_fp_helpers: false,
            mem_helper_addr_width: OpWidth::W64,
            flagm_available: has(Extensions::FLAGM),
            flagm2_available: has(Extensions::FLAGM2),
            fp16_available: has(Extensions::FP16),
            crc_available: has(Extensions::CRC),
            lse_available: has(Extensions::LSE),
            dotprod_available: has(Extensions::DOTPROD),
            i8mm_available: has(Extensions::I8MM),
            bf16_available: has(Extensions::BF16),
            pmull_available: has(Extensions::PMULL),
            hybrid_state_regs: false,
            virtual_slots: Default::default(),
            virtual_frame_size: 0,
            value_readers: Default::default(),
            fast_tlb_enabled: false,
            recent_pages: false,
            scattered_accesses: Default::default(),
            tagged_memory: None,
            expecting: Default::default(),
            host_monitor: false,
            deferred_mem_slow_paths: Vec::new(),
            vector_constants: Vec::new(),
            fallback_blocks: HashMap::new(),
            budgeted_native_exit_edges: false,
            block_insn_counts: HashMap::new(),
            block_pc: 0,
            state_transfer: None,
            linked: None,
            enforce_retirement_budget: false,
            aarch64_control_exits: false,
            atomic_pair_helpers: false,
            require_word_aligned_pairs: false,
            x86_canonical_cf: false,
            tso_strategy: ResolvedTsoStrategy::Relaxed,
            x86_simd: Default::default(),
        }
    }

    /// Enable fault-atomic `pair_load_fn`/`pair_store_fn` lowering for
    /// `LoadPair`/`StorePair` when `mem_helpers` is enabled. Pairs of V
    /// registers use `vec_pair_load_fn`/`vec_pair_store_fn` and are rejected
    /// without this setting.
    pub fn set_atomic_pair_helpers(&mut self, enable: bool) {
        self.atomic_pair_helpers = enable;
    }

    /// Require 4-byte alignment on helper-backed `LoadPair`/`StorePair`
    /// (`LDRD`/`STRD`), exiting cleanly at `guest_pc` before touching memory
    /// when `addr & 3 != 0`.
    pub fn set_require_word_aligned_pairs(&mut self, enable: bool) {
        self.require_word_aligned_pairs = enable;
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_crc_available_for_test(&mut self, available: bool) {
        self.crc_available = available;
        self.code.set_a64_extensions(Extensions::CRC, available);
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_lse_available_for_test(&mut self, available: bool) {
        self.lse_available = available;
        self.code.set_a64_extensions(Extensions::LSE, available);
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_dotprod_available_for_test(&mut self, available: bool) {
        self.dotprod_available = available;
        self.code.set_a64_extensions(Extensions::DOTPROD, available);
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_i8mm_available_for_test(&mut self, available: bool) {
        self.i8mm_available = available;
        self.code.set_a64_extensions(Extensions::I8MM, available);
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_bf16_available_for_test(&mut self, available: bool) {
        self.bf16_available = available;
        self.code.set_a64_extensions(Extensions::BF16, available);
    }

    #[cfg(any(test, feature = "test-instrumentation"))]
    pub fn set_pmull_available_for_test(&mut self, available: bool) {
        self.pmull_available = available;
        self.code.set_a64_extensions(Extensions::PMULL, available);
    }

    /// Mark frontier blocks as native-exit stubs (block id → resume guest PC).
    /// Call before `lower_function`. See [`Aarch64Lowerer::native_exits`].
    pub fn set_native_exits(&mut self, exits: HashMap<BlockId, u64>) {
        self.native_exits = exits;
    }

    /// Mark frontier-crossing control-flow edges as native-exit stubs
    /// (`(source, target)` → resume guest PC). Call before `lower_function`.
    pub fn set_native_exit_edges(&mut self, exits: HashMap<(BlockId, BlockId), u64>) {
        self.native_exit_edges = exits;
    }

    pub(in crate::lower::aarch64) fn emit(&mut self, word: u32) {
        self.code.emit_a64(word);
    }

    /// Emit a native-exit stub: record `resume_pc` into the guest state struct's
    /// PC field (via the state pointer in `A64_STATE_REG` = x28) and `ret` to
    /// the entry trampoline. The scratch register is spilled to the host stack
    /// around its use so the live guest GPRs the trampoline must write back are
    /// left intact.
    pub(in crate::lower::aarch64) fn emit_native_exit(
        &mut self,
        resume_pc: u64,
    ) -> Result<(), LowerError> {
        const SCRATCH: u8 = 9;
        if self.emit_linked_exit(resume_pc, Aarch64GuestRegs::EXIT_REASON_FRONTIER)? {
            return Ok(());
        }
        self.emit_push_scratch(SCRATCH); // str x9, [sp, #-16]!
        self.emit_mov_imm(SCRATCH, resume_pc as i64, OpWidth::W64)?;
        // str x9, [x28, #A64_GUEST_PC_OFFSET]  (64-bit unsigned scaled offset)
        self.emit_ldst_unsigned(SCRATCH, A64_STATE_REG, 3, 0b00, A64_GUEST_PC_OFFSET / 8);
        self.emit_mov_imm(SCRATCH, A64_EXIT_VALID, OpWidth::W64)?;
        self.emit_ldst_unsigned(
            SCRATCH,
            A64_STATE_REG,
            3,
            0b00,
            A64_GUEST_EXIT_FLAGS_OFFSET / 8,
        );
        self.emit_pop_scratch(SCRATCH); // ldr x9, [sp], #16
        self.emit_virtual_frame_epilogue()?;
        self.emit(0xd65f_03c0); // ret
        Ok(())
    }
}
