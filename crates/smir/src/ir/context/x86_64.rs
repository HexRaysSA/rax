//! x86 register files and system state for SMIR execution.

use super::VecValue;
use crate::ir::types::X86Reg;

/// x87 architectural state used by x86-64 SMIR execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X86X87State {
    /// x87 control word (FCW).
    pub control_word: u16,
    /// x87 status word (FSW), including TOP in bits 13:11.
    pub status_word: u16,
    /// Full two-bit-per-register x87 tag word.
    pub tag_word: u16,
    /// Last x87 data-operand pointer.
    pub data_ptr: u64,
    /// Last x87 instruction pointer.
    pub instr_ptr: u64,
    /// Last x87 opcode (11 significant bits architecturally).
    pub last_opcode: u16,
    /// Physical x87 registers R0-R7 in exact 80-bit memory encoding. Logical
    /// ST(i) is selected through TOP; unused high padding is deliberately not
    /// stored here because FXSAVE supplies six reserved bytes per slot.
    pub regs: [[u8; 10]; 8],
}

impl Default for X86X87State {
    fn default() -> Self {
        Self {
            control_word: 0x037F,
            status_word: 0,
            tag_word: 0xFFFF,
            data_ptr: 0,
            instr_ptr: 0,
            last_opcode: 0,
            regs: [[0; 10]; 8],
        }
    }
}

impl X86X87State {
    /// Canonical x87 QNaN floating-point indefinite value in little-endian
    /// double-extended memory format: FFFF_C000000000000000h.
    pub const INDEFINITE: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0xC0, 0xFF, 0xFF];

    /// Architectural TOP value encoded in FSW bits 13:11.
    pub fn top(&self) -> u8 {
        ((self.status_word >> 11) & 7) as u8
    }

    /// FINIT/FNINIT environment reset. Physical register payloads are
    /// preserved and made inaccessible by setting every tag to empty.
    pub fn init(&mut self) {
        self.control_word = 0x037F;
        self.status_word = 0;
        self.tag_word = 0xFFFF;
        self.data_ptr = 0;
        self.instr_ptr = 0;
        self.last_opcode = 0;
    }

    /// FCLEX/FNCLEX clears exception flags, stack fault, error summary, and
    /// busy while preserving condition codes and TOP.
    pub fn clear_exceptions(&mut self) {
        self.status_word &= !0x80FF;
    }

    /// Load the control word. An exception flag that it unmasks is pending from
    /// here on.
    pub fn set_control_word(&mut self, control_word: u16) {
        self.control_word = control_word;
        self.update_error_summary();
    }

    /// Set ES if FCW does not mask an exception flag, and B to ES (SDM Vol. 1,
    /// section 8.1.3.3). This follows a change of the flags or their masks.
    pub fn update_error_summary(&mut self) {
        const EXCEPTIONS: u16 = 0x003F;
        const SUMMARY: u16 = 0x8080;
        self.status_word &= !SUMMARY;
        if self.status_word & !self.control_word & EXCEPTIONS != 0 {
            self.status_word |= SUMMARY;
        }
    }

    /// Map logical ST(i) to its physical R0-R7 register.
    pub fn physical_index(&self, logical_index: u8) -> usize {
        ((self.top().wrapping_add(logical_index)) & 7) as usize
    }

    /// Read the full-tag classification of one physical register.
    pub fn physical_tag(&self, physical_index: usize) -> u16 {
        (self.tag_word >> ((physical_index & 7) * 2)) & 3
    }

    /// Write the full-tag classification of one physical register.
    pub fn set_physical_tag(&mut self, physical_index: usize, tag: u16) {
        let shift = (physical_index & 7) * 2;
        self.tag_word = (self.tag_word & !(3 << shift)) | ((tag & 3) << shift);
    }

    /// Read the full-tag classification of logical ST(i).
    pub fn tag(&self, logical_index: u8) -> u16 {
        self.physical_tag(self.physical_index(logical_index))
    }

    /// Whether logical ST(i) is empty.
    pub fn is_empty(&self, logical_index: u8) -> bool {
        self.tag(logical_index) == 3
    }

    /// Set TOP while preserving all other status-word fields.
    pub fn set_top(&mut self, top: u8) {
        self.status_word = (self.status_word & !0x3800) | (((top & 7) as u16) << 11);
    }

    /// Mark ST(0) empty and advance TOP by one.
    pub fn pop(&mut self) {
        let physical = self.physical_index(0);
        self.set_physical_tag(physical, 3);
        self.set_top(self.top().wrapping_add(1));
    }

    /// Record an x87 stack fault. Returns true when the invalid-operation mask
    /// permits the instruction's masked response. With IM clear, ES and B are
    /// asserted and the caller must leave TOP and operands unchanged.
    pub fn signal_stack_fault(&mut self, overflow: bool) -> bool {
        self.status_word |= 0x0001 | 0x0040; // IE | SF
        if overflow {
            self.status_word |= 0x0200; // C1=1: overflow
        } else {
            self.status_word &= !0x0200; // C1=0: underflow
        }
        let masked = self.control_word & 1 != 0;
        if !masked {
            self.status_word |= 0x8080; // B | ES
        }
        masked
    }

    /// Install a raw value and explicit tag into logical ST(i).
    pub fn set_logical_raw_tagged(&mut self, logical_index: u8, raw: [u8; 10], tag: u16) {
        let physical = self.physical_index(logical_index);
        self.regs[physical] = raw;
        self.set_physical_tag(physical, tag);
    }

    /// Install a raw memory-format value into logical ST(i), deriving its full
    /// tag from the 80-bit payload.
    pub fn set_logical_raw(&mut self, logical_index: u8, raw: [u8; 10]) {
        let tag = Self::classify_raw_register(&raw);
        self.set_logical_raw_tagged(logical_index, raw, tag);
    }

    /// Build the one-bit-per-physical-register FTW used by FXSAVE/XSAVE.
    pub fn abridged_tag_word(&self) -> u8 {
        let mut abridged = 0u8;
        for physical in 0..8 {
            if (self.tag_word >> (physical * 2)) & 3 != 3 {
                abridged |= 1 << physical;
            }
        }
        abridged
    }

    /// Reconstruct the full FSAVE-format tag word after FXRSTOR. The abridged
    /// FTW identifies empty registers; nonempty zero/special/valid tags are
    /// recovered from each exact 80-bit physical payload.
    pub fn restore_abridged_tag_word(&mut self, abridged: u8) {
        let mut tags = 0u16;
        for physical in 0..8 {
            let tag = if abridged & (1 << physical) == 0 {
                3 // empty
            } else {
                Self::classify_raw_register(&self.regs[physical])
            };
            tags |= tag << (physical * 2);
        }
        self.tag_word = tags;
    }

    /// Return the architectural full-tag classification: 0 valid, 1 zero,
    /// 2 special, 3 empty (the latter is supplied only by abridged FTW).
    fn classify_raw_register(raw: &[u8; 10]) -> u16 {
        let significand = u64::from_le_bytes(raw[..8].try_into().unwrap());
        let exponent = u16::from_le_bytes([raw[8], raw[9]]) & 0x7FFF;
        let integer_bit = significand >> 63;
        if exponent == 0 {
            if significand == 0 { 1 } else { 2 }
        } else if exponent == 0x7FFF || integer_bit == 0 {
            2
        } else {
            0
        }
    }
}

/// CPU-local identity and APIC-base state used by standalone x86 execution.
#[derive(Clone, Debug)]
pub struct X86ApicState {
    pub initial_id: u32,
    pub base: u64,
}
impl X86ApicState {
    pub fn new(initial_id: u32) -> Self {
        Self {
            initial_id,
            base: rax_model_x86_64::identity::initial_apic_base(initial_id),
        }
    }
}
impl Default for X86ApicState {
    fn default() -> Self {
        Self::new(0)
    }
}

/// x86_64 register state
#[derive(Clone, Debug, Default)]
pub struct X86RegState {
    /// Initial identity and the current writable APIC-base/BSP state.
    pub apic: X86ApicState,
    /// General purpose registers: RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8-R31
    pub gpr: [u64; 32],
    /// Instruction pointer
    pub rip: u64,
    /// Flags register
    pub rflags: u64,
    /// Maskable-interrupt shadow. A qualifying STI or successful MOV SS sets
    /// this until the following instruction or event boundary.
    pub interrupt_inhibit: bool,
    /// FS base
    pub fs_base: u64,
    /// GS base
    pub gs_base: u64,
    /// IA32_KERNEL_GS_BASE MSR, exchanged with GS.base by SWAPGS
    pub kernel_gs_base: u64,
    /// Protection-key rights register (architecturally 32 bits)
    pub pkru: u32,
    /// MMX registers MM0-MM7 (64-bit each)
    pub mm: [u64; 8],
    /// XMM/YMM/ZMM registers (up to 512-bit each)
    pub xmm: [VecValue; 32],
    /// AVX-512 opmask registers K0-K7.
    pub k: [u64; 8],
    /// MXCSR (SSE control/status)
    pub mxcsr: u32,
    /// Extended control register XCR0. Bit 0 (x87) is always enabled.
    pub xcr0: u64,
    /// Components that XGETBV reports as in use for ECX = 1 although their
    /// state is the initial one.
    pub xgetbv1: u64,
    /// Guest CR0. PE (bit 0) participates in timestamp and CLTS privilege
    /// checks; CLTS clears TS (bit 3).
    pub cr0: u64,
    /// Guest CR2 page-fault linear-address state.
    pub cr2: u64,
    /// Guest CR3 paging-structure root and process-context state.
    pub cr3: u64,
    /// Guest CR4. CPUID leaf 1 reflects OSXSAVE (bit 18), and leaf 7 reflects
    /// OSPKE (bit 22).
    pub cr4: u64,
    /// Guest CR8 task-priority state.
    pub cr8: u64,
    /// Global descriptor-table register exposed by SGDT and loaded by LGDT.
    pub gdtr_base: u64,
    pub gdtr_limit: u16,
    /// Interrupt descriptor-table register exposed by SIDT and loaded by LIDT.
    pub idtr_base: u64,
    pub idtr_limit: u16,
    /// Visible CS selector and hidden descriptor cache. Far control transfers
    /// update these atomically with RIP after every memory and descriptor check.
    pub cs_selector: u16,
    pub cs_cache: X86SystemSegmentCache,
    /// Visible SS selector and hidden cache. IA-32e call-gate privilege
    /// transitions install a null selector whose RPL equals the new CPL.
    pub ss_selector: u16,
    pub ss_cache: X86SystemSegmentCache,
    /// Visible data-segment selectors and hidden caches. An outer-privilege
    /// far RET clears any data or nonconforming-code selector whose cached DPL
    /// is not accessible at the returned CPL. FS/GS linear bases remain in
    /// their dedicated MSR-backed fields above.
    pub es_selector: u16,
    pub es_cache: X86SystemSegmentCache,
    pub ds_selector: u16,
    pub ds_cache: X86SystemSegmentCache,
    pub fs_selector: u16,
    pub fs_cache: X86SystemSegmentCache,
    pub gs_selector: u16,
    pub gs_cache: X86SystemSegmentCache,
    /// Local descriptor-table selector exposed by SLDT.
    pub ldtr_selector: u16,
    /// Hidden descriptor cache loaded by LLDT. The visible selector remains a
    /// separate field because SLDT exposes it even when the cache is unusable.
    pub ldtr_cache: X86SystemSegmentCache,
    /// Task-register selector exposed by STR.
    pub tr_selector: u16,
    /// Hidden descriptor cache loaded by LTR. The cached type is the busy TSS
    /// type after the descriptor's atomic available-to-busy transition.
    pub tr_cache: X86SystemSegmentCache,
    /// IA32_EFER, including the software-controlled LME bit and the
    /// processor-maintained LMA bit used by MOV-to-CR0 transitions.
    pub efer: u64,
    /// Current code-segment L bit. The strict x86-64 lifter emits only the
    /// r64 MOV-to-CR form; transition validation still needs the current mode.
    pub cs_l: bool,
    /// Low four bits of the current task-register descriptor type. This mirrors
    /// `tr_cache.type_` for control-register transition validation.
    pub tr_type: u8,
    /// Guest breakpoint linear-address registers.
    pub dr0: u64,
    pub dr1: u64,
    pub dr2: u64,
    pub dr3: u64,
    /// Guest debug status register.
    pub dr6: u64,
    /// Guest debug control register.
    pub dr7: u64,
    /// Effective current privilege level used by privileged system
    /// instructions, including virtual-8086 mode as CPL3.
    pub cpl: u8,
    /// Opt-in Xeon Phi AVX-512 feature profile used by CPUID leaf 7.
    pub xeon_phi_avx512: bool,
    /// Opt-in AVX512_VP2INTERSECT feature profile used by CPUID leaf 7.
    pub vp2intersect: bool,
    /// Opt-in AMD SSE4A feature profile used by CPUID leaf 0x80000001.
    pub sse4a: bool,
    /// Opt-in AMD TBM feature profile used by CPUID leaf 0x80000001.
    pub tbm: bool,
    /// Opt-in AMD XOP feature profile used by CPUID leaf 0x80000001.
    pub xop: bool,
    /// Whether the guest profile exposes Intel APX and its XSAVE component.
    pub apx_enabled: bool,
    /// IA32_TSC_ADJUST local timestamp-counter offset.
    pub tsc_adjust: u64,
    /// IA32_TSC_AUX value returned by RDPID (architecturally 32 bits).
    pub tsc_aux: u32,
    /// Model-specific state for the deterministic Intel family-6 profile.
    pub misc_enable: u64,
    /// IA32_PAT memory-type table. Standalone SMIR preserves and validates the
    /// architectural value even though its memory model has no cache types.
    pub pat: u64,
    /// IA32_UMWAIT_CONTROL associated with the advertised WAITPKG feature.
    pub umwait_control: u64,
    /// Architectural MTRR register bank (IA32_MTRR_DEF_TYPE, variable & fixed).
    pub mtrr: rax_model_x86_64::system::X86MtrrState,
    /// System-call and SYSENTER MSR state used by RDMSR/WRMSR.
    pub star: u64,
    pub lstar: u64,
    pub cstar: u64,
    pub fmask: u64,
    pub sysenter_cs: u64,
    pub sysenter_esp: u64,
    pub sysenter_eip: u64,
    /// x87 architectural environment and exact 80-bit physical registers.
    pub x87: X86X87State,
}

/// Hidden state cached by an x86 system-segment register. This mirrors the
/// descriptor fields that affect subsequent selector resolution without
/// coupling the standalone SMIR context to a concrete vCPU implementation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct X86SystemSegmentCache {
    pub base: u64,
    pub limit: u32,
    pub type_: u8,
    pub present: bool,
    pub dpl: u8,
    pub db: bool,
    pub s: bool,
    pub l: bool,
    pub g: bool,
    pub avl: bool,
    pub unusable: bool,
}

impl Default for X86SystemSegmentCache {
    fn default() -> Self {
        Self {
            base: 0,
            limit: 0,
            type_: 0,
            present: false,
            dpl: 0,
            db: false,
            s: false,
            l: false,
            g: false,
            avl: false,
            unusable: true,
        }
    }
}

impl X86RegState {
    pub fn new() -> Self {
        Self::with_initial_apic_id(0)
    }

    pub fn with_initial_apic_id(id: u32) -> Self {
        let mut state = Self::default();
        state.apic = X86ApicState::new(id);
        // Initialize RFLAGS with required bits
        state.rflags = 0x202; // IF=1, reserved bit 1 always set
        // Initialize MXCSR with default
        state.mxcsr = 0x1F80; // Default rounding, all exceptions masked
        state.xcr0 = 1;
        state.misc_enable = rax_model_x86_64::system::IA32_MISC_ENABLE_RESET;
        state.pat = rax_model_x86_64::system::IA32_PAT_RESET;
        state.umwait_control = 0;
        // SourceArch::X86_64 contexts model protected/long-mode execution.
        state.cr0 = 1;
        state
    }

    /// Get GPR by index
    pub fn get_gpr(&self, idx: u8) -> u64 {
        self.gpr[idx as usize & 0x1F]
    }

    /// Set GPR by index
    pub fn set_gpr(&mut self, idx: u8, val: u64) {
        self.gpr[idx as usize & 0x1F] = val;
    }

    /// Get GPR by name (RAX=0, RCX=1, etc.)
    pub fn get_gpr_by_reg(&self, reg: X86Reg) -> u64 {
        match reg {
            X86Reg::Rax => self.gpr[0],
            X86Reg::Rcx => self.gpr[1],
            X86Reg::Rdx => self.gpr[2],
            X86Reg::Rbx => self.gpr[3],
            X86Reg::Rsp => self.gpr[4],
            X86Reg::Rbp => self.gpr[5],
            X86Reg::Rsi => self.gpr[6],
            X86Reg::Rdi => self.gpr[7],
            X86Reg::R8 => self.gpr[8],
            X86Reg::R9 => self.gpr[9],
            X86Reg::R10 => self.gpr[10],
            X86Reg::R11 => self.gpr[11],
            X86Reg::R12 => self.gpr[12],
            X86Reg::R13 => self.gpr[13],
            X86Reg::R14 => self.gpr[14],
            X86Reg::R15 => self.gpr[15],
            X86Reg::R16 => self.gpr[16],
            X86Reg::R17 => self.gpr[17],
            X86Reg::R18 => self.gpr[18],
            X86Reg::R19 => self.gpr[19],
            X86Reg::R20 => self.gpr[20],
            X86Reg::R21 => self.gpr[21],
            X86Reg::R22 => self.gpr[22],
            X86Reg::R23 => self.gpr[23],
            X86Reg::R24 => self.gpr[24],
            X86Reg::R25 => self.gpr[25],
            X86Reg::R26 => self.gpr[26],
            X86Reg::R27 => self.gpr[27],
            X86Reg::R28 => self.gpr[28],
            X86Reg::R29 => self.gpr[29],
            X86Reg::R30 => self.gpr[30],
            X86Reg::R31 => self.gpr[31],
            X86Reg::Rip => self.rip,
            X86Reg::Rflags => self.rflags,
            X86Reg::CsBase => self.cs_cache.base,
            X86Reg::DsBase => self.ds_cache.base,
            X86Reg::EsBase => self.es_cache.base,
            X86Reg::SsBase => self.ss_cache.base,
            X86Reg::FsBase => self.fs_base,
            X86Reg::GsBase => self.gs_base,
            X86Reg::KernelGsBase => self.kernel_gs_base,
            X86Reg::Pkru => u64::from(self.pkru),
            X86Reg::Mm(n) => self.mm[n as usize & 0x7],
            X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n) => self.xmm[n as usize][0],
            X86Reg::K(n) => self.k[n as usize & 0x7],
        }
    }

    /// Set GPR by name
    pub fn set_gpr_by_reg(&mut self, reg: X86Reg, val: u64) {
        match reg {
            X86Reg::Rax => self.gpr[0] = val,
            X86Reg::Rcx => self.gpr[1] = val,
            X86Reg::Rdx => self.gpr[2] = val,
            X86Reg::Rbx => self.gpr[3] = val,
            X86Reg::Rsp => self.gpr[4] = val,
            X86Reg::Rbp => self.gpr[5] = val,
            X86Reg::Rsi => self.gpr[6] = val,
            X86Reg::Rdi => self.gpr[7] = val,
            X86Reg::R8 => self.gpr[8] = val,
            X86Reg::R9 => self.gpr[9] = val,
            X86Reg::R10 => self.gpr[10] = val,
            X86Reg::R11 => self.gpr[11] = val,
            X86Reg::R12 => self.gpr[12] = val,
            X86Reg::R13 => self.gpr[13] = val,
            X86Reg::R14 => self.gpr[14] = val,
            X86Reg::R15 => self.gpr[15] = val,
            X86Reg::R16 => self.gpr[16] = val,
            X86Reg::R17 => self.gpr[17] = val,
            X86Reg::R18 => self.gpr[18] = val,
            X86Reg::R19 => self.gpr[19] = val,
            X86Reg::R20 => self.gpr[20] = val,
            X86Reg::R21 => self.gpr[21] = val,
            X86Reg::R22 => self.gpr[22] = val,
            X86Reg::R23 => self.gpr[23] = val,
            X86Reg::R24 => self.gpr[24] = val,
            X86Reg::R25 => self.gpr[25] = val,
            X86Reg::R26 => self.gpr[26] = val,
            X86Reg::R27 => self.gpr[27] = val,
            X86Reg::R28 => self.gpr[28] = val,
            X86Reg::R29 => self.gpr[29] = val,
            X86Reg::R30 => self.gpr[30] = val,
            X86Reg::R31 => self.gpr[31] = val,
            X86Reg::Rip => self.rip = val,
            X86Reg::Rflags => self.rflags = val,
            X86Reg::CsBase => self.cs_cache.base = val,
            X86Reg::DsBase => self.ds_cache.base = val,
            X86Reg::EsBase => self.es_cache.base = val,
            X86Reg::SsBase => self.ss_cache.base = val,
            X86Reg::FsBase => self.fs_base = val,
            X86Reg::GsBase => self.gs_base = val,
            X86Reg::KernelGsBase => self.kernel_gs_base = val,
            X86Reg::Pkru => self.pkru = val as u32,
            X86Reg::Mm(n) => self.mm[n as usize & 0x7] = val,
            X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n) => self.xmm[n as usize][0] = val,
            X86Reg::K(n) => self.k[n as usize & 0x7] = val,
        }
    }
}
