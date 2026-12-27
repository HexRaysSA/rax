use serde::{Deserialize, Serialize};

pub mod emulator;

/// Software x86 instruction features persisted in the backend checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct X86_64Config {
    pub xeon_phi_avx512: bool,
    pub vp2intersect: bool,
    pub sse4a: bool,
    pub tbm: bool,
    pub xop: bool,
    pub avx10_media: bool,
    pub avx10_vminmax: bool,
    pub avx10_sat_convert: bool,
    pub apx: bool,
}

/// General-purpose registers.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Registers {
    pub rax: u64,
    pub rbx: u64,
    pub rcx: u64,
    pub rdx: u64,
    pub rsi: u64,
    pub rdi: u64,
    pub rsp: u64,
    pub rbp: u64,
    pub r8: u64,
    pub r9: u64,
    pub r10: u64,
    pub r11: u64,
    pub r12: u64,
    pub r13: u64,
    pub r14: u64,
    pub r15: u64,
    // APX Extended General Purpose Registers (R16-R31)
    pub r16: u64,
    pub r17: u64,
    pub r18: u64,
    pub r19: u64,
    pub r20: u64,
    pub r21: u64,
    pub r22: u64,
    pub r23: u64,
    pub r24: u64,
    pub r25: u64,
    pub r26: u64,
    pub r27: u64,
    pub r28: u64,
    pub r29: u64,
    pub r30: u64,
    pub r31: u64,
    pub rip: u64,
    pub rflags: u64,
    /// XMM registers (128-bit each, stored as [low, high])
    /// XMM0-XMM15: bits 127:0 of ZMM0-ZMM15
    pub xmm: [[u64; 2]; 16],
    /// YMM upper 128-bits (bits 255:128 of YMM/ZMM registers 0-15)
    pub ymm_high: [[u64; 2]; 16],
    /// ZMM upper 256-bits (bits 511:256 of ZMM registers 0-15)
    /// Stored as [bits 319:256, bits 383:320, bits 447:384, bits 511:448]
    pub zmm_high: [[u64; 4]; 16],
    /// ZMM16-ZMM31 (full 512-bit registers, AVX-512 extended)
    /// Stored as [bits 63:0, bits 127:64, bits 191:128, bits 255:192,
    ///            bits 319:256, bits 383:320, bits 447:384, bits 511:448]
    pub zmm_ext: [[u64; 8]; 16],
    /// Opmask registers k0-k7 (64-bit each for AVX-512)
    pub k: [u64; 8],
    /// MMX registers (64-bit each, aliased to low 64 bits of x87 FPU stack)
    pub mm: [u64; 8],
}

/// Segment descriptor.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment {
    pub base: u64,
    pub limit: u32,
    pub selector: u16,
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

/// Descriptor table register (GDTR/IDTR).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DescriptorTable {
    pub base: u64,
    pub limit: u16,
}

/// System registers (control registers, segment registers, etc.).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemRegisters {
    pub cs: Segment,
    pub ds: Segment,
    pub es: Segment,
    pub fs: Segment,
    pub gs: Segment,
    pub ss: Segment,
    pub tr: Segment,
    pub ldt: Segment,
    pub gdt: DescriptorTable,
    pub idt: DescriptorTable,
    pub cr0: u64,
    pub cr2: u64,
    pub cr3: u64,
    pub cr4: u64,
    pub cr8: u64,
    pub efer: u64,
    /// IA32_STAR MSR (0xC0000081)
    pub star: u64,
    /// IA32_LSTAR MSR (0xC0000082)
    pub lstar: u64,
    /// IA32_CSTAR MSR (0xC0000083)
    pub cstar: u64,
    /// IA32_FMASK MSR (0xC0000084)
    pub fmask: u64,
    /// IA32_SYSENTER_CS MSR (0x174)
    pub sysenter_cs: u64,
    /// IA32_SYSENTER_ESP MSR (0x175)
    pub sysenter_esp: u64,
    /// IA32_SYSENTER_EIP MSR (0x176)
    pub sysenter_eip: u64,
    /// Debug registers DR0-DR3: breakpoint linear addresses
    pub dr0: u64,
    pub dr1: u64,
    pub dr2: u64,
    pub dr3: u64,
    /// Debug status register (DR6)
    pub dr6: u64,
    /// Debug control register (DR7)
    pub dr7: u64,
}

/// Complete x86_64 CPU state snapshot.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct X86_64CpuState {
    pub regs: Registers,
    pub sregs: SystemRegisters,
}
