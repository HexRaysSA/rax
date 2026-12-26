//! eBPF (IETF RFC 9669 / Linux kernel v1–v4) and Solana Bytecode Format
//! (SBPF V0–V4) instruction set architecture implementation.

pub use rax_isa_ebpf::memory::smir as memory;

pub use rax_backend_emulator::ebpf::EbpfVcpu;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
pub use rax_isa_ebpf::jit;
pub use rax_isa_ebpf::{EbpfCallFrame, EbpfConfig, EbpfCpu, EbpfExit, EbpfRegisters, EbpfTrap};
pub use rax_model_ebpf::{decode, disasm, platform, verifier};

/// Compatibility imports for callers that use the CPU module directly.
pub mod cpu {
    pub use super::{
        EbpfCallFrame, EbpfConfig, EbpfCpu, EbpfExit, EbpfRegisters, EbpfTrap, EbpfVcpu,
    };
}

pub use decode::{
    AluWidth, AtomicKind, BinAluOp, EbpfDecodeError, EbpfDialect, EbpfInsn, EbpfMemWidth, EbpfOp,
    EbpfSrc, EndianOp, FRAME_PTR_REG, INSN_SIZE, JmpCond, SbpfVersion, WIDE_INSN_SIZE, decode_insn,
};
pub use memory::{
    EbpfMemFault, EbpfMemory, MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START, MM_REGION_SIZE,
    MM_RODATA_START, MM_STACK_START, SbpfMemoryMapping, SbpfMemoryRegion, VIRTUAL_ADDRESS_BITS,
};
pub use platform::{BTF_HELPER_SYSCALL_KEY, EbpfHelperKey, EbpfMap, EbpfPlatform};
pub use verifier::{SbpfVerifierError, verify_sbpf};
