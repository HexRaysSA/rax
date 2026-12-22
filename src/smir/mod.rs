//! Public paths for SMIR, the Sigma Machine IR, and tests that span its components.
//!
//! The implementation lives in the engine crates:
//!
//! - `rax-smir` holds the IR, guest lifters, optimizer, register layouts, AArch64 and
//!   cross-ISA lowering, and the native runtime.
//! - `rax-smir-interpreter` holds execution contexts, the interpreter and runtime callbacks.
//! - `rax-smir-x86_64` holds x86-64 host lowering and native admission.
//!
//! The submodules re-export these crates. The `guest-*` features select the lifters, and
//! `smir-jit` enables `lower::runtime`. Tests here need several components, such as a
//! lifter and the interpreter, or compare SMIR and native execution with the direct CPUs.

pub mod interpret;
pub mod ir;
pub mod lift;
pub mod lower;
pub mod optimize;

pub(crate) use rax_smir::hash::{FastBuildHasher, FastHashMap, FastHashSet};

// Compatibility module aliases. The canonical locations are under `ir/`, but
// these preserve the existing public Rust paths while downstream users migrate.
pub use interpret as interp;
pub use ir::{context, flags, memory, ops, types};
pub use optimize as opt;

// Re-export commonly used types
pub use interpret::{BlockResult, SmirInterpreter};
pub use ir::context::{
    Aarch64RegState, ArchRegState, DebugState, EbpfRegState, ExitReason, HexagonRegState,
    RiscVRegState, SmirContext, VRegFile, X86RegState, X86X87State,
};
pub use ir::flags::{FlagSet, FlagState, FlagUpdate, LazyFlagOp, LazyFlags, MaterializedFlags};
pub use ir::memory::{
    ExclusiveMonitor, FlatMemory, MemoryError, MemoryReader, SmirMemory, bytes_to_u64,
    check_alignment, u64_to_bytes,
};
pub use ir::ops::{OpKind, SmirOp, X86SatFpFormat};
pub use ir::types::{
    Address, ArchReg, ArmReg, AtomicOp, Avx10DotProductKind, Avx10Encoding, Avx10FP16Op, BlockId,
    BlockIdAllocator, Condition, EbpfReg, Endian, ExtendOp, FenceKind, FpPrecision, FpRoundMode,
    FunctionId, GuestAddr, HexagonReg, LocalId, MemWidth, MemoryOrder, ModuleId, OpId, OpWidth,
    RiscVReg, ShiftOp, SignExtend, SourceArch, SrcOperand, VLaneOp, VReg, VRegAllocator,
    VShiftVKind, VecCmpCond, VecElementType, VecPermuteKind, VecReduceOp, VecUnaryOp, VecWidth,
    VirtualId, X86FmaKind, X86FmaOrder, X86FpBinaryOp, X86NarrowMode, X86Reg,
};
pub use ir::{
    CallTarget, CallingConv, FunctionBuilder, PhiNode, RuntimeFunc, SmirBlock, SmirFunction,
    SmirModule, Terminator, TrapKind, X86EvexFpReplaySpan, X86InstructionBytes,
    X86NativeReplaySpan, x86_evex_avx512f_permute_replay_spans, x86_evex_fp_replay_spans,
    x86_evex_fp_shuffle_replay_spans, x86_evex_immediate_count_shift_replay_spans,
    x86_evex_integer_arithmetic_replay_spans, x86_evex_integer_interleave_replay_spans,
    x86_evex_integer_minmax_replay_spans, x86_evex_integer_multiply_replay_spans,
    x86_evex_integer_pack_replay_spans, x86_evex_logic_replay_spans, x86_evex_native_replay_spans,
    x86_evex_packed_abs_replay_spans, x86_evex_packed_average_replay_spans,
    x86_evex_packed_compare_replay_spans, x86_evex_packed_fma_replay_spans,
    x86_evex_packed_fp16_arithmetic_replay_spans, x86_evex_packed_fp16_fma_replay_spans,
    x86_evex_packed_test_replay_spans, x86_evex_scalar_fma_replay_spans,
    x86_evex_scalar_fp16_arithmetic_replay_spans, x86_evex_scalar_fp16_fma_replay_spans,
    x86_evex_shared_count_shift_replay_spans,
};
#[cfg(feature = "guest-arm")]
pub use lift::aarch64::Aarch64Lifter;
#[cfg(feature = "guest-x86_64")]
pub use lift::avx10::{Avx10Lifter, EvexPrefix};
#[cfg(feature = "guest-ebpf")]
pub use lift::ebpf::EbpfLifter;
#[cfg(feature = "guest-hexagon")]
pub use lift::hexagon::HexagonLifter;
#[cfg(feature = "guest-riscv")]
pub use lift::riscv::RiscVLifter;
#[cfg(feature = "guest-x86_64")]
pub use lift::x86_64::X86_64Lifter;
pub use lift::{ControlFlow, LiftContext, LiftError, LiftResult, SmirLifter};
pub use lower::avx10::{Avx10Lowerer, EvexEncoder};
pub use lower::regalloc::{PhysReg, RegAlloc, RegLocation};
pub use lower::x86_64::{X86_64Lowerer, X86Cond, X86Emitter};
pub use lower::{
    CodeBuffer, LowerError, LowerResult, RelocKind, RelocTarget, Relocation, RuntimeHelper,
    SmirLowerer,
};
pub use optimize::{OptLevel, OptStats, optimize_function};
