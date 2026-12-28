//! SMIR lifting interfaces.
//!
//! This module provides traits and types for lifting machine code to SMIR.

#[cfg(feature = "guest-arm")]
pub mod arm;
#[cfg(feature = "guest-ebpf")]
pub mod ebpf;
#[cfg(feature = "guest-hexagon")]
pub mod hexagon;
#[cfg(feature = "guest-riscv")]
pub mod riscv;
#[cfg(feature = "guest-x86_64")]
pub mod x86_64;

#[cfg(feature = "guest-arm")]
pub use arm::{aarch32, aarch64, thumb};
#[cfg(feature = "guest-x86_64")]
pub use x86_64::avx10;

use std::collections::HashMap;

use crate::ir::memory::MemoryError;
use crate::ir::ops::SmirOp;
use crate::ir::types::*;
use crate::ir::{CallTarget, SmirBlock, SmirFunction, TrapKind};

// ============================================================================
// Lifter Trait
// ============================================================================

/// Lifter interface for converting machine code to SMIR
pub trait SmirLifter: Send {
    /// Source architecture
    fn source_arch(&self) -> SourceArch;

    /// Lift a single instruction at the given address
    fn lift_insn(
        &mut self,
        addr: GuestAddr,
        bytes: &[u8],
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError>;

    /// Lift a basic block starting at the given address
    fn lift_block(
        &mut self,
        addr: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirBlock, LiftError>;

    /// Lift a function (all reachable blocks from entry)
    fn lift_function(
        &mut self,
        entry: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirFunction, LiftError>;
}

// ============================================================================
// Lift Result
// ============================================================================

/// Result of lifting a single instruction
#[derive(Clone, Debug)]
pub struct LiftResult {
    /// SMIR operations generated
    pub ops: Vec<SmirOp>,
    /// Number of bytes consumed
    pub bytes_consumed: usize,
    /// Control flow effect
    pub control_flow: ControlFlow,
    /// Branch targets (for block discovery)
    pub branch_targets: Vec<GuestAddr>,
}

impl LiftResult {
    /// Create a new result for a fallthrough instruction
    pub fn fallthrough(ops: Vec<SmirOp>, bytes: usize) -> Self {
        LiftResult {
            ops,
            bytes_consumed: bytes,
            control_flow: ControlFlow::Fallthrough,
            branch_targets: vec![],
        }
    }

    /// Create a new result for a branch instruction
    pub fn branch(ops: Vec<SmirOp>, bytes: usize, target: GuestAddr) -> Self {
        LiftResult {
            ops,
            bytes_consumed: bytes,
            control_flow: ControlFlow::Branch { target },
            branch_targets: vec![target],
        }
    }

    /// Create a new result for a conditional branch
    pub fn cond_branch(
        ops: Vec<SmirOp>,
        bytes: usize,
        cond: Condition,
        target: GuestAddr,
        fallthrough: GuestAddr,
    ) -> Self {
        LiftResult {
            ops,
            bytes_consumed: bytes,
            control_flow: ControlFlow::CondBranch {
                cond,
                target,
                fallthrough,
            },
            branch_targets: vec![target, fallthrough],
        }
    }

    /// Return through the target computed by these operations.
    pub fn return_to(ops: Vec<SmirOp>, bytes: usize, target: VReg) -> Self {
        Self {
            control_flow: ControlFlow::ReturnTo(target),
            ..Self::ret(ops, bytes)
        }
    }

    /// Create a new result for a return instruction
    pub fn ret(ops: Vec<SmirOp>, bytes: usize) -> Self {
        LiftResult {
            ops,
            bytes_consumed: bytes,
            control_flow: ControlFlow::Return,
            branch_targets: vec![],
        }
    }
}

// ============================================================================
// Control Flow
// ============================================================================

/// Control flow after an instruction
#[derive(Clone, Debug)]
pub enum ControlFlow {
    /// Continue to next instruction
    Fallthrough,
    /// Continue to next instruction (alias for Fallthrough)
    NextInsn,
    /// Unconditional branch to known address
    Branch { target: GuestAddr },
    /// Unconditional branch (direct target, alias form)
    DirectBranch(GuestAddr),
    /// Conditional branch (condition code based)
    CondBranch {
        cond: Condition,
        target: GuestAddr,
        fallthrough: GuestAddr,
    },
    /// Conditional branch (VReg boolean condition)
    CondBranchReg {
        cond: VReg,
        taken: GuestAddr,
        not_taken: GuestAddr,
    },
    /// Indirect branch (computed target)
    IndirectBranch { target: VReg },
    /// Indirect branch through memory
    IndirectBranchMem { addr: Address },
    /// Function call
    Call { target: CallTarget },
    /// Return to an explicit address computed by the instruction.
    ReturnTo(VReg),
    /// Return from function
    Return,
    /// Trap (exception, undefined)
    Trap { kind: TrapKind },
    /// Conditional trap: if `cond != 0`, trap with `kind` at the current
    /// instruction PC; otherwise fall through to `fallthrough`.
    CondTrap {
        cond: VReg,
        kind: TrapKind,
        fallthrough: GuestAddr,
    },
    /// System call
    Syscall,
}

impl ControlFlow {
    /// Check if this is a block-ending control flow
    pub fn ends_block(&self) -> bool {
        !matches!(self, ControlFlow::Fallthrough | ControlFlow::NextInsn)
    }

    /// Check if this is a function-ending control flow
    pub fn ends_function(&self) -> bool {
        matches!(
            self,
            ControlFlow::Return
                | ControlFlow::ReturnTo(_)
                | ControlFlow::Trap { .. }
                | ControlFlow::Syscall
        )
    }

    /// Get direct branch targets (for block discovery)
    pub fn direct_targets(&self) -> Vec<GuestAddr> {
        match self {
            ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => vec![*target],
            ControlFlow::CondBranch {
                target,
                fallthrough,
                ..
            } => vec![*target, *fallthrough],
            ControlFlow::CondBranchReg {
                taken, not_taken, ..
            } => vec![*taken, *not_taken],
            ControlFlow::CondTrap { fallthrough, .. } => vec![*fallthrough],
            _ => vec![],
        }
    }
}

// ============================================================================
// Lift Context
// ============================================================================

/// Lifting context (shared state across lifting)
pub struct LiftContext {
    /// Explicit AArch64 execution features. `None` retains conservative legacy
    /// lifting and rejects PAuth. `Some` emits checked instruction boundaries;
    /// execution requires matching full system state, keys and controls.
    pub aarch64_features: Option<rax_model_arm::common::features::ArmFeatures>,
    /// Source architecture
    pub arch: SourceArch,
    /// Virtual register allocator
    pub vreg_alloc: VRegAllocator,
    /// Block ID allocator
    pub block_alloc: BlockIdAllocator,
    /// Current guest PC
    pub guest_pc: GuestAddr,
    /// Endianness
    pub endian: Endian,
    /// Known function entries (for call resolution)
    pub known_functions: HashMap<GuestAddr, FunctionId>,
    /// Symbol table
    pub symbols: HashMap<GuestAddr, String>,
    /// Lifted blocks cache (guest address -> block ID)
    pub block_cache: HashMap<GuestAddr, BlockId>,
    /// Current extended immediate (Hexagon)
    pub extended_imm: Option<u32>,
    /// Per-context operation ID counter (deterministic and contention-free).
    next_op_id: u16,
}

impl LiftContext {
    /// Create a new context for the given architecture
    pub fn new(arch: SourceArch) -> Self {
        LiftContext {
            aarch64_features: None,
            arch,
            vreg_alloc: VRegAllocator::new(),
            block_alloc: BlockIdAllocator::new(),
            guest_pc: 0,
            endian: arch.default_endian(),
            known_functions: HashMap::new(),
            symbols: HashMap::new(),
            block_cache: HashMap::new(),
            extended_imm: None,
            next_op_id: 0,
        }
    }

    /// IDs are local to this context. Re-lifting a guest entry preserves its ID.
    pub fn function_id(&mut self, entry: GuestAddr) -> Result<FunctionId, LiftError> {
        if let Some(&id) = self.known_functions.get(&entry) {
            return Ok(id);
        }
        let mut candidate = u32::try_from(self.known_functions.len())
            .map_err(|_| LiftError::Internal("function ID space exhausted".into()))?;
        // Imported symbols may have sparse, preassigned IDs.
        while self.known_functions.values().any(|id| id.0 == candidate) {
            candidate = candidate
                .checked_add(1)
                .ok_or_else(|| LiftError::Internal("function ID space exhausted".into()))?;
        }
        let id = FunctionId(candidate);
        self.known_functions.insert(entry, id);
        Ok(id)
    }

    /// Allocate a new virtual register
    pub fn alloc_vreg(&mut self) -> VReg {
        self.vreg_alloc.alloc()
    }

    /// Allocate a new block ID
    pub fn alloc_block(&mut self) -> BlockId {
        self.block_alloc.alloc()
    }

    /// Get or create a block ID for a guest address
    pub fn get_or_create_block(&mut self, addr: GuestAddr) -> BlockId {
        if let Some(&id) = self.block_cache.get(&addr) {
            id
        } else {
            let id = self.alloc_block();
            self.block_cache.insert(addr, id);
            id
        }
    }

    /// Set extended immediate (Hexagon constant extender)
    pub fn set_extended_imm(&mut self, value: u32) {
        self.extended_imm = Some(value);
    }

    /// Take extended immediate if set
    pub fn take_extended_imm(&mut self) -> Option<u32> {
        self.extended_imm.take()
    }

    /// Apply extended immediate to a value
    pub fn extend_imm(&mut self, base: i32) -> i32 {
        if let Some(ext) = self.take_extended_imm() {
            // Hexagon extension: upper 26 bits from extender, lower 6 from instruction
            ((ext << 6) as i32) | (base & 0x3F)
        } else {
            base
        }
    }

    /// Get the current virtual register for an architecture register
    pub fn get_arch_reg(&mut self, reg: ArchReg) -> VReg {
        self.vreg_alloc.get_arch(reg)
    }

    /// Define a new value for an architecture register
    pub fn define_arch_reg(&mut self, reg: ArchReg) -> VReg {
        self.vreg_alloc.define_arch(reg)
    }

    /// Allocate the next operation ID
    #[inline]
    pub fn next_op_id(&mut self) -> OpId {
        let id = self.next_op_id;
        self.next_op_id = self.next_op_id.wrapping_add(1);
        OpId(id)
    }
}

impl Default for LiftContext {
    fn default() -> Self {
        Self::new(SourceArch::X86_64)
    }
}

// ============================================================================
// Lift Error
// ============================================================================

/// Lifting error
#[derive(Clone, Debug)]
pub enum LiftError {
    /// Invalid instruction encoding
    InvalidEncoding { addr: GuestAddr, bytes: Vec<u8> },
    /// Unsupported instruction
    Unsupported { addr: GuestAddr, mnemonic: String },
    /// Memory read error
    MemoryError { addr: GuestAddr, error: MemoryError },
    /// Incomplete instruction (need more bytes)
    Incomplete {
        addr: GuestAddr,
        have: usize,
        need: usize,
    },
    /// Internal lifter error
    Internal(String),
}

impl std::fmt::Display for LiftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LiftError::InvalidEncoding { addr, bytes } => {
                write!(f, "invalid encoding at {:#x}: {:02x?}", addr, bytes)
            }
            LiftError::Unsupported { addr, mnemonic } => {
                write!(f, "unsupported instruction at {:#x}: {}", addr, mnemonic)
            }
            LiftError::MemoryError { addr, error } => {
                write!(f, "memory error at {:#x}: {}", addr, error)
            }
            LiftError::Incomplete { addr, have, need } => {
                write!(
                    f,
                    "incomplete instruction at {:#x}: have {} bytes, need {}",
                    addr, have, need
                )
            }
            LiftError::Internal(msg) => write!(f, "internal error: {}", msg),
        }
    }
}

impl std::error::Error for LiftError {}

// ============================================================================
// Memory Reader Trait
// ============================================================================

/// Memory reader interface for lifting (read-only)
pub trait MemoryReader: Send + Sync {
    fn read(&self, addr: GuestAddr, size: usize) -> Result<Vec<u8>, MemoryError>;
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lift_context() {
        let mut ctx = LiftContext::new(SourceArch::Hexagon);

        let v0 = ctx.alloc_vreg();
        let v1 = ctx.alloc_vreg();
        assert_ne!(v0, v1);

        let b0 = ctx.alloc_block();
        let b1 = ctx.alloc_block();
        assert_ne!(b0, b1);

        // Test block caching
        let cached = ctx.get_or_create_block(0x1000);
        let cached2 = ctx.get_or_create_block(0x1000);
        assert_eq!(cached, cached2);
    }

    #[test]
    fn test_extended_imm() {
        let mut ctx = LiftContext::new(SourceArch::Hexagon);

        // Without extension
        assert_eq!(ctx.extend_imm(0x20), 0x20);

        // With extension
        ctx.set_extended_imm(0x12345);
        assert_eq!(ctx.extend_imm(0x20), (0x12345 << 6) as i32 | 0x20);

        // Extension consumed
        assert_eq!(ctx.extend_imm(0x20), 0x20);
    }

    struct Code(&'static [u8]);

    impl MemoryReader for Code {
        fn read(&self, addr: GuestAddr, size: usize) -> Result<Vec<u8>, MemoryError> {
            self.0
                .get(addr as usize..)
                .and_then(|bytes| bytes.get(..size))
                .map(<[u8]>::to_vec)
                .ok_or(MemoryError::OutOfBounds { addr })
        }
    }

    #[cfg(feature = "guest-arm")]
    #[test]
    fn exact_arm_extents_include_branch_only_instructions() {
        let cases: &mut [(&mut dyn SmirLifter, Code)] = &mut [
            // SMNEGL then RET, A32 BX LR, T32 ADD then T16 BX LR.
            (
                &mut arm::aarch64::Aarch64Lifter::new(),
                Code(&[0x20, 0xfc, 0x22, 0x9b, 0xc0, 0x03, 0x5f, 0xd6]),
            ),
            (
                &mut arm::aarch32::Aarch32Lifter::new(),
                Code(&[0x1e, 0xff, 0x2f, 0xe1]),
            ),
            (
                &mut arm::thumb::ThumbLifter::new(),
                Code(&[0x01, 0xeb, 0xc2, 0x00, 0x70, 0x47]),
            ),
        ];
        for (lifter, code) in cases {
            let mut ctx = LiftContext::new(lifter.source_arch());
            let function = lifter.lift_function(0, code, &mut ctx).unwrap();
            assert_eq!(function.guest_range, (0, code.0.len() as u64));
            crate::ir::validate::validate_for_arch(&function, ctx.arch).unwrap();
        }
    }

    #[cfg(feature = "guest-riscv")]
    #[test]
    fn compressed_riscv_extent_excludes_fetch_padding() {
        // C.JR ra followed by unused fetch bytes.
        let mut ctx = LiftContext::new(SourceArch::RiscV64);
        let f = riscv::RiscVLifter::rv64gc()
            .lift_function(0, &Code(&[0x82, 0x80, 0, 0]), &mut ctx)
            .unwrap();
        assert_eq!(f.guest_range, (0, 2));
    }

    #[test]
    fn test_control_flow() {
        assert!(!ControlFlow::Fallthrough.ends_block());
        assert!(ControlFlow::Branch { target: 0x1000 }.ends_block());
        assert!(ControlFlow::Return.ends_function());
        assert!(!ControlFlow::Branch { target: 0x1000 }.ends_function());
    }
}
