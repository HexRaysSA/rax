//! RISC-V instruction lifter for SMIR.
//!
//! Integer, multiply, atomic, bit-manipulation, compressed and vendor
//! instructions of RV32 and RV64 become generic SMIR operations. Scalar
//! floating-point arithmetic, table-driven cryptography and vector instructions
//! become `RvFp`, `RvIntCrypto` and `RvVector`, which have the exact
//! architectural result.

use crate::ir::types::*;
use crate::ir::{SmirBlock, SmirFunction};

use super::{ControlFlow, LiftContext, LiftError, LiftResult, MemoryReader, SmirLifter};

mod bitmanip;
mod compressed;
mod compressed_dispatch;
mod control_flow;
mod decode;
mod floating_point;
mod fp;
mod integer;
mod memory;
mod multiply_divide;
mod system;
mod vector;
mod vendor;

/// A term in a SHA/SM3 xor-fold: a rotate / shift / identity of the source.
#[derive(Clone, Copy)]
enum CryptoTerm {
    /// ror, 32-bit width
    R,
    /// ror, 64-bit width
    RW,
    /// rol, 32-bit width
    L,
    /// logical shift right, 32-bit
    S,
    /// logical shift right, 64-bit
    SW,
    /// identity (use the source directly)
    X,
}

// ============================================================================
// RISC-V Extensions Configuration
// ============================================================================

/// RISC-V extension configuration
#[derive(Clone, Copy, Debug, Default)]
pub struct RiscVExtensions {
    /// M extension: Integer multiplication and division
    pub m: bool,
    /// A extension: Atomic instructions
    pub a: bool,
    /// F extension: Single-precision floating-point
    pub f: bool,
    /// D extension: Double-precision floating-point
    pub d: bool,
    /// Q extension: Quad-precision floating-point decode/disassembly parity
    pub q: bool,
    /// C extension: Compressed instructions
    pub c: bool,
    /// Zicsr extension: Control and status register access
    pub zicsr: bool,
    /// Zifencei extension: Instruction-stream fence
    pub zifencei: bool,
    /// Zihintpause extension: PAUSE hint
    pub zihintpause: bool,
    /// Zihintntl extension: non-temporal locality hints
    pub zihintntl: bool,
    /// Zacas extension: atomic compare-and-swap
    pub zacas: bool,
    /// Zawrs extension: wait-on-reservation-set hints
    pub zawrs: bool,
    /// Zicbom extension: cache-block clean/flush/invalidate
    pub zicbom: bool,
    /// Zicboz extension: Cache-block zero
    pub zicboz: bool,
    /// Zicbop extension: cache-block prefetch hints
    pub zicbop: bool,
    /// Zba extension: Address bit manipulation
    pub zba: bool,
    /// Zbb extension: Basic bit manipulation
    pub zbb: bool,
    /// Zbc extension: Carry-less multiplication
    pub zbc: bool,
    /// Zbs extension: Single-bit instructions
    pub zbs: bool,
    /// Zicond extension: Integer conditional operations
    pub zicond: bool,
    /// Zfa extension: Additional floating-point instructions
    pub zfa: bool,
    /// Zbkb extension: Bit-manipulation for cryptography
    pub zbkb: bool,
    /// Zfh extension: Half-precision floating point
    pub zfh: bool,
    /// Zbkx extension: Crossbar permutations
    pub zbkx: bool,
    /// Zknh extension: NIST SHA-256/512 hash transforms
    pub zknh: bool,
    /// Zksh extension: ShangMi SM3 hash transforms
    pub zksh: bool,
    /// Zksed extension: ShangMi SM4 block cipher
    pub zksed: bool,
    /// Zkne extension: NIST AES encryption
    pub zkne: bool,
    /// Zknd extension: NIST AES decryption
    pub zknd: bool,
    /// Zcb extension: Additional compressed instructions
    pub zcb: bool,
    /// Zcmp extension: Compressed PUSH/POP and double-move instructions
    pub zcmp: bool,
    /// Zcmt extension: Compressed table-jump instructions
    pub zcmt: bool,
    /// Zclsd extension: RV32 compressed load/store register-pair instructions
    pub zclsd: bool,
    /// Zilsd extension: RV32 load/store register-pair instructions
    pub zilsd: bool,
    /// H extension: Hypervisor privileged instructions
    pub h: bool,
    /// Svinval extension: Fine-grained address-translation cache invalidation
    pub svinval: bool,
    /// V extension: Vector instructions
    pub v: bool,
    /// Xsoteria vendor extension: RV32 bit-manipulation custom instructions
    pub xsoteria: bool,
    /// XAndesPerf vendor extension: Andes performance custom instructions
    pub xandes: bool,
    /// XThead vendor extension: T-Head/Xuantie custom instructions
    pub xthead: bool,
    /// XHazard3 vendor extension: Hazard3/RP2350 custom instructions
    pub xhazard3: bool,
    /// XidaSltw compatibility decode for Hex-Rays/IDA's non-standard `sltw`.
    pub xida_sltw: bool,
}

impl RiscVExtensions {
    /// Standard test/differential configuration used by this crate.
    pub fn rv64gc() -> Self {
        Self {
            m: true,
            a: true,
            f: true,
            d: true,
            q: false,
            c: true,
            zicsr: true,
            zifencei: true,
            zihintpause: true,
            zihintntl: true,
            zacas: true,
            zawrs: true,
            zicbom: true,
            zicboz: true,
            zicbop: true,
            zba: true,
            zbb: true,
            zbc: true,
            zbs: true,
            zicond: true,
            zfa: true,
            zbkb: true,
            zfh: true,
            zbkx: true,
            zknh: true,
            zksh: true,
            zksed: true,
            zkne: true,
            zknd: true,
            zcb: true,
            zcmp: false,
            zcmt: false,
            zclsd: false,
            zilsd: false,
            h: true,
            svinval: true,
            v: true,
            xsoteria: false,
            xandes: false,
            xthead: false,
            xhazard3: false,
            xida_sltw: false,
        }
    }

    /// Minimal RV64I configuration
    pub fn rv64i() -> Self {
        Self::default()
    }

    /// RV64IMAC (common embedded configuration)
    pub fn rv64imac() -> Self {
        Self {
            m: true,
            a: true,
            c: true,
            ..Default::default()
        }
    }
}

// ============================================================================
// RISC-V Lifter
// ============================================================================

/// RISC-V instruction lifter
pub struct RiscVLifter {
    /// Register width (32 or 64)
    xlen: u8,
    /// Enabled extensions
    extensions: RiscVExtensions,
}

// ============================================================================
// SmirLifter Implementation
// ============================================================================

impl SmirLifter for RiscVLifter {
    fn source_arch(&self) -> SourceArch {
        if self.xlen == 64 {
            SourceArch::RiscV64
        } else {
            SourceArch::RiscV32
        }
    }

    fn lift_insn(
        &mut self,
        addr: GuestAddr,
        bytes: &[u8],
        ctx: &mut LiftContext,
    ) -> Result<LiftResult, LiftError> {
        if bytes.is_empty() {
            return Err(LiftError::Incomplete {
                addr,
                have: 0,
                need: 2,
            });
        }

        // Determine instruction length from low bits
        let len = if bytes[0] & 0x03 != 0x03 {
            // Compressed instruction (16-bit)
            if !self.extensions.c {
                return Err(LiftError::Unsupported {
                    addr,
                    mnemonic: "compressed instruction (C extension disabled)".to_string(),
                });
            }
            2
        } else if bytes[0] & 0x1F == 0x1F {
            // 48-bit or longer (future extension)
            return Err(LiftError::Unsupported {
                addr,
                mnemonic: "extended instruction (>32 bits)".to_string(),
            });
        } else {
            // Standard 32-bit
            4
        };

        if bytes.len() < len {
            return Err(LiftError::Incomplete {
                addr,
                have: bytes.len(),
                need: len,
            });
        }

        let (ops, control_flow) = if len == 2 {
            let insn = u16::from_le_bytes([bytes[0], bytes[1]]);
            self.lift_insn16(insn, addr, ctx)?
        } else {
            let insn = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.lift_insn32(insn, addr, ctx)?
        };

        // Collect branch targets for block discovery
        let branch_targets = match &control_flow {
            ControlFlow::DirectBranch(target) => vec![*target],
            ControlFlow::CondBranchReg {
                taken, not_taken, ..
            } => vec![*taken, *not_taken],
            _ => vec![],
        };

        Ok(LiftResult {
            ops,
            bytes_consumed: len,
            control_flow,
            branch_targets,
        })
    }

    fn lift_block(
        &mut self,
        addr: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirBlock, LiftError> {
        use crate::ir::{SmirBlock, Terminator, TrapKind};

        let block_id = ctx.get_or_create_block(addr);
        let mut all_ops = Vec::new();
        let mut current_addr = addr;

        loop {
            // Read enough bytes for a compressed or normal instruction
            let bytes = mem
                .read(current_addr, 4)
                .map_err(|e| LiftError::MemoryError {
                    addr: current_addr,
                    error: e,
                })?;

            let result = self.lift_insn(current_addr, &bytes, ctx)?;
            all_ops.extend(result.ops);
            current_addr += result.bytes_consumed as u64;

            if result.control_flow.ends_block() {
                let terminator = match result.control_flow {
                    ControlFlow::Fallthrough | ControlFlow::NextInsn => unreachable!(),
                    ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                        Terminator::Branch {
                            target: ctx.get_or_create_block(target),
                        }
                    }
                    ControlFlow::CondBranch {
                        target,
                        fallthrough,
                        ..
                    } => {
                        let cond_vreg = ctx.alloc_vreg();
                        Terminator::CondBranch {
                            cond: cond_vreg,
                            true_target: ctx.get_or_create_block(target),
                            false_target: ctx.get_or_create_block(fallthrough),
                        }
                    }
                    ControlFlow::CondBranchReg {
                        cond,
                        taken,
                        not_taken,
                    } => Terminator::CondBranch {
                        cond,
                        true_target: ctx.get_or_create_block(taken),
                        false_target: ctx.get_or_create_block(not_taken),
                    },
                    ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
                        target,
                        possible_targets: vec![],
                    },
                    ControlFlow::IndirectBranchMem { addr } => Terminator::IndirectBranchMem {
                        addr,
                        possible_targets: vec![],
                    },
                    ControlFlow::Call { target } => Terminator::Call {
                        target,
                        args: vec![],
                        continuation: ctx.get_or_create_block(current_addr),
                    },
                    ControlFlow::Return => Terminator::Return { values: vec![] },
                    ControlFlow::Trap { kind } | ControlFlow::CondTrap { kind, .. } => {
                        Terminator::Trap { kind }
                    }
                    ControlFlow::Syscall => Terminator::Trap {
                        kind: TrapKind::SystemCall,
                    },
                };

                return Ok(SmirBlock {
                    id: block_id,
                    guest_pc: addr,
                    phis: vec![],
                    ops: all_ops,
                    terminator,
                    exec_count: 0,
                });
            }
        }
    }

    fn lift_function(
        &mut self,
        entry: GuestAddr,
        mem: &dyn MemoryReader,
        ctx: &mut LiftContext,
    ) -> Result<SmirFunction, LiftError> {
        use crate::ir::{CallingConv, FunctionAttrs, SmirFunction};
        use std::collections::HashSet;

        let func_id = FunctionId(ctx.known_functions.len() as u32);
        ctx.known_functions.insert(entry, func_id);

        let mut blocks = Vec::new();
        let mut worklist = vec![entry];
        let mut visited = HashSet::new();
        let mut min_addr = entry;
        let mut max_addr = entry;

        while let Some(addr) = worklist.pop() {
            if visited.contains(&addr) {
                continue;
            }
            visited.insert(addr);

            let block = self.lift_block(addr, mem, ctx)?;

            if block.guest_pc < min_addr {
                min_addr = block.guest_pc;
            }
            // Estimate block end (varies due to compressed instructions)
            let block_end = block.guest_pc + (block.ops.len() * 4) as u64;
            if block_end > max_addr {
                max_addr = block_end;
            }

            for succ in block.successors() {
                if let Some(&succ_addr) = ctx
                    .block_cache
                    .iter()
                    .find(|(_, id)| **id == succ)
                    .map(|(addr, _)| addr)
                {
                    if !visited.contains(&succ_addr) {
                        worklist.push(succ_addr);
                    }
                }
            }

            blocks.push(block);
        }

        let calling_convention = if self.xlen == 64 {
            CallingConv::RiscVStd
        } else {
            CallingConv::RiscVStd
        };

        Ok(SmirFunction {
            id: func_id,
            entry: ctx.get_or_create_block(entry),
            blocks,
            locals: vec![],
            guest_range: (min_addr, max_addr),
            calling_convention,
            attrs: FunctionAttrs::default(),
            x86_instruction_bytes: std::collections::HashMap::new(),
        })
    }
}

// ============================================================================
// Tests
// ============================================================================
