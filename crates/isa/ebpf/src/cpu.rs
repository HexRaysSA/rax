//! Instruction execution, call frames and metering.

use std::fmt;

use rax_model_ebpf::decode::{
    AluWidth, AtomicKind, BinAluOp, EbpfDecodeError, EbpfDialect, EbpfInsn, EbpfOp, EbpfSrc,
    EndianOp, FRAME_PTR_REG, INSN_SIZE, JmpCond, SbpfVersion, decode_insn,
};
use rax_model_ebpf::{CallForm, EbpfCallFrame, EbpfConfig, EbpfTrap};
use rax_state::Endian;
use rax_state::ebpf::EbpfRegisters;

use crate::arith;
use crate::memory::EbpfMemory;
use crate::registry::Registry;

/// Outcome of a single instruction step or program run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EbpfExit {
    /// Top-level `exit` executed (`call_depth == 0`), returning `r0`.
    Exit { r0: u64 },
    /// External syscall invoked (`CALL_IMM` with `src == 0` or non-static syscall).
    Syscall { key: u32, next_pc: u64 },
    /// Unregistered RFC 9669 helper call by BTF ID (`CALL_IMM` with `src == 2`).
    /// The host supplies `r0` and resumes at `next_pc`, as for [`Self::Syscall`].
    BtfHelper { id: u32, next_pc: u64 },
    /// Architectural trap or fault occurred.
    Trap(EbpfTrap),
}

/// Direct interpreter CPU for eBPF (RFC 9669) and Solana SBPF (V0–V4).
pub struct EbpfCpu {
    /// Architectural registers (`r0..r10` and `pc`).
    pub regs: EbpfRegisters,
    /// Configuration parameters.
    pub config: EbpfConfig,
    /// Shadow call stack for BPF-to-BPF calls.
    pub call_frames: Vec<EbpfCallFrame>,
    /// Number of instructions executed.
    pub insn_count: u64,
    /// Internal function registry mapping hash/key -> target byte PC (for SBPF V0–V2).
    pub function_registry: Registry<u64>,
    /// Registered syscall callbacks mapping key -> handler `(regs: &mut [u64; 11], mem: &mut dyn EbpfMemory) -> Result<u64, EbpfTrap>`.
    pub(crate) syscall_handlers: Registry<Box<HelperHandler>>,
    /// Registered RFC 9669 helper callbacks by BTF ID, a namespace separate
    /// from static helper IDs (RFC 9669 section 4.3.1).
    pub(crate) btf_helpers: Registry<Box<HelperHandler>>,
}

/// A host helper: receives `r0..r10` and guest memory, returns `r0`.
pub(crate) type HelperHandler =
    dyn FnMut(&mut [u64; 11], &mut dyn EbpfMemory) -> std::result::Result<u64, EbpfTrap> + Send;

impl fmt::Debug for EbpfCpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EbpfCpu")
            .field("regs", &self.regs)
            .field("config", &self.config)
            .field("call_frames", &self.call_frames)
            .field("insn_count", &self.insn_count)
            .finish()
    }
}

impl Default for EbpfCpu {
    fn default() -> Self {
        Self::new(EbpfConfig::default())
    }
}

impl EbpfCpu {
    /// Create a new eBPF / Solana SBPF CPU with the given configuration.
    pub fn new(config: EbpfConfig) -> Self {
        let mut regs = EbpfRegisters::default();
        regs.r[FRAME_PTR_REG as usize] = config.initial_frame_pointer();
        Self {
            regs,
            config,
            call_frames: Vec::new(),
            insn_count: 0,
            function_registry: Registry::default(),
            syscall_handlers: Registry::default(),
            btf_helpers: Registry::default(),
        }
    }

    /// Create a new standard IETF RFC 9669 little-endian eBPF CPU.
    pub fn rfc9669() -> Self {
        Self::new(EbpfConfig::default())
    }

    /// Create a new Solana SBPF CPU for the given SBPF version.
    pub fn solana(version: SbpfVersion) -> Self {
        Self::new(EbpfConfig {
            dialect: EbpfDialect::Solana(version),
            endian: Endian::Little,
            ..EbpfConfig::default()
        })
    }

    /// Register an internal function entry point (byte PC) by 32-bit key.
    pub fn register_function(&mut self, key: u32, target_pc: u64) {
        self.function_registry.insert(key, target_pc);
    }

    /// Register a host syscall callback by 32-bit key. In RFC 9669 this
    /// resolves static helper IDs only; see [`Self::register_btf_helper`].
    pub fn register_syscall<F>(&mut self, key: u32, handler: F)
    where
        F: FnMut(&mut [u64; 11], &mut dyn EbpfMemory) -> std::result::Result<u64, EbpfTrap>
            + Send
            + 'static,
    {
        self.syscall_handlers.insert(key, Box::new(handler));
    }

    /// Register an RFC 9669 helper callback by BTF ID (`CALL_IMM` with
    /// `src == 2`). Its return value is written to `r0`.
    pub fn register_btf_helper<F>(&mut self, id: u32, handler: F)
    where
        F: FnMut(&mut [u64; 11], &mut dyn EbpfMemory) -> std::result::Result<u64, EbpfTrap>
            + Send
            + 'static,
    {
        self.btf_helpers.insert(id, Box::new(handler));
    }

    /// Fetch and decode the instruction at `self.regs.pc`.
    pub fn fetch_and_decode(
        &self,
        mem: &mut dyn EbpfMemory,
    ) -> std::result::Result<EbpfInsn, EbpfTrap> {
        let pc = self.regs.pc;
        self.config.validate_target_pc(pc, pc)?;
        let mut buf = [0u8; 16];
        mem.fetch_bytes(pc, &mut buf[..8])
            .map_err(|fault| EbpfTrap::MemoryFault { pc, fault })?;
        if buf[0] == 0x18 {
            if let Some((_, end)) = self.config.text_range
                && pc.checked_add(16).is_none_or(|next_pc| next_pc > end)
            {
                return Err(EbpfTrap::DecodeError {
                    pc,
                    error: EbpfDecodeError::UnexpectedEof {
                        needed: 16,
                        available: end.saturating_sub(pc) as usize,
                    },
                });
            }
            mem.fetch_bytes(pc.wrapping_add(8), &mut buf[8..16])
                .map_err(|fault| EbpfTrap::MemoryFault { pc, fault })?;
            decode_insn(&buf[..16], self.config.dialect, self.config.endian)
                .map_err(|error| EbpfTrap::DecodeError { pc, error })
        } else {
            decode_insn(&buf[..8], self.config.dialect, self.config.endian)
                .map_err(|error| EbpfTrap::DecodeError { pc, error })
        }
    }

    /// Execute a single decoded instruction against `self.regs` and `mem`.
    pub fn execute_decoded(
        &mut self,
        insn: &EbpfInsn,
        mem: &mut dyn EbpfMemory,
    ) -> std::result::Result<Option<EbpfExit>, EbpfTrap> {
        let pc = self.regs.pc;
        let mut next_pc = pc.wrapping_add(u64::from(insn.size));
        let endian = self.config.endian;

        match insn.op {
            EbpfOp::LoadImm64 {
                dst,
                src_type,
                imm64,
            } => {
                self.regs.r[dst as usize] =
                    self.config
                        .platform
                        .load_imm64(self.config.dialect, pc, src_type, imm64)?;
            }

            EbpfOp::LoadReg {
                dst,
                base,
                off,
                width,
                sign_extend,
            } => {
                let addr = (self.regs.r[base as usize] as i64).wrapping_add(i64::from(off)) as u64;
                let val = mem
                    .load(addr, width, sign_extend, endian)
                    .map_err(|fault| EbpfTrap::MemoryFault { pc, fault })?;
                self.regs.r[dst as usize] = val;
            }

            EbpfOp::StoreImm {
                base,
                off,
                imm,
                width,
            } => {
                let addr = (self.regs.r[base as usize] as i64).wrapping_add(i64::from(off)) as u64;
                let val = imm as i64 as u64;
                mem.store(addr, val, width, endian)
                    .map_err(|fault| EbpfTrap::MemoryFault { pc, fault })?;
            }

            EbpfOp::StoreReg {
                base,
                off,
                src,
                width,
            } => {
                let addr = (self.regs.r[base as usize] as i64).wrapping_add(i64::from(off)) as u64;
                let val = self.regs.r[src as usize];
                mem.store(addr, val, width, endian)
                    .map_err(|fault| EbpfTrap::MemoryFault { pc, fault })?;
            }

            EbpfOp::Atomic {
                base,
                off,
                src,
                width,
                kind,
            } => {
                let addr = (self.regs.r[base as usize] as i64).wrapping_add(i64::from(off)) as u64;
                let old = mem
                    .atomic(
                        addr,
                        width,
                        endian,
                        kind,
                        self.regs.r[src as usize],
                        self.regs.r[0],
                    )
                    .map_err(|fault| EbpfTrap::MemoryFault { pc, fault })?;
                match kind {
                    AtomicKind::Add { fetch: true }
                    | AtomicKind::Or { fetch: true }
                    | AtomicKind::And { fetch: true }
                    | AtomicKind::Xor { fetch: true }
                    | AtomicKind::Xchg => self.regs.r[src as usize] = old,
                    AtomicKind::Cmpxchg => self.regs.r[0] = old,
                    _ => {}
                }
            }

            EbpfOp::BinAlu {
                width,
                op,
                dst,
                src,
            } => {
                let d_val = self.regs.r[dst as usize];
                let (s_sext64, s_zext64) = match src {
                    EbpfSrc::Imm(imm) => (imm as i64 as u64, imm as u32 as u64),
                    EbpfSrc::Reg(r) => {
                        let v = self.regs.r[r as usize];
                        (v, v)
                    }
                };

                let res = match (width, op) {
                    (AluWidth::W32, BinAluOp::Add { sign_extend_32 }) => {
                        let r32 = (d_val as i32).wrapping_add(s_sext64 as i32);
                        if sign_extend_32 {
                            r32 as i64 as u64
                        } else {
                            r32 as u32 as u64
                        }
                    }
                    (AluWidth::W64, BinAluOp::Add { .. }) => d_val.wrapping_add(s_sext64),

                    (
                        AluWidth::W32,
                        BinAluOp::Sub {
                            sign_extend_32,
                            swap_operands,
                        },
                    ) => {
                        let r32 = if swap_operands {
                            (s_sext64 as i32).wrapping_sub(d_val as i32)
                        } else {
                            (d_val as i32).wrapping_sub(s_sext64 as i32)
                        };
                        if sign_extend_32 {
                            r32 as i64 as u64
                        } else {
                            r32 as u32 as u64
                        }
                    }
                    (AluWidth::W64, BinAluOp::Sub { swap_operands, .. }) => {
                        if swap_operands {
                            s_sext64.wrapping_sub(d_val)
                        } else {
                            d_val.wrapping_sub(s_sext64)
                        }
                    }

                    (AluWidth::W32, BinAluOp::Mul { sign_extend_32 }) => {
                        // The low 32 bits of a product do not depend on operand
                        // signedness. The unsigned form is RFC 9669's definition,
                        // and the formal tier can equate its multiplier circuit
                        // bit-precisely (a signed one it cannot).
                        let r32 = (d_val as u32).wrapping_mul(s_sext64 as u32);
                        if sign_extend_32 {
                            r32 as i32 as i64 as u64
                        } else {
                            u64::from(r32)
                        }
                    }
                    (AluWidth::W64, BinAluOp::Mul { .. }) => d_val.wrapping_mul(s_sext64),

                    (_, BinAluOp::Uhmul64) => {
                        ((d_val as u128).wrapping_mul(s_zext64 as u128) >> 64) as u64
                    }
                    (_, BinAluOp::Shmul64) => {
                        ((d_val as i64 as i128).wrapping_mul(s_sext64 as i64 as i128) >> 64) as u64
                    }

                    (AluWidth::W32, BinAluOp::Udiv { trap_on_zero, .. }) => {
                        let a = d_val as u32;
                        let b = s_sext64 as u32;
                        if b == 0 {
                            if trap_on_zero {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            0
                        } else {
                            u64::from(arith::udiv32(a, b))
                        }
                    }
                    (
                        AluWidth::W64,
                        BinAluOp::Udiv {
                            trap_on_zero,
                            imm_zero_extended_64,
                        },
                    ) => {
                        let b = if imm_zero_extended_64 {
                            s_zext64
                        } else {
                            s_sext64
                        };
                        if b == 0 {
                            if trap_on_zero {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            0
                        } else {
                            arith::udiv64(d_val, b)
                        }
                    }

                    (AluWidth::W32, BinAluOp::Urem { trap_on_zero, .. }) => {
                        let a = d_val as u32;
                        let b = s_sext64 as u32;
                        if b == 0 {
                            if trap_on_zero {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            u64::from(a)
                        } else {
                            u64::from(arith::urem32(a, b))
                        }
                    }
                    (
                        AluWidth::W64,
                        BinAluOp::Urem {
                            trap_on_zero,
                            imm_zero_extended_64,
                        },
                    ) => {
                        let b = if imm_zero_extended_64 {
                            s_zext64
                        } else {
                            s_sext64
                        };
                        if b == 0 {
                            if trap_on_zero {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            d_val
                        } else {
                            arith::urem64(d_val, b)
                        }
                    }

                    (
                        AluWidth::W32,
                        BinAluOp::Sdiv {
                            trap_on_zero_or_overflow,
                        },
                    ) => {
                        let a = d_val as i32;
                        let b = s_sext64 as i32;
                        if b == 0 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            0
                        } else if a == i32::MIN && b == -1 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideOverflow { pc });
                            }
                            u64::from(i32::MIN as u32)
                        } else {
                            u64::from(arith::sdiv32(a, b) as u32)
                        }
                    }
                    (
                        AluWidth::W64,
                        BinAluOp::Sdiv {
                            trap_on_zero_or_overflow,
                        },
                    ) => {
                        let a = d_val as i64;
                        let b = s_sext64 as i64;
                        if b == 0 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            0
                        } else if a == i64::MIN && b == -1 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideOverflow { pc });
                            }
                            i64::MIN as u64
                        } else {
                            arith::sdiv64(a, b) as u64
                        }
                    }

                    (
                        AluWidth::W32,
                        BinAluOp::Srem {
                            trap_on_zero_or_overflow,
                        },
                    ) => {
                        let a = d_val as i32;
                        let b = s_sext64 as i32;
                        if b == 0 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            u64::from(a as u32)
                        } else if a == i32::MIN && b == -1 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideOverflow { pc });
                            }
                            0
                        } else {
                            u64::from(arith::srem32(a, b) as u32)
                        }
                    }
                    (
                        AluWidth::W64,
                        BinAluOp::Srem {
                            trap_on_zero_or_overflow,
                        },
                    ) => {
                        let a = d_val as i64;
                        let b = s_sext64 as i64;
                        if b == 0 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideByZero { pc });
                            }
                            a as u64
                        } else if a == i64::MIN && b == -1 {
                            if trap_on_zero_or_overflow {
                                return Err(EbpfTrap::DivideOverflow { pc });
                            }
                            0
                        } else {
                            arith::srem64(a, b) as u64
                        }
                    }

                    (AluWidth::W32, BinAluOp::Or) => u64::from((d_val as u32) | (s_sext64 as u32)),
                    (AluWidth::W64, BinAluOp::Or) => d_val | s_sext64,

                    (AluWidth::W32, BinAluOp::And) => u64::from((d_val as u32) & (s_sext64 as u32)),
                    (AluWidth::W64, BinAluOp::And) => d_val & s_sext64,

                    (AluWidth::W32, BinAluOp::Xor) => u64::from((d_val as u32) ^ (s_sext64 as u32)),
                    (AluWidth::W64, BinAluOp::Xor) => d_val ^ s_sext64,

                    (AluWidth::W32, BinAluOp::Lsh) => {
                        u64::from((d_val as u32).wrapping_shl(s_sext64 as u32))
                    }
                    (AluWidth::W64, BinAluOp::Lsh) => d_val.wrapping_shl(s_sext64 as u32),

                    (AluWidth::W32, BinAluOp::Rsh) => {
                        u64::from((d_val as u32).wrapping_shr(s_sext64 as u32))
                    }
                    (AluWidth::W64, BinAluOp::Rsh) => d_val.wrapping_shr(s_sext64 as u32),

                    (AluWidth::W32, BinAluOp::Arsh) => {
                        u64::from((d_val as i32).wrapping_shr(s_sext64 as u32) as u32)
                    }
                    (AluWidth::W64, BinAluOp::Arsh) => {
                        (d_val as i64).wrapping_shr(s_sext64 as u32) as u64
                    }

                    (
                        width,
                        BinAluOp::Mov {
                            sign_extend_from_bits,
                            sign_extend_to_64,
                        },
                    ) => match (width, sign_extend_from_bits, sign_extend_to_64) {
                        (AluWidth::W32, Some(8), false) => u64::from(s_sext64 as i8 as i32 as u32),
                        (AluWidth::W32, Some(16), false) => {
                            u64::from(s_sext64 as i16 as i32 as u32)
                        }
                        (_, Some(8), true) => s_sext64 as i8 as i64 as u64,
                        (_, Some(16), true) => s_sext64 as i16 as i64 as u64,
                        (_, Some(32), true) => s_sext64 as i32 as i64 as u64,
                        (AluWidth::W32, _, _) => u64::from(s_sext64 as u32),
                        (AluWidth::W64, _, _) => s_sext64,
                    },

                    (_, BinAluOp::Hor64Imm) => d_val | (s_zext64 << 32),
                };

                self.regs.r[dst as usize] = res;
            }

            EbpfOp::Neg { width, dst } => {
                let d_val = self.regs.r[dst as usize];
                self.regs.r[dst as usize] = match width {
                    AluWidth::W32 => u64::from((d_val as i32).wrapping_neg() as u32),
                    AluWidth::W64 => (d_val as i64).wrapping_neg() as u64,
                };
            }

            EbpfOp::Endian { dst, op } => {
                let d_val = self.regs.r[dst as usize];
                let swap = match (endian, op) {
                    (Endian::Little, EndianOp::ToLe(_)) | (Endian::Big, EndianOp::ToBe(_)) => false,
                    (Endian::Little, EndianOp::ToBe(_))
                    | (Endian::Big, EndianOp::ToLe(_))
                    | (_, EndianOp::Bswap(_)) => true,
                };
                let bits = match op {
                    EndianOp::ToLe(b) | EndianOp::ToBe(b) | EndianOp::Bswap(b) => b,
                };
                self.regs.r[dst as usize] = match (bits, swap) {
                    (16, false) => u64::from(d_val as u16),
                    (16, true) => u64::from((d_val as u16).swap_bytes()),
                    (32, false) => u64::from(d_val as u32),
                    (32, true) => u64::from((d_val as u32).swap_bytes()),
                    (_, false) => d_val,
                    (_, true) => d_val.swap_bytes(),
                };
            }

            EbpfOp::Jump { offset_insns } => {
                let delta_bytes = i64::from(offset_insns).wrapping_mul(INSN_SIZE as i64);
                let target_pc = (next_pc as i64).wrapping_add(delta_bytes) as u64;
                self.config.validate_target_pc(pc, target_pc)?;
                next_pc = target_pc;
            }

            EbpfOp::JumpCond {
                width,
                cond,
                dst,
                src,
                offset_insns,
            } => {
                let d_val = self.regs.r[dst as usize];
                let s_val = match src {
                    EbpfSrc::Imm(imm) => imm as i64 as u64,
                    EbpfSrc::Reg(r) => self.regs.r[r as usize],
                };
                let taken = match (width, cond) {
                    (AluWidth::W64, JmpCond::Jeq) => d_val == s_val,
                    (AluWidth::W64, JmpCond::Jgt) => d_val > s_val,
                    (AluWidth::W64, JmpCond::Jge) => d_val >= s_val,
                    (AluWidth::W64, JmpCond::Jset) => (d_val & s_val) != 0,
                    (AluWidth::W64, JmpCond::Jne) => d_val != s_val,
                    (AluWidth::W64, JmpCond::Jsgt) => (d_val as i64) > (s_val as i64),
                    (AluWidth::W64, JmpCond::Jsge) => (d_val as i64) >= (s_val as i64),
                    (AluWidth::W64, JmpCond::Jlt) => d_val < s_val,
                    (AluWidth::W64, JmpCond::Jle) => d_val <= s_val,
                    (AluWidth::W64, JmpCond::Jslt) => (d_val as i64) < (s_val as i64),
                    (AluWidth::W64, JmpCond::Jsle) => (d_val as i64) <= (s_val as i64),

                    (AluWidth::W32, JmpCond::Jeq) => (d_val as u32) == (s_val as u32),
                    (AluWidth::W32, JmpCond::Jgt) => (d_val as u32) > (s_val as u32),
                    (AluWidth::W32, JmpCond::Jge) => (d_val as u32) >= (s_val as u32),
                    (AluWidth::W32, JmpCond::Jset) => ((d_val as u32) & (s_val as u32)) != 0,
                    (AluWidth::W32, JmpCond::Jne) => (d_val as u32) != (s_val as u32),
                    (AluWidth::W32, JmpCond::Jsgt) => (d_val as i32) > (s_val as i32),
                    (AluWidth::W32, JmpCond::Jsge) => (d_val as i32) >= (s_val as i32),
                    (AluWidth::W32, JmpCond::Jlt) => (d_val as u32) < (s_val as u32),
                    (AluWidth::W32, JmpCond::Jle) => (d_val as u32) <= (s_val as u32),
                    (AluWidth::W32, JmpCond::Jslt) => (d_val as i32) < (s_val as i32),
                    (AluWidth::W32, JmpCond::Jsle) => (d_val as i32) <= (s_val as i32),
                };
                if taken {
                    let delta_bytes = i64::from(offset_insns).wrapping_mul(INSN_SIZE as i64);
                    let target_pc = (next_pc as i64).wrapping_add(delta_bytes) as u64;
                    self.config.validate_target_pc(pc, target_pc)?;
                    next_pc = target_pc;
                }
            }

            EbpfOp::CallImm { src_kind, imm } => {
                let key = imm as u32;
                if self.config.dialect == EbpfDialect::Rfc9669 && src_kind == 2 {
                    let Some(handler) = self.btf_helpers.function(key) else {
                        self.regs.pc = next_pc;
                        return Ok(Some(EbpfExit::BtfHelper { id: key, next_pc }));
                    };
                    self.regs.r[0] = handler(&mut self.regs.r, mem)?;
                    self.regs.pc = next_pc;
                    return Ok(None);
                }
                let static_syscalls = self
                    .config
                    .dialect
                    .sbpf_version()
                    .is_none_or(|v| v.static_syscalls());

                // Anza legacy CALL_IMM resolves the external registry first and
                // then the internal registry; a colliding key executes both.
                let mut external_resolved = false;
                if !static_syscalls && let Some(handler) = self.syscall_handlers.function(key) {
                    self.regs.r[0] = handler(&mut self.regs.r, mem)?;
                    external_resolved = true;
                }

                if src_kind == 1 && static_syscalls {
                    // PC-relative local function call: target_pc = next_pc + imm * 8
                    let delta_bytes = i64::from(imm).wrapping_mul(INSN_SIZE as i64);
                    let target_pc = (next_pc as i64).wrapping_add(delta_bytes) as u64;
                    self.config.enter_call(
                        CallForm::Relative,
                        &mut self.regs.r,
                        &mut self.call_frames,
                        pc,
                        target_pc,
                        next_pc,
                        key,
                    )?;
                    next_pc = target_pc;
                } else if !static_syscalls && let Some(&target_pc) = self.function_registry.get(key)
                {
                    // Legacy Solana SBPF V0–V2 internal function call by hash key
                    self.config.enter_call(
                        CallForm::Registry,
                        &mut self.regs.r,
                        &mut self.call_frames,
                        pc,
                        target_pc,
                        next_pc,
                        key,
                    )?;
                    next_pc = target_pc;
                } else if external_resolved {
                    // The external-only legacy call has already completed.
                } else if let Some(handler) = self.syscall_handlers.function(key) {
                    let ret = handler(&mut self.regs.r, mem)?;
                    self.regs.r[0] = ret;
                } else {
                    self.regs.pc = next_pc;
                    return Ok(Some(EbpfExit::Syscall { key, next_pc }));
                }
            }

            EbpfOp::CallReg { target_reg } => {
                let raw_target = self.regs.r[target_reg as usize];
                // The reference CALLX converts the byte address to a slot index.
                let target_pc = if self.config.dialect.is_solana() {
                    raw_target & !7
                } else {
                    raw_target
                };
                self.config.enter_call(
                    CallForm::Register,
                    &mut self.regs.r,
                    &mut self.call_frames,
                    pc,
                    target_pc,
                    next_pc,
                    raw_target as u32,
                )?;
                next_pc = target_pc;
            }

            EbpfOp::Exit => {
                if let Some(frame) = self.call_frames.pop() {
                    self.regs.r[6..10].copy_from_slice(&frame.caller_saved_regs);
                    self.regs.r[FRAME_PTR_REG as usize] = frame.frame_pointer;
                    next_pc = frame.return_pc;
                } else {
                    self.regs.pc = next_pc;
                    return Ok(Some(EbpfExit::Exit { r0: self.regs.r[0] }));
                }
            }
        }

        self.regs.pc = next_pc;
        Ok(None)
    }

    /// Fetch, decode, and execute a single instruction.
    pub fn step(
        &mut self,
        mem: &mut dyn EbpfMemory,
    ) -> std::result::Result<Option<EbpfExit>, EbpfTrap> {
        let pc = self.regs.pc;
        if let Some(max) = self.config.max_instructions
            && self.insn_count >= max
        {
            return Err(EbpfTrap::ExceededMaxInstructions { pc });
        }
        // The reference instruction meter charges an instruction before its
        // fetch: a slot that overruns the text or fails to decode still
        // consumes its compute unit (Anza `Interpreter::step`).
        self.insn_count = self.insn_count.wrapping_add(1);
        let insn = self.fetch_and_decode(mem)?;
        self.execute_decoded(&insn, mem)
    }

    /// Run until an [`EbpfExit`] (program exit, unhandled syscall, or trap) occurs.
    pub fn run(&mut self, mem: &mut dyn EbpfMemory) -> EbpfExit {
        loop {
            match self.step(mem) {
                Ok(Some(exit)) => return exit,
                Ok(None) => continue,
                Err(trap) => return EbpfExit::Trap(trap),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vm_memory::{GuestAddress, GuestMemoryMmap};

    /// One little-endian instruction slot.
    fn encode_basic(opc: u8, dst: u8, src: u8, off: i16, imm: i32) -> [u8; 8] {
        let off_b = off.to_le_bytes();
        let imm_b = imm.to_le_bytes();
        [
            opc,
            (src << 4) | (dst & 0x0f),
            off_b[0],
            off_b[1],
            imm_b[0],
            imm_b[1],
            imm_b[2],
            imm_b[3],
        ]
    }

    /// 64 KiB of guest RAM with `program` at address zero.
    fn memory(program: &[u8]) -> GuestMemoryMmap {
        let mut ram = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap();
        ram.write_bytes(0, program).unwrap();
        ram
    }

    #[test]
    fn rfc9669_div_mod_sdiv_smod_edge_cases() {
        let mut prog = Vec::new();
        // r0 = 0x1_0000_0005 / 0 (div64 by 0 -> 0)
        prog.extend_from_slice(&encode_basic(0x3f, 0, 1, 0, 0));
        // r2 = 0x1_0000_0005 % 0 (mod64 by 0 -> unchanged)
        prog.extend_from_slice(&encode_basic(0x9f, 2, 1, 0, 0));
        // r3 = (u32)0x1_0000_0005 % 0 (mod32 by 0 -> zero-extended low 32 bits = 5)
        prog.extend_from_slice(&encode_basic(0x9c, 3, 1, 0, 0));
        // r4 = i64::MIN /s -1 (sdiv64 overflow -> i64::MIN)
        prog.extend_from_slice(&encode_basic(0x37, 4, 0, 1, -1));
        // r5 = i64::MIN %s -1 (smod64 overflow -> 0)
        prog.extend_from_slice(&encode_basic(0x97, 5, 0, 1, -1));
        // r6 = -13 /s 3 -> -4, r7 = -13 %s 3 -> -1
        prog.extend_from_slice(&encode_basic(0x37, 6, 0, 1, 3));
        prog.extend_from_slice(&encode_basic(0x97, 7, 0, 1, 3));
        prog.extend_from_slice(&encode_basic(0x95, 0, 0, 0, 0));

        let mut mem = memory(&prog);

        let mut cpu = EbpfCpu::rfc9669();
        cpu.regs.r[0] = 0x1_0000_0005;
        cpu.regs.r[1] = 0;
        cpu.regs.r[2] = 0x1_0000_0005;
        cpu.regs.r[3] = 0x1_0000_0005;
        cpu.regs.r[4] = i64::MIN as u64;
        cpu.regs.r[5] = i64::MIN as u64;
        cpu.regs.r[6] = (-13i64) as u64;
        cpu.regs.r[7] = (-13i64) as u64;

        let exit = cpu.run(&mut mem);
        assert_eq!(exit, EbpfExit::Exit { r0: 0 });
        assert_eq!(cpu.regs.r[2], 0x1_0000_0005);
        assert_eq!(cpu.regs.r[3], 5);
        assert_eq!(cpu.regs.r[4], i64::MIN as u64);
        assert_eq!(cpu.regs.r[5], 0);
        assert_eq!(cpu.regs.r[6], (-4i64) as u64);
        assert_eq!(cpu.regs.r[7], (-1i64) as u64);
    }

    #[test]
    fn solana_sbpf_v0_to_v4_dialect_differences() {
        // 1. ADD32_IMM sign-extends in V0/V1/V3/V4, zero-extends in V2
        let add32_neg1 = encode_basic(0x04, 1, 0, 0, -1);
        let exit_insn = encode_basic(0x95, 0, 0, 0, 0);
        let mut prog = Vec::new();
        prog.extend_from_slice(&add32_neg1);
        prog.extend_from_slice(&exit_insn);

        for (ver, expected_r1) in [
            (SbpfVersion::V0, u64::MAX),
            (SbpfVersion::V1, u64::MAX),
            (SbpfVersion::V2, u64::from(u32::MAX)),
            (SbpfVersion::V3, u64::MAX),
            (SbpfVersion::V4, u64::MAX),
        ] {
            let mut mem = memory(&prog);
            let mut cpu = EbpfCpu::solana(ver);
            cpu.regs.r[1] = 0;
            cpu.run(&mut mem);
            assert_eq!(cpu.regs.r[1], expected_r1, "ADD32_IMM mismatch on {ver:?}");
        }

        // 2. SUB64_IMM swaps operands in V2 (`dst = imm - dst`), normal in V0/V1/V3/V4 (`dst = dst - imm`)
        let sub64_imm = encode_basic(0x17, 1, 0, 0, 100);
        let mut prog_sub = Vec::new();
        prog_sub.extend_from_slice(&sub64_imm);
        prog_sub.extend_from_slice(&exit_insn);

        for (ver, expected_r1) in [
            (SbpfVersion::V1, 30u64.wrapping_sub(100)),
            (SbpfVersion::V2, 100u64.wrapping_sub(30)),
            (SbpfVersion::V3, 30u64.wrapping_sub(100)),
        ] {
            let mut mem = memory(&prog_sub);
            let mut cpu = EbpfCpu::solana(ver);
            cpu.regs.r[1] = 30;
            cpu.run(&mut mem);
            assert_eq!(cpu.regs.r[1], expected_r1, "SUB64_IMM mismatch on {ver:?}");
        }

        // 3. SBPF V2 PQR class (UHMUL64, SHMUL64, SDIV64 overflow trap)
        let mut prog_v2 = Vec::new();
        // HOR64_IMM r1, 0x1234_5678
        prog_v2.extend_from_slice(&encode_basic(0xf7, 1, 0, 0, 0x1234_5678));
        // UHMUL64_REG r2, r3
        prog_v2.extend_from_slice(&encode_basic(0x3e, 2, 3, 0, 0));
        // SHMUL64_IMM r4, -2
        prog_v2.extend_from_slice(&encode_basic(0xb6, 4, 0, 0, -2));
        prog_v2.extend_from_slice(&exit_insn);

        let mut mem_v2 = memory(&prog_v2);
        let mut cpu_v2 = EbpfCpu::solana(SbpfVersion::V2);
        cpu_v2.regs.r[1] = 0x9abc_def0;
        cpu_v2.regs.r[2] = u64::MAX;
        cpu_v2.regs.r[3] = 2;
        cpu_v2.regs.r[4] = i64::MIN as u64;
        cpu_v2.run(&mut mem_v2);
        assert_eq!(cpu_v2.regs.r[1], 0x1234_5678_9abc_def0);
        assert_eq!(cpu_v2.regs.r[2], 1);
        assert_eq!(cpu_v2.regs.r[4], 1);
    }
}
