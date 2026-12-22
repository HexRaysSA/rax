//! Bounded single-instruction hot-path JIT for [`super::Aarch32Vcpu`] on x86-64 hosts.
//!
//! Each compiled cache entry covers one decoded A32 or Thumb instruction keyed
//! by `(pc, thumb)` and byte-verified against live guest memory on every entry
//! so external RAM writes or self-modifying code never execute stale native
//! code. Multi-word transfers (`LDM`/`STM`/`PUSH`/`POP`), predicated data
//! instructions, Thumb IT blocks, system/VFP/exclusive instructions, and
//! unaligned `LDRD`/`STRD` stay on
//! [`Executor`](rax_isa_arm::aarch32::execute::instructions::Executor).

use std::collections::HashMap;

use rax_core::error::{Error, Result};
use rax_core::guest::Aarch32Isa;
use rax_isa_arm::aarch32::cpu::ArmMemory;
use rax_isa_arm::aarch32::cpu::Psr;
use rax_smir::abi::aarch32::{Aarch32GuestRegs, Aarch32MemHelpers};
use rax_smir::abi::aarch64::A64LoadRet;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{BlockId, FunctionId, SourceArch};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::lift::aarch32::Aarch32Lifter;
use rax_smir::lift::thumb::ThumbLifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir::lower::SmirLowerer;
use rax_smir::lower::cross::arm::aarch32::x86_64::Aarch32X86_64Lowerer;
use rax_smir::runtime::admission::is_aarch32_x86_64_native_safe_excluding_with_mem;
use rax_smir::runtime::executable_memory::ExecutableMemory;

use super::{Aarch32Vcpu, EmbedBridge};

/// Number of interpreter executions of an instruction PC before compiling it.
pub(super) const A32_JIT_HOT_THRESHOLD: u32 = 64;

/// Maximum compiled single-instruction entries cached per vCPU before reset.
const A32_JIT_CACHE_CAPACITY: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Aarch32JitKey {
    pc: u32,
    thumb: bool,
    isa: Option<Aarch32Isa>,
}

enum CacheSlot {
    Compiled(CompiledInsn),
    Rejected { raw_bytes: [u8; 4], len: u8 },
}

struct CompiledInsn {
    raw_bytes: [u8; 4],
    len: u8,
    exec: ExecutableMemory,
    entry_offset: usize,
    can_exit_normally: bool,
    uses_memory: bool,
}

pub(super) struct Aarch32JitState {
    enabled: bool,
    threshold: u32,
    counts: HashMap<Aarch32JitKey, u32>,
    cache: HashMap<Aarch32JitKey, CacheSlot>,
    hits: u64,
    compiles: u64,
}

impl Aarch32JitState {
    pub(super) fn new() -> Self {
        let enabled = std::env::var_os("RAX_NO_JIT").is_none();
        Self {
            enabled,
            threshold: A32_JIT_HOT_THRESHOLD,
            counts: HashMap::new(),
            cache: HashMap::new(),
            hits: 0,
            compiles: 0,
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.enabled
    }

    pub(super) fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.clear();
        }
    }

    pub(super) fn clear(&mut self) {
        self.counts.clear();
        self.cache.clear();
    }

    pub(super) fn hits(&self) -> u64 {
        self.hits
    }

    pub(super) fn compiles(&self) -> u64 {
        self.compiles
    }
}

/// Bridge memory load helper called from JIT code.
///
/// # Safety
/// `ctx` must point to a valid `EmbedBridge` live for the duration of the call.
extern "C" fn bridge_load(ctx: *mut u8, addr: u64, size: u32, signed: u32) -> A64LoadRet {
    // SAFETY: `Aarch32Vcpu::try_step_jit` passes `&mut self.bridge` and does not
    // move or drop it before `with_native_state` returns.
    let bridge = unsafe { &*(ctx as *const EmbedBridge) };
    let Ok(va) = u32::try_from(addr) else {
        return A64LoadRet { value: 0, ok: 0 };
    };
    let val = match size {
        1 => bridge.read_byte(va).map(|b| {
            if signed != 0 {
                (b as i8) as i64 as u64
            } else {
                u64::from(b)
            }
        }),
        2 => bridge.read_halfword(va).map(|h| {
            if signed != 0 {
                (h as i16) as i64 as u64
            } else {
                u64::from(h)
            }
        }),
        4 => bridge.read_word(va).map(u64::from),
        _ => return A64LoadRet { value: 0, ok: 0 },
    };
    match val {
        Ok(value) => A64LoadRet { value, ok: 1 },
        Err(_) => A64LoadRet { value: 0, ok: 0 },
    }
}

/// Bridge memory store helper called from JIT code.
///
/// # Safety
/// `ctx` must point to a valid, exclusively accessible `EmbedBridge` live for
/// the duration of the call.
extern "C" fn bridge_store(ctx: *mut u8, addr: u64, value: u64, size: u32) -> u64 {
    // SAFETY: `Aarch32Vcpu::try_step_jit` holds `&mut self` across the call and
    // no other reference to `self.bridge` exists during execution.
    let bridge = unsafe { &mut *(ctx as *mut EmbedBridge) };
    let Ok(va) = u32::try_from(addr) else {
        return 0;
    };
    let res = match size {
        1 => bridge.write_byte(va, value as u8),
        2 => bridge.write_halfword(va, value as u16),
        4 => bridge.write_word(va, value as u32),
        _ => return 0,
    };
    u64::from(res.is_ok())
}

fn compile_single_insn(
    pc: u32,
    thumb: bool,
    isa: Option<Aarch32Isa>,
    raw_bytes: [u8; 4],
    len: u8,
) -> Option<CompiledInsn> {
    let slice = &raw_bytes[..usize::from(len)];
    let arch = if thumb {
        SourceArch::Thumb
    } else {
        SourceArch::Aarch32
    };
    let mut ctx = LiftContext::new(arch);
    let lifted = if thumb {
        let mut lifter = match isa {
            Some(isa) => ThumbLifter::with_isa(isa),
            None => ThumbLifter::new(),
        };
        lifter.lift_insn(u64::from(pc), slice, &mut ctx).ok()?
    } else {
        let mut lifter = match isa {
            Some(isa) => Aarch32Lifter::with_isa(isa),
            None => Aarch32Lifter::new(),
        };
        lifter.lift_insn(u64::from(pc), slice, &mut ctx).ok()?
    };

    if lifted.bytes_consumed != usize::from(len) {
        return None;
    }

    let mem_op_count = lifted
        .ops
        .iter()
        .filter(|op| {
            matches!(
                op.kind,
                OpKind::Load { .. }
                    | OpKind::Store { .. }
                    | OpKind::LoadPair { .. }
                    | OpKind::StorePair { .. }
            )
        })
        .count();
    // Multi-word transfers (`LDM`/`STM`/`PUSH`/`POP`) keep Executor's exact
    // upfront word-alignment check and partial-transfer fault semantics.
    // On pre-v6 system-mode profiles, single-word/sub-word memory accesses also
    // stay on `Executor` so `PreV6RotateAndAlign` (`SCTLR.A = 0` rotation /
    // `SCTLR.A = 1` VMSAv5 `DFSR = 0x1` fault) and DTCM routing remain exact.
    if mem_op_count > 1 || (isa.is_some_and(|i| i.is_pre_v6()) && mem_op_count > 0) {
        return None;
    }

    let entry_id = BlockId(0);
    let mut next_block_id = 1u32;
    let mut entry_block = SmirBlock::new(entry_id, u64::from(pc));
    entry_block.ops = lifted.ops;

    let mut exit_blocks: Vec<SmirBlock> = Vec::new();
    let mut exits: HashMap<BlockId, u64> = HashMap::new();
    let mut add_exit = |target_pc: u64| -> BlockId {
        if let Some((&id, _)) = exits.iter().find(|&(_, &addr)| addr == target_pc) {
            return id;
        }
        let id = BlockId(next_block_id);
        next_block_id += 1;
        let mut blk = SmirBlock::new(id, target_pc);
        blk.set_terminator(Terminator::Return { values: Vec::new() });
        exit_blocks.push(blk);
        exits.insert(id, target_pc);
        id
    };

    let can_exit_normally = match lifted.control_flow {
        ControlFlow::Fallthrough | ControlFlow::NextInsn => {
            entry_block.set_terminator(Terminator::Return { values: Vec::new() });
            false
        }
        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
            let t = add_exit(target);
            entry_block.set_terminator(Terminator::Branch { target: t });
            true
        }
        ControlFlow::CondBranch {
            cond,
            target,
            fallthrough,
        } => {
            let cond_v = ctx.alloc_vreg();
            entry_block.ops.push(rax_smir::ir::ops::SmirOp::new(
                rax_smir::ir::types::OpId(entry_block.ops.len() as u16),
                u64::from(pc),
                OpKind::TestCondition { dst: cond_v, cond },
            ));
            let t = add_exit(target);
            let f = add_exit(fallthrough);
            entry_block.set_terminator(Terminator::CondBranch {
                cond: cond_v,
                true_target: t,
                false_target: f,
            });
            true
        }
        ControlFlow::CondBranchReg {
            cond,
            taken,
            not_taken,
        } => {
            let t = add_exit(taken);
            let f = add_exit(not_taken);
            entry_block.set_terminator(Terminator::CondBranch {
                cond,
                true_target: t,
                false_target: f,
            });
            true
        }
        ControlFlow::IndirectBranch { target } => {
            entry_block.set_terminator(Terminator::IndirectBranch {
                target,
                possible_targets: Vec::new(),
            });
            true
        }
        ControlFlow::Call { target } => {
            let cont_pc = u64::from(pc.wrapping_add(u32::from(len)));
            let cont = add_exit(cont_pc);
            entry_block.set_terminator(Terminator::Call {
                target,
                args: Vec::new(),
                continuation: cont,
            });
            true
        }
        ControlFlow::Return
        | ControlFlow::Trap { .. }
        | ControlFlow::CondTrap { .. }
        | ControlFlow::Syscall
        | ControlFlow::IndirectBranchMem { .. } => return None,
    };

    // Keep memory-fault / alignment-bail exits strictly disjoint from normal
    // control-flow exits.
    if can_exit_normally && mem_op_count > 0 {
        return None;
    }

    let mut func = SmirFunction::new(FunctionId(0), entry_id, u64::from(pc));
    func.add_block(entry_block);
    for blk in exit_blocks {
        func.add_block(blk);
    }

    let uses_memory = mem_op_count > 0;
    if !is_aarch32_x86_64_native_safe_excluding_with_mem(&func, &exits, uses_memory) {
        return None;
    }

    let mut lowerer = Aarch32X86_64Lowerer::new();
    lowerer.set_native_exits(exits);
    lowerer.set_mem_helpers(uses_memory);
    lowerer.set_require_word_aligned_pairs(true);
    let lowered = lowerer.lower_function(&func).ok()?;
    let code = lowerer.finalize().ok()?;
    let exec = ExecutableMemory::new(&code).ok()?;

    Some(CompiledInsn {
        raw_bytes,
        len,
        exec,
        entry_offset: lowered.entry_offset,
        can_exit_normally,
        uses_memory,
    })
}

impl Aarch32Vcpu {
    /// Attempt to execute the already-fetched instruction at `(pc, thumb)` via
    /// the bounded x86-64 JIT.
    ///
    /// Returns:
    /// - `Ok(true)`: instruction retired natively (state & `insn_count` updated).
    /// - `Ok(false)`: cold, rejected, or alignment-bailed; caller must execute
    ///   through `Executor`.
    /// - `Err(Error::GuestAccess(_))`: memory helper faulted; caller must return
    ///   immediately without replaying or retiring the instruction.
    pub(super) fn try_step_jit(
        &mut self,
        pc: u32,
        thumb: bool,
        raw_bytes: [u8; 4],
        len: u8,
    ) -> Result<bool> {
        if !self.jit.enabled || self.cpu.cpsr.in_it_block() || self.cpu.cpsr.il || self.cpu.cpsr.j {
            return Ok(false);
        }

        let isa = self.cpu.configured_profile.map(|p| p.isa);
        let key = Aarch32JitKey { pc, thumb, isa };

        // Byte-verify any existing cache entry against freshly fetched RAM.
        let stale = match self.jit.cache.get(&key) {
            Some(CacheSlot::Compiled(entry)) => entry.raw_bytes != raw_bytes || entry.len != len,
            Some(CacheSlot::Rejected {
                raw_bytes: cached,
                len: cached_len,
            }) => *cached != raw_bytes || *cached_len != len,
            None => false,
        };
        if stale {
            self.jit.cache.remove(&key);
            self.jit.counts.remove(&key);
        }

        if !self.jit.cache.contains_key(&key) {
            let count = self.jit.counts.entry(key).or_insert(0);
            *count = count.saturating_add(1);
            if *count < self.jit.threshold {
                return Ok(false);
            }
            if self.jit.cache.len() >= A32_JIT_CACHE_CAPACITY {
                self.jit.clear();
            }
            let slot = match compile_single_insn(pc, thumb, isa, raw_bytes, len) {
                Some(compiled) => {
                    self.jit.compiles = self.jit.compiles.wrapping_add(1);
                    CacheSlot::Compiled(compiled)
                }
                None => CacheSlot::Rejected { raw_bytes, len },
            };
            self.jit.cache.insert(key, slot);
        }

        let Some(CacheSlot::Compiled(entry)) = self.jit.cache.get(&key) else {
            return Ok(false);
        };

        self.cpu.instruction_size = entry.len;

        let mut regs = Aarch32GuestRegs {
            r: self.cpu.regs,
            cpsr: self.cpu.cpsr.to_u32(),
        };

        let helpers = entry.uses_memory.then(|| Aarch32MemHelpers {
            ctx: (&mut self.bridge as *mut EmbedBridge) as u64,
            load_fn: bridge_load as *const () as u64,
            store_fn: bridge_store as *const () as u64,
        });

        let exit = regs.with_native_state(helpers, |state| {
            // SAFETY: The x86-64 lowerer emitted this entry for the shared
            // Arm register layout. The bridge and code stay live for the call.
            unsafe { entry.exec.run_aarch64(entry.entry_offset, state) };
        });

        // Any recorded memory fault aborts immediately without replaying or
        // committing registers / `insn_count`.
        if let Some(fault) = self.bridge.state.borrow_mut().fault.take() {
            return Err(Error::GuestAccess(fault));
        }

        if entry.can_exit_normally {
            if !exit.exited {
                // Unexpected non-exit on a control-flow instruction; fail closed
                // back to the interpreter without committing.
                return Ok(false);
            }
            self.cpu.regs[..15].copy_from_slice(&regs.r[..15]);
            self.cpu.regs[15] = exit.pc as u32;
            self.cpu.cpsr = Psr::from_u32(regs.cpsr);
        } else {
            if exit.exited {
                // Unaligned `LDRD`/`STRD` bail before memory access: fall back
                // cleanly to `Executor` for exact `Unaligned` error reporting.
                return Ok(false);
            }
            self.cpu.regs[..15].copy_from_slice(&regs.r[..15]);
            self.cpu.regs[15] = pc.wrapping_add(u32::from(entry.len));
            self.cpu.cpsr = Psr::from_u32(regs.cpsr);
        }

        self.jit.hits = self.jit.hits.wrapping_add(1);
        self.insn_count = self.insn_count.wrapping_add(1);
        Ok(true)
    }
}
