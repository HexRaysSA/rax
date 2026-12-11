//! Hot guest GPR caching in callee-saved x86-64 registers (`RBX`, `R12`–`R15`)
//! for `Aarch64X86_64Lowerer`.
//!
//! `Aarch64X86_64Lowerer` reserves only `RDI` (state), `RSI` (addr), `RAX`,
//! `RDX`, `RCX`, and `R8`–`R11` for instruction lowering, leaving all five
//! callee-saved integer registers (`RBX`, `R12`, `R13`, `R14`, `R15`) free.
//!
//! When enabled, we count accesses to `ArmReg::X(0..30)` and `ArmReg::Sp` across
//! all non-exit, non-fallback blocks and pin up to 5 hottest guest GPRs into
//! `RBX`, `R12`–`R15` for the lifetime of the compiled region:
//! - Prologue saves only the used host callee-saved registers into fixed
//!   `[RBP - frame_size - 8*(i+1)]` slots and loads the pinned guest GPRs from
//!   `[STATE + off]`.
//! - Epilogue (used by every normal exit and fault bail) flushes pinned guest
//!   GPRs back to `[STATE + off]` and restores the host callee-saved registers.
//! - Helpers that read or mutate `Aarch64GuestRegs::{x, sp}` (`pauth_fn` and
//!   `insn_fallback_fn`) flush before the call and reload after.
//! - Ordinary memory/FP/SIMD helpers (`load_fn`, `store_fn`, `atomic_*`,
//!   `pair_*`, `vec_*`, `fp_op_fn`, `simd_op_fn`) never inspect `state.x[]` or
//!   `state.sp`, and the C ABI preserves `RBX`/`R12`–`R15` across them.

use std::collections::HashMap;

use crate::smir::ir::types::{ArchReg, ArmReg, OpWidth, VReg};
use crate::smir::ir::{SmirFunction, Terminator};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::x86_64::X86Emitter;

use super::{A64_SP_OFFSET, A64_X0_OFFSET, Aarch64X86_64Lowerer, STATE};

/// Callee-saved x86-64 registers available for hot AArch64 guest GPR caching.
const HOT_CACHE_PHYS: [PhysReg; 5] = [
    PhysReg::Rbx,
    PhysReg::R12,
    PhysReg::R13,
    PhysReg::R14,
    PhysReg::R15,
];

/// Map a cacheable AArch64 guest GPR (`X0..X30` or `SP`) to its slot index
/// `0..=31` (`31 == SP`) and byte offset inside `Aarch64GuestRegs`.
#[inline]
pub(super) fn cacheable_arm_gpr(reg: ArmReg) -> Option<(u8, i32)> {
    match reg {
        ArmReg::X(n) if n < 31 => Some((n, A64_X0_OFFSET + i32::from(n) * 8)),
        ArmReg::Sp => Some((31, A64_SP_OFFSET)),
        _ => None,
    }
}

/// One pinned guest GPR slot -> host callee-saved register assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CachedArmGpr {
    /// Guest slot index (`0..=30` for `X0..X30`, `31` for `SP`).
    pub guest_slot: u8,
    /// Byte offset inside `Aarch64GuestRegs`.
    pub state_offset: i32,
    /// Assigned x86-64 callee-saved physical register.
    pub host_reg: PhysReg,
    /// Negative offset from `RBP` where the caller's host register is saved.
    pub save_rbp_offset: i32,
}

impl Aarch64X86_64Lowerer {
    /// Enable or disable hot guest GPR caching in `RBX`/`R12`–`R15`.
    pub fn set_hot_gpr_cache(&mut self, enable: bool) {
        self.hot_gpr_cache_enabled = enable;
    }

    /// Analyze `func` and assign up to 5 hottest guest GPRs (`X0..X30`, `SP`)
    /// to `RBX`, `R12`–`R15`. Must be called after `collect_virtuals(func)`.
    pub(super) fn plan_hot_gpr_cache(&mut self, func: &SmirFunction) {
        self.cached_gprs.clear();
        self.cached_gpr_map.clear();
        if !self.hot_gpr_cache_enabled || self.omit_frame {
            return;
        }

        let mut counts = [0u32; 32];
        let mut bump = |v: VReg| {
            if let VReg::Arch(ArchReg::Arm(reg)) = v
                && let Some((slot, _)) = cacheable_arm_gpr(reg)
            {
                counts[usize::from(slot)] = counts[usize::from(slot)].saturating_add(1);
            }
        };

        for block in &func.blocks {
            if self.native_exits.contains_key(&block.id)
                || self.fallback_blocks.contains_key(&block.id)
            {
                continue;
            }
            for op in &block.ops {
                for dst in op.kind.dests() {
                    bump(dst);
                }
                for src in op.kind.source_vregs() {
                    bump(src);
                }
            }
            match &block.terminator {
                Terminator::CondBranch { cond, .. }
                | Terminator::IndirectBranch { target: cond, .. }
                | Terminator::Switch { index: cond, .. } => bump(*cond),
                Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
                    for reg in target.regs() {
                        bump(reg);
                    }
                    for v in args {
                        bump(*v);
                    }
                }
                Terminator::Return { values } => {
                    for v in values {
                        bump(*v);
                    }
                }
                _ => {}
            }
        }

        // Only pin registers touched at least twice (paying 1 load + 1 store at
        // entry/exit is a net win whenever a register is referenced >= 2 times,
        // or inside any loop).
        let mut ranked: Vec<(u8, u32)> = counts
            .iter()
            .enumerate()
            .filter_map(|(slot, &c)| (c >= 2).then_some((slot as u8, c)))
            .collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(HOT_CACHE_PHYS.len());

        let base_save = -(self.frame_size as i32);
        for (i, (slot, _)) in ranked.into_iter().enumerate() {
            let state_offset = if slot == 31 {
                A64_SP_OFFSET
            } else {
                A64_X0_OFFSET + i32::from(slot) * 8
            };
            let entry = CachedArmGpr {
                guest_slot: slot,
                state_offset,
                host_reg: HOT_CACHE_PHYS[i],
                save_rbp_offset: base_save - 8 * (i as i32 + 1),
            };
            self.cached_gpr_map.insert(slot, entry.host_reg);
            self.cached_gprs.push(entry);
        }
    }

    /// Look up the pinned host register for `reg`, if cached.
    #[inline]
    pub(super) fn cached_host_reg(&self, reg: ArmReg) -> Option<PhysReg> {
        let (slot, _) = cacheable_arm_gpr(reg)?;
        self.cached_gpr_map.get(&slot).copied()
    }

    /// Total aligned stack frame bytes needed for virtual slots + saved
    /// callee-saved host registers.
    #[inline]
    pub(super) fn total_stack_frame_size(&self) -> usize {
        let raw = self.frame_size + self.cached_gprs.len() * 8;
        (raw + 15) & !15
    }

    /// Save callee-saved host registers into their `[RBP - ...]` save slots and
    /// load pinned guest GPR values from `[STATE + off]`.
    pub(super) fn emit_enter_cached_gprs(&mut self) {
        if self.cached_gprs.is_empty() {
            return;
        }
        let entries = self.cached_gprs.clone();
        let mut e = X86Emitter::new(&mut self.code);
        for entry in &entries {
            e.emit_mov_mr(
                PhysReg::Rbp,
                entry.save_rbp_offset,
                entry.host_reg,
                OpWidth::W64,
            );
        }
        for entry in &entries {
            e.emit_mov_rm(entry.host_reg, STATE, entry.state_offset, OpWidth::W64);
        }
    }

    /// Flush all pinned guest GPRs back to `[STATE + off]`.
    pub(super) fn emit_flush_cached_gprs(&mut self) {
        if self.cached_gprs.is_empty() {
            return;
        }
        let entries = self.cached_gprs.clone();
        let mut e = X86Emitter::new(&mut self.code);
        for entry in &entries {
            e.emit_mov_mr(STATE, entry.state_offset, entry.host_reg, OpWidth::W64);
        }
    }

    /// Reload all pinned guest GPRs from `[STATE + off]` after a helper that may
    /// have mutated `Aarch64GuestRegs::{x, sp}`.
    pub(super) fn emit_reload_cached_gprs(&mut self) {
        if self.cached_gprs.is_empty() {
            return;
        }
        let entries = self.cached_gprs.clone();
        let mut e = X86Emitter::new(&mut self.code);
        for entry in &entries {
            e.emit_mov_rm(entry.host_reg, STATE, entry.state_offset, OpWidth::W64);
        }
    }

    /// Flush pinned guest GPRs to `STATE` and restore the caller's callee-saved
    /// host registers before returning from the JIT region.
    pub(super) fn emit_exit_cached_gprs(&mut self) {
        if self.cached_gprs.is_empty() {
            return;
        }
        let entries = self.cached_gprs.clone();
        let mut e = X86Emitter::new(&mut self.code);
        for entry in &entries {
            e.emit_mov_mr(STATE, entry.state_offset, entry.host_reg, OpWidth::W64);
        }
        for entry in &entries {
            e.emit_mov_rm(
                entry.host_reg,
                PhysReg::Rbp,
                entry.save_rbp_offset,
                OpWidth::W64,
            );
        }
    }
}

pub(super) type CachedGprMap = HashMap<u8, PhysReg>;
