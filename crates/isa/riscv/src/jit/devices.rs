//! Accesses of devices during native execution.
//!
//! A device acts on the instruction that accesses it: it reads the time, raises
//! interrupts and has work for the embedder. The memory therefore refuses such
//! an access at first. The callback of a load or a store then knows the
//! retirement of the instruction, performs the access itself, and native code
//! goes on behind it. Native code leaves before every other instruction that
//! accesses a device, for example one with several accesses. The region has kept
//! that instruction in its decoded form, and the runtime executes it with the
//! same rules before native code goes on.
//!
//! The embedder does neither unless the memory asks for it.

use rax_core::sync::kick::kick_bits;
use rax_model_riscv::{Insn, RiscVExit};

use super::context::JitContext;
use super::region::Region;
use super::runtime::{NativeOutcome, Policy, TimeSource};
use crate::cpu::RiscVCpu;
use crate::memory::{DeviceEffect, DeviceMoment, MemResult, Memory};

/// The load or store that calls the runtime.
#[derive(Clone, Copy)]
pub(super) struct Accessor {
    /// `retired_count` at the start of its block.
    pub block_retired: u64,
    pub pc: u64,
}

/// The end of an instruction that [`RiscVCpu::step_left`] executed.
pub(super) struct LeftStep {
    pub outcome: NativeOutcome,
    /// The hart or the embedder has something else to do before the next
    /// instruction. This includes the first one of a trap handler: an instruction
    /// with several accesses can fault after one that a device acts on.
    pub ends_slice: bool,
}

impl TimeSource {
    /// [`DeviceMoment::unpublished`] of the instruction after `instret` others.
    fn unpublished(self, instret: u64) -> Option<u64> {
        match self {
            Self::Memory { slice_start } => Some(instret.wrapping_sub(slice_start)),
            Self::Hart => Some(0),
            Self::Embedder => None,
        }
    }
}

impl JitContext {
    /// Perform `access`, the only one of the instruction of `accessor`, if the
    /// memory has refused it because of its device. Returns whether it was
    /// performed without a fault.
    pub fn access_device(
        &mut self,
        accessor: Option<Accessor>,
        access: impl FnOnce(&mut dyn Memory) -> MemResult<()>,
    ) -> bool {
        let Some(accessor) = accessor else {
            // The helper of the instruction finds the refusal.
            return false;
        };
        if !self.cpu().mem.take_deferred_access() {
            return false;
        }
        let moment = self.moment(accessor);
        let is_admitted = moment.is_some_and(|moment| self.cpu().mem.begin_device_access(&moment));
        if !is_admitted {
            self.replay = true;
            return false;
        }
        let memory = &mut self.cpu().mem;
        let performed = access(memory.as_mut()).is_ok();
        let effect = memory.end_device_access();
        let hart = self.cpu();
        let must_return = hart.take_device_effect(&effect);
        // A device can change the code of the region as well.
        let is_stale = hart.mem.code_epoch() != hart.jit.code_epoch;
        self.ends_slice = performed && (must_return || is_stale);
        performed
    }

    /// When the instruction of `accessor` executes. `None` if it can access
    /// memory several times, or if its accesses are going to be undone.
    fn moment(&mut self, accessor: Accessor) -> Option<DeviceMoment> {
        if self.undo.is_some() {
            return None;
        }
        // SAFETY: `state` points to the register file of this burst. Native code
        // stores only tokens of regions in the cache there, which keeps them
        // until native code has returned.
        let region = unsafe { &*((*self.state).region_token as usize as *const Region) };
        let position = region.code.position(accessor.pc)?;
        if !position.is_single {
            return None;
        }
        let started = accessor.block_retired + u64::from(position.preceding);
        let instret = self.instret(started);
        Some(DeviceMoment {
            pc: accessor.pc,
            instret,
            unpublished: self.time.unpublished(instret),
        })
    }

    /// Return to the embedder soon after a load that calls for it. Its value has
    /// to reach the register first. Loads only take interrupt requests back, so
    /// this does not delay an interrupt that they cause.
    ///
    /// The request ends chains of regions and keeps the hart out of trap handlers,
    /// and without a budget no other block of this region begins.
    pub fn leave_after_load(&mut self) {
        if std::mem::take(&mut self.ends_slice) {
            self.cpu().kick.raise(kick_bits::IRQ);
            // SAFETY: `state` points to the register file of this burst. Nothing
            // else has a reference to it during a callback.
            unsafe { (*self.state).retirement_budget = 0 };
        }
    }
}

impl RiscVCpu {
    /// Account for the devices that an instruction accessed. Returns whether the
    /// hart has to do something else before the next instruction.
    fn take_device_effect(&mut self, effect: &DeviceEffect) -> bool {
        self.set_interrupt_pending(effect.asserted, true);
        self.set_interrupt_pending(effect.deasserted, false);
        // A device can write to memory.
        if self.mem.take_store_revocation() {
            self.jit.tlbs.flush_writes();
        }
        effect.ends_slice || self.deliverable_interrupt().is_some()
    }

    /// Execute `insn`, the instruction at the PC before which native code left.
    /// Its accesses can reach a device or change compiled code. `None` leaves it
    /// to the embedder.
    pub(super) fn step_left(&mut self, insn: &Insn, policy: &Policy) -> Option<LeftStep> {
        let pc = self.pc;
        let moment = DeviceMoment {
            pc,
            instret: self.instret,
            unpublished: policy.time.unpublished(self.instret),
        };
        if !self.mem.begin_device_access(&moment) {
            return None;
        }
        let exit = self.perform(insn, policy.deliver);
        let effect = self.mem.end_device_access();
        let ends_slice = self.take_device_effect(&effect);
        let outcome = match exit {
            RiscVExit::Continue if ends_slice => NativeOutcome::Device(pc),
            RiscVExit::Continue => NativeOutcome::Boundary,
            exit => NativeOutcome::Exit(exit),
        };
        Some(LeftStep {
            outcome,
            ends_slice,
        })
    }
}
