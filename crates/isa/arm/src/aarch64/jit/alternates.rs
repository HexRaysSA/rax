//! Native code while FPCR sets FIZ, AH or NEP of FEAT_AFP.
//!
//! An AArch64 host with FEAT_AFP computes with the FPCR of the guest, so its own
//! instructions follow the controls. The sequences of [`super::sve_vectors`] are made
//! for the controls that are set. Without the extension the host neither keeps the
//! three bits nor follows them. It then executes the ordinary code for operands
//! that the controls do not matter for, and the CPU executes the instruction for
//! others, see `super::sve_vectors::hidden_controls`. On an x86-64 host the lowerer
//! has inline code for such instructions, which leaves special operands to the CPU
//! as well.
//!
//! Regions are compiled for the three bits that the CPU has, see
//! [`super::cache`], so an instruction that changes them leaves a region.

use rax_model_arm::aarch64::alternate_controls::uses_alternate_controls;
use rax_model_arm::aarch64::scalar_float::upper_elements;
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind, SmirOp};

use super::words::traps_floating_point;
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::{FPCR_AH, FPCR_ALTERNATE, FPCR_NEP, mask_fpcr};

/// `MRS Xt, FPCR` without the register.
const MRS_FPCR: u32 = 0xd53b_4400;

/// Whether instructions of the host follow the FPCR of the guest.
fn host_follows_controls() -> bool {
    #[cfg(target_arch = "aarch64")]
    let follows = rax_smir::lower::aarch64::host_has_afp();
    // Compiled code is for one FPCR.
    #[cfg(not(target_arch = "aarch64"))]
    let follows = true;
    follows
}

impl AArch64Cpu {
    /// Whether FPCR selects alternate handling of vector registers with FIZ, AH
    /// or NEP.
    pub(super) fn alternates_fp(&self) -> bool {
        self.fpcr & FPCR_ALTERNATE != 0
    }

    /// FIZ, AH and NEP as instructions of the host follow them.
    pub(super) fn native_alternates(&self) -> u32 {
        self.fpcr & FPCR_ALTERNATE & !self.hidden_controls()
    }

    /// The controls that are set and that the host does not keep.
    pub(super) fn hidden_controls(&self) -> u32 {
        if self.alternates_fp() && !host_follows_controls() {
            self.fpcr & FPCR_ALTERNATE
        } else {
            0
        }
    }

    /// The FPCR that native code computes with.
    pub(super) fn native_fpcr(&self) -> u64 {
        u64::from(mask_fpcr(self.fpcr) & !self.hidden_controls())
    }

    /// The FPCR of the guest while native code has `native`.
    pub(super) fn guest_fpcr(&self, native: u64) -> u32 {
        mask_fpcr(native as u32) | self.hidden_controls()
    }

    /// Whether only the CPU may execute `raw` because it moves FIZ, AH and NEP: to
    /// FPCR, or from there if the host does not keep them.
    pub(super) fn moves_alternate_controls(&self, raw: u32) -> bool {
        let changes = self.has_alternate_fp() || self.alternates_fp();
        changes && traps_floating_point(raw) || raw & !31 == MRS_FPCR && self.hidden_controls() != 0
    }

    /// Whether the result of `raw` may depend on the controls that are set.
    pub(super) fn follows_alternate_controls(&self, raw: u32) -> bool {
        self.alternates_fp() && uses_alternate_controls(raw)
    }

    /// The operation for the guest instruction `raw` if the host gives a longer
    /// estimate than the guest expects for `word`, which is `raw` or has the same
    /// effect.
    pub(super) fn short_estimate(&self, raw: u32, word: u32) -> Option<OpKind> {
        #[cfg(target_arch = "aarch64")]
        {
            use super::sve_vectors::estimates::{is_longer_estimate, short_estimate};

            let is_longer = self.native_alternates() & FPCR_AH != 0 && is_longer_estimate(word);
            is_longer.then(|| short_estimate(raw, word))?
        }
        // The lowerer computes 8 bits.
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (raw, word, FPCR_AH);
            None
        }
    }

    /// Operations that follow the controls as `raw` does, made from its ordinary
    /// ones, if the host does not have the controls.
    pub(super) fn with_hidden_controls(&self, raw: u32, ordinary: &[SmirOp]) -> Option<SmirOp> {
        #[cfg(target_arch = "aarch64")]
        {
            use super::sve_vectors::hidden_controls::with_hidden_controls;

            let [operation] = ordinary else {
                return None;
            };
            if self.hidden_controls() == 0 {
                return None;
            }
            let kind = with_hidden_controls(raw, &operation.kind, self.fpcr)?;
            Some(SmirOp::new(operation.id, operation.guest_pc, kind))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (raw, ordinary);
            None
        }
    }

    /// Whether `operations`, the native code for `raw`, follow the controls as the
    /// instruction does.
    pub(super) fn has_exact_alternates(&self, raw: u32, operations: &[SmirOp]) -> bool {
        operations.iter().all(|operation| match &operation.kind {
            OpKind::ArmRuntime(ArmRuntimeOp::Execute { .. }) => true,
            _ if !host_follows_controls() => false,
            // An SVE instruction has the results of all elements.
            OpKind::ArmHost(host) => {
                host.raw == raw || self.fpcr & FPCR_NEP == 0 || upper_elements(host.raw).is_none()
            }
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(_)) => true,
            _ => false,
        })
    }
}
