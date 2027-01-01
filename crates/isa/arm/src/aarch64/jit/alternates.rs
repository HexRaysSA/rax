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
//! Streaming mode ignores NEP. Native code then computes without it, on every host.
//!
//! Regions are compiled for the three bits that the CPU has, see
//! [`super::cache`], so an instruction that changes them leaves a region.
//!
//! FZ16 and AHP are two more such bits on an AArch64 host without FEAT_FP16. It does
//! not keep FZ16, and its lowerer computes with halves in single precision, for which
//! both have to be clear. The CPU executes these instructions while one is set.

use rax_model_arm::aarch64::alternate_controls::uses_alternate_controls;
use rax_model_arm::aarch64::scalar_float::upper_elements;
use rax_smir::ir::ops::{ArmRuntimeOp, OpKind, SmirOp};

use super::words::traps_floating_point;
use crate::aarch32::execute::fp_traps::ENABLES;
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::{
    FPCR_AH, FPCR_AHP, FPCR_ALTERNATE, FPCR_FZ16, FPCR_NEP, mask_fpcr,
};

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

/// Whether instructions of the host compute with half precision. Code for x86-64 hosts
/// is for one FPCR, which has the controls of halves as well.
fn host_computes_halves() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use rax_core::extensions::aarch64::{Extensions, host};
        host().contains(Extensions::FP16)
    }
    #[cfg(not(target_arch = "aarch64"))]
    true
}

/// Whether the replacement for `raw` on a host without FEAT_FP16 converts halves, or
/// may do so.
#[cfg(target_arch = "aarch64")]
fn computes_halves(raw: u32) -> bool {
    use rax_core::extensions::aarch64::{Extensions, needed_by};
    use rax_model_arm::common::fp_access::is_streaming_instruction;

    let has_vectors = super::words::is_scalable(raw) || is_streaming_instruction(raw);
    let halves = Extensions::FP16 | Extensions::FHM;
    !needed_by(raw).common(halves).is_empty() || has_vectors && uses_alternate_controls(raw)
}

impl AArch64Cpu {
    /// FZ16 and AHP if they are set and native code does not follow them.
    fn half_controls(&self) -> u32 {
        let set = self.fpcr & (FPCR_FZ16 | FPCR_AHP);
        if set == 0 || host_computes_halves() {
            0
        } else {
            set
        }
    }

    /// Whether only the CPU executes `raw` with the controls of halves that are set.
    pub(super) fn follows_half_controls(&self, raw: u32) -> bool {
        #[cfg(target_arch = "aarch64")]
        {
            self.half_controls() != 0 && computes_halves(raw)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = raw;
            false
        }
    }

    /// The bits of FPCR for which the code of a region is made.
    pub(super) fn compiled_fpcr(&self) -> u32 {
        // An AArch64 host computes with the FPCR of the guest, but some instructions
        // need other code for FIZ, AH and NEP. If native code does not have these, it
        // depends on the other controls too.
        if cfg!(target_arch = "x86_64") || self.hidden_controls() & FPCR_ALTERNATE != 0 {
            mask_fpcr(self.fpcr)
        } else {
            self.fpcr & FPCR_ALTERNATE | self.half_controls()
        }
    }

    /// Whether FPCR selects alternate handling of vector registers with FIZ, AH
    /// or NEP.
    pub(super) fn alternates_fp(&self) -> bool {
        self.fpcr & FPCR_ALTERNATE != 0
    }

    /// FIZ, AH and NEP as instructions of the host follow them.
    pub(super) fn native_alternates(&self) -> u32 {
        self.fpcr & FPCR_ALTERNATE & !self.hidden_controls()
    }

    /// The controls that are set and that the FPCR of native code does not have. The
    /// host does not keep them, or the mode of the guest ignores them.
    pub(super) fn hidden_controls(&self) -> u32 {
        let set = self.fpcr & FPCR_ALTERNATE;
        let alternates = if set == 0 || !host_follows_controls() {
            set
        } else {
            set & !self.effective_fpcr()
        };
        alternates | self.half_controls() & FPCR_FZ16
    }

    /// The FPCR that native code computes with.
    pub(super) fn native_fpcr(&self) -> u64 {
        u64::from(mask_fpcr(self.fpcr) & !self.hidden_controls())
    }

    /// The FPCR of the guest while native code has `native`, which has no trap enables.
    /// An instruction that sets them ends native code.
    pub(super) fn guest_fpcr(&self, native: u64) -> u32 {
        let enables = self.fpcr & ENABLES;
        mask_fpcr(native as u32) | self.hidden_controls() | enables
    }

    /// Whether only the CPU may execute `raw` because it moves controls that native code
    /// is made for: to FPCR, or from there if native code does not have them.
    pub(super) fn moves_alternate_controls(&self, raw: u32) -> bool {
        let changes = self.has_alternate_fp() || self.alternates_fp() || !host_computes_halves();
        changes && traps_floating_point(raw) || raw & !31 == MRS_FPCR && self.hidden_controls() != 0
    }

    /// Whether the result of `raw` may depend on the controls that are set.
    pub(super) fn follows_alternate_controls(&self, raw: u32) -> bool {
        self.effective_fpcr() & FPCR_ALTERNATE != 0 && uses_alternate_controls(raw)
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
            if host_follows_controls() {
                return None;
            }
            let kind = with_hidden_controls(raw, &operation.kind, self.effective_fpcr())?;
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
                host.raw == raw
                    || self.effective_fpcr() & FPCR_NEP == 0
                    || upper_elements(host.raw).is_none()
            }
            OpKind::ArmRuntime(ArmRuntimeOp::Sequence(_)) => true,
            _ => false,
        })
    }
}
