//! Select the VM clock before any device or vCPU retains its timing identity.
use super::{ConstructionMode, Vmm};
use crate::config::VmConfig;
use rax_core::error::{Error, Result};
use rax_core::timing::ClockMode;

impl Vmm {
    /// Build a fresh machine using an explicitly selected clock.
    ///
    /// Retired mode is supported by the software backend: each validated
    /// instruction (Hexagon packet) advances one 3 GHz clock unit. Host delay,
    /// diagnostic ticks and zero-retirement waits do not advance that clock.
    /// PC CMOS and S5L PMU calendars retain this selected clock. Independent
    /// board clocks and entropy sources still require their own wiring for
    /// whole-machine determinism.
    /// This is not a physical cycle model or an external-event replay mode.
    /// `RetiredWithIdle` additionally advances software AArch64 and RV64 VM
    /// clocks to timer deadlines while every online processor is waiting for
    /// interrupt.
    /// Native backends reject retirement clock modes before constructing resources.
    pub fn new_with_clock(config: VmConfig, mode: ClockMode) -> Result<Self> {
        Self::build_with_contexts(config, ConstructionMode::Boot, None, mode)
    }

    /// Build an empty machine for restoration with an explicit clock.
    ///
    /// The clock mode must match an incoming bundle. Prefer
    /// [`new_resume_bundle`](Self::new_resume_bundle) for complete files: it
    /// selects the saved mode before constructing devices and vCPUs. Legacy
    /// base-only snapshots contain no complete clock phase/retirement record.
    pub fn new_resume_with_clock(config: VmConfig, mode: ClockMode) -> Result<Self> {
        Self::build_with_contexts(config, ConstructionMode::RestoreTarget, None, mode)
    }
}

impl Vmm {
    pub(super) fn resume_intel_checkpoint_clock(&mut self) -> Result<()> {
        #[cfg(all(
            feature = "guest-x86_64",
            feature = "hvf",
            target_os = "macos",
            target_arch = "x86_64"
        ))]
        if let Some(saved_nanos) = self.intel_resume_clock {
            let vm = self
                .vm
                .as_any()
                .downcast_ref::<rax_backend::hvf::x86_64::HvfVm>()
                .ok_or_else(|| Error::Emulator("missing Intel HVF clock owner".into()))?;
            vm.resume_managed_checkpoint_clock(&self.timing_context, saved_nanos)?;
            self.intel_resume_clock = None;
        }
        Ok(())
    }

    pub(super) fn validate_base_snapshot_clock(&self) -> Result<()> {
        if self.timing_context.mode().uses_retirement() {
            return Err(Error::InvalidConfig(
                "retired VM clock requires a complete snapshot bundle".into(),
            ));
        }
        Ok(())
    }
}
