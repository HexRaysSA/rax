//! Native firmware calls and owner-thread CPU entry publication.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use tracing::{debug, info};

use crate::hvf::aarch64::native::bindings::{
    HV_REG_X0, HV_REG_X1, HV_REG_X2, HV_REG_X3, HV_SYS_REG_SCTLR_EL1, hv_vcpu_set_vtimer_mask,
};
use crate::hvf::aarch64::native::{HvfArm64Core, NativeVmLifetime, checkpoint};
use crate::hvf::aarch64::power::{ENTRY_PSTATE, Power, State};
use rax_contracts::{CpuPowerRequest, VcpuExit};
use rax_core::{Error, Result};
use rax_state::snapshot::{Aarch64CpuState, CpuState};

impl NativeVmLifetime {
    fn power(&self) -> Result<std::sync::MutexGuard<'_, Option<Power>>> {
        self.power
            .lock()
            .map_err(|_| Error::Emulator("native power lock poisoned".into()))
    }
    pub(in crate::hvf::aarch64::native) fn firmware_shutdown(&self) -> Result<bool> {
        Ok(self.power()?.as_ref().map_or_else(
            || self.standalone_shutdown.load(Ordering::Acquire),
            |power| power.shutdown,
        ))
    }

    pub(super) fn validate_legacy_power_capture(&self) -> Result<()> {
        let power = self.power()?;
        let reason = match power.as_ref() {
            Some(power) if power.shutdown => "SYSTEM_OFF",
            Some(power) if !power.pending.is_empty() => "pending PSCI request",
            Some(power) if power.states.first() != Some(&State::On) => "parked bootstrap CPU",
            None if self.standalone_shutdown.load(Ordering::Acquire) => "SYSTEM_OFF",
            _ => return Ok(()),
        };
        Err(Error::InvalidConfig(format!(
            "ARM64 HVF {reason} requires a complete checkpoint"
        )))
    }

    pub(in crate::hvf::aarch64::native) fn power_requests(&self) -> Result<Vec<CpuPowerRequest>> {
        Ok(self
            .power()?
            .as_ref()
            .filter(|power| !power.shutdown)
            .map_or_else(Vec::new, |power| {
                power.pending.iter().map(|p| p.request.clone()).collect()
            }))
    }
    pub(in crate::hvf::aarch64::native) fn complete_power(
        &self,
        id: u32,
        start: bool,
    ) -> Result<()> {
        self.power()?
            .as_mut()
            .ok_or_else(|| Error::InvalidConfig("native CPU topology is not configured".into()))?
            .complete(id, start)
    }
}

impl HvfArm64Core {
    /// Handle a PSCI call (SMCCC) made via HVC/SMC. Returns Some(exit) when
    /// the call terminates the VM, None to continue with x0 set to the result.
    pub(super) fn handle_psci(&mut self) -> Result<Option<VcpuExit>> {
        const PSCI_VERSION: u32 = 0x8400_0000;
        const CPU_SUSPEND_32: u32 = 0x8400_0001;
        const CPU_OFF: u32 = 0x8400_0002;
        const CPU_ON_32: u32 = 0x8400_0003;
        const CPU_ON_64: u32 = 0xC400_0003;
        const MIGRATE_INFO_TYPE: u32 = 0x8400_0006;
        const SYSTEM_OFF: u32 = 0x8400_0008;
        const SYSTEM_RESET: u32 = 0x8400_0009;
        const PSCI_FEATURES: u32 = 0x8400_000A;

        const SUCCESS: u64 = 0;
        const NOT_SUPPORTED: u64 = -1i64 as u64;

        let func = self.read_gpr(HV_REG_X0)? as u32;
        let result = match func {
            PSCI_VERSION => 0x0001_0001, // PSCI 1.1
            MIGRATE_INFO_TYPE => 2,      // no trusted OS
            SYSTEM_OFF => {
                info!("PSCI SYSTEM_OFF: guest requested power-off");
                self.psci_system_shutdown()?;
                self.shutdown = true;
                return Ok(Some(VcpuExit::Shutdown));
            }
            SYSTEM_RESET => {
                info!("PSCI SYSTEM_RESET: guest requested reset; shutting down");
                self.psci_system_shutdown()?;
                self.shutdown = true;
                return Ok(Some(VcpuExit::Shutdown));
            }
            PSCI_FEATURES => {
                let queried = self.read_gpr(HV_REG_X1)? as u32;
                match queried {
                    PSCI_VERSION | SYSTEM_OFF | SYSTEM_RESET | PSCI_FEATURES
                    | MIGRATE_INFO_TYPE | CPU_ON_32 | CPU_ON_64 | CPU_OFF | 0x8400_0004
                    | 0xc400_0004 => SUCCESS,
                    _ => NOT_SUPPORTED,
                }
            }
            CPU_ON_32 | CPU_ON_64 => self.psci_cpu_on(func == CPU_ON_64)?,
            0x8400_0004 | 0xc400_0004 => self.psci_affinity_info(func == 0xc400_0004)?,
            CPU_OFF => {
                if self.psci_cpu_off()? {
                    return Ok(Some(VcpuExit::Hlt));
                }
                NOT_SUPPORTED
            }
            CPU_SUSPEND_32 => NOT_SUPPORTED,
            _ => {
                debug!(func = format!("{func:#x}"), "unhandled SMCCC/PSCI call");
                NOT_SUPPORTED
            }
        };
        self.write_gpr(HV_REG_X0, result)?;
        Ok(None)
    }

    pub(in crate::hvf::aarch64::native) fn native_shutdown(&self) -> Result<bool> {
        // Configured VMMs have one VM-wide terminal state. A stale local latch
        // from before an explicit restart must not shut the VM down again.
        self._vm.firmware_shutdown()
    }
    pub(super) fn power_entry_exit(&self) -> Result<Option<VcpuExit>> {
        let power = self._vm.power()?;
        // A peer may power off an unconfigured VM during a posted slice.
        // Recheck its terminal state on every SDK reentry.
        Ok(match power.as_ref() {
            Some(power) if power.shutdown => Some(VcpuExit::Shutdown),
            Some(power) if power.states.get(self.id as usize) != Some(&State::On) => {
                Some(VcpuExit::Hlt)
            }
            None if self._vm.standalone_shutdown.load(Ordering::Acquire) => {
                Some(VcpuExit::Shutdown)
            }
            _ => None,
        })
    }
    pub(in crate::hvf::aarch64::native) fn clear_system_shutdown(&self) -> Result<()> {
        if let Some(power) = self._vm.power()?.as_mut() {
            power.shutdown = false;
        } else {
            self._vm.standalone_shutdown.store(false, Ordering::Release);
        }
        Ok(())
    }
    pub(super) fn psci_cpu_on(&self, call64: bool) -> Result<u64> {
        let argument = |reg| {
            self.read_gpr(reg)
                .map(|v| if call64 { v } else { u64::from(v as u32) })
        };
        let target = argument(HV_REG_X1)?;
        let entry = argument(HV_REG_X2)?;
        let context = argument(HV_REG_X3)?;
        let big_endian = self.read_sys_reg(HV_SYS_REG_SCTLR_EL1)? & (1 << 25) != 0;
        let mapping = self
            ._vm
            .mapping
            .lock()
            .map_err(|_| Error::Emulator("native RAM mapping lock poisoned".into()))?;
        let Some(mapping) = mapping.as_ref() else {
            return Ok(-9i64 as u64);
        };
        Ok(self._vm.power()?.as_mut().map_or(-1i64 as u64, |power| {
            power.cpu_on(
                target,
                entry,
                context,
                big_endian,
                mapping.ram_base,
                mapping.ram_size,
            )
        }))
    }
    pub(super) fn psci_affinity_info(&self, call64: bool) -> Result<u64> {
        let target = self.read_gpr(HV_REG_X1)?;
        // DEN0022D 5.1.5: lowest_affinity_level is uint32 for both FIDs.
        let level = u64::from(self.read_gpr(HV_REG_X2)? as u32);
        let target = if call64 {
            target
        } else {
            u64::from(target as u32)
        };
        Ok(self
            ._vm
            .power()?
            .as_ref()
            .map_or(-1i64 as u64, |power| power.affinity_info(target, level)))
    }
    pub(super) fn psci_cpu_off(&self) -> Result<bool> {
        let mut power = self._vm.power()?;
        let Some(power) = power.as_mut() else {
            return Ok(false);
        };
        power.cpu_off(self.id)?;
        Ok(true)
    }
    pub(super) fn psci_system_shutdown(&self) -> Result<()> {
        if let Some(power) = self._vm.power()?.as_mut() {
            power.shutdown = true;
        } else {
            self._vm.standalone_shutdown.store(true, Ordering::Release);
        }
        Ok(())
    }
    pub(super) fn start_cpu(
        &mut self,
        entry: u64,
        context: u64,
        pstate: u64,
        acknowledge: bool,
    ) -> Result<()> {
        // Keep shutdown serialized with installation and acknowledgement.
        let lifetime = Arc::clone(&self._vm);
        let mut guard = lifetime.power()?;
        let power = guard
            .as_mut()
            .ok_or_else(|| Error::InvalidConfig("native CPU topology is not configured".into()))?;
        let id = self.id;
        let big_endian = power.start_endianness(id, entry, context, pstate)?;
        if pstate != ENTRY_PSTATE {
            return Err(Error::InvalidConfig(
                "native CPU_ON requires EL1h with DAIF masked".into(),
            ));
        }
        let mut install = || self.install_psci_entry(entry, context, pstate, big_endian);
        if acknowledge {
            power.complete_with(id, true, install)
        } else {
            install()
        }
    }

    fn install_psci_entry(
        &mut self,
        entry: u64,
        context: u64,
        pstate: u64,
        big_endian: bool,
    ) -> Result<()> {
        // DEN0022D 6.4.3: preserve the SDK platform's initial SCTLR RES bits,
        // clear I/C/M, and copy the caller's EL1 data endianness.
        let mut state = Aarch64CpuState::default();
        state.regs.pc = entry;
        state.regs.pstate = pstate;
        state.regs.x[0] = context;
        state.sregs.sctlr_el1 = (self.startup_sctlr & !((1 << 25) | (1 << 12) | (1 << 2) | 1))
            | (u64::from(big_endian) << 25);
        // No power acknowledgement occurs until every fallible owner operation
        // succeeds. Retrying the retained request reinitializes the whole entry.
        checkpoint::api::prepare_cpu_start(
            self.vcpu,
            self.ever_entered,
            self.read_sys_reg(0xc021)? >> 24 & 15 != 0,
        )?;
        self.restore_native_state(&CpuState::Aarch64(state))?;
        self.restore_vtimer_offset(0)?;
        // SAFETY: same owner-thread and live-handle invariant as above.
        checkpoint::api::check(
            unsafe { hv_vcpu_set_vtimer_mask(self.vcpu, false) },
            "CPU_ON virtual timer mask",
        )?;
        self.pending_mmio_read = None;
        self.pending_mmio_write = None;
        self.pending_io_reply = None;
        self.io_completion_error = None;
        self.shutdown = false;
        Ok(())
    }
}
