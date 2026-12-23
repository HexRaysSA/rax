//! ARM64 native entry with one call-local deadline and explicit host yields.
use super::slice;
use crate::hvf::aarch64::native::HvfArm64Core;
use crate::hvf::aarch64::native::bindings::{
    EC_DATA_ABORT_CURR, EC_DATA_ABORT_LOWER, EC_HVC64, EC_INST_ABORT_CURR, EC_INST_ABORT_LOWER,
    EC_MSR_MRS, EC_SMC64, EC_SVC64, EC_WFI_WFE, HV_GIC_INT_EL1_VIRTUAL_TIMER,
    HV_GIC_REDISTRIBUTOR_REG_GICR_ISPENDR0, HV_REG_PC, HV_SUCCESS, hv_error_string,
    hv_exit_reason_t, hv_gic_set_redistributor_reg, hv_vcpu_run, hv_vcpus_exit,
};
use crate::hvf::common::deadline::mach as host_clock;
use rax_contracts::VcpuExit;
use rax_core::{Error, Result};
use std::sync::atomic::Ordering;
use std::time::Duration;

impl HvfArm64Core {
    pub(in crate::hvf::aarch64::native) fn spawn_kick_thread(
        &self,
    ) -> std::io::Result<std::thread::JoinHandle<()>> {
        #[cfg(any(test, feature = "test-instrumentation"))]
        if self
            ._vm
            .test_kick_spawn_failure
            .swap(false, Ordering::AcqRel)
        {
            return Err(std::io::Error::other("injected native kick spawn failure"));
        }
        // SDK WFI/timer handling can otherwise park the VMM loop indefinitely.
        let stop = self.kick_stop.clone();
        let cancellation = self._vm.cancellation.clone();
        let vcpu = self.vcpu;
        std::thread::Builder::new()
            .name(format!("rax-hvf-arm64-kick-{}", self.id))
            .spawn(move || {
                let mut handle = vcpu;
                while !stop.load(Ordering::Relaxed) {
                    std::thread::sleep(slice::KICK_PERIOD);
                    // SAFETY: the SDK accepts exit requests from another thread.
                    // The one-element handle list is local and initialized. Core
                    // joins this thread before destroying the handle or VM/backing.
                    let result = unsafe { hv_vcpus_exit(&mut handle, 1) };
                    cancellation.record(result);
                }
            })
    }

    pub(super) fn resume_device_io(&mut self) -> Result<Option<VcpuExit>> {
        if let Some(error) = self.io_completion_error.take() {
            return Err(error);
        }
        if self.pending_io_reply.is_some() {
            self.finish_pending_read()?;
        }
        if self
            .pending_mmio_write
            .as_ref()
            .is_some_and(|pending| !pending.awaits_dispatch())
        {
            // The device write already succeeded. Retry only its absolute PC;
            // returning output here would dispatch the device a second time.
            self.complete_io_out()?;
        }
        if let Some(pending) = &self.pending_mmio_write {
            return Ok(Some(VcpuExit::MmioWrite {
                addr: pending.address,
                data: pending.data.clone(),
            }));
        }
        if let Some(pending) = self.pending_mmio_read {
            return Ok(Some(VcpuExit::MmioRead {
                addr: pending.addr,
                size: pending.size,
            }));
        }
        Ok(None)
    }

    pub(super) fn run_host_slice(&mut self, limit: Duration) -> Result<Option<VcpuExit>> {
        slice::validate_interval(limit).map_err(|error| Error::InvalidConfig(error.into()))?;
        let deadline = host_clock::after(limit)?;
        if let Some(exit) = self.power_entry_exit()? {
            return Ok(Some(exit));
        }
        if let Some(exit) = self.resume_device_io()? {
            return Ok(Some(exit));
        }
        loop {
            self._vm.ensure_live()?;
            if let Some(exit) = self.power_entry_exit()? {
                return Ok(Some(exit));
            }
            if host_clock::now() >= deadline {
                return Ok(None);
            }
            self.prepare_vtimer_entry()?;
            self._vm.entered.store(true, Ordering::Release);
            self.ever_entered = true;
            // SAFETY: the permanent creating owner holds this live SDK CPU.
            // The enclosing owner operation retains VM/RAM and stopped
            // exclusion. The kick thread uses only the retained scalar ID.
            let ret = unsafe { hv_vcpu_run(self.vcpu) };
            if ret != HV_SUCCESS {
                return Err(Error::Emulator(format!(
                    "hv_vcpu_run failed: {}",
                    hv_error_string(ret)
                )));
            }

            // SAFETY: successful creation supplied this SDK-owned exit slot.
            // The creating owner reads it only after successful synchronous run;
            // the slot remains live until this core destroys its CPU.
            let exit_info = unsafe { &*self.exit }.clone();

            match exit_info.reason {
                hv_exit_reason_t::HV_EXIT_REASON_CANCELED => {
                    // A kick can be latched while this CPU is idle. Yielding
                    // immediately could consume every selected turn without
                    // entering the guest. Consume it within the same deadline;
                    // the loop's clock check still bounds the host turn.
                    continue;
                }

                hv_exit_reason_t::HV_EXIT_REASON_EXCEPTION => {
                    let exc = exit_info.exception;
                    let ec = exc.exception_class();

                    match ec {
                        EC_WFI_WFE => {
                            // WFI/WFE is a hint; retire it and yield to the
                            // VMM loop so console/devices get serviced. The
                            // next hv_vcpu_run delivers any due vtimer exit.
                            self.advance_pc(exc.instruction_length() as u64)?;
                            std::thread::sleep(std::time::Duration::from_micros(100));
                            return Ok(Some(VcpuExit::Hlt));
                        }

                        EC_DATA_ABORT_LOWER | EC_DATA_ABORT_CURR => {
                            // Data abort on unmapped memory: MMIO access
                            return self.handle_data_abort(&exit_info).map(Some);
                        }

                        EC_INST_ABORT_LOWER | EC_INST_ABORT_CURR => {
                            let addr = exc.physical_address;
                            return Ok(Some(VcpuExit::Unknown(format!(
                                "Instruction abort at {:#x}",
                                addr
                            ))));
                        }

                        EC_HVC64 | EC_SMC64 => {
                            // SMCCC uses immediate zero for both conduits.
                            let immediate = exc.iss() as u16;
                            if immediate != 0 {
                                return Ok(Some(VcpuExit::Unknown(format!(
                                    "unsupported firmware call immediate {immediate:#x}"
                                ))));
                            }
                            // HVC already reports its preferred return address.
                            // The trapped SMC still points at the instruction.
                            if ec == EC_SMC64 {
                                self.advance_pc(4)?;
                            }
                            if let Some(exit) = self.handle_psci()? {
                                return Ok(Some(exit));
                            }
                        }

                        EC_MSR_MRS => {
                            self.handle_sysreg_trap(&exc)?;
                        }

                        EC_SVC64 => {
                            // Supervisor call - let the guest handle it
                            return Ok(Some(VcpuExit::Exception(ec as u8)));
                        }

                        _ => {
                            let pc = self.read_gpr(HV_REG_PC).unwrap_or(0);
                            return Ok(Some(VcpuExit::Unknown(format!(
                                "Exception class {:#x} at PC {:#x}, syndrome {:#x}",
                                ec, pc, exc.syndrome
                            ))));
                        }
                    }
                }

                hv_exit_reason_t::HV_EXIT_REASON_VTIMER_ACTIVATED => {
                    // Virtual timer fired: make PPI 27 pending in the guest's
                    // redistributor. HVF masks the vtimer until the guest
                    // deactivates the interrupt, then unmasks it.
                    // SAFETY: this owner holds the live CPU and its VM's
                    // in-kernel GIC; PPI 27 is within the redistributor bank.
                    // The call accepts only retained scalar values.
                    let ret = unsafe {
                        hv_gic_set_redistributor_reg(
                            self.vcpu,
                            HV_GIC_REDISTRIBUTOR_REG_GICR_ISPENDR0,
                            1u64 << HV_GIC_INT_EL1_VIRTUAL_TIMER,
                        )
                    };
                    if ret != HV_SUCCESS {
                        return Err(Error::Emulator(format!(
                            "failed to pend vtimer PPI: {}",
                            hv_error_string(ret)
                        )));
                    }
                }

                hv_exit_reason_t::HV_EXIT_REASON_UNKNOWN => {
                    let pc = self.read_gpr(HV_REG_PC).unwrap_or(0);
                    return Ok(Some(VcpuExit::Unknown(format!(
                        "Unknown exit at PC {:#x}",
                        pc
                    ))));
                }
            }
        }
    }
}
