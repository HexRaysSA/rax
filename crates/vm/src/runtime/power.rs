//! Processor startup, shutdown and platform power state.
use super::*;

impl Vmm {
    pub(super) fn pc_powered_off(&self) -> bool {
        self.pc_devices.as_ref().is_some_and(|pc| pc.powered_off())
    }

    /// Apply PSCI starts and stops that the backend queued during the last turn.
    pub(super) fn apply_cpu_power_requests(&mut self) -> Result<()> {
        for request in self.vm.take_cpu_power_requests()? {
            match request {
                crate::vcpu::CpuPowerRequest::Start {
                    cpu_id,
                    entry,
                    context,
                    pstate,
                } => {
                    let index = cpu_id as usize;
                    let cpu = self.vcpus.get_mut(index).ok_or_else(|| {
                        Error::Emulator("CPU_ON target exceeds VMM topology".into())
                    })?;
                    cpu.start_coordinated_aarch64_cpu(&*self.vm, entry, context, pstate)?;
                    self.coordinator.online[index] = true;
                }
                crate::vcpu::CpuPowerRequest::Off { cpu_id } => {
                    let online = self
                        .coordinator
                        .online
                        .get_mut(cpu_id as usize)
                        .ok_or_else(|| {
                            Error::Emulator("CPU_OFF target exceeds VMM topology".into())
                        })?;
                    self.vm.complete_cpu_stop(cpu_id)?;
                    *online = false;
                }
            }
        }
        Ok(())
    }

    pub(super) fn initialize_x86_cpu(&mut self, index: usize) -> Result<()> {
        // INIT does not repeat BSP selection: the current writable flag decides
        // whether this CPU resumes boot execution or waits for a SIPI.
        let bootstrap = self.vcpus[index].is_bootstrap_processor()?;
        self.vcpus[index].deliver_init()?;
        self.local_apics[index]
            .lock()
            .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
            .reset_for_init();
        self.coordinator.online[index] = bootstrap;
        Ok(())
    }

    pub(super) fn start_x86_cpu(&mut self, index: usize, vector: u8) -> Result<()> {
        if self.coordinator.online[index] {
            // Running APs ignore duplicate SIPIs; do not restart their code.
            return Ok(());
        }
        let mut state = self.vcpus[index].get_state()?;
        let CpuState::X86_64(state) = &mut state else {
            return Err(Error::Emulator("SIPI target is not x86".into()));
        };
        state.regs.rip = 0;
        state.sregs.cs.selector = u16::from(vector) << 8;
        state.sregs.cs.base = u64::from(vector) << 12;
        self.vcpus[index].set_state(&CpuState::X86_64(state.clone()))?;
        self.vcpus[index].wake();
        self.coordinator.online[index] = true;
        Ok(())
    }
}
