//! Processor startup, shutdown and platform power state.
use super::*;
use rax_core::attempt::Change;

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
                    self.change_cpu(index, Change::Started);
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
                    self.change_cpu(cpu_id as usize, Change::Stopped);
                }
            }
        }
        Ok(())
    }

    pub(super) fn initialize_x86_cpu(&mut self, index: usize) -> Result<()> {
        // INIT does not repeat BSP selection: the current writable flag decides
        // whether this CPU resumes boot execution or waits for a SIPI.
        let bootstrap = self.vcpus[index].is_bootstrap_processor()?;
        tracing::debug!(cpu_id = index, bootstrap, "delivering INIT to x86 vCPU");
        self.vcpus[index].deliver_init()?;
        self.local_apics[index]
            .lock()
            .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
            .reset_for_init();
        let was_online = std::mem::replace(&mut self.coordinator.online[index], bootstrap);
        if bootstrap {
            self.change_cpu(index, Change::Reset);
        } else if was_online {
            self.change_cpu(index, Change::Stopped);
        }
        Ok(())
    }

    pub(super) fn start_x86_cpu(&mut self, index: usize, vector: u8) -> Result<()> {
        if self.coordinator.online[index] {
            // Running APs ignore duplicate SIPIs; do not restart their code.
            return Ok(());
        }
        tracing::debug!(
            cpu_id = index,
            vector = format_args!("{vector:#x}"),
            "starting x86 AP via SIPI"
        );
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
        self.change_cpu(index, Change::Started);
        Ok(())
    }

    /// Flush host-visible storage buffers and debugcon output before exiting.
    pub(super) fn flush_pc_outputs(&self) {
        self.io_pool.flush();
        if let Some(ref pc) = self.pc_devices {
            pc.flush_outputs();
        }
    }

    /// Service a latched PC platform reset (`0xCF9`, `0x92`, `i8042` `0xFE`, or
    /// triple fault in firmware mode). Returns `Ok(true)` when `--no-reboot`
    /// converts an OS reboot (`CMOS[0x0F] == 0`) into a clean VM shutdown.
    pub(super) fn handle_pc_reset(&mut self) -> Result<bool> {
        let Some(pc) = self.pc_devices.clone() else {
            return Ok(false);
        };
        let Some(hard) = pc.take_pending_reset() else {
            return Ok(false);
        };
        let cmos_0f = pc
            .rtc
            .lock()
            .map_err(|_| Error::Emulator("RTC lock poisoned".into()))?
            .read_cmos_byte(0x0F);

        // QEMU `-no-reboot` terminates cleanly on OS reboots (CMOS[0x0F] == 0),
        // while allowing BIOS internal CPU-reset resumes (CMOS[0x0F] != 0).
        if cmos_0f == 0 && self.no_reboot {
            pc.set_powered_off(true);
            return Ok(true);
        }

        let do_hard = hard && cmos_0f == 0;
        if do_hard {
            if let Some(ref fw) = pc.firmware {
                fw.reset_pam();
            }
            if let Some(ref pci) = self.pci_devices {
                if let Ok(mut bridge) = pci.bridge().lock() {
                    bridge.reset_for_hard_reset();
                }
            }
            if let Ok(mut pic) = self.pic.lock() {
                *pic = rax_devices::interrupt::pic::DualPic::new();
            }
            if let Ok(mut ioapic) = pc.ioapic.lock() {
                *ioapic = rax_devices::interrupt::ioapic::IoApic::new();
            }
            if let Ok(mut ide) = pc.ide_primary.lock() {
                ide.software_reset();
            }
            if let Ok(mut ide) = pc.ide_secondary.lock() {
                ide.software_reset();
            }
            if let Some(ref bmdma) = pc.ide_bmdma {
                if let Ok(mut bm) = bmdma.lock() {
                    bm.reset();
                }
            }
            if let Some(ref vga) = pc.stdvga {
                if let Ok(mut v) = vga.lock() {
                    v.reset();
                }
            }
            if let Some(ref pm) = pc.piix4_pm {
                if let Ok(mut p) = pm.lock() {
                    p.reset();
                }
            }
        }

        // Reset BSP back to 0xFFFF_FFF0 and park APs offline in Wait-for-SIPI.
        if !self.vcpus.is_empty() {
            #[cfg(feature = "guest-x86_64")]
            if self.vcpus[0].reset_x86_firmware_cpu(do_hard).is_err() {
                let state =
                    crate::machine::x86_64::pc::machine::firmware_setup::firmware_reset_cpu_state();
                self.vcpus[0].set_state(&state)?;
            }
            #[cfg(not(feature = "guest-x86_64"))]
            let _ = self.vcpus[0].reset_x86_firmware_cpu(do_hard);
            if do_hard {
                if let Ok(mut lapic) = self.local_apics[0].lock() {
                    lapic.reset_for_init();
                }
            }
            self.vcpus[0].wake();
            self.coordinator.online[0] = true;
            self.change_cpu(0, Change::Reset);
        }
        for idx in 1..self.vcpus.len() {
            self.initialize_x86_cpu(idx)?;
        }
        Ok(false)
    }
}
