//! Software I/O APIC messages are accepted into the selected local controllers.
//! Lock order is PC I/O APIC -> all LAPICs in CPU order. No native CPU method,
//! guest callback or bus transaction runs while these model locks are held.
use super::*;
use crate::devices::rtc::RTC_IRQ;

#[path = "pc_interrupts/routing.rs"]
mod routing;

#[cfg(test)]
#[path = "pc_interrupts/tests.rs"]
mod tests;

impl Vmm {
    pub(super) fn uses_retired_pc_interrupt_timing(&self) -> bool {
        self.checkpoint_config.arch == ArchKind::X86_64
            && self.timing_context.mode() == crate::vm::timing::ClockMode::Retired
    }

    /// Intel SDM 086 Vol. 3A, Table 7-2 gives NMIs priority over INTR.
    /// Return whether the BSP has already accepted an event at this boundary.
    pub(super) fn poll_bsp_interrupts(&mut self) -> Result<bool> {
        Ok(self.poll_bsp_interrupts_with_window()?.0)
    }

    /// Poll BSP NMI/PIC sources and return `(delivered, pic_blocked_by_if)`.
    fn poll_bsp_interrupts_with_window(&mut self) -> Result<(bool, bool)> {
        #[cfg(feature = "debug")]
        if !self.debugger_allows_cpu(0) {
            return Ok((false, false));
        }
        if self.poll_bsp_nmi()? {
            return Ok((true, false));
        }
        if !self.bsp_pic_pending()? {
            return Ok((false, false));
        }
        let bsp = self
            .vcpus
            .first_mut()
            .ok_or_else(|| Error::InvalidConfig("no vcpu available".into()))?;
        if bsp.can_inject_interrupt() {
            if let Ok(mut pic) = self.pic.lock() {
                let delivered = pic.try_deliver_pending(|vector| bsp.inject_interrupt(vector))?;
                return Ok((delivered, !delivered));
            }
            return Ok((false, false));
        }
        Ok((false, true))
    }

    /// Observe both the pending source and the PC virtual-wire destination.
    /// Release device locks before consulting native CPU state.
    pub(super) fn bsp_pic_pending(&self) -> Result<bool> {
        if !self
            .pic
            .lock()
            .map_err(|_| Error::Emulator("BSP PIC lock poisoned".into()))?
            .has_pending()
        {
            return Ok(false);
        }
        let controller = self
            .local_apics
            .first()
            .ok_or_else(|| Error::InvalidConfig("no BSP local APIC available".into()))?;
        let lint0 = {
            let apic = controller
                .lock()
                .map_err(|_| Error::Emulator("BSP local APIC lock poisoned".into()))?;
            routing::accepts_pic_on_lint0(&apic)
        };
        if lint0 {
            return Ok(true);
        }
        self.vcpus
            .first()
            .ok_or_else(|| Error::InvalidConfig("no BSP vcpu available".into()))?
            .pc_pic_bypasses_lint0()
    }

    pub(super) fn service_pc_interrupts(&mut self, index: usize) -> Result<()> {
        // Latch elapsed timer edges before the BSP's controller resolves priority.
        self.service_pc_pit()?;
        let (delivered, pic_blocked) = if index == 0 {
            self.poll_bsp_interrupts_with_window()?
        } else {
            (false, false)
        };
        let lapic_blocked = self.poll_local_apic_with_window(index, delivered)?;
        if let Some(cpu) = self.vcpus.get_mut(index) {
            cpu.request_interrupt_window(!delivered && (pic_blocked || lapic_blocked));
        }
        Ok(())
    }

    pub(super) fn service_pc_pit(&self) -> Result<()> {
        if self.poll_pc_pit()? {
            self.route_pc_interrupts()?;
        }
        Ok(())
    }

    fn pc_serial_level(&self) -> Result<Option<(u8, bool)>> {
        if self.checkpoint_config.arch != ArchKind::X86_64 {
            return Ok(None);
        }
        let Some(irq) = self.serial_irq else {
            return Ok(None);
        };
        if irq >= crate::devices::ioapic::IOAPIC_NUM_RTE as u32 {
            return Err(Error::InvalidConfig(
                "PC serial IRQ exceeds I/O APIC pins".into(),
            ));
        }
        let pending = self
            .serial
            .lock()
            .map_err(|_| Error::Emulator("serial IRQ source lock poisoned".into()))?
            .has_pending_interrupt();
        Ok(Some((irq as u8, pending)))
    }

    fn publish_software_serial_level(&self, pin: u8, asserted: bool) -> Result<()> {
        let mut ioapic = self
            .pc_devices
            .as_ref()
            .map(|pc| {
                pc.ioapic
                    .lock()
                    .map_err(|_| Error::Emulator("I/O APIC serial route lock poisoned".into()))
            })
            .transpose()?;
        let mut pic = self
            .pic
            .lock()
            .map_err(|_| Error::Emulator("PIC serial route lock poisoned".into()))?;
        if let Some(ioapic) = &mut ioapic {
            ioapic.set_irq(pin, asserted);
        }
        pic.set_irq(pin, asserted);
        Ok(())
    }

    fn publish_pc_serial_level(&self) -> Result<()> {
        let Some((pin, asserted)) = self.pc_serial_level()? else {
            return Ok(());
        };
        if self.vm.uses_native_x86_irqchip() {
            publish_native_serial_irq(self.vm.as_ref(), u32::from(pin), asserted)
                .inspect_err(|_| self.vm.poison_checkpoint_restore())
        } else {
            self.publish_software_serial_level(pin, asserted)
        }
    }

    /// Reads can acknowledge an RX, THRE, modem or line-status cause.
    /// Publish the post-read wire before returning a settled boundary.
    pub(super) fn sync_pc_serial_pio_input(&self, port: u16) -> Result<()> {
        if !(SERIAL_BASE..SERIAL_BASE + 8).contains(&port) {
            return Ok(());
        }
        self.publish_pc_serial_level()
    }

    /// Advance RTC sources and publish all changed levels before capture.
    /// Leave queued controller events for the next dispatch boundary.
    pub(super) fn refresh_pc_irq_sources(&self) -> Result<()> {
        self.poll_pc_rtc()?;
        self.publish_pc_serial_level()
    }

    pub(super) fn route_pc_interrupts(&self) -> Result<()> {
        self.poll_pc_rtc()?;
        if self.checkpoint_config.arch != ArchKind::X86_64 || self.vm.uses_native_x86_irqchip() {
            return Ok(());
        }
        let Some(pc) = &self.pc_devices else {
            return Ok(());
        };
        let serial = self.pc_serial_level()?;
        let mut apics = Vec::new();
        apics
            .try_reserve_exact(self.local_apics.len())
            .map_err(|error| Error::Emulator(format!("I/O APIC route allocation: {error}")))?;
        let mut ioapic = pc
            .ioapic
            .lock()
            .map_err(|_| Error::Emulator("I/O APIC route lock poisoned".into()))?;
        for apic in &self.local_apics {
            apics.push(
                apic.lock()
                    .map_err(|_| Error::Emulator("LAPIC route lock poisoned".into()))?,
            );
        }
        if let Some((pin, asserted)) = serial {
            ioapic.set_irq(pin, asserted);
        }
        routing::route_messages(&mut ioapic, &mut apics)
    }

    pub(super) fn poll_pc_rtc(&self) -> Result<()> {
        self.sync_pc_rtc_irq(Some(self.timing_context.elapsed_nanos()))
    }

    pub(super) fn sync_pc_rtc_irq(&self, now: Option<u64>) -> Result<()> {
        let Some(pc) = &self.pc_devices else {
            return Ok(());
        };
        let poisoned = |device| Error::Emulator(format!("{device} RTC route lock poisoned"));
        let mut rtc = pc.rtc.lock().map_err(|_| poisoned("CMOS"))?;
        if let Some(now) = now {
            rtc.poll(now);
        }
        let asserted = rtc.has_pending_interrupt();
        if rtc.published_irq == asserted {
            return Ok(());
        }
        if self.vm.uses_native_x86_irqchip() {
            // Register C can already have been consumed by the device.
            // A native line failure must prevent entry with divergent state.
            self.vm
                .set_irq_line(u32::from(RTC_IRQ), asserted)
                .inspect_err(|_| self.vm.poison_checkpoint_restore())?;
        } else {
            // Match PC inventory capture order. Preflight both controller
            // locks before publishing a level to either of them.
            let mut ioapic = pc.ioapic.lock().map_err(|_| poisoned("I/O APIC"))?;
            let mut pic = self.pic.lock().map_err(|_| poisoned("PIC"))?;
            ioapic.set_irq(RTC_IRQ, asserted);
            pic.set_irq(RTC_IRQ, asserted);
        }
        rtc.published_irq = asserted;
        Ok(())
    }

    /// Publish one timer edge to the existing PIC coalescing path and the PC's
    /// IRQ0->GSI2 override. Return whether a controller received the pulse.
    /// All model locks precede timer/source mutation.
    pub(super) fn poll_pc_pit(&self) -> Result<bool> {
        if self.checkpoint_config.arch != ArchKind::X86_64 {
            return Ok(false);
        }
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        if self.vm.uses_native_x86_irqchip() {
            let vm = self
                .vm
                .as_any()
                .downcast_ref::<KvmVm>()
                .ok_or_else(|| Error::Emulator("missing native PC PIT route".into()))?;
            let mut pit = self
                .pit
                .lock()
                .map_err(|_| Error::Emulator("PIT route lock poisoned".into()))?;
            if !pit.tick() && !pit.has_pending_interrupt() {
                return Ok(false);
            }
            vm.pulse_pit()?;
            pit.clear_interrupt();
            return Ok(true);
        }
        let mut ioapic = self
            .pc_devices
            .as_ref()
            .map(|pc| {
                pc.ioapic
                    .lock()
                    .map_err(|_| Error::Emulator("I/O APIC PIT route lock poisoned".into()))
            })
            .transpose()?;
        let mut pic = self
            .pic
            .lock()
            .map_err(|_| Error::Emulator("PIC PIT route lock poisoned".into()))?;
        let mut pit = self
            .pit
            .lock()
            .map_err(|_| Error::Emulator("PIT route lock poisoned".into()))?;
        if !pit.tick() && !pit.has_pending_interrupt() {
            return Ok(false);
        }
        // The PIC edge latch is independent of interrupt mask and service state.
        pic.pulse_irq(0);
        if let Some(ioapic) = &mut ioapic {
            ioapic.set_irq(2, true);
            ioapic.set_irq(2, false);
        }
        pit.clear_interrupt();
        Ok(true)
    }
}
