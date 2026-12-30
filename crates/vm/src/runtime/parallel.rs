//! True 1:1 host-parallel multi-vCPU execution engine.
//!
//! Each guest vCPU runs on its own dedicated OS thread (`"rax-vcpu-{id}"`) with
//! exclusive stack ownership of its `Box<dyn VCpu>`. Device exits dispatch
//! concurrently through read-shared `IoBus`/`MmioBus` topologies (with banked
//! per-CPU LAPIC windows and unlocked PCI BAR resolution).
//!
//! Stop-the-world operations (checkpoints, x86 INIT/SIPI, AArch64 PSCI
//! `CPU_ON`/`CPU_OFF`, GDB all-stop, and shutdown) coordinate through
//! [`QuiesceBarrier`]: every worker parks its `Box<dyn VCpu>` in its private
//! handoff slot and steps out of the active participant set, guaranteeing
//! exclusive, race-free access for the coordinator without any mutex on the
//! execution hot path.

use super::handoff::HandoffSlot;
use super::idle;
use super::*;
use crate::config::ThreadingMode;
use crate::vcpu::{DEFAULT_HOST_SLICE, RetirementStop};
use rax_core::sync::{QuiesceBarrier, VcpuKick, kick_bits};
use rax_core::timing::ClockMode;
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::Duration;

#[cfg(feature = "debug")]
#[derive(Clone, Copy, Debug)]
enum DebugStopEvent {
    Trap {
        cpu_id: usize,
        signal: u8,
    },
    Watchpoint {
        cpu_id: usize,
        signal: u8,
        kind: crate::debug::gdb::WatchpointKind,
        addr: u64,
    },
}

#[cfg(feature = "debug")]
impl DebugStopEvent {
    /// The vCPU that stopped and the signal that the debugger sees.
    fn cause(self) -> (usize, u8) {
        match self {
            Self::Trap { cpu_id, signal } | Self::Watchpoint { cpu_id, signal, .. } => {
                (cpu_id, signal)
            }
        }
    }

    fn response(self) -> GdbResponse {
        match self {
            Self::Trap { cpu_id, signal } => GdbResponse::ThreadStop {
                signal,
                index: cpu_id,
            },
            Self::Watchpoint {
                cpu_id,
                signal,
                kind,
                addr,
            } => GdbResponse::WatchpointStop {
                signal,
                index: cpu_id,
                kind,
                addr,
            },
        }
    }
}

struct ParallelState {
    quiesce: Arc<QuiesceBarrier>,
    shutdown: AtomicBool,
    online: Vec<AtomicBool>,
    retired: Vec<AtomicU64>,
    kicks: Vec<Arc<VcpuKick>>,
    /// When a worker is parked (offline, `HLT`, quiesced, or exiting), its
    /// vCPU sits here so the coordinator can safely inspect/mutate all vCPUs
    /// while holding `QuiesceGuard`.
    parked_vcpus: Vec<HandoffSlot>,
    /// Signals the coordinator that a power/lifecycle/debug event needs
    /// immediate servicing.
    coord_flag: AtomicBool,
    coord_mu: Mutex<()>,
    coord_cv: Condvar,
    first_error: Mutex<Option<Error>>,
    #[cfg(feature = "debug")]
    gdb_attached: AtomicBool,
    #[cfg(feature = "debug")]
    gdb_stopped: AtomicBool,
    #[cfg(feature = "debug")]
    gdb_non_stop: AtomicBool,
    #[cfg(feature = "debug")]
    gdb_allowed: Vec<AtomicBool>,
    #[cfg(feature = "debug")]
    gdb_breakpoints: RwLock<HashSet<u64>>,
    #[cfg(feature = "debug")]
    gdb_watchpoints: RwLock<crate::debug::gdb::WatchpointTable>,
    #[cfg(feature = "debug")]
    gdb_has_watchpoints: AtomicBool,
    #[cfg(feature = "debug")]
    debug_stops: Mutex<VecDeque<DebugStopEvent>>,
}

impl ParallelState {
    fn notify_coordinator(&self) {
        self.coord_flag.store(true, Ordering::Release);
        let _guard = self.coord_mu.lock().unwrap_or_else(|e| e.into_inner());
        self.coord_cv.notify_all();
    }

    #[cfg(feature = "debug")]
    fn debug_stops(&self) -> MutexGuard<'_, VecDeque<DebugStopEvent>> {
        self.debug_stops.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(feature = "debug")]
    fn record_debug_stop(&self, event: DebugStopEvent) {
        let (cpu_id, _) = event.cause();
        if self.gdb_non_stop.load(Ordering::Acquire) {
            // Non-stop: park only this vCPU; sibling vCPUs continue uninterrupted.
            if let Some(flag) = self.gdb_allowed.get(cpu_id) {
                flag.store(false, Ordering::Release);
            }
            self.debug_stops().push_back(event);
            self.notify_coordinator();
        } else {
            // All-stop: only the first stopping vCPU reports the stop while all
            // sibling vCPUs are immediately kicked to their safepoint.
            if !self.gdb_stopped.swap(true, Ordering::AcqRel) {
                self.debug_stops().push_back(event);
            }
            for kick in &self.kicks {
                kick.raise(kick_bits::DEBUG);
            }
            self.notify_coordinator();
        }
    }

    /// Reports the recorded stops to the debugger and returns whether there were
    /// any. The VM must be quiesced in all-stop mode, where each of them stops
    /// all vCPUs.
    #[cfg(feature = "debug")]
    fn publish_debug_stops(&self, vmm: &mut Vmm) -> Result<bool> {
        let events = std::mem::take(&mut *self.debug_stops());
        for event in &events {
            let (cpu_id, signal) = event.cause();
            if vmm.debugger.non_stop {
                vmm.debugger.stop = (cpu_id, signal);
                vmm.debugger.last_cpu = cpu_id;
                let plan = vmm.debugger.resume.as_mut();
                if let Some(action) = plan.and_then(|plan| plan.get_mut(cpu_id)) {
                    *action = crate::debug::gdb::ResumeAction::Stop;
                }
            } else {
                vmm.stop_debugger(cpu_id, signal)?;
            }
            if let Some(channels) = &vmm.gdb_channels {
                let _ = channels.resp_tx.send(event.response());
            }
        }
        Ok(!events.is_empty())
    }

    #[cfg(feature = "debug")]
    fn sync_debugger_from_vmm(&self, vmm: &Vmm) {
        self.gdb_attached
            .store(vmm.gdb_channels.is_some(), Ordering::Release);
        self.gdb_stopped.store(vmm.gdb_stopped, Ordering::Release);
        self.gdb_non_stop
            .store(vmm.debugger.non_stop, Ordering::Release);
        for (idx, flag) in self.gdb_allowed.iter().enumerate() {
            flag.store(vmm.debugger_allows_cpu(idx), Ordering::Release);
        }
        *self
            .gdb_breakpoints
            .write()
            .unwrap_or_else(|e| e.into_inner()) = vmm.gdb_breakpoints.clone();
        let has_wp = !vmm.debugger.watchpoints.is_empty();
        *self
            .gdb_watchpoints
            .write()
            .unwrap_or_else(|e| e.into_inner()) = vmm.debugger.watchpoints.clone();
        self.gdb_has_watchpoints.store(has_wp, Ordering::Release);
    }

    fn request_shutdown(&self) {
        self.shutdown.store(true, Ordering::Release);
        for kick in &self.kicks {
            kick.raise(kick_bits::STOP);
        }
        self.notify_coordinator();
    }

    fn record_error(&self, err: Error) {
        let mut slot = self.first_error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(err);
        }
        drop(slot);
        self.request_shutdown();
    }
}

/// Ends the run when one of its threads panics. The other threads would not
/// notice it, so the run would never end and the panic would stay unseen.
struct StopOnPanic<'a> {
    state: &'a ParallelState,
    thread: String,
}

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            let thread = &self.thread;
            self.state
                .record_error(Error::Emulator(format!("the thread of {thread} panicked")));
        }
    }
}

/// Owned `Arc` view of VM-wide shared resources cloned into every vCPU worker
/// thread, leaving the calling coordinator thread with exclusive `&mut Vmm`.
struct SharedDispatch {
    timing_context: Arc<rax_core::timing::TimingContext>,
    vm: Arc<dyn Vm>,
    arch: ArchKind,
    backend_kind: BackendKind,
    observer: Option<Arc<recording::Observer>>,
    quantum: u64,
    io_bus: Arc<std::sync::RwLock<IoBus>>,
    mmio_bus: Arc<std::sync::RwLock<MmioBus>>,
    serial: Arc<Mutex<Serial16550>>,
    pl011: Option<Arc<Mutex<Pl011>>>,
    serial_mmio_base: Option<u64>,
    serial_irq: Option<u32>,
    pic: Arc<Mutex<DualPic>>,
    local_apics: Vec<Arc<Mutex<LocalApic>>>,
    pc_devices: Option<crate::machine::x86_64::pc::PcDevices>,
    pci_bridge: Option<Arc<Mutex<rax_devices::pci::PciStub>>>,
    riscv_platform: Option<Arc<RiscvPlatform>>,
    arm_cluster: Option<Arc<ArmCluster>>,
}

impl SharedDispatch {
    fn deliver_fast_x86_ipis(&self, source: usize, kicks: &[Arc<VcpuKick>]) -> Result<bool> {
        if self.arch != ArchKind::X86_64 || self.vm.uses_native_x86_irqchip() {
            return Ok(false);
        }
        let mut needs_coordinator = false;
        let mut deferred = Vec::new();
        loop {
            let req = {
                let mut lapic = self.local_apics[source]
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
                lapic.take_pending_ipi()
            };
            let Some(req) = req else {
                break;
            };
            match &req {
                IpiRequest::Fixed { vector, target } => {
                    let targets = resolve_simple_targets(&self.local_apics, source, target)?;
                    for idx in targets {
                        if let Ok(mut dst) = self.local_apics[idx].lock() {
                            dst.receive_fixed_interrupt(*vector);
                        }
                        if let Some(kick) = kicks.get(idx) {
                            kick.raise(kick_bits::IRQ);
                        }
                    }
                }
                IpiRequest::Nmi { target } => {
                    let targets = resolve_simple_targets(&self.local_apics, source, target)?;
                    for idx in targets {
                        if let Ok(mut dst) = self.local_apics[idx].lock() {
                            dst.set_pending_nmi();
                        }
                        if let Some(kick) = kicks.get(idx) {
                            kick.raise(kick_bits::IPI);
                        }
                    }
                }
                // INIT, SIPI, LowestPriority, and SMI require coordinator
                // arbitration or CPU reset/start under QuiesceBarrier.
                _ => {
                    deferred.push(req);
                    needs_coordinator = true;
                }
            }
        }
        if !deferred.is_empty() {
            let mut lapic = self.local_apics[source]
                .lock()
                .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
            for req in deferred {
                lapic.requeue_pending_ipi(req);
            }
        }
        Ok(needs_coordinator)
    }

    fn service_local_x86_interrupts(&self, cpu_index: usize, vcpu: &mut dyn VCpu) -> Result<bool> {
        if self.arch != ArchKind::X86_64 || self.vm.uses_native_x86_irqchip() {
            return Ok(false);
        }
        // Check NMI on this CPU's LAPIC first (Intel SDM Vol. 3A Table 7-2).
        let nmi_pending = {
            let mut apic = self.local_apics[cpu_index]
                .lock()
                .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
            apic.poll_countdown();
            apic.has_pending_nmi()
        };
        if nmi_pending && vcpu.inject_nmi()? {
            let mut apic = self.local_apics[cpu_index]
                .lock()
                .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
            apic.clear_pending_nmi();
            vcpu.request_interrupt_window(false);
            return Ok(true);
        }

        // Check BSP legacy PIC (virtual wire mode / ExtINT).
        let mut pic_blocked = false;
        if cpu_index == 0 {
            let pic_pending = self
                .pic
                .lock()
                .map_err(|_| Error::Emulator("PIC lock poisoned".into()))?
                .has_pending();
            if pic_pending {
                let lint0_or_bypass = {
                    let apic = self.local_apics[0]
                        .lock()
                        .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
                    apic.read_register(0x350) & ((1 << 16) | (7 << 8)) == (7 << 8)
                } || vcpu.pc_pic_bypasses_lint0()?;
                if lint0_or_bypass {
                    if vcpu.can_inject_interrupt() {
                        let mut pic = self
                            .pic
                            .lock()
                            .map_err(|_| Error::Emulator("PIC lock poisoned".into()))?;
                        if pic.try_deliver_pending(|vector| vcpu.inject_interrupt(vector))? {
                            vcpu.request_interrupt_window(false);
                            return Ok(true);
                        }
                    } else {
                        pic_blocked = true;
                    }
                }
            }
        }

        // Check this CPU's LAPIC pending interrupt vector, respecting SVR[8]
        // and the Processor Priority Register (max(TPR, ISRV)).
        let pending_vec = {
            let apic = self.local_apics[cpu_index]
                .lock()
                .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
            let priority = apic.read_register(0xa0) & 0xf0;
            apic.get_pending_vector()
                .filter(|vector| apic.is_enabled() && u32::from(*vector & 0xf0) > priority)
        };
        let mut lapic_blocked = false;
        if let Some(vector) = pending_vec {
            if vcpu.can_inject_interrupt() && vcpu.inject_interrupt(vector)? {
                let mut apic = self.local_apics[cpu_index]
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
                apic.ack_interrupt(vector);
                vcpu.request_interrupt_window(false);
                return Ok(true);
            }
            lapic_blocked = true;
        }
        vcpu.request_interrupt_window(pic_blocked || lapic_blocked);
        Ok(false)
    }

    /// The local APIC of an x86 vCPU, unless the host models it.
    fn software_apic(&self, cpu_index: usize) -> Option<&Mutex<LocalApic>> {
        if self.vm.uses_native_x86_irqchip() {
            return None;
        }
        self.local_apics.get(cpu_index).map(|apic| &**apic)
    }

    fn has_pending_x86_wake(&self, cpu_index: usize) -> bool {
        if self.arch != ArchKind::X86_64 || self.vm.uses_native_x86_irqchip() {
            return false;
        }
        if let Ok(mut apic) = self.local_apics[cpu_index].lock() {
            apic.poll_countdown();
            let priority = apic.read_register(0xa0) & 0xf0;
            let deliverable = apic
                .get_pending_vector()
                .is_some_and(|vector| apic.is_enabled() && u32::from(vector & 0xf0) > priority);
            if apic.has_pending_nmi() || deliverable {
                return true;
            }
        }
        if cpu_index == 0 {
            if let Ok(pic) = self.pic.lock() {
                if pic.has_pending() {
                    return true;
                }
            }
        }
        false
    }

    fn publish_serial_mmio_irq(&self, addr: u64) -> Result<()> {
        if let Some(ref platform) = self.riscv_platform
            && platform.owns_uart(addr, 1)
        {
            return platform.publish_uart_write();
        }
        let (Some(uart), Some(base), Some(irq)) =
            (self.pl011.as_ref(), self.serial_mmio_base, self.serial_irq)
        else {
            return Ok(());
        };
        let range = MmioRange {
            base,
            len: PL011_MMIO_LEN,
        };
        if !range.contains(addr) {
            return Ok(());
        }
        let uart = uart
            .lock()
            .map_err(|_| Error::Emulator("PL011 IRQ publication lock poisoned".into()))?;
        self.vm.set_irq_line(irq, uart.irq_pending())
    }

    fn route_software_ioapic(&self, kicks: &[Arc<VcpuKick>]) -> Result<()> {
        if self.arch != ArchKind::X86_64 || self.vm.uses_native_x86_irqchip() {
            return Ok(());
        }
        let Some(pc) = &self.pc_devices else {
            return Ok(());
        };
        let delivered =
            interrupts::pc::route_ioapic_to_lapics(&pc.ioapic, &self.local_apics, kicks, None)?;
        if !delivered {
            if let Ok(pic) = self.pic.lock()
                && pic.has_pending()
                && let Some(bsp_kick) = kicks.first()
            {
                bsp_kick.raise(kick_bits::IRQ);
            }
        }
        Ok(())
    }

    fn sync_pc_serial_pio_input(&self, port: u16, kicks: &[Arc<VcpuKick>]) -> Result<()> {
        if self.arch != ArchKind::X86_64 || !(SERIAL_BASE..SERIAL_BASE + 8).contains(&port) {
            return Ok(());
        }
        let Some(irq) = self.serial_irq else {
            return Ok(());
        };
        if irq >= rax_devices::interrupt::ioapic::IOAPIC_NUM_RTE as u32 {
            return Err(Error::InvalidConfig(
                "PC serial IRQ exceeds I/O APIC pins".into(),
            ));
        }
        let pending = self
            .serial
            .lock()
            .map_err(|_| Error::Emulator("serial IRQ source lock poisoned".into()))?
            .has_pending_interrupt();
        if self.vm.uses_native_x86_irqchip() {
            publish_native_serial_irq(self.vm.as_ref(), irq, pending)
                .inspect_err(|_| self.vm.poison_checkpoint_restore())
        } else {
            {
                let mut ioapic = self
                    .pc_devices
                    .as_ref()
                    .map(|pc| {
                        pc.ioapic.lock().map_err(|_| {
                            Error::Emulator("I/O APIC serial route lock poisoned".into())
                        })
                    })
                    .transpose()?;
                let mut pic = self
                    .pic
                    .lock()
                    .map_err(|_| Error::Emulator("PIC serial route lock poisoned".into()))?;
                if let Some(ioapic) = &mut ioapic {
                    ioapic.set_irq(irq as u8, pending);
                }
                pic.set_irq(irq as u8, pending);
            }
            if pending {
                self.route_software_ioapic(kicks)?;
            }
            Ok(())
        }
    }

    fn sync_pc_rtc_irq(&self, now: Option<u64>) -> Result<()> {
        use rax_devices::timer::rtc::RTC_IRQ;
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
            self.vm
                .set_irq_line(u32::from(RTC_IRQ), asserted)
                .inspect_err(|_| self.vm.poison_checkpoint_restore())?;
        } else {
            let mut ioapic = pc.ioapic.lock().map_err(|_| poisoned("I/O APIC"))?;
            let mut pic = self.pic.lock().map_err(|_| poisoned("PIC"))?;
            ioapic.set_irq(RTC_IRQ, asserted);
            pic.set_irq(RTC_IRQ, asserted);
        }
        rtc.published_irq = asserted;
        Ok(())
    }

    fn handle_exit(
        &self,
        cpu_index: usize,
        vcpu: &mut dyn VCpu,
        exit: VcpuExit,
        state: &ParallelState,
    ) -> Result<bool> {
        let rtc = port_io::touches_rtc(&exit);
        if rtc {
            self.sync_pc_rtc_irq(Some(self.timing_context.elapsed_nanos()))?;
        }
        let keyboard = self.pc_devices.as_ref().map(|pc| port_io::KeyboardIrqs {
            pc,
            pic: &self.pic,
            vm: &*self.vm,
            pci: self.pci_bridge.as_ref(),
            kicks: &state.kicks,
        });
        match exit {
            VcpuExit::Hlt => Ok(false),
            VcpuExit::Shutdown | VcpuExit::SystemEvent { .. } => {
                if let Ok(CpuState::X86_64(st)) = vcpu.get_state() {
                    info!(
                        cpu = cpu_index,
                        rip = format!("{:#x}", st.regs.rip),
                        rsp = format!("{:#x}", st.regs.rsp),
                        rflags = format!("{:#x}", st.regs.rflags),
                        cr0 = format!("{:#x}", st.sregs.cr0),
                        cr3 = format!("{:#x}", st.sregs.cr3),
                        cr4 = format!("{:#x}", st.sregs.cr4),
                        cs_sel = format!("{:#x}", st.sregs.cs.selector),
                        cs_base = format!("{:#x}", st.sregs.cs.base),
                        "parallel vCPU shutdown"
                    );
                }
                #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
                if let Some(kvm) = self.vm.as_any().downcast_ref::<KvmVm>() {
                    let _ = kvm.power_off();
                }
                state.request_shutdown();
                Ok(true)
            }
            exit @ (VcpuExit::IoIn { .. } | VcpuExit::IoInString { .. }) => {
                let (port, size, count) = match exit {
                    VcpuExit::IoIn { port, size } => (port, size, 1),
                    VcpuExit::IoInString { port, size, count } => (port, size, count),
                    _ => unreachable!(),
                };
                if let Some(result) = vcpu.retry_software_port_input() {
                    result?;
                } else {
                    let io_bus = self
                        .io_bus
                        .read()
                        .map_err(|_| Error::Emulator("PIO bus lock poisoned".into()))?;
                    let data = port_io::read(
                        &io_bus,
                        &self.serial,
                        self.backend_kind,
                        keyboard.as_ref(),
                        port,
                        size,
                        count,
                    )?;
                    drop(io_bus);
                    vcpu.complete_io_in(&data);
                    vcpu.io_completion_result()?;
                }
                if rtc {
                    self.sync_pc_rtc_irq(None)?;
                    self.route_software_ioapic(&state.kicks)?;
                } else {
                    self.sync_pc_serial_pio_input(port, &state.kicks)?;
                    if let Some(ref kb) = keyboard
                        && port_io::touches_ide(port, kb.pc.ide_bmdma.is_some())
                    {
                        if kb.sync_ide_irqs()? {
                            self.route_software_ioapic(&state.kicks)?;
                        }
                    } else if matches!(port, 0x60 | 0x64) {
                        self.route_software_ioapic(&state.kicks)?;
                    }
                }
                Ok(false)
            }
            VcpuExit::IoOut { port, data } => {
                let io_bus = self
                    .io_bus
                    .read()
                    .map_err(|_| Error::Emulator("PIO bus lock poisoned".into()))?;
                let shutdown = port_io::write(
                    &io_bus,
                    &self.serial,
                    &self.pic,
                    &*self.vm,
                    self.backend_kind,
                    self.serial_irq,
                    keyboard.as_ref(),
                    port,
                    &data,
                )?;
                drop(io_bus);
                if shutdown {
                    if let Some(ref pc) = self.pc_devices {
                        pc.set_powered_off(true);
                    }
                    #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
                    if let Some(kvm) = self.vm.as_any().downcast_ref::<KvmVm>() {
                        let _ = kvm.power_off();
                    }
                }
                vcpu.complete_io_out()?;
                if rtc {
                    self.sync_pc_rtc_irq(None)?;
                    self.route_software_ioapic(&state.kicks)?;
                } else if !self.vm.uses_native_x86_irqchip() {
                    self.sync_pc_serial_pio_input(port, &state.kicks)?;
                    if let Some(ref kb) = keyboard
                        && port_io::touches_ide(port, kb.pc.ide_bmdma.is_some())
                    {
                        if kb.sync_ide_irqs()? {
                            self.route_software_ioapic(&state.kicks)?;
                        }
                    } else if matches!(port, 0x60 | 0x64) {
                        self.route_software_ioapic(&state.kicks)?;
                    }
                } else if let Some(ref kb) = keyboard
                    && port_io::touches_ide(port, kb.pc.ide_bmdma.is_some())
                {
                    let _ = kb.sync_ide_irqs()?;
                }
                if shutdown {
                    state.request_shutdown();
                    Ok(true)
                } else if self
                    .pc_devices
                    .as_ref()
                    .is_some_and(|pc| pc.has_pending_reset())
                {
                    state.notify_coordinator();
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
            VcpuExit::MmioRead { addr, size } => {
                let mut data = vec![0u8; size as usize];
                let mmio_bus = self
                    .mmio_bus
                    .read()
                    .map_err(|_| Error::Emulator("MMIO bus lock poisoned".into()))?;
                mmio::read_shared(&mmio_bus, &self.local_apics, cpu_index, addr, &mut data)?;
                drop(mmio_bus);
                vcpu.complete_io_in(&data);
                vcpu.io_completion_result()?;
                self.publish_serial_mmio_irq(addr)?;
                Ok(false)
            }
            VcpuExit::MmioWrite { addr, data } => {
                if let Some(ref platform) = self.riscv_platform
                    && platform.owns_uart(addr, data.len())
                    && platform.write_uart(addr, &data)?
                {
                    vcpu.complete_io_out()?;
                    return Ok(false);
                }
                let mmio_bus = self
                    .mmio_bus
                    .read()
                    .map_err(|_| Error::Emulator("MMIO bus lock poisoned".into()))?;
                mmio::write_shared(&mmio_bus, &self.local_apics, cpu_index, addr, &data)?;
                drop(mmio_bus);
                vcpu.complete_io_out()?;
                self.publish_serial_mmio_irq(addr)?;
                if self.arch == ArchKind::X86_64
                    && !self.vm.uses_native_x86_irqchip()
                    && self
                        .local_apics
                        .get(cpu_index)
                        .and_then(|a| a.lock().ok())
                        .is_some_and(|a| a.has_pending_eoi())
                {
                    self.route_software_ioapic(&state.kicks)?;
                }
                Ok(false)
            }
            VcpuExit::MmioRmw {
                addr,
                size,
                operation,
            } => {
                let mmio_bus = self
                    .mmio_bus
                    .read()
                    .map_err(|_| Error::Emulator("MMIO bus lock poisoned".into()))?;
                let old = mmio::rmw_shared(
                    &mmio_bus,
                    &self.local_apics,
                    cpu_index,
                    addr,
                    size,
                    operation,
                )?;
                drop(mmio_bus);
                vcpu.complete_io_in(&old);
                vcpu.io_completion_result()?;
                self.publish_serial_mmio_irq(addr)?;
                Ok(false)
            }
            VcpuExit::Debug => Ok(false),
            VcpuExit::Exception(vector) => {
                #[cfg(feature = "debug")]
                if vector == 3 && state.gdb_attached.load(Ordering::Acquire) {
                    let bp_addr = vcpu
                        .get_regs()
                        .map(|r| r.rip)
                        .unwrap_or(0)
                        .saturating_sub(1);
                    let is_gdb_bp = state
                        .gdb_breakpoints
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains(&bp_addr);
                    if is_gdb_bp {
                        if let Ok(mut regs) = vcpu.get_regs() {
                            regs.rip = bp_addr;
                            let _ = vcpu.set_regs(&regs);
                        }
                        state.record_debug_stop(DebugStopEvent::Trap {
                            cpu_id: cpu_index,
                            signal: 5,
                        });
                        return Ok(true);
                    }
                }
                #[cfg(not(feature = "debug"))]
                let _ = vector;
                Ok(false)
            }
            #[cfg(feature = "debug")]
            VcpuExit::GdbBreakpoint { .. } | VcpuExit::GdbStep => {
                state.record_debug_stop(DebugStopEvent::Trap {
                    cpu_id: cpu_index,
                    signal: 5,
                });
                Ok(true)
            }
            VcpuExit::FailEntry { reason } => Err(Error::KernelLoad(format!(
                "vCPU {cpu_index} fail entry: reason={reason:#x}"
            ))),
            VcpuExit::InternalError => Err(Error::KernelLoad(format!(
                "vCPU {cpu_index} internal error"
            ))),
            other => Err(Error::KernelLoad(format!(
                "vCPU {cpu_index} unhandled exit: {other:?}"
            ))),
        }
    }
}

fn resolve_simple_targets(
    apics: &[Arc<Mutex<LocalApic>>],
    source: usize,
    target: &IpiTarget,
) -> Result<Vec<usize>> {
    let mut targets = Vec::new();
    for (index, controller) in apics.iter().enumerate() {
        let controller = controller
            .lock()
            .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
        let selected = match target {
            IpiTarget::ToSelf => index == source,
            IpiTarget::AllIncludingSelf => true,
            IpiTarget::AllExcludingSelf => index != source,
            IpiTarget::Physical(id) => *id == 0xff || controller.apic_id() == *id,
            IpiTarget::Logical { destination } => {
                let logical_id = (controller.read_register(0xd0) >> 24) as u8;
                let format = controller.read_register(0xe0) >> 28;
                if *destination == 0xff {
                    true
                } else if format == 0xf {
                    logical_id & destination != 0
                } else if format == 0 {
                    logical_id & 0xf0 == destination & 0xf0 && logical_id & destination & 0x0f != 0
                } else {
                    false
                }
            }
        };
        if selected {
            targets.push(index);
        }
    }
    Ok(targets)
}

impl Vmm {
    /// Whether this VMM should execute vCPUs concurrently on 1:1 host threads.
    pub(super) fn should_run_parallel(&self) -> bool {
        if self.vcpus.len() <= 1 {
            return false;
        }
        if self.timing_context.mode() != ClockMode::Wall {
            return false;
        }
        if self.snapshot_config.is_some() {
            return false;
        }
        match self.threading_mode {
            ThreadingMode::Deterministic => false,
            ThreadingMode::Parallel => true,
            ThreadingMode::Auto => {
                // Default Auto: true 1:1 host parallelism on all multi-vCPU
                // wall-clock VMs (emulator, KVM, and HVF).
                true
            }
        }
    }

    /// Execute all vCPUs concurrently on dedicated 1:1 host OS threads while
    /// the calling thread acts as the non-blocking console/timer/lifecycle
    /// coordinator using [`QuiesceBarrier`] for stop-the-world operations.
    pub(super) fn run_parallel(&mut self, console: &mut Console) -> Result<()> {
        // Match execute_turn before any worker can enter the guest. A
        // rejected phase must leave every vCPU available for a retry.
        self.resume_intel_checkpoint_clock()?;
        let count = self.vcpus.len();
        let kicks = self.vcpu_kicks.clone();
        let quiesce = Arc::new(QuiesceBarrier::new());
        let online: Vec<AtomicBool> = self
            .coordinator
            .online
            .iter()
            .map(|&on| AtomicBool::new(on))
            .collect();
        let retired: Vec<AtomicU64> = (0..count).map(|_| AtomicU64::new(0)).collect();
        let owned_vcpus = std::mem::take(&mut self.vcpus);
        let parked_vcpus: Vec<HandoffSlot> =
            owned_vcpus.into_iter().map(HandoffSlot::new).collect();
        for kick in &kicks {
            // The requests that ended an earlier run.
            kick.clear(kick_bits::STOP | kick_bits::QUIESCE);
        }

        #[cfg(feature = "debug")]
        let (
            gdb_attached,
            gdb_stopped,
            gdb_non_stop,
            gdb_allowed,
            gdb_breakpoints,
            gdb_watchpoints,
            gdb_has_watchpoints,
        ) = (
            AtomicBool::new(self.gdb_channels.is_some()),
            AtomicBool::new(self.gdb_stopped),
            AtomicBool::new(self.debugger.non_stop),
            (0..count)
                .map(|idx| AtomicBool::new(self.debugger_allows_cpu(idx)))
                .collect::<Vec<_>>(),
            RwLock::new(self.gdb_breakpoints.clone()),
            RwLock::new(self.debugger.watchpoints.clone()),
            AtomicBool::new(!self.debugger.watchpoints.is_empty()),
        );

        let state = Arc::new(ParallelState {
            quiesce: quiesce.clone(),
            shutdown: AtomicBool::new(false),
            online,
            retired,
            kicks: kicks.clone(),
            parked_vcpus,
            coord_flag: AtomicBool::new(false),
            coord_mu: Mutex::new(()),
            coord_cv: Condvar::new(),
            first_error: Mutex::new(None),
            #[cfg(feature = "debug")]
            gdb_attached,
            #[cfg(feature = "debug")]
            gdb_stopped,
            #[cfg(feature = "debug")]
            gdb_non_stop,
            #[cfg(feature = "debug")]
            gdb_allowed,
            #[cfg(feature = "debug")]
            gdb_breakpoints,
            #[cfg(feature = "debug")]
            gdb_watchpoints,
            #[cfg(feature = "debug")]
            gdb_has_watchpoints,
            #[cfg(feature = "debug")]
            debug_stops: Mutex::new(VecDeque::new()),
        });

        let riscv_platform = self.riscv_platform();
        let arm_cluster = self.arm_cluster();

        // In 1:1 host-parallel mode each vCPU runs on a dedicated OS thread
        // with asynchronous `VcpuKick` safepoints (no round-robin time-slicing),
        // so promote the default round-robin quantum (1,000) to 32,768 to avoid
        // excessive per-slice mutex/clock roundtrips while honoring explicit
        // user `--quantum` overrides.
        const DEFAULT_PARALLEL_QUANTUM: u64 = 32_768;
        let parallel_quantum = if self.quantum == crate::vcpu::DEFAULT_RETIREMENT_QUANTUM {
            DEFAULT_PARALLEL_QUANTUM
        } else {
            self.quantum.max(1)
        };

        let shared = Arc::new(SharedDispatch {
            timing_context: self.timing_context.clone(),
            vm: self.vm.clone(),
            arch: self.checkpoint_config.arch,
            backend_kind: self.backend_kind,
            observer: self.observer.clone(),
            quantum: parallel_quantum,
            io_bus: self.io_bus.shared(),
            mmio_bus: self.mmio_bus.shared(),
            serial: self.serial.clone(),
            pl011: self.pl011.clone(),
            serial_mmio_base: self.serial_mmio_base,
            serial_irq: self.serial_irq,
            pic: self.pic.clone(),
            local_apics: self.local_apics.clone(),
            pc_devices: self.pc_devices.clone(),
            pci_bridge: self.pci_devices.as_ref().map(|p| p.bridge()),
            riscv_platform,
            arm_cluster,
        });

        let tso_policy = self.tso_policy;
        let result: Result<()> = std::thread::scope(|scope| {
            let _stop = StopOnPanic {
                state: &state,
                thread: "the coordinator".into(),
            };
            let run = &state;
            for cpu_id in 0..count {
                let state = state.clone();
                let shared = shared.clone();
                let kick = kicks[cpu_id].clone();
                std::thread::Builder::new()
                    .name(format!("rax-vcpu-{cpu_id}"))
                    .spawn_scoped(scope, move || {
                        let _timing = shared.timing_context.enter();
                        let _ordering = rax_memory::ordering::run_guest(Some(tso_policy), true);
                        #[cfg(feature = "trace")]
                        let _trace = rax_observability::trace::VcpuTraceGuard::enter(cpu_id as u32);
                        rax_observability::memtrace::set_current_actor_id(cpu_id as u32);
                        let _recording = recording::Worker;
                        let _stop = StopOnPanic {
                            state: &state,
                            thread: format!("vCPU {cpu_id}"),
                        };
                        let mut participant = state.quiesce.register(kick.clone());
                        // Start inactive while retrieving the vCPU (or waiting offline).
                        participant.enter_inactive();
                        if let Err(err) =
                            vcpu_worker_loop(cpu_id, &shared, &state, &kick, &mut participant)
                        {
                            state.record_error(err);
                        }
                        participant.enter_inactive();
                        rax_observability::memtrace::set_current_actor_id(0);
                        #[cfg(feature = "profiling")]
                        rax_observability::profiling::flush_current_thread();
                    })
                    .map_err(|e| {
                        // The scope waits for the threads that did start.
                        run.request_shutdown();
                        Error::Emulator(format!("failed to spawn vCPU {cpu_id}: {e}"))
                    })?;
            }

            // Coordinator loop on the calling thread: polls console, SIGUSR1,
            // platform timers, and handles stop-the-world lifecycle transitions
            // (x86 INIT/SIPI, AArch64 PSCI CPU_ON/CPU_OFF, checkpoints).
            let coord_res = coordinator_loop(self, console, &state);
            state.request_shutdown();
            coord_res
        });
        drop(shared);

        // Reclaim all vCPUs from their parked slots back into `self.vcpus`. Every
        // worker has ended, and each one returns its vCPU on all paths.
        self.vcpus = Vec::with_capacity(count);
        for (idx, slot) in state.parked_vcpus.iter().enumerate() {
            let vcpu = slot.take().ok_or_else(|| {
                Error::Emulator(format!("vCPU {idx} was not returned on parallel shutdown"))
            })?;
            self.vcpus.push(vcpu);
        }
        for idx in 0..count {
            self.coordinator.online[idx] = state.online[idx].load(Ordering::Acquire);
            self.coordinator.retired = self
                .coordinator
                .retired
                .wrapping_add(state.retired[idx].load(Ordering::Acquire));
        }
        self.flush_pc_outputs();

        if let Some(err) = state
            .first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            return Err(err);
        }
        result
    }
}

/// The requests to a worker that end with the start of its next slice. IPI is a
/// notification. Power requests and interrupt state remain queued separately.
/// STOP and QUIESCE belong to the shutdown and barrier protocols.
fn worker_notifications(arch: ArchKind, backend: BackendKind) -> u32 {
    slice_notifications(arch, backend) | kick_bits::DEBUG
}

fn wait_inactive(kick: &VcpuKick, notifications: u32, timeout: Duration) {
    // The vCPU is already parked. Acknowledge the barrier kick here too,
    // otherwise every subsequent wait returns immediately. leave_inactive()
    // checks the barrier under its lock before permitting guest execution.
    let mask = notifications | kick_bits::QUIESCE;
    kick.wait_until(mask | kick_bits::STOP, Some(timeout));
    kick.take(mask);
}

/// Tells the recording what the machine has done with the CPU of this thread,
/// which is inactive, since it ran.
fn record_changes(
    cpu_id: usize,
    state: &ParallelState,
    participant: &mut rax_core::sync::QuiesceParticipant,
) {
    if !recording::is_active() {
        return;
    }
    participant.leave_inactive();
    if let Some(mut vcpu) = state.parked_vcpus[cpu_id].check_out() {
        recording::tell_changes(&mut *vcpu, cpu_id);
    }
    participant.enter_inactive();
}

fn vcpu_worker_loop(
    cpu_id: usize,
    shared: &SharedDispatch,
    state: &ParallelState,
    kick: &Arc<VcpuKick>,
    participant: &mut rax_core::sync::QuiesceParticipant,
) -> Result<()> {
    let native_kvm_irqchip =
        shared.backend_kind == BackendKind::Kvm && shared.vm.uses_native_x86_irqchip();
    let notifications = worker_notifications(shared.arch, shared.backend_kind);
    // A halted vCPU sees the requests that are left to it when it wakes.
    let left_to_vcpu = kick_bits::RUN_NOTIFICATIONS & !notifications;
    // Whether the vCPU ran before it went offline.
    let mut has_run = false;

    loop {
        if state.shutdown.load(Ordering::Acquire) {
            record_changes(cpu_id, state, participant);
            return Ok(());
        }

        // Wait while paused by debugger (All-Stop or per-vCPU QNonStop) or offline.
        #[cfg(feature = "debug")]
        let debug_paused = state.gdb_stopped.load(Ordering::Acquire)
            || !state.gdb_allowed[cpu_id].load(Ordering::Acquire);
        #[cfg(not(feature = "debug"))]
        let debug_paused = false;
        if debug_paused {
            wait_inactive(
                kick,
                kick_bits::WAKE | kick_bits::DEBUG,
                Duration::from_millis(5),
            );
            continue;
        }

        // Wait offline with zero CPU until SIPI / PSCI CPU_ON / shutdown.
        if !state.online[cpu_id].load(Ordering::Acquire) {
            if std::mem::take(&mut has_run) {
                record_changes(cpu_id, state, participant);
            }
            if native_kvm_irqchip {
                // Under KVM in-kernel irqchip, BSP sends INIT+SIPI directly inside
                // the kernel; check `native_run_eligibility()` cleanly.
                participant.leave_inactive();
                let mut vcpu = state.parked_vcpus[cpu_id]
                    .check_out()
                    .ok_or_else(|| Error::Emulator(format!("missing vCPU {cpu_id}")))?;
                let eligible = vcpu.native_run_eligibility()?.unwrap_or(false);
                drop(vcpu);
                participant.enter_inactive();
                if eligible {
                    state.online[cpu_id].store(true, Ordering::Release);
                    continue;
                }
            }
            wait_inactive(
                kick,
                kick_bits::IPI | kick_bits::WAKE,
                Duration::from_millis(if native_kvm_irqchip { 1 } else { 5 }),
            );
            continue;
        }

        // Enter active execution set and take exclusive stack ownership of `vcpu`.
        // An error below returns the vCPU to the VM before the thread leaves the
        // active set.
        participant.leave_inactive();
        let mut vcpu = state.parked_vcpus[cpu_id]
            .check_out()
            .ok_or_else(|| Error::Emulator(format!("missing vCPU {cpu_id}")))?;
        has_run = true;

        let mut sleep_limit = None;

        // Tight inner execution loop: zero mutexes while active & unquiesced!
        while !state.shutdown.load(Ordering::Acquire)
            && !state.quiesce.is_stop_requested()
            && state.online[cpu_id].load(Ordering::Acquire)
        {
            #[cfg(feature = "debug")]
            if state.gdb_stopped.load(Ordering::Acquire)
                || !state.gdb_allowed[cpu_id].load(Ordering::Acquire)
            {
                break;
            }
            kick.take(notifications);

            // Refresh timers/interrupts for this CPU.
            vcpu.poll_vm_clock()?;
            let _ = shared.service_local_x86_interrupts(cpu_id, &mut *vcpu)?;

            #[cfg(feature = "debug")]
            let precise_debug_step =
                vcpu.is_single_step() || state.gdb_has_watchpoints.load(Ordering::Acquire);
            #[cfg(not(feature = "debug"))]
            let precise_debug_step = false;

            let is_recorded = recording::is_active();
            let exit = if precise_debug_step && !is_recorded && vcpu.supports_stepping() {
                let exit = vcpu.step_insn()?;
                state.retired[cpu_id].fetch_add(1, Ordering::Relaxed);
                exit
            } else if vcpu.supports_stepping() {
                let budget = if precise_debug_step {
                    1
                } else {
                    shared.quantum
                };
                let observer = shared.observer.as_deref();
                let run = recording::run_budget(observer, &mut *vcpu, cpu_id, budget)?;
                state.retired[cpu_id].fetch_add(run.retired, Ordering::Relaxed);
                match run.stop {
                    RetirementStop::BudgetExhausted | RetirementStop::StateChange => None,
                    RetirementStop::Exit(exit) => Some(exit),
                    RetirementStop::Fault(err) => return Err(err),
                }
            } else if vcpu.supports_host_slices() {
                vcpu.run_host_slice(DEFAULT_HOST_SLICE)?
            } else {
                Some(vcpu.run()?)
            };

            // Complete the exit before other requests can end this loop. Nobody
            // else would, and the guest would miss a device access.
            let is_hlt = matches!(exit, Some(VcpuExit::Hlt));
            #[cfg(feature = "debug")]
            let has_exit = exit.is_some();
            let stop = match exit {
                Some(exit) => shared.handle_exit(cpu_id, &mut *vcpu, exit, state)?,
                None => false,
            };

            #[cfg(feature = "debug")]
            if state.gdb_has_watchpoints.load(Ordering::Acquire) {
                let mut records = Vec::new();
                vcpu.drain_mem_records(&mut records);
                let wp_hit = state
                    .gdb_watchpoints
                    .read()
                    .unwrap_or_else(|e| e.into_inner())
                    .match_records(&records);
                if let Some((kind, addr)) = wp_hit {
                    state.record_debug_stop(DebugStopEvent::Watchpoint {
                        cpu_id,
                        signal: 5,
                        kind,
                        addr,
                    });
                    break;
                }
            }

            #[cfg(feature = "debug")]
            if vcpu.is_single_step() && !has_exit {
                state.record_debug_stop(DebugStopEvent::Trap { cpu_id, signal: 5 });
                break;
            }

            // Fast-path direct IPI delivery (Fixed/NMI) without stopping the world;
            // wake coordinator only for INIT/SIPI/LowestPriority or AArch64 PSCI.
            if shared.deliver_fast_x86_ipis(cpu_id, &state.kicks)? {
                state.notify_coordinator();
                // Yield to let coordinator process INIT/SIPI quickly.
                break;
            }
            if let Some(ref cluster) = shared.arm_cluster {
                if cluster.has_pending_requests() {
                    state.notify_coordinator();
                    break;
                }
                if cluster.shutdown() {
                    state.request_shutdown();
                    break;
                }
            }
            if let Some(ref platform) = shared.riscv_platform {
                if platform.shutdown() {
                    state.request_shutdown();
                    break;
                }
            }

            if stop {
                break;
            }
            let is_called = kick.peek() & !left_to_vcpu != 0;
            if is_hlt && !shared.has_pending_x86_wake(cpu_id) && !is_called {
                sleep_limit = Some(idle::sleep_limit(&*vcpu, shared.software_apic(cpu_id))?);
                break;
            }
        }

        // Return `vcpu` to its handoff slot BEFORE stepping out of active set!
        drop(vcpu);
        participant.enter_inactive();

        if state.shutdown.load(Ordering::Acquire) {
            return Ok(());
        }

        if sleep_limit.is_some() && !state.quiesce.is_stop_requested() {
            kick.wait_until(
                kick_bits::IRQ
                    | kick_bits::IPI
                    | kick_bits::WAKE
                    | kick_bits::QUIESCE
                    | kick_bits::STOP,
                sleep_limit,
            );
        }
    }
}

fn coordinator_loop(vmm: &mut Vmm, console: &mut Console, state: &ParallelState) -> Result<()> {
    let count = state.parked_vcpus.len();
    #[cfg(feature = "debug")]
    let mut debugger_killed = false;
    while !state.shutdown.load(Ordering::Acquire) {
        #[cfg(feature = "debug")]
        vmm.debugger.ready()?;
        // 1. Poll host console input & hotkeys (Ctrl-A x / Ctrl-A s / SIGUSR1).
        loop {
            let (guest_bytes, action) = console.poll_batch();
            if !guest_bytes.is_empty() {
                vmm.deliver_console_input(&guest_bytes);
                if vmm.checkpoint_config.arch == ArchKind::X86_64 {
                    let _ = vmm.route_pc_interrupts();
                }
                // Wake online vCPUs immediately (IOAPIC/GIC may route UART IRQ to any CPU).
                for (idx, kick) in state.kicks.iter().enumerate() {
                    if state.online[idx].load(Ordering::Acquire) {
                        kick.raise(kick_bits::IRQ);
                    }
                }
            }
            match action {
                Some(ConsoleAction::Help) => eprint!("{}", ESCAPE_HELP),
                Some(ConsoleAction::Snapshot) => {
                    with_quiesced_vmm(vmm, state, count, |vmm| {
                        vmm.console_checkpoint();
                        Ok(())
                    })?;
                }
                Some(ConsoleAction::Quit) => {
                    info!("console quit requested (Ctrl-A x)");
                    recording::cancel();
                    state.request_shutdown();
                    return Ok(());
                }
                None => break,
            }
        }
        if QUIT_REQUEST.swap(false, Ordering::SeqCst) {
            info!("quit requested by the host");
            recording::cancel();
            state.request_shutdown();
            return Ok(());
        }
        if CHECKPOINT_SIGNAL.swap(false, Ordering::SeqCst) {
            with_quiesced_vmm(vmm, state, count, |vmm| {
                vmm.console_checkpoint();
                Ok(())
            })?;
        }
        if vmm.pc_powered_off() || vmm.vm.firmware_shutdown()? {
            #[cfg(feature = "debug")]
            if let Some(ref channels) = vmm.gdb_channels {
                let _ = channels.resp_tx.send(GdbResponse::Exited(0));
            }
            state.request_shutdown();
            return Ok(());
        }

        // 1b. Service GDB stops and incoming GDB RSP commands.
        #[cfg(feature = "debug")]
        {
            // First publish any worker-reported debug stops (breakpoints, single-steps, watchpoints).
            if state.gdb_non_stop.load(Ordering::Acquire) {
                // Non-stop: sibling vCPUs keep running.
                state.publish_debug_stops(vmm)?;
            } else if !state.debug_stops().is_empty() {
                // All-stop: quiesce all vCPUs before publishing the stop event.
                with_quiesced_vmm(vmm, state, count, |vmm| {
                    state.publish_debug_stops(vmm)?;
                    state.sync_debugger_from_vmm(vmm);
                    Ok(())
                })?;
            }

            // Drain any pending GDB commands from the RSP server.
            loop {
                let recv_res = match vmm.gdb_channels.as_ref() {
                    Some(ch) => ch.cmd_rx.try_recv(),
                    None => break,
                };
                match recv_res {
                    Ok(cmd) => {
                        if matches!(cmd, GdbCommand::Interrupt | GdbCommand::Attach) {
                            for kick in &state.kicks {
                                kick.raise(kick_bits::DEBUG);
                            }
                        }
                        let mut should_break = false;
                        with_quiesced_vmm(vmm, state, count, |vmm| {
                            // A vCPU can have stopped since the last look at
                            // the queue, and no vCPU runs here.
                            let is_answered = match cmd {
                                // The stop belongs to the connection that ends.
                                GdbCommand::Attach
                                | GdbCommand::Detach
                                | GdbCommand::ConnectionClosed => {
                                    state.debug_stops().clear();
                                    false
                                }
                                // The stop is the only answer to this command.
                                GdbCommand::Interrupt if !vmm.debugger.non_stop => {
                                    state.publish_debug_stops(vmm)?
                                }
                                _ => {
                                    state.publish_debug_stops(vmm)?;
                                    false
                                }
                            };
                            if !is_answered {
                                should_break = vmm.handle_gdb_command(cmd)? == Some(true);
                            }
                            state.sync_debugger_from_vmm(vmm);
                            Ok(())
                        })?;
                        if should_break {
                            debugger_killed = true;
                            state.request_shutdown();
                            return Ok(());
                        }
                        // Wake every vCPU that the debugger allows to run.
                        for idx in 0..count {
                            if !state.gdb_stopped.load(Ordering::Acquire)
                                && state.gdb_allowed[idx].load(Ordering::Acquire)
                            {
                                state.kicks[idx].raise(kick_bits::WAKE);
                            }
                        }
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        with_quiesced_vmm(vmm, state, count, |vmm| {
                            state.debug_stops().clear();
                            vmm.disconnect_debugger_transport()?;
                            state.sync_debugger_from_vmm(vmm);
                            Ok(())
                        })?;
                        for kick in &state.kicks {
                            kick.raise(kick_bits::WAKE);
                        }
                        break;
                    }
                }
            }
        }

        // 2. Poll platform timers (PIT, HPET, RTC) and route IOAPIC -> LAPIC.
        if vmm.checkpoint_config.arch == ArchKind::X86_64 {
            vmm.service_pc_pit()?;
            vmm.route_pc_interrupts()?;
        }

        // 3. Service any pending lifecycle/power transitions (INIT, SIPI, PSCI)
        // under QuiesceBarrier so all vCPUs are safely parked.
        let needs_power =
            state.coord_flag.swap(false, Ordering::AcqRel) || has_pending_lifecycle_work(vmm);
        if needs_power {
            let mut reset_shutdown = false;
            with_quiesced_vmm(vmm, state, count, |vmm| {
                if vmm.handle_pc_reset()? {
                    reset_shutdown = true;
                } else {
                    vmm.route_interprocessor_requests()?;
                }
                for idx in 0..count {
                    state.online[idx].store(vmm.coordinator.online[idx], Ordering::Release);
                }
                Ok(())
            })?;
            if reset_shutdown {
                state.request_shutdown();
                return Ok(());
            }
            // Wake every newly online vCPU.
            for idx in 0..count {
                if state.online[idx].load(Ordering::Acquire) {
                    state.kicks[idx].raise(kick_bits::IPI | kick_bits::WAKE);
                }
            }
        }

        // 4. Wait briefly for the next lifecycle signal or 1 ms timer/console tick.
        let guard = state.coord_mu.lock().unwrap_or_else(|e| e.into_inner());
        if !state.coord_flag.load(Ordering::Acquire) && !state.shutdown.load(Ordering::Acquire) {
            let _ = state
                .coord_cv
                .wait_timeout(guard, Duration::from_millis(1))
                .unwrap_or_else(|e| e.into_inner());
        }
    }
    #[cfg(feature = "debug")]
    if !debugger_killed && let Some(ref channels) = vmm.gdb_channels {
        let _ = channels.resp_tx.send(GdbResponse::Exited(0));
    }
    Ok(())
}

fn has_pending_lifecycle_work(vmm: &Vmm) -> bool {
    if vmm
        .pc_devices
        .as_ref()
        .is_some_and(|pc| pc.has_pending_reset())
    {
        return true;
    }
    if vmm.checkpoint_config.arch == ArchKind::X86_64 && !vmm.vm.uses_native_x86_irqchip() {
        for apic in &vmm.local_apics {
            if let Ok(guard) = apic.lock() {
                if guard.has_pending_ipi() {
                    return true;
                }
            }
        }
    }
    if vmm.checkpoint_config.arch == ArchKind::Aarch64 {
        if let Some(cluster) = vmm.arm_cluster() {
            if cluster.has_pending_requests() {
                return true;
            }
        }
    }
    false
}

/// Pause all vCPU workers at their [`QuiesceBarrier`] safepoint, flush
/// [`AsyncIoPool`], temporarily restore `vmm.vcpus`, run `op`, then hand the
/// vCPUs back and release all workers.
fn with_quiesced_vmm(
    vmm: &mut Vmm,
    state: &ParallelState,
    count: usize,
    op: impl FnOnce(&mut Vmm) -> Result<()>,
) -> Result<()> {
    let _guard = state.quiesce.enter_stop_the_world();
    vmm.io_pool.flush();

    vmm.vcpus.clear();
    let mut missing = None;
    for idx in 0..count {
        let Some(cpu) = state.parked_vcpus[idx].take() else {
            missing = Some(idx);
            break;
        };
        vmm.vcpus.push(cpu);
        vmm.coordinator.online[idx] = state.online[idx].load(Ordering::Acquire);
    }

    let result = match missing {
        None => op(vmm),
        Some(idx) => Err(Error::Emulator(format!("quiesced vCPU {idx} missing"))),
    };

    let returned = std::mem::take(&mut vmm.vcpus);
    for (slot, cpu) in state.parked_vcpus.iter().zip(returned) {
        slot.put(cpu);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_worker_drains_psci_wake_without_consuming_control_requests() {
        let kick = VcpuKick::new();
        let notifications = worker_notifications(ArchKind::Aarch64, BackendKind::Emulator);
        kick.raise(kick_bits::IPI | kick_bits::WAKE);
        kick.take(notifications);
        assert!(!kick.is_pending());

        let control = kick_bits::STOP | kick_bits::QUIESCE | kick_bits::SIGNAL;
        kick.raise(control | kick_bits::IRQ | kick_bits::IPI);
        kick.take(notifications);
        assert_eq!(kick.peek(), control);
    }

    #[test]
    fn online_worker_leaves_changed_code_to_software_x86_vcpus() {
        let code = kick_bits::SMC | kick_bits::TLB;
        for (arch, backend, left) in [
            (ArchKind::X86_64, BackendKind::Emulator, code),
            (ArchKind::X86_64, BackendKind::Kvm, 0),
            (ArchKind::Riscv64, BackendKind::Emulator, 0),
        ] {
            let kick = VcpuKick::new();
            kick.raise(code | kick_bits::IRQ | kick_bits::STORES);
            kick.take(worker_notifications(arch, backend));
            assert_eq!(kick.peek(), left, "{arch:?} {backend:?}");
        }
    }

    #[test]
    fn inactive_worker_acknowledges_quiescence_and_preserves_stop() {
        let barrier = Arc::new(QuiesceBarrier::new());
        let kick = Arc::new(VcpuKick::new());
        let mut participant = barrier.register(kick.clone());
        participant.enter_inactive();
        for wake in [kick_bits::IPI, kick_bits::DEBUG] {
            let guard = barrier.enter_stop_the_world();
            assert_ne!(kick.peek() & kick_bits::QUIESCE, 0);
            wait_inactive(&kick, wake | kick_bits::WAKE, Duration::ZERO);
            assert!(!kick.is_pending());
            assert!(barrier.is_stop_requested());
            drop(guard);
            kick.raise(wake | kick_bits::WAKE | kick_bits::STOP);
            wait_inactive(&kick, wake | kick_bits::WAKE, Duration::ZERO);
            assert_eq!(kick.take_all(), kick_bits::STOP);
        }
        participant.leave_inactive();
    }
}
