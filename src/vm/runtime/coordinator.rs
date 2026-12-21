//! CPU selection, bounded native rounds and architectural secondary startup.
use super::*;
use crate::vm::snapshot::PendingIpiDelivery;
use crate::vm::timing::ClockMode;
use crate::vm::vcpu::{ClockIdle, DEFAULT_HOST_SLICE, DEFAULT_RETIREMENT_QUANTUM, RetirementStop};
use std::collections::VecDeque;

// A vCPU that reaches a device exit waits for its round peers. Bound that
// delay independently of the single-vCPU host slice to keep x86 PIO responsive.
const PARALLEL_X86_HOST_SLICE: std::time::Duration = std::time::Duration::from_millis(1);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExecutionCoordinator {
    pub(super) cursor: usize,
    pub(super) retired: u64,
    pub(super) online: Vec<bool>,
    pub(super) pending_ipi: Option<PendingIpiDelivery>,
}

#[derive(Debug)]
pub(super) struct ExecutionTurn {
    pub(super) cpu_index: usize,
    pub(super) exit: VcpuExit,
    #[cfg(feature = "debug")]
    pub(super) debug_step_completed: bool,
}

pub(super) struct PendingHostTurn {
    cpu_index: usize,
    pending_irq: bool,
    pending_nmi: bool,
}

impl ExecutionCoordinator {
    pub(super) fn new(count: usize) -> Self {
        let mut online = vec![false; count];
        if let Some(bsp) = online.first_mut() {
            *bsp = true;
        }
        Self {
            cursor: 0,
            retired: 0,
            online,
            pending_ipi: None,
        }
    }

    fn next(&mut self) -> Option<usize> {
        let count = self.online.len();
        for _ in 0..count {
            let index = self.cursor;
            self.cursor = (index + 1) % count;
            if self.online[index] {
                return Some(index);
            }
        }
        None
    }
}

impl Vmm {
    fn advance_idle_clock(&mut self) -> Result<()> {
        let mut earliest = None;
        for (index, online) in self.coordinator.online.iter().enumerate() {
            if !online {
                continue;
            }
            #[cfg(feature = "debug")]
            if !self.debugger_allows_cpu(index) {
                continue;
            }
            match self.vcpus[index].clock_idle()? {
                ClockIdle::Runnable => return Ok(()),
                ClockIdle::Waiting {
                    timer_delay_quanta: Some(delay),
                } => {
                    earliest = Some(earliest.map_or(delay, |previous: u128| previous.min(delay)));
                }
                ClockIdle::Waiting {
                    timer_delay_quanta: None,
                } => (),
            }
        }
        if let Some(delay) = earliest {
            self.timing_context.advance_idle(delay)?;
            self.poll_vm_clocks()?;
        }
        Ok(())
    }

    pub(super) fn poll_vm_clocks(&mut self) -> Result<()> {
        if !matches!(
            self.checkpoint_config.arch,
            ArchKind::Aarch64 | ArchKind::Riscv64 | ArchKind::X86_64
        ) {
            return Ok(());
        }
        for (cpu, online) in self.vcpus.iter_mut().zip(&self.coordinator.online) {
            if *online {
                cpu.poll_vm_clock()?;
            }
        }
        Ok(())
    }

    pub(super) fn capture_execution_state(&self) -> Result<crate::vm::snapshot::ExecutionSnapshot> {
        #[cfg(feature = "debug")]
        self.debugger.ready()?;
        let now = crate::host::time::Instant::now();
        let mut local_apics = Vec::with_capacity(self.local_apics.len());
        for controller in &self.local_apics {
            local_apics.push(
                controller
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                    .checkpoint_at(now),
            );
        }
        Ok(crate::vm::snapshot::ExecutionSnapshot {
            cursor: self.coordinator.cursor,
            retired: self.coordinator.retired,
            last_snapshot_insn: self
                .snapshot_config
                .as_ref()
                .map(|_| self.last_snapshot_insn),
            online: self.coordinator.online.clone(),
            pending_ipi: self.coordinator.pending_ipi.clone(),
            local_apics,
            pc: self
                .pc_devices
                .as_ref()
                .map(|devices| devices.checkpoint_with(|pc, _| Ok(pc)))
                .transpose()?,
            pl011: self
                .pl011
                .as_ref()
                .map(|uart| {
                    uart.lock()
                        .map_err(|_| Error::Emulator("PL011 lock poisoned".into()))?
                        .checkpoint()
                })
                .transpose()?,
            riscv_platform: self
                .vm
                .as_any()
                .downcast_ref::<crate::backend::emulator::EmulatorVm>()
                .and_then(|vm| vm.riscv_platform())
                .map(|platform| platform.checkpoint())
                .transpose()?
                .flatten(),
            arm_cluster: self
                .vm
                .as_any()
                .downcast_ref::<crate::backend::emulator::EmulatorVm>()
                .and_then(|vm| vm.arm_cluster())
                .map(|cluster| cluster.checkpoint())
                .transpose()?,
        })
    }

    /// The software coordinator drains platform requests before entering
    /// another CPU, at instruction boundaries for queued requests.
    pub(super) fn execute_turn(&mut self) -> Result<Option<ExecutionTurn>> {
        #[cfg(feature = "debug")]
        self.debugger.ready()?;
        let mut snapshot_at = self.next_snapshot_insn();
        if snapshot_at.is_some_and(|next| next <= self.coordinator.retired)
            && self.vcpus.iter().all(|cpu| cpu.supports_stepping())
        {
            // Retry an already-due software capture before advancing its
            // cursor. Native snapshots still follow exit completion.
            return Ok(None);
        }
        let _timing = self.timing_context.enter();
        self.resume_intel_checkpoint_clock()?;
        self.route_interprocessor_requests()?;
        self.poll_vm_clocks()?;
        if self.timing_context.mode() == ClockMode::RetiredWithIdle {
            self.advance_idle_clock()?;
        }
        let mut selected = None;
        for _ in 0..self.vcpus.len() {
            let Some(index) = self.coordinator.next() else {
                break;
            };
            #[cfg(feature = "debug")]
            if !self.debugger_allows_cpu(index) {
                continue;
            }
            selected = Some(index);
            break;
        }
        let Some(index) = selected else {
            self.service_pc_pit()?;
            return Ok(None);
        };
        #[cfg(feature = "debug")]
        {
            self.debugger.last_cpu = index;
        }
        let retired_pc = self.uses_retired_pc_interrupt_timing();
        if self.checkpoint_config.arch == ArchKind::X86_64 && !retired_pc {
            // A wall-clock turn services the selected CPU at entry. Polling
            // every CPU could stack two events before one CPU executes.
            self.service_pc_interrupts(index)?;
        }
        if !self.vcpus[index].supports_stepping() {
            if let Some(kick) = self.vcpu_kicks.get(index) {
                kick.take(crate::vm::sync::kick_bits::RUN_NOTIFICATIONS);
            }
            // Native host yields carry no architectural exit or retirement.
            // Backends opt in separately; legacy entry remains unchanged for
            // those which do not implement this contract.
            let exit = if self.vcpus[index].supports_host_slices() {
                let limit = self.host_slice_limit()?;
                let (pending_irq, pending_nmi) = self.intel_hvf_events_waiting(index)?;
                self.vcpus[index].run_coordinated_host_slice_with_events(
                    limit,
                    pending_irq,
                    pending_nmi,
                )?
            } else {
                Some(self.vcpus[index].run()?)
            };
            self.route_interprocessor_requests()?;
            self.poll_vm_clocks()?;
            if !self.coordinator.online[index] {
                return Ok(None);
            }
            return Ok(exit.map(|exit| ExecutionTurn {
                cpu_index: index,
                exit,
                #[cfg(feature = "debug")]
                debug_step_completed: false,
            }));
        }
        // RV64 refreshes the executing hart's CLINT/PLIC inputs on each step.
        // Peer inputs only need publication at the frontier of each batch.
        // Wall-clock software x86-64 similarly batches up to the retirement
        // quantum (unlocking bounded native JIT in `run_retirement_budget`)
        // while keeping retired-clock PC interrupt timing and GDB single-step
        // exact at instruction granularity.
        let batch_riscv = self.checkpoint_config.arch == ArchKind::Riscv64
            && self
                .vm
                .as_any()
                .downcast_ref::<crate::backend::emulator::EmulatorVm>()
                .is_some_and(crate::backend::emulator::EmulatorVm::boots_all_riscv_harts);
        #[cfg(feature = "debug")]
        let x86_single_step = self.vcpus[index].is_single_step();
        #[cfg(not(feature = "debug"))]
        let x86_single_step = false;
        #[cfg(feature = "debug")]
        let has_gdb = self.gdb_channels.is_some();
        #[cfg(not(feature = "debug"))]
        let has_gdb = false;
        // Single-vCPU wall-clock x86-64 without scheduled snapshots, retired-clock
        // timing, or an attached debugger runs directly through `VCpu::run()`,
        // unlocking lift-through-calls, multi-hop native region chaining, and
        // full ~1 ms wall-clock slices without 1,000-instruction coordinator
        // roundtrips. Multi-vCPU, snapshot-at, retired-clock, and debug runs
        // keep exact per-quantum `run_retirement_budget` accounting below.
        if self.vcpus.len() == 1
            && self.checkpoint_config.arch == ArchKind::X86_64
            && self.timing_context.mode() == ClockMode::Wall
            && !retired_pc
            && self.snapshot_config.is_none()
            && !x86_single_step
            && !has_gdb
        {
            if let Some(kick) = self.vcpu_kicks.get(index) {
                kick.take(crate::vm::sync::kick_bits::RUN_NOTIFICATIONS);
            }
            let before = self.vcpus[index].instruction_count();
            let exit = self.vcpus[index].run()?;
            let delta = self.vcpus[index].instruction_count().wrapping_sub(before);
            self.coordinator.retired = self.coordinator.retired.wrapping_add(delta);
            let staged_port_io = match &exit {
                VcpuExit::IoOut { port, data } => {
                    self.vcpus[index].stage_software_port_output(*port, data)
                }
                VcpuExit::IoIn { .. } | VcpuExit::IoInString { .. } => {
                    self.vcpus[index].pending_software_port_io()?.is_some()
                }
                _ => false,
            };
            if !staged_port_io {
                self.route_interprocessor_requests()?;
                self.poll_vm_clocks()?;
                if !self.coordinator.online[index] {
                    return Ok(None);
                }
            }
            return Ok(Some(ExecutionTurn {
                cpu_index: index,
                exit,
                #[cfg(feature = "debug")]
                debug_step_completed: false,
            }));
        }
        let batch_x86 =
            self.checkpoint_config.arch == ArchKind::X86_64 && !retired_pc && !x86_single_step;
        let batch_aarch64 = self.checkpoint_config.arch == ArchKind::Aarch64
            && self.timing_context.mode() == ClockMode::Wall
            && !x86_single_step
            && !has_gdb;
        // S3C64xx timers and IRQs are sampled by the vCPU itself. A single
        // wall-clock vCPU owns RAM and device execution for the turn; debugger
        // and checkpoint modes retain instruction-granular coordinator polling.
        let batch_armv6 = self.checkpoint_config.arch == ArchKind::Armv7a
            && self.vcpus.len() == 1
            && self.timing_context.mode() == ClockMode::Wall
            && self.snapshot_config.is_none()
            && !x86_single_step
            && !has_gdb
            && self
                .vm
                .as_any()
                .downcast_ref::<crate::backend::emulator::EmulatorVm>()
                .is_some_and(crate::backend::emulator::EmulatorVm::supports_coordinated_armv6_jit);
        let mut remaining = DEFAULT_RETIREMENT_QUANTUM;
        while remaining > 0 {
            let budget = if batch_riscv || batch_x86 || batch_aarch64 || batch_armv6 {
                let before_wrap = (u64::MAX - self.coordinator.retired).saturating_add(1);
                let before_snapshot =
                    snapshot_at.map_or(u64::MAX, |next| next - self.coordinator.retired);
                remaining.min(before_wrap).min(before_snapshot)
            } else {
                1
            };
            if retired_pc {
                self.service_pc_interrupts(index)?;
            }
            // Drain transient cross-vCPU notifications (IRQ/IPI/WAKE/TLB/SMC)
            // before entering the vCPU in single-threaded / deterministic mode
            // so sticky bits from prior turns do not break JIT chains or starve
            // newly started secondary CPUs (e.g. PSCI CPU_ON / IOAPIC / SBI).
            if let Some(kick) = self.vcpu_kicks.get(index) {
                kick.take(crate::vm::sync::kick_bits::RUN_NOTIFICATIONS);
            }
            let result = self.vcpus[index].run_retirement_budget(budget)?;
            let (retired, wrapped) = self.coordinator.retired.overflowing_add(result.retired);
            self.coordinator.retired = retired;
            if wrapped {
                self.last_snapshot_insn = 0;
                snapshot_at = self.next_snapshot_insn();
            }
            let staged_port_io = match &result.stop {
                RetirementStop::Exit(VcpuExit::IoOut { port, data }) => {
                    self.vcpus[index].stage_software_port_output(*port, data)
                }
                RetirementStop::Exit(VcpuExit::IoIn { .. } | VcpuExit::IoInString { .. }) => {
                    self.vcpus[index].pending_software_port_io()?.is_some()
                }
                _ => false,
            };
            if !staged_port_io {
                self.route_interprocessor_requests()?;
                self.poll_vm_clocks()?;
                if !self.coordinator.online[index] {
                    return Ok(None);
                }
            }
            match result.stop {
                RetirementStop::BudgetExhausted
                    if snapshot_at.is_some_and(|next| retired >= next) =>
                {
                    // Save at a scheduling boundary. The recorded cursor is
                    // the next hart for both the live VM and the restored VM.
                    return Ok(None);
                }
                RetirementStop::BudgetExhausted => remaining -= budget,
                RetirementStop::Exit(exit) => {
                    return Ok(Some(ExecutionTurn {
                        cpu_index: index,
                        exit,
                        #[cfg(feature = "debug")]
                        debug_step_completed: result.retired != 0
                            && self.vcpus[index].is_single_step(),
                    }));
                }
                RetirementStop::StateChange => return Ok(None),
                RetirementStop::Fault(error) => return Err(error),
            }
        }
        Ok(None)
    }

    /// Let native owners run all online CPUs during each bounded round.
    /// Dispatch devices and observe stopped state only after every posted
    /// request has been collected, including after a partial posting failure.
    pub(super) fn execute_native_round(
        &mut self,
        turns: &mut Vec<ExecutionTurn>,
        pending: &mut Vec<PendingHostTurn>,
    ) -> Result<()> {
        self.resume_intel_checkpoint_clock()?;
        self.route_interprocessor_requests()?;
        self.poll_vm_clocks()?;
        let count = self.vcpus.len();
        let cursor = self.coordinator.cursor;
        pending.extend(
            (0..count)
                .map(|offset| (offset + cursor) % count)
                .filter(|&index| self.coordinator.online[index])
                .map(|cpu_index| PendingHostTurn {
                    cpu_index,
                    pending_irq: false,
                    pending_nmi: false,
                }),
        );
        if pending.is_empty() {
            self.service_pc_pit()?;
            return Ok(());
        }
        for turn in pending.iter_mut() {
            self.service_pc_interrupts(turn.cpu_index)?;
            (turn.pending_irq, turn.pending_nmi) = self.intel_hvf_events_waiting(turn.cpu_index)?;
        }
        let limit = self.host_slice_limit()?;
        let limit = if self.checkpoint_config.arch == ArchKind::X86_64 {
            limit.min(PARALLEL_X86_HOST_SLICE)
        } else {
            limit
        };
        self.coordinator.cursor = (cursor + 1) % count;
        let mut error = None;
        let mut posted = 0;
        for turn in pending.iter() {
            if let Some(kick) = self.vcpu_kicks.get(turn.cpu_index) {
                kick.take(crate::vm::sync::kick_bits::RUN_NOTIFICATIONS);
            }
            match self.vcpus[turn.cpu_index].post_coordinated_host_slice(
                limit,
                turn.pending_irq,
                turn.pending_nmi,
            ) {
                Ok(()) => posted += 1,
                Err(cause) => {
                    error = Some(cause);
                    break;
                }
            }
        }
        pending.truncate(posted);
        for PendingHostTurn { cpu_index, .. } in pending.drain(..) {
            match self.vcpus[cpu_index].collect_host_slice() {
                Ok(Some(exit)) => turns.push(ExecutionTurn {
                    cpu_index,
                    exit,
                    #[cfg(feature = "debug")]
                    debug_step_completed: false,
                }),
                Ok(None) => (),
                Err(cause) => {
                    error.get_or_insert(cause);
                }
            }
        }
        if let Some(cause) = error {
            return Err(cause);
        }
        Ok(())
    }

    fn host_slice_limit(&self) -> Result<std::time::Duration> {
        #[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
        if self.vm.uses_native_x86_irqchip() {
            let pit = self
                .pit
                .lock()
                .map_err(|_| Error::Emulator("PIT deadline lock poisoned".into()))?;
            if let Some(deadline) = pit.next_irq_nanos() {
                let now = self.timing_context.elapsed_nanos();
                // Let KVM execute even when the guest's PIT divisor is shorter
                // than a host entry. Such edges can coalesce at the PIC.
                let delay = std::time::Duration::from_nanos(deadline.saturating_sub(now));
                return Ok(delay.clamp(std::time::Duration::from_micros(100), DEFAULT_HOST_SLICE));
            }
        }
        Ok(DEFAULT_HOST_SLICE)
    }

    pub(super) fn route_interprocessor_requests(&mut self) -> Result<()> {
        if self.checkpoint_config.arch == ArchKind::Aarch64 {
            for request in self.vm.take_cpu_power_requests()? {
                match request {
                    crate::vm::vcpu::CpuPowerRequest::Start {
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
                    crate::vm::vcpu::CpuPowerRequest::Off { cpu_id } => {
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
            return Ok(());
        }
        if self.checkpoint_config.arch != ArchKind::X86_64 {
            return Ok(());
        }
        self.route_pc_interrupts()?;
        for (index, cpu) in self.vcpus.iter_mut().enumerate() {
            if let Some(eligible) = cpu.native_run_eligibility()? {
                self.coordinator.online[index] = eligible;
            }
        }
        if !self.resume_ipi_delivery()? {
            return Ok(());
        }
        for source in 0..self.local_apics.len() {
            loop {
                let request = self.local_apics[source]
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                    .take_pending_ipi();
                let Some(request) = request else {
                    break;
                };
                self.coordinator.pending_ipi = Some(PendingIpiDelivery {
                    source: source as u8,
                    request,
                    remaining: None,
                });
                if !self.resume_ipi_delivery()? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    fn ipi_targets(&self, source: usize, target: &IpiTarget) -> Result<Vec<usize>> {
        let mut targets = Vec::new();
        for (index, controller) in self.local_apics.iter().enumerate() {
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
                        logical_id & 0xf0 == destination & 0xf0
                            && logical_id & destination & 0x0f != 0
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

    fn resolve_ipi_targets(&self, source: usize, request: &IpiRequest) -> Result<VecDeque<u8>> {
        let mut targets = self.ipi_targets(source, request.target())?;
        if matches!(request, IpiRequest::LowestPriority { .. }) {
            let mut lowest = None;
            for index in targets {
                if !self.coordinator.online[index] {
                    continue;
                }
                let lapic = self.local_apics[index]
                    .lock()
                    .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?;
                if !lapic.is_enabled() {
                    continue;
                }
                let priority = lapic.read_register(0xa0) & 0xff;
                let key = (priority, lapic.apic_id(), index);
                if lowest.is_none_or(|previous| key < previous) {
                    lowest = Some(key);
                }
            }
            targets = lowest.into_iter().map(|(_, _, index)| index).collect();
        }
        Ok(targets.into_iter().map(|index| index as u8).collect())
    }

    /// Return whether there is room to admit the next IPI in delivery order.
    fn resume_ipi_delivery(&mut self) -> Result<bool> {
        let Some(mut delivery) = self.coordinator.pending_ipi.take() else {
            return Ok(true);
        };
        let result = self.apply_ipi_delivery(&mut delivery);
        let complete = delivery
            .remaining
            .as_ref()
            .is_some_and(|targets| targets.is_empty());
        if !complete {
            self.coordinator.pending_ipi = Some(delivery);
        }
        result.map(|()| complete)
    }

    fn apply_ipi_delivery(&mut self, delivery: &mut PendingIpiDelivery) -> Result<()> {
        if delivery.remaining.is_none() {
            delivery.remaining =
                Some(self.resolve_ipi_targets(usize::from(delivery.source), &delivery.request)?);
        }
        let remaining = delivery.remaining.as_mut().unwrap();
        while let Some(index) = remaining.front().copied().map(usize::from) {
            match &delivery.request {
                IpiRequest::Fixed { vector, .. } | IpiRequest::LowestPriority { vector, .. } => {
                    self.local_apics[index]
                        .lock()
                        .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                        .receive_fixed_interrupt(*vector);
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(crate::vm::sync::kick_bits::IRQ);
                    }
                }
                IpiRequest::Nmi { .. } => {
                    self.local_apics[index]
                        .lock()
                        .map_err(|_| Error::Emulator("local APIC lock poisoned".into()))?
                        .set_pending_nmi();
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(crate::vm::sync::kick_bits::IPI);
                    }
                }
                IpiRequest::Init { .. } => {
                    // Intel HVF reports these retained exits without changing
                    // owner state. INIT would discard the exit. A debugger can
                    // keep its owner stopped while allowing a peer to run.
                    if self.backend_kind == BackendKind::Hvf
                        && self.vcpus[index].resume_native_device_io()?.is_some()
                    {
                        return Ok(());
                    }
                    self.initialize_x86_cpu(index)?;
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(crate::vm::sync::kick_bits::IPI);
                    }
                }
                IpiRequest::Sipi { vector, .. } => {
                    self.start_x86_cpu(index, *vector)?;
                    if let Some(kick) = self.vcpus[index].kick_handle() {
                        kick.raise(
                            crate::vm::sync::kick_bits::IPI | crate::vm::sync::kick_bits::WAKE,
                        );
                    }
                }
                IpiRequest::Smi { .. } => {
                    // Unsupported delivery is terminal, as it was before retries.
                    remaining.clear();
                    return Err(Error::Emulator(
                        "interprocessor SMI requires an implemented SMM entry contract".into(),
                    ));
                }
            }
            remaining.pop_front();
        }
        Ok(())
    }

    fn initialize_x86_cpu(&mut self, index: usize) -> Result<()> {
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

    fn start_x86_cpu(&mut self, index: usize, vector: u8) -> Result<()> {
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
