//! The architecture-neutral [`VCpu`] interface of the x86-64 software vCPU.

use super::*;
use rax_contracts::OwnerChanges;
use rax_core::attempt::{Domain, Frame};
use rax_memory::log::AccessLog;

impl X86_64Vcpu {
    /// Replace the registers of [`CpuState`].
    fn apply_public_state(&mut self, state: &CpuState) -> Result<()> {
        let CpuState::X86_64(state) = state else {
            return Err(Error::Emulator(
                "expected x86_64 state for x86_64 vCPU".to_string(),
            ));
        };
        if state.sregs.cr8 > 15 {
            return Err(Error::InvalidConfig("invalid CR8 priority class".into()));
        }
        self.mmu.import_cr8(state.sregs.cr8)?;
        self.regs = state.regs.clone();
        self.sregs = state.sregs.clone();
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        // `state.regs.rflags` is the architectural value (`get_state`
        // materializes pending flags); flags still derived lazily from an
        // earlier ALU result would otherwise override it. A snapshot restore
        // reinstates its saved lazy flags with `set_emulator_state` afterwards.
        self.lazy_flags = Default::default();
        self.jit_vsib_resume_pc = None;
        // External state injection is a serializing boundary and does not carry
        // the emulator-private STI/MOV-SS interrupt shadow.
        self.interrupt_inhibit = false;
        Ok(())
    }

    fn install_port_input(
        &mut self,
        target: &IoInTarget,
        size: u8,
        reply: &mut PortInputReply,
    ) -> Result<()> {
        let width = usize::from(size);
        let value = |bytes: &[u8]| {
            let mut raw = [0; 4];
            raw[..width].copy_from_slice(bytes);
            u64::from(u32::from_le_bytes(raw))
        };
        match *target {
            IoInTarget::Reg => {
                let preserve = match size {
                    1 => !0xffu64,
                    2 => !0xffffu64,
                    _ => 0, // IN EAX clears the high half of RAX.
                };
                self.regs.rax = self.regs.rax & preserve | value(&reply.bytes);
            }
            IoInTarget::Mem { addr } => {
                while (reply.written as usize) < reply.bytes.len() {
                    let offset = reply.written as usize;
                    let mut written = offset % width;
                    let start = offset - written;
                    let address = addr.wrapping_add(start as u64);
                    let bytes = &reply.bytes[start..start + width];
                    if (address & 0xfff) + u64::from(size) <= 0x1000 {
                        self.write_mem(address, value(bytes), size)?;
                        reply.written = (start + width) as u32;
                    } else {
                        let result =
                            self.mmu
                                .write_with_progress(address, bytes, &self.sregs, &mut written);
                        reply.written = (start + written) as u32;
                        result?;
                        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
                        self.push_jit_mem_trace((1, address, size, value(bytes)));
                    }
                }
            }
        }
        Ok(())
    }

    fn admit_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
        machine: bool,
    ) -> Result<()> {
        self.validate_checkpoint_state(state, emulator)?;
        if let Some(context) = context {
            if context.kind != rax_contracts::backend_context::X86_64_CONTEXT {
                return Err(Error::InvalidConfig(
                    "checkpoint context producer differs from software x86".into(),
                ));
            }
            self.validate_context_projection(state, emulator, &context.data, machine)?;
        } else if machine && self.pending_software_port_io()?.is_some() {
            return Err(Error::InvalidConfig(
                "cannot apply a public CPU projection to a vCPU with pending port I/O".into(),
            ));
        }
        Ok(())
    }
}

impl VCpu for X86_64Vcpu {
    fn required_private_checkpoint_kind(&self) -> Option<u32> {
        Some(rax_contracts::backend_context::X86_64_CONTEXT)
    }

    fn is_bootstrap_processor(&self) -> Result<bool> {
        Ok(self.apic_base & crate::identity::APIC_BASE_BSP != 0)
    }
    fn run(&mut self) -> Result<VcpuExit> {
        self.owner_may_store();
        let exit = self.run_loop();
        self.owner_may_store();
        exit
    }

    fn kick_handle(&self) -> Option<std::sync::Arc<rax_core::sync::VcpuKick>> {
        Some(self.kick.clone())
    }

    fn get_state(&self) -> Result<CpuState> {
        // Compute materialized rflags without modifying self
        let rflags = self.compute_materialized_rflags();
        let mut regs = self.regs.clone();
        regs.rflags = rflags;
        let mut sregs = self.sregs.clone();
        sregs.cr8 = u64::from(self.mmu.task_priority()? >> 4);
        Ok(CpuState::X86_64(X86_64CpuState { regs, sregs }))
    }

    fn validate_checkpoint_state(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
    ) -> Result<()> {
        let CpuState::X86_64(state) = state else {
            return Err(Error::Emulator(
                "expected x86_64 state for x86_64 vCPU".to_string(),
            ));
        };
        if state.sregs.cr8 > 15 {
            return Err(Error::InvalidConfig("invalid CR8 priority class".into()));
        }
        Self::validate_emulator_state(emulator)
    }

    fn capture_backend_context(
        &self,
    ) -> Result<Option<rax_contracts::backend_context::BackendContext>> {
        Ok(Some(rax_contracts::backend_context::BackendContext {
            kind: rax_contracts::backend_context::X86_64_CONTEXT,
            data: self.save_context()?,
        }))
    }

    fn capture_checkpoint_resources(
        &self,
    ) -> Result<Vec<rax_checkpoint::resources::CheckpointResource>> {
        self.checkpoint_media()
    }

    fn x86_configuration(&self) -> Option<crate::X86_64Config> {
        Some(X86_64Vcpu::x86_configuration(self))
    }

    fn set_x86_configuration(&mut self, config: crate::X86_64Config) -> Result<()> {
        X86_64Vcpu::set_x86_configuration(self, config)
    }

    fn checkpoint_resource_references(
        &self,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<Vec<rax_checkpoint::resources::ResourceKey>> {
        match context {
            None => Ok(Vec::new()),
            Some(context) if context.kind == rax_contracts::backend_context::X86_64_CONTEXT => {
                self.context_resource_references(&context.data)
            }
            Some(_) => Err(Error::InvalidConfig(
                "checkpoint context producer differs from software x86".into(),
            )),
        }
    }

    fn validate_checkpoint_context(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.admit_checkpoint_context(state, emulator, context, false)
    }

    fn validate_checkpoint_for_machine(
        &self,
        _config: &rax_config::CheckpointConfig,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.admit_checkpoint_context(state, emulator, context, true)
    }

    fn prepare_checkpoint_replacement(
        &self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
        resources: &rax_checkpoint::resources::PreparedResources,
    ) -> Result<Option<Box<dyn VCpu>>> {
        self.validate_checkpoint_context(state, emulator, context)?;
        context
            .map(|context| {
                self.prepare_context(&context.data, resources)
                    .map(|cpu| Box::new(cpu) as Box<dyn VCpu>)
            })
            .transpose()
    }

    fn restore_checkpoint_context(
        &mut self,
        state: &CpuState,
        emulator: &rax_state::x86_64::emulator::EmulatorState,
        context: Option<&rax_contracts::backend_context::BackendContext>,
    ) -> Result<()> {
        self.validate_checkpoint_context(state, emulator, context)?;
        if let Some(context) = context {
            self.restore_context(&context.data)
        } else {
            self.set_state(state)?;
            self.set_emulator_state(emulator)
        }
    }

    fn checkpoint_memory_replaced(&mut self) {
        self.mmu.flush_tlb();
        self.invalidate_translation_dependent_caches();
    }

    fn set_state(&mut self, state: &CpuState) -> Result<()> {
        self.apply_public_state(state)?;
        // Injecting CPU state is a serializing event: drop the decode cache so we
        // re-decode from (possibly externally rewritten) code memory. Not hot -
        // set_state is only called at init and snapshot restore, never in run().
        self.invalidate_translation_dependent_caches();
        Ok(())
    }

    /// An embedder writes registers in front of each guest function that it
    /// calls. General registers, RIP, RFLAGS and the bases of FS and GS change
    /// during a run as well, so that decoded and native code stays valid. The
    /// embedder can have replaced the code, which is compared then.
    fn update_state(&mut self, state: &CpuState) -> Result<()> {
        let mut before = self.sregs.clone();
        self.apply_public_state(state)?;
        before.cr8 = self.sregs.cr8;
        before.fs.base = self.sregs.fs.base;
        before.gs.base = self.sregs.gs.base;
        if before == self.sregs {
            self.owner_may_store();
            self.serialize_instructions();
        } else {
            self.invalidate_translation_dependent_caches();
        }
        Ok(())
    }

    fn run_retirement_budget(&mut self, budget: u64) -> Result<rax_contracts::RetirementRun> {
        self.owner_may_store();
        self.mmu.begin_user_run();
        let run = self.run_retirement_budget_inner(budget);
        self.owner_may_store();
        run
    }

    fn run_retirement_budget_until(
        &mut self,
        budget: u64,
        stops: &Arc<StopRanges>,
    ) -> Result<rax_contracts::RetirementRun> {
        let is_native = budget > 1 && self.has_flat_code() && self.jit_pc_bounds.is_none();
        let Some(gap) = stops.gap_around(self.regs.rip).filter(|_| is_native) else {
            return rax_contracts::budget::run_until(self, budget, stops);
        };
        // The run does not leave the addresses between two stops.
        self.jit_pc_bounds = (!stops.is_empty()).then_some(gap);
        let run = self.run_retirement_budget(budget);
        self.jit_pc_bounds = None;
        run
    }

    fn step_insn(&mut self) -> Result<Option<VcpuExit>> {
        if let Some(exit) = self.jit_callout_exit.take() {
            return Ok(Some(exit));
        }
        #[cfg(feature = "debug")]
        if !self.single_step && !self.halted {
            if let Some(addr) = self.debug_breakpoint_at_current_rip() {
                return Ok(Some(VcpuExit::GdbBreakpoint { addr }));
            }
        }
        #[cfg(feature = "debug")]
        let before = self.insn_count;
        let exit = self.step_with_faults()?;
        #[cfg(feature = "debug")]
        if self.single_step && exit.is_none() && self.insn_count != before {
            return Ok(Some(VcpuExit::GdbStep));
        }
        Ok(exit)
    }

    fn step_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.step_batch(budget, until, attempted, OwnerChanges::Possible)
    }

    fn continue_insns(
        &mut self,
        budget: u64,
        until: Option<u64>,
        attempted: &mut u64,
    ) -> Result<Option<VcpuExit>> {
        self.step_batch(budget, until, attempted, OwnerChanges::None)
    }

    fn set_stop_ranges(&mut self, stops: &Arc<StopRanges>) -> bool {
        self.stop_ranges = Arc::clone(stops);
        true
    }

    fn supports_stepping(&self) -> bool {
        true
    }

    fn attempt_log(&mut self) -> Option<&mut AttemptLog> {
        Some(&mut self.attempts)
    }

    fn access_log(&mut self) -> Option<&mut AccessLog> {
        Some(self.mmu.access_log())
    }

    fn read_registers(&self, cells: &mut [u64]) -> bool {
        self.copy_registers(cells);
        true
    }

    fn domain(&self) -> Option<Domain> {
        Some(self.attempt_domain())
    }

    fn find_frame(&self, address: u64) -> Option<Frame> {
        self.mmu.find_frame(address, &self.sregs)
    }

    fn translate_addr(&mut self, vaddr: u64, access: rax_contracts::MemAccess) -> Result<u64> {
        let at = match access {
            rax_contracts::MemAccess::Read => crate::mmu::AccessType::Read,
            rax_contracts::MemAccess::Write => crate::mmu::AccessType::Write,
            rax_contracts::MemAccess::Exec => crate::mmu::AccessType::Execute,
        };
        self.mmu.set_data_access_state(self.regs.rflags, self.pkru);
        self.mmu.translate(vaddr, at, &self.sregs)
    }

    fn reset(&mut self) -> Result<()> {
        self.reset_state();
        Ok(())
    }

    fn deliver_init(&mut self) -> Result<()> {
        self.deliver_init_signal()
    }

    fn code_address(&self) -> u64 {
        self.linear_rip()
    }

    fn current_pc(&self) -> u64 {
        self.regs.rip
    }

    fn wake(&mut self) {
        self.halted = false;
    }

    fn supports_mem_hooks(&self) -> bool {
        true
    }

    fn set_mem_recording(&mut self, on: bool) {
        self.mmu.set_mem_recording(on);
    }

    fn set_mem_watch(&mut self, watch: &Arc<rax_contracts::MemWatch>) -> bool {
        self.mmu.set_mem_watch(watch);
        true
    }

    fn drain_mem_records(&mut self, out: &mut Vec<rax_contracts::MemRecord>) {
        self.mmu.drain_mem_records(out);
    }

    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    fn set_owner_reports_stores(&mut self, reports: bool) {
        self.mmu.set_owner_reports_stores(reports);
    }

    fn attach_local_apic(
        &mut self,
        lapic: Arc<std::sync::Mutex<rax_devices_pc::lapic::LocalApic>>,
    ) {
        self.mmu.attach_local_apic(lapic);
    }

    fn attach_ioapic(&mut self, ioapic: Arc<std::sync::Mutex<rax_devices_pc::ioapic::IoApic>>) {
        self.mmu.attach_ioapic(ioapic);
    }

    fn attach_hpet(&mut self, hpet: Arc<std::sync::Mutex<rax_devices_pc::hpet::Hpet>>) {
        self.mmu.attach_hpet(hpet);
    }

    fn set_pci_bridge(
        &mut self,
        bridge: std::sync::Arc<std::sync::Mutex<rax_devices_core::pci::PciStub>>,
        ap_base: u64,
        ap_end: u64,
    ) {
        self.mmu.set_pci_bridge(bridge, ap_base, ap_end);
    }

    fn attach_x86_pc_firmware(
        &mut self,
        firmware: Arc<rax_devices_core::pc_firmware::PcFirmwareMap>,
    ) {
        self.mmu.attach_pc_firmware(firmware);
    }

    fn reset_x86_firmware_cpu(&mut self, hard: bool) -> Result<()> {
        self.reset_firmware_cpu(hard)
    }

    fn attach_x86_64_bios(&mut self, cdrom: Option<Arc<Vec<u8>>>, mem_bytes: u64) {
        self.bios_cdrom = cdrom;
        self.bios_mem_bytes = mem_bytes;
    }

    fn x86_bios_binding(&self) -> Option<(Option<Arc<Vec<u8>>>, u64)> {
        Some((self.bios_cdrom.clone(), self.bios_mem_bytes))
    }

    fn pending_software_port_io(&self) -> Result<Option<VcpuExit>> {
        let Some(input) = &self.io_pending else {
            return Ok(match &self.jit_callout_exit {
                Some(VcpuExit::IoOut { port, data }) => Some(VcpuExit::IoOut {
                    port: *port,
                    data: data.clone(),
                }),
                _ => None,
            });
        };
        let port = input
            .port
            .ok_or_else(|| Error::InvalidConfig("pending software x86 input has no port".into()))?;
        Ok(Some(if input.count == 1 {
            VcpuExit::IoIn {
                port,
                size: input.size,
            }
        } else {
            VcpuExit::IoInString {
                port,
                size: input.size,
                count: input.count,
            }
        }))
    }

    fn stage_software_port_output(&mut self, port: u16, data: &[u8]) -> bool {
        debug_assert!(self.jit_callout_exit.is_none());
        self.jit_callout_exit = Some(VcpuExit::IoOut {
            port,
            data: data.to_vec(),
        });
        true
    }

    fn complete_io_out(&mut self) -> Result<()> {
        if matches!(self.jit_callout_exit, Some(VcpuExit::IoOut { .. })) {
            self.jit_callout_exit = None;
        }
        Ok(())
    }

    fn complete_io_in(&mut self, data: &[u8]) {
        let Some(input) = &mut self.io_pending else {
            return;
        };
        if input.byte_len().ok() != Some(data.len()) {
            input.completion_error = Some("port input reply size differs from the request".into());
            return;
        }
        match &input.reply {
            Some(reply) if reply.bytes != data => {
                input.completion_error = Some("cannot replace a received port input reply".into());
                return;
            }
            Some(_) => {}
            None => {
                input.reply = Some(PortInputReply {
                    bytes: data.to_vec(),
                    written: 0,
                })
            }
        }
        if matches!(
            self.jit_callout_exit,
            Some(VcpuExit::IoIn { .. } | VcpuExit::IoInString { .. })
        ) {
            // The saved request may be serviced before the queued JIT exit is taken.
            self.jit_callout_exit = None;
        }
        // The compatibility callback reports a failed attempt through
        // io_completion_result. The saved reply remains available for retry.
        let _ = self.retry_software_port_input();
    }

    fn retry_software_port_input(&mut self) -> Option<Result<()>> {
        self.io_pending.as_ref()?.reply.as_ref()?;
        let mut input = self.io_pending.take().expect("validated port input");
        let reply = input.reply.as_mut().expect("received port reply");
        if let IoInTarget::Mem { addr } = input.target {
            // Host/DMA or a peer CPU may have updated page tables while the port
            // input exit was pending, so the destination stores have to verify
            // live PTEs again. A flush of the other pages would cost native code
            // all of its checked pages.
            if (addr & 0xFFF) + reply.bytes.len() as u64 <= 0x1000 {
                self.mmu.forget_translation(addr);
            } else {
                self.mmu.flush_tlb();
            }
        }
        let result = self.install_port_input(&input.target, input.size, reply);
        if let Err(error) = &result {
            input.completion_error = Some(error.to_string());
            self.io_pending = Some(input);
        }
        Some(result)
    }

    fn io_completion_result(&self) -> Result<()> {
        if let Some(input) = &self.io_pending {
            let details = input
                .completion_error
                .as_deref()
                .unwrap_or("software port input still awaits completion");
            return Err(Error::Emulator(details.into()));
        }
        Ok(())
    }

    fn id(&self) -> u32 {
        self.id
    }

    fn can_inject_interrupt(&self) -> bool {
        // IF is set/cleared only by STI/CLI/POPF/IRET (written straight to
        // regs.rflags), never by the lazy ALU-flag engine - so read it directly.
        // A successful IF 0->1 STI additionally blocks maskable injection
        // through the following instruction boundary.
        (self.regs.rflags & flags::bits::IF) != 0 && !self.interrupt_inhibit
    }

    fn request_interrupt_window(&mut self, requested: bool) {
        self.irq_window_requested = requested;
    }

    fn inject_interrupt(&mut self, vector: u8) -> Result<bool> {
        // Check if interrupts are enabled
        if !self.can_inject_interrupt() {
            return Ok(false);
        }

        // Inject the external interrupt
        // External interrupts don't push an error code
        self.inject_external_event(vector, None)?;

        // Clear the halted state if we were halted
        self.halted = false;

        Ok(true)
    }

    fn inject_nmi(&mut self) -> Result<bool> {
        if self.nmi_blocked {
            return Ok(false);
        }
        self.inject_external_event(2, None)?;
        self.nmi_blocked = true;
        self.halted = false;
        tracing::debug!("Injected NMI");
        Ok(true)
    }

    #[cfg(feature = "debug")]
    fn set_single_step(&mut self, enabled: bool) {
        self.single_step = enabled;
    }

    #[cfg(feature = "debug")]
    fn is_single_step(&self) -> bool {
        self.single_step
    }

    #[cfg(feature = "debug")]
    fn set_debugger_active(&mut self, active: bool) {
        self.debugger_active = active;

        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if active {
            self.discard_jit_regions_for_debugger();
        }
    }

    #[cfg(feature = "debug")]
    fn debugger_controls(&self) -> Option<rax_contracts::DebuggerControls> {
        let mut breakpoints: Vec<_> = self.debug_breakpoints.iter().copied().collect();
        breakpoints.sort_unstable();
        Some(rax_contracts::DebuggerControls {
            active: self.debugger_active,
            single_step: self.single_step,
            breakpoints,
        })
    }

    #[cfg(feature = "debug")]
    fn bind_debugger_controls(&mut self, controls: &rax_contracts::DebuggerControls) -> Result<()> {
        // Build the complete host breakpoint set before changing the candidate.
        // Guest DR state, TF, registers, counts and pending exits remain intact.
        let mut breakpoints = std::collections::HashSet::new();
        breakpoints
            .try_reserve(controls.breakpoints.len())
            .map_err(|error| Error::Emulator(format!("debugger binding allocation: {error}")))?;
        breakpoints.extend(controls.breakpoints.iter().copied());
        self.set_debugger_active(controls.active);
        self.set_single_step(controls.single_step);
        self.debug_breakpoints = breakpoints;
        // Saved host stop notifications belong to the source frontend. The
        // current plan must execute against the imported guest frontier; guest
        // exceptions, natural INT3 and pending device exits remain intact.
        if matches!(
            self.jit_callout_exit.as_ref(),
            Some(VcpuExit::GdbStep | VcpuExit::GdbBreakpoint { .. })
        ) {
            self.jit_callout_exit = None;
        }
        Ok(())
    }

    #[cfg(feature = "debug")]
    fn debug_address_space(&self) -> Result<rax_contracts::DebugAddressSpace> {
        if self.mmu.has_flat_translation() {
            return Err(Error::InvalidConfig(
                "system debugger has no process-memory translation binding".into(),
            ));
        }
        Ok(rax_contracts::DebugAddressSpace::X86(
            rax_contracts::X86DebugPaging {
                cr0: self.sregs.cr0,
                cr3: self.sregs.cr3,
                cr4: self.sregs.cr4,
                efer: self.sregs.efer,
                physical_bits: self.cpuid(0x8000_0008, 0).0 & 255,
                pdpte: None,
                pse36: false,
                pat: true,
            },
        ))
    }
    #[cfg(feature = "debug")]
    fn debug_memory_changed(&mut self, _pages: &[u64]) -> Result<()> {
        // A physical write can alias any CPU's virtual code address. Invalidate
        // all derived code caches instead of guessing the other aliases.
        self.checkpoint_memory_replaced();
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        self.mark_active_jit_regions_stale();
        Ok(())
    }
    #[cfg(feature = "debug")]
    fn supports_debug_breakpoints(&self) -> bool {
        true
    }

    #[cfg(feature = "debug")]
    fn set_debug_breakpoint(&mut self, addr: u64) -> Result<()> {
        self.debug_breakpoints.insert(addr);
        Ok(())
    }

    #[cfg(feature = "debug")]
    fn clear_debug_breakpoint(&mut self, addr: u64) -> Result<()> {
        self.debug_breakpoints.remove(&addr);
        Ok(())
    }

    #[cfg(feature = "debug")]
    fn invalidate_code_cache(&mut self, addr: u64) {
        self.invalidate_code_page(addr & !0xFFF);
    }

    fn instruction_count(&self) -> u64 {
        // The accurate per-vCPU retired-instruction counter. (The process-global
        // counter, exposed via `get_total_instruction_count`, is only published
        // at run() yield boundaries and aggregates across vCPUs, so it is not a
        // faithful per-engine count for embedders or for single stepping.)
        self.insn_count
    }

    fn exception_entries(&self) -> u64 {
        self.exception_entries
    }

    fn get_emulator_state(&self) -> Option<rax_state::x86_64::emulator::EmulatorState> {
        self.snapshot_emulator_state()
    }

    fn set_emulator_state(
        &mut self,
        state: &rax_state::x86_64::emulator::EmulatorState,
    ) -> Result<()> {
        self.restore_emulator_state(state)?;
        // The legacy emulator projection predates private interrupt state.
        self.nmi_blocked = false;
        Ok(())
    }
}

#[cfg(test)]
mod tests;

mod startup;
