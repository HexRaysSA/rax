//! Opt-in hardware reset, distinct from flat User or virtualized Guest.
use super::*;
use crate::decode::ThreadCommand;
use crate::decode::{SupervisorTransfer, SystemOperation, physical_word_address};
use crate::hardware::{Event, Hardware, ThreadState, Transfer};

pub(super) use crate::hardware::icache::Change as CacheAction;

impl HexagonVcpu {
    /// Start a single hardware thread in Monitor mode at the reset vector.
    pub fn new_hardware(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        isa: HexagonIsa,
        endian: Endianness,
    ) -> Self {
        let mut cpu = Self::new(id, mem, isa, endian);
        cpu.hardware = Some(Box::new(Hardware::new(isa)));
        cpu
    }

    /// Local state at the last issue or host operation. For a live view
    /// that includes changes made by peers use [Self::hardware_snapshot].
    pub fn hardware(&self) -> Option<&Hardware> {
        self.hardware.as_deref()
    }

    pub(crate) fn fetch_hardware_word(&mut self, pc: u32) -> Result<u32> {
        let request = self
            .hardware()
            .expect("hardware fetch")
            .instruction_fetch(pc, self.old_regs().pc())
            .map_err(|cause| Error::PageFault {
                vaddr: pc.into(),
                error_code: cause.into(),
            })?;
        if request.multiple {
            *self.effects.multiple.get_mut() = true;
        }
        let (word, fill) = request.read(self.endian == Endianness::Big, |pa, bytes| {
            self.read_packet_ram(pa, bytes)
        })?;
        if let Some(fill) = fill {
            self.hardware
                .as_deref_mut()
                .expect("hardware fetch")
                .publish_fill(fill);
        }
        Ok(word)
    }

    /// Latch an edge independently of IE and the interrupt masks. Retry
    /// after a suspended packet so its saved S-register inputs stay stable.
    pub fn post_hardware_interrupt(&mut self, line: u8) -> bool {
        self.effects.initial.is_none()
            && self
                .at_core_boundary(|cpu| {
                    cpu.hardware
                        .as_deref_mut()
                        .is_some_and(|hw| hw.post_interrupt(line))
                })
                .unwrap_or(false)
    }

    pub(super) fn hardware_interrupt_window(&self) -> u32 {
        if self.halted || self.effects.initial.is_some() {
            return 0;
        }
        if self.core.is_some() {
            return self
                .coherent_hardware()
                .ok()
                .flatten()
                .as_deref()
                .map_or(0, Hardware::interrupt_window);
        }
        self.hardware().map_or(0, Hardware::interrupt_window)
    }

    /// Apply a software reset at a packet boundary, including from STOP.
    pub fn start_hardware_thread(&mut self) -> bool {
        if self.hardware.is_none() || self.effects.initial.is_some() {
            return false;
        }
        self.at_core_boundary(|cpu| {
            cpu.halted = false;
            cpu.retire_thread(ThreadCommand::Start);
        })
        .is_ok()
    }

    /// Deliver an NMI immediately at a packet boundary. A stopped
    /// processor responds only to reset.
    pub fn post_hardware_nmi(&mut self) -> bool {
        if self.effects.initial.is_some() {
            return false;
        }
        self.at_core_boundary(|cpu| {
            if cpu
                .hardware()
                .is_none_or(|hw| hw.thread_state() == ThreadState::Stopped)
            {
                return false;
            }
            cpu.retire_thread(ThreadCommand::Nmi);
            true
        })
        .unwrap_or(false)
    }

    pub(super) fn retire_thread(&mut self, command: ThreadCommand) {
        let hw = self
            .hardware
            .as_deref_mut()
            .expect("admitted thread command");
        if let Some(target) = hw.thread_command(command, self.regs.pc()) {
            hw.select_vectors(hw.vector_index(), &mut self.regs);
            self.monitor.clear();
            self.set_pc(target);
        } else if command == ThreadCommand::Stop {
            self.monitor.clear();
        }
    }

    pub(super) fn step_hardware_local(&mut self) -> Result<Option<VcpuExit>> {
        // Shared threads apply START/NMI before consulting the debugger.
        #[cfg(feature = "debug")]
        if self.effects.initial.is_none()
            && self.hardware().is_some_and(|hw| !hw.idle())
            && self.debugger.breakpoints.contains(&self.regs.pc())
        {
            return Ok(Some(VcpuExit::GdbBreakpoint {
                addr: u64::from(self.regs.pc()),
            }));
        }
        // A pending miss enters the handler before a new fetch or interrupt.
        if self.effects.initial.is_none() {
            use crate::hardware::LockPoll;
            match self
                .hardware
                .as_deref_mut()
                .expect("Monitor issue")
                .poll_lock()
            {
                LockPoll::Waiting => return Ok(Some(VcpuExit::Hlt)),
                LockPoll::Vector(target) => {
                    self.monitor.clear();
                    self.set_pc(target);
                    return Ok(None);
                }
                LockPoll::Ready => {}
            }
        }
        // Never interrupt a suspended packet while a device request is live.
        if self.effects.initial.is_none()
            && let Some(target) = self.hardware.as_deref_mut().and_then(|hw| {
                let target = hw.take_interrupt(self.regs.pc());
                hw.project_clocks(&mut self.regs.c);
                target
            })
        {
            self.monitor.clear();
            self.set_pc(target);
            return Ok(None);
        }
        if self.hardware().is_some_and(Hardware::idle) {
            return Ok(Some(VcpuExit::Hlt));
        }
        let event = match self.step_packet_atomic() {
            Err(Error::PageFault { vaddr, error_code }) => {
                Event::address(error_code as u8, vaddr as u32)
            }
            Err(Error::AlignmentFault {
                access, address, ..
            }) => Event::alignment(access, address as u32),
            Err(Error::InvalidInstruction { .. }) => Event::fault(0x15),
            Ok(Some(VcpuExit::Exception(cause))) => Event::fault(cause),
            result => return result,
        };
        let hw = self.hardware.as_deref_mut().expect("hardware mode");
        if hw.defer_miss(event, self.regs.pc()) {
            return Ok(Some(VcpuExit::Hlt));
        }
        self.monitor.clear();
        let vector = hw.enter_event(event, self.regs.pc());
        self.set_pc(vector);
        Ok(None)
    }

    /// Per-thread DMA state, including the Monitor configuration ports.
    pub fn dma(&self) -> &crate::HexagonDma {
        &self.dma
    }

    pub(super) fn admit_system(&mut self, op: SystemOperation<u8>) -> bool {
        if matches!(op, SystemOperation::MemoryCopy { .. })
            || matches!(op, SystemOperation::Dma(operation) if !operation.command.monitor_only())
        {
            return true;
        }
        if !self.hardware().is_some_and(Hardware::monitor) {
            return false;
        }
        if let SystemOperation::Invalidate(cache) = op {
            self.effects.cache = Some(CacheAction::All(cache));
        } else if let SystemOperation::L2Global {
            command,
            pages: None,
        } = op
        {
            self.effects.cache = Some(CacheAction::global(command, [0; 2]));
        }
        true
    }

    pub(crate) fn read_physical_word(&self, address: u64) -> Result<u32> {
        let hw = self.hardware().filter(|hw| hw.monitor()).ok_or_else(|| {
            Error::Emulator("Hexagon physical load without monitor privilege".into())
        })?;
        if hw.physical_read_blocked(address) {
            return Err(Error::PageFault {
                vaddr: address,
                error_code: 0x01,
            });
        }
        if let Some(value) = hw.config_word(address) {
            return Ok(value);
        }
        if hw.device_word(address) {
            hw.device_extent(
                address,
                4,
                crate::memory_access::Target::ScalarWord,
                rax_core::error::MemoryAccessKind::Read,
            )
            .map_err(|cause| Error::PageFault {
                vaddr: address,
                error_code: cause.into(),
            })?;
            let value = hw.read_device(address).expect("Monitor address");
            return Ok(if self.endian == Endianness::Big {
                value.swap_bytes()
            } else {
                value
            });
        }
        let mut bytes = [0; 4];
        self.monitor
            .read_protected(&self.mem, address, &mut bytes)
            .map_err(Error::from)?;
        Ok(match self.endian {
            Endianness::Little => u32::from_le_bytes(bytes),
            Endianness::Big => u32::from_be_bytes(bytes),
        })
    }

    pub(crate) fn l2_by_address(
        &self,
        address: u32,
        lock: bool,
    ) -> Result<(u8, Option<CacheAction>)> {
        // The allocating port translates the EA even on a hit. It never
        // issues an ordinary guest-visible read to the corresponding PA.
        let physical = self.logical_address(address, rax_core::error::MemoryAccessKind::Read)?;
        Ok(self
            .hardware()
            .expect("admitted L2 operation")
            .l2_address(physical, lock))
    }

    pub(crate) fn system_result(
        &mut self,
        op: SystemOperation<u8>,
        new_r: &mut [Option<u32>; 32],
        new_p: &mut [Option<u8>; 4],
    ) -> Result<()> {
        if let SystemOperation::L2Address { base, predicate } = op {
            let (result, change) =
                self.l2_by_address(self.old_regs().r[usize::from(base)], predicate.is_some())?;
            if let Some(p) = predicate {
                new_p[usize::from(p)] = Some(result);
            }
            self.effects.cache = change;
        }
        if let SystemOperation::Thread { command, mask } = op {
            self.effects.thread = Some((command, mask.map(|r| self.old_regs().r[usize::from(r)])));
        }
        if let SystemOperation::L2Global {
            command,
            pages: Some(regs),
        } = op
        {
            let pages = regs.map(|r| self.old_regs().r[usize::from(r)]);
            self.effects.cache = Some(CacheAction::global(command, pages));
        }
        if let SystemOperation::MemoryCopy {
            destination,
            source,
            modifier,
        } = op
        {
            let r = self.old_regs();
            self.memory_copy(
                r.r[destination as usize],
                r.r[source as usize],
                r.c[6 + modifier as usize],
            )?;
            return Ok(());
        }
        if let SystemOperation::Dma(operation) = op {
            let input = |r: u8| self.old_regs().r[usize::from(r)];
            let (result, update) = self.issue_dma(
                operation.command,
                operation.first.map_or(0, input),
                operation.second.map_or(0, input),
            )?;
            self.effects.dma = update;
            if let Some(dst) = operation.dst {
                new_r[usize::from(dst)] = Some(result);
            }
            if operation.command.synchronizes() {
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            }
        }
        if let SystemOperation::CacheTag(operation) = op {
            let r = &self.old_regs().r;
            let (result, change) = self
                .hardware()
                .expect("admitted tag operation")
                .request_tag(
                    operation.command,
                    r[usize::from(operation.index)],
                    operation.value.map_or(0, |reg| r[usize::from(reg)]),
                );
            if let Some(dst) = operation.dst {
                new_r[usize::from(dst)] = Some(result);
            }
            self.effects.cache = change;
        }
        if let SystemOperation::InstructionCache(operation) = op {
            let r = &self.old_regs().r;
            let (result, change) = self
                .hardware()
                .ok_or_else(|| Error::Emulator("missing Hexagon instruction array".into()))?
                .request_icache(
                    operation.command,
                    r[usize::from(operation.index)],
                    operation.value.map_or(0, |reg| r[usize::from(reg)]),
                );
            if let Some(dst) = operation.dst {
                new_r[usize::from(dst)] = Some(result);
            }
            self.effects.cache = change;
        }
        if let SystemOperation::Tlb(operation) = op {
            let (arg, entry) = operation.inputs(|r| self.old_regs().r[usize::from(r)]);
            let reply = self
                .hardware()
                .ok_or_else(|| Error::Emulator("missing Hexagon JTLB".into()))?
                .request_tlb(operation.command, arg, entry);
            operation.publish(reply.value, |r, value| new_r[usize::from(r)] = Some(value));
            self.effects.tlb = reply.change;
        }
        if let SystemOperation::PhysicalLoad { dst, low, high } = op {
            let r = &self.old_regs().r;
            let address = physical_word_address(r[low as usize], r[high as usize]);
            new_r[dst as usize] = Some(self.read_physical_word(address)?);
        }
        Ok(())
    }

    pub(super) fn admit_supervisor(&mut self, access: SupervisorTransfer) -> bool {
        let Some(hw) = self.issued_hardware().filter(|hw| hw.monitor()) else {
            return false;
        };
        self.effects.supervisor = Some(Transfer::new(access, hw, self.old_regs()));
        true
    }

    pub(crate) fn supervisor_result(
        &mut self,
        access: SupervisorTransfer,
        new_r: &mut [Option<u32>; 32],
    ) -> Result<()> {
        let mut transfer = self
            .effects
            .supervisor
            .filter(|s| s.access == access)
            .ok_or_else(|| Error::Emulator("Hexagon supervisor packet was not admitted".into()))?;
        if let crate::decode::SupervisorOperation::Interrupt(op) = access.operation {
            if let Some(value) = transfer.interrupt(op, self.old_regs()) {
                new_r[access.gpr as usize] = Some(value);
            }
            self.effects.supervisor = Some(transfer);
        } else if access.writes_gpr() {
            for half in 0..=u8::from(access.pair) {
                new_r[(access.gpr + half) as usize] = Some(transfer.system[half as usize]);
            }
        }
        Ok(())
    }

    pub(super) fn retire_cache(&mut self, action: CacheAction) {
        // Data stores are coherent at retirement. There are no dirty
        // simulated lines to discard. Drop translated code after the
        // invalidating packet has returned from its native leaf.
        if let Some(hw) = self.hardware.as_deref_mut() {
            hw.publish_cache(action);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if let Some(selection) = action.selection() {
            self.invalidate_instruction_set(selection);
            // Each core of Monitor processors has a cache of its own, which
            // `publish_cache` has changed.
            if self.hardware.is_none() {
                self.end_old_translations();
            }
        }
    }

    pub(super) fn retire_hardware(&mut self) {
        let pc = self.old_regs().pc();
        if let Some(hw) = self.hardware.as_deref_mut() {
            let entry_ssr = hw.read(6);
            let index = hw.vector_index();
            hw.retire_vectors(
                &mut self.regs,
                &self.new_v,
                &self.new_q,
                self.effects.issued.is_some(),
            );
            let config = self.effects.issued.as_deref().unwrap_or(hw).read(18);
            if let Some(transfer) = self.effects.supervisor {
                transfer.publish(hw);
            }
            if let Some(change) = self.effects.tlb {
                hw.publish_tlb(change);
            }
            if self.effects.rte {
                hw.return_from_exception(entry_ssr);
            }
            if let Some(event) = self.effects.hardware_trap {
                let delivery = hw.deliver(event, pc, &mut self.regs.r);
                if delivery.entered_handler {
                    self.monitor.clear();
                }
                self.regs.set_pc(delivery.target);
            }
            hw.retire(
                config,
                self.effects.cache.is_some_and(CacheAction::starts_global),
            );
            hw.project_clocks(&mut self.regs.c);
            if index != hw.vector_index() {
                hw.select_vectors(hw.vector_index(), &mut self.regs);
            }
        }
    }
}
