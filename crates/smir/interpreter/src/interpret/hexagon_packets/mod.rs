//! Explicit Hexagon packet boundaries, rollback and backend write publication.

mod dma;
mod hardware;
mod hvm;
mod hvx;

use super::*;
use crate::context::VRegFile;
use rax_devices_hexagon::comet_timer::CometTimer;
use rax_model_hexagon::{counters, fp, hardware::Event as MonitorEvent, memory_access::Target};
use rax_smir::ir::flags::FlagState;
use rax_smir::ir::memory::{ExclusiveMonitor, PacketCommitError, PacketReservations, PacketWrite};
use rax_smir::ir::ops::{HvxAccess, HvxIndexedAccess, SystemOperationValidation};

struct PacketSnapshot {
    registers: ArchRegState,
    temporaries: VRegFile,
    flags: FlagState,
    reservation: ExclusiveMonitor,
    pc: GuestAddr,
    instructions: u64,
    cycles: u64,
}

impl PacketSnapshot {
    fn capture(context: &SmirContext) -> Self {
        Self {
            registers: context.arch_regs.clone(),
            temporaries: context.vregs.clone(),
            flags: context.flags.clone(),
            reservation: context.exclusive_monitor.clone(),
            pc: context.pc,
            instructions: context.insn_count,
            cycles: context.cycle_count,
        }
    }

    fn restore(self, context: &mut SmirContext) {
        context.arch_regs = self.registers;
        context.vregs = self.temporaries;
        context.flags = self.flags;
        context.exclusive_monitor = self.reservation;
        context.pc = self.pc;
        context.insn_count = self.instructions;
        context.cycle_count = self.cycles;
        context.exit_reason = None;
    }
}

struct PacketMemory<'a> {
    inner: &'a mut dyn SmirMemory,
    hvm: Option<rax_model_hexagon::HexagonHvm>,
    hardware: hardware::Translation,
    walk_failure: std::cell::Cell<Option<hvm::WalkFailure>>,
    active: bool,
    target: Target,
    writes: Vec<PacketWrite>,
    fences: Vec<FenceKind>,
}

impl PacketMemory<'_> {
    fn probe_spans(
        &self,
        addr: GuestAddr,
        size: usize,
        write: bool,
        probe: impl Fn(GuestAddr, usize) -> Result<(), MemoryError>,
    ) -> Result<(), MemoryError> {
        let mut offset = 0;
        let mut first_bank = None;
        while offset < size {
            let at = addr.wrapping_add(offset as u64);
            let (logical, n) = self.translate_span(at, write, size - offset, &mut first_bank)?;
            if self
                .hardware
                .registers
                .as_deref()
                .is_some_and(|hw| hw.device_word(logical))
            {
                if n != 4 {
                    return Err(MemoryError::OutOfBounds { addr: at });
                }
            } else {
                probe(logical, n)?;
            }
            offset += n;
        }
        Ok(())
    }

    fn commit(&mut self) -> Result<(), PacketCommitError> {
        self.inner.write_packet(&self.writes)?;
        for fence in self.fences.drain(..) {
            self.inner.fence(fence);
        }
        self.writes.clear();
        self.active = false;
        Ok(())
    }
}

impl SmirMemory for PacketMemory<'_> {
    fn scalar_endian(&self) -> Endian {
        if self
            .hvm
            .as_ref()
            .is_some_and(|vm| vm.endian == rax_core::guest::Endianness::Big)
        {
            Endian::Big
        } else if self.hardware.registers.is_some() {
            self.inner.scalar_endian()
        } else {
            Endian::Little
        }
    }

    fn read(&mut self, addr: GuestAddr, data: &mut [u8]) -> Result<(), MemoryError> {
        let mut offset = 0;
        let mut first_bank = None;
        while offset < data.len() {
            let at = addr.wrapping_add(offset as u64);
            let (logical, n) =
                self.translate_span(at, false, data.len() - offset, &mut first_bank)?;
            let chunk = &mut data[offset..offset + n];
            if let Some(vm) = &self.hvm
                && CometTimer::word(logical as u32)
            {
                chunk.copy_from_slice(&vm.time.timer.read(logical as u32));
                offset += n;
                continue;
            }
            if let Some(value) = self
                .hardware
                .registers
                .as_deref()
                .and_then(|hw| hw.read_device(logical))
            {
                let word: &mut [u8; 4] = chunk
                    .try_into()
                    .map_err(|_| MemoryError::OutOfBounds { addr: at })?;
                *word = value.to_le_bytes();
                offset += n;
                continue;
            }
            self.inner.read(logical, chunk)?;
            // A prior slot can store through a different virtual alias.
            for write in &self.writes {
                for (index, byte) in chunk.iter_mut().enumerate() {
                    let location = u128::from(logical) + index as u128;
                    if let Some(delta) = location.checked_sub(u128::from(write.addr))
                        && let Ok(delta) = usize::try_from(delta)
                        && let Some(value) = write.data.get(delta)
                    {
                        *byte = *value;
                    }
                }
            }
            offset += n;
        }
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, data: &[u8]) -> Result<(), MemoryError> {
        if !self.active {
            return self.inner.write(addr, data);
        }
        let mut offset = 0;
        let mut first_bank = None;
        while offset < data.len() {
            let at = addr.wrapping_add(offset as u64);
            let (logical, n) =
                self.translate_span(at, true, data.len() - offset, &mut first_bank)?;
            if let Some(vm) = &mut self.hvm
                && CometTimer::word(logical as u32)
            {
                vm.time.timer.write(
                    logical as u32,
                    data[offset..offset + n].try_into().expect("timer word"),
                );
                offset += n;
                continue;
            }
            if let Some(hw) = self
                .hardware
                .registers
                .as_deref_mut()
                .filter(|hw| hw.device_word(logical))
            {
                let bytes = data[offset..offset + n]
                    .try_into()
                    .map_err(|_| MemoryError::OutOfBounds { addr: at })?;
                let value = u32::from_le_bytes(bytes);
                hw.write_device(logical, value);
                self.hardware.devices.push((logical, value));
                offset += n;
                continue;
            }
            self.inner.probe_write(logical, n)?;
            self.writes.push(PacketWrite {
                addr: logical,
                data: data[offset..offset + n].to_vec(),
            });
            offset += n;
        }
        Ok(())
    }

    fn probe(&self, addr: GuestAddr, size: usize, write: bool) -> Result<(), MemoryError> {
        self.probe_spans(addr, size, write, |at, n| self.inner.probe(at, n, write))
    }

    fn probe_write(&self, addr: GuestAddr, size: usize) -> Result<(), MemoryError> {
        // Preserve the backend's data-write fault address. Its generic
        // range probe may instead report the exclusive end of the range.
        self.probe_spans(addr, size, true, |at, n| self.inner.probe_write(at, n))
    }

    fn hexagon_indexed_extent(
        &self,
        address: GuestAddr,
        write: bool,
    ) -> Result<usize, MemoryError> {
        if self.hvm.is_some() || self.hardware.registers.is_some() {
            self.translate(address, write)
                .map(|(_, remaining)| remaining)
        } else {
            self.inner.hexagon_indexed_extent(address, write)
        }
    }

    fn hexagon_reservation_address(
        &self,
        addr: GuestAddr,
        write: bool,
    ) -> Result<GuestAddr, MemoryError> {
        self.translate(addr, write).map(|(logical, _)| logical)
    }

    fn packet_reservations(&mut self) -> Option<&mut PacketReservations> {
        self.inner.packet_reservations()
    }

    // Hexagon LL/SC uses a rollback-capable witness and staged RAM writes.
    // Other atomic operations cannot bypass the packet publication boundary.
    fn atomic_load(
        &mut self,
        _: GuestAddr,
        _: MemWidth,
        _: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        Err(MemoryError::ExclusiveFailed)
    }
    fn atomic_store(
        &mut self,
        addr: GuestAddr,
        value: u64,
        width: MemWidth,
        order: MemoryOrder,
    ) -> Result<(), MemoryError> {
        // V69 pp.286,303. A release is staged until packet publication.
        // Never issue an unbuffered atomic operation on the backing store.
        if !self.active
            || order != MemoryOrder::Release
            || !matches!(width, MemWidth::B4 | MemWidth::B8)
            || addr % u64::from(width.bytes()) != 0
        {
            return Err(MemoryError::ExclusiveFailed);
        }
        let size = width.bytes() as usize;
        let mut bytes = value.to_le_bytes();
        if self.scalar_endian() == Endian::Big {
            bytes[..size].reverse();
        }
        self.write(addr, &bytes[..size])
    }
    fn compare_and_swap(
        &mut self,
        _: GuestAddr,
        _: u64,
        _: u64,
        _: MemWidth,
        _: MemoryOrder,
        _: MemoryOrder,
    ) -> Result<(u64, bool), MemoryError> {
        Err(MemoryError::ExclusiveFailed)
    }
    fn atomic_rmw(
        &mut self,
        _: GuestAddr,
        _: AtomicOp,
        _: u64,
        _: MemWidth,
        _: MemoryOrder,
    ) -> Result<u64, MemoryError> {
        Err(MemoryError::ExclusiveFailed)
    }
    fn load_exclusive(&mut self, _: GuestAddr, _: MemWidth) -> Result<u64, MemoryError> {
        Err(MemoryError::ExclusiveFailed)
    }
    fn store_exclusive(&mut self, _: GuestAddr, _: u64, _: MemWidth) -> Result<bool, MemoryError> {
        Err(MemoryError::ExclusiveFailed)
    }
    fn clear_exclusive(&mut self) {}
    fn fence(&mut self, fence: FenceKind) {
        if self.active {
            self.fences.push(fence);
        } else {
            self.inner.fence(fence);
        }
    }
}

fn memory_exit(error: MemoryError, write: bool, pc: GuestAddr) -> ExitReason {
    let addr = match error {
        MemoryError::PageFault { addr, .. }
        | MemoryError::AccessViolation { addr, .. }
        | MemoryError::Alignment { addr, .. }
        | MemoryError::Mmio { addr, .. }
        | MemoryError::OutOfBounds { addr } => addr,
        MemoryError::ExclusiveFailed => pc,
    };
    let write = match error {
        MemoryError::PageFault { write, .. } | MemoryError::AccessViolation { write, .. } => write,
        _ => write,
    };
    ExitReason::MemoryFault { addr, write }
}

fn write_conflict() -> BlockResult {
    BlockResult::Exit(ExitReason::Interrupt {
        vector: rax_model_hexagon::decode::MULTIPLE_REGISTER_WRITES,
    })
}

/// Table 8-15 orders a known multiple-write exception before data faults.
/// Stop at this packet's commit, so a later collision cannot preempt a
/// breakpoint, an instruction limit, or effects of an earlier packet.
fn entry_claims(ops: &[SmirOp], context: &mut SmirContext) -> Result<u32, BlockResult> {
    if let ArchRegState::Hexagon(h) = &context.arch_regs
        && let Some(hw) = h.hardware.as_deref()
    {
        hvx::check(hw, ops)?;
    }
    let mut claimed = 0;
    let mut vectors = 0;
    let mut conflict = false;
    for op in ops {
        match op.kind {
            _ if op.kind.hexagon_clock_profile().is_some() => break,
            // A supplied block may have been lifted for a different revision.
            OpKind::HexagonSystem(rax_model_hexagon::decode::SystemOperation::Dma(_)) if matches!(&context.arch_regs,ArchRegState::Hexagon(h) if h.hardware.as_deref().is_some_and(|hw|hw.read(29) & 255 < 0x68)) =>
            {
                return Err(BlockResult::Exit(ExitReason::Interrupt { vector: 0x15 }));
            }
            OpKind::HexagonSystem(rax_model_hexagon::decode::SystemOperation::Thread {
                command: rax_model_hexagon::decode::ThreadCommand::Wait,
                ..
            }) if matches!(&context.arch_regs, ArchRegState::Hexagon(h) if h.hardware.as_deref().is_some_and(|hw| !hw.supports_wait())) =>
            {
                return Err(BlockResult::Exit(ExitReason::Interrupt { vector: 0x15 }));
            }
            OpKind::HexagonSystem(
                rax_model_hexagon::decode::SystemOperation::InstructionCache(action),
            ) if matches!(&context.arch_regs, ArchRegState::Hexagon(h) if h.hardware.as_deref().is_some_and(|hw| !hw.supports_icache(action.command))) =>
            {
                return Err(BlockResult::Exit(ExitReason::Interrupt { vector: 0x15 }));
            }
            OpKind::HexagonSystem(rax_model_hexagon::decode::SystemOperation::Dma(op))
                if !op.command.monitor_only() => {}
            OpKind::HexagonSystem(rax_model_hexagon::decode::SystemOperation::MemoryCopy {
                ..
            }) => {
                if !matches!(&context.arch_regs, ArchRegState::Hexagon(h) if h.hardware.as_deref().is_some_and(|hw| hw.vtcm_range().is_some()))
                {
                    return Err(BlockResult::Exit(ExitReason::Interrupt { vector: 0x15 }));
                }
            }
            // ICINVA is available to all privilege levels.
            OpKind::HexagonSystem(
                rax_model_hexagon::decode::SystemOperation::InvalidateAddress { .. },
            ) => {}
            // Check the whole packet before issuing any operation. Both
            // flat User and Comet Guest lack monitor privilege.
            OpKind::HexagonSystem(_) | OpKind::HexagonSupervisor(_) if !matches!(&context.arch_regs, ArchRegState::Hexagon(h) if h.hardware.as_deref().is_some_and(|hw| hw.monitor())) =>
            {
                return Err(BlockResult::Exit(ExitReason::Interrupt {
                    vector: rax_model_hexagon::decode::SUPERVISOR_PRIVILEGE,
                }));
            }
            OpKind::HexagonSystem(rax_model_hexagon::decode::SystemOperation::Tlb(op)) => {
                if let ArchRegState::Hexagon(h) = &mut context.arch_regs
                    && h.hardware
                        .as_deref_mut()
                        .is_some_and(|hw| hw.queue_lock(op.command))
                {
                    return Err(BlockResult::Exit(ExitReason::Halt));
                }
            }
            OpKind::HexagonGuestRead { index, .. } | OpKind::HexagonGuestWrite { index, .. } => {
                hvm::check_guest_register(context, index).map_err(BlockResult::Exit)?;
            }
            OpKind::HexagonCheckVectorWrites(claim) => {
                if claim
                    .condition()
                    .is_none_or(|source| (context.read_vreg(source) & 1 != 0) == claim.sense())
                {
                    conflict |= vectors & claim.mask != 0;
                    vectors |= claim.mask;
                }
            }
            OpKind::HexagonCheckGprWrites { mask, cond, sense } => {
                if let Some(source) = cond {
                    if matches!(source, VReg::Virtual(_))
                        || (context.read_vreg(source) & 1 != 0) != sense
                    {
                        continue;
                    }
                }
                conflict |= claimed & mask != 0;
                claimed |= mask;
            }
            _ => {}
        }
    }
    if conflict {
        Err(write_conflict())
    } else {
        Ok(claimed)
    }
}

impl SmirInterpreter {
    pub(super) fn execute_hexagon_packets(
        &self,
        context: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        block: &SmirBlock,
        limit: u64,
    ) -> BlockResult {
        #[cfg(feature = "guest-hexagon")]
        if let ArchRegState::Hexagon(h) = &context.arch_regs
            && let Some(core) = h.core.clone()
        {
            return self.execute_core_thread(&core, context, memory, block, limit);
        }
        self.execute_hexagon_local(context, memory, block, limit)
    }

    fn execute_hexagon_local(
        &self,
        context: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        block: &SmirBlock,
        limit: u64,
    ) -> BlockResult {
        if matches!(&context.arch_regs,ArchRegState::Hexagon(h) if h.hvm.as_ref().is_some_and(|vm|vm.events.stopped))
        {
            return BlockResult::Exit(ExitReason::Halt);
        }
        // A waiting thread has no instruction fetch. A caller may still
        // supply a stale block. Poll before adopting its start address,
        // checking its breakpoints or touching any instruction bytes.
        if matches!(&context.arch_regs, ArchRegState::Hexagon(h)
            if h.hvm.is_none() && h.hardware.as_deref().is_some_and(|hw| hw.idle()))
            && let Some(result) = hardware::interrupt(context)
        {
            return result;
        }
        let result = self.execute_packets_inner(context, memory, block, limit);
        if matches!(&context.arch_regs,ArchRegState::Hexagon(h) if h.hardware.is_some()) {
            return hardware::handle_exit(context, result);
        }
        hvm::deliver(context, result)
    }

    fn execute_packets_inner(
        &self,
        context: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        block: &SmirBlock,
        limit: u64,
    ) -> BlockResult {
        // Reject incomplete, nested or unmatched packets before executing any
        // operation. Unmarked instrumentation may surround complete packets.
        let mut active = None;
        let mut saw_trace = false;
        let mut saw_rte = false;
        let mut count_writes = [false; 2];
        for (index, op) in block.ops.iter().enumerate() {
            match op.kind {
                OpKind::HexagonWritePacketCount { high, .. } => {
                    let written = &mut count_writes[usize::from(high)];
                    if active != Some(op.guest_pc) || *written {
                        return BlockResult::Exit(ExitReason::Unsupported {
                            addr: op.guest_pc,
                            operation: "invalid Hexagon packet counter write",
                        });
                    }
                    *written = true;
                }
                _ if count_writes != [false; 2]
                    && op.kind.hexagon_clock_profile().is_some_and(|profile| {
                        profile != rax_model_hexagon::clocks::Profile::CycleAndTimer
                    }) =>
                {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "PKTCOUNT write before V62",
                    });
                }
                OpKind::HexagonLoadBytes { width, dst, .. }
                    if active.is_none()
                        || !matches!(width, MemWidth::B2 | MemWidth::B4)
                        || !matches!(dst, VReg::Virtual(_)) =>
                {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "invalid Hexagon byte-sequence load",
                    });
                }
                OpKind::HexagonZeroLine { .. } if active.is_none() => {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "cache line zero outside Hexagon packet",
                    });
                }
                OpKind::HexagonCheckFrame { .. } if active.is_none() => {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "frame check outside Hexagon packet",
                    });
                }
                OpKind::HexagonTrace(trace) => {
                    if active != Some(op.guest_pc) || saw_trace || !trace.valid() {
                        return BlockResult::Exit(ExitReason::Unsupported {
                            addr: op.guest_pc,
                            operation: "invalid Hexagon trace operation",
                        });
                    }
                    saw_trace = true;
                }
                OpKind::HexagonBreak | OpKind::HexagonSystem(_) => {
                    let solo = !matches!(op.kind, OpKind::HexagonSystem(operation) if !operation.valid())
                        && active == Some(op.guest_pc)
                        && block.ops[..index]
                            .last()
                            .is_some_and(|begin| matches!(begin.kind, OpKind::HexagonPacketBegin))
                        && block.ops.get(index + 1).is_some_and(|end| {
                            end.kind.hexagon_clock_profile().is_some()
                                && end.guest_pc == op.guest_pc
                        });
                    let grouped = !solo
                        && active.is_some()
                        && matches!(op.kind, OpKind::HexagonSystem(operation)
                            if operation.valid_alu_group(&block.ops,index));
                    if !solo && !grouped {
                        return BlockResult::Exit(ExitReason::Unsupported {
                            addr: op.guest_pc,
                            operation: match op.kind {
                                OpKind::HexagonBreak => "non-solo Hexagon BRKPT",
                                _ => "invalid solo Hexagon system operation",
                            },
                        });
                    }
                }
                OpKind::HexagonSupervisor(rax_smir::ir::ops::HexagonSupervisorOp::Return {
                    ..
                }) => {
                    // Slot 2 can follow a slot 3 operation.
                    if saw_rte
                        || !active.is_some_and(|pc| {
                            op.guest_pc == pc || op.guest_pc == (pc as u32).wrapping_add(4) as u64
                        })
                    {
                        return BlockResult::Exit(ExitReason::Unsupported {
                            addr: op.guest_pc,
                            operation: "invalid Hexagon RTE",
                        });
                    }
                    saw_rte = true;
                }
                OpKind::HexagonSupervisor(access)
                    if active != Some(op.guest_pc) || !access.valid() =>
                {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "invalid Hexagon supervisor transfer",
                    });
                }
                OpKind::HexagonGuestRead { .. } | OpKind::HexagonGuestWrite { .. }
                    if active.is_none() =>
                {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "guest register outside Hexagon packet",
                    });
                }
                OpKind::HexagonCheckVectorWrites(claim) if active.is_none() || !claim.valid() => {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "invalid Hexagon vector write guard",
                    });
                }
                OpKind::HexagonCheckGprWrites { mask, .. } if active.is_none() || mask == 0 => {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "invalid Hexagon GPR write guard",
                    });
                }
                OpKind::HexagonPacketBegin if active.is_none() => {
                    active = Some(op.guest_pc);
                    saw_trace = false;
                    saw_rte = false;
                    count_writes = [false; 2];
                }
                _ if active.is_some() && op.kind.hexagon_clock_profile().is_some() => active = None,
                OpKind::HexagonPacketBegin
                | OpKind::HexagonPacketCommit
                | OpKind::HexagonEncodedCommit { .. }
                | OpKind::HexagonCyclePacketCommit
                | OpKind::HexagonLegacyPacketCommit => {
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "malformed Hexagon packet boundaries",
                    });
                }
                _ => {}
            }
        }
        if let Some(addr) = active {
            return BlockResult::Exit(ExitReason::Unsupported {
                addr,
                operation: "incomplete Hexagon packet",
            });
        }
        let mut memory = PacketMemory {
            inner: memory,
            hvm: hvm::state(context),
            hardware: Default::default(),
            walk_failure: Default::default(),
            active: false,
            target: Target::Ordinary,
            writes: Vec::new(),
            fences: Vec::new(),
        };
        let mut snapshot: Option<PacketSnapshot> = None;
        let mut retired = 0;
        let mut virtual_call = None;
        let mut hardware_trap = None;
        let mut thread_command = None;
        let mut launch_global = false;
        let mut rte = false;
        let mut floating_point = false;
        let mut gather = None;
        let mut isdb_stop = None;
        let mut pending_trace = None;
        let mut pending_count = [None; 2];
        let mut software_trap = false;
        let mut written_gprs = 0u32;
        for (index, op) in block.ops.iter().enumerate() {
            if let OpKind::HexagonPacketBegin = op.kind {
                context.pc = op.guest_pc;
                context.arch_regs.set_pc(op.guest_pc);
                if let ArchRegState::Hexagon(h) = &context.arch_regs
                    && let Some(hw) = h.hardware.as_deref()
                {
                    if h.hvm.is_some() {
                        return BlockResult::Exit(ExitReason::Unsupported {
                            addr: op.guest_pc,
                            operation: "conflicting Hexagon hardware and HVM state",
                        });
                    }
                    memory.hardware = hardware::Translation {
                        registers: Some(Box::new(hw.clone())),
                        pc: op.guest_pc as u32,
                        ..Default::default()
                    };
                }
                if context.debug.has_breakpoint(op.guest_pc) {
                    return BlockResult::Exit(ExitReason::Breakpoint { addr: op.guest_pc });
                }
                if context.insn_count >= limit {
                    return BlockResult::Exit(ExitReason::InsnLimit);
                }
                if context.debug.single_step && retired != 0 {
                    return BlockResult::Exit(ExitReason::SingleStep);
                }
                if let Some(result) = hardware::interrupt(context) {
                    return result;
                }
                if memory.hvm.is_some()
                    && let Some(result) = hvm::interrupt(context, &block.ops[index + 1..])
                {
                    return result;
                }
                if memory.hvm.is_some() {
                    // Interrupt polling can advance an idle timer. Take the
                    // device shadow only after that boundary, on every packet.
                    memory.hvm = hvm::state(context);
                }
                memory.dma_tick(context);
                if memory.hardware.registers.is_some() && op.guest_pc & 3 != 0 {
                    return hardware::deliver(
                        context,
                        MonitorEvent::alignment(
                            rax_core::error::MemoryAccessKind::Fetch,
                            op.guest_pc as u32,
                        ),
                    );
                }
                let body = &block.ops[index + 1..];
                if memory
                    .hardware
                    .registers
                    .as_deref()
                    .is_some_and(|hw| hw.instruction_cache_enabled())
                {
                    if let Some(result) = memory.cached_fetch(context, op.guest_pc, body) {
                        return result;
                    }
                } else if (memory.hvm.is_some() || memory.hardware.enabled())
                    && let Err(reason) = memory.check_fetch(op.guest_pc, body)
                {
                    return memory.hardware.failure(context, reason);
                }
                floating_point = false;
                gather = None;
                pending_count = [None; 2];
                software_trap = false;
                written_gprs = match entry_claims(&block.ops[index + 1..], context) {
                    Ok(claims) => claims,
                    Err(result) => return result,
                };
                if let Some(result) = memory.prepare_dma(context, body) {
                    return result;
                }
                snapshot = Some(PacketSnapshot::capture(context));
                memory.active = true;
                continue;
            }
            // The packet snapshot includes the live HVM record. The
            // translation snapshot in PacketMemory can predate an earlier
            // packet's G4 write and must not supply a later G4 read.
            match op.kind {
                OpKind::HexagonWritePacketCount { high, src } => {
                    pending_count[usize::from(high)] = Some(context.read_vreg(src) as u32);
                    continue;
                }
                OpKind::HexagonCheckFrame { sp, limit } => {
                    if (context.read_vreg(sp) as u32) < context.read_vreg(limit) as u32 {
                        snapshot
                            .take()
                            .expect("validated frame check")
                            .restore(context);
                        return BlockResult::Exit(ExitReason::Interrupt {
                            vector: rax_model_hexagon::decode::frames::FRAME_OVERFLOW,
                        });
                    }
                    continue;
                }
                OpKind::HexagonTrace(trace) => {
                    pending_trace = Some((trace, op.guest_pc as u32));
                    continue;
                }
                OpKind::HexagonBreak => {
                    if matches!(&context.arch_regs,ArchRegState::Hexagon(h) if h.isdb_enabled) {
                        isdb_stop = Some(op.guest_pc);
                    }
                    continue;
                }
                OpKind::HexagonSystem(operation) => {
                    use rax_model_hexagon::decode::{SystemOperation, physical_word_address};
                    use rax_model_hexagon::hardware::icache::Change;
                    match operation {
                        SystemOperation::MemoryCopy {
                            destination,
                            source,
                            modifier,
                        } => {
                            if let Err(event) = memory.memory_copy(
                                context.read_vreg(destination) as u32,
                                context.read_vreg(source) as u32,
                                context.read_vreg(modifier) as u32,
                            ) {
                                snapshot
                                    .take()
                                    .expect("validated copy packet")
                                    .restore(context);
                                return hardware::deliver(context, event);
                            }
                        }
                        SystemOperation::Dma(op) => {
                            let input = |r| context.read_vreg(r) as u32;
                            let first = op.first.map_or(0, input);
                            let second = op.second.map_or(0, input);
                            if let ArchRegState::Hexagon(h) = &mut context.arch_regs {
                                if h.dma.link(op.command, first)
                                    && let Err(error) = memory.dma_link(first, second)
                                {
                                    let reason = memory.walk_exit(context.pc, error, true);
                                    snapshot
                                        .take()
                                        .expect("validated DMA packet")
                                        .restore(context);
                                    return memory.hardware.failure(context, reason);
                                }
                                let (result, update) = h.dma.command(op.command, first, second);
                                if let Some(next) = update {
                                    h.dma = next;
                                }
                                if op.command.synchronizes() {
                                    memory.fence(FenceKind::Full);
                                }
                                if let Some(dst) = op.dst {
                                    context.write_vreg(dst, u64::from(result));
                                }
                            }
                        }
                        SystemOperation::Thread { command, mask } => {
                            thread_command =
                                Some((command, mask.map(|reg| context.read_vreg(reg) as u32)));
                        }
                        SystemOperation::L2Address { base, predicate } => {
                            let address = context.read_vreg(base) as u32;
                            // A preceding operation may have admitted word accesses.
                            // The allocating port cannot target a peripheral.
                            memory.target = Target::Ordinary;
                            let physical = match memory.translate(u64::from(address), false) {
                                Ok((physical, _)) => physical,
                                Err(error) => {
                                    let reason = memory.walk_exit(op.guest_pc, error, false);
                                    snapshot
                                        .take()
                                        .expect("validated L2 address")
                                        .restore(context);
                                    return memory.hardware.failure(context, reason);
                                }
                            };
                            let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
                                return BlockResult::Exit(ExitReason::Unsupported {
                                    addr: op.guest_pc,
                                    operation: "missing Hexagon hardware",
                                });
                            };
                            let hw = h.hardware.as_deref_mut().expect("admitted L2 address");
                            let (result, change) = hw.l2_address(physical, predicate.is_some());
                            if let Some(change) = change {
                                hw.publish_cache(change);
                            }
                            memory.fence(FenceKind::Full);
                            if let Some(p) = predicate {
                                context.write_vreg(p, u64::from(result));
                            }
                        }
                        SystemOperation::L2Global { command, pages } => {
                            let selection = pages.map_or([0; 2], |regs| {
                                regs.map(|reg| context.read_vreg(reg) as u32)
                            });
                            if let ArchRegState::Hexagon(h) = &mut context.arch_regs {
                                h.hardware
                                    .as_deref_mut()
                                    .expect("admitted global operation")
                                    .publish_cache(Change::global(command, selection));
                            }
                            launch_global = true;
                            memory.fence(FenceKind::Full);
                        }
                        SystemOperation::Invalidate(cache) => {
                            launch_global = Change::All(cache).starts_global();
                            if let ArchRegState::Hexagon(h) = &mut context.arch_regs {
                                h.hardware
                                    .as_deref_mut()
                                    .expect("admitted cache operation")
                                    .publish_cache(Change::All(cache));
                            }
                            memory.fence(FenceKind::Full);
                        }
                        SystemOperation::CacheTag(action) => {
                            let index = context.read_vreg(action.index) as u32;
                            let value = action.value.map_or(0, |reg| context.read_vreg(reg) as u32);
                            let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
                                return BlockResult::Exit(ExitReason::Unsupported {
                                    addr: op.guest_pc,
                                    operation: "missing Hexagon hardware",
                                });
                            };
                            let hw = h.hardware.as_deref_mut().expect("admitted cache operation");
                            let (result, change) = hw.request_tag(action.command, index, value);
                            if let Some(change) = change {
                                hw.publish_cache(change);
                                memory.fence(FenceKind::Full);
                            }
                            if let Some(dst) = action.dst {
                                context.write_vreg(dst, u64::from(result));
                            }
                        }
                        SystemOperation::InstructionCache(action) => {
                            let index = context.read_vreg(action.index) as u32;
                            let value = action.value.map_or(0, |reg| context.read_vreg(reg) as u32);
                            let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
                                return BlockResult::Exit(ExitReason::Unsupported {
                                    addr: op.guest_pc,
                                    operation: "missing Hexagon hardware",
                                });
                            };
                            let hw = h.hardware.as_deref_mut().expect("admitted cache operation");
                            let (result, change) = hw.request_icache(action.command, index, value);
                            if let Some(change) = change {
                                hw.publish_cache(change);
                                memory.fence(FenceKind::Full);
                            }
                            if let Some(dst) = action.dst {
                                context.write_vreg(dst, u64::from(result));
                            }
                        }
                        SystemOperation::InvalidateAddress { base } => {
                            let address = context.read_vreg(base) as u32;
                            match memory.check_icinva(op.guest_pc, address) {
                                Ok(true) => {
                                    if let ArchRegState::Hexagon(h) = &mut context.arch_regs
                                        && let Some(hw) = h.hardware.as_deref_mut()
                                    {
                                        hw.publish_cache(Change::InstructionSet(address));
                                    }
                                    memory.fence(FenceKind::Full);
                                }
                                Ok(false) => {}
                                Err(reason) => {
                                    snapshot.take().expect("validated ICINVA").restore(context);
                                    return memory.hardware.failure(context, reason);
                                }
                            }
                        }
                        SystemOperation::Tlb(tlb) => {
                            let (argument, entry) = tlb.inputs(|reg| context.read_vreg(reg) as u32);
                            let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
                                return BlockResult::Exit(ExitReason::Unsupported {
                                    addr: op.guest_pc,
                                    operation: "missing Hexagon hardware",
                                });
                            };
                            // The packet snapshot also covers the JTLB and lock bits.
                            let hw = h.hardware.as_deref_mut().expect("admitted TLB operation");
                            let reply = hw.request_tlb(tlb.command, argument, entry);
                            if let Some(change) = reply.change {
                                hw.publish_tlb(change);
                            }
                            tlb.publish(reply.value, |reg, v| {
                                context.write_vreg(reg, u64::from(v))
                            });
                        }
                        SystemOperation::PhysicalLoad { dst, low, high } => {
                            let address = physical_word_address(
                                context.read_vreg(low) as u32,
                                context.read_vreg(high) as u32,
                            );
                            let ArchRegState::Hexagon(h) = &context.arch_regs else {
                                return BlockResult::Exit(ExitReason::Unsupported {
                                    addr: op.guest_pc,
                                    operation: "missing Hexagon hardware",
                                });
                            };
                            if h.hardware
                                .as_deref()
                                .is_some_and(|hw| hw.physical_read_blocked(address))
                            {
                                snapshot
                                    .take()
                                    .expect("validated physical load")
                                    .restore(context);
                                return hardware::deliver(
                                    context,
                                    MonitorEvent::address(0x01, address as u32),
                                );
                            }
                            // Bypass the virtual packet walker, retaining the full PA.
                            let value = if let Some(word) =
                                h.hardware.as_deref().and_then(|hw| hw.config_word(address))
                            {
                                word
                            } else if let Some(hw) =
                                h.hardware.as_deref().filter(|hw| hw.device_word(address))
                            {
                                if let Err(cause) = hw.device_extent(
                                    address,
                                    4,
                                    Target::ScalarWord,
                                    rax_core::error::MemoryAccessKind::Read,
                                ) {
                                    snapshot
                                        .take()
                                        .expect("validated physical load")
                                        .restore(context);
                                    return hardware::deliver(
                                        context,
                                        MonitorEvent::address(cause, address as u32),
                                    );
                                }
                                let word = hw.read_device(address).expect("Monitor address");
                                match memory.inner.scalar_endian() {
                                    Endian::Little => word,
                                    Endian::Big => word.swap_bytes(),
                                }
                            } else {
                                let mut bytes = [0; 4];
                                if let Err(fault) = memory.inner.read(address, &mut bytes) {
                                    snapshot
                                        .take()
                                        .expect("validated physical load")
                                        .restore(context);
                                    return BlockResult::Exit(memory_exit(
                                        fault,
                                        false,
                                        op.guest_pc,
                                    ));
                                }
                                match memory.inner.scalar_endian() {
                                    Endian::Little => u32::from_le_bytes(bytes),
                                    Endian::Big => u32::from_be_bytes(bytes),
                                }
                            };
                            context.write_vreg(dst, u64::from(value));
                        }
                    }
                    continue;
                }
                OpKind::HexagonSupervisor(access) => {
                    use rax_smir::ir::ops::HexagonSupervisorOp::{
                        Read, ReadThread, Return, Write, WriteInterrupt, WriteThread,
                    };
                    // The snapshot keeps the pre-packet S file across a pair
                    // exchange and rolls back a write if a peer access fails.
                    match access {
                        Read { dst, .. } | ReadThread { dst, .. } | Return { dst } => {
                            let index = access.index();
                            rte |= matches!(access, Return { .. });
                            let Some(ArchRegState::Hexagon(entry)) =
                                snapshot.as_ref().map(|s| &s.registers)
                            else {
                                return BlockResult::Exit(ExitReason::Unsupported {
                                    addr: op.guest_pc,
                                    operation: "missing Hexagon packet entry",
                                });
                            };
                            let hw = entry
                                .hardware
                                .as_deref()
                                .expect("admitted supervisor transfer");
                            let value = match access {
                                ReadThread { thread, .. } => hw.read_thread(index, thread),
                                _ => hw.read(index),
                            };
                            context.write_vreg(dst, u64::from(value));
                        }
                        WriteInterrupt { auto_disable, src } => {
                            let value = context.read_vreg(src) as u32;
                            if let ArchRegState::Hexagon(h) = &mut context.arch_regs {
                                h.hardware
                                    .as_deref_mut()
                                    .expect("admitted interrupt control")
                                    .update_interrupt(auto_disable, value);
                            }
                        }
                        Write { index, src } | WriteThread { index, src, .. } => {
                            let value = context.read_vreg(src) as u32;
                            if let ArchRegState::Hexagon(h) = &mut context.arch_regs {
                                let hw = h
                                    .hardware
                                    .as_deref_mut()
                                    .expect("admitted supervisor transfer");
                                match access {
                                    WriteThread { thread, .. } => {
                                        hw.write_thread(index, thread, value)
                                    }
                                    _ => hw.write(index, value),
                                }
                            }
                        }
                    }
                    continue;
                }
                OpKind::HexagonGuestRead { index, dst } => {
                    let value = if let Some(hw) = memory.hardware.registers.as_deref() {
                        hw.read_guest(index)
                    } else {
                        hvm::event_record(context)[index as usize]
                    };
                    context.write_vreg(dst, u64::from(value));
                    continue;
                }
                OpKind::HexagonGuestWrite { index, src } => {
                    let value = context.read_vreg(src) as u32;
                    if let ArchRegState::Hexagon(h) = &mut context.arch_regs
                        && let Some(hw) = h.hardware.as_deref_mut()
                    {
                        hw.write_guest(index, value);
                    } else {
                        hvm::event_record(context)[index as usize] = value;
                    }
                    continue;
                }
                _ => {}
            }
            software_trap |= matches!(op.kind, OpKind::Swi { .. });
            if let OpKind::Swi { imm } = op.kind
                && let Some(hw) = memory.hardware.registers.as_deref()
                && snapshot.is_some()
            {
                let Some(event) = MonitorEvent::trap(imm) else {
                    snapshot.take().expect("monitor packet").restore(context);
                    return BlockResult::Exit(ExitReason::Unsupported {
                        addr: op.guest_pc,
                        operation: "invalid Hexagon trap",
                    });
                };
                if hw.exception_active() {
                    snapshot.take().expect("monitor packet").restore(context);
                    return hardware::deliver(context, event);
                }
                hardware_trap = Some((event, op.guest_pc));
                continue;
            }
            if let OpKind::Swi { imm } = op.kind
                && memory.hvm.is_some()
                && snapshot.is_some()
            {
                match hvm::call(context, &memory, imm) {
                    Ok(None) => {}
                    Ok(Some(outcome)) => {
                        virtual_call = Some(outcome);
                        continue;
                    }
                    Err(reason) => {
                        snapshot.take().expect("HVM packet").restore(context);
                        return BlockResult::Exit(reason);
                    }
                }
            }
            // Vector guards always use the packet-entry P file.
            if matches!(op.kind, OpKind::HexagonCheckVectorWrites(_)) {
                continue;
            }
            if let OpKind::HexagonCheckGprWrites { mask, cond, sense } = op.kind {
                if let Some(predicate @ VReg::Virtual(_)) = cond
                    && (context.read_vreg(predicate) & 1 != 0) == sense
                {
                    if written_gprs & mask != 0 {
                        let initial = snapshot.take().expect("validated packet guard");
                        initial.restore(context);
                        return write_conflict();
                    }
                    written_gprs |= mask;
                }
                continue;
            }
            if let Some(profile) = op.kind.hexagon_clock_profile() {
                let clears_reservation = memory.writes.iter().any(|write| {
                    context
                        .exclusive_monitor
                        .should_clear_for_store(write.addr, write.data.len())
                });
                let isync = memory.fences.contains(&FenceKind::ISync);
                if let Err(error) = memory.commit() {
                    let initial = snapshot.take().unwrap();
                    let pc = initial.pc;
                    initial.restore(context);
                    return BlockResult::Exit(match error {
                        PacketCommitError::Unsupported => ExitReason::Unsupported {
                            addr: pc,
                            operation: "backend cannot publish a Hexagon packet atomically",
                        },
                        PacketCommitError::Memory(error) => memory_exit(error, true, pc),
                    });
                }
                if let (
                    Some(PacketSnapshot {
                        registers: ArchRegState::Hexagon(entry),
                        ..
                    }),
                    ArchRegState::Hexagon(h),
                ) = (snapshot.as_ref(), &mut context.arch_regs)
                {
                    if let (Some(hw), Some(old)) =
                        (h.hardware.as_deref_mut(), entry.hardware.as_deref())
                    {
                        for (at, value) in memory.hardware.devices.drain(..) {
                            hw.write_device(at, value);
                        }
                        if rte {
                            hw.return_from_exception(old.read(6));
                            rte = false;
                        }
                        hvx::retire(hw, entry, &mut h.v, &mut h.q);
                        hw.retire(old.read(18), std::mem::take(&mut launch_global));
                        h.upcycle = hw.pcycle();
                        h.utimer = hw.timer();
                    }
                    if let Some((trace, pc)) = pending_trace.take() {
                        h.trace_ports.publish(trace, pc, &entry.r);
                    }
                    h.fp_trap_enables =
                        fp::retire_enables(entry.fp_trap_enables, entry.usr, h.usr, isync);
                    if h.hardware.is_none() {
                        h.clocks.advance(
                            profile,
                            &mut h.upcycle,
                            &mut h.utimer,
                            rax_model_hexagon::clocks::PACKET_CYCLES,
                        );
                    }
                    if profile == rax_model_hexagon::clocks::Profile::CycleAndTimer {
                        let fp_trap = floating_point && fp::trap_pending(h.usr, h.fp_trap_enables);
                        let hw = entry.hardware.as_deref();
                        let counter = counters::Policy::new(
                            entry.hvm.as_ref(),
                            hw,
                            entry.user_packet_count_access,
                        );
                        let exception = counters::exception(
                            hw,
                            software_trap,
                            hardware_trap.map(|(event, _)| event),
                            memory.hardware.multiple.get(),
                        );
                        h.packet_count = counter.retire(
                            entry.packet_count,
                            entry.usr,
                            exception || fp_trap,
                            pending_count,
                        );
                    }
                }
                snapshot = None;
                if let Some(shadow) = &memory.hvm
                    && let ArchRegState::Hexagon(r) = &mut context.arch_regs
                    && let Some(vm) = &mut r.hvm
                {
                    // Keep a live vmsettime, event record or controller change.
                    // Only the MMIO device was modified on the shadow.
                    vm.time.timer = shadow.time.timer;
                    vm.retire();
                }
                if clears_reservation {
                    context.exclusive_monitor.clear();
                }
                context.pc = u64::from((op.guest_pc as u32).wrapping_add(4));
                context.arch_regs.set_pc(context.pc);
                context.insn_count = context.insn_count.saturating_add(1);
                retired += 1;
                if let Some(addr) = isdb_stop.take() {
                    return BlockResult::Exit(ExitReason::Breakpoint { addr });
                }
                if let Some(command) = thread_command.take()
                    && let Some(result) =
                        hardware::thread(context, command, memory.hardware.multiple.get())
                {
                    return result;
                }
                if let Some((event, pc)) = hardware_trap.take() {
                    context.pc = pc;
                    return hardware::deliver(context, event);
                }
                if let Some(outcome) = virtual_call.take() {
                    return hvm::resume(context, outcome);
                }
                let fp_trap = floating_point
                    && matches!(&context.arch_regs,
                    ArchRegState::Hexagon(h) if fp::trap_pending(h.usr, h.fp_trap_enables));
                let multiple = memory.hardware.multiple.get();
                let step = memory
                    .hardware
                    .registers
                    .as_deref()
                    .is_some_and(|hw| hw.single_step());
                if fp_trap || multiple || step {
                    // A terminator belongs only to the last packet. Resolve
                    // this packet's taken branch or call before trapping, but
                    // never run the next packet or a synthetic halt.
                    let last_packet = !block.ops[index + 1..]
                        .iter()
                        .any(|op| matches!(op.kind, OpKind::HexagonPacketBegin));
                    if last_packet
                        && matches!(
                            &block.terminator,
                            Terminator::Branch { .. }
                                | Terminator::CondBranch { .. }
                                | Terminator::IndirectBranch { .. }
                                | Terminator::Call {
                                    target: CallTarget::GuestAddr(_) | CallTarget::Indirect(_),
                                    ..
                                }
                                | Terminator::Return { .. }
                        )
                    {
                        let next =
                            match self.execute_terminator(context, memory.inner, &block.terminator)
                            {
                                BlockResult::Continue(addr)
                                | BlockResult::Exit(ExitReason::Return { to: addr }) => addr,
                                result => return result,
                            };
                        context.pc = u64::from(next as u32);
                        context.arch_regs.set_pc(context.pc);
                    }
                    if !fp_trap {
                        let cause = if multiple {
                            0x44
                        } else {
                            MonitorEvent::SINGLE_STEP
                        };
                        return hardware::deliver(context, MonitorEvent::fault(cause));
                    }
                    if memory.hardware.registers.is_some() {
                        // The commit op carries the PC of the last word.
                        // Preserve the resolved successor for flat/HVM only.
                        context.pc = op.guest_pc;
                        context.arch_regs.set_pc(context.pc);
                    }
                    return BlockResult::Exit(ExitReason::Interrupt {
                        vector: fp::FP_TRAP,
                    });
                }
                continue;
            }
            if matches!(op.kind, OpKind::LoadExclusive { .. })
                && memory.packet_reservations().is_none()
            {
                let pc = snapshot.as_ref().map_or(op.guest_pc, |state| state.pc);
                if let Some(initial) = snapshot.take() {
                    initial.restore(context);
                }
                return BlockResult::Exit(ExitReason::Unsupported {
                    addr: pc,
                    operation: "memory backend lacks Hexagon packet reservations",
                });
            }
            floating_point |= op.kind.is_hexagon_fp();
            if snapshot.is_some()
                && !matches!(
                    op.kind,
                    OpKind::AtomicStore {
                        width: MemWidth::B4 | MemWidth::B8,
                        order: MemoryOrder::Release,
                        ..
                    }
                )
                && matches!(
                    op.kind,
                    OpKind::AtomicLoad { .. }
                        | OpKind::AtomicStore { .. }
                        | OpKind::AtomicRmw { .. }
                        | OpKind::Cas { .. }
                        | OpKind::CasPair { .. }
                        | OpKind::AtomicCmpXadd { .. }
                )
            {
                let initial = snapshot.take().unwrap();
                let pc = initial.pc;
                initial.restore(context);
                return BlockResult::Exit(ExitReason::Unsupported {
                    addr: pc,
                    operation: "non-Hexagon atomic operation inside a Hexagon packet",
                });
            }
            memory.target = match op.kind {
                _ if !memory.active => Target::Ordinary,
                OpKind::Load {
                    width: MemWidth::B4,
                    ..
                }
                | OpKind::Store {
                    width: MemWidth::B4,
                    ..
                }
                | OpKind::PredLoad {
                    width: MemWidth::B4,
                    ..
                }
                | OpKind::PredStore {
                    width: MemWidth::B4,
                    ..
                } => Target::ScalarWord,
                OpKind::LoadExclusive { .. } | OpKind::StoreExclusive { .. } => Target::Exclusive,
                OpKind::HvxIndexed(indexed) => {
                    if let HvxIndexedAccess::Gather { dst, .. } = indexed.access {
                        gather = Some(dst);
                    }
                    Target::Indexed
                }
                OpKind::HvxMemory(line) if matches!(line.access, HvxAccess::Store { src, .. } if Some(src) == gather) => {
                    Target::Indexed
                }
                OpKind::HvxMemory(_) | OpKind::VHist { .. } => Target::Vector,
                _ => Target::Ordinary,
            };
            let result = if let OpKind::HexagonLoadBytes {
                dst,
                ref addr,
                width,
            } = op.kind
            {
                // Both legal widths were checked before the first packet.
                // The four-byte form is still a byte sequence.
                let address = self.compute_address(context, addr);
                let mut bytes = [0; 4];
                memory
                    .read(address, &mut bytes[..width.bytes() as usize])
                    .map(|()| {
                        context.write_vreg(dst, u64::from(u32::from_le_bytes(bytes)));
                    })
            } else if let OpKind::HexagonZeroLine { ref addr } = op.kind {
                memory.write(self.compute_address(context, addr), &[0; 32])
            } else {
                self.execute_op(context, &mut memory, op)
            };
            if let Err(error) = result {
                let pc = if let Some(initial) = snapshot.take() {
                    let pc = initial.pc;
                    initial.restore(context);
                    pc
                } else {
                    op.guest_pc
                };
                let reason = memory.walk_exit(pc, error, op.kind.writes_memory());
                return memory.hardware.failure(context, reason);
            }
            if let Some(mut reason) = context.exit_reason.take() {
                if let Some(initial) = snapshot.take() {
                    if let ExitReason::AlignmentFault { pc, .. } = &mut reason {
                        *pc = initial.pc;
                    }
                    initial.restore(context);
                }
                return memory.hardware.failure(context, reason);
            }
        }
        let result = self.execute_terminator(context, memory.inner, &block.terminator);
        if let BlockResult::Continue(addr) = result {
            let addr = u64::from(addr as u32);
            context.pc = addr;
            context.arch_regs.set_pc(addr);
            BlockResult::Continue(addr)
        } else {
            result
        }
    }
}
