//! An issued packet sees one JTLB and privilege level. Record precise
//! faults until rollback, and overlapping matches until retirement.
use super::*;
use rax_core::error::MemoryAccessKind;
use rax_model_hexagon::HexagonHardware;
use std::cell::Cell;

#[derive(Default)]
pub(super) struct Translation {
    pub(super) registers: Option<Box<HexagonHardware>>,
    // Replay the shadow's port writes against live hardware only after
    // all fallible packet effects have succeeded.
    pub(super) devices: Vec<(u64, u32)>,
    pub(super) multiple: Cell<bool>,
    pub(super) fault: Cell<Option<(u8, u32)>>,
    pub(super) pc: u32,
}

impl Translation {
    pub(super) fn enabled(&self) -> bool {
        self.registers
            .as_deref()
            .is_some_and(|hw| hw.mmu_enabled() || hw.devices.is_some())
    }

    pub(super) fn walk(
        &self,
        addr: GuestAddr,
        access: MemoryAccessKind,
        target: Target,
        force_user: bool,
    ) -> Result<(GuestAddr, usize), MemoryError> {
        let address = u32::try_from(addr).map_err(|_| MemoryError::OutOfBounds { addr })?;
        let hw = self
            .registers
            .as_deref()
            .expect("active hardware translation");
        let fault = |cause| {
            self.fault.set(Some((cause, address)));
            MemoryError::PageFault {
                addr,
                write: access == MemoryAccessKind::Write,
                user: force_user || hw.privilege() == rax_model_hexagon::HexagonPrivilege::User,
            }
        };
        if !hw.mmu_enabled() {
            let len = target
                .hardware_extent(addr, usize::MAX, 0)
                .ok_or_else(|| fault(0x26))?;
            return hw
                .device_extent(addr, len, target, access)
                .map(|n| (addr, n))
                .map_err(fault);
        }
        let hit = hw
            .translate_as(
                address,
                access,
                self.pc,
                target,
                if force_user {
                    rax_model_hexagon::HexagonPrivilege::User
                } else {
                    hw.privilege()
                },
            )
            .map_err(fault)?;
        if hit.multiple {
            self.multiple.set(true);
        }
        Ok((hit.physical, hit.remaining))
    }

    pub(super) fn failure(&self, context: &mut SmirContext, reason: ExitReason) -> BlockResult {
        match self.fault.take() {
            Some((cause, address)) => deliver(context, MonitorEvent::address(cause, address)),
            None => BlockResult::Exit(reason),
        }
    }
}

pub(super) fn interrupt(context: &mut SmirContext) -> Option<BlockResult> {
    let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
        return None;
    };
    let hw = h.hardware.as_deref_mut()?;
    use rax_model_hexagon::hardware::LockPoll;
    match hw.poll_lock() {
        LockPoll::Waiting => return Some(BlockResult::Exit(ExitReason::Halt)),
        LockPoll::Vector(target) => {
            context.exclusive_monitor.clear();
            context.pc = target.into();
            context.arch_regs.set_pc(context.pc);
            return Some(BlockResult::Continue(context.pc));
        }
        LockPoll::Ready => {}
    }
    let next = hw.take_interrupt(context.pc as u32);
    if hw.devices.is_some() {
        h.utimer = hw.timer();
    }
    let Some(pc) = next else {
        return hw.idle().then_some(BlockResult::Exit(ExitReason::Halt));
    };
    context.exclusive_monitor.clear();
    context.pc = pc.into();
    context.arch_regs.set_pc(context.pc);
    Some(BlockResult::Continue(context.pc))
}

pub(super) fn thread(
    context: &mut SmirContext,
    (command, mask): (rax_model_hexagon::decode::ThreadCommand, Option<u32>),
    multiple: bool,
) -> Option<BlockResult> {
    use rax_model_hexagon::decode::ThreadCommand;
    if multiple && !matches!(command, ThreadCommand::Start | ThreadCommand::Nmi) {
        return None;
    }
    let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
        return None;
    };
    let hw = h.hardware.as_deref_mut()?;
    if !hw.select_threads(command, mask) {
        return None;
    }
    if let Some(target) = hw.thread_command(command, context.pc as u32) {
        hvx::project(hw, &mut h.v, &mut h.q);
        context.exclusive_monitor.clear();
        context.pc = target.into();
        context.arch_regs.set_pc(context.pc);
        return Some(BlockResult::Continue(context.pc));
    }
    if command == ThreadCommand::Stop {
        context.exclusive_monitor.clear();
    }
    hw.idle().then_some(BlockResult::Exit(ExitReason::Halt))
}

pub(super) fn handle_exit(context: &mut SmirContext, result: BlockResult) -> BlockResult {
    let event = match result {
        BlockResult::Exit(ExitReason::Interrupt { vector }) => MonitorEvent::fault(vector),
        BlockResult::Exit(ExitReason::AlignmentFault {
            access, address, ..
        }) => MonitorEvent::alignment(access, address as u32),
        other => return other,
    };
    deliver(context, event)
}

pub(super) fn deliver(context: &mut SmirContext, event: MonitorEvent) -> BlockResult {
    let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
        return BlockResult::Exit(ExitReason::Unsupported {
            addr: context.pc,
            operation: "missing Hexagon hardware state",
        });
    };
    let Some(hw) = h.hardware.as_deref_mut() else {
        return BlockResult::Exit(ExitReason::Unsupported {
            addr: context.pc,
            operation: "missing Monitor",
        });
    };
    let pc = context.pc as u32;
    if hw.defer_miss(event, pc) {
        return BlockResult::Exit(ExitReason::Halt);
    }
    let delivery = hw.deliver(event, pc, &mut h.r);
    h.sp = h.r[29];
    h.fp = h.r[30];
    h.lr = h.r[31];
    if delivery.entered_handler {
        context.exclusive_monitor.clear();
    }
    context.pc = delivery.target.into();
    context.arch_regs.set_pc(context.pc);
    BlockResult::Continue(context.pc)
}

impl PacketMemory<'_> {
    /// A solo transfer snapshots the complete source before staging the
    /// translated destination. A fault cannot publish a partial buffer.
    pub(super) fn memory_copy(
        &mut self,
        destination: u32,
        source: u32,
        modifier: u32,
    ) -> Result<(), MonitorEvent> {
        let hw = self
            .hardware
            .registers
            .as_deref()
            .ok_or_else(|| MonitorEvent::fault(0x15))?;
        let request = hw
            .memory_copy_plan(self.hardware.pc, destination, source, modifier)
            .map_err(|(cause, address)| MonitorEvent::address(cause, address))?;
        self.inner
            .probe(request.source, request.bytes, false)
            .map_err(|_| MonitorEvent::address(0x26, source))?;
        self.inner
            .probe_write(request.destination, request.bytes)
            .map_err(|_| MonitorEvent::address(0x26, destination))?;
        let mut data = vec![0; request.bytes];
        self.inner
            .read(request.source, &mut data)
            .map_err(|_| MonitorEvent::address(0x26, source))?;
        self.writes.push(PacketWrite {
            addr: request.destination,
            data,
        });
        if request.multiple {
            self.hardware.multiple.set(true);
        }
        Ok(())
    }

    pub(super) fn translate_span(
        &self,
        at: GuestAddr,
        write: bool,
        size: usize,
        first_bank: &mut Option<bool>,
    ) -> Result<(GuestAddr, usize), MemoryError> {
        let (physical, remaining) = self.translate(at, write)?;
        if self.target.vector()
            && (size > remaining || first_bank.is_some())
            && let Some(hw) = self.hardware.registers.as_deref()
            && let Err(cause) = hw.check_vector_fragment(first_bank, physical)
        {
            self.hardware.fault.set(Some((cause, at as u32)));
            return Err(MemoryError::PageFault {
                addr: at,
                write,
                user: hw.privilege() == rax_model_hexagon::HexagonPrivilege::User,
            });
        }
        Ok((physical, remaining.min(size)))
    }

    /// An encoded block is a candidate for execution, not an instruction
    /// source. Check each word against the same fetch path as the CPU,
    /// before taking the snapshot for data and register rollback.
    pub(super) fn cached_fetch(
        &mut self,
        context: &mut SmirContext,
        pc: GuestAddr,
        body: &[SmirOp],
    ) -> Option<BlockResult> {
        let reject = |operation| {
            Some(BlockResult::Exit(ExitReason::Unsupported {
                addr: pc,
                operation,
            }))
        };
        let Some(end) = body
            .iter()
            .find(|op| op.kind.hexagon_clock_profile().is_some())
        else {
            return reject("missing Hexagon packet boundary");
        };
        let OpKind::HexagonEncodedCommit { isa, words } = end.kind else {
            return reject("missing Hexagon instruction image");
        };
        let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
            return reject("missing Hexagon hardware");
        };
        let hw = h.hardware.as_deref_mut().expect("active instruction cache");
        let delta = (end.guest_pc as u32).wrapping_sub(pc as u32);
        if hw.read(29) as u8 != HexagonHardware::revision(isa) || delta > 12 || delta & 3 != 0 {
            return reject("invalid Hexagon instruction image");
        }
        let count = (delta / 4 + 1) as usize;
        if words[count..].iter().any(|&w| w != 0)
            || words[..count]
                .iter()
                .enumerate()
                .any(|(i, w)| matches!((w >> 14) & 3, 0 | 3) != (i + 1 == count))
        {
            return reject("invalid Hexagon packet parse");
        }
        for (i, &word) in words[..count].iter().enumerate() {
            let at = (pc as u32).wrapping_add(4 * i as u32);
            let request = match hw.instruction_fetch(at, pc as u32) {
                Ok(request) => request,
                Err(cause) => return Some(deliver(context, MonitorEvent::address(cause, at))),
            };
            if request.multiple {
                self.hardware.multiple.set(true);
            }
            let result = request.read(self.inner.scalar_endian() == Endian::Big, |pa, bytes| {
                self.inner
                    .hexagon_instruction_bytes(pa, bytes)
                    .ok_or(ExitReason::Unsupported {
                        addr: pc,
                        operation: "missing Hexagon instruction backing",
                    })?
                    .map_err(|error| memory_exit(error, false, pc))
            });
            let (fetched, fill) = match result {
                Ok(result) => result,
                Err(reason) => return Some(BlockResult::Exit(reason)),
            };
            if let Some(fill) = fill {
                hw.publish_fill(fill);
            }
            if word != fetched {
                return reject("stale Hexagon packet image");
            }
        }
        None
    }
}

#[cfg(feature = "guest-hexagon")]
impl SmirInterpreter {
    pub(super) fn execute_core_thread(
        &self,
        core: &rax_isa_hexagon::HexagonCore,
        context: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        block: &SmirBlock,
        limit: u64,
    ) -> BlockResult {
        let unsupported = || {
            BlockResult::Exit(ExitReason::Unsupported {
                addr: block.ops.first().map_or(0, |op| op.guest_pc),
                operation: "invalid Hexagon Monitor thread",
            })
        };
        let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
            return unsupported();
        };
        let Some(local) = h.hardware.as_deref_mut() else {
            return unsupported();
        };
        if h.hvm.is_some() {
            return unsupported();
        }
        let Ok(issue) = core.begin_smir(local) else {
            return unsupported();
        };
        h.upcycle = local.pcycle();
        h.utimer = u64::from(local.read(56)) | (u64::from(local.read(57)) << 32);
        let redirect = local.pending_target(context.pc as u32);
        hvx::project(local, &mut h.v, &mut h.q);
        if let Some(target) = redirect {
            context.exclusive_monitor.clear();
            context.pc = target.into();
            h.pc = target;
            if block.ops.first().is_none_or(|op| op.guest_pc != context.pc) {
                issue.publish(local);
                return BlockResult::Continue(context.pc);
            }
        }
        let result = self.execute_hexagon_local(context, memory, block, limit);
        if let ArchRegState::Hexagon(h) = &context.arch_regs
            && let Some(local) = h.hardware.as_deref()
        {
            issue.publish(local);
        }
        result
    }
}
