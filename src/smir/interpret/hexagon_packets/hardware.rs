//! An issued packet sees one JTLB and privilege level. Record precise
//! faults until rollback, and overlapping matches until retirement.
use super::*;
use crate::error::MemoryAccessKind;
use crate::isa::hexagon::HexagonHardware;
use std::cell::Cell;

#[derive(Default)]
pub(super) struct Translation {
    pub(super) registers: Option<Box<HexagonHardware>>,
    pub(super) multiple: Cell<bool>,
    pub(super) fault: Cell<Option<(u8, u32)>>,
    pub(super) pc: u32,
}

impl Translation {
    pub(super) fn enabled(&self) -> bool {
        self.registers
            .as_deref()
            .is_some_and(HexagonHardware::mmu_enabled)
    }

    pub(super) fn walk(
        &self,
        addr: GuestAddr,
        access: MemoryAccessKind,
        target: Target,
    ) -> Result<(GuestAddr, usize), MemoryError> {
        let address = u32::try_from(addr).map_err(|_| MemoryError::OutOfBounds { addr })?;
        let hw = self
            .registers
            .as_deref()
            .expect("active hardware translation");
        let hit = hw
            .translate(address, access, self.pc, target)
            .map_err(|cause| {
                self.fault.set(Some((cause, address)));
                MemoryError::PageFault {
                    addr,
                    write: access == MemoryAccessKind::Write,
                    user: hw.privilege() == crate::isa::hexagon::HexagonPrivilege::User,
                }
            })?;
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
    let pc = h
        .hardware
        .as_deref_mut()?
        .take_interrupt(context.pc as u32)?;
    context.exclusive_monitor.clear();
    context.pc = pc.into();
    context.arch_regs.set_pc(context.pc);
    Some(BlockResult::Continue(context.pc))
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
    context.pc = if let Some(target) = hw.virtual_instruction(event, pc, &mut h.r) {
        h.sp = h.r[29];
        h.fp = h.r[30];
        h.lr = h.r[31];
        u64::from(target)
    } else {
        context.exclusive_monitor.clear();
        u64::from(hw.enter_event(event, pc))
    };
    context.arch_regs.set_pc(context.pc);
    BlockResult::Continue(context.pc)
}
