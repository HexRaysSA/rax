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
            Some((cause, address)) => deliver(context, cause, address),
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
    context.pc = pc.into();
    context.arch_regs.set_pc(context.pc);
    Some(BlockResult::Continue(context.pc))
}

pub(super) fn deliver(context: &mut SmirContext, cause: u8, address: u32) -> BlockResult {
    let ArchRegState::Hexagon(h) = &mut context.arch_regs else {
        return BlockResult::Exit(ExitReason::Interrupt { vector: cause });
    };
    let Some(vector) = h
        .hardware
        .as_deref_mut()
        .and_then(|hw| hw.enter_memory_event(cause, address, context.pc as u32))
    else {
        return BlockResult::Exit(ExitReason::Interrupt { vector: 3 });
    };
    context.pc = vector.into();
    context.arch_regs.set_pc(context.pc);
    BlockResult::Continue(context.pc)
}
