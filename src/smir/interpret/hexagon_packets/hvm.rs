//! Translate before packet forwarding and before creating physical LL/SC
//! witnesses. The logical backing alone receives the committed write list.
use super::*;
use crate::error::MemoryAccessKind::{self, Fetch, Read, Write};
use crate::isa::hexagon::{HexagonHvm, HexagonHvmFault};

#[derive(Clone, Copy)]
pub(super) enum WalkFailure {
    NoDescriptorAccess,
    Fault(HexagonHvmFault),
}

impl PacketMemory<'_> {
    pub(super) fn translate(
        &self,
        addr: GuestAddr,
        write: bool,
    ) -> Result<(GuestAddr, usize), MemoryError> {
        self.walk(addr, if write { Write } else { Read })
    }

    fn walk(
        &self,
        addr: GuestAddr,
        access: MemoryAccessKind,
    ) -> Result<(GuestAddr, usize), MemoryError> {
        let Some(vm) = &self.hvm else {
            return Ok((addr, usize::MAX));
        };
        let write = access == Write;
        let address = u32::try_from(addr).map_err(|_| MemoryError::OutOfBounds { addr })?;
        let mut missing = false;
        let result =
            vm.map.translate(
                address,
                access,
                vm.user,
                vm.endian,
                |logical, bytes| match self.inner.hexagon_descriptor(logical, bytes) {
                    Some(result) => result.is_ok(),
                    None => {
                        missing = true;
                        false
                    }
                },
            );
        let translated = result.map_err(|fault| {
            self.walk_failure.set(Some(if missing {
                WalkFailure::NoDescriptorAccess
            } else {
                WalkFailure::Fault(fault)
            }));
            MemoryError::PageFault {
                addr,
                write,
                user: vm.user,
            }
        })?;
        let logical = u64::from(translated.logical);
        // HVM §9.2: an otherwise valid translation may select logical
        // memory outside the machine. Preserve the faulting virtual byte.
        if let Err(MemoryError::OutOfBounds { .. }) = self.inner.probe(logical, 1, write) {
            self.walk_failure
                .set(Some(WalkFailure::Fault(HexagonHvmFault::Access {
                    address,
                    cause: match access {
                        Fetch => 0x11,
                        Read => 0x22,
                        Write => 0x23,
                    },
                })));
            return Err(MemoryError::PageFault {
                addr,
                write,
                user: vm.user,
            });
        }
        Ok((logical, translated.remaining()))
    }

    /// Lifting a supplied byte slice does not grant permission to execute
    /// it. Each word, including an extender across a page boundary, must
    /// pass the current HVM execute check before any packet effect.
    pub(super) fn check_fetch(&self, pc: GuestAddr, body: &[SmirOp]) -> Result<(), ExitReason> {
        let last = body
            .iter()
            .find(|op| matches!(op.kind, OpKind::HexagonPacketCommit))
            .ok_or(ExitReason::Unsupported {
                addr: pc,
                operation: "incomplete Hexagon packet",
            })?;
        let bytes = (last.guest_pc as u32).wrapping_sub(pc as u32);
        if bytes > 12 || bytes & 3 != 0 || pc & 3 != 0 {
            return Err(ExitReason::Unsupported {
                addr: pc,
                operation: "invalid HVM packet span",
            });
        }
        for offset in (0..=bytes).step_by(4) {
            let at = (pc as u32).wrapping_add(offset);
            let (logical, _) = self
                .walk(u64::from(at), Fetch)
                .map_err(|error| self.walk_exit(pc, error, false))?;
            if self.inner.probe(logical, 4, false).is_err() {
                return Err(ExitReason::HexagonHvmFault {
                    pc,
                    fault: HexagonHvmFault::Access {
                        address: at,
                        cause: 0x11,
                    },
                });
            }
        }
        Ok(())
    }

    pub(super) fn walk_exit(&self, pc: GuestAddr, error: MemoryError, write: bool) -> ExitReason {
        match self.walk_failure.take() {
            Some(WalkFailure::NoDescriptorAccess) => ExitReason::Unsupported {
                addr: pc,
                operation: "backend cannot read Hexagon HVM descriptors",
            },
            Some(WalkFailure::Fault(fault)) => ExitReason::HexagonHvmFault { pc, fault },
            None => memory_exit(error, write, pc),
        }
    }
}

pub(super) fn state(context: &SmirContext) -> Option<HexagonHvm> {
    let ArchRegState::Hexagon(regs) = &context.arch_regs else {
        return None;
    };
    regs.hvm.clone()
}

/// Successful virtual calls retire the solo packet, then continue with the
/// next fetch under the new mapping. Flat contexts retain the supervisor exit.
pub(super) fn call(context: &mut SmirContext, word: u32) -> Result<bool, ExitReason> {
    let ArchRegState::Hexagon(regs) = &mut context.arch_regs else {
        return Ok(false);
    };
    let Some(vm) = &mut regs.hvm else {
        return Ok(false);
    };
    let Some((reg, imm)) = crate::isa::hexagon::hvm::trap_operands(word) else {
        return Ok(false);
    };
    if vm.user {
        return Err(ExitReason::Interrupt { vector: 0x1b });
    }
    if reg == 0
        && let Some(status) = vm.memory_call(imm, regs.r[0], regs.r[1])
    {
        regs.set_r(0, status);
        return Ok(true);
    }
    Err(ExitReason::Unsupported {
        addr: context.pc,
        operation: "unsupported HVM trap1 service",
    })
}
