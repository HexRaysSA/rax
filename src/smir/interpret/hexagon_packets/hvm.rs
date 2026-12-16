//! Translate before packet forwarding and before creating physical LL/SC
//! witnesses. The logical backing alone receives the committed write list.
use super::*;
use crate::error::MemoryAccessKind::{self, Fetch, Read, Write};
use crate::isa::hexagon::hvm::events::{CallError, Event, Resume};
use crate::isa::hexagon::{HexagonHvm, HexagonHvmFault};

#[derive(Clone, Copy)]
pub(super) enum WalkFailure {
    NoDescriptorAccess,
    VectorDevice,
    Fault(HexagonHvmFault),
}

impl PacketMemory<'_> {
    fn descriptor(&self, logical: u32, bytes: &mut [u8], missing: &mut bool) -> bool {
        if CometTimer::contains(logical) {
            return false;
        }
        match self.inner.hexagon_descriptor(logical, bytes) {
            Some(result) => result.is_ok(),
            None => {
                *missing = true;
                false
            }
        }
    }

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
        self.walk_as(addr, access, false)
    }

    pub(super) fn walk_as(
        &self,
        addr: GuestAddr,
        access: MemoryAccessKind,
        force_user: bool,
    ) -> Result<(GuestAddr, usize), MemoryError> {
        let write = access == Write;
        // A fetch can follow a vector operation in the preceding packet.
        let target = if force_user || access == Fetch {
            Target::Ordinary
        } else {
            self.target
        };
        if self.hardware.enabled() || (target.vector() && self.hardware.registers.is_some()) {
            return self.hardware.walk(addr, access, target, force_user);
        }
        let device = || {
            self.walk_failure.set(Some(WalkFailure::VectorDevice));
            MemoryError::PageFault {
                addr,
                write,
                user: self.hvm.as_ref().is_some_and(|vm| vm.user),
            }
        };
        let Some(vm) = &self.hvm else {
            let remaining = target
                .extent(addr as u32, usize::MAX, None)
                .ok_or_else(device)?;
            return Ok((addr, remaining));
        };
        let address = u32::try_from(addr).map_err(|_| MemoryError::OutOfBounds { addr })?;
        let mut missing = false;
        let result = vm.map.translate(
            address,
            access,
            force_user || vm.user,
            vm.endian,
            |logical, bytes| self.descriptor(logical, bytes, &mut missing),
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
                user: force_user || vm.user,
            }
        })?;
        let logical = u64::from(translated.logical);
        let remaining = target
            .extent(
                translated.logical,
                translated.remaining(),
                Some(translated.cache),
            )
            .ok_or_else(device)?;
        // HVM §9.2: an otherwise valid translation may select logical
        // memory outside the machine. Preserve the faulting virtual byte.
        let assigned = if CometTimer::contains(translated.logical) {
            target == Target::ScalarWord && CometTimer::word(translated.logical)
        } else {
            !matches!(
                self.inner.probe(logical, 1, write),
                Err(MemoryError::OutOfBounds { .. })
            )
        };
        if !assigned {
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
                user: force_user || vm.user,
            });
        }
        Ok((logical, remaining))
    }

    pub(super) fn check_icinva(&self, pc: GuestAddr, address: u32) -> Result<bool, ExitReason> {
        use crate::isa::hexagon::memory_access::icinva_fault;
        // Walk descriptors, without fetching a byte or probing the target device.
        let hit = if self.hardware.enabled() {
            self.hardware
                .walk(address.into(), Fetch, Target::InstructionProbe, false)
        } else {
            self.walk(address.into(), Fetch)
        };
        let Err(error) = hit else {
            return Ok(true);
        };
        if let Some((cause, at)) = self.hardware.fault.take() {
            let Some(cause) = icinva_fault(cause) else {
                return Ok(false);
            };
            self.hardware.fault.set(Some((cause, at)));
        }
        let reason = self.walk_exit(pc, error, false);
        if matches!(reason, ExitReason::HexagonHvmFault {
            fault: HexagonHvmFault::Access { cause, .. }, ..
        } if icinva_fault(cause).is_none())
        {
            return Ok(false);
        }
        Err(reason)
    }

    /// Lifting a supplied byte slice does not grant permission to execute
    /// it. Each word, including an extender across a page boundary, must
    /// pass the current execute check before any packet effect.
    pub(super) fn check_fetch(&self, pc: GuestAddr, body: &[SmirOp]) -> Result<(), ExitReason> {
        let last = body
            .iter()
            .find(|op| op.kind.hexagon_clock_profile().is_some())
            .ok_or(ExitReason::Unsupported {
                addr: pc,
                operation: "incomplete Hexagon packet",
            })?;
        let bytes = (last.guest_pc as u32).wrapping_sub(pc as u32);
        if pc & 3 != 0 {
            return Err(ExitReason::AlignmentFault {
                pc,
                address: pc,
                alignment: 4,
                access: Fetch,
            });
        }
        if bytes > 12 || bytes & 3 != 0 {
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
            // The flat Monitor accepts supplied code like the standalone
            // profile. The walk still rejects a fetch through a device port.
            if self
                .hardware
                .registers
                .as_deref()
                .is_some_and(|hw| !hw.mmu_enabled())
            {
                continue;
            }
            if let Err(error) = self.inner.probe(logical, 4, false) {
                if self.hardware.enabled() {
                    return Err(memory_exit(error, false, pc));
                }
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
            Some(WalkFailure::VectorDevice) => ExitReason::Interrupt {
                vector: crate::isa::hexagon::indexed::VMEM_ADDRESS_ERROR,
            },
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

/// Poll an eligible virtual interrupt before checking fetch permission.
/// The saved link points to the still unissued packet. A disabled-IE
/// wake can change R0 without leaving this block.
pub(super) fn interrupt(context: &mut SmirContext, ops: &[SmirOp]) -> Option<BlockResult> {
    let ArchRegState::Hexagon(regs) = &mut context.arch_regs else {
        return None;
    };
    let vm = regs.hvm.as_mut()?;
    let (action, idle) = vm.poll_timed_interrupt(context.pc as u32, &mut regs.r);
    if idle != 0 {
        let profile = ops
            .iter()
            .find_map(|op| op.kind.hexagon_clock_profile())
            .expect("validated Hexagon packet");
        regs.clocks
            .advance(profile, &mut regs.upcycle, &mut regs.utimer, idle);
    }
    let action = action?;
    regs.sp = regs.r[29];
    Some(resume(context, action))
}

pub(super) fn check_guest_register(context: &SmirContext, index: u8) -> Result<(), ExitReason> {
    let result = match &context.arch_regs {
        ArchRegState::Hexagon(regs) => match (regs.hardware.as_deref(), regs.hvm.as_ref()) {
            (Some(hw), None) => hw.check_guest_register(index),
            (None, Some(vm)) => vm.check_guest_register(index),
            _ => Err(crate::isa::hexagon::hardware::GUEST_PRIVILEGE),
        },
        _ => {
            return Err(ExitReason::Unsupported {
                addr: context.pc,
                operation: "missing Hexagon G4 state",
            });
        }
    };
    result.map_err(|vector| ExitReason::Interrupt { vector })
}

/// Called only after packet entry has checked every G4 operand.
pub(super) fn event_record(context: &mut SmirContext) -> &mut [u32; 4] {
    let ArchRegState::Hexagon(regs) = &mut context.arch_regs else {
        unreachable!("validated Hexagon execution context")
    };
    &mut regs
        .hvm
        .as_mut()
        .expect("checked guest execution profile")
        .events
        .record
}

/// Every successful HVM virtual instruction is a block boundary. The next fetch can
/// use a different virtual map, privilege level, or event PC.
pub(super) fn call(
    context: &mut SmirContext,
    memory: &PacketMemory<'_>,
    word: u32,
) -> Result<Option<Resume>, ExitReason> {
    let ArchRegState::Hexagon(regs) = &mut context.arch_regs else {
        return Ok(None);
    };
    let Some(vm) = &mut regs.hvm else {
        return Ok(None);
    };
    let outcome = if let Some((reg, imm)) = crate::isa::hexagon::hvm::trap_operands(word) {
        let mut missing = false;
        vm.service(reg, imm, &mut regs.r, |at, bytes| {
            memory.descriptor(at, bytes, &mut missing)
        })
        .map_err(|why| match why {
            CallError::Translation(_) if missing => ExitReason::Unsupported {
                addr: context.pc,
                operation: "backend cannot read Hexagon HVM descriptors",
            },
            CallError::Translation(fault) => ExitReason::HexagonHvmFault {
                pc: context.pc,
                fault,
            },
            CallError::Privilege => ExitReason::Interrupt { vector: 0x1b },
            CallError::Unsupported => ExitReason::Unsupported {
                addr: context.pc,
                operation: "unsupported HVM trap1 service",
            },
        })?
    } else if let Ok(imm) = u8::try_from(word) {
        vm.dispatch(
            Event::Trap(imm),
            (context.pc as u32).wrapping_add(4),
            &mut regs.r,
        )
    } else {
        return Ok(None);
    };
    regs.sp = regs.r[29];
    Ok(Some(outcome))
}

pub(super) fn resume(context: &mut SmirContext, outcome: Resume) -> BlockResult {
    match outcome {
        Resume::Next => {}
        Resume::Transfer(target) => {
            context.pc = u64::from(target);
            context.arch_regs.set_pc(context.pc);
        }
        Resume::Stop | Resume::Wait => return BlockResult::Exit(ExitReason::Halt),
    }
    BlockResult::Continue(context.pc)
}

/// Called only after the packet snapshot has been restored or completely
/// committed. Keep typed diagnostics for unhandled, pre-vector exits.
pub(super) fn deliver(context: &mut SmirContext, result: BlockResult) -> BlockResult {
    let ArchRegState::Hexagon(regs) = &mut context.arch_regs else {
        return result;
    };
    let Some(vm) = &mut regs.hvm else {
        return result;
    };
    let BlockResult::Exit(reason) = &result else {
        return result;
    };
    let event = match reason {
        ExitReason::HexagonHvmFault { fault, .. } => match *fault {
            HexagonHvmFault::Access { cause, address } => Event::Exception {
                cause: u16::from(cause),
                address: Some(address),
            },
            HexagonHvmFault::InvalidMap { .. } => Event::MachineCheck(3),
        },
        ExitReason::AlignmentFault {
            access, address, ..
        } => Event::alignment(*access, *address as u32),
        ExitReason::Interrupt { vector } => Event::exception(u16::from(*vector)),
        _ => return result,
    };
    let action = vm.dispatch(event, context.pc as u32, &mut regs.r);
    regs.sp = regs.r[29];
    if action == Resume::Stop {
        result
    } else {
        resume(context, action)
    }
}
