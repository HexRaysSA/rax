//! Direct CPU boundary for HVM events. Slot exceptions arrive here after
//! rollback. FP traps arrive after packet retirement, with the resolved PC.
use super::*;
use crate::isa::hexagon::hvm::events::{CallError, Event, Resume};

impl HexagonVcpu {
    pub(super) fn invalid_packet(&self, pc: u32, diagnosis: String) -> Error {
        if self.hvm.is_some() {
            Error::InvalidInstruction {
                pc: u64::from(pc),
                diagnosis,
            }
        } else {
            Error::Emulator(diagnosis)
        }
    }

    pub(super) fn virtual_instruction(
        &mut self,
        service: Option<u8>,
        number: u8,
        packet_pc: u32,
        outputs: &mut [Option<u32>; 32],
        branch: &mut Option<BranchTarget>,
    ) -> Result<Option<VcpuExit>> {
        let Some(vm) = &mut self.hvm else {
            return if service.is_none() {
                Ok(Some(VcpuExit::Shutdown))
            } else {
                Err(Error::Emulator(
                    "Hexagon trap1 requires a supervisor or HVM".into(),
                ))
            };
        };
        let mut r = self.regs.r;
        let resume = if let Some(reg) = service {
            match vm.service(reg, number, &mut r) {
                Ok(resume) => resume,
                Err(CallError::Privilege) => return Ok(Some(VcpuExit::Exception(0x1b))),
                Err(CallError::Unsupported) => {
                    return Err(Error::Emulator(format!(
                        "unsupported HVM trap1(r{reg},#{number})"
                    )));
                }
            }
        } else {
            vm.dispatch(Event::Trap(number), packet_pc.wrapping_add(4), &mut r)
        };
        for index in [0, 1, 2, 3, 29] {
            if r[index] != self.regs.r[index] {
                outputs[index] = Some(r[index]);
            }
        }
        match resume {
            Resume::Next => {}
            Resume::Transfer(target) => {
                *branch = Some(BranchTarget {
                    target,
                    is_call: false,
                })
            }
            Resume::Stop => return Ok(Some(VcpuExit::Shutdown)),
        }
        Ok(None)
    }

    pub(super) fn step_hvm(&mut self) -> Result<Option<VcpuExit>> {
        if self.hvm.as_ref().is_some_and(|vm| vm.events.stopped) {
            return Ok(Some(VcpuExit::Shutdown));
        }
        let result = self.step_packet_atomic();
        let event = match &result {
            Ok(Some(VcpuExit::Exception(cause))) => Event::exception(u16::from(*cause)),
            Err(Error::InvalidInstruction { .. }) => Event::exception(0x15),
            Err(Error::AlignmentFault {
                address, access, ..
            }) => Event::alignment(*access, *address as u32),
            Err(Error::PageFault { vaddr, error_code }) => Event::Exception {
                cause: *error_code as u16,
                address: Some(*vaddr as u32),
            },
            Err(Error::HexagonMachineCheck { cause, .. }) => Event::MachineCheck(*cause),
            _ => return result,
        };
        let vm = self.hvm.as_mut().expect("HVM execution profile");
        if let Resume::Transfer(address) = vm.dispatch(event, self.regs.pc(), &mut self.regs.r) {
            self.set_pc(address);
            return Ok(None);
        }
        // Keep the original diagnostic on the first fatal exit. §5.2
        // prevents this vCPU from issuing another packet without a vector.
        result
    }
}
