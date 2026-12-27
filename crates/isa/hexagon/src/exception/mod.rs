//! Direct CPU boundary for HVM events. Slot exceptions arrive here after
//! rollback. FP traps arrive after packet retirement, with the resolved PC.
use crate::cpu::{BranchTarget, HexagonVcpu};
use crate::hardware::Event as MonitorEvent;
use crate::hvm::events::{CallError, Event, Resume};
use crate::indexed::VMEM_ADDRESS_ERROR;
use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::{Error, Result};
use rax_state::snapshot::{CpuState, HexagonRegisters};

/// Event of a virtual processor for the exception that ends a packet. None if
/// it has no exception, or if the host has to learn of its error.
fn guest_event(outcome: &Result<Option<VcpuExit>>) -> Option<Event> {
    Some(match outcome {
        Ok(Some(VcpuExit::Exception(cause))) => Event::exception(u16::from(*cause)),
        Err(Error::InvalidInstruction { .. }) => Event::exception(0x15),
        Err(Error::AlignmentFault {
            address, access, ..
        }) => Event::alignment(*access, *address as u32),
        // Like a bad region of a gather, this exception reports no address.
        Err(Error::PageFault { error_code, .. })
            if *error_code == u64::from(VMEM_ADDRESS_ERROR) =>
        {
            Event::exception(VMEM_ADDRESS_ERROR.into())
        }
        Err(Error::PageFault { vaddr, error_code }) => Event::Exception {
            cause: *error_code as u16,
            address: Some(*vaddr as u32),
        },
        Err(Error::HexagonMachineCheck { cause, .. }) => Event::MachineCheck(*cause),
        _ => return None,
    })
}

/// The same for a hardware thread.
fn monitor_event(outcome: &Result<Option<VcpuExit>>) -> Option<MonitorEvent> {
    Some(match outcome {
        Err(Error::PageFault { vaddr, error_code }) => {
            MonitorEvent::address(*error_code as u8, *vaddr as u32)
        }
        Err(Error::AlignmentFault {
            access, address, ..
        }) => MonitorEvent::alignment(*access, *address as u32),
        Err(Error::InvalidInstruction { .. }) => MonitorEvent::fault(0x15),
        Ok(Some(VcpuExit::Exception(cause))) => MonitorEvent::fault(*cause),
        _ => return None,
    })
}

/// Outcome of a trap in a user program that has no operating system.
pub(crate) fn trap_outcome(service: bool) -> Result<Option<VcpuExit>> {
    if service {
        Err(Error::Emulator(
            "Hexagon trap1 requires a supervisor or HVM".into(),
        ))
    } else {
        Ok(Some(VcpuExit::Shutdown))
    }
}

/// Outcome of a service of the virtual machine that ended with `error`.
pub(crate) fn call_outcome(error: CallError, reg: u8, number: u8) -> Result<Option<VcpuExit>> {
    match error {
        CallError::Translation(fault) => Err(HexagonVcpu::hvm_fault(fault)),
        CallError::Privilege => Ok(Some(VcpuExit::Exception(0x1b))),
        CallError::Unsupported => Err(Error::Emulator(format!(
            "unsupported HVM trap1(r{reg},#{number})"
        ))),
    }
}

impl HexagonVcpu {
    /// Whether the guest handles the exception of a packet with this outcome.
    pub(crate) fn handles(&self, outcome: &Result<Option<VcpuExit>>) -> bool {
        if self.hardware.is_some() {
            return monitor_event(outcome).is_some();
        }
        let has_handlers = |vm: &crate::hvm::Hvm| vm.events.has_handlers();
        self.hvm.as_ref().is_some_and(has_handlers) && guest_event(outcome).is_some()
    }

    /// Raise the exception that ends the packet at the PC with this outcome.
    /// Returns the result of the step, which is the outcome itself if it has
    /// no exception or if nobody handles it.
    pub(crate) fn raise(&mut self, outcome: Result<Option<VcpuExit>>) -> Result<Option<VcpuExit>> {
        let pc = self.regs.pc();
        if let Some(hw) = self.hardware.as_deref_mut() {
            let Some(event) = monitor_event(&outcome) else {
                return outcome;
            };
            if hw.defer_miss(event, pc) {
                return Ok(Some(VcpuExit::Hlt));
            }
            let handler = hw.enter_event(event, pc);
            self.end_reservation();
            self.set_pc(handler);
            return Ok(None);
        }
        let Some(vm) = &mut self.hvm else {
            return outcome;
        };
        let Some(event) = guest_event(&outcome) else {
            return outcome;
        };
        if let Resume::Transfer(handler) = vm.dispatch(event, pc, &mut self.regs.r) {
            self.set_pc(handler);
            return Ok(None);
        }
        // Keep the original diagnostic on the first fatal exit. §5.2
        // prevents this vCPU from issuing another packet without a vector.
        outcome
    }

    pub(crate) fn invalid_packet(&self, pc: u32, diagnosis: String) -> Error {
        if self.hvm.is_some() || self.hardware.is_some() {
            Error::InvalidInstruction {
                pc: u64::from(pc),
                diagnosis,
            }
        } else {
            Error::Emulator(diagnosis)
        }
    }

    /// Called only after packet admission has checked the profile and G
    /// index. HVM virtual services and G4 share the same four-word record.
    pub(crate) fn guest_inputs(&self, access: crate::decode::GuestTransfer) -> [u32; 2] {
        let mut words = [0; 2];
        if !access.to_guest {
            for half in 0..=u8::from(access.pair) {
                let index = access.guest + half;
                words[half as usize] = if let Some(hw) = self.issued_hardware() {
                    hw.read_guest(index)
                } else {
                    self.hvm.as_ref().expect("admitted G4").events.record[index as usize]
                };
            }
        }
        words
    }

    pub(crate) fn guest_transfer(
        &mut self,
        access: crate::decode::GuestTransfer,
        outputs: &mut [Option<u32>; 32],
    ) {
        if access.to_guest {
            self.effects.guest_write = Some((access, access.source(&self.old_regs().r)));
        } else {
            let inputs = self.guest_inputs(access);
            for half in 0..=u8::from(access.pair) {
                outputs[(access.gpr + half) as usize] = Some(inputs[half as usize]);
            }
        }
    }

    pub(crate) fn virtual_instruction(
        &mut self,
        service: Option<u8>,
        number: u8,
        packet_pc: u32,
        outputs: &mut [Option<u32>; 32],
        branch: &mut Option<BranchTarget>,
    ) -> Result<Option<VcpuExit>> {
        self.effects.software_trap = true;
        if let Some(hw) = self.hardware() {
            if hw.exception_active() {
                // A nested trap aborts before commit. The entry path saves
                // the immediate as the original cause in DIAG.
                return Ok(Some(VcpuExit::Exception(number)));
            }
            self.effects.hardware_trap = Some(crate::hardware::Event::Trap {
                register: service,
                number,
            });
            return Ok(None);
        }
        // Stage service state beside the packet's GPR outputs. A failed
        // cache-range walk leaves the original HVM context in place.
        let Some(mut vm) = self.hvm.clone() else {
            return trap_outcome(service.is_some());
        };
        let mut r = self.regs.r;
        let resume = if let Some(reg) = service {
            match vm.service(reg, number, &mut r, |at, bytes| {
                self.read_packet_ram(at.into(), bytes).is_ok()
            }) {
                Ok(resume) => resume,
                Err(error) => return call_outcome(error, reg, number),
            }
        } else {
            vm.dispatch(Event::Trap(number), packet_pc.wrapping_add(4), &mut r)
        };
        self.hvm = Some(vm);
        // Section 9.6: vmclrmap and vmcache return after the old copies are
        // purged from the virtual machine, which includes its other
        // processors. The interpreter has no copies.
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if service.is_some() && matches!(number, 10 | 13) {
            self.end_old_translations();
        }
        for index in [0, 1, 2, 3, 29] {
            if r[index] != self.regs.r[index] {
                outputs[index] = Some(r[index]);
            }
        }
        match resume {
            Resume::Next | Resume::Wait => {}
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

    /// Latch an edge independently of the virtual processor's IE bit.
    /// Delivery is deferred until the interrupted packet has fully committed.
    pub fn post_hvm_interrupt(&mut self, line: u8) -> bool {
        self.hvm.as_mut().is_some_and(|vm| vm.post_interrupt(line))
    }

    pub(crate) fn hvm_interrupt_window(&self) -> u32 {
        if self.halted || self.effects.initial.is_some() {
            return 0;
        }
        self.hvm.as_ref().map_or(0, |vm| vm.interrupt_window())
    }

    pub(crate) fn step_hvm(&mut self) -> Result<Option<VcpuExit>> {
        let vm = self.hvm.as_mut().expect("HVM execution profile");
        if vm.events.stopped {
            let mut regs = HexagonRegisters::default();
            return Ok(match vm.resume_stopped(&mut regs.r) {
                Resume::Transfer(pc) => {
                    // UPCYCLE and UTIMER do not start again.
                    for index in [14, 15, 30, 31] {
                        regs.c[index] = self.regs.c[index];
                    }
                    regs.set_pc(pc);
                    self.set_state(&CpuState::hexagon(regs))?;
                    None
                }
                Resume::Wait => Some(VcpuExit::Hlt),
                _ => Some(VcpuExit::Shutdown),
            });
        }
        // An MMIO continuation is part of the issuing packet. Never
        // dispatch an event between a device request and its retirement.
        let action = if self.effects.initial.is_none() {
            let (action, idle) = vm.poll_timed_interrupt(self.regs.pc(), &mut self.regs.r);
            if idle != 0 {
                self.clocks
                    .advance_registers(self._isa, &mut self.regs.c, idle);
            }
            action
        } else {
            None
        };
        if let Some(action) = action {
            match action {
                Resume::Transfer(address) => {
                    self.set_pc(address);
                    return Ok(None);
                }
                Resume::Wait => return Ok(Some(VcpuExit::Hlt)),
                Resume::Stop => return Ok(Some(VcpuExit::Shutdown)),
                Resume::Next => {}
            }
        }
        let result = self.step_packet_atomic();
        // vmwait retires before yielding. The saved return address
        // and the resumable idle PC both name the following packet.
        if matches!(result, Ok(None)) && self.hvm.as_ref().is_some_and(|vm| vm.interrupts.waiting) {
            return Ok(Some(VcpuExit::Hlt));
        }
        self.raise(result)
    }
}
