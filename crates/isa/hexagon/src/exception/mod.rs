//! Direct CPU boundary for HVM events. Slot exceptions arrive here after
//! rollback. FP traps arrive after packet retirement, with the resolved PC.
use crate::cpu::{BranchTarget, HexagonVcpu};
use crate::hvm::events::{CallError, Event, Resume};
use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::{Error, Result};
use rax_state::snapshot::{CpuState, HexagonRegisters};

impl HexagonVcpu {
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
            match vm.service(reg, number, &mut r, |at, bytes| {
                self.read_packet_ram(at.into(), bytes).is_ok()
            }) {
                Err(CallError::Translation(fault)) => return Err(Self::hvm_fault(fault)),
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
        let event = match &result {
            // vmwait retires before yielding. The saved return address
            // and the resumable idle PC both name the following packet.
            Ok(None) if self.hvm.as_ref().is_some_and(|vm| vm.interrupts.waiting) => {
                return Ok(Some(VcpuExit::Hlt));
            }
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
