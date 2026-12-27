//! Transfers of counters, guest and supervisor registers, and the controls of
//! interrupts and thread priorities, which are supervisor registers as well.
use super::*;
use crate::decode::SupervisorOperation;
use crate::hardware::{GUEST_PRIVILEGE, Transfer};

impl HexagonVcpu {
    /// The hardware maintains UPCYCLE and UTIMER, so only a write of PKTCOUNT
    /// changes a register. It takes place behind the count of its packet.
    pub(super) fn write_counters(&mut self, first: u8, src: u8, pair: bool) -> Outcome {
        const PKTCOUNT: [u8; 2] = [18, 19];
        let writable = self.packet_counter().accessible;
        let outcome = self.retire_service();
        for half in 0..=u8::from(pair) {
            let index = first + half;
            if writable && PKTCOUNT.contains(&index) {
                self.regs.c[usize::from(index)] = self.general(src + half);
            }
        }
        outcome
    }

    pub(super) fn transfer_guest(&mut self, access: GuestTransfer) -> Outcome {
        let permission = match (self.hardware(), &self.hvm) {
            (Some(hw), _) => hw.check_guest_register(access.guest),
            (None, Some(vm)) => vm.check_guest_register(access.guest),
            (None, None) => Err(GUEST_PRIVILEGE),
        };
        if let Err(cause) = permission {
            return Ok(Some(VcpuExit::Exception(cause)));
        }
        let reads = self.guest_inputs(access);
        for half in 0..=u8::from(access.pair) {
            let index = access.guest + half;
            let general = usize::from(access.gpr + half);
            if !access.to_guest {
                self.regs.r[general] = reads[usize::from(half)];
            } else if let Some(hw) = self.hardware.as_deref_mut() {
                hw.write_guest(index, self.regs.r[general]);
            } else if let Some(vm) = &mut self.hvm {
                vm.events.record[usize::from(index)] = self.regs.r[general];
            }
        }
        self.retire_service()
    }

    pub(super) fn transfer_supervisor(&mut self, access: SupervisorTransfer) -> Outcome {
        let issued = self.issued();
        let Some(hw) = self.hardware.as_deref_mut().filter(|hw| hw.monitor()) else {
            return Ok(Some(VcpuExit::Exception(decode::SUPERVISOR_PRIVILEGE)));
        };
        let halves = 0..=u8::from(access.pair);
        let (reads, writes) = match access.operation {
            SupervisorOperation::Read => (true, false),
            SupervisorOperation::Write => (false, true),
            SupervisorOperation::Swap => (true, true),
            SupervisorOperation::Interrupt(operation) => {
                let mut transfer = Transfer::new(access, hw, &self.regs);
                if let Some(value) = transfer.interrupt(operation, &self.regs) {
                    self.regs.r[usize::from(access.gpr)] = value;
                }
                transfer.publish(hw);
                return self.retire_service();
            }
            SupervisorOperation::SetPriority { .. } => {
                Transfer::new(access, hw, &self.regs).publish(hw);
                return self.retire_service();
            }
        };
        let old = [0, 1].map(|half| hw.read(access.system + half));
        for half in halves {
            let general = &mut self.regs.r[usize::from(access.gpr + half)];
            let value = *general;
            if reads {
                *general = old[usize::from(half)];
            }
            if writes {
                hw.write(access.system + half, value);
            }
        }
        self.set_pc(self.regs.pc().wrapping_add(4));
        self.retire_as(issued)
    }

    /// V68 PRM section 2.2.3: New enables of the FP traps wait for `isync`.
    pub(super) fn synchronize(&mut self) -> Outcome {
        self.fp_trap_enables = None;
        self.retire_service()
    }
}
