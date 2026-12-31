//! Guest and supervisor registers of the regions.
//!
//! The frame has a copy of the registers that a region uses. Those on which
//! interrupts, clocks and devices depend go back behind each run, the others
//! together with the general registers. A region leaves its packet to the vCPU
//! if the packet would make an interrupt due, so none is due inside of a run.
use super::*;
use rax_smir::lower::cross::hexagon::region::{System, VirtualState};

/// USR.PCGME, which lets PKTCOUNT count the packets of guest mode.
const PCGME: u32 = 1 << 11;
/// Supervisor registers with a value for each thread.
const STID: u8 = 2;
const IMASK: u8 = 10;
/// S8, the number of the hardware thread.
const HTID: u8 = 8;

/// State of all threads and of the board among the registers of a Monitor.
fn shared_state(registers: Registers) -> Registers {
    Registers {
        supervisor: registers.supervisor & !Registers::SUPERVISOR,
        ..Registers::default()
    }
}

impl HexagonVcpu {
    /// What system instructions of a region act on.
    pub(super) fn region_system(&self) -> System {
        match (self.hardware(), &self.hvm) {
            (Some(hw), _) => System::Monitor {
                thread: hw.read(HTID) as u8,
                threads: hw.thread_mask().count_ones() as u8,
            },
            (None, Some(_)) => System::Virtual,
            (None, None) => System::Host,
        }
    }

    /// Copy the registers into the frame that `region` uses. Regions that it
    /// links to need their guest and supervisor registers as well. Counters
    /// and what a device can change have to be copied before every run. The
    /// caller runs the region at once.
    pub(super) fn stage(&self, regions: &mut Regions, region: usize) {
        regions.stage(&self.regs, region);
        if let Some(hw) = self.hardware() {
            // SAFETY: Every run on a Monitor comes behind this call. Only the
            // vCPU changes its hardware, and it does not do so between the two
            // or during the run.
            unsafe { regions.space.frame.set_hardware(hw) };
        }
        let used = regions.region(region).used();
        let linked = regions.space.linked_uses;
        let mut missing = Registers {
            guest: (used.guest | linked.guest) & !regions.system.guest,
            supervisor: (used.supervisor | linked.supervisor) & !regions.system.supervisor,
            counters: used.counters | linked.counters,
            ..Registers::default()
        };
        if missing == Registers::default() {
            return;
        }
        let (guest, supervisor, services) = match (self.hardware(), &self.hvm) {
            (Some(hw), _) => (hw.check_guest_register(0).is_ok(), hw.monitor(), false),
            (None, Some(vm)) => {
                let guest = vm.check_guest_register(0).is_ok();
                // PKTCOUNT does not count these packets, and regions count
                // all of theirs.
                let counts = self.regs.usr() & PCGME != 0;
                (guest, false, guest && !counts)
            }
            (None, None) => (false, false, false),
        };
        let frame = &mut regions.space.frame;
        frame.permit_system(guest, supervisor, services);
        frame.set_interrupt_ready(self.interrupt_ready());
        // The groups of registers go into the frame as a whole.
        if missing.guest & Registers::EVENT_RECORD != 0 {
            if let Some(record) = self.event_record() {
                frame.set_guest_registers(record);
            }
            missing.guest |= Registers::EVENT_RECORD;
        }
        if missing.guest & !Registers::EVENT_RECORD != 0 {
            if let Some(vm) = &self.hvm {
                frame.set_virtual_state(VirtualState {
                    enable: vm.interrupts_enabled(),
                    user: vm.user,
                    vectors: vm.events.handlers(),
                    processor: vm.vp_id,
                });
            }
            missing.guest |= !Registers::EVENT_RECORD;
        }
        if let Some(hw) = self.hardware() {
            frame.load_supervisor(hw.banks(), missing.supervisor & Registers::SUPERVISOR);
        }
        for register in shared_state(missing).system() {
            let value = self.system_register(register);
            regions.space.frame.set_system(register, value);
        }
        for counter in missing.counters() {
            let frame = &mut regions.space.frame;
            if counter == Counter::Timer {
                frame.set_timer(self.region_timer());
            } else {
                let (value, step) = self.region_counter(counter);
                frame.set_counter(counter, value, step);
                if counter == Counter::PktCount {
                    frame.permit_count_writes(self.packet_counter().accessible);
                }
            }
        }
        regions.system.guest |= missing.guest;
        regions.system.supervisor |= missing.supervisor & !Registers::VOLATILE;
    }

    /// Value of a register for the frame, or zero in a profile without it. No
    /// packet reads that value.
    pub(super) fn system_register(&self, register: SystemRegister) -> u32 {
        use SystemRegister::*;
        match (register, self.hardware(), &self.hvm) {
            (Guest(index), Some(hw), _) => hw.read_guest(index),
            (Guest(index), None, Some(vm)) => vm.events.record[usize::from(index)],
            (Enable, _, Some(vm)) => vm.interrupts_enabled().into(),
            (User, _, Some(vm)) => vm.user.into(),
            (Vectors, _, Some(vm)) => vm.events.handlers().unwrap_or(1),
            (Processor, _, Some(vm)) => vm.vp_id,
            (Supervisor(index), Some(hw), _) => hw.read(index),
            (Mask(thread), Some(hw), _) => hw.read_thread(IMASK, thread),
            (Priority(thread), Some(hw), _) => hw.read_thread(STID, thread),
            (SharedLocks, Some(hw), _) => hw.shared_locks(),
            (Successors, Some(hw), _) => hw.successor_lines(),
            _ => 0,
        }
    }

    fn set_shared_state(&mut self, register: SystemRegister, value: u32) {
        use SystemRegister::*;
        let Some(hw) = self.hardware.as_deref_mut() else {
            return;
        };
        match register {
            Mask(thread) => hw.write_thread(IMASK, thread, value),
            Priority(thread) => hw.write_thread(STID, thread, value),
            Answered => hw.answer_interrupts(value),
            // No packet changes the others.
            _ => {}
        }
    }

    /// Take over registers that a region may have changed. It may have ended
    /// in front of the packet that writes one of them. An exception can leave
    /// a value in ELR that no write has, so an old value must not be written
    /// again.
    pub(super) fn take_over(&mut self, regions: &Regions, registers: Registers) {
        let frame = &regions.space.frame;
        if registers.guest & Registers::EVENT_RECORD != 0 {
            let record = frame.guest_registers();
            if let Some(hw) = self.hardware.as_deref_mut() {
                hw.guest = record;
            } else if let Some(vm) = &mut self.hvm {
                vm.events.record = record;
            }
        }
        if registers.guest & !Registers::EVENT_RECORD != 0
            && let Some(vm) = &mut self.hvm
        {
            let [enable, user] = frame.virtual_modes();
            vm.enable_interrupts(enable);
            vm.user = user;
        }
        let Some(hw) = self.hardware.as_deref_mut() else {
            return;
        };
        let selected = registers.supervisor & Registers::SUPERVISOR;
        let changed = frame.changed_supervisor(hw.banks(), selected);
        for (index, value) in frame.supervisor_registers(changed) {
            hw.take_over(index, value);
        }
        for register in shared_state(registers).system() {
            let value = frame.system(register);
            if value != self.system_register(register) {
                self.set_shared_state(register, value);
            }
        }
    }

    /// Continue in the mode that the last packet has selected. The general
    /// registers stay in the frame, or move to the frame of another space.
    /// Returns false if the vCPU needs all registers before.
    pub(super) fn switch_mode(&mut self, regions: &mut Regions) -> bool {
        let changed = regions.changed;
        if changed.vectors != 0 || changed.vector_predicates != 0 {
            // The next frame does not get them.
            return false;
        }
        if regions.shared && !self.shares_core() {
            // Nothing can end the use of the pointers for stores before
            // `run_compiled` returns.
            return false;
        }
        self.take_over(regions, changed);
        (regions.changed.guest, regions.changed.supervisor) = (0, 0);
        regions.refresh(self);
        true
    }

    /// G0 to G3 of the program.
    fn event_record(&self) -> Option<&[u32; 4]> {
        match (self.hardware(), &self.hvm) {
            (Some(hw), _) => Some(&hw.guest),
            (None, Some(vm)) => Some(&vm.events.record),
            (None, None) => None,
        }
    }

    fn interrupt_ready(&self) -> bool {
        self.hvm.as_ref().is_some_and(|vm| vm.interrupt_ready())
    }

    /// Exchange the interrupt state with the frame after native code ran and
    /// its packets retired. The timer may have raised its line.
    pub(super) fn exchange_interrupts(&mut self, regions: &mut Regions) {
        if !regions.system.interrupt_enable() {
            return;
        }
        if regions.changed.interrupt_enable()
            && let Some(vm) = &mut self.hvm
        {
            let [enable, _] = regions.space.frame.virtual_modes();
            vm.enable_interrupts(enable);
        }
        let ready = self.interrupt_ready();
        regions.space.frame.set_interrupt_ready(ready);
    }

    /// Retire the packets of the last run. PKTCOUNT leaves out a packet that
    /// `trapped`, which can only be the last one, and counts all of them for
    /// the mode in which they were issued.
    pub(super) fn retire_native(&mut self, regions: &Regions, count: u64, trapped: bool) {
        let counted = self.packet_count_step() * (count - u64::from(trapped));
        if let Some(value) = regions.written_count() {
            self.set_packet_count(value);
        }
        // The clocks can raise an interrupt behind the last packet.
        self.take_over(regions, regions.events);
        self.retire_region_packets(count, counted);
        self.jit.stats.native_packets = self.jit.stats.native_packets.wrapping_add(count);
        self.jit.stats.region_packets = self.jit.stats.region_packets.wrapping_add(count);
    }
}
