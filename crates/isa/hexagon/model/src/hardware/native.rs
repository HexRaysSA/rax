//! What native code needs of the system registers of a thread. It has copies
//! of them while the thread runs, and changes these by the rules that
//! `Hardware::write`, the interrupt controls and the locks follow. The other
//! threads of the core wait in the meantime.
use super::{Hardware, IAD, IPEND, SYSCFG, tlb};

const IMASK: u8 = 10;

impl Hardware {
    /// Take over what native code left in a register. The value has all bits
    /// of the register, also those that a transfer cannot write. A changed
    /// lock in SYSCFG is one that nobody else waited for or owned
    /// (`shared_locks`), and `answer_interrupts` has the lines that left IAD.
    pub fn take_over(&mut self, index: u8, value: u32) {
        match index {
            IPEND | IAD => self.set(index, value),
            IMASK => self.write_thread(IMASK, self.get(8) as u8, value),
            SYSCFG => {
                for lock in [tlb::TLB_LOCK, tlb::K0_LOCK] {
                    if (self.get(SYSCFG) ^ value) & lock != 0 {
                        self.publish_lock(lock, value & lock != 0);
                    }
                }
            }
            _ => self.write(index, value),
        }
    }

    /// The S registers in banks of 32. S9 and S20 have no value there.
    pub fn banks(&self) -> &[[u32; 32]; 4] {
        &self.system.banks
    }

    /// Lines of the interrupt controller of the board that raise another
    /// request as soon as they leave IAD.
    pub fn successor_lines(&self) -> u32 {
        self.devices
            .as_deref()
            .map_or(0, |devices| devices.successor_lines())
    }

    /// Tell the controller of the board about lines that left IAD, none of
    /// which has a successor.
    pub fn answer_interrupts(&mut self, lines: u32) {
        if lines != 0 {
            self.acknowledge(lines);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::HexagonCore;
    use super::*;
    use crate::decode::TlbCommand::{self, AcquireK0, AcquireTlb, ReleaseK0, ReleaseTlb};
    use rax_core::guest::HexagonIsa;

    #[test]
    fn values_of_transfers_equal_their_effects() {
        for index in (0..=105).filter(|index| !matches!(index, 18 | 20)) {
            let mut written = Hardware::new(HexagonIsa::V68);
            written.set(index, 0x5555_5555 & Hardware::writable(index));
            let mut taken = written.clone();
            written.write(index, 0xffff_1234);
            taken.take_over(index, written.get(index));
            assert_eq!(taken, written, "S{index}");
        }
    }

    fn command(hw: &mut Hardware, command: TlbCommand) {
        let change = hw.request_tlb(command, 0, 0).change.expect("a lock");
        hw.publish_tlb(change);
    }

    #[test]
    fn only_locks_of_other_threads_are_shared() {
        let core = HexagonCore::new(HexagonIsa::V68, 2).expect("a core with two threads");
        let mut hw = core.hardware(0).expect("its first thread");
        let locks = [
            (AcquireTlb, ReleaseTlb, tlb::TLB_LOCK),
            (AcquireK0, ReleaseK0, tlb::K0_LOCK),
        ];
        for (acquire, release, bit) in locks {
            command(&mut hw, acquire);
            assert_eq!(hw.shared_locks(), 0);
            let mut taken = hw.clone();
            command(&mut hw, release);
            taken.take_over(SYSCFG, hw.get(SYSCFG));
            assert_eq!(taken, hw);
            taken.take_over(SYSCFG, hw.get(SYSCFG) | bit);
            command(&mut hw, acquire);
            assert_eq!(taken, hw);

            // The other thread waits for it.
            hw.set(8, 1);
            assert_eq!(hw.shared_locks(), bit);
            assert!(hw.queue_lock(acquire));
            hw.set(8, 0);
            assert_eq!(hw.shared_locks(), bit);
            command(&mut hw, release);
            assert_eq!(hw.shared_locks(), bit);
            hw.set(8, 1);
            command(&mut hw, acquire);
            assert_eq!(hw.shared_locks(), 0);
            command(&mut hw, release);
            hw.set(8, 0);
        }
    }

    /// The controller has one request at a time. A second one waits until the
    /// line of the first one leaves IAD.
    #[test]
    fn a_waiting_request_makes_a_successor() {
        use rax_devices_hexagon::subsystem::FAST;
        let core = HexagonCore::new(HexagonIsa::V68, 1).expect("a core");
        let mut hw = core.hardware(0).expect("its thread");
        assert_eq!(hw.successor_lines(), 0);
        let enable = |irq: u32| irq;
        let raise = |irq: u32| 2 << 16 | irq;
        // The first three requests come from timers and are no edges.
        let edges = rax_devices_hexagon::subsystem::BASE + 0x1_0280;
        hw.write_device(edges, 0x30);
        for irq in [4, 5] {
            hw.write_device(FAST, enable(irq));
        }
        hw.write_device(FAST, raise(4));
        assert_eq!((hw.get(IPEND), hw.successor_lines()), (4, 0));
        hw.write_device(FAST, raise(5));
        assert_eq!((hw.get(IPEND), hw.successor_lines()), (4, 4));
        hw.set(IPEND, 0);
        hw.answer_interrupts(8);
        assert_eq!((hw.get(IPEND), hw.successor_lines()), (0, 4));
        hw.answer_interrupts(4);
        assert_eq!((hw.get(IPEND), hw.successor_lines()), (4, 0));
    }
}
