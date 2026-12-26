//! Native packet control-register marshalling. Reads of protected counters
//! are resolved on every entry. PKTCOUNT writes are delivered separately to
//! the common retirement path so an increment precedes the explicit write.

use super::frame::{CONTROL, RETURN_PC, SYSTEM_IN, SYSTEM_OUT};
use crate::ir::types::{ArchReg, HexagonReg};
use rax_model_hexagon::decode::ThreadCommand;
use rax_model_hexagon::hardware::MAX_THREADS;
use rax_state::hexagon::HexagonRegisters;

/// Values exchanged with the vCPU outside the guest register file.
#[derive(Default)]
pub struct PacketState {
    pub guest: Option<(rax_model_hexagon::decode::GuestTransfer, [u32; 2])>,
    pub return_pc: Option<u32>,
    pub thread: Option<(ThreadCommand, Option<u8>)>,
    pub selected_thread: Option<(ThreadCommand, Option<u32>)>,
    pub supervisor: Option<rax_model_hexagon::hardware::Transfer>,
    pub predicates: u8,
    pub inner_end: bool,
    pub upcycle: bool,
    pub utimer: bool,
    pub packet_count: bool,
    pub count_write: [Option<u32>; 2],
    pub isync: bool,
}

/// Control and system cells used by one packet. The lowerer claims them, and
/// `load` and `publish` transfer only the claimed ones.
#[derive(Default)]
pub(crate) struct Controls {
    pub(crate) rte: bool,
    pub(crate) thread: Option<(ThreadCommand, Option<u8>)>,
    guest: bool,
    thread_bank: Option<u8>,
    peer_reads: u8,
    peer_writes: u8,
    supervisor_reads: u128,
    supervisor_writes: u128,
    reads: u32,
    writes: u32,
    pub(crate) isync: bool,
}

fn index(reg: ArchReg) -> Option<usize> {
    use HexagonReg::*;
    let ArchReg::Hexagon(r) = reg else {
        return None;
    };
    Some(match r {
        Sa0 => 0,
        Lc0 => 1,
        Sa1 => 2,
        Lc1 => 3,
        C5 => 5,
        M(n @ 0..=1) => 6 + usize::from(n),
        Usr => 8,
        Ugp => 10,
        Gp => 11,
        Cs(n @ 0..=1) => 12 + usize::from(n),
        UpCycleLo => 14,
        UpCycleHi => 15,
        FrameLimit => 16,
        FrameKey => 17,
        PktCountLo => 18,
        PktCountHi => 19,
        UTimerLo => 30,
        UTimerHi => 31,
        // C4 is represented by P0..P3. PC reads are lifted as immediates.
        _ => return None,
    })
}

impl Controls {
    pub(crate) fn read(&mut self, reg: ArchReg) -> Option<usize> {
        let i = index(reg)?;
        self.reads |= 1 << i;
        Some(CONTROL + i)
    }

    pub(crate) fn write(&mut self, reg: ArchReg) -> Option<usize> {
        let i = index(reg)?;
        if matches!(i, 14 | 15 | 18 | 19 | 30 | 31) {
            return None;
        }
        self.writes |= 1 << i;
        Some(CONTROL + i)
    }

    /// Control registers written by a packet that has no other contact with
    /// the vCPU than transfers of guest and supervisor registers and reads of
    /// counters that every packet advances by the same number. UTIMER has no
    /// such number, and a write of PKTCOUNT changes the next value.
    pub(crate) fn ordinary_writes(&self) -> Option<u32> {
        const PACKETS: u32 = 3 << 18;
        const TIMER: u32 = 3 << 30;
        let special = self.rte
            || self.thread.is_some()
            || self.thread_bank.is_some()
            || self.isync
            || self.reads & TIMER != 0
            || self.writes & PACKETS != 0;
        (!special).then_some(self.writes)
    }

    pub(crate) fn write_count(&mut self, high: bool) -> usize {
        let i = 18 + usize::from(high);
        self.writes |= 1 << i;
        CONTROL + i
    }

    pub(crate) fn load(&self, regs: &HexagonRegisters, state: &PacketState, frame: &mut [u64]) {
        let mut mask = self.reads;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let visible = match i {
                14 | 15 => state.upcycle,
                18 | 19 => state.packet_count,
                30 | 31 => state.utimer,
                _ => true,
            };
            frame[CONTROL + i] = if visible {
                u64::from(regs.control(i))
            } else {
                0
            };
        }
    }

    pub(crate) fn publish(
        &self,
        regs: &mut HexagonRegisters,
        state: &mut PacketState,
        frame: &[u64],
    ) {
        let mut mask = self.writes;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let value = frame[CONTROL + i] as u32;
            if matches!(i, 18 | 19) {
                state.count_write[i - 18] = Some(value);
            } else {
                regs.set_control(i, value);
            }
        }
        if let Some(transfer) = &mut state.supervisor
            && self.peer_writes != 0
        {
            if let Some(id) = transfer.priority_target {
                if usize::from(id) < MAX_THREADS {
                    transfer.gpr[0] = frame[SYSTEM_OUT + usize::from(id)] as u32;
                }
            } else {
                for (id, value) in transfer.peers.iter_mut().enumerate() {
                    *value = frame[SYSTEM_OUT + id] as u32;
                }
            }
        }
        if let Some(transfer) = &mut state.supervisor
            && self.supervisor_writes != 0
        {
            for half in 0..=u8::from(transfer.access.pair) {
                transfer.gpr[half as usize] =
                    frame[SYSTEM_OUT + usize::from((transfer.access.system + half) & 1)] as u32;
            }
        }
        if let Some((access, values)) = &mut state.guest
            && access.to_guest
        {
            for half in 0..=u8::from(access.pair) {
                values[half as usize] =
                    frame[SYSTEM_OUT + usize::from((access.guest + half) & 1)] as u32;
            }
        }
        if let Some((command, mask)) = self.thread {
            state.selected_thread = Some((command, mask.map(|_| frame[SYSTEM_OUT] as u32)));
        }
        state.isync = self.isync;
    }
}

impl Controls {
    // At most one slot-3 instruction owns the two halves. Separate input
    // and output cells keep a swap independent of emission order.
    pub(crate) fn guest_cell(&mut self, index: u8, write: bool) -> Option<usize> {
        if index >= 32 || (!self.guest && (self.supervisor_reads | self.supervisor_writes) != 0) {
            return None;
        }
        self.guest = true;
        self.slot_cell(index, write)
    }

    pub(crate) fn system_cell(&mut self, index: u8, write: bool) -> Option<usize> {
        if self.guest {
            return None;
        }
        self.slot_cell(index, write)
    }

    pub(crate) fn peer_cell(&mut self, index: u8, thread: u8, write: bool) -> Option<usize> {
        if self.guest
            || self.supervisor_reads | self.supervisor_writes != 0
            || !matches!(index, 2 | 10)
            || usize::from(thread) >= MAX_THREADS
            || self.thread_bank.is_some_and(|bank| bank != index)
        {
            return None;
        }
        self.thread_bank = Some(index);
        let (seen, base) = if write {
            (&mut self.peer_writes, SYSTEM_OUT)
        } else {
            (&mut self.peer_reads, SYSTEM_IN)
        };
        let bit = 1u8 << thread;
        if *seen & bit != 0 {
            return None;
        }
        *seen |= bit;
        Some(base + usize::from(thread))
    }

    fn slot_cell(&mut self, index: u8, write: bool) -> Option<usize> {
        if self.thread_bank.is_some() {
            return None;
        }
        let bit = 1u128.checked_shl(u32::from(index))?;
        let (seen, cell) = if write {
            (&mut self.supervisor_writes, SYSTEM_OUT)
        } else {
            (&mut self.supervisor_reads, SYSTEM_IN)
        };
        if *seen & bit != 0 || *seen & !(3u128 << (index & !1)) != 0 {
            return None;
        }
        *seen |= bit;
        Some(cell + usize::from(index & 1))
    }

    /// Load the system cells. False if `state` does not match the claims, in
    /// which case the packet must not run natively.
    pub(crate) fn load_supervisor(&self, state: &PacketState, frame: &mut [u64]) -> bool {
        use rax_model_hexagon::decode::SupervisorOperation;
        // Solo thread controls use one output cell for the selected
        // thread bit. The admission record must name the same mask GPR.
        if self.thread != state.thread
            || (self.thread.is_some()
                && (state.guest.is_some()
                    || state.supervisor.is_some()
                    || state.return_pc.is_some()))
        {
            return false;
        }
        if self.rte != state.return_pc.is_some() {
            return false;
        }
        if let Some(pc) = state.return_pc {
            frame[RETURN_PC] = u64::from(pc);
        }
        // G4 and supervisor transfers both occupy slot 3. They may
        // share cells, but never a packet or an admission mask.
        if self.guest != state.guest.is_some() {
            return false;
        }
        if let Some(index) = self.thread_bank {
            let transfer = match &state.supervisor {
                Some(t) if t.access.addresses_threads() && t.access.system == index => t,
                _ => return false,
            };
            let mask = (1u8 << MAX_THREADS) - 1;
            if self.peer_reads != mask
                || self.peer_writes
                    != if transfer.access.writes_system() {
                        mask
                    } else {
                        0
                    }
                || state.guest.is_some()
                || self.rte
            {
                return false;
            }
            for (id, value) in transfer.peers.into_iter().enumerate() {
                frame[SYSTEM_IN + id] = u64::from(value);
            }
            return true;
        }
        if let Some((access, values)) = state.guest {
            let mask = (if access.pair { 3u128 } else { 1u128 }) << access.guest;
            let (reads, writes) = if access.to_guest {
                (0, mask)
            } else {
                (mask, 0)
            };
            if state.supervisor.is_some()
                || self.supervisor_reads != reads
                || self.supervisor_writes != writes
            {
                return false;
            }
            for half in 0..=u8::from(access.pair) {
                frame[SYSTEM_IN + usize::from((access.guest + half) & 1)] =
                    u64::from(values[half as usize]);
            }
            return true;
        }
        let Some(transfer) = state.supervisor else {
            return self.supervisor_reads == 0 && self.supervisor_writes == 0;
        };
        let access = transfer.access;
        if access.addresses_threads() {
            return false;
        }
        let mask = (if access.pair { 3u128 } else { 1u128 }) << access.system;
        let reads = if access.operation == SupervisorOperation::Write {
            0
        } else {
            mask
        };
        let writes = if access.writes_system() { mask } else { 0 };
        if reads != self.supervisor_reads || writes != self.supervisor_writes {
            return false;
        }
        for half in 0..=u8::from(access.pair) {
            frame[SYSTEM_IN + usize::from((access.system + half) & 1)] =
                u64::from(transfer.system[half as usize]);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame::FIRST_TEMP;
    use super::*;
    use rax_model_hexagon::decode::{SupervisorOperation, SupervisorTransfer};
    use rax_model_hexagon::hardware::Transfer;

    const UNTOUCHED: u64 = 0x5555_5555_5555_5555;

    #[test]
    fn control_cells_follow_the_architectural_register_numbers() {
        use HexagonReg::*;
        for (reg, number, writable) in [
            (Sa0, 0, true),
            (Lc0, 1, true),
            (Sa1, 2, true),
            (Lc1, 3, true),
            (C5, 5, true),
            (M(0), 6, true),
            (M(1), 7, true),
            (Usr, 8, true),
            (Ugp, 10, true),
            (Gp, 11, true),
            (Cs(0), 12, true),
            (Cs(1), 13, true),
            (UpCycleLo, 14, false),
            (UpCycleHi, 15, false),
            (FrameLimit, 16, true),
            (FrameKey, 17, true),
            (PktCountLo, 18, false),
            (PktCountHi, 19, false),
            (UTimerLo, 30, false),
            (UTimerHi, 31, false),
        ] {
            let mut controls = Controls::default();
            let cell = 44 + number;
            assert_eq!(controls.read(ArchReg::Hexagon(reg)), Some(cell), "{reg:?}");
            assert_eq!(
                controls.write(ArchReg::Hexagon(reg)),
                writable.then_some(cell),
                "{reg:?}"
            );
        }
        assert_eq!(Controls::default().write_count(false), 62);
        assert_eq!(Controls::default().write_count(true), 63);
    }

    #[test]
    fn only_claimed_controls_enter_and_leave_the_frame() {
        let mut registers = HexagonRegisters::default();
        registers.c = std::array::from_fn(|i| 0x100 + i as u32);
        let mut controls = Controls::default();
        for reg in [HexagonReg::Lc0, HexagonReg::UpCycleLo, HexagonReg::UTimerHi] {
            controls.read(ArchReg::Hexagon(reg)).unwrap();
        }
        let sa0 = controls.write(ArchReg::Hexagon(HexagonReg::Sa0)).unwrap();
        let count = controls.write_count(true);

        // A counter without permission reads as zero.
        let mut state = PacketState {
            upcycle: true,
            ..PacketState::default()
        };
        let mut frame = vec![UNTOUCHED; FIRST_TEMP];
        controls.load(&registers, &state, &mut frame);
        for (cell, value) in frame.iter().enumerate() {
            let expected = match cell {
                45 => 0x101,
                58 => 0x10e,
                75 => 0,
                _ => UNTOUCHED,
            };
            assert_eq!(*value, expected, "cell {cell}");
        }

        let before = registers.c;
        frame[sa0] = 0xffff_ffff_8000_0000;
        frame[count] = 7;
        controls.publish(&mut registers, &mut state, &frame);
        assert_eq!(registers.c[0], 0x8000_0000);
        assert_eq!(registers.c[1..], before[1..]);
        assert_eq!(state.count_write, [None, Some(7)]);
    }

    #[test]
    fn swapped_system_pairs_use_separate_input_and_output_cells() {
        let mut controls = Controls::default();
        assert_eq!(controls.system_cell(0, false), Some(95));
        assert_eq!(controls.system_cell(1, false), Some(96));
        assert_eq!(controls.system_cell(0, true), Some(101));
        assert_eq!(controls.system_cell(1, true), Some(102));

        let mut state = PacketState::default();
        let mut frame = vec![UNTOUCHED; FIRST_TEMP];
        assert!(!controls.load_supervisor(&state, &mut frame));
        state.supervisor = Some(Transfer {
            access: SupervisorTransfer {
                operation: SupervisorOperation::Swap,
                system: 0,
                gpr: 2,
                pair: true,
            },
            system: [0x1111_1111, 0x2222_2222],
            gpr: [0; 2],
            peers: [0; MAX_THREADS],
            priority_target: None,
        });
        assert!(controls.load_supervisor(&state, &mut frame));
        assert_eq!(frame[95..97], [0x1111_1111, 0x2222_2222]);
        assert_eq!(frame[101..103], [UNTOUCHED; 2]);

        frame[101] = 0x3333_3333;
        frame[102] = 0x4444_4444;
        controls.publish(&mut HexagonRegisters::default(), &mut state, &frame);
        assert_eq!(state.supervisor.unwrap().gpr, [0x3333_3333, 0x4444_4444]);
    }
}
