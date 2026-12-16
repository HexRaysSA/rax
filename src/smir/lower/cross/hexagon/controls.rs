//! Native packet control-register marshalling. Reads of protected counters
//! are resolved on every entry. PKTCOUNT writes are delivered separately to
//! the common retirement path so an increment precedes the explicit write.
use super::*;
use crate::isa::hexagon::decode::ThreadCommand;
use crate::smir::ir::types::{ArchReg, HexagonReg};

#[derive(Default)]
pub(crate) struct PacketState {
    pub(crate) guest: Option<(crate::isa::hexagon::decode::GuestTransfer, [u32; 2])>,
    pub(crate) return_pc: Option<u32>,
    pub(crate) thread: Option<(ThreadCommand, Option<u8>)>,
    pub(crate) selected_thread: Option<(ThreadCommand, Option<u32>)>,
    pub(crate) supervisor: Option<crate::isa::hexagon::hardware::Transfer>,
    pub(crate) predicates: u8,
    pub(crate) inner_end: bool,
    pub(crate) upcycle: bool,
    pub(crate) utimer: bool,
    pub(crate) packet_count: bool,
    pub(crate) count_write: [Option<u32>; 2],
    pub(crate) isync: bool,
}

#[derive(Default)]
pub(super) struct Controls {
    pub(super) rte: bool,
    pub(super) thread: Option<(ThreadCommand, Option<u8>)>,
    guest: bool,
    thread_bank: Option<u8>,
    peer_reads: u8,
    peer_writes: u8,
    supervisor_reads: u128,
    supervisor_writes: u128,
    reads: u32,
    writes: u32,
    pub(super) isync: bool,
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
    pub(super) fn read(&mut self, reg: ArchReg) -> Option<usize> {
        let i = index(reg)?;
        self.reads |= 1 << i;
        Some(CONTROL + i)
    }
    pub(super) fn write(&mut self, reg: ArchReg) -> Option<usize> {
        let i = index(reg)?;
        if matches!(i, 14 | 15 | 18 | 19 | 30 | 31) {
            return None;
        }
        self.writes |= 1 << i;
        Some(CONTROL + i)
    }

    pub(super) fn write_count(&mut self, high: bool) -> usize {
        let i = 18 + usize::from(high);
        self.writes |= 1 << i;
        CONTROL + i
    }

    pub(super) fn load(&self, regs: &HexagonRegisters, state: &PacketState, frame: &mut [u64]) {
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

    pub(super) fn publish(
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
    pub(super) fn guest_cell(&mut self, index: u8, write: bool) -> Option<usize> {
        if index >= 32 || (!self.guest && (self.supervisor_reads | self.supervisor_writes) != 0) {
            return None;
        }
        self.guest = true;
        self.slot_cell(index, write)
    }

    pub(super) fn system_cell(&mut self, index: u8, write: bool) -> Option<usize> {
        if self.guest {
            return None;
        }
        self.slot_cell(index, write)
    }

    pub(super) fn peer_cell(&mut self, index: u8, thread: u8, write: bool) -> Option<usize> {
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

    pub(super) fn load_supervisor(&self, state: &PacketState, frame: &mut [u64]) -> bool {
        use crate::isa::hexagon::decode::SupervisorOperation;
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
