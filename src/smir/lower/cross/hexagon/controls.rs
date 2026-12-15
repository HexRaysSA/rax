//! Native packet control-register marshalling. Reads of protected counters
//! are resolved on every entry. PKTCOUNT writes are delivered separately to
//! the common retirement path so an increment precedes the explicit write.
use super::*;
use crate::smir::ir::types::{ArchReg, HexagonReg};

#[derive(Default)]
pub(crate) struct PacketState {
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
        state.isync = self.isync;
    }
}
