//! General and predicate register transfer for a native packet.

use super::PacketState;
use super::frame::{CLAIMS, CONFLICT, FRAME_FAULT, OLD_PRED, P3_SELECTED, PRED, STICKY};
use rax_state::hexagon::HexagonRegisters;

/// Load R0..R31 and P0..P3 and clear the status cells.
pub(crate) fn load(registers: &HexagonRegisters, frame: &mut [u64]) {
    for (cell, value) in frame[..PRED].iter_mut().zip(registers.r) {
        *cell = u64::from(value);
    }
    for (index, value) in registers.p.into_iter().enumerate() {
        frame[PRED + index] = u64::from(value);
        frame[OLD_PRED + index] = u64::from(value);
    }
    for status in [CLAIMS, CONFLICT, FRAME_FAULT, P3_SELECTED, STICKY] {
        frame[status] = 0;
    }
}

/// Publish the sticky USR flags, R0..R31 and the predicates that the packet
/// wrote. Control registers must be published first, because the packet may
/// also write USR.
pub(crate) fn publish(registers: &mut HexagonRegisters, state: &PacketState, frame: &[u64]) {
    // OVF and the five FP exception flags become visible together.
    // Ordinary USR reads within the packet still use its entry value.
    if frame[STICKY] != 0 {
        registers.set_usr(registers.usr() | (frame[STICKY] as u32 & 0x3f));
    }
    for (register, value) in registers.r.iter_mut().zip(&frame[..PRED]) {
        *register = *value as u32;
    }
    // A read-only predicate may have temporary old/new SMIR writes.
    // Only actual packet writes may update the packed C4 backing word.
    for i in 0..4 {
        let pipeline = i == 3
            && state.inner_end
            && (frame[P3_SELECTED] != 0 || registers.p[3] != frame[PRED + 3] as u8);
        if pipeline || state.predicates & (1 << i) != 0 {
            registers.set_predicate(i, frame[PRED + i] as u8);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::frame::FIRST_TEMP;
    use super::*;

    #[test]
    fn entry_loads_registers_and_clears_only_the_status_cells() {
        let mut registers = HexagonRegisters::default();
        registers.r = std::array::from_fn(|i| 0x8000_0000 | i as u32);
        registers.p = [0x00, 0xff, 0x0f, 0x80];
        let mut frame = vec![u64::MAX; FIRST_TEMP];

        load(&registers, &mut frame);

        for (cell, value) in frame.iter().enumerate() {
            let expected = match cell {
                0..=31 => 0x8000_0000 | cell as u64,
                32..=35 => u64::from(registers.p[cell - 32]),
                36..=39 => u64::from(registers.p[cell - 36]),
                40 | 41 | 43 | 76 | 94 => 0,
                _ => u64::MAX,
            };
            assert_eq!(*value, expected, "cell {cell}");
        }
    }

    #[test]
    fn exit_publishes_only_written_predicates_and_sticky_flags() {
        let mut registers = HexagonRegisters::default();
        registers.set_usr(0x0001_0002);
        let mut frame = vec![0; FIRST_TEMP];
        load(&registers, &mut frame);
        frame[31] = 0xffff_ffff_1234_5678;
        frame[PRED..PRED + 4].copy_from_slice(&[0x11, 0x22, 0x33, 0x44]);
        frame[STICKY] = 0xffff_ffff_ffff_ffc1;
        let mut state = PacketState {
            predicates: 0b0101,
            ..PacketState::default()
        };

        publish(&mut registers, &state, &frame);
        assert_eq!(registers.r[31], 0x1234_5678);
        assert_eq!(registers.p, [0x11, 0, 0x33, 0]);
        assert_eq!(registers.usr(), 0x0001_0003);

        // A loop end publishes P3 without a predicate write in the packet.
        state.inner_end = true;
        publish(&mut registers, &state, &frame);
        assert_eq!(registers.p, [0x11, 0, 0x33, 0x44]);
    }
}
