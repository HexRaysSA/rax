//! V69 PRM pp. 387–388, 429 and 593. Use the same raw input on QEMU,
//! the direct CPU, SMIR and each enabled native optimization level.
use super::*;

fn state(pair: u64, shift: u32) -> HexState {
    let mut state = HexState::zeroed();
    state.w[0] = 0x1234_5678;
    state.w[1] = 0x8765_4321;
    state.w[3] = shift;
    state.w[4] = 0x00ff_01fe;
    state.w[5] = 0x7f80_00ff;
    state.w[10] = pair as u32;
    state.w[11] = (pair >> 32) as u32;
    state.w[I_PRED] = 0x80ff_0110;
    state.w[I_USR] = 0x0080_0003;
    state
}

#[test]
fn convergent_rounding_all_counts_aliases_and_both_sides_of_ties() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon convergent rounding oracle unavailable");
    };
    for (width, reg) in [(32, "r10"), (64, "r11:10")] {
        let mut packets: Vec<_> = (0..width)
            .map(|n| format!("{{ {reg}=cround({reg},#{n}) }}"))
            .collect();
        packets.push(format!("{{ {reg}=cround({reg},r3) }}"));
        let Some(words) = assemble_packets(&packets) else {
            return oracle_wire::unavailable("Hexagon convergent rounding assembler unavailable");
        };
        let mut cases = Vec::new();
        let mut texts = Vec::new();
        let mut programs = Vec::new();
        let sign = 1u64 << (width - 1);
        for n in 0..width {
            // Build positive and negative even/odd quotient ties, adjacent
            // values, and cases that overflow if bias is added at source width.
            let step = 1u64 << n;
            let half = step >> 1;
            let odd = step.wrapping_add(half);
            let mut values = vec![
                0,
                1,
                u64::MAX,
                sign,
                sign - 1,
                sign + 1,
                sign - 2,
                sign.wrapping_add(2),
            ];
            for tie in [half, odd, half.wrapping_neg(), odd.wrapping_neg()] {
                values.extend([tie.wrapping_sub(1), tie, tie.wrapping_add(1)]);
            }
            assert_eq!(values.len(), 20);
            for index in [n as usize, width as usize] {
                texts.push(format!("{} shift {n}", packets[index]));
                programs.push(words[index].clone());
                for &value in &values {
                    cases.push((words[index].clone(), state(value, 0xffff_ffc0 | n)));
                }
            }
        }
        let counts = check_packets(&oracle, &texts, &programs, &cases, 20);
        require_native(counts, cases.len());
    }
}

#[test]
fn unsigned_byte_matches_and_sum_of_differences_write_the_encoded_pair() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon packed byte oracle unavailable");
    };
    let mut packets: Vec<_> = (0..=255)
        .map(|v| format!("{{ p2=vcmpb.eq(r11:10,#{v}) }}"))
        .collect();
    for dest in ["r11:10", "r5:4", "r7:6"] {
        for op in ["=", "+="] {
            packets.push(format!("{{ {dest}{op}vrsadub(r11:10,r5:4) }}"));
        }
    }
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon packed byte assembler unavailable");
    };
    let mut cases = Vec::new();
    for (i, word) in words.iter().enumerate() {
        for lane in 0..8 {
            let byte = i as u8;
            let mut bytes = [!byte; 8];
            bytes[lane] = byte;
            let mut input = state(u64::from_le_bytes(bytes), 0);
            input.w[6] = u32::MAX;
            input.w[7] = u32::MAX - 1;
            cases.push((word.clone(), input));
        }
    }
    assert_eq!(cases.len(), 2096);
    let counts = check_packets(&oracle, &packets, &words, &cases, 8);
    require_native(counts, cases.len());
}
