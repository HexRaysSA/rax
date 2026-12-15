//! Register counts use signed low-seven-bit offsets (V69 pp. 612–613,
//! 620). Require actual native execution for every supported host.
use super::*;

#[test]
fn signed_seven_bit_counts_at_both_widths_including_saturating_aliases() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon bidirectional shift oracle unavailable");
    };
    let mut packets = Vec::new();
    for op in ["asl", "asr", "lsl", "lsr"] {
        packets.push(format!("{{ r4={op}(r5,r6) }}"));
        packets.push(format!("{{ r5:4={op}(r11:10,r6) }}"));
    }
    packets.push("{ r5=asl(r5,r6):sat }".into());
    packets.push("{ r6=asr(r5,r6):sat }".into());
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon bidirectional shift assembler unavailable");
    };
    let mut cases = Vec::new();
    for program in &words {
        for low in 0..128 {
            for (index, src) in [
                0u64,
                1,
                u64::MAX,
                0x8000_0000,
                0x7fff_ffff,
                0xffff_ffff_8000_0000,
                0x8000_0000_0000_0000,
                0x7fff_ffff_ffff_ffff,
                0x9876_5432_1234_5678,
                0x0123_4567_0000_0002,
            ]
            .into_iter()
            .enumerate()
            {
                let mut initial = HexState::zeroed();
                initial.w[4] = 0x5678_1234;
                initial.w[5] = src as u32;
                initial.w[6] = low | if index % 2 != 0 { 0xffff_ff80 } else { 0 };
                initial.w[10] = src as u32;
                initial.w[11] = (src >> 32) as u32;
                initial.w[I_USR] = 0x0040_003e | u32::from(index == 8);
                initial.w[I_PRED] = 0x80fe_ff01;
                cases.push((program.clone(), initial));
            }
        }
    }
    assert_eq!(cases.len(), 12_800);
    let counts = check_packets(&oracle, &packets, &words, &cases, 1280);
    require_native(counts, cases.len());
}

#[test]
fn scalar_and_packed_clamps_accumulate_only_actual_overflow() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon sticky saturation oracle unavailable");
    };
    let packets = [
        "{r4=satb(r5)}",
        "{r4=satub(r5)}",
        "{r4=sath(r5)}",
        "{r4=satuh(r5)}",
        "{r4=add(r5,r6):sat}",
        "{r4=sub(r5,r6):sat}",
        "{r4=abs(r5):sat}",
        "{r4=neg(r5):sat}",
        "{r5:4=vaddh(r11:10,r7:6):sat}",
        "{r5:4=vsubh(r11:10,r7:6):sat}",
        "{r5:4=vaddub(r11:10,r7:6):sat}",
        "{r4=add(r5,r6):sat;r7=add(r1,r2):sat}",
    ]
    .map(str::to_owned);
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon sticky saturation assembler unavailable");
    };
    let values = [
        i32::MIN,
        i32::MIN + 1,
        -65536,
        -32769,
        -32768,
        -129,
        -128,
        -1,
        0,
        1,
        126,
        127,
        128,
        255,
        256,
        32767,
        32768,
        65535,
        65536,
        i32::MAX,
    ];
    let mut cases = Vec::new();
    for program in &words {
        for a in values {
            for b in [0, 1, -1, i32::MAX, i32::MIN] {
                for old in [0u32, 1] {
                    let mut state = HexState::zeroed();
                    state.w[1] = i32::MAX as u32;
                    state.w[2] = u32::from(a & 1 != 0);
                    state.w[5] = a as u32;
                    state.w[6] = b as u32;
                    state.w[7] = (b as u32).rotate_left(16);
                    state.w[10] = a as u32;
                    state.w[11] = (a as u32).rotate_left(8);
                    state.w[I_USR] = 0x00c0_0002 | old;
                    state.w[I_PRED] = 0x80ff_0102;
                    cases.push((program.clone(), state));
                }
            }
        }
    }
    assert_eq!(cases.len(), 2400);
    let counts = check_packets(&oracle, &packets, &words, &cases, 200);
    require_native(counts, cases.len());
}
