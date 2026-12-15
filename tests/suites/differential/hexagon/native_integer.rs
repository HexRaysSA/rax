//! V69 register-only integer operations and their native packet forms.
use super::*;

#[test]
fn integer_bit_operations_reductions_and_full_precision_products() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon integer register oracle unavailable");
    };
    let packets = [
        "{r12=swiz(r10)}",
        "{p2=tlbmatch(r11:10,r4)}",
        "{r13:12=vrmaxh(r11:10,r6)}",
        "{r13:12=vrmaxuh(r11:10,r6)}",
        "{r13:12=vrmaxuw(r11:10,r6)}",
        "{r13:12=vrmaxw(r11:10,r6)}",
        "{r13:12=vrminh(r11:10,r6)}",
        "{r13:12=vrminuh(r11:10,r6)}",
        "{r13:12=vrminuw(r11:10,r6)}",
        "{r13:12=vrminw(r11:10,r6)}",
        "{r13:12=pmpyw(r10,r4)}",
        "{r13:12^=pmpyw(r10,r4)}",
        "{r13:12=vpmpyh(r10,r4)}",
        "{r13:12^=vpmpyh(r10,r4)}",
        "{r12=cmpyiw(r11:10,r5:4):<<1:sat}",
        "{r12=cmpyiw(r11:10,r5:4):<<1:rnd:sat}",
        "{r12=cmpyiw(r11:10,r5:4*):<<1:sat}",
        "{r12=cmpyiw(r11:10,r5:4*):<<1:rnd:sat}",
        "{r12=cmpyrw(r11:10,r5:4):<<1:sat}",
        "{r12=cmpyrw(r11:10,r5:4):<<1:rnd:sat}",
        "{r12=cmpyrw(r11:10,r5:4*):<<1:sat}",
        "{r12=cmpyrw(r11:10,r5:4*):<<1:rnd:sat}",
        "{r12=brev(r10)}",
        "{r13:12=brev(r11:10)}",
        "{r13:12=decbin(r11:10,r5:4)}",
        "{r12=cl0(r10)}",
        "{r12=cl0(r11:10)}",
        "{r12=cl1(r10)}",
        "{r12=cl1(r11:10)}",
        "{r12=clb(r10)}",
        "{r12=normamt(r10)}",
        "{r12=clb(r11:10)}",
        "{r12=ct0(r10)}",
        "{r12=ct0(r11:10)}",
        "{r12=ct1(r10)}",
        "{r12=ct1(r11:10)}",
        "{r13:12=lfs(r11:10,r5:4)}",
        "{r12=parity(r11:10,r5:4)}",
        "{r12=add(clb(r10),#-7)}",
        "{r12=add(clb(r11:10),#-7)}",
        "{r12=normamt(r11:10)}",
        "{r12=parity(r10,r4)}",
        "{r12=popcount(r11:10)}",
        // Aliases force both halves of each pair to be read before writing.
        "{r11:10=pmpyw(r11,r10)}",
        "{r11:10^=vpmpyh(r10,r11)}",
        "{r11:10=decbin(r11:10,r5:4)}",
        "{r10=cmpyiw(r11:10,r5:4):<<1:rnd:sat}",
        "{r11:10=vrmaxw(r11:10,r6)}",
    ]
    .map(str::to_owned);
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon integer register assembler unavailable");
    };
    let mut cases = Vec::new();
    let mut prng = 0x7890_12abu32;
    for program in &words {
        for seed in 0..128u32 {
            let mut input = HexState::zeroed();
            for reg in &mut input.w[..NREG] {
                prng ^= prng << 13;
                prng ^= prng >> 17;
                prng ^= prng << 5;
                *reg = prng;
            }
            if seed < 16 {
                let edge = [
                    0u32,
                    1,
                    u32::MAX,
                    0x8000_0000,
                    0x7fff_ffff,
                    0xc000_0000,
                    0x4000_0000,
                    0x0000_ffff,
                    0x8000_8000,
                    0x7fff_7fff,
                    0x8000_0001,
                    0x0800_0000,
                    0x0001_0000,
                    0x00ff_ff00,
                    0x5555_5555,
                    0xaaaa_aaaa,
                ][seed as usize];
                input.w[4..14].fill(edge);
            } else if seed < 80 {
                let bit = 1u64 << (seed - 16);
                input.w[10] = bit as u32;
                input.w[11] = (bit >> 32) as u32;
                if seed & 1 == 0 {
                    input.w[4] = u32::MAX;
                    input.w[5] = u32::MAX;
                }
            }
            input.w[I_USR] = 0x0040_003e | u32::from(seed >= 96);
            input.w[I_PRED] = 0x01ff_80feu32.rotate_left(seed);
            cases.push((program.clone(), input));
        }
    }
    assert_eq!(cases.len(), 6144);
    let counts = check_packets(&oracle, &packets, &words, &cases, 128);
    require_native(counts, cases.len());
}

#[test]
fn decbin_all_state_bucket_value_and_path_combinations_and_tlb_mask_edges() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon state-table oracle unavailable");
    };
    let packets = ["{r13:12=decbin(r11:10,r5:4)}", "{p2=tlbmatch(r11:10,r4)}"].map(str::to_owned);
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon state-table assembler unavailable");
    };
    let mut cases = Vec::new();
    for state in 0..64 {
        for bucket in 0..4 {
            for mps in 0..2 {
                for path in 0..2 {
                    let mut input = HexState::zeroed();
                    input.w[4] = 0xffff_ffe0;
                    input.w[5] = 0xffff_fec0 | (mps << 8) | state;
                    input.w[10] = 0x8010_0000 | (bucket << 29);
                    input.w[11] = if path == 0 { 0 } else { u32::MAX };
                    input.w[I_PRED] = 0x8102_7fff;
                    cases.push((words[0].clone(), input));
                }
            }
        }
    }
    for trailing in 0..=7 {
        for valid in 0..2 {
            for bit in 0..32 {
                for exact in [false, true] {
                    let mut input = HexState::zeroed();
                    input.w[10] = if trailing == 7 { 0 } else { 1 << trailing };
                    input.w[11] = (valid << 31) | 0x2a55_aa55;
                    input.w[4] = input.w[11] ^ if exact { 0 } else { 1 << bit };
                    input.w[I_PRED] = 0xfe81_0300;
                    cases.push((words[1].clone(), input));
                }
            }
        }
    }
    assert_eq!(cases.len(), 2048);
    let counts = check_packets(&oracle, &packets, &words, &cases, 1024);
    require_native(counts, cases.len());
}
