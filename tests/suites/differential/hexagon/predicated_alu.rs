//! Ordinary predicate data and old/new Pu guards on scalar assignments.
use super::*;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

#[path = "extenders.rs"]
mod extenders;
#[path = "../../../support/hexagon_memory.rs"]
mod fixture;

#[test]
fn old_and_forwarded_alu_guards_with_a_compare_in_the_same_packet() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon conditional ALU oracle unavailable");
    };
    let mut packets = Vec::new();
    for guard in ["p2", "!p2", "p2.new", "!p2.new"] {
        for assignment in [
            "r3=#4",
            "r3:2=combine(r5,r6)",
            "r3=add(r5,r6)",
            "r3=sub(r5,r6)",
            "r3=add(r5,#-7)",
            "r3=xor(r5,r6)",
            "r3=and(r5,r6)",
            "r3=or(r5,r6)",
            "r3=sxtb(r5)",
            "r3=zxtb(r5)",
            "r3=sxth(r5)",
            "r3=zxth(r5)",
            "r3=aslh(r5)",
            "r3=asrh(r5)",
        ] {
            packets.push(format!("{{ p2=cmp.eq(r1,r7); if ({guard}) {assignment} }}"));
        }
    }
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon assembler unavailable");
    };
    assert_eq!(words.len(), 56);
    let mut cases = Vec::new();
    for encoding in &words {
        assert_eq!(encoding.len(), 2);
        for old in [0u32, 1, 0x80, 0xfe, 0xff] {
            for new in [false, true] {
                for operand in [0, 0x8000_0080, 0x7fff_ffff, 0xabc0_fedc] {
                    let mut state = HexState::zeroed();
                    state.w[..8].copy_from_slice(&[
                        0x1122_3344,
                        17,
                        0x5555_5555,
                        0xeeee_eeee,
                        0x7654_3210,
                        operand,
                        0x3141_5926,
                        if new { 17 } else { 23 },
                    ]);
                    state.w[I_PRED] = 0x5500_aa55 | (old << 16);
                    state.w[I_USR] = 0x0080_0003;
                    cases.push((encoding.clone(), state));
                }
            }
        }
    }
    assert_eq!(cases.len(), 2240);
    check_packets(&oracle, &packets, &words, &cases, 40);
}

fn check_packets(
    oracle: &PathBuf,
    packets: &[String],
    words: &[Vec<u32>],
    cases: &[(Vec<u32>, HexState)],
    inputs: usize,
) {
    let reference = run_oracle(oracle, cases);
    check_results(packets, words, cases, inputs, &reference, CODE_ADDR);
}

fn check_results(
    packets: &[String],
    words: &[Vec<u32>],
    cases: &[(Vec<u32>, HexState)],
    inputs: usize,
    reference: &[HexState],
    pc: u32,
) {
    assert_eq!(packets.len(), words.len());
    assert_eq!(cases.len(), words.len() * inputs);
    assert_eq!(cases.len(), reference.len());
    let mut memory = FlatMemory::new(0x100);
    let mut interpreter = SmirInterpreter::new();
    for (i, encoding) in words.iter().enumerate() {
        let functions = [OptLevel::O0, OptLevel::O1, OptLevel::O2].map(|level| {
            (
                level,
                fixture::function_at(encoding, level, HexagonIsa::V68, u64::from(pc)),
            )
        });
        for index in inputs * i..inputs * (i + 1) {
            let state = &cases[index].1;
            let expected = &reference[index].w;
            let detail = || {
                format!(
                    "{} {:08x?} p={:08x}",
                    packets[i],
                    &state.w[..8],
                    state.w[I_PRED]
                )
            };
            let cpu = run_rax_at(encoding, state, pc)
                .unwrap_or_else(|| panic!("CPU rejected {}", detail()));
            assert_eq!(cpu.w[..=I_USR], expected[..=I_USR], "CPU {}", detail());
            for (level, function) in &functions {
                let mut initial = rax_regs_from_state(state);
                initial.set_pc(pc);
                let mut ctx = fixture::context(&initial);
                let exit = interpreter.execute_block(
                    &mut ctx,
                    &mut memory,
                    function.entry_block().unwrap(),
                );
                assert!(
                    matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                    "{level:?} {exit:?} {}",
                    detail()
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(ctx.insn_count, 1);
                assert_eq!(h.r, expected[..NREG], "{level:?} {}", detail());
                assert_eq!(
                    u32::from_le_bytes(h.p),
                    expected[I_PRED],
                    "{level:?} {}",
                    detail()
                );
                assert_eq!(h.usr, expected[I_USR], "{level:?} {}", detail());
            }
        }
    }
}

#[test]
fn predicate_data_is_independent_of_the_encoded_producer_order() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon predicate data oracle unavailable");
    };
    // These are data inputs, including whole-byte and low-bit consumers.
    // Rotate the registers so every P register is both read and replaced.
    let mut assembly = Vec::new();
    for index in 0..4 {
        for template in [
            "pD=and(pA,pB)",
            "pD=or(pA,pB)",
            "pD=xor(pA,pB)",
            "pD=and(pA,!pB)",
            "pD=not(pA)",
            "pD=or(pA,!pB)",
            "pD=and(pA,and(pB,pC))",
            "pD=and(pA,or(pB,pC))",
            "pD=or(pA,and(pB,pC))",
            "pD=or(pA,or(pB,pC))",
            "pD=and(pA,and(pB,!pC))",
            "pD=and(pA,or(pB,!pC))",
            "pD=or(pA,and(pB,!pC))",
            "pD=or(pA,or(pB,!pC))",
            "pD=any8(pA)",
            "pD=all8(pA)",
            "r4=vitpack(pA,pB)",
            "r4=mux(pA,r8,r10)",
            "r4=mux(pA,#-3,#5)",
            "r4=mux(pA,r8,#-3)",
            "r4=mux(pA,#-3,r8)",
            "r5:4=vmux(pA,r9:8,r11:10)",
            "r5:4=mask(pA)",
            "r4=pA",
            "pD=fastcorner9(pA,pB)",
            "pD=!fastcorner9(pA,pB)",
            "r4+=sfmpy(r8,r10,pA):scale",
            "r5:4=valignb(r11:10,r9:8,pA)",
            "r5:4=vspliceb(r9:8,r11:10,pA)",
        ] {
            let mut consumer = template.to_owned();
            for (shift, name) in ["pA", "pB", "pC", "pD"].iter().enumerate() {
                consumer = consumer.replace(name, &format!("p{}", (index + shift) % 4));
            }
            assembly.push(format!("{{ p{index}=cmp.eq(r1,#0); {consumer} }}"));
        }
    }
    let Some(encodings) = assemble_packets(&assembly) else {
        return oracle_wire::unavailable("Hexagon predicate data assembler unavailable");
    };
    assert_eq!(encodings.len(), 29 * 4);
    let mut words = Vec::new();
    let mut packets = Vec::new();
    let mut cases = Vec::new();
    for (encoding, text) in encodings.iter().zip(assembly) {
        assert_eq!(encoding.len(), 2, "{text}");
        // LLVM may choose either order. Swap both words and their parse
        // fields so the oracle checks both forms without re-scheduling.
        let reversed = vec![
            (encoding[1] & !0xc000) | 0x4000,
            (encoding[0] & !0xc000) | 0xc000,
        ];
        for pair in [encoding, &reversed] {
            for old in [0, u32::MAX, 0x8169_fea5, 0x165a_813c] {
                for compare in [0, 1] {
                    let mut state = HexState::zeroed();
                    for i in 0..NREG {
                        state.w[i] = 0x3f80_0000 + 0x10_1010 * i as u32;
                    }
                    state.w[1] = compare;
                    state.w[I_PRED] = old;
                    cases.push((pair.clone(), state));
                }
            }
            packets.push(format!("{text} {pair:08x?}"));
            words.push(pair.clone());
        }
    }
    check_packets(&oracle, &packets, &words, &cases, 8);
}

#[test]
fn conditional_alu_uses_the_new_predicate_in_both_word_orders() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon forwarding oracle unavailable");
    };
    let mut assembly = Vec::new();
    for p in 0..4 {
        for expr in [
            "cmp.eq(r1,#0)",
            "cmp.gtu(r8,r10)",
            "bitsclr(r10,#0x8)",
            "tstbit(r1,#0)",
            "and(p2,p1)",
            "r1",
            "cmp.eq(r9:8,r11:10)",
            "vcmpb.eq(r9:8,r11:10)",
            "sfcmp.eq(r8,r10)",
        ] {
            for sense in ["", "!"] {
                assembly.push(format!(
                    "{{ p{p}={expr}; if ({sense}p{p}.new) r4=add(r5,r6) }}"
                ));
            }
        }
    }
    let Some(encodings) = assemble_packets(&assembly) else {
        return oracle_wire::unavailable("Hexagon forwarding assembler unavailable");
    };
    assert_eq!(encodings.len(), 72);
    let mut words = Vec::new();
    let mut packets = Vec::new();
    let mut cases = Vec::new();
    for (encoding, text) in encodings.iter().zip(assembly) {
        assert_eq!(encoding.len(), 2, "{text}");
        let reversed = vec![
            (encoding[1] & !0xc000) | 0x4000,
            (encoding[0] & !0xc000) | 0xc000,
        ];
        for pair in [encoding, &reversed] {
            for old in [0x33ff_00ff, 0xcc00_ff00, 0x8102_8102, 0xfe01_fe01] {
                for value in [0, 1] {
                    let mut state = HexState::zeroed();
                    for i in 0..NREG {
                        state.w[i] = 0x3f80_0000 + 13 * i as u32;
                    }
                    state.w[1] = value;
                    state.w[10] = state.w[8] + value;
                    state.w[I_PRED] = old;
                    cases.push((pair.clone(), state));
                }
            }
            packets.push(format!("{text} {pair:08x?}"));
            words.push(pair.clone());
        }
    }
    check_packets(&oracle, &packets, &words, &cases, 8);
}

#[test]
fn diff_four_issue_slots_with_control_predicate_extender_and_duplex_forms() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon packet slot oracle unavailable");
    };
    let packets = [
        "{ r4=usr; p0=and(p1,p2) }",
        "{ r13=c3; p0=and(p1,p2); r17=add(r12,r16); r11=xor(r14,r19) }",
        "{ r8=asl(r9,#3); r4=asl(r7,#1); r20=add(r3,r2); r13=xor(r1,r15) }",
        "{ r8=asl(r9,#3); r4=asl(r7,#1); r20=add(r3,##0x76543210) }",
        "{ r8=asl(r9,#3); r4=asl(r7,#1); r5=#4; r6=#5 }",
        "{ r17=asr(r15,#4); p0=and(p1,p2); r29=add(r10,r14); r19=or(r11,r9) }",
    ]
    .map(str::to_owned);
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon assembler unavailable");
    };
    // Two full XTYPE words leave exactly slots 1 and 0 for the duplex.
    // In the preceding packet the extender occupies a word but no slot.
    assert_eq!(words[4], [0x8c09_4348, 0x8c07_4144, 0x2845_2856]);
    assert_eq!(
        words[3],
        [0x8c09_4348, 0x8c07_4144, 0x0765_50c8, 0xb003_c214]
    );
    let mut cases = Vec::new();
    for program in &words {
        for seed in 0..64u32 {
            let mut input = HexState::zeroed();
            for (i, value) in input.w[..NREG].iter_mut().enumerate() {
                *value = 0x9e37_79b9u32
                    .wrapping_mul(i as u32 + seed)
                    .rotate_left(seed);
            }
            input.w[I_PRED] = 0x0180_7ffeu32.rotate_left(seed);
            input.w[I_USR] = ((seed & 3) << 22) | seed;
            cases.push((program.clone(), input));
        }
    }
    assert_eq!(cases.len(), 384);
    check_packets(&oracle, &packets, &words, &cases, 64);
}
