//! Exercise every old/new and positive/negative Pu guard on an ALU assignment.
use super::*;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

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
    let reference = run_oracle(&oracle, &cases);
    assert_eq!(cases.len(), reference.len());
    let mut memory = FlatMemory::new(0x100);
    let mut interpreter = SmirInterpreter::new();
    for (i, encoding) in words.iter().enumerate() {
        let functions = [OptLevel::O0, OptLevel::O1, OptLevel::O2]
            .map(|level| (level, fixture::function(encoding, level)));
        for index in 40 * i..40 * (i + 1) {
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
            let cpu =
                run_rax(encoding, state).unwrap_or_else(|| panic!("CPU rejected {}", detail()));
            assert_eq!(cpu.w[..=I_USR], expected[..=I_USR], "CPU {}", detail());
            for (level, function) in &functions {
                let mut ctx = fixture::context(&rax_regs_from_state(state));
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
