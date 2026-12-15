//! LLVM packets for V68 §§2.2, 5.8.4 and p.221. Each sequence fits
//! the four-word oracle window. Use paired readback for values outside
//! the oracle wire format, including UGP and the opaque C5 high word.
use super::*;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

#[path = "../../../support/hexagon_memory.rs"]
mod fixture;

#[test]
fn diff_scalar_and_paired_control_readback() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon control transfer oracle unavailable");
    };
    let programs = [
        // QEMU user mode has storage for C19:18 but no PCUME counting.
        // Set both halves before readback and keep all enables clear.
        "{ c19:18=r1:0 }\n{ r7:6=c19:18 }",
        "{ c18=r0 }\n{ c19=r1 }\n{ r7:6=c19:18 }",
        "{ c19:18=r1:0 }\n{ r6=c18 }\n{ r7=c19 }",
        "{ c19:18=r1:0; r0=#0 }\n{ r7:6=c19:18 }",
        "{ ugp=r0 }\n{ r6=ugp }",
        "{ c11:10=r1:0 }\n{ r7:6=c11:10 }",
        "{ ugp=r0 }\n{ gp=r1 }\n{ r31:30=c11:10 }",
        "{ c11:10=r1:0 }\n{ r6=ugp }\n{ r7=gp }",
        "{ c11:10=r1:0; r1=#1 }\n{ r1:0=c11:10 }",
        "{ c11:10=r31:30 }\n{ r29:28=c11:10 }",
        // Compare the PC difference across two packets. The oracle's
        // text address differs from the direct and lifted fixtures.
        "{ r9=pc }\n{ r7:6=c9:8 }\n{ r7=sub(r7,r9) }\n{ r9=#0 }",
        "{ c5:4=r1:0 }\n{ r7:6=c5:4 }",
        "{ c5:4=r1:0 }\n{ r6=p3:0 }",
        "{ c5=r0 }\n{ r6=c5 }",
        "{ c5:4=r1:0 }\n{ r6=c5 }",
        "{ c5=r0 }\n{ r7:6=c5:4 }",
        "{ c5:4=r1:0 }\n{ c5=r2 }\n{ r7:6=c5:4 }",
        // QEMU 11 alone can forward the compare into an ordinary C4
        // read unless there is also an explicit old P0 source. The raw
        // two-slot form is tested against §3.3.1 in packet_controls.rs.
        "{ c5:4=r1:0 }\n{ r7:6=c5:4; p0=cmp.eq(r1,r2); r8=p0 }",
        "{ usr=r0 }\n{ r6=usr }",
        "{ usr=r0 }\n{ r3:2=c9:8 }\n{ r3=#0 }",
        "{ r6=usr; r2=add(r3,r7):sat }",
    ]
    .map(str::to_owned);
    let Some(encodings) = assemble_packets(&programs) else {
        return oracle_wire::unavailable("Hexagon assembler unavailable");
    };
    const INPUTS: usize = 64;
    let mut cases = Vec::new();
    for words in &encodings {
        for seed in 0..INPUTS as u32 {
            let mut input = HexState::zeroed();
            for (i, value) in input.w[..NREG].iter_mut().enumerate() {
                *value = (0x9e37_79b9u32.wrapping_mul(i as u32 + seed)).rotate_left(seed);
            }
            input.w[0] = 0xffff_ffc0 | seed;
            input.w[1] = (seed << 16) | 0x40 | seed;
            if seed & 1 == 0 {
                input.w[2] = input.w[1];
            }
            input.w[I_PRED] = 0x5500_807f ^ seed;
            input.w[I_USR] = ((seed & 3) << 22) | (seed & 0x3f);
            // QEMU 11 genptr.c permits bits 19:17 even on V68. Compare
            // all other fields and exercise those three separately against
            // the architecture's reserved-bit rules in packet_status.rs.
            if words[0] == 0x6220_c008 {
                let bit = 1u32 << (seed & 31);
                input.w[0] = (if seed < 32 { bit } else { !bit }) & !0x000e_0000;
            }
            input.w[I_GP] = 0x3fc0;
            cases.push((words.clone(), input));
        }
    }
    assert_eq!(cases.len(), 1344);
    let reference = run_oracle(&oracle, &cases);
    assert_eq!(reference.len(), cases.len());
    let mut mem = FlatMemory::new(0x100);
    let mut interpreter = SmirInterpreter::new();
    for (i, words) in encodings.iter().enumerate() {
        let functions = [OptLevel::O0, OptLevel::O1, OptLevel::O2]
            .map(|level| (level, fixture::function(words, level)));
        for index in i * INPUTS..(i + 1) * INPUTS {
            let input = &cases[index].1;
            let expected = &reference[index].w;
            let tag = || format!("{} input {}", programs[i], index % INPUTS);
            let result =
                run_rax(words, input).unwrap_or_else(|| panic!("direct rejected {}", tag()));
            assert_eq!(result.w[..I_PC], expected[..I_PC], "direct {}", tag());
            for (level, f) in &functions {
                let mut state = fixture::context(&rax_regs_from_state(input));
                let exit =
                    interpreter.execute_block(&mut state, &mut mem, f.entry_block().unwrap());
                assert!(
                    matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                    "{level:?} {exit:?} {}",
                    tag()
                );
                let ArchRegState::Hexagon(h) = &state.arch_regs else {
                    panic!()
                };
                assert_eq!(state.insn_count, programs[i].matches('{').count() as u64);
                assert_eq!(h.r, expected[..NREG], "{level:?} {}", tag());
                assert_eq!(
                    u32::from_le_bytes(h.p),
                    expected[I_PRED],
                    "{level:?} {}",
                    tag()
                );
                assert_eq!(h.usr, expected[I_USR], "{level:?} {}", tag());
                assert_eq!(h.gp, expected[I_GP], "{level:?} {}", tag());
            }
        }
    }
}

#[test]
fn diff_clocks_without_a_user_grant() {
    // QEMU 11 linux-user exposes zero for these hardware clocks. Test the
    // ungranted state with nonzero physical counts. Progress with grants
    // enabled has a separate rational-time model in the bare-metal tests.
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon clock oracle unavailable");
    };
    let programs = [
        "{ c15:14=r1:0 }\n{ r7:6=c15:14 }",
        "{ c31:30=r1:0 }\n{ r7:6=c31:30 }",
        "{ c14=r0 }\n{ c15=r1 }\n{ r7:6=c15:14 }",
        "{ c30=r0 }\n{ c31=r1 }\n{ r7:6=c31:30 }",
        "{ r8=c14 }\n{ r9=c15 }\n{ r10=c30 }\n{ r11=c31 }",
        "{ r31:30=c15:14 }\n{ r29:28=c31:30 }",
    ]
    .map(str::to_owned);
    let Some(encodings) = assemble_packets(&programs) else {
        return oracle_wire::unavailable("Hexagon clock assembler unavailable");
    };
    let mut cases = Vec::new();
    for words in &encodings {
        for seed in 0..64u32 {
            let mut input = HexState::zeroed();
            for (i, value) in input.w[..NREG].iter_mut().enumerate() {
                *value = (0x9e37_79b9u32.wrapping_mul(i as u32 + seed)).rotate_left(seed);
            }
            cases.push((words.clone(), input));
        }
    }
    assert_eq!(cases.len(), 384);
    let reference = run_oracle(&oracle, &cases);
    assert_eq!(reference.len(), cases.len());
    for (i, words) in encodings.iter().enumerate() {
        let functions = [OptLevel::O0, OptLevel::O1, OptLevel::O2]
            .map(|level| (level, fixture::function(words, level)));
        for index in i * 64..(i + 1) * 64 {
            let mut before = rax_regs_from_state(&cases[index].1);
            before.c[14..16].copy_from_slice(&[0xffff_ffff, 7]);
            before.c[30..32].copy_from_slice(&[0x7654_3210, 0xdead_beef]);
            let (mut cpu, ram, _) = fixture::machine(words[0], 0, CODE_ADDR, Endianness::Little);
            cpu.set_user_clock_access(Some(false), Some(false)).unwrap();
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            for (n, word) in words.iter().enumerate() {
                ram.write_obj(
                    word.to_le(),
                    GuestAddress(u64::from(CODE_ADDR) + 4 * n as u64),
                )
                .unwrap();
                assert!(cpu.step_insn().unwrap().is_none());
            }
            let expected = &reference[index].w[..NREG];
            assert_eq!(fixture::regs(&cpu).r, expected, "direct {}", programs[i]);
            for (level, f) in &functions {
                let mut ctx = fixture::context(&before);
                let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                    unreachable!()
                };
                h.clocks.user_upcycle = Some(false);
                h.clocks.user_utimer = Some(false);
                let result = SmirInterpreter::new().execute_block(
                    &mut ctx,
                    &mut FlatMemory::new(0x100),
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.r, expected, "{level:?} {}", programs[i]);
                assert_eq!(ctx.insn_count, words.len() as u64);
            }
        }
    }
}
