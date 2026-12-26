//! Regions that continue in others without leaving native code.

use rax_model_arm::common::cpu::CpuExit;

use super::runtime::run_both;
use super::*;
use crate::cortex_m::execute::Fault;
use crate::cortex_m::system::systick::csr;

/// A function that [`LOOP`] calls through a register, so that no region holds
/// both.
const FUNCTION: u32 = CODE + 0x800;
const BX_LR: u16 = 0x4770;

/// Calls the function at r4 as often as r1 says.
const LOOP: [u16; 5] = [
    0x47A0, // loop: blx r4
    0x3001, // adds r0, #1
    0x3901, // subs r1, #1
    0xD1FB, // bne loop
    BKPT,
];

/// Adds the words at r5 to the one at r6.
const SUM: [u16; 5] = [
    0x682A, // ldr r2, [r5]
    0x3504, // adds r5, #4
    0x189B, // adds r3, r3, r2
    0x6033, // str r3, [r6]
    BX_LR,
];
/// The instructions of a round of [`LOOP`] with [`SUM`].
const ROUND: u64 = 9;

fn summing(rounds: u32, verify: bool) -> Pair {
    let mut pair = Pair::m4(&LOOP);
    pair.code(FUNCTION, &SUM);
    pair.set(1, rounds);
    pair.set(4, FUNCTION | 1);
    pair.set(5, DATA);
    pair.set(6, DATA + 0x2000);
    pair.native.jit.as_mut().unwrap().verify = verify;
    pair
}

/// The loop, the function and the code after the call are entered once each.
#[test]
fn calls_through_registers_stay_native() {
    let mut pair = summing(1000, false);
    let progress = pair.run(100_000);
    assert_eq!(progress.steps, 1000 * ROUND + 1);
    let stats = stats(&pair.native);
    assert_eq!(stats.native, 1000 * ROUND);
    assert_eq!(
        (stats.compiled, stats.entries, stats.failed),
        (3, 3, 0),
        "{stats:?}"
    );
}

/// `tbb`, `tbh`, loads of the PC and moves to it reach other regions.
#[test]
fn computed_jumps_stay_native() {
    // Every program jumps to `next: adds r0, #1; subs r1, #1; bne CODE; bkpt`.
    let next = CODE + 0xF0;
    let programs: [&[u16]; 6] = [
        &[0xE8DF, 0xF002, 0x7676], // tbb [pc, r2]
        &[0xE8DF, 0xF012, 0x0076], // tbh [pc, r2, lsl #1]
        &[0xF8D3, 0xF000],         // ldr.w pc, [r3]
        &[0x46A7],                 // mov pc, r4
        &[0x4720],                 // bx r4
        &[0xE893, 0x8040],         // ldm.w r3, {r6, pc}
    ];
    for (index, program) in programs.into_iter().enumerate() {
        for verify in [false, true] {
            let mut pair = Pair::m4(program);
            pair.code(next, &[0x3001, 0x3901, 0xD184, BKPT]);
            pair.both(|cpu| {
                let base = if index == 5 { DATA + 4 } else { DATA };
                cpu.memory_mut().write_u32(base.into(), next | 1).unwrap();
            });
            pair.native.jit.as_mut().unwrap().verify = verify;
            pair.set(1, 500);
            pair.set(2, 0);
            pair.set(3, DATA);
            pair.set(4, next | 1);
            let progress = pair.run_described(100_000, || format!("jump {index}"));
            assert_eq!(progress.steps, 500 * 4 + 1, "jump {index}");
            assert_eq!(pair.native.regs[0], 500);
            let stats = stats(&pair.native);
            assert_eq!(stats.native, 500 * 4, "jump {index}");
            if !verify {
                assert!(stats.entries <= 2, "jump {index}: {stats:?}");
            }
        }
    }
}

/// The limit of a run holds over all regions it passes.
#[test]
fn limits_are_exact_across_regions() {
    for verify in [false, true] {
        for limit in 1..50 {
            let mut pair = summing(20, verify);
            let mut steps = 0;
            loop {
                let progress = pair.run_described(limit, || format!("limit {limit}"));
                steps += progress.steps;
                if progress.stop.is_some() {
                    break;
                }
                assert_eq!(progress.steps, limit);
            }
            assert_eq!(steps, 20 * ROUND + 1);
        }
    }
}

/// An exit reports the instruction of the region it is in, which is another
/// one than native code was entered at.
#[test]
fn exits_from_following_regions_are_precise() {
    let end = MEMORY_SIZE as u32;
    for verify in [false, true] {
        for rounds in 0..12 {
            // The load of round `rounds` is the first behind the memory.
            let mut pair = summing(100, verify);
            pair.run(5 * ROUND);
            pair.set(5, end - 4 * rounds);
            let progress = pair.run_described(1000, || format!("load {rounds}"));
            let stop = progress.stop.unwrap();
            assert!(matches!(stop.result, Err(Fault::Bus { address, .. }) if address == end));
            assert_eq!(stop.pc, FUNCTION);
            assert_eq!(progress.steps, u64::from(rounds) * ROUND + 2);

            // The store of this round is.
            let mut pair = summing(100, verify);
            pair.code(FUNCTION, &[0x602B, 0x3504, 0x3301, NOP, BX_LR]);
            pair.run(5 * ROUND);
            pair.set(5, end - 4 * rounds);
            let progress = pair.run_described(1000, || format!("store {rounds}"));
            assert_eq!(progress.stop.unwrap().pc, FUNCTION);
            assert_eq!(progress.steps, u64::from(rounds) * ROUND + 2);
        }
    }

    // The function ends in instructions that the interpreter executes: it eq;
    // svceq #1 in one round, and wfi in every round.
    for (ending, stops) in [([0xBF08, 0xDF01], 1), ([NOP, 0xBF30], 40)] {
        let mut pair = summing(40, false);
        // cmp r1, #20
        pair.code(FUNCTION, &[0x2914, ending[0], ending[1], BX_LR]);
        for _ in 0..stops {
            let stop = pair.run(1000).stop.unwrap();
            assert_eq!(stop.pc, FUNCTION + 4);
            pair.both(|cpu| cpu.sleeping = false);
        }
        let stop = pair.run(1000).stop.unwrap();
        assert!(matches!(stop.result, Ok(CpuExit::Breakpoint(_))));
    }
}

/// Regions are not followed after their code changed, whoever changed it.
#[test]
fn changed_regions_are_not_followed() {
    // The function replaces its own addition, the one of the loop, and one
    // that is not executed.
    for target in [FUNCTION + 4, CODE + 2, FUNCTION + 0x20] {
        for verify in [false, true] {
            let mut pair = Pair::m4(&LOOP);
            // strh r7, [r6]; adds r7, #1; adds r3, #1; bx lr
            pair.code(FUNCTION, &[0x8037, 0x3701, 0x3301, BX_LR]);
            pair.native.jit.as_mut().unwrap().verify = verify;
            pair.set(1, 150);
            pair.set(4, FUNCTION | 1);
            pair.set(6, target);
            // adds r0, #0 and the following constants
            pair.set(7, 0x3000);
            pair.run_described(100_000, || format!("{target:#x}"));
            assert_eq!(pair.native.regs[1], 0);
        }
    }

    // The host replaces the function between two runs.
    let mut pair = summing(1000, false);
    pair.run(100 * ROUND);
    let sum = pair.native.regs[3];
    pair.code(FUNCTION + 4, &[NOP]);
    pair.run(100 * ROUND);
    assert_eq!(pair.native.regs[3], sum);
    pair.code(CODE + 2, &[0x3002]);
    pair.run(100 * ROUND);
    assert_eq!(pair.native.regs[0], 400);
}

/// Different modes have different regions for the same address, which do not
/// follow each other.
#[test]
fn modes_keep_their_own_regions() {
    let mut pair = Pair::m4(&LOOP);
    // push {r0, r1}; pop {r0, r1}; bx lr
    pair.code(FUNCTION, &[0xB403, 0xBC03, BX_LR]);
    pair.set(4, FUNCTION | 1);
    for round in 0..12u8 {
        pair.both(|cpu| {
            cpu.control = round & 3;
            set_traps(cpu, round & 4 != 0, round & 8 != 0);
        });
        pair.set(1, 50);
        pair.enter(CODE, 0);
        pair.run_described(1000, || format!("round {round}"));
        // The words below both stacks show which one the function used.
        pair.both(|cpu| cpu.regs[0] = cpu.regs[0].wrapping_mul(3));
    }
    assert!(stats(&pair.native).entries <= 12 * 3);
}

/// Between timer events that are less than a region apart, the instructions
/// also run in native code.
#[test]
fn short_timer_periods_run_natively() {
    for period in [12, 25, 60, 150] {
        let mut pair = summing(4000, false);
        pair.code(HANDLER, &[0x3701, BX_LR]);
        pair.both(|cpu| {
            let timer = cpu.systick_mut();
            timer.write_rvr(period);
            timer.write_csr(csr::ENABLE | csr::CLKSOURCE | csr::TICKINT);
            cpu.regs[5] = DATA;
        });
        let mut executed = 0;
        for _ in 0..200 {
            let before = pair.native.insn_count;
            run_both(&mut pair, 100);
            executed += pair.native.insn_count - before;
            pair.set(5, DATA);
        }
        let native = stats(&pair.native).native;
        assert!(
            native * 10 > executed * 8,
            "period {period}: {native} of {executed} instructions"
        );
        assert!(pair.native.regs[7] > 20, "period {period}");
    }
}
