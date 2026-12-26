//! Budgets, counters, timers and interrupts.

use rax_model_arm::common::cpu::{ArmException, CpuExit};

use super::*;
use crate::cortex_m::system::systick::{SysTick, csr};

/// [`ArmCpu::run_for`] in single steps.
pub(super) fn run_by_steps(cpu: &mut CortexMCpu, limit: u64) -> String {
    for _ in 0..limit {
        match cpu.step() {
            Ok(CpuExit::Continue) => {}
            other => return format!("{other:?}"),
        }
    }
    format!("{:?}", Ok::<_, ()>(CpuExit::MaxInstructions))
}

/// Everything outside of memory and the registers.
pub(super) fn devices(cpu: &CortexMCpu) -> String {
    format!("{:x?} {:x?} {:x?}", cpu.systick(), cpu.nvic(), cpu.scb())
}

/// Runs the native CPU with `run_for` and the other one in single steps.
#[track_caller]
pub(super) fn run_both(pair: &mut Pair, limit: u64) -> String {
    let native = format!("{:?}", pair.native.run_for(limit));
    let interpreted = run_by_steps(&mut pair.interpreted, limit);
    assert_eq!(native, interpreted, "result (native left)");
    pair.compare(|| format!("after {native}"));
    assert_eq!(devices(&pair.native), devices(&pair.interpreted));
    native
}

/// Every budget stops at the exact instruction, wherever it is in a region.
#[test]
fn budgets_are_exact() {
    let program = [
        0x3001, // loop: adds r0, #1
        0x2807, // cmp r0, #7
        0xBF08, // it eq
        0x2000, // moveq r0, #0
        0x6030, // str r0, [r6]
        0x3901, // subs r1, #1
        0xD1F8, // bne loop
        0x3201, // adds r2, #1
        BKPT,
    ];
    for budget in 1..40 {
        let mut pair = Pair::m4(&program);
        pair.set(1, 20);
        pair.set(6, DATA);
        let mut retired = 0;
        loop {
            let progress = pair.run(budget);
            if progress.stop.is_some() {
                break;
            }
            retired += progress.steps;
            assert_eq!(progress.steps, budget);
            assert_eq!(pair.native.insn_count, retired);
            assert_eq!(pair.native.cycle_count, retired);
        }
        assert_eq!(pair.native.insn_count, 20 * 7 + 1);
    }
}

/// The program of the interrupt tests. It changes the masks in a loop:
///
/// ```text
/// loop: cpsid i
///       adds r0, #1
///       str r0, [r6]
///       cpsie i
///       adds r1, #1
///       msr basepri, r2
///       adds r1, #1
///       msr basepri, r3
///       bl function
///       b loop
/// ```
const MASKING: [u16; 13] = [
    0xB672, 0x3001, 0x6030, 0xB662, 0x3101, 0xF382, 0x8811, 0x3101, 0xF383, 0x8811, 0xF000, 0xF801,
    0xE7F2,
];

/// `adds r4, #1; bx lr`, behind [`MASKING`].
const FUNCTION: [u16; 2] = [0x3401, 0x4770];

/// Counts exceptions by their number in the words at r7 and returns.
const COUNTING: [u16; 7] = [
    0xF3EF, 0x8005, // mrs r0, ipsr
    0xF857, 0x1020, // ldr.w r1, [r7, r0, lsl #2]
    0x3101, // adds r1, #1
    0xF847, 0x1020, // str.w r1, [r7, r0, lsl #2]
];

fn interrupted_program() -> Pair {
    let mut pair = Pair::m4(&MASKING);
    pair.code(CODE + 26, &FUNCTION);
    pair.code(HANDLER, &COUNTING);
    pair.code(HANDLER + 14, &[0x4770]);
    pair.both(|cpu| {
        cpu.regs[2] = 0x80;
        cpu.regs[6] = DATA;
        cpu.regs[7] = DATA + 0x100;
    });
    pair
}

/// SysTick, PendSV and external interrupts are taken at the same instructions
/// as in single steps.
#[test]
fn interrupts_are_taken_at_the_same_instruction() {
    let mut random = Random::new(0x7E57);
    let mut ticks = 0;
    let mut others = 0;
    for round in 0..60 {
        let mut pair = interrupted_program();
        let reload = 1 + random.below(60);
        let priorities = [random.next(), random.next(), random.next()];
        let interrupts = round % 3 != 0;
        pair.both(|cpu| {
            let timer = cpu.systick_mut();
            timer.write_rvr(reload);
            timer.write_cvr(0);
            timer.write_csr(
                csr::ENABLE | csr::CLKSOURCE | if interrupts { csr::TICKINT } else { 0 },
            );
            let nvic = cpu.nvic_mut();
            nvic.set_system_priority(number::SYS_TICK, priorities[0] as u8);
            nvic.set_system_priority(number::PEND_SV, priorities[1] as u8);
            for irq in 0..4 {
                nvic.enable(irq);
                nvic.set_priority(irq, (priorities[2] >> (8 * irq)) as u8);
            }
        });
        for _ in 0..60 {
            let limit = u64::from(random.below(120) + 1);
            let result = run_both(&mut pair, limit);
            ticks += u32::from(result.contains("SysTick"));
            others += u32::from(result.contains("Irq") || result.contains("PendSv"));
            match random.below(8) {
                0 => {
                    let irq = random.below(4) as u16;
                    pair.both(|cpu| cpu.inject_exception(ArmException::Irq(irq)).unwrap());
                }
                1 => pair.both(|cpu| cpu.inject_exception(ArmException::PendSv).unwrap()),
                _ => {}
            }
        }
    }
    println!("{ticks} SysTick exceptions, {others} others");
    assert!(ticks > 100 && others > 100);
}

/// Every clock source of the timer, with clocks slower and faster than the
/// processor, short periods and changes by the host between two runs.
#[test]
fn timer_settings_agree() {
    let mut random = Random::new(0x71C7);
    let mut taken = 0;
    for round in 0..120 {
        let mut pair = interrupted_program();
        let external = [0, 50, 100, 250, 700][random.below(5) as usize];
        pair.both(|cpu| *cpu.systick_mut() = SysTick::new(100, external, 0));
        for _ in 0..40 {
            let reload = [0, 1, 2, 3, 7, 40, 500][random.below(7) as usize];
            // Mostly enabled.
            let control = random.below(8) | u32::from(random.below(4) != 0);
            let change = random.below(6);
            pair.both(|cpu| {
                let timer = cpu.systick_mut();
                match change {
                    0 => timer.write_rvr(reload),
                    1 => timer.write_csr(control),
                    2 => timer.write_cvr(0),
                    _ => {}
                }
            });
            let flags = [&mut pair.native, &mut pair.interpreted]
                .map(|cpu| (change == 3).then(|| cpu.systick_mut().read_csr()));
            assert_eq!(flags[0], flags[1], "CSR (native left) in round {round}");
            let limit = u64::from(random.below(90) + 1);
            let result = run_both(&mut pair, limit);
            taken += u32::from(result.contains("SysTick"));
        }
    }
    println!("{taken} SysTick exceptions");
    assert!(taken > 200);
}

/// Breakpoints stop the CPU in front of their instruction, also in a loop
/// that was compiled before they were set.
#[test]
fn breakpoints_stop_native_code() {
    let mut pair = Pair::m4(&[0x3001, 0x3101, 0xE7FC]);
    assert!(run_both(&mut pair, 1000).contains("MaxInstructions"));
    assert!(stats(&pair.native).native > 900);
    pair.both(|cpu| cpu.set_breakpoint((CODE + 2).into()).unwrap());
    let result = run_both(&mut pair, 1000);
    assert!(result.contains("Breakpoint"), "{result}");
    assert_eq!(pair.native.pc, CODE + 2);
    pair.both(|cpu| cpu.clear_breakpoint((CODE + 2).into()).unwrap());
    assert!(run_both(&mut pair, 1000).contains("MaxInstructions"));
}

/// Faults that the CPU takes itself and faults that it reports.
#[test]
fn faults_are_taken_or_reported() {
    // sdiv r0, r1, r2; ldrd r0, r1, [r3]; ldr r0, [r4]
    let programs: [&[u16]; 3] = [
        &[0x3501, 0xFB91, 0xF0F2, 0x3501, BKPT],
        &[0x3501, 0xE9D3, 0x0100, 0x3501, BKPT],
        &[0x3501, 0x6820, 0x3501, BKPT],
    ];
    for (program, reported) in programs.into_iter().zip([false, false, true]) {
        let mut pair = Pair::m4(program);
        pair.both(|cpu| {
            set_traps(cpu, false, true);
            cpu.regs[3] = DATA + 2;
            cpu.regs[4] = MEMORY_SIZE as u32;
        });
        let result = run_both(&mut pair, 100);
        assert_eq!(result.starts_with("Err"), reported, "{result}");
        run_both(&mut pair, 1);
    }
}

/// `RAX_JIT_VERIFY` compares every region and leaves the same state.
#[test]
fn verified_runs_agree() {
    let mut pair = interrupted_program();
    pair.native.jit.as_mut().unwrap().verify = true;
    pair.both(|cpu| {
        let timer = cpu.systick_mut();
        timer.write_rvr(97);
        timer.write_csr(csr::ENABLE | csr::CLKSOURCE | csr::TICKINT);
    });
    for _ in 0..40 {
        run_both(&mut pair, 100);
    }
    assert!(stats(&pair.native).native > 0);
}

/// A register list that reaches compiled code or the end of the RAM is left to
/// the interpreter after some of its stores.
#[test]
fn unfinished_lists_execute_again() {
    // str r7, [r6]; stmia r1!, {r0, r2-r5}
    let program = [0x6037, 0xC13D, BKPT];
    for (base, reported) in [(CODE - 16, false), (MEMORY_SIZE as u32 - 12, true)] {
        for verify in [false, true] {
            let mut pair = Pair::m4(&program);
            pair.native.jit.as_mut().unwrap().verify = verify;
            pair.set(1, base);
            // The list replaces the word that the first store writes.
            pair.set(6, base);
            for register in [0, 2, 3, 4, 5, 7] {
                pair.set(register, 0x1001_0101 * u32::from(register + 1));
            }
            let result = run_both(&mut pair, 10);
            assert_eq!(result.starts_with("Err"), reported, "{result}");
            assert!(stats(&pair.native).native > 0);
        }
    }
}

/// The compiled code of a processor is limited.
#[test]
fn compiled_code_is_dropped() {
    let mut pair = Pair::m4(&[0x3001, 0xE7FD]);
    pair.run(100);
    let mut code = std::mem::take(&mut pair.native.code);
    pair.native.jit.as_mut().unwrap().clear(&mut code);
    pair.native.code = code;
    pair.run(100);
    assert_eq!(stats(&pair.native).compiled, 2);
}
