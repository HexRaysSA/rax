//! SVC and exception returns that follow native code without the interpreter.

use super::super::emit::SP;
use super::*;

/// The address that exception frames return to.
const TARGET: u32 = CODE + 0x100;
/// Offsets of CFSR and HFSR in the system control block.
const STATUS_REGISTERS: [u32; 2] = [0x28, 0x2C];

/// An instruction that loads the PC from the stack, and the words it loads.
fn pop(random: &mut Random) -> (Vec<u16>, u32) {
    if random.below(2) == 0 {
        // pop {<list>, pc}
        let list = random.below(0x100);
        return (vec![0xBD00 | list as u16], list.count_ones() + 1);
    }
    // ldmia.w sp!, {<list>, pc}
    let list = random.next() & 0x1FFF | 1 << random.below(13);
    (wide(0xE8BD_8000 | list).to_vec(), list.count_ones() + 1)
}

/// Mostly an EXC_RETURN value that is legal in some state.
fn return_value(random: &mut Random) -> u32 {
    match random.below(8) {
        0 => random.value(),
        1 => 0xF000_0000 | random.next() >> 4,
        2 => 0xFFFF_FFF0 | random.below(16),
        _ => [0xFFFF_FFF1, 0xFFFF_FFF9, 0xFFFF_FFFD][random.below(3) as usize],
    }
}

/// An exception frame whose xPSR contradicts the return in some cases.
fn frame(random: &mut Random) -> [u32; 8] {
    let mut words = [0; 8].map(|_: u32| random.value());
    words[6] = TARGET;
    let exception = [0, 0, number::SYS_TICK, number::PEND_SV][random.below(4) as usize];
    let mut xpsr = random.next() & 0xF80F_0200 | u32::from(exception);
    if random.below(16) != 0 {
        xpsr |= XPSR_T;
    }
    if random.below(4) == 0 {
        // Some ITSTATE.
        xpsr |= random.next() & 0x0600_FC00;
    }
    words[7] = xpsr;
    words
}

/// A stack pointer in RAM, near its end, or near the compiled code.
fn stack(random: &mut Random, usual: u32) -> u32 {
    let offset = random.below(32) * 4;
    match random.below(8) {
        0 => MEMORY_SIZE as u32 - offset,
        1 => CODE + 0x80 - offset,
        2 => DATA + 0x1000 - offset,
        _ => usual + offset,
    }
}

/// Runs `cases` programs. Each is an instruction of `instruction`, which gets
/// the number of the words that it loads from the stack, in a random state.
/// Returns how many instructions needed no interpreter.
fn compare_calls(
    seed: u64,
    cases: u32,
    mut instruction: impl FnMut(&mut Random, &mut Pair) -> (Vec<u16>, u32),
) -> u64 {
    let mut random = Random::new(seed);
    let mut pair = Pair::m4(&[]);
    for case in 0..cases {
        pair.prepare(&mut random, &[]);
        let sp_main = stack(&mut random, STACK);
        let sp_process = stack(&mut random, PROCESS_STACK);
        let nested = random.below(3) == 0;
        let faultmask = random.below(8) == 0;
        let escalates = random.below(8) == 0;
        pair.both(|cpu| {
            cpu.takes_calls = true;
            (cpu.sp_main, cpu.sp_process) = (sp_main, sp_process);
            cpu.faultmask = faultmask;
            if nested && !cpu.thread_mode {
                cpu.active[0] |= 1 << number::PEND_SV;
            }
            if escalates {
                cpu.active[0] |= 1 << number::HARD_FAULT;
            }
        });

        let (halves, words) = instruction(&mut random, &mut pair);
        let mut code = vec![NOP];
        // Some instructions are the last or the only one of an IT block.
        let condition = random.below(15) as u16;
        match random.below(4) {
            0 => code.push(0xBF08 | condition << 4),
            1 => code.extend([0xBF04 | condition << 4 | (condition & 1) << 3, NOP]),
            _ => {}
        }
        code.extend(halves);
        code.extend([NOP, BKPT]);
        let exc_return = return_value(&mut random);
        for sp in [sp_main, sp_process] {
            let mut loaded: Vec<u32> = (0..words).map(|_| random.value()).collect();
            if let Some(last) = loaded.last_mut() {
                *last = exc_return;
            }
            loaded.extend(frame(&mut random));
            for (address, word) in (sp..).step_by(4).zip(loaded) {
                pair.both(|cpu| {
                    // The stack can end behind the RAM.
                    let _ = cpu.memory_mut().write(address.into(), &word.to_le_bytes());
                });
            }
        }
        pair.code(CODE, &code);
        pair.code(TARGET, &[0x3001, NOP, BKPT]);
        pair.enter(CODE, 0);
        let limit = 1 + u64::from(random.below(8));
        let context = || format!("case {case}, code {code:x?}, EXC_RETURN {exc_return:#x}");
        pair.run_described(limit, context);
        let [native, interpreted] = [&pair.native, &pair.interpreted]
            .map(|cpu| STATUS_REGISTERS.map(|offset| cpu.scb().read(offset, 0, None)));
        assert_eq!(native, interpreted, "CFSR and HFSR, {}", context());
    }
    stats(&pair.native).calls
}

#[test]
fn supervisor_calls_match_the_interpreter() {
    let calls = compare_calls(0xCA11_0001, 3000, |random, _| {
        (vec![0xDF00 | random.below(0x100) as u16], 0)
    });
    assert!(calls > 1000, "{calls} calls");
}

#[test]
fn returns_by_register_match_the_interpreter() {
    let calls = compare_calls(0xCA11_0002, 6000, |random, pair| {
        let register = random.below(15) as u8;
        let value = return_value(random);
        if register != SP {
            pair.set(register, value);
        }
        (vec![0x4700 | u16::from(register) << 3], 0)
    });
    assert!(calls > 200, "{calls} returns");
}

#[test]
fn returns_by_pop_match_the_interpreter() {
    let calls = compare_calls(0xCA11_0003, 6000, |random, _| pop(random));
    assert!(calls > 200, "{calls} returns");
}

/// A store that replaces the next instruction with another one is not missed.
#[test]
fn a_replaced_call_is_not_executed() {
    // strh r2, [r1]; svc #0; bkpt
    let code = [0x800A, 0xDF00, BKPT];
    let mut pair = Pair::m4(&code);
    pair.both(|cpu| cpu.takes_calls = true);
    pair.set(1, CODE + 2);
    // adds r0, #1
    pair.set(2, 0x3001);
    pair.set(0, 5);
    pair.enter(CODE, 0);
    pair.run(2);
    assert_eq!((pair.native.regs[0], pair.native.pc), (6, CODE + 4));
}

/// Only an embedder that takes the exceptions of SVC itself gets them.
#[test]
fn an_embedder_can_take_the_calls() {
    let mut pair = Pair::m4(&[NOP, 0xDF07, BKPT]);
    pair.enter(CODE, 0);
    let progress = pair.run(5);
    let stop = progress.stop.expect("the SVC stops the run");
    assert_eq!((progress.steps, stop.pc), (2, CODE + 2));
    assert_eq!(stats(&pair.native).calls, 0);
}
