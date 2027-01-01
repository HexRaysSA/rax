//! Branches, conditional blocks, exceptions and stack selection.

use rax_model_arm::common::cpu::CpuExit;

use super::*;
use crate::cortex_m::execute::Fault;

const BX_LR: u16 = 0x4770;
/// Leaves the program, for a place that must not be reached.
const UDF: u16 = 0xDE00;

pub(super) fn bl(from: u32, to: u32) -> [u16; 2] {
    let offset = to.wrapping_sub(from + 4);
    let sign = offset >> 24 & 1;
    let j1 = (!(offset >> 23) ^ sign) & 1;
    let j2 = (!(offset >> 22) ^ sign) & 1;
    [
        (0xF000 | sign << 10 | (offset >> 12 & 0x3FF)) as u16,
        (0xD000 | j1 << 13 | j2 << 11 | (offset >> 1 & 0x7FF)) as u16,
    ]
}

#[test]
fn a_loop_stays_in_one_region() {
    let mut pair = Pair::m4(&[
        0x2000, // movs r0, #0
        0x2164, // movs r1, #100
        0x1840, // loop: adds r0, r0, r1
        0x3901, // subs r1, #1
        0xD1FC, // bne loop
        BKPT,
    ]);
    let progress = pair.run(1000);
    assert_eq!(pair.native.regs[0], 5050);
    assert_eq!(progress.steps, 303);
    assert_eq!(
        stats(&pair.native),
        Stats {
            compiled: 1,
            native: 302,
            entries: 1,
            // The BKPT.
            performed: 1,
            ..Stats::default()
        }
    );
}

/// Every condition and shape of an IT block with every value of the flags.
/// The third instruction changes the flags for the fourth.
#[test]
fn it_blocks_select_instructions() {
    for firstcond in 0..15u16 {
        for mask in 1..16u16 {
            if firstcond == 14 && !mask.is_power_of_two() {
                continue;
            }
            let mut pair = Pair::m4(&[
                0xBF00 | firstcond << 4 | mask,
                0x3001, // add r0, #1
                0x3102, // add r1, #2
                0x2A05, // cmp r2, #5
                0x3304, // add r3, #4
                0x3408, // adds r4, #8, or add
                BKPT,
            ]);
            for flags in 0..16u32 {
                pair.both(|cpu| {
                    cpu.set_pc(CODE.into());
                    cpu.xpsr = XPSR_T | flags << 28;
                    cpu.regs[2] = flags;
                });
                let progress = pair.run_described(100, || format!("{firstcond} {mask} {flags}"));
                assert_eq!(progress.steps, 7);
            }
            assert_eq!(stats(&pair.native).compiled, 1);
        }
    }
}

/// No region has an ITSTATE that no IT instruction sets, which an exception
/// frame can contain, or a stack pointer that is not a multiple of 4. The
/// interpreter executes only the instructions in such a state.
#[test]
fn native_code_goes_on_behind_a_state_of_no_region() {
    for it in [0x10, 0x60, 0xD0, 0xF0] {
        let mut pair = Pair::m4(&[
            0x3001, // adds r0, #1
            0x3102, // adds r1, #2
            0x3203, // adds r2, #3
            BKPT,
        ]);
        pair.enter(CODE, it);
        let progress = pair.run(100);
        let counts = stats(&pair.native);
        assert_eq!(progress.steps, 4, "{it:#x}");
        assert_eq!((counts.native, counts.cold), (2, 0), "{it:#x}: {counts:?}");
    }

    let mut pair = Pair::m4(&[
        0x3001, // adds r0, #1
        0x469D, // mov sp, r3
        0x3102, // adds r1, #2
        0x3203, // adds r2, #3
        BKPT,
    ]);
    pair.set(3, STACK);
    pair.both(|cpu| cpu.sp_main = STACK + 2);
    let progress = pair.run(100);
    let counts = stats(&pair.native);
    assert_eq!(progress.steps, 5);
    assert_eq!((counts.native, counts.cold), (2, 0), "{counts:?}");
}

#[test]
fn a_branch_ends_an_it_block() {
    let mut pair = Pair::m4(&[
        0x2000, // movs r0, #0
        0x2805, // loop: cmp r0, #5
        0xBF1C, // itt ne
        0x3001, // addne r0, #1
        0xE7FB, // bne loop
        0x2107, // movs r1, #7
        BKPT,
    ]);
    pair.run(1000);
    assert_eq!(pair.native.regs[..2], [5, 7]);
    assert_eq!(stats(&pair.native).compiled, 1);
}

/// `fib(n)` with a stack frame for every call.
#[test]
fn recursive_calls_return() {
    let fib = CODE + 8;
    let start = bl(CODE + 2, fib);
    let first = bl(fib + 10, fib);
    let second = bl(fib + 18, fib);
    let program = [
        0x200C, // movs r0, #12
        start[0], start[1], //
        BKPT,     //
        0x2802,   // fib: cmp r0, #2
        0xDB0A,   // blt done
        0xB530,   // push {r4, r5, lr}
        0x4604,   // mov r4, r0
        0x3801,   // subs r0, #1
        first[0], first[1], //
        0x4605,   // mov r5, r0
        0x1EA0,   // subs r0, r4, #2
        second[0], second[1], //
        0x1940,    // adds r0, r0, r5
        0xBD30,    // pop {r4, r5, pc}
        BX_LR,     // done: bx lr
    ];
    let mut pair = Pair::m4(&program);
    let progress = pair.run(1_000_000);
    assert_eq!(pair.native.regs[0], 144);
    assert_eq!(pair.native.pc, CODE + 6);
    assert_eq!(
        stats(&pair.native),
        Stats {
            compiled: 1,
            native: progress.steps - 1,
            entries: 1,
            // The BKPT.
            performed: 1,
            ..Stats::default()
        }
    );

    // A budget can end a run at any of the returns.
    let mut pair = Pair::m4(&program);
    let mut random = Random::new(0x5EED_0F_CA11);
    while pair.run(1 + u64::from(random.below(200))).stop.is_none() {}
    assert_eq!(pair.native.regs[0], 144);
}

/// A function returns to more callers than its return instruction is compared
/// with, to an address it computes, and to an address without the Thumb bit.
#[test]
fn functions_return_to_all_callers() {
    const CALLS: u32 = 8;
    let function = CODE + 0x100;
    let mut program = vec![0x2000]; // movs r0, #0
    for call in 0..CALLS {
        program.extend(bl(CODE + 2 + 6 * call, function));
        program.push(0x0040); // lsls r0, r0, #1
    }
    program.push(BKPT);
    let mut pair = Pair::m4(&program);
    // add r0, #3; cmp r0, r2; it eq; moveq lr, r3; bx lr
    pair.code(function, &[0x3003, 0x4290, 0xBF08, 0x469E, BX_LR]);
    let progress = pair.run(1000);
    assert_eq!(progress.steps, 1 + u64::from(CALLS) * 7 + 1);
    assert_eq!(pair.native.regs[0], 1530);

    // The second call returns after the fourth one, whose return address is
    // compared, or behind the program.
    let other_returns = [
        (CODE + 2 + 6 * 3 + 4) | 1,
        (CODE + 2 + 6 * CALLS) | 1,
        CODE + 2 + 6 * 3 + 4,
    ];
    for target in other_returns {
        pair.both(|cpu| cpu.set_pc(CODE.into()));
        pair.set(2, 9);
        pair.set(3, target);
        let stop = pair.run(1000).stop.unwrap();
        if target & 1 == 0 {
            assert_eq!(stop.result, Err(Fault::InvalidState));
        }
        pair.both(|cpu| cpu.xpsr |= XPSR_T);
    }
}

#[test]
fn table_branches_and_computed_jumps() {
    let table = [
        0xE8DF, 0xF000, // tbb [pc, r0]
        0x0401, // offsets of cases 0 and 1
        0x2101, // case 0: movs r1, #1
        BKPT, UDF,    //
        0x2102, // case 1: movs r1, #2
        BKPT, UDF,
    ];
    for index in 0..2 {
        let mut pair = Pair::m4(&table);
        pair.set(0, index);
        pair.run(10);
        assert_eq!(pair.native.regs[1], index + 1);
    }

    let halfwords = [
        0xE8DF, 0xF010, // tbh [pc, r0, lsl #1]
        0x0002, 0x0004, //
        0x2101, BKPT, //
        0x2102, BKPT,
    ];
    for index in 0..2 {
        let mut pair = Pair::m4(&halfwords);
        pair.set(0, index);
        pair.run(10);
        assert_eq!(pair.native.regs[1], index + 1);
    }

    // mov pc, r3 ignores bit 0; bx r3 selects the instruction set with it.
    for (branch, target) in [
        (0x469F, 0),
        (0x469F, 1),
        (0x4718, 1),
        (0x4718, 0),
        (0x4798, 1),
    ] {
        let mut pair = Pair::m4(&[0x3001, branch, UDF, UDF, 0x3002, BKPT]);
        pair.set(3, CODE + 8 + target);
        let progress = pair.run(10);
        let stop = progress.stop.unwrap();
        if branch == 0x4718 && target == 0 {
            assert_eq!(stop.result, Err(Fault::InvalidState));
        } else {
            assert_eq!(stop.pc, CODE + 10);
        }
    }
}

/// Runs the handler of `exception` in both processors, which return through
/// each way to load EXC_RETURN into the PC.
#[test]
fn exceptions_return_to_the_interrupted_code() {
    let returns: [&[u16]; 5] = [
        &[BX_LR],
        // push {r4, lr}; pop {r4, pc}
        &[0xB510, 0xBD10],
        // push.w {r4-r8, lr}; pop.w {r4-r8, pc}
        &[0xE92D, 0x41F0, 0xE8BD, 0x81F0],
        // str lr, [sp, #-4]!; ldr pc, [sp], #4
        &[0xF84D, 0xED04, 0xF85D, 0xFB04],
        // mov r2, lr; bx r2
        &[0x4672, 0x4710],
    ];
    for (index, leave) in returns.into_iter().enumerate() {
        for process_stack in [false, true] {
            let mut pair = Pair::m4(&[
                0x3001, // adds r0, #1
                0xDF07, // svc #7
                0x3002, // adds r0, #2
                BKPT,
            ]);
            // adds r1, #8; it eq; addeq r3, #1
            let mut handler = vec![0x3108, 0xBF08, 0x3301];
            handler.extend(leave);
            pair.code(HANDLER, &handler);
            pair.both(|cpu| {
                cpu.control = if process_stack { 2 } else { 0 };
                cpu.lr = 0x1234_5678;
            });
            let progress = pair.run(100);
            assert_eq!(progress.stop.unwrap().result, Ok(CpuExit::Svc(7)));
            pair.both(|cpu| {
                cpu.take_synchronous(number::SV_CALL, CODE + 4).unwrap();
            });
            assert!(!pair.native.thread_mode);
            let progress = pair.run_described(100, || format!("return {index}"));
            assert_eq!(progress.stop.unwrap().pc, CODE + 6);
            assert!(pair.native.thread_mode);
            assert_eq!(pair.native.regs[..2], [3, 0]);
        }
    }
}

#[test]
fn special_registers_are_read_and_written() {
    let mut random = Random::new(0x5BEC);
    for sysm in 0..=20u32 {
        for privileged in [false, true] {
            for mask in [0x800, 0x400, 0xC00] {
                let mrs = wide(0xF3EF_8000 | 4 << 8 | sysm);
                let msr = wide(0xF380_8000 | 1 << 16 | mask | sysm);
                let program = [
                    0x3001, msr[0], msr[1], mrs[0], mrs[1], 0x3002, 0x68AE, 0x3003, BKPT,
                ];
                let mut pair = Pair::new(CortexMVariant::CortexM4);
                for _ in 0..12 {
                    pair.prepare(&mut random, &program);
                    pair.both(|cpu| {
                        cpu.set_pc(CODE.into());
                        cpu.control = cpu.control & 2 | u8::from(!privileged);
                        // ldr r6, [r5, #8]
                        cpu.regs[5] = DATA;
                    });
                    if random.below(2) == 0 {
                        let stack = STACK + 16 * random.below(8);
                        pair.set(1, stack);
                    }
                    pair.run_described(20, || format!("SYSm {sysm} mask {mask:#x}"));
                }
            }
        }
    }
}

/// A BASEPRI_MAX write raises the priority or does nothing.
#[test]
fn basepri_max_only_raises_the_priority() {
    let mut pair = Pair::m4(&[0xF380, 0x8812, BKPT]); // msr basepri_max, r0
    let values = [0, 1, 0x3F, 0x40, 0x7F, 0x80, 0xFE, 0xFF];
    for old in values {
        for new in values {
            for high in [0, 0xFFFF_FF00] {
                pair.both(|cpu| {
                    cpu.set_pc(CODE.into());
                    cpu.basepri = old;
                    cpu.control = 0;
                });
                pair.set(0, high | u32::from(new));
                pair.run_described(10, || format!("{old:#x} {new:#x}"));
                let raises = new != 0 && (old == 0 || new < old);
                assert_eq!(pair.native.basepri, if raises { new } else { old });
            }
        }
    }
    assert_eq!(stats(&pair.native).compiled, 1);
}

/// CPS changes the masks only in privileged code.
#[test]
fn interrupt_masks_change() {
    for privileged in [false, true] {
        for cps in [0xB662, 0xB672, 0xB661, 0xB671, 0xB663, 0xB673] {
            for primask in [false, true] {
                let mut pair = Pair::m4(&[0x3001, cps, 0x3002, 0xB672, 0x3003, BKPT]);
                pair.both(|cpu| {
                    cpu.primask = primask;
                    cpu.control = u8::from(!privileged);
                });
                pair.run_described(20, || format!("{cps:#x} {privileged} {primask}"));
                assert_eq!(pair.native.regs[0], 6);
            }
        }
    }
}

/// FAULTMASK is set only in privileged code whose priority NMI and HardFault do
/// not raise already. Every other mask can change at any priority.
#[test]
fn the_fault_mask_follows_the_priority() {
    // msr faultmask, r3; msr primask, r3; cpsid f; cpsie f; cpsid if; cpsie if
    let writes: [&[u16]; 6] = [
        &[0xF383, 0x8813],
        &[0xF383, 0x8810],
        &[0xB671],
        &[0xB661],
        &[0xB673],
        &[0xB663],
    ];
    // mrs r2, faultmask; mrs r4, primask
    let read = [0xF3EF, 0x8213, 0xF3EF, 0x8410];
    let exceptions = [0, number::HARD_FAULT, number::NMI, number::SV_CALL];
    for first in writes {
        for second in writes {
            let mut code = first.to_vec();
            code.extend(read);
            code.extend(second);
            code.extend([0xF3EF, 0x8513, 0xF3EF, 0x8610, BKPT]);
            let mut pair = Pair::m4(&code);
            for state in 0..64 {
                let exception = exceptions[state & 3];
                pair.both(|cpu| {
                    cpu.thread_mode = exception == 0;
                    cpu.current_exception = exception;
                    cpu.active = [0; 8];
                    if exception != 0 {
                        cpu.active[0] = 1 << exception;
                    }
                    cpu.xpsr = XPSR_T | u32::from(exception);
                    cpu.control = (state >> 2 & 1) as u8;
                    cpu.faultmask = state & 8 != 0;
                    cpu.primask = state & 16 != 0;
                    cpu.regs[3] = 0xFFFF_FFFE | (state >> 5) as u32;
                });
                pair.enter(CODE, 0);
                pair.run_described(20, || format!("{first:x?} {second:x?} in {state}"));
            }
        }
    }
}

/// CONTROL writes in every mode, with and without a condition. What follows
/// uses the stack and the privilege that the write selected.
#[test]
fn control_writes_select_stack_and_privilege() {
    let after = [
        0xB4FF, // push {r0-r7}
        0xF383, 0x8810, // msr primask, r3
        0x3301, // adds r3, #1
        0xBCF8, // pop {r3-r7}
        0xF3EF, 0x8214, // mrs r2, control
        0xF380, 0x8814, // msr control, r0
        0xB402, // push {r1}
        BKPT,
    ];
    // msr control, r1, the same after `it ne`, and
    // itte ne; msrne control, r1; addne r6, #1; msreq control, r0
    let writes: [&[u16]; 3] = [
        &[0xF381, 0x8814],
        &[0xBF18, 0xF381, 0x8814],
        &[0xBF1A, 0xF381, 0x8814, 0x3601, 0xF380, 0x8814],
    ];
    for write in writes {
        let mut code = write.to_vec();
        code.extend(after);
        for verify in [false, true] {
            let mut pair = Pair::m4(&code);
            pair.native.jit.as_mut().unwrap().verify = verify;
            for state in 0..256u32 {
                let handler = state & 4 != 0;
                pair.both(|cpu| {
                    cpu.regs[0] = state >> 3 & 3;
                    cpu.regs[1] = 0xFFFF_FFFC | state >> 5 & 3;
                    cpu.regs[3] = state;
                    cpu.control = state as u8 & 3;
                    cpu.primask = false;
                    cpu.thread_mode = !handler;
                    cpu.current_exception = if handler { number::SV_CALL } else { 0 };
                    cpu.active = [u64::from(handler) << number::SV_CALL, 0, 0, 0, 0, 0, 0, 0];
                    cpu.xpsr = XPSR_T | (state >> 7) << 30 | u32::from(cpu.current_exception);
                    cpu.sp_main = STACK;
                    cpu.sp_process = PROCESS_STACK;
                });
                pair.enter(CODE, 0);
                let progress = pair.run_described(30, || format!("{write:x?} in {state:#x}"));
                assert!(progress.stop.is_some());
            }
            assert_eq!(stats(&pair.native).failed, 0);
        }
    }
}

/// A CONTROL write changes the stack pointer the following instructions use.
#[test]
fn control_selects_the_stack() {
    let mut pair = Pair::m4(&[
        0x2002, // movs r0, #2
        0xF380, 0x8814, // msr control, r0
        0xF3BF, 0x8F6F, // isb
        0xB403, // push {r0, r1}
        0x2003, // movs r0, #3
        0xF380, 0x8814, // msr control, r0
        0xF380, 0x8814, // ignored without privilege
        0xBC03, // pop {r0, r1}
        0xF3EF, 0x8214, // mrs r2, control
        BKPT,
    ]);
    pair.run(100);
    assert_eq!(pair.native.regs[2], 3);
    assert_eq!(pair.native.sp_process, PROCESS_STACK);
}

/// Instructions that use the event register or wait.
#[test]
fn events_and_waits() {
    for event in [false, true] {
        let mut pair = Pair::m4(&[
            0x3001, 0xBF20, // wfe
            0x3001, 0xBF40, // sev
            0x3001, 0xBF20, // wfe
            0x3001, 0xBF30, // wfi
            0x3001, BKPT,
        ]);
        pair.both(|cpu| cpu.event_register = event);
        for _ in 0..4 {
            let progress = pair.run(100);
            pair.both(|cpu| cpu.sleeping = false);
            if matches!(progress.stop.unwrap().result, Ok(CpuExit::Breakpoint(_))) {
                break;
            }
        }
        assert_eq!(pair.native.regs[0], 5);
    }
}

/// Code at the end of memory and at the end of the address space.
#[test]
fn execution_runs_out_of_memory() {
    let mut pair = Pair::m4(&[]);
    let end = MEMORY_SIZE as u32;
    pair.code(end - 6, &[0x3001, 0x3001, 0x3001]);
    pair.both(|cpu| cpu.set_pc((end - 6).into()));
    let stop = pair.run(100).stop.unwrap();
    assert_eq!(stop.pc, end);
    assert!(matches!(stop.result, Err(Fault::Bus { address, .. }) if address == end));

    // The second halfword of the last instruction is missing.
    pair.code(end - 6, &[0x3001, 0x3001, 0xF000]);
    pair.both(|cpu| cpu.set_pc((end - 6).into()));
    let stop = pair.run(100).stop.unwrap();
    assert_eq!(stop.pc, end - 2);
    assert!(matches!(stop.result, Err(Fault::Bus { address, .. }) if address == end));
}
