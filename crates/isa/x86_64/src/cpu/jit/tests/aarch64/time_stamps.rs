//! RDTSC and RDTSCP, which the runtime completes without the interpreter.

use std::sync::Arc;

use rax_core::timing::{ClockMode, TimingContext};
use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::{HLT, Pair, execute};

const CODE: u64 = 0x10_0000;
const CR4_TSD: u64 = 1 << 2;
const TSC_AUX: u32 = 0x8765_4321;
const ADJUSTMENT: u64 = 0xFFFF_FFFF_0000_0000;

/// NOP three times; RDTSC; MOV ESI, EAX; MOV EDI, EDX; RDTSCP.
const PROGRAM: [u8; 12] = [
    0x90, 0x90, 0x90, 0x0F, 0x31, 0x89, 0xC6, 0x89, 0xD7, 0x0F, 0x01, 0xF9,
];
/// Instructions in front of each time stamp.
const EARLIER: [u64; 2] = [3, 6];

/// Run [`PROGRAM`] in native code. Returns the two time stamps.
fn run(machine: &mut Machine) -> [u64; 2] {
    let cpu = &mut machine.cpu;
    cpu.jit_host.verify = false;
    (cpu.jit_host.time_stamps, cpu.jit_host.interpreter_calls) = (0, 0);
    (cpu.tsc_adjust, cpu.tsc_aux) = (ADJUSTMENT, TSC_AUX);
    (cpu.regs.rax, cpu.regs.rdx) = (u64::MAX, u64::MAX);
    cpu.regs.rip = CODE;
    let stop = execute(machine, 100, true);
    assert_eq!((stop.reason.as_str(), stop.retired), ("end", 7));

    let cpu = &machine.cpu;
    let calls = (cpu.jit_host.time_stamps, cpu.jit_host.interpreter_calls);
    assert_eq!(calls, (2, 0));
    let regs = &cpu.regs;
    assert_eq!(regs.rcx, u64::from(TSC_AUX));
    assert_eq!((regs.rax >> 32, regs.rdx >> 32), (0, 0));
    [regs.rdi << 32 | regs.rsi, regs.rdx << 32 | regs.rax]
}

fn machine(mode: Mode) -> Machine {
    let machine = Machine::new(mode);
    let code = [&PROGRAM[..], &[HLT]].concat();
    machine
        .memory
        .write_slice(&code, GuestAddress(CODE))
        .unwrap();
    machine
}

#[test]
fn time_stamps_follow_the_wall_clock() {
    for mode in [Mode::Long, Mode::Protected32] {
        let mut machine = machine(mode);
        for _ in 0..3 {
            let before = machine.cpu.tsc().wrapping_sub(machine.cpu.tsc_adjust);
            let stamps = run(&mut machine).map(|stamp| stamp.wrapping_sub(ADJUSTMENT));
            let after = machine.cpu.tsc().wrapping_sub(ADJUSTMENT);
            assert!(
                before <= stamps[0] && stamps[0] <= stamps[1] && stamps[1] <= after,
                "{before} {stamps:?} {after}"
            );
        }
    }
}

/// A clock that counts instructions includes those of the running region.
#[test]
fn time_stamps_count_the_instructions_in_front_of_them() {
    const EARLIER_UNITS: u64 = 1000;
    for mode in [Mode::Long, Mode::Protected32] {
        let mut machine = machine(mode);
        for _ in 0..3 {
            let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
            clock.advance_retired(EARLIER_UNITS).unwrap();
            let _binding = clock.enter();
            let expected = EARLIER.map(|count| ADJUSTMENT.wrapping_add(EARLIER_UNITS + count));
            assert_eq!(run(&mut machine), expected, "{}", mode.name());
        }
    }
}

/// CR4.TSD takes the right from programs.
#[test]
fn time_stamps_need_the_right_to_read_them() {
    for instruction in [&[0x0F, 0x31][..], &[0x0F, 0x01, 0xF9]] {
        let mut pair = Pair::new(Mode::Long);
        // INC ECX in front of the instruction, HLT behind it.
        pair.load(CODE, &[&[0xFF, 0xC1], instruction].concat());
        pair.both(|machine| {
            let sregs = &mut machine.cpu.sregs;
            sregs.cr4 |= CR4_TSD;
            sregs.cs.selector |= 3;
            sregs.ss.selector |= 3;
        });
        let stop = pair.assert_agrees(100, "time stamp of a program");
        assert_ne!(stop.reason, "end");
        assert_eq!((stop.retired, pair.native.cpu.jit_host.time_stamps), (1, 0));
    }
}
