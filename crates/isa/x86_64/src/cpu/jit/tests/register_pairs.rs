//! `PUSH2` and `POP2` in native code against the interpreter. The first run of
//! each region puts the page of the stack into the inline TLB, and the runs
//! behind it transfer the registers in place.

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::*;
use crate::flags;
use vm_memory::{Bytes, GuestAddress};

const RSP: u8 = 4;
/// Offset of the stack pointer in the data of the machine.
const STACK: u64 = 0x200;

#[derive(Clone, Copy, Debug)]
enum Pair {
    Push,
    Pop,
}

/// The instruction on the registers `v` and `b` of the EVEX prefix. `balanced`
/// sets the hint that the values return to the same registers.
fn instruction(pair: Pair, v: u8, b: u8, balanced: bool) -> [u8; 6] {
    let inverted = |register: u8, bit: u8, position: u8| (!register >> bit & 1) << position;
    let (opcode, group) = match pair {
        Pair::Push => (0xFF, 6),
        Pair::Pop => (0x8F, 0),
    };
    [
        0x62,
        0xD0 | inverted(b, 3, 5) | (b >> 4) << 3 | 4,
        u8::from(balanced) << 7 | (!v & 0xF) << 3 | 4,
        0x10 | inverted(v, 4, 3),
        opcode,
        0xC0 | group << 3 | (b & 7),
    ]
}

/// Registers, flags and the memory around the stack pointer.
fn state(machine: &mut Machine) -> String {
    machine.cpu.materialize_flags();
    let start = Mode::Long.data() + STACK - 0x20;
    let memory: [u64; 8] = machine.memory.read_obj(GuestAddress(start)).unwrap();
    format!("{:x?} {memory:x?}", machine.cpu.regs)
}

fn fill_stack(machine: &Machine) {
    let start = Mode::Long.data() + STACK - 0x20;
    let words: [u64; 8] =
        std::array::from_fn(|word| 0x0101_0101_0101_0101u64.wrapping_mul(word as u64 + 0xA1));
    machine
        .memory
        .write_obj(words, GuestAddress(start))
        .unwrap();
}

#[test]
fn every_pair_of_registers_matches_the_interpreter() {
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let registers = || (0..32u8).filter(|&register| register != RSP);
    let mut cases = 0;
    for pair in [Pair::Push, Pair::Pop] {
        for (v, b) in registers().flat_map(|v| registers().map(move |b| (v, b))) {
            if matches!(pair, Pair::Pop) && v == b {
                continue;
            }
            let mut code = instruction(pair, v, b, v & 1 != 0).to_vec();
            code.push(0xF4);
            let what = format!("{pair:?} {v} {b}");
            let pc = native.load(&code);
            assert_eq!(direct.load(&code), pc);
            let region = native.cpu.jit_compile_region().unwrap().unwrap();
            let class = region.profile.class_at(pc);
            assert_eq!(class, Some(InsnClass::Native), "{what}");
            for (run, status) in [0x8D5, 0, flags::bits::DF | 0x41].into_iter().enumerate() {
                for machine in [&mut native, &mut direct] {
                    fill_stack(machine);
                    machine.reset_cpu();
                    machine.cpu.set_apx_enabled(true);
                    machine.cpu.regs.rip = pc;
                    machine.cpu.regs.rflags = 0x2 | status;
                    for register in registers() {
                        let value = 0x0123_4567_89AB_CDEFu64.rotate_left(u32::from(register));
                        machine.cpu.set_reg(register, value, 8);
                    }
                    machine.cpu.regs.rsp = Mode::Long.data() + STACK;
                }
                native.cpu.jit_run_region(&region);
                assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                assert_eq!(direct.cpu.regs.rip, pc + 6, "{what}");
                assert_eq!(state(&mut native), state(&mut direct), "{what}, run {run}");
                cases += 1;
            }
        }
    }
    assert_eq!(cases, (31 * 31 + 31 * 30) * 3);
}

/// The page of the stack is in the inline TLB in each of these runs.
#[test]
fn a_warm_stack_still_needs_apx_and_its_alignment() {
    for pair in [Pair::Push, Pair::Pop] {
        let mut code = instruction(pair, 17, 3, false).to_vec();
        code.push(0xF4);
        let mut machine = Machine::new(Mode::Long);
        let pc = machine.load(&code);
        let region = machine.cpu.jit_compile_region().unwrap().unwrap();
        for (apx, offset, performed) in [
            (true, 0, true),
            (false, 0, false),
            (true, 8, false),
            (true, 1, false),
            (true, 16, true),
        ] {
            if !apx && cfg!(target_arch = "aarch64") {
                // The key of a region has the extensions there.
                continue;
            }
            fill_stack(&machine);
            machine.reset_cpu();
            machine.cpu.set_apx_enabled(apx);
            machine.cpu.regs.rip = pc;
            machine.cpu.regs.rsp = Mode::Long.data() + STACK + offset;
            let before = state(&mut machine);
            machine.cpu.jit_run_region(&region);
            let what = format!("{pair:?}, APX {apx}, RSP + {offset}");
            if performed {
                assert_eq!(machine.cpu.regs.rip, pc + 6, "{what}");
            } else {
                assert_eq!(state(&mut machine), before, "{what}");
            }
        }
    }
}

/// PUSH2 at the first bytes of a page writes to the page below it.
#[test]
fn a_pair_at_a_page_border_uses_one_page() {
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let border = (Mode::Long.data() + 0x1000) & !0xFFF;
    for (pair, first) in [(Pair::Push, border), (Pair::Pop, border - 16)] {
        // Two instructions, one on each side of the border.
        let mut code = instruction(pair, 1, 19, true).to_vec();
        code.extend(instruction(pair, 1, 19, true));
        code.push(0xF4);
        let pc = native.load(&code);
        assert_eq!(direct.load(&code), pc);
        let region = native.cpu.jit_compile_region().unwrap().unwrap();
        for run in 0..3 {
            let start = if matches!(pair, Pair::Push) {
                first + 16
            } else {
                first
            };
            for machine in [&mut native, &mut direct] {
                let words: [u64; 8] = std::array::from_fn(|word| 0x1111 * (word as u64 + 1));
                machine
                    .memory
                    .write_obj(words, GuestAddress(border - 32))
                    .unwrap();
                machine.reset_cpu();
                machine.cpu.set_apx_enabled(true);
                machine.cpu.regs.rip = pc;
                machine.cpu.regs.rsp = start;
            }
            native.cpu.jit_run_region(&region);
            for _ in 0..2 {
                assert!(matches!(direct.cpu.step(), Ok(None)));
            }
            let [found, expected] = [&mut native, &mut direct].map(|machine| {
                machine.cpu.materialize_flags();
                let memory: [u64; 8] = machine.memory.read_obj(GuestAddress(border - 32)).unwrap();
                format!("{:x?} {memory:x?}", machine.cpu.regs)
            });
            assert_eq!(found, expected, "{pair:?}, run {run}");
        }
    }
}
