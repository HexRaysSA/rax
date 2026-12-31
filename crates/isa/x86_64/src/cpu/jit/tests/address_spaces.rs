//! Native code that alternates between two address spaces with changing tables.
//!
//! `memory::address_spaces` decides which translations return with an address
//! space. The regions, the tables through which native code finds them and its
//! inline translations have to follow that decision.

use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};
use super::mode_changes::{PROGRAM, assert_same, run_to_halt};

/// Tables of the address spaces, each with a root, one table of every other level
/// and the pages of the tables.
const TABLES: u64 = 0x2C_0000;
const SPACE: u64 = 0x1_0000;
/// The first 4 MiB are the same everywhere.
const SHARED_DIRECTORY: u64 = 0x3000;
/// A function and data that every address space has at the same place.
const FUNCTION: u64 = 0x4000_0000;
const DATA: u64 = 0x4000_1000;
/// Frames: two versions of the function and two pages of data.
const FRAMES: u64 = 0x2F_0000;
const PASSES: u64 = 4000;
const RIGHTS: u64 = 7;

fn write(machine: &Machine, address: u64, value: u64) {
    machine
        .memory
        .write_obj(value, GuestAddress(address))
        .unwrap();
}

/// Frame of `page` (0: function, 1: data) in version `version`.
fn frame(page: u64, version: u64) -> u64 {
    FRAMES + (page * 2 + version) * 0x1000
}

/// Address of the paging entry for `page` in address space `space`.
fn entry(space: u64, page: u64) -> u64 {
    TABLES + space * SPACE + 0x3000 + page * 8
}

/// An address space and its page that gets the other version at the end of each
/// pass whose number has none of the bits in the last value.
type Change = (u64, u64, u64);

/// A program that reads the data and calls the function in both address spaces in
/// each pass.
fn machine(changes: &[Change; 2]) -> Machine {
    let mut machine = Machine::new(Mode::Long);
    for space in 0..2 {
        let root = TABLES + space * SPACE;
        write(&machine, root, (root + 0x1000) | RIGHTS);
        write(&machine, root + 0x1000, SHARED_DIRECTORY | RIGHTS);
        write(&machine, root + 0x1008, (root + 0x2000) | RIGHTS);
        write(&machine, root + 0x2000, (root + 0x3000) | RIGHTS);
        for page in 0..2 {
            write(&machine, entry(space, page), frame(page, space) | RIGHTS);
        }
    }
    for version in 0..2 {
        // ADD R8, 1000h or 3000h; RET
        let code = [0x49, 0x81, 0xC0, 0, 0x10 + 0x20 * version as u8, 0, 0, 0xC3];
        let address = GuestAddress(frame(0, version));
        machine.memory.write_slice(&code, address).unwrap();
        write(&machine, frame(1, version), 0x11 << (version * 32));
    }

    // MOV RAX, [RSI]; ADD R8, R8; ADD R8, RAX; CALL R9; MOV [RSI+8], R8
    let body = [
        0x48, 0x8B, 0x06, 0x4D, 0x01, 0xC0, 0x49, 0x01, 0xC0, 0x41, 0xFF, 0xD1, 0x4C, 0x89, 0x46, 8,
    ];
    // MOV CR3, RBX
    let mut code = vec![0x0F, 0x22, 0xDB];
    code.extend_from_slice(&body);
    // MOV CR3, RCX
    code.extend_from_slice(&[0x0F, 0x22, 0xD9]);
    code.extend_from_slice(&body);
    // TEST DIL, bits; JNZ over the change; XOR [R10], R11 or XOR [R14], R13
    for (&(.., bits), change) in changes.iter().zip([[0x4D, 0x31, 0x1A], [0x4D, 0x31, 0x2E]]) {
        code.extend_from_slice(&[0x40, 0xF6, 0xC7, bits as u8, 0x75, 3]);
        code.extend_from_slice(&change);
    }
    // DEC EDI; JNZ to the start; HLT
    code.extend_from_slice(&[0xFF, 0xCF, 0x75]);
    code.push((code.len() as u8 + 1).wrapping_neg());
    code.push(0xF4);
    let address = GuestAddress(PROGRAM);
    machine.memory.write_slice(&code, address).unwrap();

    let [first, second] = changes.map(|(space, page, _)| {
        let difference = frame(page, 0) ^ frame(page, 1);
        (entry(space, page), difference)
    });
    let regs = &mut machine.cpu.regs;
    regs.rip = PROGRAM;
    (regs.rbx, regs.rcx) = (TABLES, TABLES + SPACE);
    (regs.rsi, regs.rdi, regs.r9) = (DATA, PASSES, FUNCTION);
    (regs.r8, regs.rax) = (0, 0);
    (regs.r10, regs.r11) = first;
    (regs.r14, regs.r13) = second;
    machine
}

/// R8 at the end of the program.
fn expected(changes: &[Change; 2]) -> u64 {
    // Versions of both pages in each address space.
    let mut versions = [[0, 0], [1, 1]];
    let mut sum = 0u64;
    for counter in (1..=PASSES).rev() {
        for [function, data] in versions {
            sum = sum.wrapping_mul(2);
            sum = sum.wrapping_add(0x11 << (data * 32));
            sum = sum.wrapping_add(0x1000 + 0x2000 * function);
        }
        for &(space, page, bits) in changes {
            if counter & bits == 0 {
                versions[space as usize][page as usize] ^= 1;
            }
        }
    }
    sum
}

/// The program changes a table while its address space is the current one, or
/// while the other one is. There is no INVLPG: the next load of CR3 has to
/// invalidate the translation.
#[test]
fn every_change_of_the_tables_is_observed_behind_the_next_load_of_cr3() {
    const ALWAYS: u64 = 0;
    const RARELY: u64 = 0xFF;
    let mut cases = vec![[(0, 1, RARELY), (1, 1, RARELY)]];
    for first in [(0, 1), (1, 0)] {
        for second in [(1, 1), (0, 0)] {
            for bits in [[7, 5], [ALWAYS, 1], [31, RARELY], [RARELY, 15]] {
                cases.push([(first.0, first.1, bits[0]), (second.0, second.1, bits[1])]);
            }
        }
    }
    for changes in &cases {
        let name = format!("{changes:?}");
        let (mut native, mut direct) = (machine(changes), machine(changes));
        run_to_halt(&name, &mut native);
        while !direct.cpu.halted {
            direct.cpu.step().unwrap();
        }
        direct.cpu.materialize_flags();
        assert_eq!(direct.cpu.regs.r8, expected(changes), "{name}");
        assert_same(&name, &native, &direct);
        assert_eq!(native.cpu.insn_count, direct.cpu.insn_count, "{name}");
        for page in 0..4 {
            let mut data = [[0u8; 16]; 2];
            for (machine, data) in [&native, &direct].into_iter().zip(&mut data) {
                let address = GuestAddress(FRAMES + page * 0x1000);
                machine.memory.read_slice(data, address).unwrap();
            }
            assert_eq!(data[0], data[1], "{name}: frame {page}");
        }

        // The loop is native code as soon as the CPU knows its regions, unless it
        // gets other code all the time.
        if changes.iter().any(|&(_, page, _)| page == 0) {
            continue;
        }
        let fresh = machine(changes);
        for space in 0..2 {
            for page in 0..2 {
                write(&native, entry(space, page), frame(page, space) | RIGHTS);
            }
        }
        native.cpu.regs = fresh.cpu.regs.clone();
        native.cpu.halted = false;
        let interpreted = native.cpu.interpreted;
        run_to_halt(&name, &mut native);
        assert_eq!(native.cpu.regs.r8, expected(changes), "{name}");
        let interpreted = native.cpu.interpreted - interpreted;
        assert!(
            interpreted < PASSES / 40 || repeats_native_code(),
            "{name}: {interpreted}"
        );
    }
}
