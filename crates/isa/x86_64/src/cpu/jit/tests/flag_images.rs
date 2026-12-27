//! Instructions whose SMIR writes an image of RFLAGS: LAHF and SAHF, LOOP and
//! JRCXZ, PTEST, CCMP and CTEST, and the decimal adjustments. None of them can
//! change RFLAGS.AC, so their regions use the inline TLB and follow one another.

use rax_contracts::VcpuExit;
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::differential::differences;
use super::census::machine::{Machine, Mode};
use crate::flags::bits::AC;

const CODE: u64 = 0x10_0000;
const FUNCTION: u64 = 0x10_1000;
const PASSES: u64 = 2000;
const CR4_SMAP: u64 = 1 << 21;
/// The bytes that the loop changes.
const RESULT: (u64, usize) = (0x20_0008, 8);

/// The instructions for one pass, which can use the data at RBX.
const LONG: [(&str, &[u8]); 8] = [
    ("LAHF and SAHF", &[0x9F, 0x9E]),
    ("LOOP", &[0xE2, 1, 0x90]),
    ("LOOPNE", &[0xE0, 1, 0x90]),
    ("JRCXZ", &[0xE3, 1, 0x90]),
    ("PTEST", &[0x66, 0x0F, 0x38, 0x17, 0x43, 0x10]),
    ("VPTEST", &[0xC4, 0xE2, 0x7D, 0x17, 0x43, 0x20]),
    ("CCMP", &[0x62, 0xF4, 0xFC, 0x0C, 0x39, 0xC8]),
    ("CTEST", &[0x62, 0xF4, 0xFC, 0x0C, 0x85, 0xC8]),
];
const NARROW: [(&str, &[u8]); 6] = [
    ("LAHF and SAHF", &[0x9F, 0x9E]),
    ("LOOP", &[0xE2, 1, 0x90]),
    ("JECXZ", &[0xE3, 1, 0x90]),
    ("PTEST", &[0x66, 0x0F, 0x38, 0x17, 0x43, 0x10]),
    ("AAA", &[0x37]),
    ("DAA", &[0x27]),
];

/// A loop that calls a function with `code`. Each pass also loads, stores and
/// uses CF. With `has_ac`, every access needs RFLAGS.AC.
fn machine(mode: Mode, code: &[u8], has_ac: bool) -> Machine {
    let mut machine = Machine::new(mode);
    let distance = (FUNCTION - CODE - 5) as u32;
    let mut caller = vec![0xE8];
    caller.extend(distance.to_le_bytes());
    // SUB EDI, 1; JNZ to the start; HLT
    caller.extend([0x83, 0xEF, 1, 0x75, 0xF6, 0xF4]);
    let mut function = code.to_vec();
    // ADC EDX, [RBX]; ADD [RBX + 8], EDX; RET
    function.extend([0x13, 0x13, 0x01, 0x53, 0x08, 0xC3]);
    let memory = &machine.memory;
    memory.write_slice(&caller, GuestAddress(CODE)).unwrap();
    memory
        .write_slice(&function, GuestAddress(FUNCTION))
        .unwrap();
    if has_ac {
        machine.cpu.sregs.cr4 |= CR4_SMAP;
    }
    start(&mut machine, PASSES, has_ac);
    machine
}

fn start(machine: &mut Machine, passes: u64, has_ac: bool) {
    let cpu = &mut machine.cpu;
    cpu.halted = false;
    (cpu.regs.rip, cpu.regs.rdi) = (CODE, passes);
    cpu.regs.rflags |= u64::from(has_ac) * AC;
}

fn run_to_halt(name: &str, machine: &mut Machine) {
    while !machine.cpu.halted {
        // The run loop also returns `Hlt` at the end of a time slice.
        let exit = machine.cpu.run_loop();
        assert!(matches!(exit, Ok(VcpuExit::Hlt)), "{name}: {exit:?}");
    }
}

#[test]
fn an_image_of_the_flags_keeps_the_access_rights() {
    /// At the start and at the end, and a time slice can end everywhere.
    const FEW: u64 = 16;
    let programs = [(Mode::Long, &LONG[..]), (Mode::Protected32, &NARROW[..])];
    for (mode, programs) in programs {
        for &(name, code) in programs {
            // Without paging, SMAP has no effect.
            for has_ac in [false, mode == Mode::Long] {
                let name = format!("{name} {} AC={has_ac}", mode.name());
                let mut native = machine(mode, code, has_ac);
                let mut direct = machine(mode, code, has_ac);
                for repetition in 0..2 {
                    start(&mut native, PASSES, has_ac);
                    start(&mut direct, PASSES, has_ac);
                    let interpreted = native.cpu.interpreted;
                    run_to_halt(&name, &mut native);
                    while !direct.cpu.halted {
                        direct.cpu.step().unwrap();
                    }
                    let found = differences(&native, &direct, 0, &[RESULT]);
                    assert!(found.is_empty(), "{name}: {found:?}");
                    assert_eq!(native.cpu.insn_count, direct.cpu.insn_count, "{name}");
                    let interpreted = native.cpu.interpreted - interpreted;
                    assert!(
                        repetition == 0 || interpreted < FEW || repeats_native_code(),
                        "{name}: {interpreted}"
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn a_region_with_an_image_of_the_flags_follows_others() {
    let programs = [(Mode::Long, &LONG[..]), (Mode::Protected32, &NARROW[..])];
    for (mode, programs) in programs {
        for &(name, code) in programs {
            let mut machine = machine(mode, code, false);
            machine.cpu.regs.rip = FUNCTION;
            let region = machine.cpu.jit_compile_region_with_edge_exits(true);
            let region = region.unwrap().expect("the function is a region");
            assert!(region.fast_chainable, "{name} {}", mode.name());
            assert!(!region.mutates_paging_controls, "{name} {}", mode.name());
        }
    }
}

/// Time of one pass.
#[test]
#[ignore = "measurement"]
fn measure_images_of_the_flags() {
    const PASSES: u64 = 2_000_000;
    for (name, code) in LONG {
        let mut machine = machine(Mode::Long, code, false);
        run_to_halt(name, &mut machine);
        start(&mut machine, PASSES, false);
        let begin = std::time::Instant::now();
        run_to_halt(name, &mut machine);
        let picoseconds = begin.elapsed().as_nanos() * 1000 / u128::from(PASSES);
        println!("[flags] {name}: {picoseconds} ps per pass");
    }
}
