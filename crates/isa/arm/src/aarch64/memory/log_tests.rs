//! The logged accesses and registers of single instructions.

use crate::aarch64::cpu::{AArch64Config, AArch64Cpu};
use rax_core::attempt::{Flush, Notice, Reach};
use rax_core::registers::aarch64::{CELLS, PSTATE, SP, V};
use rax_memory::log::{Contents, Part};
use rax_model_arm::aarch64::control::sctlr;
use rax_model_arm::common::cpu::ArmCpu;
use rax_model_arm::common::memory::FlatMemory;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

const MEMORY: usize = 0x10000;
const CODE: u64 = 0x4000;
const VECTORS: u64 = 0x8000;
const DATA: u64 = 0x9100;
const STACK: u64 = 0xf000;
/// Nothing is there.
const HOLE: u64 = 0x20000;
/// Values that a comparison finds.
const FOUND: (u64, u64) = (0x0706_0504_0302_0100, 0x0f0e_0d0c_0b0a_0908);

/// An access: whether it writes, its address and its bytes.
type Access = (bool, u64, Vec<u8>);

fn accesses(cpu: &mut AArch64Cpu, part: Part) -> Vec<Access> {
    let log = cpu.access_log().accesses(part);
    let accesses = log.map(|access| {
        let bytes = match access.contents {
            Contents::Word { size, value } => value.to_le_bytes()[..usize::from(size)].to_vec(),
            Contents::Bytes(bytes) => bytes.to_vec(),
        };
        (access.is_write, access.address, bytes)
    });
    accesses.collect()
}

fn memory(cpu: &AArch64Cpu) -> Vec<u8> {
    cpu.read_memory(0, MEMORY).unwrap()
}

fn cells(cpu: &AArch64Cpu) -> Vec<u64> {
    let mut cells = vec![0; CELLS];
    cpu.copy_registers(&mut cells);
    cells
}

/// A CPU in front of `code` with every log on.
fn observed(code: &[u32]) -> AArch64Cpu {
    let memory = FlatMemory::new(0, MEMORY);
    let mut cpu = AArch64Cpu::new(AArch64Config::v9_0(), Box::new(memory));
    let vector_control = Aarch64SysRegEncoding::new(3, 6, 1, 1, 2).encode();
    cpu.sysregs.impl_defined.insert(vector_control, 1 << 8);
    cpu.sysregs.el1.cpacr = 0b11 << 20 | 0b11 << 16;
    cpu.sysregs.el1.vbar = VECTORS;
    for (index, word) in code.iter().enumerate() {
        let address = CODE + 4 * index as u64;
        cpu.write_memory(address, &word.to_le_bytes()).unwrap();
    }
    let pattern: Vec<u8> = (0..=255).collect();
    cpu.write_memory(DATA, &pattern).unwrap();
    cpu.write_memory(DATA - 256, &pattern).unwrap();
    cpu.set_pc(CODE);
    cpu.set_current_sp(STACK);
    cpu.set_x(1, DATA);
    cpu.set_x(2, 0x8877_6655_4433_2211);
    cpu.set_x(3, 0x1020_3040_5060_7080);
    cpu.set_x(4, FOUND.0);
    cpu.set_x(5, FOUND.1);
    cpu.set_x(9, HOLE);
    for index in 0..4 {
        cpu.v[index] = 0x0123_4567_89ab_cdef_0011_2233_4455_6677 << index;
    }
    cpu.v[8] = 0x10 << 64 | 0x28;
    // Some elements are inactive.
    (cpu.sve_p[0], cpu.sve_p[1]) = (0x1511_7911, 0xffff_ffff);
    cpu.sve_ffr = u32::MAX;
    cpu.attempt_log().set(true);
    cpu.attempt_log().watch_registers(CELLS);
    cpu.access_log().set(true);
    cpu
}

#[test]
fn logged_accesses_reproduce_memory() {
    let instructions = [
        ("ldrb w4, [x1, #3]", 0x39400c24),
        ("ldrsh x4, [x1, #6]", 0x79800c24),
        ("ldur w4, [x1, #1]", 0xb8401024),
        ("ldr x4, [x1], #8", 0xf8408424),
        ("ldr x4, .+64", 0x58000204),
        ("ldp x4, x5, [x1, #-16]", 0xa97f1424),
        ("ldpsw x4, x5, [x1]", 0x69401424),
        ("ldr q4, [x1, #16]", 0x3dc00424),
        ("ldp q4, q5, [x1]", 0xad401424),
        ("strb w2, [x1, #3]", 0x39000c22),
        ("sturh w2, [x1, #5]", 0x78005022),
        ("str w2, [x1]", 0xb9000022),
        ("str x2, [x1, #8]!", 0xf8008c22),
        ("stp x2, x3, [x1, #16]", 0xa9010c22),
        ("stur q0, [x1, #1]", 0x3c801020),
        ("stp q0, q1, [x1]", 0xad000420),
        ("stp d0, d1, [x1]", 0x6d000420),
        ("ld1 {v4.16b - v7.16b}, [x1]", 0x4c402024),
        ("ld2 {v4.4s, v5.4s}, [x1]", 0x4c408824),
        ("ld3 {v4.b - v6.b}[3], [x1]", 0x0d402c24),
        ("ld4r {v4.2d - v7.2d}, [x1]", 0x4d60ec24),
        ("st1 {v0.8b}, [x1]", 0x0c007020),
        ("st2 {v0.8h, v1.8h}, [x1]", 0x4c008420),
        ("st3 {v0.16b - v2.16b}, [x1], #48", 0x4c9f4020),
        ("st4 {v0.s - v3.s}[1], [x1]", 0x0d20b020),
        ("ldar x4, [x1]", 0xc8dffc24),
        ("ldapr w4, [x1]", 0xb8bfc024),
        ("ldapur x4, [x1, #8]", 0xd9408024),
        ("stlr x2, [x1]", 0xc89ffc22),
        ("stlurh w2, [x1, #2]", 0x59002022),
        ("ldxr x4, [x1]", 0xc85f7c24),
        ("ldaxp x4, x5, [x1]", 0xc87f9424),
        ("prfm pldl1keep, [x1]", 0xf9800020),
        ("ldadd x2, x4, [x1]", 0xf8220024),
        ("ldclrb w2, w4, [x1]", 0x38221024),
        ("ldsmaxh w2, w4, [x1]", 0x78224024),
        ("swpal w2, w4, [x1]", 0xb8e28024),
        ("cas x4, x2, [x1]", 0xc8a47c22),
        ("cas x6, x2, [x1]", 0xc8a67c22),
        ("casp x4, x5, x2, x3, [x1]", 0x48247c22),
        ("casp x6, x7, x2, x3, [x1]", 0x48267c22),
        ("dc zva, x1", 0xd50b7421),
        ("dc cvac, x1", 0xd50b7a21),
        ("ldtr x4, [x1]", 0xf8400824),
        ("sttr x2, [x1]", 0xf8000822),
        ("ld1b {z4.b}, p0/z, [x1]", 0xa400a024),
        ("ld1w {z4.d}, p0/z, [x1]", 0xa560a024),
        ("ld1d {z4.d}, p0/z, [x1, z8.d]", 0xc5c8c024),
        ("ldff1h {z4.h}, p0/z, [x1]", 0xa4bf6024),
        ("ldnf1b {z4.b}, p0/z, [x1]", 0xa410a024),
        ("ld1rqb {z4.b}, p0/z, [x1]", 0xa4002024),
        ("ld1rd {z4.d}, p0/z, [x1]", 0x85c0e024),
        ("ld2d {z4.d, z5.d}, p0/z, [x1]", 0xa5a0e024),
        ("ldr z4, [x1]", 0x85804024),
        ("ldr p4, [x1]", 0x85800024),
        ("st1b {z0.b}, p0, [x1]", 0xe400e020),
        ("st1h {z0.s}, p0, [x1]", 0xe4c0e020),
        ("st1w {z0.s}, p0, [x1, z8.s, uxtw]", 0xe5488020),
        ("st4b {z0.b - z3.b}, p0, [x1]", 0xe470e020),
        ("stnt1d {z0.d}, p0, [x1]", 0xe590e020),
        ("str z0, [x1]", 0xe5804020),
        ("str p1, [x1]", 0xe5800021),
        ("stxr w4, x2, [x1]", 0xc8047c22),
    ];
    let without_accesses = ["prfm pldl1keep, [x1]", "dc cvac, x1", "stxr w4, x2, [x1]"];
    for (name, instruction) in instructions {
        let mut cpu = observed(&[instruction]);
        let mut shadow = memory(&cpu);
        cpu.access_log().clear();
        cpu.step()
            .unwrap_or_else(|error| panic!("{name}: {error:?}"));
        assert_eq!(cpu.get_pc(), CODE + 4, "{name}");
        assert!(accesses(&mut cpu, Part::Before).is_empty(), "{name}");
        assert!(accesses(&mut cpu, Part::After).is_empty(), "{name}");
        let accesses = accesses(&mut cpu, Part::Instruction);
        assert_eq!(accesses.is_empty(), without_accesses.contains(&name));
        for (is_write, address, bytes) in accesses {
            let range = address as usize..address as usize + bytes.len();
            match is_write {
                true => shadow[range].copy_from_slice(&bytes),
                false => assert_eq!(shadow[range], bytes, "{name} reads {address:#x}"),
            }
        }
        let memory = memory(&cpu);
        let differs = (0..MEMORY).find(|&index| shadow[index] != memory[index]);
        assert_eq!(differs, None, "{name}");
    }
}

#[test]
fn an_exclusive_pair_logs_only_a_store_that_happens() {
    // ldaxp x4, x5, [x1]; stlxp w4, x2, x3, [x1]; stlxp w4, x2, x3, [x1]
    let mut cpu = observed(&[0xc87f9424, 0xc8248c22, 0xc8248c22]);
    let old: Vec<u8> = (0..16).collect();
    let (low, high) = (0x8877_6655_4433_2211u64, 0x1020_3040_5060_7080u64);
    let new = [low.to_le_bytes(), high.to_le_bytes()].concat();
    for (status, expected) in [
        (FOUND.0, vec![(false, DATA, old)]),
        (0, vec![(true, DATA, new)]),
        (1, vec![]),
    ] {
        cpu.access_log().clear();
        cpu.step().unwrap();
        assert_eq!(cpu.get_x(4), status);
        assert_eq!(accesses(&mut cpu, Part::Instruction), expected);
    }
}

#[test]
fn accesses_have_virtual_addresses_without_tags() {
    // str x2, [x1]; ldr x4, [x1]
    let mut cpu = observed(&[0xf900_0022, 0xf940_0024]);
    // One block of 1 GiB at 0x4000_0000 maps the memory at 0.
    let table = 0x1000;
    cpu.mem_write_u64(table, 0x401).unwrap();
    cpu.mem_write_u64(table + 8, 0x401).unwrap();
    cpu.sysregs.el1.ttbr0 = table;
    // The top byte of addresses is ignored.
    cpu.sysregs.el1.tcr = 25 | 1 << 37;
    cpu.sysregs.el1.sctlr |= sctlr::M;
    cpu.update_mmu_config();
    let address = 0x4000_0000 + DATA;
    cpu.set_x(1, 0xab << 56 | address);
    let value = cpu.get_x(2).to_le_bytes().to_vec();
    for is_write in [true, false] {
        cpu.access_log().clear();
        cpu.step().unwrap();
        // The table walk is not an access of the instruction.
        let expected = [(is_write, address, value.clone())];
        assert_eq!(accesses(&mut cpu, Part::Instruction), expected);
    }
    assert_eq!(memory(&cpu)[DATA as usize..][..8], value);
}

#[test]
fn a_frame_is_where_an_access_goes() {
    const UPPER: u64 = 0xffff_ff80_0000_0000;
    let mut cpu = observed(&[]);
    // Without translation, an address is a physical one.
    let frame = |cpu: &AArch64Cpu, address| {
        let frame = cpu.find_frame(address)?;
        assert!(!frame.is_device);
        Some((frame.number, frame.reach))
    };
    assert_eq!(frame(&cpu, UPPER + 5), Some((UPPER >> 12, Reach::Root)));
    for (address, entry) in [
        (0x1000, 0x2003),
        // One block of 1 GiB and one of 2 MiB.
        (0x1008, 0x8000_0401),
        (0x2000, 0x3003),
        (0x2008, 0x40_0401),
        // The first page can be read, and so can the last one.
        (0x3000, 0x9703),
        (0x3010, 0xb001),
        (0x3018, 0xc783),
        // The other tables.
        (0x5000, 0x6003),
        (0x6000, 0x7003),
        (0x7028, 0xd703),
        // This page has never been used.
        (0x7030, 0xe303),
    ] {
        cpu.mem_write_u64(address, entry).unwrap();
    }
    cpu.sysregs.el1.ttbr0 = 0x1000;
    cpu.sysregs.el1.ttbr1 = 0x5000;
    cpu.sysregs.el1.tcr = 25 | 25 << 16 | 0b10 << 30;
    cpu.sysregs.el1.sctlr |= sctlr::M;
    cpu.update_mmu_config();
    let physical = |cpu: &AArch64Cpu| {
        let mut bytes = vec![0; MEMORY];
        cpu.memory.read(0, &mut bytes).unwrap();
        bytes
    };
    let before = physical(&cpu);
    cpu.access_log().clear();
    for (address, reach) in [
        (0x123, Some(Reach::Root)),
        (0x1000, None),
        (0x2000, None),
        (0x3ff8, Some(Reach::Root)),
        (0x21_2345, Some(Reach::Root)),
        (0x40_0000, None),
        (0x4123_4567, Some(Reach::Root)),
        (0x8000_0000, None),
        (0x80_0000_0000, None),
        (UPPER, None),
        (UPPER + 0x5008, Some(Reach::Upper)),
    ] {
        let found = cpu
            .mmu
            .translate(address, cpu.memory.as_ref(), false, false, true, 1);
        let number = found.ok().map(|found| found.pa >> 12);
        assert_eq!(frame(&cpu, address), number.zip(reach), "{address:#x}");
        assert_eq!(number.is_some(), reach.is_some(), "{address:#x}");
    }
    let unused = frame(&cpu, UPPER + 0x6000);
    assert_eq!(unused, Some((0xe, Reach::Upper)));
    assert_eq!(physical(&cpu), before);
    assert!(cpu.access_log().is_empty());
}

#[test]
fn the_log_tells_which_translations_go() {
    // An address space, and bits 55 to 12 of an address.
    let operand = 0x1234 << 48 | 0xfff_8000_8123;
    let page = Flush::Page(0xffff_f800_0812_3000);
    for (name, instruction, flush) in [
        ("vmalle1is", 0xd508_831f, Flush::All),
        ("vae1is", 0xd508_8321, page),
        ("aside1is", 0xd508_8341, Flush::Private),
        ("vaae1is", 0xd508_8361, page),
        ("vale1is", 0xd508_83a1, page),
        ("vaale1is", 0xd508_83e1, page),
        ("vmalle1", 0xd508_871f, Flush::All),
        ("vae1", 0xd508_8721, page),
        ("aside1", 0xd508_8741, Flush::Private),
        ("vaale1", 0xd508_87e1, page),
        ("vae1os", 0xd508_8121, page),
        ("rvae1is", 0xd508_8221, Flush::All),
    ] {
        let mut cpu = observed(&[instruction]);
        cpu.set_x(1, operand);
        cpu.access_log().clear();
        cpu.step().unwrap();
        assert_eq!(cpu.get_pc(), CODE + 4, "{name}");
        assert_eq!(cpu.access_log().flushes(), [flush], "{name}");
    }
}

#[test]
fn registers_surround_an_instruction() {
    // add x4, x2, x3; adds x4, x2, x3
    let mut cpu = observed(&[0x8b03_0044, 0xab03_0044]);
    let sum = 0x8877_6655_4433_2211 + 0x1020_3040_5060_7080u64;
    let negative = 1 << 31;
    for (changed, flags) in [(vec![4], 0), (vec![usize::from(PSTATE)], negative)] {
        let before = cells(&cpu);
        cpu.step().unwrap();
        let after = cells(&cpu);
        assert_eq!(cpu.attempt_log().registers_before(), before);
        assert_eq!(cpu.attempt_log().registers_after(), None);
        let differs = |index: &usize| before[*index] != after[*index];
        let found: Vec<usize> = (0..CELLS).filter(differs).collect();
        assert_eq!(found, changed);
        assert_eq!(after[4], sum);
        assert_eq!(after[usize::from(SP)], STACK);
        assert_eq!(after[usize::from(PSTATE)] & 0xf000_0000, flags);
        assert_eq!(after[usize::from(PSTATE)] & 0xf, 0b0101);
        let vector = usize::from(V);
        let expected = [0x0011_2233_4455_6677, 0x0123_4567_89ab_cdef];
        assert_eq!(after[vector..vector + 2], expected);
    }
}

#[test]
fn an_exception_does_not_belong_to_its_instruction() {
    // svc #0; udf #0; str x2, [x9]
    for instruction in [0xd400_0001, 0x0000_0000, 0xf900_0122] {
        let mut cpu = observed(&[instruction]);
        // Mask nothing, so that the entry changes PSTATE.
        cpu.daif = 0;
        let before = cells(&cpu);
        cpu.step_system_interpreted(false).unwrap();
        assert_eq!(cpu.get_pc(), VECTORS + 0x200);
        assert!(cpu.access_log().is_empty());
        let log = cpu.attempt_log();
        assert_eq!(log.registers_before(), before);
        assert_eq!(log.registers_after(), Some(&before[..]));
        let notices = log.take_notices();
        assert!(matches!(notices[..], [(true, Notice::Exception(_))]));
        let pstate = usize::from(PSTATE);
        assert_ne!(cells(&cpu)[pstate], before[pstate]);
    }
}
