//! Loops whose accesses keep a row of the region that they found last.

use rax_state::ebpf::{MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START};

use super::addresses::{Access, accesses, around, filler, sweep};
use super::*;
use crate::memory::smir::{SbpfMemoryMapping, SbpfMemoryRegion};

const TEXT: u64 = MM_BYTECODE_START;
const FRAME_BYTES: u64 = 256;
/// The backing of the stack ends in the last frame.
const STACK_BYTES: usize = 0x2a4;

/// A region besides the usual ones: address, length and whether it can be
/// written.
type Account = (u64, usize, bool);

/// The accounts share their segments with the heap and with the input.
const ACCOUNTS: [Account; 4] = [
    (MM_HEAP_START + 0x1000, 0x20, false),
    (MM_INPUT_START + 0x1000, 0x40, true),
    (MM_INPUT_START + 0x1040, 0x23, false),
    (MM_INPUT_START + 0x2000, 5, true),
];

fn config(version: SbpfVersion) -> EbpfConfig {
    EbpfConfig {
        stack_frame_size: FRAME_BYTES,
        ..EbpfConfig::solana(version)
    }
}

/// Address of the read-only data.
fn constants(version: SbpfVersion) -> u64 {
    if version.enable_lower_rodata_vaddr() {
        0
    } else {
        MM_BYTECODE_START + 0x1_0000
    }
}

fn new_memory(version: SbpfVersion, program: &[u8]) -> SbpfMemoryMapping {
    let mut memory = SbpfMemoryMapping::new_solana_with_config(
        &config(version),
        program,
        constants(version),
        &filler(0x33),
        STACK_BYTES,
        0x80,
        &filler(0x80),
    )
    .unwrap();
    for (address, len, writable) in ACCOUNTS {
        memory.add_region(address, filler(len), writable);
    }
    memory
}

fn contents(memory: &mut SbpfMemoryMapping) -> Vec<u8> {
    let regions = [MM_STACK_START, MM_HEAP_START, MM_INPUT_START];
    let accounts = ACCOUNTS.map(|(address, ..)| address);
    let starts = regions.into_iter().chain(accounts);
    let slices = starts.map(|start| memory.region_slice(start).unwrap());
    slices.collect::<Vec<_>>().concat()
}

/// Distance from the start of a stack frame to the start of the next one.
fn frame_distance(version: SbpfVersion) -> u64 {
    match version {
        SbpfVersion::V0 => 2 * FRAME_BYTES,
        _ => FRAME_BYTES,
    }
}

/// The body of a loop: accesses through `r6`.
fn bodies(version: SbpfVersion) -> Vec<Vec<u8>> {
    // What follows the access in each program.
    const DONE_BYTES: usize = 16;
    let single = accesses(&config(version), 6, 0).into_iter();
    let mut bodies: Vec<Vec<u8>> = single
        .map(|access| access.program[..access.program.len() - DONE_BYTES].to_vec())
        .collect();
    // Two fields with one check. They can be on both sides of a boundary.
    let (load8, load2, store8, store2) = match version {
        SbpfVersion::V2 => (0x9c, 0x3c, 0x9f, 0x3f),
        _ => (0x79, 0x69, 0x7b, 0x6b),
    };
    bodies.push([le(load8, 0, 6, 0, 0), le(load2, 4, 6, 12, 0)].concat());
    bodies.push([le(store8, 6, 3, 0, 0), le(store2, 6, 3, 12, 0)].concat());
    bodies
}

/// Perform the accesses of `body`: at `first`, then twice at the address in
/// `r1`.
fn first_elsewhere(body: &[u8], first: u64) -> Access {
    let slots = (body.len() / 8) as i16;
    let program = [
        &[
            le(0xb7, 6, 0, 0, (first >> 32) as i32),
            le(0x67, 6, 0, 0, 32),
            le(0x07, 6, 0, 0, first as u32 as i32),
            le(0xb7, 7, 0, 0, 3),
        ]
        .concat()[..],
        body,
        &[
            le(0xbf, 6, 1, 0, 0),
            le(0x07, 7, 0, 0, -1),
            le(0x55, 7, 0, -3 - slots, 0),
            le(0xb7, 2, 0, 0, 1),
            le(0x95, 0, 0, 0, 0),
        ]
        .concat(),
    ]
    .concat();
    Access { program, base: 1 }
}

/// An access that keeps a row of one region has to behave as before in every
/// other one, and right beside its own.
#[test]
fn a_loop_can_leave_the_region_that_it_keeps() {
    for version in [
        SbpfVersion::V0,
        SbpfVersion::V1,
        SbpfVersion::V2,
        SbpfVersion::V3,
    ] {
        let config = config(version);
        let constants = constants(version);
        let distance = frame_distance(version);
        let firsts = [
            constants + 8,
            MM_STACK_START + 0x40,
            MM_STACK_START + distance + 0x48,
            // In the frame that is not complete.
            MM_STACK_START + 2 * distance + 0x80,
            MM_HEAP_START + 0x10,
            MM_HEAP_START + 0x1008,
            MM_INPUT_START,
            MM_INPUT_START + 0x1010,
        ];
        let mut boundaries = vec![constants, constants + 0x33];
        for frame in 0..3 {
            let start = MM_STACK_START + frame * distance;
            boundaries.extend([start, start + FRAME_BYTES]);
        }
        boundaries.push(MM_STACK_START + 2 * distance + STACK_BYTES as u64 % FRAME_BYTES);
        boundaries.extend([MM_HEAP_START, MM_HEAP_START + 0x80]);
        boundaries.extend([MM_INPUT_START, MM_INPUT_START + 0x80]);
        for (address, len, _) in ACCOUNTS {
            boundaries.extend([address, address + len as u64]);
        }
        let addresses = around(&boundaries);
        for body in bodies(version) {
            for first in firsts {
                let access = first_elsewhere(&body, first);
                let new_memory = |program: &[u8]| new_memory(version, program);
                let native = sweep(&config, TEXT, &access, &addresses, new_memory, contents);
                assert_eq!(native, 100, "{version:?} {first:#x}");
            }
        }
    }
}

/// Load a word through each address of the table at `r1`, add it to `r0` and
/// store the sum in place of it. `r2` is the number of addresses.
fn add_up() -> Vec<u8> {
    [
        le(0x79, 4, 1, 0, 0),
        le(0x79, 5, 4, 0, 0),
        le(0x0f, 0, 5, 0, 0),
        le(0x7b, 4, 0, 0, 0),
        le(0x07, 1, 0, 0, 8),
        le(0x07, 2, 0, 0, -1),
        le(0x55, 2, 0, -7, 0),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat()
}

/// Neither the changes between regions nor the ones between a load and a
/// store to the same address need the runtime.
#[test]
fn a_loop_through_all_regions_stays_in_native_code() {
    for version in [SbpfVersion::V0, SbpfVersion::V3] {
        let distance = frame_distance(version);
        let addresses = [
            MM_STACK_START,
            MM_STACK_START + 8,
            MM_STACK_START + distance + FRAME_BYTES - 8,
            // Eight bytes at the end of a frame can be in two of them.
            MM_STACK_START + distance + FRAME_BYTES - 4,
            MM_STACK_START + 2 * distance + 0x9c,
            MM_HEAP_START,
            MM_HEAP_START + 0x78,
            MM_INPUT_START + 0x78,
            MM_INPUT_START + 0x1000,
            MM_INPUT_START + 0x1038,
            MM_STACK_START + 0x10,
            MM_INPUT_START + 0x1008,
        ];
        let run = |run: &mut dyn FnMut(&mut EbpfCpu, &mut SbpfMemoryMapping) -> EbpfExit| {
            let mut memory = new_memory(version, &add_up());
            for (index, address) in addresses.iter().enumerate() {
                let entry = MM_INPUT_START + 8 * index as u64;
                memory.write_bytes(entry, &address.to_le_bytes()).unwrap();
            }
            let mut cpu = EbpfCpu::new(config(version));
            cpu.regs.pc = TEXT;
            cpu.regs.r[1] = MM_INPUT_START;
            cpu.regs.r[2] = addresses.len() as u64;
            let exit = run(&mut cpu, &mut memory);
            (observe(exit, &cpu), contents(&mut memory))
        };
        let expected = run(&mut |cpu, memory| cpu.run(memory));
        assert!(matches!(expected.0.0, EbpfExit::Exit { .. }));
        let mut jit = EbpfJit::new(EAGER);
        for _ in 0..2 {
            let native = run(&mut |cpu, memory| jit.run(cpu, memory));
            assert!(expected == native, "{:x?}\n{:x?}", expected.0, native.0);
        }
        let stats = jit.stats();
        assert_eq!(stats.runtime_accesses, 0, "{version:?} {stats:?}");
        assert_eq!(stats.interpreted_instructions, 0, "{version:?} {stats:?}");
    }
}

/// One engine runs a loop on one memory and then on another one, which has
/// other bytes, bounds and permissions at the same guest addresses.
#[test]
fn rows_follow_the_memory() {
    // Go up from the address in r1 until something is wrong.
    let program = [
        le(0x79, 4, 1, 0, 0),
        le(0x0f, 0, 4, 0, 0),
        le(0x7b, 1, 0, 0, 0),
        le(0x07, 1, 0, 0, 8),
        le(0x05, 0, 0, -5, 0),
    ]
    .concat();
    let inputs = [
        (MM_INPUT_START, 0x100, true),
        (MM_INPUT_START, 0x40, true),
        (MM_INPUT_START, 0x100, false),
        (MM_INPUT_START + 0x18, 0x80, true),
        (MM_HEAP_START, 0x80, true),
    ];
    let new_memory = |(address, len, writable): Account, fill: u8| {
        SbpfMemoryMapping::with_regions(vec![
            SbpfMemoryRegion::new_readonly(TEXT, program.clone()),
            SbpfMemoryRegion {
                vm_addr: address,
                data: vec![fill; len],
                writable,
            },
        ])
    };
    let mut jit = EbpfJit::new(EAGER);
    let bytes = |memory: &SbpfMemoryMapping, (address, ..): Account| {
        memory.region_slice(address).unwrap().to_vec()
    };
    for before in inputs {
        for after in inputs {
            let mut native = [new_memory(before, 1), new_memory(after, 2)];
            let mut expected = native.clone();
            for index in [0, 1, 0] {
                for start in [MM_INPUT_START, MM_INPUT_START + 0x20, MM_HEAP_START] {
                    let [mut cpu, mut interpreter] = [(); 2].map(|()| {
                        let mut cpu = EbpfCpu::new(config(SbpfVersion::V3));
                        cpu.regs.pc = TEXT;
                        cpu.regs.r[1] = start;
                        cpu
                    });
                    let exit = jit.run(&mut cpu, &mut native[index]);
                    let wanted = interpreter.run(&mut expected[index]);
                    assert_eq!(observe(exit, &cpu), observe(wanted, &interpreter));
                    for (index, input) in [before, after].into_iter().enumerate() {
                        assert_eq!(bytes(&native[index], input), bytes(&expected[index], input));
                    }
                }
            }
        }
    }
    let stats = jit.stats();
    assert_eq!(stats.compilations, 1, "{stats:?}");
    assert_eq!(stats.interpreted_instructions, 0, "{stats:?}");
}
