//! Single accesses of every width at every address near a boundary: the ends
//! of regions, the gaps between V0 frames, the program and the frame that
//! native code addresses directly.

use rax_smir::ir::memory::SmirMemory;
use rax_state::ebpf::{MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START, MM_REGION_SIZE};
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::memory::smir::{SbpfMemoryMapping, SbpfMemoryRegion};

/// Distance from a boundary that covers every partial access of eight bytes.
const NEAR: i64 = 9;

/// Offset of the program in memory that also holds data.
const TEXT: u64 = 0x800;

/// Addresses within [`NEAR`] of each boundary.
pub(super) fn around(boundaries: &[u64]) -> Vec<u64> {
    let mut addresses = Vec::new();
    for boundary in boundaries {
        for distance in -NEAR..=NEAR {
            addresses.push(boundary.wrapping_add_signed(distance));
        }
    }
    addresses
}

/// A program that accesses memory near one address.
pub(super) struct Access {
    pub program: Vec<u8>,
    /// Register that holds the address, up to a displacement.
    pub base: u8,
}

/// Loads, stores and atomics of every width through `base`, each of the last
/// two followed by a load that sees whether the store arrived.
pub(super) fn accesses(config: &EbpfConfig, base: u8, offset: i16) -> Vec<Access> {
    let moved = config.dialect == EbpfDialect::Solana(SbpfVersion::V2);
    let (loads, stores) = if moved {
        ([0x2c, 0x3c, 0x8c, 0x9c], [0x2f, 0x3f, 0x8f, 0x9f])
    } else {
        ([0x71, 0x69, 0x61, 0x79], [0x73, 0x6b, 0x63, 0x7b])
    };
    let slot = |opcode, dst, src, offset, imm| slot(config.endian, opcode, dst, src, offset, imm);
    let done = [slot(0xb7, 2, 0, 0, 1), slot(0x95, 0, 0, 0, 0)];
    let load = |opcode| slot(opcode, 0, base, offset, 0);
    let mut accesses = Vec::new();
    for opcode in loads {
        let program = [&[load(opcode)], &done[..]].concat().concat();
        accesses.push(Access { program, base });
    }
    for (index, opcode) in stores.into_iter().enumerate() {
        let store = slot(opcode, base, 3, offset, 0);
        let program = [&[store, load(loads[index])], &done[..]].concat().concat();
        accesses.push(Access { program, base });
    }
    if config.dialect == EbpfDialect::Rfc9669 {
        // 32-bit and 64-bit additions, fetching or not, and exchanges.
        for (opcode, imm) in [(0xc3, 0x01), (0xc3, 0xe1), (0xdb, 0x00), (0xdb, 0xf1)] {
            let atomic = slot(opcode, base, 3, offset, imm);
            let program = [&[atomic, load(0x79)], &done[..]].concat().concat();
            accesses.push(Access { program, base });
        }
    }
    accesses
}

/// Run `access` once per address in its base register and compare the exits,
/// the registers and the memory. Returns the share of native instructions in
/// percent.
pub(super) fn sweep<M: EbpfMemory>(
    config: &EbpfConfig,
    text: u64,
    access: &Access,
    addresses: &[u64],
    new_memory: impl Fn(&[u8]) -> M,
    contents: impl Fn(&mut M) -> Vec<u8>,
) -> u64 {
    let mut jit = EbpfJit::new(EAGER);
    let outcome = |address: u64, run: &mut dyn FnMut(&mut EbpfCpu, &mut M) -> EbpfExit| {
        let mut memory = new_memory(&access.program);
        let mut cpu = EbpfCpu::new(config.clone());
        cpu.regs.pc = text;
        // A store to the program can leave a valid instruction.
        cpu.regs.r[3] = u64::from_le_bytes(slot(config.endian, 0xb7, 0, 0, 0, 0x55));
        cpu.regs.r[usize::from(access.base)] = address;
        let exit = run(&mut cpu, &mut memory);
        (observe(exit, &cpu), contents(&mut memory))
    };
    for &address in addresses {
        let expected = outcome(address, &mut |cpu, memory| cpu.run(memory));
        let native = outcome(address, &mut |cpu, memory| jit.run(cpu, memory));
        assert!(
            expected == native,
            "{:?} {:?} {address:#x} {:02x?}\nexpected {:x?}\nnative   {:x?}\nmemory {:x?}",
            config.dialect,
            config.endian,
            access.program,
            expected.0,
            native.0,
            (expected.1.iter().zip(&native.1)).position(|(left, right)| left != right),
        );
    }
    let stats = jit.stats();
    let total = stats.native_instructions + stats.interpreted_instructions;
    stats.native_instructions * 100 / total
}

/// Contents that differ in neighbouring bytes and decode to nothing.
pub(super) fn filler(len: usize) -> Vec<u8> {
    (0..len).map(|index| 0xe0 | index as u8 & 0x1f).collect()
}

#[test]
fn flat_memory_ends_and_the_program() {
    const BYTES: usize = 0x2000;
    const FRAME_BYTES: u64 = 256;
    for base in [0, 0x7_0000_1000] {
        for (dialect, endian) in [
            (EbpfDialect::Rfc9669, Endian::Little),
            (EbpfDialect::Rfc9669, Endian::Big),
            (EbpfDialect::Solana(SbpfVersion::V2), Endian::Little),
            (EbpfDialect::Solana(SbpfVersion::V3), Endian::Little),
        ] {
            let config = EbpfConfig {
                dialect,
                endian,
                stack_frame_size: FRAME_BYTES,
                ..EbpfConfig::default()
            };
            let text = base + TEXT;
            let data = filler(BYTES);
            let new_memory = |program: &[u8]| {
                let mut memory = FlatMemory::with_base(base, BYTES);
                memory.load(0, &data);
                memory.load(TEXT as usize, program);
                memory
            };
            let contents = |memory: &mut FlatMemory| {
                let mut bytes = vec![0; BYTES];
                SmirMemory::read(memory, base, &mut bytes).unwrap();
                bytes
            };
            let end = base + BYTES as u64;
            let addresses = around(&[0, base, text, text + 24, text + 32, end, 1 << 63]);
            for access in accesses(&config, 1, 0) {
                let native = sweep(&config, text, &access, &addresses, new_memory, contents);
                // The interpreter performs the stores to the program.
                assert!(native > 40, "{native}%");
            }

            // The frame ends at each of these.
            let frames = [base, base + FRAME_BYTES, text, text + FRAME_BYTES, end].map(|pointer| {
                let near = [-8, -1, 0, 1, 8, 24, 32];
                near.map(|distance| pointer.wrapping_add_signed(distance))
            });
            let boundaries = around(&[0, (FRAME_BYTES).wrapping_neg()]);
            for offset in boundaries {
                for access in accesses(&config, 10, offset as i16) {
                    sweep(
                        &config,
                        text,
                        &access,
                        frames.as_flattened(),
                        new_memory,
                        contents,
                    );
                }
            }
        }
    }
}

#[test]
fn shared_regions_and_the_hole_between_them() {
    const REGIONS: [(u64, usize); 3] = [(0, 0x8000), (0x8000, 0x4000), (0x1_0000, 0x4000)];
    for endian in [Endian::Little, Endian::Big] {
        let config = EbpfConfig {
            endian,
            ..EbpfConfig::default()
        };
        let data = filler(REGIONS[0].1);
        let new_memory = |program: &[u8]| {
            let ranges = REGIONS.map(|(start, len)| (GuestAddress(start), len));
            let memory = GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap();
            for (start, len) in ranges {
                memory.write_slice(&data[..len], start).unwrap();
            }
            memory.write_slice(program, GuestAddress(TEXT)).unwrap();
            memory
        };
        let contents = |memory: &mut GuestMemoryMmap| {
            let mut contents = Vec::new();
            for (start, len) in REGIONS {
                let mut bytes = vec![0; len];
                memory.read_slice(&mut bytes, GuestAddress(start)).unwrap();
                contents.extend(bytes);
            }
            contents
        };
        let ends = REGIONS.map(|(start, len)| [start, start + len as u64]);
        let mut addresses = around(ends.as_flattened());
        addresses.extend(around(&[TEXT, TEXT + 24, TEXT + 32]));
        for access in accesses(&config, 1, 0) {
            let native = sweep(&config, TEXT, &access, &addresses, new_memory, contents);
            assert!(native > 50, "{native}%");
        }
    }
}

#[test]
fn several_regions_in_one_segment() {
    // Offsets in the heap segment. The fourth region starts in the third one
    // and hides nothing: lookups take the first match.
    const REGIONS: [(u64, usize, bool); 7] = [
        (0, 0x100, true),
        (0x100, 0x33, false),
        (0x1000, 0x40, true),
        (0x1020, 0x40, false),
        (0x2000, 3, true),
        (0x2003, 0x15, true),
        (0x1_0000, 0x200, true),
    ];
    for version in [SbpfVersion::V0, SbpfVersion::V2, SbpfVersion::V3] {
        let config = EbpfConfig::solana(version);
        let new_memory = |program: &[u8]| {
            let text = SbpfMemoryRegion::new_readonly(MM_BYTECODE_START, program.to_vec());
            let heap = REGIONS.map(|(offset, len, writable)| SbpfMemoryRegion {
                vm_addr: MM_HEAP_START + offset,
                data: filler(len),
                writable,
            });
            SbpfMemoryMapping::with_regions([vec![text], heap.to_vec()].concat())
        };
        let contents = |memory: &mut SbpfMemoryMapping| {
            let starts = REGIONS.map(|(offset, ..)| MM_HEAP_START + offset);
            let slices = starts.map(|start| memory.region_slice(start).unwrap());
            slices.concat()
        };
        let ends = REGIONS.map(|(offset, len, _)| {
            let start = MM_HEAP_START + offset;
            [start, start + len as u64]
        });
        let addresses = around(ends.as_flattened());
        for access in accesses(&config, 1, 0) {
            let text = MM_BYTECODE_START;
            let native = sweep(&config, text, &access, &addresses, new_memory, contents);
            assert_eq!(native, 100, "{version:?}");
        }
    }
}

#[test]
fn segments_gaps_and_short_regions() {
    const STACK_BYTES: usize = 0x4000;
    // Regions shorter than an access, and one with an odd length.
    for (heap_bytes, input_bytes) in [(0x100, 0x53), (5, 8), (0, 1)] {
        for version in [
            SbpfVersion::V0,
            SbpfVersion::V1,
            SbpfVersion::V2,
            SbpfVersion::V3,
            SbpfVersion::V4,
        ] {
            let mut config = EbpfConfig::solana(version);
            let rodata = if version.enable_lower_rodata_vaddr() {
                0
            } else {
                MM_BYTECODE_START + 0x1_0000
            };
            config.text_range = Some((MM_BYTECODE_START, MM_BYTECODE_START + 32));
            let frame = config.stack_frame_size;
            // A gap as long as a frame follows each V0 frame.
            let frame_distance = match version {
                SbpfVersion::V0 => 2 * frame,
                _ => frame,
            };
            let stack = filler(STACK_BYTES);
            let new_memory = |program: &[u8]| {
                let mut program = program.to_vec();
                program.resize(32, 0);
                let mut memory = SbpfMemoryMapping::new_solana_with_config(
                    &config,
                    &program,
                    rodata,
                    &filler(0x33),
                    STACK_BYTES,
                    heap_bytes,
                    &filler(input_bytes),
                )
                .unwrap();
                let mut address = MM_STACK_START;
                for contents in stack.chunks(frame as usize) {
                    memory.write_bytes(address, contents).unwrap();
                    address += frame_distance;
                }
                memory
            };
            let contents = |memory: &mut SbpfMemoryMapping| {
                let mut contents = Vec::new();
                for start in [MM_STACK_START, MM_HEAP_START, MM_INPUT_START] {
                    contents.extend_from_slice(memory.region_slice(start).unwrap_or_default());
                }
                contents
            };
            let addresses = around(&[
                rodata,
                rodata + 0x33,
                MM_BYTECODE_START,
                MM_BYTECODE_START + 32,
                MM_BYTECODE_START + MM_REGION_SIZE,
                MM_STACK_START + frame,
                MM_STACK_START + 2 * frame,
                MM_STACK_START + 3 * frame,
                MM_STACK_START + 6 * frame,
                MM_STACK_START + 7 * frame,
                MM_STACK_START + 8 * frame,
                MM_HEAP_START,
                MM_HEAP_START + heap_bytes as u64,
                MM_INPUT_START,
                MM_INPUT_START + input_bytes as u64,
                MM_INPUT_START + MM_REGION_SIZE,
                u64::MAX,
            ]);
            for access in accesses(&config, 1, 0) {
                let text = MM_BYTECODE_START;
                let native = sweep(&config, text, &access, &addresses, new_memory, contents);
                assert_eq!(native, 100, "{version:?}");
            }

            let frames = [1, 2, 3, 4, 7, 8, 9].map(|number| MM_STACK_START + number * frame);
            for offset in around(&[0, frame.wrapping_neg()]) {
                for access in accesses(&config, 10, offset as i16) {
                    let text = MM_BYTECODE_START;
                    sweep(&config, text, &access, &frames, new_memory, contents);
                }
            }
        }
    }
}
