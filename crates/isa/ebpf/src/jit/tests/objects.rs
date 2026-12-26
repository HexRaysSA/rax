//! Several accesses through one pointer, which share a check in native code.
//! Every field in turn meets the ends of regions, the gaps between V0 frames
//! and the program; the first field that faults decides where the program
//! stops.

use rax_smir::ir::memory::SmirMemory;
use rax_state::ebpf::{MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START};

use super::addresses::{Access, around, filler, sweep};
use super::*;
use crate::memory::smir::{SbpfMemoryMapping, SbpfMemoryRegion};

/// How a program uses a field.
#[derive(Clone, Copy)]
enum Use {
    Load,
    Store,
    StoreImmediate,
    /// An atomic addition in RFC 9669, otherwise a store. It has its own check.
    Add,
}

use Use::*;

/// Offset from the pointer, log2 of the size, and use of a field.
type Field = (i16, usize, Use);

const OBJECTS: [&[Field]; 7] = [
    // Dense loads of every size.
    &[
        (0, 3, Load),
        (8, 2, Load),
        (12, 1, Load),
        (14, 0, Load),
        (15, 0, Load),
    ],
    // Stores make the whole object need a writable region.
    &[
        (8, 3, Load),
        (0, 3, Store),
        (16, 2, StoreImmediate),
        (2, 3, Load),
        (21, 0, Store),
    ],
    // Below the pointer, in both orders.
    &[
        (-8, 3, Store),
        (-24, 3, StoreImmediate),
        (-16, 3, Load),
        (-9, 0, Load),
    ],
    // Offsets that need another form of the host instructions.
    &[
        (0, 0, Load),
        (257, 3, Load),
        (1001, 2, Load),
        (4089, 1, Store),
    ],
    // The longest object, and one byte more.
    &[(0, 3, Load), (4088, 3, Load), (8, 3, Load), (4089, 3, Load)],
    // An access with a check of its own between the fields.
    &[
        (0, 3, Load),
        (8, 3, Add),
        (4, 2, Load),
        (16, 3, Load),
        (3, 0, Load),
    ],
    // Two fields that no object covers.
    &[(0, 3, Load), (0x3000, 3, StoreImmediate)],
];

/// Distance of the second pointer to the object.
const DISTANCE: i16 = 16;

/// Programs that use `fields` through R1, or alternately through R1 and a
/// second pointer until a load replaces R1.
fn accesses(config: &EbpfConfig, fields: &[Field]) -> [Access; 2] {
    let moved = config.dialect == EbpfDialect::Solana(SbpfVersion::V2);
    let (loads, stores, immediates) = if moved {
        (
            [0x2c, 0x3c, 0x8c, 0x9c],
            [0x2f, 0x3f, 0x8f, 0x9f],
            [0x27, 0x37, 0x87, 0x97],
        )
    } else {
        (
            [0x71, 0x69, 0x61, 0x79],
            [0x73, 0x6b, 0x63, 0x7b],
            [0x72, 0x6a, 0x62, 0x7a],
        )
    };
    let slot = |opcode, dst, src, offset, imm| slot(config.endian, opcode, dst, src, offset, imm);
    [false, true].map(|two_pointers| {
        let mut program = Vec::new();
        if two_pointers {
            program.push(slot(0xbf, 2, 1, 0, 0));
            program.push(slot(0x07, 2, 0, 0, i32::from(DISTANCE)));
        }
        for (index, &(offset, size, how)) in fields.iter().enumerate() {
            let (base, offset) = if two_pointers && index % 2 == 1 {
                (2, offset - DISTANCE)
            } else {
                (1, offset)
            };
            program.push(match how {
                Load => slot(loads[size], 4 + index as u8, base, offset, 0),
                Add if config.dialect == EbpfDialect::Rfc9669 => slot(0xdb, base, 3, offset, 0),
                Store | Add => slot(stores[size], base, 3, offset, 0),
                StoreImmediate => slot(immediates[size], base, 0, offset, -0x5a5b_5c5e),
            });
        }
        if two_pointers {
            let (offset, size, _) = fields[0];
            program.push(slot(loads[size], 1, 1, offset, 0));
            program.push(slot(loads[size], 0, 2, offset - DISTANCE, 0));
        }
        program.push(slot(0x95, 0, 0, 0, 0));
        let program = program.concat();
        Access { program, base: 1 }
    })
}

/// Pointers that put the start and the end of each field near a boundary.
fn pointers(fields: &[Field], boundaries: &[u64]) -> Vec<u64> {
    let mut pointers = Vec::new();
    for (index, (offset, ..)) in fields.iter().enumerate() {
        // Neighbouring fields share most of their addresses.
        if index > 0 && offset.abs_diff(fields[index - 1].0) < 8 {
            continue;
        }
        let shifted: Vec<u64> = boundaries
            .iter()
            .map(|boundary| boundary.wrapping_sub(*offset as u64))
            .collect();
        pointers.extend(around(&shifted));
    }
    pointers
}

#[test]
fn objects_in_flat_memory() {
    const BYTES: usize = 0x6000;
    const TEXT: u64 = 0x2800;
    for (base, endian) in [
        (0, Endian::Little),
        (0x7_0000_1000, Endian::Little),
        (0x7_0000_1000, Endian::Big),
    ] {
        let config = EbpfConfig {
            endian,
            ..EbpfConfig::default()
        };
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
        for fields in OBJECTS {
            for access in accesses(&config, fields) {
                let text = base + TEXT;
                let end = text + access.program.len() as u64;
                let addresses = pointers(fields, &[base, text, end, base + BYTES as u64]);
                sweep(&config, text, &access, &addresses, new_memory, contents);
            }
        }
    }
}

#[test]
fn objects_in_segments_and_frames() {
    const STACK_BYTES: usize = 0x4000;
    const HEAP_BYTES: usize = 0x1803;
    for version in [SbpfVersion::V0, SbpfVersion::V2, SbpfVersion::V3] {
        let mut config = EbpfConfig::solana(version);
        let frame = config.stack_frame_size;
        let stack = filler(STACK_BYTES);
        // A gap as long as a frame follows each V0 frame.
        let frame_distance = match version {
            SbpfVersion::V0 => 2 * frame,
            _ => frame,
        };
        for fields in OBJECTS {
            for access in accesses(&config, fields) {
                let text = MM_BYTECODE_START;
                config.text_range = Some((text, text + access.program.len() as u64));
                let new_memory = |program: &[u8]| {
                    let rodata = if version.enable_lower_rodata_vaddr() {
                        0
                    } else {
                        MM_BYTECODE_START + 0x1_0000
                    };
                    let mut memory = SbpfMemoryMapping::new_solana_with_config(
                        &config,
                        program,
                        rodata,
                        &filler(0x1200),
                        STACK_BYTES,
                        HEAP_BYTES,
                        &filler(0x15),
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
                    let starts = [MM_STACK_START, MM_HEAP_START, MM_INPUT_START];
                    let slices = starts.map(|start| memory.region_slice(start).unwrap());
                    slices.concat()
                };
                let addresses = pointers(
                    fields,
                    &[
                        text,
                        text + access.program.len() as u64,
                        MM_STACK_START,
                        MM_STACK_START + frame,
                        MM_STACK_START + 2 * frame,
                        MM_STACK_START + 4 * frame,
                        MM_STACK_START + 7 * frame,
                        MM_HEAP_START,
                        MM_HEAP_START + HEAP_BYTES as u64,
                        MM_INPUT_START + 0x15,
                    ],
                );
                let native = sweep(&config, text, &access, &addresses, new_memory, contents);
                assert_eq!(native, 100, "{version:?}");
            }
        }
    }
}

#[test]
fn objects_in_gapped_frames_of_every_size() {
    const STACK_BYTES: usize = 0x1800;
    let text = MM_BYTECODE_START;
    // Frames shorter than an access, frame sizes around the widths of host
    // immediates, and the largest ones: the gap behind a frame of 2 GiB ends
    // the segment, and a frame of 4 GiB fills it.
    for frame_bits in [1, 3, 11, 12, 24, 25, 31, 32] {
        let frame = 1 << frame_bits;
        let config = EbpfConfig {
            stack_frame_size: frame,
            ..EbpfConfig::solana(SbpfVersion::V0)
        };
        let new_memory = |program: &[u8]| {
            let mut memory = SbpfMemoryMapping::new_solana_with_config(
                &config,
                program,
                MM_BYTECODE_START,
                &[],
                STACK_BYTES,
                0,
                &[],
            )
            .unwrap();
            let mut address = MM_STACK_START;
            for contents in filler(STACK_BYTES).chunks(frame as usize) {
                memory.write_bytes(address, contents).unwrap();
                address += 2 * frame;
            }
            memory
        };
        let contents =
            |memory: &mut SbpfMemoryMapping| memory.region_slice(MM_STACK_START).unwrap().to_vec();
        let last = STACK_BYTES as u64 - 1;
        let backing_end = MM_STACK_START + (last / frame) * 2 * frame + last % frame + 1;
        let boundaries = [
            MM_STACK_START,
            MM_STACK_START + 0x1000,
            MM_STACK_START + frame,
            MM_STACK_START + 2 * frame,
            backing_end,
        ];
        for fields in OBJECTS {
            for access in accesses(&config, fields) {
                let addresses = pointers(fields, &boundaries);
                let native = sweep(&config, text, &access, &addresses, new_memory, contents);
                assert_eq!(native, 100, "frames of {frame:#x} bytes");
            }
        }
    }
}

#[test]
fn objects_across_neighbouring_regions() {
    // Offsets in the heap segment and whether a program may store there.
    const REGIONS: [(u64, usize, bool); 6] = [
        (0, 0x1010, true),
        (0x1010, 0x1003, false),
        (0x2013, 0xd, true),
        (0x2020, 0x1000, true),
        (0x4000, 7, true),
        (0x4008, 0x20, false),
    ];
    let config = EbpfConfig::solana(SbpfVersion::V3);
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
    for fields in OBJECTS {
        let addresses = pointers(fields, ends.as_flattened());
        for access in accesses(&config, fields) {
            let text = MM_BYTECODE_START;
            let native = sweep(&config, text, &access, &addresses, new_memory, contents);
            assert_eq!(native, 100);
        }
    }
}
