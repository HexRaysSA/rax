//! Packets that random programs almost never contain by chance: jumps through
//! registers, stack frames, services of the virtual machine, gathers and
//! scatters, words with two instructions, and changes of the code of other
//! packets.
use super::samples::{self, Sample};
use super::streams::{BASES, Guest, LINK, Packet, Pools, group};
use super::*;
use crate::hvm::mmu::AddressSpace;
use crate::hvm::trap_word;
use crate::{decode, opcode};

/// Holds the address of a packet, unless another packet writes it.
pub(super) const TARGET: usize = 28;
const STACK: u32 = 29;
const FRAME: u32 = 30;

/// Forms of `jumpr` and `callr` with their predicate operand at bit 8.
const JUMPS: [u32; 12] = [
    0x5280_c000, // jumpr Rs
    0x50a0_c000, // callr Rs
    0x5100_c000, // if (Pu) callr Rs
    0x5120_c000, // if (!Pu) callr Rs
    0x5340_c000, // if (Pu) jumpr:nt Rs
    0x5360_c000, // if (!Pu) jumpr:nt Rs
    0x5340_d000, // if (Pu) jumpr:t Rs
    0x5360_d000, // if (!Pu) jumpr:t Rs
    0x5280_c000,
    0x50a0_c000,
    0x5280_c000,
    0x50a0_c000,
];

/// Services with a result or an effect that leaves the event vectors, the
/// address space and the processor as they are.
const SERVICES: [u8; 14] = [0, 1, 3, 3, 4, 5, 10, 14, 15, 20, 21, 21, 22, 22];

fn jump(pools: &Pools, random: &mut Random) -> Packet {
    let word = JUMPS[random.below(JUMPS.len() as u64) as usize];
    let register = if random.below(4) == 0 { LINK } else { TARGET };
    let predicate = match word >> 24 {
        0x51 | 0x53 => random.below(4) as u32,
        _ => 0,
    };
    let last = vec![word | (register as u32) << 16 | predicate << 8];
    Packet {
        indirect: true,
        ..Packet::new(group(pools, last, random))
    }
}

/// `allocframe`, `deallocframe` or a return.
fn frame(random: &mut Random) -> Packet {
    let word = match random.below(5) {
        0 | 1 => 0xa080_c000 | STACK << 16 | random.below(16) as u32,
        2 => 0x9000_c000 | FRAME << 16 | FRAME,
        3 => 0x9600_c000 | FRAME << 16 | FRAME,
        // if (Pv) or if (!Pv), with or without a hint.
        _ => {
            let form = [0x1000, 0x3000][random.below(2) as usize];
            let predicate = random.below(4) as u32;
            0x9600_c000 | form | predicate << 8 | FRAME << 16 | FRAME
        }
    };
    Packet {
        indirect: true,
        ..Packet::new(vec![word])
    }
}

/// Replace all operands of a word of the opcode tables except those that
/// connect it to another word.
fn operands(word: u32, random: &mut Random) -> u32 {
    let fields = opcode::decode_word(word)
        .expect("word with operands")
        .fields;
    fields.iter().fold(word, |word, field| {
        let value = match field.letter {
            // The base register.
            b't' => BASES.start as u32 + random.below(BASES.len() as u64) as u32,
            _ => random.next() as u32,
        };
        samples::scatter(word, field.bits, value)
    })
}

/// A gather with the store of its result, or a scatter.
fn indexed(samples: &[Sample], random: &mut Random) -> Packet {
    let sample = &samples[random.below(samples.len() as u64) as usize];
    let mut words = sample.words.clone();
    words[0] = operands(words[0], random);
    if let [_, store] = &mut words[..] {
        let base = BASES.start as u32 + random.below(BASES.len() as u64) as u32;
        *store = *store & !(31 << 16) | base << 16;
    }
    Packet::new(words)
}

/// Any two instructions in one word.
fn pair(random: &mut Random) -> Packet {
    loop {
        let word = random.next() as u32 & !0xc000;
        if decode::decode_duplex(word, HexagonIsa::V69).is_some() {
            return Packet {
                // A return, or a jump to R31.
                indirect: true,
                ..Packet::new(vec![word])
            };
        }
    }
}

/// Copy one packet over another one through R14 and R15.
fn copy() -> [Packet; 4] {
    let address = || Packet {
        names_packet: true,
        // { R15 = add(PC,##0) }
        ..Packet::new(vec![0x0000_4000, 0x6a49_c00f])
    };
    [
        address(),
        // { R14 = memw(R15+#0) }
        Packet::new(vec![0x918f_c00e]),
        address(),
        // { memw(R15+#0) = R14 }
        Packet::new(vec![0xa18f_ce00]),
    ]
}

/// Address spaces of a virtual machine besides its first one. The vCPU keeps
/// fewer of them.
pub(super) const SPACES: u32 = 10;

pub(super) fn space(index: u32) -> AddressSpace {
    let root = 0xb000 + 0x2000 * index;
    if index < 7 {
        AddressSpace::Table(root)
    } else {
        AddressSpace::Linear(root)
    }
}

/// Write the tables of a space with entries for its first pages of 4 KiB.
pub(super) fn fill_space(
    ram: &GuestMemoryMmap,
    map: AddressSpace,
    entries: &[u32],
    endian: Endianness,
) {
    let load = |address, words: &[u32]| load_as(ram, address, words, endian);
    match map {
        AddressSpace::Bootstrap => {}
        AddressSpace::Table(root) => {
            load(root, &[root + 0x1000]);
            load(root + 0x1000, entries);
        }
        AddressSpace::Linear(root) => {
            // Two parts of a list, where the second one is a page behind the
            // first one.
            let mut parts = [Vec::new(), Vec::new()];
            for (page, &entry) in (0..).zip(entries).filter(|(_, entry)| **entry != 0) {
                let permissions = (entry & 0xe00) << 20 | (entry & 0x20) << 23;
                let cache = (entry >> 6 & 7) << 24;
                let part = usize::from(page % 2 == 0);
                parts[part].extend([permissions | cache | entry >> 12, page]);
            }
            parts[0].extend([root + 0x1000, 1 << 31]);
            parts[1].extend([0, 0]);
            load(root, &parts[0]);
            load(root + 0x1000, &parts[1]);
        }
    }
}

/// Continue in another address space of the virtual machine.
fn select_space(random: &mut Random) -> Vec<Packet> {
    let (root, kind) = match space(random.below(SPACES.into()) as u32) {
        AddressSpace::Linear(root) => (root, 0),
        AddressSpace::Table(root) => (root, 1),
        AddressSpace::Bootstrap => unreachable!("space without tables"),
    };
    vec![
        // { R0 = ##root }
        Packet::new(vec![0x0000_4000 | root >> 6, 0x7800_c000]),
        // { R1 = #kind }
        Packet::new(vec![0x7800_c001 | kind << 5]),
        // vmnewmap
        Packet::new(vec![trap_word(0, 11)]),
    ]
}

/// Words of `{ R15 = add(PC,##offset) }`.
pub(super) fn address(offset: u32) -> [u32; 2] {
    let upper = offset >> 6;
    let extender = 0x0000_4000 | (upper >> 14) << 16 | upper & 0x3fff;
    [extender, 0x6a49_c00f | (offset & 63) << 7]
}

/// Some packets in the order of their execution. Those that depend on random
/// operands still need the filter.
pub(super) fn packets(pools: &Pools, guest: Guest, random: &mut Random) -> (Vec<Packet>, bool) {
    match random.below(10) {
        8 | 9 => (vec![pair(random)], true),
        0 | 1 if !pools.indexed.is_empty() => (vec![indexed(&pools.indexed, random)], true),
        0..=2 => (vec![jump(pools, random)], true),
        3 | 4 => (vec![frame(random)], false),
        5 if guest == Guest::Virtual && random.below(2) == 0 => (select_space(random), false),
        5 | 6 if guest == Guest::Virtual => {
            let service = SERVICES[random.below(SERVICES.len() as u64) as usize];
            (vec![Packet::new(vec![trap_word(0, service)])], false)
        }
        _ => (copy().into(), false),
    }
}
