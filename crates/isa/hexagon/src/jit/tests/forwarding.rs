//! Loads that see the store in front of them in their packet.
use super::census::{Class, assert_not_valid, classify};
use super::runs::{Program, compare_with};
use super::stores::jump;
use super::*;
use rax_core::error::Error;
use vm_memory::GuestMemoryError;

/// Type fields of the stores, with the binary logarithm of their bytes: MEMB,
/// MEMH, MEMH of an upper half, MEMW and MEMD.
const STORES: [(u32, u32); 5] = [(0, 0), (2, 1), (3, 1), (4, 2), (6, 3)];
/// The same for MEMB, MEMUB, MEMH, MEMUH, MEMW and MEMD.
const LOADS: [(u32, u32); 6] = [(0, 0), (1, 0), (2, 1), (3, 1), (4, 2), (6, 3)];

/// Predicate of an access.
#[derive(Clone, Copy)]
enum When {
    Always,
    True,
    False,
}

const WHEN: [When; 3] = [When::Always, When::True, When::False];

/// `if (P0) mem(Rbase+#offset) = R7:6`, where the offset counts accesses.
fn store(kind: u32, when: When, base: u32, offset: u32) -> u32 {
    let common = kind << 21 | base << 16 | 0x4600;
    match when {
        When::Always => 0xa100_0000 | common | offset,
        When::True => 0x4000_0000 | common | offset << 3,
        When::False => 0x4400_0000 | common | offset << 3,
    }
}

/// `if (P1) R5:4 = mem(R0+#offset)` at the end of a packet.
fn load_behind(kind: u32, when: When, offset: u32) -> u32 {
    let common = kind << 21 | offset << 5 | 0xc004;
    match when {
        When::Always => 0x9100_0000 | common,
        When::True => 0x4100_0800 | common,
        When::False => 0x4500_0800 | common,
    }
}

/// { r7:6 = add(r7:6,r9:8) ; r11:10 = xor(r11:10,r5:4) }
///
/// Each packet stores another value, and no loaded value is lost.
const NEXT: [u32; 2] = [0xd306_48e6, 0xd3ea_c48a];

/// Run the packets in a loop with addresses in a few bytes of `area`.
fn compare_packets(
    label: &str,
    packets: &[[u32; 2]],
    [bytes, size]: [u32; 2],
    endian: Endianness,
    area: Area,
) {
    let mut code: Vec<u32> = (packets.iter())
        .flat_map(|packet| [*packet, NEXT].concat())
        .collect();
    code.push(jump(-(code.len() as i32)));
    let program = Program {
        endian,
        ram: 0x4_0000,
        longest: 400,
        ..Program::new(HexagonIsa::V68, &code)
    };
    let mut random = Random(0x6c62_272e_07bb_0142);
    let seeds: Vec<_> = (0..SLICES).map(|_| random.next()).collect();
    let mut peers = Vec::new();
    // A block that does not fit into the rest of a slice also needs the vCPU,
    // so these long programs run in regions of one packet.
    let alone = matches!(area, Area::BesideCode | Area::Reserved);
    let short = alone || packets.len() > 9;
    let (interpreter, regions) = compare_with(&program, SLICES, |slice, machine| {
        if slice == 0 {
            if area == Area::Shared {
                peers.push(cpu(&machine.ram, HexagonIsa::V68, &Default::default()));
            }
            if short {
                machine.cpu.jit.region_options.packets = 1;
            }
        }
        let random = &mut Random(seeds[slice]);
        let regs = &mut machine.cpu.regs;
        let fresh = registers(random, true);
        (regs.r, regs.p, regs.c[4]) = (fresh.r, fresh.p, fresh.c[4]);
        let near = 8 * random.below(12) as u32;
        let word = match area {
            Area::BesideCode => CODE + 0xf00 + near,
            _ => DATA + 0xfa0 + near,
        };
        let mut place = |bytes: u32| {
            let next = 8 * u32::from(random.below(4) == 0);
            word + next + bytes * random.below(8 / u64::from(bytes)) as u32
        };
        (regs.r[0], regs.r[1]) = (place(bytes), place(size));
        machine.cpu.monitor.clear();
        if area == Area::Reserved {
            machine.cpu.monitor.mark(word.into(), 8);
        }
    });
    let stats = regions.cpu.jit_stats();
    let label = format!("{label} in {area:?}: {stats:?}");
    assert_eq!(interpreter.events, [""; 0], "{label}");
    // The first limit inside of a block has no tail yet.
    let expected = if short { 0..=0 } else { 0..=1 };
    assert!(expected.contains(&stats.region_callouts), "{label}");
    assert_eq!(stats.served_accesses > 5, alone, "{label}");
}

const SLICES: usize = 24;

/// Memory of the accesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Area {
    /// Two pages of data.
    Plain,
    /// The same with another processor on the memory.
    Shared,
    /// The page of the code, where the vCPU has to learn of every store.
    BesideCode,
    /// Next to bytes that the processor has reserved, or in them.
    Reserved,
}

/// Compare all pairs of a store and a load, with and without predicates.
fn compare_pairs(endian: Endianness, area: Area) {
    for (kind, size) in STORES {
        for (other, bytes) in LOADS {
            let mut packets = Vec::new();
            for first in WHEN {
                for second in WHEN {
                    let store = store(kind, first, 1, 0) & !0xc000 | 0x4000;
                    packets.push([store, load_behind(other, second, 0)]);
                }
            }
            let label = format!("store {kind} and load {other} of {endian:?}");
            compare_packets(&label, &packets, [1 << bytes, 1 << size], endian, area);
        }
    }
}

#[test]
fn a_load_gets_the_bytes_of_the_store_in_front_of_it() {
    for endian in [Endianness::Little, Endianness::Big] {
        compare_pairs(endian, Area::Plain);
    }
}

#[test]
fn a_load_from_shared_memory_gets_the_bytes_of_the_store_in_front_of_it() {
    compare_pairs(Endianness::Little, Area::Shared);
}

/// The vCPU has copies of the memory for these packets.
#[test]
fn a_load_that_runs_alone_gets_the_bytes_of_the_store_in_front_of_it() {
    for endian in [Endianness::Little, Endianness::Big] {
        compare_pairs(endian, Area::BesideCode);
    }
    compare_pairs(Endianness::Little, Area::Reserved);
}

/// The compiler of the region knows how these accesses overlap.
#[test]
fn accesses_with_one_base_register_overlap_like_their_offsets() {
    for (kind, size) in STORES {
        for (other, bytes) in LOADS {
            let mut packets = Vec::new();
            for first in 0..8 >> size {
                for second in 0..16 >> bytes {
                    let store = store(kind, When::Always, 0, first) & !0xc000 | 0x4000;
                    packets.push([store, load_behind(other, When::Always, second)]);
                }
            }
            for endian in [Endianness::Little, Endianness::Big] {
                let label = format!("store {kind} and load {other} at offsets of {endian:?}");
                // The base register has the alignment of both.
                compare_packets(&label, &packets, [8, 8], endian, Area::Plain);
            }
        }
    }
}

/// Where the packet reads first. The memory of `code` ends before all data.
fn first_address(code: &Arc<GuestMemoryMmap>, words: &[u32], regs: &HexagonRegisters) -> u32 {
    load(code, CODE, words);
    let mut cpu = cpu(code, HexagonIsa::V69, regs);
    cpu.jit.enabled = false;
    match cpu.step_insn() {
        Err(Error::GuestMemory(GuestMemoryError::InvalidGuestAddress(address))) => address.0 as u32,
        _ => 0,
    }
}

/// Every addressing mode, extension and destination of a load. The store covers
/// the first byte of the load or is near it.
#[test]
fn a_load_of_every_kind_gets_the_bytes_of_the_store_in_front_of_it() {
    /// Base of the store.
    const BASE: usize = 28;
    /// These have to be alone in their packet or cannot follow a store.
    const OTHERS: [&str; 5] = ["_locked", "_aq", "_phys", "memop", "return"];
    /// Greatest number of packets with one encoding, until so many of them
    /// have loaded bytes of the store.
    const VARIANTS: usize = 600;
    const ENOUGH: usize = 4;
    let is_extender = |word: &u32| word >> 28 == 0;
    let ranges = [(GuestAddress(0), 2 * CODE as usize)];
    let code = Arc::new(GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap());
    let mut samples = samples::scalar();
    samples.retain(|sample| {
        let name = sample.name();
        name.starts_with("L") && !OTHERS.iter().any(|other| name.contains(other))
    });
    let mut random = Random(0x9159_015a_3070_dd17);
    let data: Vec<u8> = (0..RAM).map(|_| random.next() as u8).collect();
    let mut rare = Vec::new();
    for endian in [Endianness::Little, Endianness::Big] {
        let ram = memory();
        ram.write_slice(&data, GuestAddress(0)).unwrap();
        for sample in &samples {
            let mut forwarded = 0;
            for _ in 0..VARIANTS {
                if forwarded == ENOUGH {
                    break;
                }
                let mut words = samples::vary(sample, &mut random);
                for word in words.iter_mut().filter(|word| is_extender(word)) {
                    // Absolute addresses are in the data.
                    let upper = DATA >> 6;
                    *word = *word & 0xc000 | upper >> 14 << 16 | upper & 0x3fff;
                }
                let mut regs = registers(&mut random, true);
                if random.below(2) == 0 {
                    // The packet can compare them for its predicate.
                    regs.r[2] = regs.r[1];
                }
                let address = first_address(&code, &words, &regs);
                if !(DATA..RAM as u32 - 16).contains(&address) {
                    continue;
                }
                let (kind, size) = STORES[random.below(5) as usize];
                let when = WHEN[random.below(3) as usize];
                let offset = random.below(8) as u32;
                let target = address + random.below(10) as u32 - 1 >> size << size;
                regs.r[BASE] = target - (offset << size);
                if first_address(&code, &words, &regs) != address {
                    continue;
                }
                // An extender belongs to the word behind it.
                let extender = words.iter().position(is_extender);
                let store = store(kind, when, BASE as u32, offset) & !0xc000 | 0x4000;
                words.insert(extender.unwrap_or(words.len() - 1), store);

                load_as(&ram, CODE, &words, endian);
                let mut others = regs.clone();
                (others.r[6], others.r[7]) = (!regs.r[6], !regs.r[7]);
                // Whether the bytes of the store arrive in other registers. The
                // second run leaves the complement of them in memory.
                let results = [&regs, &others].map(|regs| {
                    let mut cpu = cpu_as(&ram, HexagonIsa::V69, endian, regs);
                    cpu.jit.enabled = false;
                    let completed = matches!(cpu.step_insn(), Ok(None));
                    (completed, cpu.regs)
                });
                let depends = results.iter().all(|(completed, _)| *completed)
                    && (0..32)
                        .filter(|n| ![6, 7].contains(n))
                        .any(|n| results[0].1.r[n] != results[1].1.r[n]);

                let mut cpu = cpu_as(&ram, HexagonIsa::V69, endian, &regs);
                cpu.jit.verify = true;
                let _ = cpu.step_regions(1);
                let verified = cpu.jit_stats().verified_packets == 1;
                assert!(verified || !depends, "{} {words:08x?}", sample.name());
                forwarded += usize::from(depends);
            }
            if forwarded < ENOUGH {
                rare.push((sample.name(), forwarded));
            }
        }
    }
    println!("[forwarding] kinds of loads={}", samples.len());
    assert_eq!(rare, []);
}

/// Native code forwards bytes only from a scalar store to a scalar load. Every
/// other instruction that reads memory cannot follow a store in its packet: the
/// decoder refuses memory operations, new-value stores and vector loads there.
#[test]
fn every_packet_that_begins_with_a_store_is_native_or_not_valid() {
    let mut random = Random(0xaf63_bd4c_8601_b7df);
    let mut samples = samples::scalar();
    samples.extend(samples::hvx());
    let (mut loads, mut native, mut invalid) = (0, 0, 0);
    for sample in samples.iter().filter(|sample| sample.since() <= 69) {
        for (kind, when) in [(0, When::True), (4, When::Always), (6, When::False)] {
            let first = store(kind, when, 1, 0) & !0xc000 | 0x4000;
            let words = [&[first], &sample.words[..]].concat();
            if words.len() > 4 {
                continue;
            }
            match classify(HexagonIsa::V69, &words).0 {
                Class::Native => {
                    native += 1;
                    loads += u32::from(sample.name().starts_with("L"));
                }
                _ => {
                    assert_not_valid(&words, &mut random);
                    invalid += 1;
                }
            }
        }
    }
    println!("[forwarding] native={native} of them loads={loads} not valid={invalid}");
    assert!(loads > 300 && invalid > 300);
    // { memw(r1+#0) = r6 ; memw(r0+#0) += r7 }
    // { memw(r1+#0) = r6 ; v0 = vmem(r0+#0) }
    // { r2 = add(r3,r4) ; memw(r1+#0) = r6 ; memw(r0+#0) = r2.new }
    let others: [&[u32]; 3] = [
        &[0xa181_4600, 0x3e40_c007],
        &[0xa181_4600, 0x2800_c000],
        &[0xf303_4402, 0xa181_4600, 0xa1a0_d200],
    ];
    for words in others {
        assert_not_valid(words, &mut random);
    }
}
