//! Every encoding in a region against the interpreter.
use super::census::{TRAP, WITHOUT_CODE};
use super::runs::Machine;
use super::samples::{self, Sample};
use super::*;
use crate::{decode, execute};
use std::collections::BTreeSet;

/// A number of the given format with a boundary value in one of its fields.
fn boundary(random: &mut Random, exponent_bits: u32, fraction_bits: u32) -> u32 {
    let greatest = (1 << exponent_bits) - 1;
    let ones = (1u32 << fraction_bits) - 1;
    let any = random.next() as u32;
    let exponent = match random.below(6) {
        0 => 0,
        1 => 1,
        2 => greatest,
        3 => greatest - 1,
        4 => greatest / 2 + random.below(5) as u32 - 2,
        _ => any >> 8 & greatest,
    };
    let fraction = match random.below(6) {
        0 => 0,
        1 => 1,
        2 => ones,
        3 => ones / 2 + random.below(3) as u32,
        4 => 1 << random.below(fraction_bits.into()),
        _ => any & ones,
    };
    (any >> 31 << exponent_bits | exponent) << fraction_bits | fraction
}

/// Vector words with numbers of the formats that HVX has.
fn numbers(random: &mut Random) -> u32 {
    let mut halves = || boundary(random, 5, 10) | boundary(random, 5, 10) << 16;
    let halves = halves();
    match random.below(4) {
        0 | 1 => halves,
        2 => boundary(random, 8, 23),
        // The exponent of a QFloat number is in its low bits.
        _ => boundary(random, 8, 23).rotate_left(9),
    }
}

/// A word whose bytes or halfwords are at the limits of their ranges.
fn limits(random: &mut Random) -> u32 {
    const BYTES: [u8; 8] = [0, 1, 0x3f, 0x40, 0x7f, 0x80, 0x81, 0xff];
    const HALVES: [u16; 14] = [
        0, 1, 0x7f, 0x80, 0xff, 0x100, 0x3fff, 0x4000, 0x7fff, 0x8000, 0x8001, 0xff7f, 0xff80,
        0xffff,
    ];
    if random.below(2) == 0 {
        u32::from_le_bytes(std::array::from_fn(|_| BYTES[random.below(8) as usize]))
    } else {
        let mut half = || u32::from(HALVES[random.below(14) as usize]);
        half() | half() << 16
    }
}

/// Greatest number of further variants of an encoding, until one completes in
/// a region. Its operands can write a register twice, or have an address that
/// is unaligned or outside of the memory. DCZEROA needs 32-byte alignment,
/// which one variant in eight has.
const MORE_VARIANTS: u64 = 300;

/// Bits of the vector registers of the host, as far as it has them.
pub(super) const BLOCKS: [Option<u16>; 4] = [None, Some(128), Some(256), Some(512)];

/// Compare each packet with several operand assignments and register values.
/// Returns the names of the encodings that never completed in a region.
fn sweep(samples: &[Sample], variants: u64, seed: u64) -> BTreeSet<&'static str> {
    sweep_with(samples, variants, seed, |_, _| {})
}

/// The same with a change of the registers before every packet.
fn sweep_with(
    samples: &[Sample],
    variants: u64,
    seed: u64,
    change: impl FnMut(&mut Random, &mut HexagonRegisters),
) -> BTreeSet<&'static str> {
    sweep_as(Endianness::Little, samples, variants, seed, change)
}

/// The same for a processor with this order of the bytes.
fn sweep_as(
    endian: Endianness,
    samples: &[Sample],
    variants: u64,
    seed: u64,
    mut change: impl FnMut(&mut Random, &mut HexagonRegisters),
) -> BTreeSet<&'static str> {
    let ram = memory();
    let mut contents = Random(seed);
    let bytes: Vec<u8> = (0..RAM).map(|_| contents.next() as u8).collect();
    let mut callouts = BTreeSet::new();
    let mut verified = 0;
    for sample in samples {
        let mut native = 0;
        ram.write_slice(&bytes, GuestAddress(0)).unwrap();
        for variant in 0..variants + MORE_VARIANTS {
            if variant >= variants && native != 0 {
                break;
            }
            let mut random = Random(seed ^ (sample.opcode as u64) << 8 ^ variant);
            let words = match variant {
                0 | 1 => sample.words.clone(),
                _ => samples::vary(sample, &mut random),
            };
            load_as(&ram, CODE, &words, endian);
            let mut regs = registers(&mut random, variant & 1 == 0);
            change(&mut random, &mut regs);
            let mut cpu = cpu_as(&ram, HexagonIsa::V69, endian, &regs);
            cpu.jit.verify = true;
            cpu.jit.region_options.blocks = BLOCKS[variant as usize % BLOCKS.len()];
            // The interpreter reports faults and exits of the packet.
            let _ = cpu.step_regions(1);
            native += cpu.jit_stats().verified_packets;
        }
        verified += native;
        if native == 0 {
            callouts.insert(sample.name());
        }
    }
    println!(
        "[verify] seed={seed:#x} {endian:?} encodings={} variants={variants} native \
         packets={verified}",
        samples.len()
    );
    callouts
}

/// Put random instructions of one word in front of a random sample.
pub(super) fn group(samples: &[Sample], random: &mut Random) -> Vec<u32> {
    let mut pick = || {
        let sample = &samples[random.below(samples.len() as u64) as usize];
        samples::vary(sample, random)
    };
    let last = pick();
    let mut words = Vec::new();
    for _ in last.len()..4 {
        // Most instructions compete for the same slots.
        let word = match pick()[..] {
            [word] if word & 0xc000 != 0 => word & !0xc000 | 0x4000,
            _ => break,
        };
        words.push(word);
    }
    words.extend(last);
    words
}

/// Packets of several instructions. The vCPU refuses most of them, because
/// they need the same slot or write the same register.
fn sweep_groups(samples: &[Sample], packets: usize, seed: u64) -> u64 {
    let ram = memory();
    let mut random = Random(seed);
    let bytes: Vec<u8> = (0..RAM).map(|_| random.next() as u8).collect();
    ram.write_slice(&bytes, GuestAddress(0)).unwrap();
    let mut verified = 0;
    for packet in 0..packets {
        let words = group(samples, &mut random);
        load(&ram, CODE, &words);
        let regs = registers(&mut random, packet & 3 != 0);
        let mut cpu = cpu(&ram, HexagonIsa::V69, &regs);
        cpu.jit.verify = true;
        cpu.jit.region_options.blocks = BLOCKS[packet % BLOCKS.len()];
        // The interpreter reports invalid packets and faults.
        let _ = cpu.step_regions(1);
        verified += cpu.jit_stats().verified_packets;
    }
    println!("[verify] seed={seed:#x} random packets={packets} native={verified}");
    verified
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum File {
    General,
    Predicate,
    Vector,
    VectorPredicate,
}

/// General registers that the last word of a packet writes. The predicate of
/// the word can prevent it.
fn general_destinations(words: &[u32]) -> u32 {
    let (last, before) = words.split_last().expect("packet has a word");
    if last & 0xc000 == 0 {
        let halves = decode::decode_duplex(*last, HexagonIsa::V69);
        return halves.map_or(0, |(high, low)| {
            execute::destinations(&high.insn) | execute::destinations(&low.insn)
        });
    }
    // Words of class 0 extend an immediate.
    let extender = before.last().filter(|&&word| word >> 28 == 0).map(|_| 0);
    execute::destinations(&decode::decode(*last, extender, HexagonIsa::V69).insn)
}

/// The registers that the encoding under test writes.
fn destinations(sample: &Sample, words: &[u32]) -> Vec<(File, u32)> {
    let general = general_destinations(words);
    let general = (0..32).filter(|register| general >> register & 1 != 0);
    let mut written: Vec<_> = general.map(|register| (File::General, register)).collect();
    let vector = sample.name().starts_with("V6_");
    let last = words[words.len() - 1];
    for field in samples::fields(sample, last) {
        let file = match (field.letter, field.bits.len()) {
            (b'd' | b'e' | b'x' | b'y', 2) if vector => File::VectorPredicate,
            (b'd' | b'e' | b'x' | b'y', 2) => File::Predicate,
            (b'd' | b'x' | b'y', 5) if vector => File::Vector,
            _ => continue,
        };
        written.push((file, samples::gather(last, field.bits)));
    }
    written
}

/// Instructions that write a register, some of them with a predicate.
fn producer(file: File, register: u32, random: &mut Random) -> Vec<u32> {
    const COMPARE: u32 = 0xf202_4300; // P0 = cmp.eq(R2,R3)
    let predicate = (random.below(4) as u32) << 5;
    let mut words = match (file, random.below(5)) {
        (File::General, 0) => vec![0xf302_4300], // Rd = add(R2,R3)
        (File::General, 1) => vec![0xfb02_4300 | predicate], // if (Pu) Rd = add(R2,R3)
        (File::General, 2) => vec![0xfb02_4380 | predicate], // if (!Pu) Rd = add(R2,R3)
        (File::General, 3) => vec![COMPARE, 0xfb02_6300], // if (P0.new) Rd = add(R2,R3)
        (File::General, _) => vec![COMPARE, 0xfb02_6380], // if (!P0.new) Rd = add(R2,R3)
        (File::Predicate, _) => vec![COMPARE],
        (File::Vector, 0 | 1) => vec![0x1c22_41a0], // Vd = vand(V1,V2)
        (File::Vector, 2 | 3) => vec![0x1a00_4100 | predicate], // if (Ps) Vd = V1
        (File::Vector, _) => vec![0x1a20_4100 | predicate], // if (!Ps) Vd = V1
        (File::VectorPredicate, _) => vec![0x1f82_4100], // Qd = vcmp.eq(V1.b,V2.b)
    };
    *words.last_mut().expect("producer") |= register;
    words
}

/// `tableidx` with a field of no bits keeps the value of its register, but
/// still writes it.
#[test]
fn a_table_index_of_no_bits_writes_its_register() {
    let ram = memory();
    let mut random = Random(0x428a_2f98_d728_ae22);
    for form in 0..4 {
        // R5 = tableidx?(R18,#0,#14):raw
        let index = 0x8712_4e05 | form << 22;
        // { tableidx? ; R5 = add(R2,R3) }
        load(&ram, CODE, &[index, 0xf302_c305]);
        let mut cpu = cpu(&ram, HexagonIsa::V69, &registers(&mut random, true));
        // A budget of one packet is not enough to enter a longer block.
        cpu.jit.region_options.packets = 1;
        let result = cpu.step_regions(1);
        let conflict = matches!(result, Ok((1, Some(VcpuExit::Exception(0x1d)))));
        assert!(conflict, "{result:?} of form {form}");
        assert_eq!(cpu.jit_stats().regions, 1);
    }
    for form in 0..4 {
        // { R5 = tableidx?(R18,#0,#14):raw ; memw(R4+#0) = R5.new }
        load(&ram, CODE, &[0x8712_4e05 | form << 22, 0xa1a4_d200]);
        let regs = registers(&mut random, true);
        let mut cpu = cpu(&ram, HexagonIsa::V69, &regs);
        cpu.jit.verify = true;
        let result = cpu.step_regions(1);
        assert!(matches!(result, Ok((1, None))), "{result:?}");
        assert_eq!(cpu.jit_stats().verified_packets, 1, "form {form}");
        let stored: u32 = ram.read_obj(GuestAddress(regs.r[4].into())).unwrap();
        assert_eq!(u32::from_le(stored), regs.r[5]);
        assert_eq!(cpu.regs.r[5], regs.r[5]);
    }
}

/// A packet that writes a register twice raises an exception, even if one of
/// the values cannot differ from the old one. A false predicate prevents a
/// write, and two writes of a predicate are a conjunction.
#[test]
fn a_second_write_of_every_destination_equals_the_interpreter() {
    let ram = memory();
    let mut random = Random(0x5be0_cd19_137e_2179);
    let mut different = BTreeSet::new();
    let (mut exceptions, mut completed, mut native) = (0, 0, 0);
    let mut samples = samples::scalar();
    samples.extend(samples::hvx());
    for sample in samples {
        for variant in 0..8 {
            let mut words = samples::vary(&sample, &mut random);
            if variant < 2 {
                // Shifts and fields of no bits.
                let last = words.last_mut().expect("packet has a word");
                for field in samples::fields(&sample, *last) {
                    if matches!(field.letter, b'i' | b'I') {
                        *last = samples::scatter(*last, field.bits, 0);
                    }
                }
            }
            for (file, register) in destinations(&sample, &words) {
                let mut packet = producer(file, register, &mut random);
                packet.extend(&words);
                if packet.len() > 4 {
                    continue;
                }
                load(&ram, CODE, &packet);
                let mut regs = registers(&mut random, variant & 1 == 0);
                if variant & 2 == 0 {
                    regs.r[3] = regs.r[2];
                }
                let mut interpreter = cpu(&ram, HexagonIsa::V69, &regs);
                interpreter.jit.enabled = false;
                let expected = format!("{:?}", interpreter.step_regions(1));
                exceptions += u32::from(expected.contains("Exception(29)"));
                completed += u64::from(expected.starts_with("Ok((1, None"));
                let mut regions = cpu(&ram, HexagonIsa::V69, &regs);
                regions.jit.region_options.packets = 1;
                let result = format!("{:?}", regions.step_regions(1));
                native += regions.jit_stats().region_packets;
                let (a, b) = (&regions.regs, &interpreter.regs);
                let same = a.r == b.r && a.p == b.p && a.v == b.v && a.q == b.q;
                if result != expected || !same {
                    different.insert((sample.name(), format!("{file:?}"), expected, result));
                }
            }
        }
    }
    println!(
        "[verify] double writes: exceptions={exceptions} others completed={completed} \
         native={native}"
    );
    assert_eq!(different, BTreeSet::new());
    // Native code completes the others, except for some accesses and callouts.
    assert!(exceptions > 5000 && native * 100 > completed * 90);
}

#[test]
fn random_packets_equal_the_interpreter() {
    let mut samples = samples::scalar();
    let scalar = sweep_groups(&samples, 12_000, 0x2545_f491_4f6c_dd1d);
    assert!(scalar > 2000, "{scalar}");
    samples.extend(samples::hvx());
    let mixed = sweep_groups(&samples, 12_000, 0x9fb2_1c65_1e98_df25);
    assert!(mixed > 2000, "{mixed}");
}

#[test]
fn scalar_encodings_equal_the_interpreter() {
    let mut expected = BTreeSet::from(WITHOUT_CODE);
    expected.insert(TRAP);
    // V69 does not have the hinted jumps.
    expected.extend(["J2_callrh", "J2_jumprh"]);
    let callouts = sweep(&samples::scalar(), 12, 0x9e37_79b9_7f4a_7c15);
    assert_eq!(callouts, expected);
}

/// Words with two instructions. The samples have a constant in one half of
/// such a word. Many of these equal a trap, a return from an exception or a
/// locked access in all bits but the parse field, and many have accesses that
/// only the vCPU can execute.
#[test]
fn pairs_of_instructions_equal_the_interpreter() {
    const JUMP_TO_ITSELF: u32 = 0x5800_c000;
    const CASES: usize = 24_000;
    /// Instructions of a whole word, and the bits that they do not define.
    const OTHERS: [(u32, u32); 6] = [
        (0x5400_0000, 0x0000_1f1c), // trap0(#u8)
        (0x5480_0000, 0x001f_1f1c), // trap1(Rx,#u8)
        (0x57e0_0000, 0x001f_0f1f), // rte
        (0x9200_0000, 0x001f_171f), // memw_locked and memd_locked
        (0xa0a0_0000, 0x001f_3ff3), // memw_locked(Rs,Pd) = Rt
        (0xa0e0_0000, 0x001f_1ff3), // memd_locked(Rs,Pd) = Rtt
    ];
    for endian in [Endianness::Little, Endianness::Big] {
        let mut random = Random(0x59f1_11f1_b605_d019);
        let bytes: Vec<u8> = (0..RAM).map(|_| random.next() as u8).collect();
        let start = HexagonRegisters::default();
        let mut machines = [(); 2].map(|()| {
            let ram = memory();
            ram.write_slice(&bytes, GuestAddress(0)).unwrap();
            let cpu = cpu_as(&ram, HexagonIsa::V69, endian, &start);
            Machine {
                ram,
                cpu,
                events: Vec::new(),
            }
        });
        let (mut pairs, mut native, mut devices, mut faults) = (0, 0, 0, 0);
        for case in 0..CASES {
            let any = random.next() as u32 & !0xc000;
            let word = match random.below(2) {
                0 => any,
                _ => {
                    let (word, free) = OTHERS[random.below(OTHERS.len() as u64) as usize];
                    word | any & free
                }
            };
            if decode::decode_duplex(word, HexagonIsa::V69).is_none() {
                continue;
            }
            pairs += 1;
            let mut regs = registers(&mut random, true);
            for register in &mut regs.r {
                match random.below(6) {
                    0 | 1 => *register = 0xf000_0000 | *register & 0xffc,
                    2 => *register += random.below(8) as u32,
                    _ => {}
                }
            }
            let results = [false, true].map(|regions| {
                let machine = &mut machines[usize::from(regions)];
                load_as(&machine.ram, CODE, &[word, JUMP_TO_ITSELF], endian);
                machine.cpu = cpu_as(&machine.ram, HexagonIsa::V69, endian, &regs);
                machine.cpu.jit.enabled = regions;
                machine.events.clear();
                // A read of a device needs another step.
                let completed = machine.advance(3);
                (completed, machine.events.clone(), machine.state())
            });
            let [expected, actual] = &results;
            assert_eq!(actual, expected, "{word:#010x}, {endian:?}, {:x?}", regs.r);
            native += native_packets(&machines[1].cpu);
            devices += expected.1.len();
            faults += usize::from(!expected.0);
            if case % 1000 == 999 {
                let [expected, actual] = machines.each_ref().map(|machine| machine.memory(RAM));
                assert!(actual == expected, "memory after case {case}, {endian:?}");
            }
        }
        println!(
            "[verify] {endian:?} pairs={pairs} native packets={native} events={devices} \
             faults={faults}"
        );
        assert!(native > 5000 && devices > 1000 && faults > 1000);
    }
}

/// Almost every random mask selects only some bytes of an element.
#[test]
pub(super) fn vector_encodings_equal_the_interpreter() {
    let callouts = sweep(&samples::hvx(), 32, 0xd1b5_4a32_d192_ed03);
    assert_eq!(callouts, BTreeSet::new());
}

/// The same encodings are native as with little-endian data.
#[test]
fn big_endian_encodings_equal_the_interpreter() {
    let any = |_: &mut Random, _: &mut HexagonRegisters| {};
    let seed = 0x5a82_7999_6ed9_eba1;
    for samples in [samples::scalar(), samples::hvx()] {
        let little = sweep(&samples, 12, seed);
        let big = sweep_as(Endianness::Big, &samples, 12, seed, any);
        assert_eq!(big, little);
    }
}

/// `RAX_HEXAGON_SEED` holds the seed and the number of variants of every
/// encoding. There are a hundred times as many random packets.
#[test]
#[ignore = "takes a seed"]
fn encodings_with_another_seed_equal_the_interpreter() {
    let (seed, count) = chosen_seed();
    let mut samples = samples::scalar();
    samples.extend(samples::hvx());
    sweep_with(&samples, count, seed, |random, regs| {
        match random.below(3) {
            0 => regs.v.as_flattened_mut().fill_with(|| limits(random)),
            1 => regs.v.as_flattened_mut().fill_with(|| numbers(random)),
            _ => {}
        }
    });
    sweep_groups(&samples, 100 * count as usize, !seed);
}

/// Operands of gathers and scatters, whose elements can be behind the end of
/// their range or of the memory, unaligned, on two pages, and equal.
fn indexed(random: &mut Random, regs: &mut HexagonRegisters) {
    const LIMITS: [u32; 8] = [0, 3, 0xc, 0x7f, 0x7ff, 0x1000, 0x1_ffff, 0x7fff_ffff];
    let limit = LIMITS[random.below(8) as usize];
    let base = match random.below(8) {
        0 => RAM as u32 - random.below(0x2000) as u32,
        _ => DATA + random.below(0x4000) as u32,
    };
    regs.r = [base; 32];
    regs.c[6] = limit;
    regs.c[7] = limit;
    // Offsets of one word, or of one halfword each.
    let bytes = 4 - 2 * random.below(2) as u32;
    let reach = u64::from(limit) + 1 + random.below(1 + u64::from(limit) / 4);
    for word in regs.v.iter_mut().flatten() {
        *word = random.below(reach) as u32;
        if bytes == 2 {
            *word = *word & 0xffff | (random.below(reach) as u32) << 16;
        }
    }
    let mask = random.below(5);
    for word in regs.q.iter_mut().flatten() {
        let any = random.next() as u32;
        *word = match mask {
            0 => u32::MAX,
            1 => 0,
            2 => (any & 1) * 0xffff | (any >> 1 & 1) * 0xffff_0000,
            3 => (any & 1).wrapping_neg(),
            _ => any,
        };
    }
}

#[test]
fn gathers_and_scatters_equal_the_interpreter() {
    let mut samples = samples::hvx();
    samples.retain(|sample| {
        let name = sample.name();
        name.starts_with("V6_vgather") || name.starts_with("V6_vscatter")
    });
    assert_eq!(samples.len(), 15);
    let callouts = sweep_with(&samples, 1200, 0x3c6e_f372_fe94_f82b, indexed);
    assert_eq!(callouts, BTreeSet::new());
}

/// Another processor that uses the memory makes the additions of a scatter
/// atomic. The vCPU executes a scatter with an element behind the memory.
#[test]
fn atomic_additions_of_scatters_equal_the_interpreter() {
    const JUMP_TO_ITSELF: u32 = 0x5800_c000;
    let mut samples = samples::hvx();
    samples.retain(|sample| {
        let name = sample.name();
        name.starts_with("V6_vscatter") && name.ends_with("_add")
    });
    assert_eq!(samples.len(), 3);
    for sample in &samples {
        let mut native = 0;
        for variant in 0..300 {
            let mut random = Random(0xa54f_f53a_5f1d_36f1 ^ (sample.opcode as u64) << 8 ^ variant);
            let words = samples::vary(sample, &mut random);
            let mut regs = registers(&mut random, true);
            indexed(&mut random, &mut regs);
            let run = |regions: bool| {
                const PACKETS: u64 = 8;
                let ram = memory();
                load(&ram, CODE, &words);
                load(&ram, CODE + 4 * words.len() as u32, &[JUMP_TO_ITSELF]);
                let mut cpu = cpu(&ram, HexagonIsa::V69, &regs);
                let _peer = regions.then(|| self::cpu(&ram, HexagonIsa::V69, &regs));
                // The bare machine reports an address without memory as an
                // error.
                let mut end = "None".to_string();
                while cpu.instruction_count() < PACKETS && end == "None" {
                    let left = PACKETS - cpu.instruction_count();
                    end = if regions {
                        format!("{:?}", cpu.step_regions(left).map(|(_, exit)| exit))
                    } else {
                        format!("{:?}", cpu.step_packet_atomic())
                    };
                    end = end.replace("Ok(None)", "None");
                }
                let mut data = vec![0u8; RAM as usize];
                ram.read_slice(&mut data, GuestAddress(0)).unwrap();
                let is_native = cpu.jit_stats().region_callouts == 0;
                let packets = cpu.instruction_count();
                ((packets, end, cpu.regs.pc()), data, is_native)
            };
            let (expected, actual) = (run(false), run(true));
            let label = format!("{} {words:08x?}, variant {variant}", sample.name());
            assert_eq!(actual.0, expected.0, "{label}");
            assert!(actual.1 == expected.1, "memory after {label}");
            native += u32::from(actual.2);
        }
        println!("[verify] {}: native scatters {native}", sample.name());
        assert!(native > 200, "{}: {native}", sample.name());
    }
}

#[test]
fn narrow_lanes_at_the_limits_of_their_ranges_equal_the_interpreter() {
    let mut samples = samples::scalar();
    samples.extend(samples::hvx());
    samples.retain(|sample| sample.name() != TRAP && !WITHOUT_CODE.contains(&sample.name()));
    let callouts = sweep_with(&samples, 12, 0xbb67_ae85_84ca_a73b, |random, regs| {
        // Half of the packets keep their addresses.
        if random.below(2) == 0 {
            regs.r.fill_with(|| limits(random));
        }
        for word in regs.v.iter_mut().flatten() {
            *word = limits(random);
        }
    });
    // Some scalar accesses only got addresses without memory.
    let vectors = callouts.iter().find(|name| name.starts_with("V6_"));
    assert_eq!(vectors, None);
    assert!(callouts.len() < 10, "{callouts:?}");
}

#[test]
pub(super) fn vector_numbers_at_the_limits_of_their_formats_equal_the_interpreter() {
    const FORMATS: [&str; 3] = ["hf", "sf", "qf"];
    let mut samples = samples::hvx();
    samples.retain(|sample| FORMATS.iter().any(|format| sample.name().contains(format)));
    assert_eq!(samples.len(), 66);
    let callouts = sweep_with(&samples, 300, 0x6a09_e667_f3bc_c908, |random, regs| {
        for word in regs.v.iter_mut().flatten() {
            *word = numbers(random);
        }
    });
    assert_eq!(callouts, BTreeSet::new());
}
