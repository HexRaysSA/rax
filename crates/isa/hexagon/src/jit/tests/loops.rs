//! Random hardware loops whose accesses move by constant steps. Native code
//! has a copy of such a loop without comparisons of pages, which it leaves in
//! front of the first iteration on another page and for the last one.
use super::blocks::{compare_program, jump};
use super::encodings::group;
use super::samples::{self, Sample};
use super::*;

const PAGE: u32 = 4096;
/// The base registers of all accesses are R16 to R19.
const BASE: u32 = 16;
/// The register with the iterations of the next loop.
const ITERATIONS: usize = 20;
const SET_COUNT: u32 = 0x6234_c001; // LC0 = R20
/// The first packet of the loop.
const HEAD: u32 = CODE + 4;
const NOP: u32 = 0x7f00_c000;

/// Size of a scalar access, as a shift, and its number in an instruction.
const LOADS: [(u32, u32); 6] = [
    (0, 0b1000),
    (0, 0b1001),
    (1, 0b1010),
    (1, 0b1011),
    (2, 0b1100),
    (3, 0b1110),
];
const STORES: [(u32, u32); 4] = [(0, 0b1000), (1, 0b1010), (2, 0b1100), (3, 0b1110)];

/// An access of one word. Most of them move their base register.
fn access(random: &mut Random, base: u32, vectors: bool) -> u32 {
    // Loads leave the amounts of vector operations as they are.
    let data = random.below(if vectors { 4 } else { 8 }) as u32;
    let field = |random: &mut Random, bits: u32| random.next() as u32 & ((1 << bits) - 1);
    let word = match random.below(if vectors { 12 } else { 8 }) {
        // Rd = mem(Rx++#s4)
        0 | 1 => {
            let (shift, size) = LOADS[random.below(6) as usize];
            let data = data & !u32::from(shift == 3);
            0x9a00_0000 | size << 21 | field(random, 4) << 5 | data
        }
        // mem(Rx++#s4) = Rt
        2 | 3 => {
            let (shift, size) = STORES[random.below(4) as usize];
            let data = data & !u32::from(shift == 3);
            0xaa00_0000 | size << 21 | data << 8 | field(random, 4) << 3
        }
        // Rd = mem(Rs+#s11), with an offset of at most seven units
        4 => {
            let (shift, size) = LOADS[random.below(6) as usize];
            let data = data & !u32::from(shift == 3);
            0x9000_0000 | size << 21 | field(random, 3) << 5 | data
        }
        // mem(Rs+#s11) = Rt
        5 => {
            let (shift, size) = STORES[random.below(4) as usize];
            let data = data & !u32::from(shift == 3);
            0xa000_0000 | size << 21 | data << 8 | field(random, 3)
        }
        // if (Pt) Rd = memw(Rs+#u6)
        6 => 0x4180_0000 | field(random, 2) << 11 | field(random, 3) << 5 | data,
        // if (Pv) memw(Rs+#u6) = Rt
        7 => 0x4080_0000 | data << 8 | field(random, 3) << 3 | field(random, 2),
        // Vd = vmem(Rx++#s3) and Vd = vmemu(Rx++#s3)
        8 | 9 => 0x2900_0000 | field(random, 3) << 8 | field(random, 1) * 0xe0 | data,
        // vmem(Rx++#s3) = Vs
        10 => 0x2920_0000 | field(random, 3) << 8 | data,
        // Vd = vmem(Rt+#s4)
        _ => 0x2800_0000 | field(random, 3) << 8 | data,
    };
    word | base << 16
}

/// A vector operation with an amount in one of the registers R4 to R7.
fn permutation(random: &mut Random) -> u32 {
    const PAIR: [u32; 2] = [
        0x1b00_e060, // Vdd = vshuff(Vu,Vv,Rt)
        0x1b00_e080, // Vdd = vdeal(Vu,Vv,Rt)
    ];
    const TWO: [u32; 3] = [
        0x1b00_c000, // Vd = valign(Vu,Vv,Rt)
        0x1b00_c020, // Vd = vlalign(Vu,Vv,Rt)
        0x1b00_c060, // Vd.h = vasr(Vu.w,Vv.w,Rt):sat
    ];
    const ONE: [u32; 4] = [
        0x19e0_e020, // vshuff(Vy,Vx,Rt)
        0x19e0_e040, // vdeal(Vy,Vx,Rt)
        0x1960_c020, // Vd = vror(Vu,Rt)
        0x1960_c0a0, // Vd.w = vasr(Vu.w,Rt)
    ];
    let [a, b, d] = [(); 3].map(|()| random.below(8) as u32);
    let word = match random.below(3) {
        0 => PAIR[random.below(2) as usize] | b << 19 | d & !1,
        1 => TWO[random.below(3) as usize] | b << 19 | d,
        _ => ONE[random.below(4) as usize] | d,
    };
    word | a << 8 | (4 + random.below(4) as u32) << 16
}

/// One packet with up to two accesses.
fn packet(samples: &[Sample], random: &mut Random, vectors: bool) -> Vec<u32> {
    if vectors && random.below(3) == 0 {
        let change = 0xb004_c004 | (random.below(4) as u32 * 0x1_0001) | 8 << 5;
        return match random.below(12) {
            0 => vec![change], // Rn = add(Rn,#8)
            1..6 => vec![permutation(random)],
            _ => {
                let base = BASE + random.below(4) as u32;
                let access = access(random, base, vectors);
                vec![permutation(random) & !0xc000 | 0x4000, access | 0xc000]
            }
        };
    }
    match random.below(60) {
        0..5 => return group(samples, random),
        // SA0, LC0 or USR of the running loop = R20 or R21
        5 => return vec![0x6235_c000],
        6 => return vec![SET_COUNT],
        7 => return vec![0x6235_c008],
        _ => {}
    }
    let mut words = Vec::new();
    match random.below(4) {
        // R6 += mpyi(R4,R5)
        0 => words.push(0xef04_4506),
        // R16 = add(R16,#s16)
        1 => {
            let step = random.below(0x2_0000) as u32;
            let step = [1, 4, 8, 64, 128, 0xfffc, 0xff80, step][random.below(8) as usize];
            let base = BASE + random.below(4) as u32;
            let high = (step >> 9 & 0x7f) << 21;
            words.push(0xb000_4000 | high | base << 16 | (step & 0x1ff) << 5 | base);
        }
        // P0 = cmp.gt(R1,R2)
        2 => words.push(0xf241_4200),
        _ => {}
    }
    let accesses = random.below(3).max(1 - words.len() as u64);
    for _ in 0..accesses {
        let base = BASE + random.below(4) as u32;
        words.push(access(random, base, vectors) | 0x4000);
    }
    let last = words.last_mut().expect("packet has a word");
    *last |= 0xc000;
    words
}

/// Mark the last packet of a loop. None if it has no place for this.
fn end_loop(mut words: Vec<u32>, both: bool) -> Option<Vec<u32>> {
    // A duplex has no parse bits to mark.
    if words[0] & 0xc000 == 0 || words.len() < 2 + usize::from(both) {
        words.insert(0, NOP);
    }
    if words.len() < 2 + usize::from(both) {
        words.insert(0, NOP);
    }
    if words.len() > 4 || both && words[1] & 0xc000 == 0 {
        return None;
    }
    for word in &mut words[..1 + usize::from(both)] {
        *word = *word & !0xc000 | 0x8000;
    }
    Some(words)
}

/// A loop that begins again behind its end.
fn program(samples: &[Sample], random: &mut Random, start: &HexagonRegisters) -> Vec<u32> {
    let ram = memory();
    // Whether the packet is valid and continues with the next one.
    let runs = |words: &[u32]| {
        load(&ram, CODE, words);
        let mut regs = start.clone();
        // An access of the first iteration can fault.
        for base in &mut regs.r[BASE as usize..][..4] {
            *base = DATA;
        }
        regs.c[1] = 0;
        regs.c[3] = 0;
        let mut cpu = cpu(&ram, HexagonIsa::V69, &regs);
        cpu.jit.enabled = false;
        matches!(cpu.step_insn(), Ok(None)) && cpu.current_pc() == u64::from(CODE) + bytes(words)
    };
    let vectors = random.below(4) == 0;
    let packets = 1 + random.below(5);
    let mut words = vec![SET_COUNT];
    let mut number = 1;
    while number <= packets {
        let mut packet = packet(samples, random, vectors);
        if number == packets {
            match end_loop(packet, random.below(8) == 0) {
                Some(end) => packet = end,
                None => continue,
            }
        }
        if runs(&packet) {
            words.extend(packet);
            number += 1;
        }
    }
    // Another amount than the one of the compiled code.
    match random.below(6) {
        0 if vectors => words.push(0xb004_c024), // R4 = add(R4,#1)
        1 if vectors => words.push(0x7800_d004), // R4 = #128
        _ => {}
    }
    words.push(jump(-4 * words.len() as i32));
    words
}

fn bytes(words: &[u32]) -> u64 {
    4 * words.len() as u64
}

/// Registers in front of the first iteration. The accesses begin near the end
/// of a page.
fn start(random: &mut Random) -> HexagonRegisters {
    let mut regs = registers(random, false);
    for base in &mut regs.r[BASE as usize..][..4] {
        // Accesses can move into the code or out of memory.
        let page = match random.below(16) {
            0 => CODE,
            1 => CODE + PAGE,
            2 => RAM as u32,
            _ => DATA + PAGE * random.below(16) as u32,
        };
        let distance = 8 * random.below(64) as u32;
        let edge = match random.below(2) {
            0 => page - distance,
            _ => page - PAGE + distance,
        };
        *base = edge + [0, random.below(8) as u32][usize::from(random.below(12) == 0)];
    }
    let counts = [0, 1, 2, 3, 4, 5, 9, 60, 700];
    let mut count = || counts[random.below(counts.len() as u64) as usize];
    regs.r[ITERATIONS] = count();
    regs.c[1] = count();
    // Another address leaves out the first packets of the next iterations.
    let mut head = || HEAD + [0, 4 * random.below(4) as u32][usize::from(random.below(6) == 0)];
    regs.c[0] = head();
    regs.r[ITERATIONS + 1] = head();
    regs.c[2] = HEAD;
    regs.c[8] &= !0x300;
    if random.below(4) == 0 {
        regs.c[8] |= random.below(4) as u32 * 0x100;
    }
    regs
}

fn compare_loops(programs: usize, seed: u64) {
    let samples = samples::scalar();
    let mut random = Random(seed);
    let data: Vec<u8> = (0..RAM).map(|_| random.next() as u8).collect();
    let mut totals = [0; 2];
    for number in 0..programs {
        let start = start(&mut random);
        let code = program(&samples, &mut random, &start);
        let longest = [30, 400][random.below(2) as usize];
        let slices: Vec<_> = (0..8).map(|_| 1 + random.below(longest)).collect();
        let label = format!("seed {seed:#x}, program {number}");
        let counts = compare_program(&code, &start, &data, &slices, &label);
        for (total, count) in totals.iter_mut().zip(counts) {
            *total += count;
        }
    }
    let [packets, native] = totals;
    println!("[verify] seed={seed:#x} loops={programs} packets={packets} native={native}");
    assert!(native * 100 / packets > 90, "{native} of {packets}");
}

#[test]
fn random_loops_equal_the_interpreter() {
    compare_loops(1500, 0xbb67_ae85_84ca_a73b);
}

/// `RAX_HEXAGON_SEED` holds the seed and the number of hundreds of loops.
#[test]
#[ignore = "takes a seed"]
fn random_loops_of_another_seed_equal_the_interpreter() {
    let (seed, count) = chosen_seed();
    compare_loops(100 * count as usize, seed);
}

/// A block has code for the amounts that its registers have at first, and
/// still works with others.
#[test]
fn permutations_with_every_amount_equal_the_interpreter() {
    let code = [
        jump(8),
        0x7065_c004, // { r4 = r5 }
        0x1b14_e360, // { v1:0 = vshuff(v3,v2,r4) }
        0x1b04_e184, // { v5:4 = vdeal(v1,v0,r4) }
        0x1b24_c506, // { v6 = valign(v5,v4,r4) }
        0x1b04_c627, // { v7 = vlalign(v6,v0,r4) }
        0x1964_c722, // { v2 = vror(v7,r4) }
        0x19e4_e123, // { vshuff(v1,v3,r4) }
        0x19e4_e541, // { vdeal(v5,v1,r4) }
        jump(-32),
    ];
    let mut random = Random(0x3c6e_f372_fe94_f82b);
    for amount in 0..128 {
        let mut start = registers(&mut random, false);
        start.r[4] = random.word() & !127 | amount;
        for later in [start.r[4], random.word()] {
            start.r[5] = later;
            let label = format!("amount {amount}, then {later:#x}");
            let slices = [9, 9, 5, 20];
            let [packets, native] = compare_program(&code, &start, &[], &slices, &label);
            assert!(native * 2 > packets, "{native} of {packets}, {label}");
        }
    }
}

/// Run a loop whose accesses begin at `base` until a fault or for `slices`
/// packets. The first iteration finds its page in the table, because two
/// packets in front of the loop have used it.
fn compare_loop(packets: &[&[u32]], base: u32, iterations: u32, slices: &[u64], label: &str) {
    const USE_PAGE: [u32; 2] = [
        0x9196_c001, // R1 = memw(R22+#0)
        0xa196_c100, // memw(R22+#0) = R1
    ];
    const HEAD: u32 = CODE + 12;
    let mut words = USE_PAGE.to_vec();
    words.push(SET_COUNT);
    let (last, others) = packets.split_last().expect("a loop has packets");
    others.iter().for_each(|packet| words.extend(*packet));
    words.extend(end_loop(last.to_vec(), false).expect("end of a loop"));
    words.push(jump(-4 * words.len() as i32));
    let mut regs = HexagonRegisters::default();
    for (number, register) in regs.r.iter_mut().enumerate() {
        *register = 0x0101_0101 * number as u32;
    }
    regs.r[BASE as usize] = base;
    regs.r[ITERATIONS] = iterations;
    regs.r[ITERATIONS + 1] = HEAD + 4;
    regs.r[22] = base - base % PAGE;
    regs.c[0] = HEAD;
    regs.set_pc(CODE);
    let label = format!("{label}, from {base:#x}, {iterations} iterations");
    let [packets, native] = compare_program(&words, &regs, &[], slices, &label);
    assert!(native + 8 > packets, "{native} of {packets}, {label}");
}

/// A post-increment load or store of `1 << shift` bytes at R16.
fn moving(store: bool, shift: u32, step: i32) -> u32 {
    let step = step as u32 & 15;
    match store {
        false => 0x9a10_c000 | (0b1000 | shift << 1) << 21 | step << 5 | 2,
        true => 0xaa10_c000 | (0b1000 | shift << 1) << 21 | 4 << 8 | step << 3,
    }
}

#[test]
fn a_loop_faults_in_the_iteration_that_leaves_the_memory() {
    for (store, shift) in [false, true]
        .into_iter()
        .flat_map(|store| (0..4).map(move |shift| (store, shift)))
    {
        for step in [1, 2, 7, -1, -3, -8] {
            for distance in [1, 2, 8, 30] {
                // The first access is so many units from the end of the memory.
                let base = match step {
                    1.. => RAM as u32 - (distance << shift),
                    _ => (distance - 1) << shift,
                };
                let words = [moving(store, shift, step)];
                let label = format!("{words:08x?}");
                compare_loop(&[&words], base, 500, &[600], &label);
                compare_loop(&[&words, &[NOP]], base, 500, &[600], &label);
                // An access behind it reaches further.
                let ahead = 0x9010_c003 | (0b1000 | shift << 1) << 21 | 1 << 5;
                let words = [words[0] & !0xc000 | 0x4000, ahead];
                let label = format!("{words:08x?}");
                compare_loop(&[&words], base, 500, &[3, 600], &label);
            }
        }
    }
}

#[test]
fn a_loop_faults_at_an_address_without_alignment() {
    let predicated = [
        0x4190_c022, // if (P0) R2 = memw(R16+#4)
        0x4090_c308, // if (P0) memw(R16+#4) = R3
    ];
    for shift in 1..4 {
        for low in 0..1 << shift {
            for word in [moving(false, shift, 1), moving(true, shift, 1)] {
                let label = format!("{word:08x}");
                compare_loop(&[&[word]], DATA + low, 9, &[60], &label);
                // One more access with another alignment.
                let byte = moving(false, 0, 1) & !0xc000 | 0x4000;
                compare_loop(&[&[byte], &[NOP]], DATA + low, 9, &[60], &label);
            }
        }
    }
    for step in [1, 2, 3, 4, 6] {
        // R16 = add(R16,#s16) behind an access at R16
        let add = 0xb010_c010 | step << 5;
        for word in [0x9190_c002, 0xa190_c200] {
            let label = format!("{word:08x}, step {step}");
            compare_loop(&[&[word], &[add]], DATA, 9, &[60], &label);
        }
    }
    for low in 0..4 {
        for word in predicated {
            // The predicate is false.
            compare_loop(&[&[word]], DATA + low, 9, &[60], &format!("{word:08x}"));
        }
    }
}

/// LC0 has no sign, and a loop also runs once if it is zero.
#[test]
fn a_loop_can_have_every_count() {
    const FIXED: u32 = 0x9190_c022; // R2 = memw(R16+#4)
    for iterations in [0, 1, 0x7fff_ffff, 0x8000_0000, 0x8000_0003, u32::MAX] {
        for word in [
            FIXED,
            moving(false, 2, 1),
            moving(true, 3, -1),
            moving(false, 0, 7),
            moving(true, 1, -8),
        ] {
            let label = format!("{word:08x}");
            for base in [DATA + 16, DATA + PAGE - 16] {
                compare_loop(&[&[word]], base, iterations, &[3000, 1, 50], &label);
                compare_loop(&[&[word], &[NOP]], base, iterations, &[7, 3000], &label);
            }
        }
    }
}

/// The stores of a loop move from the page in front of it over its own packets,
/// and then over the rest of this page. The new packets count in larger steps,
/// from the store on that brings them.
#[test]
fn a_loop_can_store_over_its_own_packets() {
    const COUNT: u32 = 0xb005_c025; // R5 = add(R5,#1)
    const FASTER: u32 = 0xb005_c065; // R5 = add(R5,#3)
    const SUM: u32 = 0xf306_c506; // R6 = add(R6,R5)
    // Copies from R17 to R16 in words, doublewords and vectors.
    let copies = [
        (4, 0x9b91_c022, 0xab90_c208),
        (8, 0x9bd1_c022, 0xabd0_c208),
        (128, 0x2911_c101, 0x2930_c101),
    ];
    for (size, load, store) in copies {
        for packets in [
            [load, store, COUNT, SUM],
            [load, COUNT, store, SUM],
            [COUNT, load, SUM, store],
        ] {
            let [others @ .., last] = packets;
            let mut words = vec![SET_COUNT];
            words.extend(others);
            words.extend(end_loop(vec![last], false).expect("end of a loop"));
            words.push(jump(-4 * words.len() as i32));
            for stores in [0, 1, 2, 3, 9, 32] {
                let first = CODE - stores * size;
                let mut data = vec![0; RAM];
                let source = |address: u32| DATA + (address - first);
                let mut set = |address: u32, word: u32| {
                    let at = source(address) as usize;
                    data[at..at + 4].copy_from_slice(&word.to_le_bytes());
                };
                for address in (first..CODE + 0x1000).step_by(4) {
                    set(address, NOP);
                }
                for (&word, address) in words.iter().zip((CODE..).step_by(4)) {
                    set(address, if word == COUNT { FASTER } else { word });
                }
                for iterations in [7, 50] {
                    let mut regs = HexagonRegisters::default();
                    (regs.r[16], regs.r[17]) = (first, DATA);
                    regs.r[ITERATIONS] = iterations;
                    regs.c[0] = HEAD;
                    regs.set_pc(CODE);
                    let label = format!("{stores} stores of {size} bytes, {iterations}");
                    let slices = [9, 4 * u64::from(stores), 3, 60, 1, 200];
                    let [packets, native] = compare_program(&words, &regs, &data, &slices, &label);
                    assert!(native * 3 > packets, "{native} of {packets}, {label}");
                }
            }
        }
    }
}

/// The results of one iteration are in host registers in the next one, also if
/// there are more of them than the region keeps in registers.
#[test]
fn a_loop_with_many_registers_equals_the_interpreter() {
    let sum = |to: usize, other: usize| {
        let (to, other) = (to as u32, other as u32);
        0xf300_4000 | to << 16 | other << 8 | to
    };
    let registers: Vec<usize> = (0..30).filter(|n| !(16..23).contains(n)).collect();
    for count in 1..=registers.len() {
        for distance in [1, 5, 11] {
            // Rn = add(Rn,Rm), where another packet writes Rm.
            let sums: Vec<_> = (0..count)
                .map(|n| sum(registers[n], registers[(n + distance) % count]))
                .collect();
            let mut packets: Vec<_> = sums.chunks(4).map(<[u32]>::to_vec).collect();
            for packet in &mut packets {
                *packet.last_mut().expect("packet has a word") |= 0xc000;
            }
            let packets: Vec<_> = packets.iter().map(Vec::as_slice).collect();
            let label = format!("{count} registers, distance {distance}");
            compare_loop(&packets, DATA, 40, &[70, 9, 150], &label);
        }
    }
}

/// What the end of a loop reads can change in the loop itself.
#[test]
fn a_loop_can_change_its_own_registers() {
    const LOAD: u32 = 0x9b90_c022; // R2 = memw(R16++#4)
    const COUNT: u32 = 0xb005_c025; // R5 = add(R5,#1)
    for write in [
        SET_COUNT,
        0x6235_c000, // SA0 = R21
        0x6235_c008, // USR = R21
        0x6235_c001, // LC0 = R21
    ] {
        for iterations in [1, 4, 5, 40] {
            for packets in [
                [&[LOAD][..], &[write], &[COUNT]],
                [&[write], &[LOAD], &[COUNT]],
                [&[LOAD], &[COUNT], &[write]],
            ] {
                let label = format!("{packets:08x?}");
                compare_loop(&packets, DATA, iterations, &[50, 7, 90], &label);
            }
        }
    }
}
