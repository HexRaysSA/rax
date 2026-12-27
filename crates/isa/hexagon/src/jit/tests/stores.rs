//! Stores to pages with code, also through another map of the memory, limits
//! inside of blocks, and scatters behind the store of their own packet.
use super::runs::{Engine, Program, compare_with, share};
use super::*;
use vm_memory::GuestRegionMmap;

/// `{ jump }` over this number of words.
pub(super) fn jump(words: i32) -> u32 {
    let offset = words as u32;
    0x5800_c000 | (offset >> 13 & 0x1ff) << 16 | (offset & 0x1fff) << 1
}

/// Data behind the code in the same page. R0 is the address of a word, and R8
/// that of the last double word of the page.
///
/// ```text
/// loop:
/// { r2 = add(r2,#1) ; memw(r0+#0) = r2.new }
/// { r4 = memw(r0+#0) }
/// { r5 = add(r5,r4) }
/// { memw(r0+#0) += #1 }
/// { memw(r0+#0) = r2 ; memw(r8+#0) = r5 }
/// { memd(r8+#0) = r3:2 }
/// { jump loop }
/// ```
const NEIGHBORS: &[u32] = &[
    0xb002_4022,
    0xa1a0_d200,
    0x9180_c004,
    0xf305_c405,
    0x3f40_c001,
    0xa180_4200,
    0xa188_c500,
    0xa1c8_c200,
    0x59ff_fff0,
];

#[test]
fn data_beside_code_is_stored_in_regions() {
    for isa in [HexagonIsa::V60, HexagonIsa::V68] {
        for packets in [64, 2] {
            let program = Program::new(isa, NEIGHBORS);
            let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
                machine.cpu.jit.region_options.packets = packets;
                if slice == 0 {
                    machine.cpu.regs.r[0] = CODE + 0x800;
                    machine.cpu.regs.r[8] = CODE + 0xff8;
                }
            });
            assert_eq!(interpreter.events, [""; 0]);
            let stores = 4 * u64::from(interpreter.registers().r[2]);
            let stats = regions.cpu.jit_stats();
            assert!(share(&regions) > 98, "{stats:?}");
            assert!(stats.marked_stores > stores * 9 / 10, "{stats:?}");
            // None of the stores drops a region.
            assert!(stats.regions < 12, "{stats:?}");
        }
    }
}

/// The address of a vector store is rounded down to the vector, which is code
/// here. The packet that it changes is the next one.
///
/// ```text
/// loop:
/// { v3 = v1 }
/// { v1 = v2 }
/// { v2 = v3 }
/// { vmem(r8+#0) = v1 }
/// { jump patch }
/// .org 0x100
/// patch:
/// { r3 = add(r3,#1) }                             // or { r3 = add(r3,#2) }
/// { jump loop }
/// ```
#[test]
fn a_vector_store_to_code_takes_effect_at_the_next_packet() {
    const PATCH: usize = 0x40;
    const ADD: [u32; 2] = [0xb003_c023, 0xb003_c043];
    let mut code = vec![0x1e03_e1e3, 0x1e03_e2e1, 0x1e03_e3e2, 0x2828_c001];
    code.push(jump(PATCH as i32 - 4));
    code.resize(PATCH, 0);
    let back = jump(-(PATCH as i32 + 1));
    code.extend([ADD[0], back]);
    let program = Program::new(HexagonIsa::V68, &code);
    let (interpreter, regions) = compare_with(&program, 24, |slice, machine| {
        if slice != 0 {
            return;
        }
        let regs = &mut machine.cpu.regs;
        regs.r[8] = CODE + 4 * PATCH as u32 + 0x13;
        for (vector, add) in [1, 2].into_iter().zip(ADD) {
            regs.v[vector][..2].copy_from_slice(&[add, back]);
        }
    });
    assert_eq!(interpreter.events, [""; 0]);
    let stats = regions.cpu.jit_stats();
    assert!(interpreter.registers().r[3] > 1000);
    assert!(stats.marked_stores > 100, "{stats:?}");
}

/// A program that writes code and then runs it, like a compiler in the guest.
/// Most of its stores change no region, because the new packet did not run
/// before.
///
/// ```text
/// loop:
/// { r2 = add(r2,#1) }
/// { r6 = and(r2,#255) }
/// { r9 = r10 }
/// { r7 = addasl(r0,r6,#3) }
/// { r9 = insert(r2,#7,#5) }                       // { r3 = add(r3,#n) }
/// { memw(r7+#0) = r9 }
/// { jumpr r7 }
/// ```
#[test]
fn new_code_in_a_page_with_regions_is_compiled_from_the_last_store() {
    const CODES: usize = 0x80;
    let mut code = vec![
        0xb002_c022,
        0x7602_dfe6,
        0x706a_c009,
        0xc406_c067,
        0x8f02_c7a9,
        0xa187_c900,
        0x5287_c000,
    ];
    code.resize(CODES, 0);
    for index in 0..256 {
        code.extend([0, jump(-(CODES as i32 + 2 * index + 1))]);
    }
    for packets in [64, 3] {
        let program = Program::new(HexagonIsa::V68, &code);
        let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
            machine.cpu.jit.region_options.packets = packets;
            if slice == 0 {
                machine.cpu.regs.r[0] = CODE + 4 * CODES as u32;
                machine.cpu.regs.r[10] = 0xb003_c003;
            }
        });
        assert_eq!(interpreter.events, [""; 0]);
        let stats = regions.cpu.jit_stats();
        assert!(stats.marked_stores > 1000, "{stats:?}");
        assert!(stats.regions > 200, "{stats:?}");
    }
}

/// A block of 40 packets and limits that end inside of it.
#[test]
fn limits_inside_of_a_block_stay_in_regions() {
    const PACKETS: u32 = 40;
    // { r1 = add(r1,#n) } or { r2 = add(r2,#n) }
    let mut code: Vec<u32> = (0..PACKETS)
        .map(|n| 0xb000_c000 | (n + 1) << 5 | (n % 2 + 1) * 0x1_0001)
        .collect();
    code.push(jump(-(PACKETS as i32)));
    let program = Program::new(HexagonIsa::V68, &code);
    for changes in [false, true] {
        let (_, regions) = compare_with(&program, 400, |slice, machine| {
            // The host changes a packet of the block and of its tail.
            if changes && slice % 100 == 99 {
                let index = 11 + slice as u32 / 100;
                let add = code[index as usize] ^ 0x700;
                load(&machine.ram, CODE + 4 * index, &[add]);
            }
        });
        let stats = regions.cpu.jit_stats();
        assert!((1..12).contains(&stats.tails), "{stats:?}");
        // The vCPU only executes packets that are still cold.
        let interpreted = regions.cpu.instruction_count() - stats.region_packets;
        assert!(interpreted < 1000, "{interpreted}, {stats:?}");
    }
}

/// Two elements of the scatter are at the address of the store.
///
/// ```text
/// loop:
/// { memw(r9+#0) = r2 ; vscatter(r9,m0,v3.w).w = v4 }
/// { v5 = vmem(r9+#0) }
/// { v6.w = vadd(v6.w,v5.w) }
/// { memw(r9+#0) = r2 ; vscatter(r9,m0,v3.w).w += v4 }
/// { v5 = vmem(r9+#0) }
/// { v6.w = vadd(v6.w,v5.w) }
/// { r2 = add(r2,#1) }
/// { jump loop }
/// ```
const SCATTERS: &[u32] = &[
    0xa189_4200,
    0x2f29_c304,
    0x2809_c005,
    0x1c45_c606,
    0xa189_4200,
    0x2f29_c384,
    0x2809_c005,
    0x1c45_c606,
    0xb002_c022,
    0x59ff_ffee,
];

#[test]
fn a_scatter_follows_the_store_of_its_packet() {
    let program = Program::new(HexagonIsa::V68, SCATTERS);
    let (interpreter, regions) = compare_with(&program, 40, |slice, machine| {
        if slice != 0 {
            return;
        }
        let regs = &mut machine.cpu.regs;
        regs.r[9] = DATA;
        regs.c[6] = 0x7ff;
        for index in 0..32 {
            regs.v[3][index] = [0, 4 * index as u32][index % 3 % 2];
            regs.v[4][index] = 0x0101_0101 * index as u32;
        }
    });
    assert_eq!(interpreter.events, [""; 0]);
    assert_ne!(interpreter.registers().v[6], [0; 32]);
    let stats = regions.cpu.jit_stats();
    assert!(share(&regions) > 98, "{stats:?}");
}

/// Two processors, whose memories only have the RAM with the programs in
/// common. The first one runs the reader, and the second one the writer.
///
/// ```text
/// reader:
/// { r0 = add(r0,#1) }
/// { isync }
/// { callr r16 }
/// { r2 = add(r2,r1) }
/// { jump reader }
/// function:
/// { r1 = add(r1,#1) }                             // or #3
/// { jumpr r31 }
/// writer:
/// { r3 = xor(r3,r4) }
/// { memw(r16+#0) = r3 }
/// { r0 = add(r0,#1) }
/// { jump writer }
/// ```
fn processors_with_two_maps(engine: Engine) -> [HexagonVcpu; 2] {
    const READER: [u32; 7] = [
        0xb000_c020,
        0x57c0_c002,
        0x50b0_c000,
        0xf302_c102,
        0x59ff_fff8,
        ADD_ONE,
        0x529f_c000,
    ];
    const WRITER: [u32; 4] = [0xf163_c403, 0xa190_c300, 0xb000_c020, 0x59ff_fffa];
    const ADD_ONE: u32 = 0xb001_c021;
    const ADD_THREE: u32 = 0xb001_c061;
    let region = |start, size| {
        Arc::new(GuestRegionMmap::from_range(GuestAddress(start), size, None).unwrap())
    };
    let ram = region(0, RAM);
    let own = region(2 * RAM as u64, 0x1000);
    let map = |regions| Arc::new(GuestMemoryMmap::<()>::from_arc_regions(regions).unwrap());
    let maps = [map(vec![Arc::clone(&ram)]), map(vec![ram, own])];
    load(&maps[0], CODE, &READER);
    load(&maps[0], CODE + 0x1000, &WRITER);
    let mut id = 0;
    maps.map(|memory| {
        let mut cpu = HexagonVcpu::new(id, memory, HexagonIsa::V68, Endianness::Little);
        cpu.jit.enabled = engine != Engine::Interpreter;
        cpu.jit.region_threshold = 2;
        let mut regs = HexagonRegisters::default();
        regs.set_pc(CODE + 0x1000 * id);
        regs.r[3] = ADD_ONE;
        regs.r[4] = ADD_ONE ^ ADD_THREE;
        regs.r[16] = CODE + 4 * 5;
        cpu.set_state(&CpuState::hexagon(regs)).unwrap();
        cpu.begin_regions();
        id += 1;
        cpu
    })
}

/// Both run by turns in one slice, in which nothing else can report a store.
#[test]
fn stores_through_another_map_are_seen_behind_an_isync() {
    let engines = [Engine::Interpreter, Engine::Regions];
    let mut machines = engines.map(processors_with_two_maps);
    let mut random = Random(0x7a3c_91d5_0f2e_6b48);
    for turn in 0..2000 {
        let packets = [1 + random.below(60), 1 + random.below(5)];
        for cpus in &mut machines {
            for (cpu, packets) in cpus.iter_mut().zip(packets) {
                assert!(cpu.shares_memory());
                let mut left = packets;
                while left != 0 {
                    let (steps, exit) = cpu.step_regions(left).unwrap();
                    assert!(exit.is_none(), "{exit:?}");
                    left -= steps;
                }
            }
        }
        let [interpreter, regions] = &machines;
        for (expected, cpu) in interpreter.iter().zip(regions) {
            assert_eq!(cpu.regs.r, expected.regs.r, "turn {turn} of {packets:?}");
            assert_eq!(cpu.regs.pc(), expected.regs.pc(), "turn {turn}");
        }
    }
    let [reader, writer] = &machines[1];
    let r = reader.regs.r;
    assert!(r[1] > r[0] * 3 / 2 && r[1] < r[0] * 5 / 2, "{r:?}");
    // Every store takes the region of the function away. A new one gets the
    // next stores to its page reported, which the vCPU of the writer does.
    for (cpu, share) in [(reader, 25), (writer, 70)] {
        let stats = cpu.jit_stats();
        let packets = cpu.instruction_count();
        assert!(stats.region_packets * 100 > packets * share, "{stats:?}");
    }
}

/// The packet also changes R2, which keeps its value.
///
/// ```text
/// loop:
/// { r2 = add(r2,#1) ; memw(r0+#0) = r2.new }
/// { r4 = memw(r0+#0) }
/// { jump loop }
/// ```
#[test]
fn a_misaligned_store_beside_code_faults_in_front_of_its_packet() {
    let code = [0xb002_4022, 0xa1a0_d200, 0x9180_c004, jump(-3)];
    let program = Program::new(HexagonIsa::V68, &code);
    let (interpreter, regions) = compare_with(&program, 12, |slice, machine| {
        machine.cpu.regs.r[0] = match slice {
            0..8 => CODE + 0x100,
            _ => CODE + 0xffd,
        };
    });
    assert_eq!(interpreter.events.len(), 1, "{:?}", interpreter.events);
    assert_ne!(regions.cpu.jit_stats().marked_stores, 0);
}
