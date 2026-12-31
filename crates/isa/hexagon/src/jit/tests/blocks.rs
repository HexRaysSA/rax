//! Random packets one behind the other in a loop. Native code keeps values in
//! host registers from one packet of a block to the next, and enters a block
//! again behind a packet of the vCPU or in the middle of it.
use super::encodings::{BLOCKS, group};
use super::runs::Machine;
use super::samples::{self, Sample};
use super::*;

const PACKETS: usize = 16;

/// A jump over this number of bytes.
pub(super) fn jump(distance: i32) -> u32 {
    let field = (distance >> 2) as u32 & 0x3f_ffff;
    0x5800_c000 | (field >> 13) << 16 | (field & 0x1fff) << 1
}

/// Packets that each continue with the next one if the first starts with these
/// registers.
fn sequence(samples: &[Sample], random: &mut Random, start: &HexagonRegisters) -> Vec<u32> {
    let ram = memory();
    let mut words = Vec::new();
    let mut regs = start.clone();
    let mut packets = 0;
    while packets < PACKETS {
        let packet = match random.below(3) {
            0 => group(samples, random),
            _ => {
                let sample = &samples[random.below(samples.len() as u64) as usize];
                samples::vary(sample, random)
            }
        };
        let at = CODE + 4 * words.len() as u32;
        load(&ram, at, &packet);
        regs.set_pc(at);
        let mut cpu = cpu(&ram, HexagonIsa::V69, &regs);
        cpu.jit.enabled = false;
        let next = u64::from(at) + 4 * packet.len() as u64;
        if matches!(cpu.step_insn(), Ok(None)) && cpu.current_pc() == next {
            regs = cpu.regs.clone();
            words.extend(packet);
            packets += 1;
        }
    }
    words
}

/// Run a program with the interpreter and in regions. Both stop behind each
/// slice of packets and are compared there. Returns the packets of all slices
/// and those that ran in regions.
pub(super) fn compare_program(
    code: &[u32],
    start: &HexagonRegisters,
    data: &[u8],
    slices: &[u64],
    program: &str,
) -> [u64; 2] {
    let mut machines = [false, true].map(|regions| {
        let ram = memory();
        ram.write_slice(data, GuestAddress(0)).unwrap();
        load(&ram, CODE, code);
        let mut cpu = cpu(&ram, HexagonIsa::V69, start);
        cpu.jit.enabled = regions;
        cpu.jit.region_options.blocks = BLOCKS[start.v[0][0] as usize % BLOCKS.len()];
        Machine {
            ram,
            cpu,
            events: Vec::new(),
        }
    });
    for (slice, &count) in slices.iter().enumerate() {
        let runs = machines.each_mut().map(|machine| machine.advance(count));
        let label = format!("{program}, slice {slice} of {slices:?}: {code:08x?}");
        let [expected, actual] = &machines;
        assert_eq!(actual.events, expected.events, "events, {label}");
        let states = machines.each_ref().map(Machine::state);
        let differences: Vec<_> = (states[0].0.iter().zip(&states[1].0).enumerate())
            .filter(|(_, (expected, actual))| expected != actual)
            .collect();
        assert_eq!(differences, [], "registers, {label}");
        assert_eq!(states[1].1, states[0].1, "packets, {label}");
        assert_eq!(runs[0], runs[1]);
        if !runs[0] {
            break;
        }
    }
    let [expected, actual] = machines.each_ref().map(|machine| machine.memory(RAM));
    assert!(actual == expected, "memory, {program}: {code:08x?}");
    let cpu = &machines[1].cpu;
    [cpu.instruction_count(), native_packets(cpu)]
}

fn compare_blocks(samples: &[Sample], programs: usize, seed: u64) -> u64 {
    let mut random = Random(seed);
    let data: Vec<u8> = (0..RAM).map(|_| random.next() as u8).collect();
    let mut totals = [0; 2];
    for program in 0..programs {
        let start = registers(&mut random, program % 4 != 0);
        let mut code = sequence(samples, &mut random, &start);
        code.push(jump(-4 * code.len() as i32));
        let slices: Vec<_> = (0..8).map(|_| 1 + random.below(40)).collect();
        let label = format!("seed {seed:#x}, program {program}");
        let counts = compare_program(&code, &start, &data, &slices, &label);
        for (total, count) in totals.iter_mut().zip(counts) {
            *total += count;
        }
    }
    let [packets, native] = totals;
    println!("[verify] seed={seed:#x} programs={programs} packets={packets} native={native}");
    native * 100 / packets
}

/// The code of a loop needs two regions, and the second one continues with the
/// first packets of the loop. Slices end in its block first and then in the
/// block of the first region.
#[test]
fn blocks_with_common_packets_have_tails_of_their_own() {
    let mut code = vec![0xb004_c024; 100]; // { r4 = add(r4,#1) }
    code.push(jump(-4 * code.len() as i32));
    let start = registers(&mut Random(0x510e_527f_ade6_82d1), false);
    let slices = [&[80, 101, 41, 30][..], &[101; 20]].concat();
    let data = vec![0; RAM];
    let [packets, native] = compare_program(&code, &start, &data, &slices, "two blocks");
    assert_eq!(packets, 2272);
    // The vCPU runs the rest of a slice until the tail of the block is hot.
    assert!(native > packets - 100, "{native} packets");
}

#[test]
fn random_blocks_equal_the_interpreter() {
    let mut samples = samples::scalar();
    let scalar = compare_blocks(&samples, 700, 0x3c6e_f372_fe94_f82b);
    assert!(scalar > 50, "{scalar} percent");
    samples.extend(samples::hvx());
    let mixed = compare_blocks(&samples, 300, 0xa54f_f53a_5f1d_36f1);
    assert!(mixed > 50, "{mixed} percent");
}

/// `RAX_HEXAGON_SEED` holds the seed and the number of hundreds of programs.
#[test]
#[ignore = "takes a seed"]
fn random_blocks_of_another_seed_equal_the_interpreter() {
    let (seed, count) = chosen_seed();
    let mut samples = samples::scalar();
    compare_blocks(&samples, 70 * count as usize, seed);
    samples.extend(samples::hvx());
    compare_blocks(&samples, 30 * count as usize, !seed);
}
