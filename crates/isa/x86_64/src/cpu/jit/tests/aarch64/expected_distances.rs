//! Loads that decide a branch and expect the host address of their operand.
//!
//! Only accesses do that which seldom are in the page of the last access through the
//! same register. The tests tell the CPU so, for one half of the random programs.
//!
//! The programs compare values from memory while their pointers move between pages
//! with different distances to the host memory. They run like those of
//! `page_loops.rs`, so that pages also change their frame between two slices.
//!
//! `RAX_DISTANCE_SEED` replaces the seed and `RAX_DISTANCE_PROGRAMS` the number of
//! programs.

use rax_smir::abi::aarch64::Aarch64GuestRegs;

use super::super::super::JitRegion;
use super::super::host::scatter_accesses;
use super::super::page_loops::{
    BASES, COUNT, Choices, INDEX, Operand, RAX, RDX, RSI, Totals, VALUES, access, compare,
    counted_loop, displacement, insn, move_register, registers, set_register,
};
use super::shared_lookups::{CODE, DATA, machines, start};
use super::{Pair, host_code, region_at_rip, setting};

const SEED: u64 = 0x6469_7374;
const PROGRAMS: u64 = 250;
/// RBX, RBP, RSI, R16. RSP and RBP never expect a distance.
const POINTERS: [u8; 4] = [BASES[0], BASES[1], BASES[2], BASES[4]];

/// Whether the region loads an expected distance.
fn expects_distances(region: &JitRegion) -> bool {
    let first = Aarch64GuestRegs::DISTANCES_OFFSET as u32 / 8;
    let slots = first..first + Aarch64GuestRegs::DISTANCES as u32;
    host_code(region)
        .iter()
        // LDR X<t>, [X28, #offset]
        .any(|word| word & 0xFFC0_03E0 == 0xF940_0380 && slots.contains(&(word >> 10 & 0xFFF)))
}

/// A comparison of the value of `operand`, with a load in front of it or not.
fn comparison(random: &mut Choices, operand: Operand) -> Vec<Vec<u8>> {
    let (value, other) = (random.pick(&VALUES), random.pick(&VALUES));
    let wide = random.one_in(2);
    match random.below(5) {
        // CMP [m], r and CMP r, [m]
        0 | 1 => {
            let opcode = random.pick(&[0x39, 0x3B]);
            vec![insn(None, wide, &[opcode], value, operand)]
        }
        // MOV and TEST
        2 => vec![
            insn(None, wide, &[0x8B], value, operand),
            registers(wide, &[0x85], value, value),
        ],
        // MOVZX or MOVSX and CMP
        3 => {
            let opcode = random.pick(&[0xB6, 0xB7, 0xBE, 0xBF]);
            vec![
                insn(None, wide, &[0x0F, opcode], value, operand),
                registers(wide, &[0x39], other, value),
            ]
        }
        // TEST [m], r8
        _ => vec![insn(None, false, &[0x84], value & 3, operand)],
    }
}

fn operand(random: &mut Choices) -> Operand {
    let base = random.pick(&POINTERS);
    Operand {
        index: random.one_in(4).then_some((INDEX, random.below(4) as u8)),
        ..Operand::at(base, displacement(random))
    }
}

/// A loop whose pointers move by whole pages, with branches between accesses.
fn search(random: &mut Choices) -> Vec<Vec<u8>> {
    let mut program = vec![
        set_register(INDEX, random.below(64) as u32),
        set_register(COUNT, 1 + random.below(300) as u32),
    ];
    let head = program.len();
    for _ in 0..2 + random.below(5) {
        // An address from memory, if the program has put a valid one there.
        if random.one_in(3) {
            let slot = Operand::at(random.pick(&POINTERS), 8 * random.below(8) as i32);
            let (value, pointer) = (random.pick(&POINTERS), random.pick(&POINTERS));
            program.push(insn(None, true, &[0x89], value, slot));
            program.push(insn(None, true, &[0x8B], pointer, slot));
        }
        let place = operand(random);
        program.extend(comparison(random, place));
        let place = operand(random);
        let skipped = access(random, place);
        let mut branch = vec![0x0F, 0x80 | random.pick(&[2, 3, 4, 5, 6, 8, 10, 12, 13])];
        branch.extend((skipped.len() as u32).to_le_bytes());
        program.push(branch);
        program.push(skipped);
        let step = random.pick(&[8, -8, 0x1000, -0x1000, 0x1000, -0x1000, 0x2000, 0x1008]);
        program.push(move_register(random.pick(&POINTERS), step));
    }
    program.push(registers(false, &[0xFF], 1, COUNT));
    let body: usize = program[head..].iter().map(Vec::len).sum();
    let mut back = vec![0x0F, 0x85];
    back.extend((-(body as i32 + 6)).to_le_bytes());
    program.push(back);
    program
}

#[test]
fn searches_in_several_pages_match_the_interpreter() {
    let seed = setting("RAX_DISTANCE_SEED", SEED);
    let count = setting("RAX_DISTANCE_PROGRAMS", PROGRAMS);
    let Totals {
        retired,
        complete,
        with_form,
    } = compare(seed, count, search, expects_distances);
    println!(
        "[expected distances] seed={seed} programs={count} complete={complete} \
         with expected distances={with_form} retired={retired}"
    );
    assert!(complete > count / 16, "{complete} programs ended");
    assert!(
        with_form > count * 3 / 8,
        "{with_form} programs with the form"
    );
    assert!(retired > 50 * count, "{retired} instructions");
}

/// A loop over `passes` values, which are in the page of RSI and `other` bytes
/// from there by turns. A branch depends on each.
fn alternate(other: u32, passes: u32) -> Vec<u8> {
    let mut toggle = registers(true, &[0x81], 6, RSI);
    toggle.extend(other.to_le_bytes());
    let body = [
        insn(None, true, &[0x8B], RAX, Operand::at(RSI, 0)), // mov rax, [rsi]
        registers(true, &[0x39], RDX, RAX),                  // cmp rax, rdx
        vec![0x72, 0x03],                                    // jb +3
        vec![0x49, 0xFF, 0xC0],                              // inc r8
        toggle,                                              // xor rsi, other
    ];
    counted_loop(&body, passes)
}

/// Start [`alternate`] with accesses that native code does not expect in the last page.
fn load_alternate(pair: &mut Pair, other: u32, passes: u32) {
    let code = alternate(other, passes);
    pair.native.cpu.jit_host.verify = false;
    scatter_accesses(&mut pair.native.cpu, CODE..CODE + code.len() as u64);
    pair.load(CODE, &code);
    pair.both(|machine| start(machine, CODE, DATA, 0));
    pair.both(|machine| machine.cpu.regs.rsi = DATA);
}

/// Native code counts the loads that expected another distance, and only them.
#[test]
fn wrong_distances_are_counted() {
    const PASSES: u32 = 100;
    // The second page has another frame, or the same distance as the first one.
    let programs = [
        ("two frames", 0x1000, 90..=100),
        ("one frame", 0x2000, 1..=1),
    ];
    for (name, other, expected) in programs {
        let mut pair = machines();
        load_alternate(&mut pair, other, PASSES);
        let region = region_at_rip(&mut pair.native.cpu).expect("the program has a region");
        assert!(expects_distances(&region), "{name}");
        let stop = pair.assert_agrees(1000, name);
        assert_eq!(stop.reason, "end", "{name}");
        let mistakes = pair.native.cpu.jit_distance_mistakes();
        assert!(expected.contains(&mistakes), "{name}: {mistakes}");
    }
}

/// The CPU compiles its regions again without expected distances if these are
/// wrong most of the time.
#[test]
fn a_cpu_with_many_mistakes_stops_expecting_distances() {
    const PASSES: u32 = 20_000;
    for (name, other, expected) in [("two frames", 0x1000, false), ("one frame", 0x2000, true)] {
        let mut pair = machines();
        load_alternate(&mut pair, other, PASSES);
        let stop = pair.assert_agrees(10 * u64::from(PASSES), name);
        assert_eq!(stop.reason, "end", "{name}");
        pair.native.cpu.regs.rip = CODE;
        let region = region_at_rip(&mut pair.native.cpu).expect("the program has a region");
        assert_eq!(expects_distances(&region), expected, "{name}");
    }
}
