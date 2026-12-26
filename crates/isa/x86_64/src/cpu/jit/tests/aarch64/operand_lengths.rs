//! The number of bytes that a memory operand has.
//!
//! Every encoding of the census with the operand `[rbx]` runs with this operand
//! at several distances from the end of the memory. The interpreter and native
//! code decode it separately. For each distance they have to agree whether the
//! instruction completes, and at which address it faults otherwise.
//!
//! `RAX_OPERAND_STRIDE` replaces the distance between two encodings that the test
//! runs. 1 takes all of them.

use std::collections::BTreeMap;

use super::super::census::encodings::{Map, generate};
use super::super::census::group;
use super::super::census::machine::{Direct, Machine, Mode};
use super::vectors::setting;
use super::{HLT, Stop, execute};

const DEFAULT_STRIDE: u64 = 61;

/// Bytes between RBX and the end of the memory.
fn distances() -> impl Iterator<Item = u64> {
    // The operands with more than 64 bytes belong to FNSTENV, FNSAVE, FXSAVE and
    // XSAVE.
    let long = [24, 28, 31, 32, 33, 48, 56, 63, 64, 65, 94, 108, 512, 576];
    (0..=17).chain(long)
}

/// Run the instruction at `pc` with `[rbx]` at `address`.
fn run(machine: &mut Machine, pc: u64, address: u64, native: bool) -> (Stop, u64) {
    machine.reset_cpu();
    machine.cpu.regs.rip = pc;
    machine.cpu.regs.rbx = address;
    let stop = execute(machine, 1, native);
    (stop, machine.cpu.regs.rip)
}

#[test]
fn memory_operands_have_the_same_length_in_native_code() {
    let stride = setting("RAX_OPERAND_STRIDE", DEFAULT_STRIDE).max(1) as usize;
    let mut scout = Machine::new(Mode::Long);
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let end = scout.memory_end();

    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    let mut lengths: BTreeMap<u64, usize> = BTreeMap::new();
    for map in Map::ALL {
        for encoding in generate(map, Mode::Long).into_iter().step_by(stride) {
            let length = match scout.step(&encoding) {
                Direct::Retired(length @ 1..=15) => length as usize,
                // A branch with an operand in memory.
                Direct::Retired(_) => encoding.len(),
                _ => continue,
            };
            let insn = &encoding[..length.min(encoding.len())];
            let code = [insn, &[HLT]].concat();
            let pc = native.load(&code);
            assert_eq!(direct.load(&code), pc);

            // The first distance at which the interpreter reaches all bytes.
            let mut complete = None;
            for distance in distances() {
                let address = end - distance;
                let [actual, expected] = [(&mut native, true), (&mut direct, false)]
                    .map(|(machine, native)| run(machine, pc, address, native));
                if actual != expected {
                    failures.entry(group(map, insn)).or_insert_with(|| {
                        format!(
                            "{insn:02x?} {distance} bytes in front of the end: native \
                             {actual:x?} interpreter {expected:x?}"
                        )
                    });
                }
                if expected.0.retired == 1 {
                    complete.get_or_insert(distance);
                }
            }
            // An instruction that completes at the end has another operand.
            if let Some(length @ 1..) = complete {
                *lengths.entry(length).or_default() += 1;
            }
        }
    }
    println!("[operand lengths] stride={stride} encodings by length: {lengths:?}");
    let list: Vec<String> = failures
        .iter()
        .map(|(group, example)| format!("{group}: {example}"))
        .collect();
    assert!(
        list.is_empty(),
        "{} groups:\n{}",
        list.len(),
        list.join("\n")
    );
    for length in [1, 2, 4, 8, 16, 32, 64] {
        assert!(lengths.contains_key(&length), "{length} {lengths:?}");
    }
}
