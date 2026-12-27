//! Register fields of VEX and EVEX prefixes: which values the interpreter and
//! the lifter accept, and the general registers R16 to R31 of APX as operands
//! of vector instructions.

use std::collections::{BTreeMap, BTreeSet};

use rax_model_x86_64::simd::register_fields::{evex_reg_is_general, evex_rm_is_general};
use rax_smir::ir::types::SourceArch;
use rax_smir::ir::{TrapKind, X86LiftMode};
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};

use super::census::differential::check_from;
use super::census::encodings::{Map, generate};
use super::census::machine::{Direct, Machine, Mode};

/// EVEX.B4, extends the base or a general register in ModRM.rm.
const B4: u8 = 0x08;
/// EVEX.R', inverted.
const R_PRIME: u8 = 0x10;
/// EVEX.X, inverted.
const X: u8 = 0x40;
/// EVEX.U, the inverted X4.
const U: u8 = 0x04;

fn encodings(map: Map, mode: Mode) -> BTreeSet<Vec<u8>> {
    generate(map, mode).into_iter().collect()
}

/// Whether the lifter translates `insn` to something other than #UD.
fn is_lifted(mode: Mode, insn: &[u8]) -> bool {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(match mode {
        Mode::Long => X86LiftMode::Mode64,
        Mode::Protected32 => X86LiftMode::Mode32,
        Mode::Real16 | Mode::Virtual8086 => X86LiftMode::Mode16,
    });
    let mut context = LiftContext::new(SourceArch::X86_64);
    lifter
        .lift_insn(0x1000, insn, &mut context)
        .is_ok_and(|lifted| {
            !matches!(
                lifted.control_flow,
                ControlFlow::Trap {
                    kind: TrapKind::InvalidOpcode
                }
            )
        })
}

/// Prefix payload index, inverted bits and name of every register field.
fn register_fields(mode: Mode, insn: &[u8], has_memory: bool) -> Vec<(usize, u8, &'static str)> {
    let mut fields = vec![(2, 0x08, "vvvv0"), (2, 0x40, "vvvv3")];
    if mode == Mode::Long {
        fields.extend([(1, 0x80, "R"), (1, X, "X")]);
        if !has_memory {
            fields.push((1, 0x20, "B"));
        }
    }
    if insn[0] == 0x62 {
        fields.extend([(3, 0x08, "V'"), (1, R_PRIME, "R'")]);
        if has_memory {
            fields.push((2, U, "X4"));
        } else {
            fields.push((1, B4, "B4"));
        }
    }
    fields
}

/// Change one field at a time in every VEX and EVEX instruction. Both decoders
/// have to agree whether the result exists.
fn assert_decoders_agree(mode: Mode) {
    let mut machine = Machine::new(mode);
    let mut failures: BTreeMap<String, String> = BTreeMap::new();
    let mut undefined = 0;
    let mut compared = 0;
    for insn in [Map::Vex, Map::Evex]
        .into_iter()
        .flat_map(|map| encodings(map, mode))
    {
        let modrm = insn[if insn[0] == 0x62 { 5 } else { 4 }];
        // A vector index can point outside of the operand data.
        if insn[0] == 0xC5 || modrm & 0xC7 == 4 {
            continue;
        }
        if !matches!(machine.step(&insn), Direct::Retired(_)) || !is_lifted(mode, &insn) {
            continue;
        }
        for (index, bit, name) in register_fields(mode, &insn, modrm >> 6 != 3) {
            let mut changed = insn.clone();
            changed[index] ^= bit;
            let exists = match machine.step(&changed) {
                Direct::Retired(_) => true,
                Direct::Undefined => false,
                Direct::Stops(_) | Direct::Missing(_) => continue,
            };
            compared += 1;
            undefined += usize::from(!exists);
            if exists != is_lifted(mode, &changed) {
                failures
                    .entry(format!("{name} {:02x?}", &changed[..insn.len().min(5)]))
                    .or_insert_with(|| format!("{changed:02x?} interpreter={exists}"));
            }
        }
    }
    println!(
        "[prefix-fields] {} compared={compared} undefined={undefined} failing={}",
        mode.name(),
        failures.len()
    );
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(undefined > 1000 && compared > 2 * undefined);
}

#[test]
fn both_decoders_agree_on_register_fields_in_64_bit_mode() {
    assert_decoders_agree(Mode::Long);
}

#[test]
fn both_decoders_agree_on_register_fields_in_32_bit_mode() {
    assert_decoders_agree(Mode::Protected32);
}

/// Compare native code with the interpreter and return the instruction count.
fn compare(instructions: &[Vec<u8>]) -> usize {
    let mut scout = Machine::new(Mode::Long);
    let mut native = Machine::new(Mode::Long);
    let mut direct = Machine::new(Mode::Long);
    let mut failures = Vec::new();
    let mut compared = 0;
    for insn in instructions {
        let Direct::Retired(length) = scout.step(insn) else {
            continue;
        };
        let insn = &insn[..length as usize];
        let index = |machine: &mut Machine, _| machine.cpu.regs.r17 = 0x40;
        let Some(found) = check_from(&mut native, &mut direct, insn, &index) else {
            continue;
        };
        compared += 1;
        if let Some(first) = found.first() {
            failures.push(format!("{insn:02x?} ({}) {first}", found.len()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    compared
}

#[test]
fn general_register_operands_reach_r31() {
    let mut instructions = Vec::new();
    for insn in encodings(Map::Evex, Mode::Long) {
        let (map, pp, opcode, modrm) = (insn[1] & 7, insn[2] & 3, insn[4], insn[5]);
        let mut extended = insn.clone();
        if evex_reg_is_general(map, pp, opcode) {
            extended[1] &= !R_PRIME;
        }
        if modrm >> 6 == 3 && evex_rm_is_general(map, pp, opcode) {
            extended[1] |= B4;
            // X does not extend a general register.
            extended[1] ^= X;
        }
        if extended != insn {
            instructions.push(extended);
        }
    }
    let compared = compare(&instructions);
    assert!(compared > 100, "{compared}");
}

#[test]
fn memory_operands_have_bases_and_indexes_above_r15() {
    /// `[r19 + r17]` with the ModRM.reg field of the instruction.
    const SIB: u8 = 0x0B;

    let mut seen = BTreeSet::new();
    let mut instructions = Vec::new();
    for insn in encodings(Map::Evex, Mode::Long) {
        let has_memory = insn[5] >> 6 != 3;
        let has_vector_index = insn[1] & 7 == 2 && insn[5] & 7 == 4;
        if !has_memory || has_vector_index || !seen.insert(insn[..5].to_vec()) {
            continue;
        }
        let mut extended = insn.clone();
        extended[1] |= B4 | X | 0x20;
        extended[2] &= !U;
        extended[5] = insn[5] & 0x38 | 4;
        extended.insert(6, SIB);
        instructions.push(extended);
    }
    let compared = compare(&instructions);
    assert!(compared > 1000, "{compared}");
}
