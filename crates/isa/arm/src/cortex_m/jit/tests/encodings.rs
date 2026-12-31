//! Every encoding, against the interpreter.

use rax_model_arm::common::cpu::CpuExit;

use super::*;
use crate::cortex_m::execute::Fault;
use crate::cortex_m::jit::decode::{decode, is_wide};
use crate::cortex_m::jit::kind::{Exit, Features, Kind};
use crate::cortex_m::jit::plan::{Flow, flow};

/// One processor of each instruction set.
pub(super) const VARIANTS: [CortexMVariant; 3] = [
    CortexMVariant::CortexM0,
    CortexMVariant::CortexM3,
    CortexMVariant::CortexM4,
];

/// An instruction: a halfword, or two as `hw1 << 16 | hw2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Encoding {
    pub insn: u32,
    pub wide: bool,
}

impl Encoding {
    pub fn halfwords(self) -> Vec<u16> {
        if self.wide {
            wide(self.insn).to_vec()
        } else {
            vec![self.insn as u16]
        }
    }

    pub fn kind(self, address: u32, it: u32, variant: CortexMVariant) -> Kind {
        decode(self.insn, self.wide, address, it, features(variant)).kind
    }
}

pub(super) fn features(variant: CortexMVariant) -> Features {
    Features {
        thumb2: variant.has_thumb2(),
        dsp: variant.has_dsp(),
    }
}

pub(super) fn narrow_encodings() -> impl Iterator<Item = Encoding> {
    (0..=u16::MAX)
        .filter(|&half| !is_wide(half))
        .map(|half| Encoding {
            insn: half.into(),
            wide: false,
        })
}

/// A second halfword. Most encodings constrain its fields to a few values.
fn second_halfword(random: &mut Random) -> u32 {
    let mut half = random.next() & 0xFFFF;
    match random.below(8) {
        0..=2 => half |= 0xF000,
        3 => half &= 0x0FFF,
        _ => {}
    }
    match random.below(8) {
        0 => half |= 0x0F00,
        1 => half &= 0xFF0F,
        2 => half &= 0xFF1F,
        _ => {}
    }
    half
}

/// `samples` random encodings for every first halfword of a 32-bit
/// instruction.
pub(super) fn wide_encodings(
    random: &mut Random,
    samples: u32,
) -> impl Iterator<Item = Encoding> + '_ {
    (0xE800..=0xFFFFu32)
        .flat_map(move |hw1| (0..samples).map(move |_| hw1))
        .map(|hw1| Encoding {
            insn: hw1 << 16 | second_halfword(random),
            wide: true,
        })
}

/// The 32-bit encodings with every value of the fields that select an
/// operation, and a few values of those that hold registers and immediates.
pub(super) fn wide_operations() -> impl Iterator<Item = Encoding> {
    let encodings = |hw1: u32| {
        // Bits [15:12] hold a register except in the branches and system
        // instructions, and in the immediates that share their first halfword.
        let tops: &[u32] = if hw1 >> 11 == 0b11110 {
            &[0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        } else {
            &[0, 1, 9, 15]
        };
        tops.iter().flat_map(move |top| {
            (0..0x100u32).flat_map(move |middle| {
                // The first value makes aligned offsets, and the second repeats
                // Rn for the instructions that encode their operand twice.
                [4, hw1 & 0xF, 15].map(|low| Encoding {
                    insn: hw1 << 16 | top << 12 | middle << 4 | low,
                    wide: true,
                })
            })
        })
    };
    (0xE800..=0xFFFFu32)
        .filter(|hw1| matches!(hw1 & 0xF, 3 | 13 | 15))
        .flat_map(encodings)
}

/// Every special register and mask of MSR and MRS, the hints and the barriers.
pub(super) fn system_encodings() -> impl Iterator<Item = Encoding> {
    [0xF381_8000, 0xF3EF_8200, 0xF3AF_8000, 0xF3BF_8000]
        .into_iter()
        .flat_map(|base| (0..0x1000).map(move |low| base | low))
        .map(|insn| Encoding { insn, wide: true })
}

/// The interpreter and the decoder have to refuse the same encodings.
#[test]
fn undefined_encodings_agree() {
    let mut random = Random::new(0xDEC0DE);
    let mut wide: Vec<_> = wide_encodings(&mut random, 160).collect();
    wide.extend(system_encodings());
    let mut refused = 0;
    for variant in VARIANTS {
        let mut cpu = new_cpu(variant);
        cpu.jit = None;
        // Inside an IT block as the last instruction and as another one, with
        // a condition that holds, and outside.
        for it in [0, 0xE8, 0xE4] {
            for encoding in narrow_encodings().chain(wide.iter().copied()) {
                write_code(&mut cpu, CODE, &encoding.halfwords());
                randomize(&mut cpu, &mut random);
                cpu.set_pc(CODE.into());
                cpu.set_it_state(it);
                let result = cpu.execute_one();
                let kind = encoding.kind(CODE, it, variant);
                let undefined =
                    matches!(result, Err(Fault::Undefined(_) | Fault::NoCoprocessor(_)));
                // A PC load is UNPREDICTABLE when its address is not aligned.
                let expected = match kind {
                    Kind::LoadPc { .. } => undefined,
                    _ => kind == Kind::Exit(Exit::Undefined),
                };
                assert_eq!(
                    expected, undefined,
                    "{variant:?} {encoding:x?} in ITSTATE {it:#x}: {kind:?}, {result:?}"
                );
                match kind {
                    Kind::Exit(Exit::Breakpoint) => {
                        assert!(matches!(result, Ok(CpuExit::Breakpoint(_))));
                    }
                    Kind::Exit(Exit::Supervisor) => {
                        assert!(matches!(result, Ok(CpuExit::Svc(_))), "{result:?}");
                    }
                    Kind::Exit(Exit::Sleep) => assert_eq!(result, Ok(CpuExit::Wfi)),
                    _ => {}
                }
                refused += u32::from(undefined);
            }
        }
    }
    assert!(refused > 0);
}

/// Whether the next instruction in memory follows `kind`.
pub(super) fn is_straight(kind: &Kind) -> bool {
    flow(kind)
        == Flow {
            falls: true,
            target: None,
        }
        && !matches!(kind, Kind::It(_))
}

/// Runs `program` in both processors with ITSTATE `it`. After a fault it
/// continues at the next instruction with new registers.
#[track_caller]
fn run_program(pair: &mut Pair, random: &mut Random, program: &[Encoding], it: u32) {
    let mut code = Vec::new();
    let mut addresses = Vec::new();
    for encoding in program {
        addresses.push(CODE + 2 * code.len() as u32);
        code.extend(encoding.halfwords());
    }
    code.push(BKPT);
    pair.prepare(random, &code);
    let mut first = 0;
    while first < program.len() {
        pair.enter(addresses[first], it);
        let entries = stats(&pair.native).entries;
        // Longer than any region, also for branches into the random data.
        let progress = pair.run_described(600, || {
            format!("{:x?} from {first} in ITSTATE {it:#x}", program)
        });
        let kind = program[first].kind(addresses[first], it, pair.native.variant());
        let stats = stats(&pair.native);
        assert!(stats.entries > entries, "{kind:?} was interpreted");
        assert_eq!(stats.interpreted, 0, "{kind:?} and {program:x?}");
        let Some(stop) = progress.stop.filter(|stop| stop.result.is_err()) else {
            break;
        };
        let Some(faulted) = addresses.iter().position(|&address| address == stop.pc) else {
            break;
        };
        first = faulted + 1;
        pair.randomize(random);
    }
}

/// Runs `encodings`, those that do not change the control flow in programs of
/// several instructions.
fn run_encodings(
    variant: CortexMVariant,
    random: &mut Random,
    it: u32,
    encodings: impl Iterator<Item = Encoding>,
) {
    let mut pair = Pair::new(variant);
    let mut program = Vec::new();
    let length = match it {
        0 => 8,
        _ => 4 - it.trailing_zeros() as usize,
    };
    for encoding in encodings {
        let kind = encoding.kind(CODE, it, variant);
        if kind == Kind::Exit(Exit::Undefined) {
            continue;
        }
        if !is_straight(&kind) {
            run_program(&mut pair, random, &[encoding], it);
            continue;
        }
        program.push(encoding);
        if program.len() == length {
            run_program(&mut pair, random, &program, it);
            program.clear();
        }
    }
    run_program(&mut pair, random, &program, it);
    let stats = stats(&pair.native);
    println!("{variant:?}, ITSTATE {it:#x}: {stats:?}");
    assert!(stats.compiled > 0);
    assert_eq!(stats.failed, 0);
}

#[test]
fn narrow_encodings_execute_natively() {
    let mut random = Random::new(0x1616);
    for variant in [CortexMVariant::CortexM0, CortexMVariant::CortexM4] {
        run_encodings(variant, &mut random, 0, narrow_encodings());
    }
}

#[test]
fn narrow_encodings_execute_natively_in_it_blocks() {
    let mut random = Random::new(0x1617);
    // EQ and NE, for one instruction and for four with alternating conditions.
    for it in [0x08, 0x18, 0x0F, 0x15] {
        let first = random.below(8) as usize;
        run_encodings(
            CortexMVariant::CortexM4,
            &mut random,
            it,
            narrow_encodings().skip(first).step_by(8),
        );
    }
}

#[test]
fn wide_encodings_execute_natively() {
    let mut random = Random::new(0x3232);
    let encodings: Vec<_> = wide_encodings(&mut random, 12).collect();
    run_encodings(
        CortexMVariant::CortexM4,
        &mut random,
        0,
        encodings.iter().copied(),
    );
    for it in [0x18, 0x1D] {
        run_encodings(
            CortexMVariant::CortexM4,
            &mut random,
            it,
            encodings.iter().copied().step_by(8),
        );
    }
}
