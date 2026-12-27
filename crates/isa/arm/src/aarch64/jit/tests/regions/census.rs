//! How a region executes each instruction that the interpreter implements.
//!
//! Every A64 encoding is sampled with fixed-seed operands on a CPU with all
//! implemented extensions. The class of an encoding is the worst class of its
//! words:
//! - `native`: native code. A slow path may call a helper.
//! - `helper`: native code that always calls a helper.
//! - `callout`: the interpreter runs the instruction and the region continues.
//! - `exit`: the region ends at the instruction.
//! - `reject`: a region with this instruction does not compile.
//!
//! The first three are those for the reset value of FPCR. Other values can need
//! the interpreter for more instructions, but regions have to compile for them.
//!
//! The interpreter runs most instructions of the class `callout` from the middle
//! of a block, see `jit/helper.rs`. A few others end their block.
//!
//! `RAX_A64_CENSUS=1` lists every encoding that is not native.

use std::collections::{BTreeMap, BTreeSet};

use super::encodings::Side;
use super::*;
use crate::aarch64::jit::compile::without_optimization;
use crate::aarch64::jit::plan::{Execution, Planner};
use crate::aarch64::jit::tests::walker::{Encoding, Random, a64_encodings};

/// Implemented words that decide the class of an encoding.
const WORDS_PER_ENCODING: usize = 24;
/// Words to try. Some patterns leave fields open that only one value is
/// allocated for.
const TRIES_PER_ENCODING: usize = 2000;
const SEED: u64 = 0xa64;

/// Encodings at which a region ends, with the reason, in ascending order.
const EXITS: &[(&str, &str)] = &[
    (
        "aarch64_branch_unconditional_dret",
        "outside of Debug state it takes an exception",
    ),
    (
        "aarch64_branch_unconditional_eret",
        "returns from an exception to another translation or execution mode",
    ),
    (
        "aarch64_system_exceptions_debug_breakpoint",
        "takes an exception",
    ),
    (
        "aarch64_system_exceptions_debug_exception",
        "outside of Debug state it takes an exception",
    ),
    ("aarch64_system_exceptions_debug_halt", "halts"),
    (
        "aarch64_system_exceptions_runtime_hvc",
        "takes an exception",
    ),
    (
        "aarch64_system_exceptions_runtime_smc",
        "takes an exception",
    ),
    (
        "aarch64_system_exceptions_runtime_svc",
        "takes an exception",
    ),
    ("wfi", "waits for an interrupt"),
];
/// One hint that ends a region. The patterns of the hint encodings cover all
/// hints, so it counts as an encoding of its own.
const WFI: u32 = 0xd503_207f;

/// Whether the host has the extensions whose instructions native code executes
/// in their original encoding. On a host with all of them, the interpreter runs no
/// instruction in the middle of a region. It runs those of the others.
#[cfg(target_arch = "aarch64")]
fn host_is_complete() -> bool {
    use std::arch::is_aarch64_feature_detected;

    is_aarch64_feature_detected!("aes")
        && is_aarch64_feature_detected!("bf16")
        && is_aarch64_feature_detected!("dotprod")
        && is_aarch64_feature_detected!("fcma")
        && is_aarch64_feature_detected!("fhm")
        && is_aarch64_feature_detected!("flagm")
        && is_aarch64_feature_detected!("fp16")
        && is_aarch64_feature_detected!("frintts")
        && is_aarch64_feature_detected!("i8mm")
        && is_aarch64_feature_detected!("jsconv")
        && is_aarch64_feature_detected!("lse")
        && is_aarch64_feature_detected!("pmull")
        && is_aarch64_feature_detected!("rcpc2")
        && is_aarch64_feature_detected!("rdm")
        && is_aarch64_feature_detected!("sha3")
}

/// Native code for x86-64 has the interpreter execute an instruction for which
/// the host lacks an extension, for example `SHA1C`. That counts as `helper`, so
/// the number of callouts is the same on all hosts.
#[cfg(target_arch = "x86_64")]
fn host_is_complete() -> bool {
    true
}

/// Encodings that the interpreter does not implement, in the order of the walker.
const UNIMPLEMENTED: &[&str] = &[
    // UNDEFINED by definition.
    "aarch64_udf",
    // FEAT_TME
    "TCANCEL_EX_exception",
    "TCOMMIT_only_barriers",
    "TSTART_BR_systemresult",
    "TTEST_BR_systemresult",
    // FEAT_F64MM needs vectors of at least 256 bits.
    "fmmla_z_zzz_d",
    "ld1rob_z_p_bi_u8",
    "ld1rob_z_p_br_contiguous",
    "ld1rod_z_p_bi_u64",
    "ld1rod_z_p_br_contiguous",
    "ld1roh_z_p_bi_u16",
    "ld1roh_z_p_br_contiguous",
    "ld1row_z_p_bi_u32",
    "ld1row_z_p_br_contiguous",
    "trn1_z_zz_q",
    "trn2_z_zz_q",
    "uzp1_z_zz_q",
    "uzp2_z_zz_q",
    "zip2_z_zz_q",
    "zip1_z_zz_q",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Class {
    Native,
    Helper,
    Callout,
    Exit,
    Reject,
}

impl Class {
    const ALL: [Self; 5] = [
        Self::Native,
        Self::Helper,
        Self::Callout,
        Self::Exit,
        Self::Reject,
    ];
}

fn side(jit: bool) -> Side {
    let mut side = Side::with_every_extension(Setup::at(1).sctlr, jit);
    // Without the API and APK bits, EL2 and EL3 trap the PAuth instructions.
    side.cpu.sysregs.hcr_el2 |= 3 << 40;
    side.cpu.sysregs.scr_el3 |= 3 << 16;
    side
}

/// Whether the interpreter implements the instruction that `side` is prepared
/// for. An access may fault, but an undefined instruction is not implemented, and
/// one that streaming mode does not permit is not either in that state.
fn is_implemented(side: &mut Side) -> bool {
    match side.cpu.step_system() {
        Ok(_) if took_exception(&side.cpu) => {
            !matches!(exception_class(&side.cpu), EC_UNKNOWN | EC_SME)
        }
        result => result.is_ok(),
    }
}

/// The class of `word` for `side`, whose region is `word` and an addition.
fn classify(side: &mut Side, word: u32) -> Class {
    let cpu = &mut side.cpu;
    let fpcr = std::mem::take(&mut cpu.fpcr);
    let planned = Planner::new(cpu).plan(CODE, word);
    cpu.fpcr = fpcr;
    let features = cpu.config.features;
    let class = match planned.execution {
        Execution::Native if planned.calls_interpreter(features) => Class::Callout,
        Execution::Native if planned.calls_helper() => Class::Helper,
        Execution::Native => Class::Native,
        Execution::Callout => Class::Callout,
        Execution::Exit => return Class::Exit,
    };
    if cpu.jit_compile_multi_block().is_some() {
        class
    } else {
        Class::Reject
    }
}

/// The lowerer must not rely on the optimizer to give an instruction a form that
/// it knows.
#[test]
fn no_instruction_needs_the_optimizer() {
    const WORDS: usize = 4;
    let mut native = side(true);
    let mut random = Random(SEED + 1);
    let mut compiled = 0;
    let mut rejected = Vec::new();
    without_optimization(|| {
        for encoding in a64_encodings() {
            for _ in 0..WORDS {
                let word = encoding.word(&mut random);
                native.prepare(word, 1, random.next());
                match classify(&mut native, word) {
                    Class::Exit => {}
                    Class::Reject => rejected.push(format!("{} {word:#010x}", encoding.name)),
                    _ => compiled += 1,
                }
            }
        }
    });
    assert_eq!(rejected, [""; 0]);
    assert!(compiled > 7000, "only {compiled} words have a region");
}

#[test]
fn every_implemented_instruction_runs_inside_a_region() {
    let mut native = side(true);
    let mut direct = side(false);
    let mut seeds = Random(SEED);
    let mut classes = BTreeMap::<Class, Vec<(String, u32)>>::new();
    let mut called_out = BTreeSet::new();
    let mut unimplemented = Vec::new();
    let mut encodings = a64_encodings();
    encodings.push(Encoding::exact("wfi", WFI));
    for encoding in encodings {
        // The words of an encoding do not depend on what the interpreter
        // implements of the others.
        let mut random = Random(seeds.next());
        let special = encoding.special_words(&mut Random(seeds.next()));
        let special_words = special.len();
        let mut special = special.into_iter();
        let mut worst = None;
        let mut words = 0;
        for _ in 0..special_words + TRIES_PER_ENCODING {
            let word = match special.next() {
                Some(word) => word,
                None if words >= WORDS_PER_ENCODING => break,
                None => encoding.word(&mut random),
            };
            if word == WFI && encoding.name != "wfi" {
                continue;
            }
            let state = random.next();
            direct.prepare(word, 1, state);
            // Return from an exception to the next instruction at EL1h.
            direct.cpu.sysregs.el1.elr = CODE + 4;
            direct.cpu.sysregs.el1.spsr = 0x3c5;
            let implemented = is_implemented(&mut direct);
            // Exceptions, halts and system registers leave state behind.
            let is_system = matches!(word >> 24, 0xd4 | 0xd5);
            if is_system || direct.cpu.get_pc() != CODE + 4 {
                direct = side(false);
            }
            if !implemented {
                continue;
            }
            words += 1;
            native.prepare(word, 1, state);
            let class = classify(&mut native, word);
            if class == Class::Callout {
                called_out.insert(word);
            }
            if worst.is_none_or(|(worst, _)| class > worst) {
                worst = Some((class, word));
            }
        }
        match worst {
            Some((class, word)) => classes
                .entry(class)
                .or_default()
                .push((encoding.name, word)),
            None => unimplemented.push(encoding.name),
        }
    }

    let count = |class| classes.get(&class).map_or(0, Vec::len);
    let [native, helper, callout, exit, reject] = Class::ALL.map(count);
    println!(
        "[census] guest=aarch64 host={} total={} native={native} helper={helper} \
         callout={callout} exit={exit} reject={reject}",
        std::env::consts::ARCH,
        native + helper + callout + exit + reject,
    );
    if std::env::var_os("RAX_A64_CENSUS").is_some() {
        for (class, encodings) in classes.iter().filter(|(class, _)| **class != Class::Native) {
            for (name, word) in encodings {
                println!("{class:?} {name} {word:#010x}");
            }
        }
        for word in called_out {
            println!("called out {word:#010x}");
        }
    }

    // Several encodings can have the same name.
    let names = |class| -> BTreeSet<&str> {
        let encodings = classes.get(&class).map_or(&[][..], Vec::as_slice);
        encodings.iter().map(|(name, _)| name.as_str()).collect()
    };
    let exits: BTreeSet<&str> = EXITS.iter().map(|(name, _)| *name).collect();
    assert_eq!(names(Class::Reject), BTreeSet::new(), "rejected");
    assert_eq!(names(Class::Exit), exits, "region ends");
    assert_eq!(unimplemented, UNIMPLEMENTED, "not implemented");
    if host_is_complete() {
        let callouts = names(Class::Callout);
        assert_eq!(callouts, BTreeSet::new(), "the interpreter runs");
    }
}
