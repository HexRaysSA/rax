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
//! A second line, for the guest `aarch64-vl256`, has the SVE instructions that the
//! interpreter implements for vectors of 256 bits. A third one, for the guest
//! `aarch64-afp`, has the instructions that depend on FPCR.{NEP, AH, FIZ}, while
//! these bits are set. It has a line for AArch64 hosts with FEAT_AFP, whose own
//! instructions follow these bits, and one for the host `aarch64-without-afp`. The
//! line for `aarch64-tags` has the loads and stores of allocation tags in a memory
//! that stores them, the one for `aarch64-streaming` the vector instructions that are
//! legal in streaming mode, and the one for `aarch64-cluster` the barriers and hints
//! of a CPU with a peer.
//!
//! `RAX_A64_CENSUS=1` lists every encoding that is not native.

use std::collections::{BTreeMap, BTreeSet};

use rax_model_arm::aarch64::alternate_controls::uses_alternate_controls;
use rax_model_arm::common::fp_access::is_streaming_instruction;

use super::encodings::Side;
use super::tags::{Route, add_tags};
use super::*;
use crate::aarch64::execute::math::FPCR_ALTERNATE;
use crate::aarch64::jit::compile::without_optimization;
use crate::aarch64::jit::plan::{Execution, Planner};
use crate::aarch64::jit::tags::accesses_tags;
use crate::aarch64::jit::tests::walker::{Encoding, Random, a64_encodings};
use crate::aarch64::jit::words::is_scalable;

/// Implemented words that decide the class of an encoding.
const WORDS_PER_ENCODING: usize = 24;
/// Words to try. Some patterns leave fields open that only one value is
/// allocated for.
const TRIES_PER_ENCODING: usize = 2000;
const SEED: u64 = 0xa64;
/// The address of the instruction after the one that is classified.
const NEXT: u64 = CODE + 4;

/// Encodings at which a region ends, with the reason, in ascending order.
const EXITS: &[(&str, &str)] = &[
    // DCPS1 to DCPS3 and HLT.
    (
        "aarch64_system_exceptions_debug_exception",
        "stops the CPU for the embedder",
    ),
    (
        "aarch64_system_exceptions_debug_halt",
        "stops the CPU for the embedder",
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

/// Native code for x86-64 calls a function of the CPU for an instruction for which
/// the host lacks an extension, for example `AESE`. That counts as `helper`, so
/// the number of callouts is the same on all hosts.
#[cfg(target_arch = "x86_64")]
fn host_is_complete() -> bool {
    true
}

/// Encodings that the interpreter does not implement, in the order of the walker.
const UNIMPLEMENTED: &[&str] = &[
    // UNDEFINED by definition, and outside of debug state.
    "aarch64_udf",
    "aarch64_branch_unconditional_dret",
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
    // As that of a machine, which has a kernel. An embedder that is the kernel of a
    // process handles its calls itself.
    side.cpu.jit.takes_exceptions = true;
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

/// The CPUs that the census has a line for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guest {
    Ordinary,
    /// Its vectors have 256 bits.
    Wide,
    /// FPCR sets FIZ, AH and NEP.
    Alternate,
    /// Its memory stores allocation tags.
    Tagged,
    /// It shares its memory with another CPU, which gets its broadcasts.
    Clustered,
    /// PSTATE.SM and PSTATE.ZA are set.
    Streaming,
}

impl Guest {
    fn name(self) -> &'static str {
        match self {
            Self::Ordinary => "aarch64",
            Self::Wide => "aarch64-vl256",
            Self::Alternate => "aarch64-afp",
            Self::Tagged => "aarch64-tags",
            Self::Clustered => "aarch64-cluster",
            Self::Streaming => "aarch64-streaming",
        }
    }

    fn side(self, jit: bool) -> Side {
        let mut side = side(jit);
        side.cpu.set_wide_vectors(self == Self::Wide);
        match self {
            Self::Tagged => {
                add_tags(&mut side.cpu, BTreeMap::new(), true, Route::Inline);
            }
            Self::Clustered => {
                let coherency = Arc::new(Aarch64ClusterCoherency::new(2));
                side.cpu.bind_cluster_coherency(coherency);
            }
            Self::Ordinary | Self::Wide | Self::Alternate | Self::Streaming => {}
        }
        side
    }

    fn prepare(self, side: &mut Side, word: u32, state: u64) {
        match self {
            Self::Ordinary | Self::Tagged | Self::Clustered => side.prepare(word, 1, state),
            Self::Wide => side.prepare_wide(word, 1, state),
            Self::Alternate => {
                side.prepare(word, 1, state);
                side.cpu.fpcr |= FPCR_ALTERNATE;
            }
            Self::Streaming => {
                side.prepare(word, 1, state);
                side.cpu.restore_streaming_state(3, [7; 16]);
            }
        }
    }

    /// Words to try for an encoding. Many vector encodings have no word that the
    /// interpreter has for vectors of 256 bits, or in streaming mode, and the others
    /// have many.
    fn tries(self) -> usize {
        match self {
            Self::Wide => TRIES_PER_ENCODING / 20,
            Self::Streaming => TRIES_PER_ENCODING / 50,
            _ => TRIES_PER_ENCODING,
        }
    }

    /// The bits of FPCR that the classes are for, which the others do not change.
    fn controls(self) -> u32 {
        if self == Self::Alternate {
            FPCR_ALTERNATE
        } else {
            0
        }
    }
}

/// The class of `word` for `side`, whose region is `word` and an addition, while
/// FPCR has only the bits `controls`.
fn classify(side: &mut Side, word: u32, controls: u32) -> Class {
    let cpu = &mut side.cpu;
    let fpcr = std::mem::replace(&mut cpu.fpcr, controls);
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
                match classify(&mut native, word, 0) {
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

fn host_name() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    if !rax_smir::lower::aarch64::host_has_afp() {
        return "aarch64-without-afp";
    }
    std::env::consts::ARCH
}

/// The classes of all encodings, each with its name and a word that has the class.
#[derive(Default)]
struct Survey {
    classes: BTreeMap<Class, Vec<(String, u32)>>,
    unimplemented: Vec<String>,
}

impl Survey {
    /// The names in `class`. Several encodings can have the same name.
    fn names(&self, class: Class) -> BTreeSet<&str> {
        let encodings = self.classes.get(&class).map_or(&[][..], Vec::as_slice);
        encodings.iter().map(|(name, _)| name.as_str()).collect()
    }

    /// Print the counts, and with `RAX_A64_CENSUS` the encodings and the words in
    /// `called_out`.
    fn print(&self, guest: &str, called_out: &BTreeSet<u32>) {
        let count = |class| self.classes.get(&class).map_or(0, Vec::len);
        let [native, helper, callout, exit, reject] = Class::ALL.map(count);
        println!(
            "[census] guest={guest} host={} total={} native={native} helper={helper} \
             callout={callout} exit={exit} reject={reject}",
            host_name(),
            native + helper + callout + exit + reject,
        );
        if std::env::var_os("RAX_A64_CENSUS").is_none() {
            return;
        }
        let others = self.classes.iter();
        for (class, encodings) in others.filter(|(class, _)| **class != Class::Native) {
            for (name, word) in encodings {
                println!("{class:?} {name} {word:#010x}");
            }
        }
        for word in called_out {
            println!("called out {word:#010x}");
        }
    }
}

/// Classify `encodings` on one CPU with native code and one without.
fn survey(guest: Guest, encodings: Vec<Encoding>) -> Survey {
    let mut native = guest.side(true);
    let mut direct = guest.side(false);
    let mut seeds = Random(SEED);
    let mut survey = Survey::default();
    let mut called_out = BTreeSet::new();
    for encoding in encodings {
        // The words of an encoding do not depend on what the interpreter
        // implements of the others.
        let mut random = Random(seeds.next());
        let special = encoding.special_words(&mut Random(seeds.next()));
        let special_words = special.len();
        let mut special = special.into_iter();
        let mut worst = None;
        let mut words = 0;
        for _ in 0..special_words + guest.tries() {
            let word = match special.next() {
                Some(word) => word,
                None if words >= WORDS_PER_ENCODING => break,
                None => encoding.word(&mut random),
            };
            if word == WFI && encoding.name != "wfi" {
                continue;
            }
            let state = random.next();
            guest.prepare(&mut direct, word, state);
            // Return from an exception to the next instruction at EL1h.
            direct.cpu.sysregs.el1.elr = NEXT;
            direct.cpu.sysregs.el1.spsr = 0x3c5;
            let implemented = is_implemented(&mut direct);
            // Exceptions, halts and system registers leave state behind. An
            // instruction that the interpreter lacks does not.
            let is_system = matches!(word >> 24, 0xd4 | 0xd5);
            if is_system || !matches!(direct.cpu.get_pc(), CODE | NEXT) {
                direct = guest.side(false);
            }
            if !implemented {
                continue;
            }
            words += 1;
            guest.prepare(&mut native, word, state);
            let class = classify(&mut native, word, guest.controls());
            if class == Class::Callout {
                called_out.insert(word);
            }
            if worst.is_none_or(|(worst, _)| class > worst) {
                worst = Some((class, word));
            }
        }
        match worst {
            Some((class, word)) => survey
                .classes
                .entry(class)
                .or_default()
                .push((encoding.name, word)),
            None => survey.unimplemented.push(encoding.name),
        }
    }
    survey.print(guest.name(), &called_out);
    survey
}

#[test]
fn every_implemented_instruction_runs_inside_a_region() {
    let mut encodings = a64_encodings();
    encodings.push(Encoding::exact("wfi", WFI));
    let survey = survey(Guest::Ordinary, encodings);
    let exits: BTreeSet<&str> = EXITS.iter().map(|(name, _)| *name).collect();
    assert_eq!(survey.names(Class::Reject), BTreeSet::new(), "rejected");
    assert_eq!(survey.names(Class::Exit), exits, "region ends");
    assert_eq!(survey.unimplemented, UNIMPLEMENTED, "not implemented");
    if host_is_complete() {
        let callouts = survey.names(Class::Callout);
        assert_eq!(callouts, BTreeSet::new(), "the interpreter runs");
    }
}

/// The SVE instructions that the interpreter has for vectors of 256 bits.
#[test]
fn every_instruction_for_wide_vectors_has_native_code() {
    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| is_scalable(encoding.word(&mut random)));
    let survey = survey(Guest::Wide, encodings);
    for class in [Class::Helper, Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
    let implemented = survey.classes[&Class::Native].len();
    assert!(implemented >= 70, "only {implemented} encodings");
}

/// The vector instructions that are legal in streaming mode, those of SME included.
#[test]
fn every_instruction_of_streaming_mode_runs_inside_a_region() {
    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| {
        let word = encoding.word(&mut random);
        // The groups of the vector instructions have bit 26 or are those of SVE.
        is_scalable(word) || word >> 26 & 0b11 == 0b11 || is_streaming_instruction(word)
    });
    let survey = survey(Guest::Streaming, encodings);
    for class in [Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
    let implemented = survey.classes[&Class::Native].len();
    assert!(implemented >= 700, "only {implemented} encodings");
}

/// Changes of the mode, and the instructions that use ZA.
#[test]
fn instructions_of_sme_have_native_code() {
    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| is_streaming_instruction(encoding.word(&mut random)));
    let survey = survey(Guest::Streaming, encodings);
    for class in [Class::Helper, Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
    let implemented = survey.classes[&Class::Native].len();
    assert!(implemented >= 9, "only {implemented} encodings");
}

/// Loads and stores of tags in a memory that has them.
#[test]
fn tag_accesses_have_native_code() {
    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| accesses_tags(encoding.word(&mut random)));
    let survey = survey(Guest::Tagged, encodings);
    for class in [Class::Helper, Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
    let implemented = survey.classes[&Class::Native].len();
    assert!(implemented >= 21, "only {implemented} encodings");
}

/// Barriers and the hints that use events, on a CPU that has a peer.
#[test]
fn barriers_and_events_of_a_cluster_do_without_the_decoder() {
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| encoding.name.starts_with("aarch64_system_"));
    let mut random = Random(SEED);
    let is_barrier_or_hint = |word| matches!(word & 0xffff_f01f, 0xd503_201f | 0xd503_301f);
    encodings.retain(|encoding| is_barrier_or_hint(encoding.word(&mut random)));
    let survey = survey(Guest::Clustered, encodings);
    for class in [Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
    assert!(!survey.classes[&Class::Helper].is_empty());
}

/// The instructions that depend on FIZ, AH or NEP in FPCR.
#[test]
fn instructions_that_follow_alternate_controls_do_without_the_decoder() {
    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| uses_alternate_controls(encoding.word(&mut random)));
    let survey = survey(Guest::Alternate, encodings);
    for class in [Class::Helper, Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
}

/// The same instructions on an AArch64 host without FEAT_AFP, whose instructions
/// do not follow these controls.
#[cfg(target_arch = "aarch64")]
#[test]
fn alternate_controls_do_not_need_a_host_with_them() {
    use rax_smir::lower::aarch64::without_afp_for_test;

    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| uses_alternate_controls(encoding.word(&mut random)));
    let survey = without_afp_for_test(|| survey(Guest::Alternate, encodings));
    for class in [Class::Helper, Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
}
