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
//! host `aarch64-without-lse` has a line for the atomic instructions of FEAT_LSE, and
//! the host `aarch64-armv8.0` has no optional extension. The host `x86_64-sse4.2` has
//! no AVX and nothing that came with it or later, and `x86_64-nehalem` no AES-NI and
//! PCLMULQDQ either. The line for `aarch64-tags` has the loads and stores of allocation
//! tags in a memory that stores them, the one for `aarch64-streaming` the vector
//! instructions that are legal in streaming mode, and the one for `aarch64-cluster` the
//! barriers and hints of a CPU with a peer.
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

/// The instructions with BF16 numbers, which the runtime computes for an AArch64 host
/// without FEAT_BF16. The other extensions have replacements of base instructions.
#[cfg(target_arch = "aarch64")]
const BRAIN_FLOATS: [&str; 18] = [
    "BFCVTN_asimdmisc_4S",
    "BFDOT_asimdelem_E",
    "BFDOT_asimdsame2_D",
    "BFMMLA_asimdsame2_E",
    // `BFADD` to `BFMUL`, whose size field is that of bytes.
    "FADD_Z.P.ZZ__",
    "FADD_Z.ZZ__",
    "FMLA_Z.P.ZZZ__",
    "FMLS_Z.P.ZZZ__",
    "FMUL_Z.P.ZZ__",
    "FMUL_Z.ZZ__",
    "FSUB_Z.P.ZZ__",
    "FSUB_Z.ZZ__",
    "aarch64_float_convert_fp",
    "bfcvt_z_p_z_s2bf",
    "bfcvtnt_z_p_z_s2bf",
    "bfdot_z_zzz_",
    "bfdot_z_zzzi_",
    "bfmmla_z_zzz_",
];

/// The instructions that depend on FIZ, AH or NEP and need a function of the runtime
/// on this host.
fn computed_by_runtime() -> BTreeSet<&'static str> {
    #[cfg(target_arch = "aarch64")]
    {
        use rax_core::extensions::aarch64::{Extensions, host};
        if !host().contains(Extensions::BF16) {
            return BRAIN_FLOATS.into();
        }
    }
    BTreeSet::new()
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
    {
        use rax_core::extensions::aarch64::{Extensions, hidden};
        if hidden().contains(Extensions::OPTIONAL) {
            return "aarch64-armv8.0";
        }
    }
    #[cfg(target_arch = "aarch64")]
    if !rax_smir::lower::aarch64::host_has_afp() {
        return "aarch64-without-afp";
    }
    #[cfg(target_arch = "aarch64")]
    if rax_smir::lower::aarch64::hides_lse() {
        return "aarch64-without-lse";
    }
    #[cfg(target_arch = "x86_64")]
    {
        use rax_core::extensions::x86_64::{Extensions, hidden};
        if hidden().contains(Extensions::SSE42) {
            return "x86_64-sse2";
        }
        if hidden().contains(Extensions::AVX2 | Extensions::AES) {
            return "x86_64-nehalem";
        }
        if hidden().contains(Extensions::AVX2) {
            return "x86_64-sse4.2";
        }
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
    let callouts = survey.names(Class::Callout);
    assert_eq!(callouts, BTreeSet::new(), "the interpreter runs");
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

/// The encodings of vector instructions, and those of SME.
fn streaming_encodings() -> Vec<Encoding> {
    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| {
        let word = encoding.word(&mut random);
        // The groups of the vector instructions have bit 26 or are those of SVE.
        is_scalable(word) || word >> 26 & 0b11 == 0b11 || is_streaming_instruction(word)
    });
    encodings
}

/// The encodings that depend on FIZ, AH or NEP in FPCR.
fn alternate_encodings() -> Vec<Encoding> {
    let mut random = Random(SEED);
    let mut encodings = a64_encodings();
    encodings.retain(|encoding| uses_alternate_controls(encoding.word(&mut random)));
    encodings
}

/// The vector instructions that are legal in streaming mode, those of SME included.
#[test]
fn every_instruction_of_streaming_mode_runs_inside_a_region() {
    let survey = survey(Guest::Streaming, streaming_encodings());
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
    let survey = survey(Guest::Alternate, alternate_encodings());
    assert_eq!(survey.names(Class::Helper), computed_by_runtime());
    for class in [Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
}

/// Atomic operations and exclusive accesses on an AArch64 host without FEAT_LSE.
#[cfg(target_arch = "aarch64")]
#[test]
fn atomic_instructions_do_not_need_a_host_with_them() {
    use rax_smir::lower::aarch64::without_lse_for_test;

    let mut encodings = a64_encodings();
    encodings.retain(|encoding| {
        let word = encoding.word(&mut Random(SEED));
        let is_modification = word & 0x3f20_0c00 == 0x3820_0000;
        is_modification || word & 0x3f00_0000 == 0x0800_0000
    });
    let survey = without_lse_for_test(|| survey(Guest::Ordinary, encodings));
    let implemented = survey.classes[&Class::Native].len();
    assert!(implemented > 50, "only {implemented} encodings");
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

    let survey = without_afp_for_test(|| survey(Guest::Alternate, alternate_encodings()));
    assert_eq!(survey.names(Class::Helper), computed_by_runtime());
    for class in [Class::Callout, Class::Exit, Class::Reject] {
        assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
    }
}

/// All instructions on an AArch64 host of Armv8.0, such as a Cortex-A72. The runtime
/// computes what [`BRAIN_FLOATS`] lists.
#[cfg(target_arch = "aarch64")]
#[test]
fn newer_instructions_do_not_need_a_host_with_them() {
    use rax_core::extensions::aarch64::{Extensions, without};

    let on_older_host = without(Extensions::OPTIONAL, || {
        survey(Guest::Ordinary, a64_encodings())
    });
    for class in [Class::Callout, Class::Reject] {
        assert_eq!(on_older_host.names(class), BTreeSet::new(), "{class:?}");
    }
    let mut helpers = on_older_host.names(Class::Helper);
    helpers.retain(|name| !BRAIN_FLOATS.contains(name));
    // Few words of an encoding can need one, and each time has others.
    let mut encodings: Vec<_> = (0..8).flat_map(|_| a64_encodings()).collect();
    encodings.retain(|encoding| helpers.contains(encoding.name.as_str()));
    let on_this_host = survey(Guest::Ordinary, encodings);
    assert_eq!(helpers, on_this_host.names(Class::Helper));
}

/// An x86-64 host without AVX and everything that came with it or later executes the
/// same instructions in native code as one that has it.
#[cfg(target_arch = "x86_64")]
#[test]
fn instructions_do_not_need_a_host_with_avx() {
    use rax_core::extensions::x86_64::{Extensions, without};

    let surveys = || {
        [
            (Guest::Ordinary, a64_encodings()),
            (Guest::Streaming, streaming_encodings()),
            (Guest::Alternate, alternate_encodings()),
        ]
        .map(|(guest, encodings)| survey(guest, encodings))
    };
    let complete = surveys();
    for missing in [
        Extensions::NEWER_THAN_WESTMERE,
        Extensions::NEWER_THAN_NEHALEM,
    ] {
        for (older, complete) in without(missing, surveys).iter().zip(&complete) {
            for class in [Class::Helper, Class::Callout, Class::Exit, Class::Reject] {
                assert_eq!(older.names(class), complete.names(class), "{class:?}");
            }
        }
    }
}

/// The same for streaming mode and with FIZ, AH and NEP.
#[cfg(target_arch = "aarch64")]
#[test]
fn newer_vector_instructions_do_not_need_a_host_with_them() {
    use rax_core::extensions::aarch64::{Extensions, without};

    let [streaming, alternate] = without(Extensions::OPTIONAL, || {
        [
            (Guest::Streaming, streaming_encodings()),
            (Guest::Alternate, alternate_encodings()),
        ]
        .map(|(guest, encodings)| survey(guest, encodings))
    });
    for survey in [&streaming, &alternate] {
        for class in [Class::Callout, Class::Reject] {
            assert_eq!(survey.names(class), BTreeSet::new(), "{class:?}");
        }
    }
    assert_eq!(alternate.names(Class::Helper), BRAIN_FLOATS.into());
}
