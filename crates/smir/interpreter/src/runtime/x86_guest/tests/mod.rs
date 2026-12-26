//! Native code for x86-64 vector instructions against the SMIR interpreter.
//!
//! The tests lift every encoding of [`encodings::templates`], run the operations
//! natively and on the interpreter from the same random state, and compare the
//! complete architectural state. They also print a census of how the operations
//! were lowered.
//!
//! `X86_SIMD_FILTER` limits a run to templates whose debug text or list of
//! operations contains it, `X86_SIMD_ROUNDS` sets the number of random states for
//! each template, and `X86_SIMD_SEED` replaces the seed.

mod elements;
mod encodings;
mod immediates;
mod lengths;
mod machine;
mod segments;
mod three_d_now;
mod x87;

use std::collections::{BTreeMap, BTreeSet};

use encodings::{Lifted, Rng, Template, templates};
use machine::{Compiled, Config, GuestState, Outcome, compile, interpret};
use rax_smir::ir::flags::FlagSet;
use rax_smir::ir::ops::SmirOp;

const SEED: u64 = 0x7261_785f_7836_3461;
/// The exception masks of MXCSR.
const MXCSR_MASKS: u32 = 0x1f80;

/// Name of the variant of an operation.
fn kind_name(kind: &impl std::fmt::Debug) -> String {
    let text = format!("{kind:?}");
    text.split([' ', '(', '{']).next().unwrap_or("").to_string()
}

fn selected_templates() -> Vec<Template> {
    let filter = std::env::var("X86_SIMD_FILTER").unwrap_or_default();
    let is_selected = |template: &Template| {
        format!("{template:?}").contains(&filter)
            || template.lift(&mut Rng(1)).is_some_and(|lifted| {
                let mut kinds = lifted.ops.iter().map(|op| kind_name(&op.kind));
                kinds.any(|kind| kind.contains(&filter))
            })
    };
    templates().into_iter().filter(is_selected).collect()
}

fn rounds(default: usize) -> usize {
    std::env::var("X86_SIMD_ROUNDS")
        .ok()
        .and_then(|rounds| rounds.parse().ok())
        .unwrap_or(default)
}

fn seed() -> u64 {
    std::env::var("X86_SIMD_SEED")
        .ok()
        .and_then(|seed| seed.parse().ok())
        .unwrap_or(SEED)
}

/// Take over the flags that nothing reads from the expected state. An
/// instruction that defines no flags has to keep all of them.
fn forget_dead_flags(
    ops: &[SmirOp],
    dead: FlagSet,
    expected: &GuestState,
    actual: &mut GuestState,
) {
    if ops
        .iter()
        .all(|op| op.kind.flags_written() == FlagSet::EMPTY)
    {
        return;
    }
    for (flag, position) in [
        (FlagSet::CF, 0),
        (FlagSet::PF, 2),
        (FlagSet::AF, 4),
        (FlagSet::ZF, 6),
        (FlagSet::SF, 7),
        (FlagSet::OF, 11),
    ] {
        if dead.contains(flag) {
            let bit = 1 << position;
            actual.rflags = actual.rflags & !bit | expected.rflags & bit;
        }
    }
}

/// Run every template and compare native code with the interpreter.
fn check(config: Config, rounds: usize) {
    let mut failures: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let (mut completed, mut exited) = (0usize, 0usize);
    let templates = selected_templates();
    let seed = seed();
    for (index, template) in templates.iter().enumerate() {
        let mut rng = Rng(seed ^ (index as u64) << 20);
        let mut found = None;
        for _ in 0..rounds {
            let Some(lifted) = template.lift(&mut rng) else {
                continue;
            };
            let dead_flags = if rng.one_in(2) {
                FlagSet::ALL_X86.intersection(FlagSet(rng.next() as u8))
            } else {
                FlagSet::EMPTY
            };
            let config = Config {
                dead_flags,
                ..config
            };
            let compiled = match compile(&lifted.ops, config) {
                Ok(compiled) => compiled,
                Err(error) => {
                    found.get_or_insert(format!("rejected: {error:?}"));
                    continue;
                }
            };
            let mut initial = GuestState::random(&mut rng);
            if config.exact_fp {
                initial.mxcsr &= !((rng.next() as u32) & MXCSR_MASKS);
            }
            let expected = interpret(&lifted.ops, &initial);
            let mut actual = compiled.run_with_pages(&initial, rng.next() as u8);
            if let (Outcome::Completed(expected), Outcome::Completed(actual)) =
                (&expected, &mut actual)
            {
                forget_dead_flags(&lifted.ops, dead_flags, expected, actual);
            }
            match &expected {
                Outcome::Completed(_) => completed += 1,
                Outcome::Exited(_) => exited += 1,
            }
            let equal = match (&expected, &actual) {
                // Code compiled for masked exceptions leaves before it unmasks one.
                (Outcome::Completed(expected), Outcome::Exited(actual))
                    if !config.exact_fp && expected.mxcsr & MXCSR_MASKS != MXCSR_MASKS =>
                {
                    **actual == initial
                }
                _ => expected == actual,
            };
            if !equal && found.is_none() {
                let (Outcome::Completed(left) | Outcome::Exited(left)) = &expected;
                let (Outcome::Completed(right) | Outcome::Exited(right)) = &actual;
                let mut text = format!(
                    "bytes {:02x?} interpreter {} native {}\n{}",
                    lifted.bytes,
                    matches!(expected, Outcome::Completed(_)),
                    matches!(actual, Outcome::Completed(_)),
                    left.difference(right),
                );
                for op in &lifted.ops {
                    text.push_str(&format!("  {:?} {:?}\n", op.kind, op.x86_hint));
                }
                if std::env::var_os("X86_SIMD_LISTING").is_some() {
                    text.push_str(&format!("initial {initial:x?}\n{}", compiled.listing()));
                }
                found = Some(text);
            }
        }
        if let Some(text) = found {
            let kinds: Vec<_> = template
                .lift(&mut Rng(1))
                .map(|lifted| lifted.ops.iter().map(|op| kind_name(&op.kind)).collect())
                .unwrap_or_default();
            let entry = failures
                .entry(kinds.join(","))
                .or_insert_with(|| (0, format!("{template:?}\n{text}")));
            entry.0 += 1;
        }
    }
    println!(
        "{} templates, {completed} completed, {exited} exited, seed {seed:#x}",
        templates.len()
    );
    assert!(completed > 0);
    let mut sorted: Vec<_> = failures.into_iter().collect();
    sorted.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    for (kinds, (count, text)) in sorted.iter().take(12) {
        println!("--- {count} templates of [{kinds}], first {text}");
    }
    let total: usize = sorted.iter().map(|(_, (count, _))| count).sum();
    assert_eq!(total, 0, "templates with a difference");
}

#[test]
fn helper_executes_every_vector_instruction() {
    let config = Config {
        helper_only: true,
        ..Default::default()
    };
    check(config, rounds(2));
}

#[test]
fn native_code_matches_the_interpreter() {
    check(Config::default(), rounds(12));
}

#[test]
fn native_code_without_afp_matches_the_interpreter() {
    let config = Config {
        without_afp: true,
        ..Default::default()
    };
    check(config, rounds(6));
}

#[test]
fn unmasked_exceptions_leave_the_region_before_any_write() {
    let config = Config {
        exact_fp: true,
        ..Default::default()
    };
    check(config, rounds(4));
}

/// Whether the code leaves the region in front of its instruction for every one
/// of some random states.
fn always_exits(compiled: &Compiled, rng: &mut Rng) -> bool {
    (0..64).all(|_| {
        let outcome = compiled.run(&GuestState::random(rng), true);
        matches!(outcome, Outcome::Exited(_))
    })
}

/// How the code for an instruction executes it.
fn classify(lifted: Option<&Lifted>, rng: &mut Rng) -> &'static str {
    let Some(lifted) = lifted else {
        return "reject";
    };
    match compile(&lifted.ops, Config::default()) {
        Err(_) => "reject",
        Ok(compiled) if always_exits(&compiled, rng) => "exit",
        Ok(compiled) if compiled.stats.helper != 0 => "helper",
        Ok(_) => "native",
    }
}

/// Count how each instruction form is lowered. Nothing may be rejected, and no
/// vector operation may need anything but inline code or the operation helper.
/// The region compiler replaces a rejected instruction by a callout, so there
/// are none at this level.
#[test]
fn census() {
    let templates = selected_templates();
    let mut native = 0;
    // Number and first encoding of the other forms with the same operations.
    let mut others: BTreeMap<(&str, String), (usize, Vec<u8>)> = BTreeMap::new();
    for template in &templates {
        // The lifter rejects some operand choices, so try a few.
        let mut rng = Rng(SEED);
        let mut lifted = (0..1000).find_map(|_| template.lift(&mut rng));
        let mut class = classify(lifted.as_ref(), &mut rng);
        // The displacement of an operand that must be aligned can be odd.
        for _ in 0..50 {
            if class != "exit" {
                break;
            }
            let Some(other) = template.lift(&mut rng) else {
                continue;
            };
            class = classify(Some(&other), &mut rng);
            lifted = Some(other);
        }
        if class == "native" {
            native += 1;
            continue;
        }
        let (ops, bytes) = lifted.map_or_else(Default::default, |it| (it.ops, it.bytes));
        let kinds: BTreeSet<_> = ops.iter().map(|op| kind_name(&op.kind)).collect();
        let kinds = kinds.into_iter().collect::<Vec<_>>().join(",");
        others.entry((class, kinds)).or_insert((0, bytes)).0 += 1;
    }
    let count = |wanted: &str| -> usize {
        let of_class = others.iter().filter(|((class, _), _)| *class == wanted);
        of_class.map(|(_, (count, _))| count).sum()
    };
    let (total, reject) = (templates.len(), count("reject"));
    println!(
        "[census] guest=x86_64-simd host=aarch64 total={total} native={native} helper={} \
         callout=0 exit={} reject={reject}",
        count("helper"),
        count("exit"),
    );
    let mut sorted: Vec<_> = others.iter().collect();
    sorted.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    for ((class, kinds), (count, example)) in sorted {
        println!("  {class} {count:5} {kinds} {example:02x?}");
    }
    assert_eq!(reject, 0);
}
