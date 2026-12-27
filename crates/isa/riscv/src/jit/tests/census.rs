//! How a region executes each instruction that the decoder knows.
//!
//! Every instruction runs natively in random states until it retires. The class
//! of an instruction is the worst class of its sampled encodings:
//! - `native`: generated code alone. A miss of the inline TLB calls a helper.
//! - `helper`: generated code that always calls a helper, or the function of the
//!   runtime that executes the decoded instruction.
//! - `callout`: the interpreter fetches, decodes and runs the instruction.
//! - `exit`: the instruction leaves the hart.
//! - `reject`: no native code contains the instruction.
//!
//! `RAX_RISCV_CENSUS=1` lists every instruction that is not native.

use std::collections::BTreeMap;

use rax_model_riscv::{Insn, Priv, RiscVExit, Xlen};
use rax_smir::optimize::OptLevel;

use super::super::helpers::{calls, fetches};
use super::walker::{CODE, DATA, Random, Sample, State, hart, instructions, place};
use crate::cpu::RiscVCpu;
use crate::cpu::checkpoint::CoreContext;
use crate::jit::verify_enabled;

const SEED: u64 = 0xce45;
/// Random states in which an encoding may trap before it is given up.
const ATTEMPTS: usize = 64;

/// Instructions that leave the hart.
const EXITS: &[(&str, &str)] = &[
    (
        "Ecall",
        "the embedder handles or delivers the environment call",
    ),
    ("Ebreak", "the embedder handles or delivers the breakpoint"),
    ("Wfi", "the embedder parks the hart until an interrupt"),
    ("H3Block", "the embedder parks the hart until an interrupt"),
];

/// Prefixes of instructions that call the runtime in every state.
const HELPERS: &[(&str, &str)] = &[
    ("Lr", "reserves in the runtime without a matching SC"),
    ("Mret", "changes privilege, translation and interrupts"),
    ("Sret", "changes privilege, translation and interrupts"),
    ("Csr satp", "replaces the translation"),
    ("Csr mstatus", "a write can change privilege or translation"),
    ("Csr sstatus", "a write can change the translation"),
    ("Pause", "gives the host thread away in a long wait"),
    ("Wrs", "gives the host thread away in a long wait"),
    ("FenceI", "invalidates native code"),
    ("Sfence", "invalidates translations"),
    ("SinvalVma", "invalidates translations"),
    ("Hfence", "invalidates translations"),
    ("Hinval", "invalidates translations"),
    ("ThIcache", "invalidates native code"),
    ("ThSyncI", "invalidates native code"),
    ("ThSfence", "invalidates translations"),
];

/// Whether direct execution decodes the instruction but always raises an
/// illegal-instruction exception for it.
fn is_unimplemented(name: &str) -> bool {
    let quad = name.starts_with('F') && name.contains('Q') || matches!(name, "Flq" | "Fsq");
    quad || name.starts_with("ThVp")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Class {
    Native,
    Helper,
    Callout,
    Exit,
    Reject,
}

/// Run `sample` twice from one state and classify the second run, which finds
/// the translations of the first. The second result tells whether it retired.
pub(super) fn measure(
    cpu: &mut RiscVCpu,
    initial: &CoreContext,
    state: &State,
    sample: &Sample,
) -> (Class, bool) {
    place(cpu, &sample.insn);
    // Code from an earlier attempt is compiled for another `vtype`.
    cpu.clear_jit_cache();
    let mut run = || {
        initial.clone().install_architectural(cpu);
        state.install(cpu);
        cpu.set_privilege(Priv::Machine);
        cpu.mepc = CODE;
        cpu.sepc = CODE;
        cpu.jvt = DATA;
        cpu.set_pc(CODE);
        let (stats, helpers, fetched) = (cpu.jit_stats(), calls(), fetches());
        let exit = cpu.run_jit(1, OptLevel::O2);
        let after = cpu.jit_stats();
        let is_interpreted = after.interpreter_fallbacks - stats.interpreter_fallbacks
            != after.runtime_instructions - stats.runtime_instructions;
        if !verify_enabled() {
            assert_eq!(fetches() != fetched, is_interpreted, "{:?}", sample.insn);
        }
        let class = if after.native_executions == stats.native_executions {
            Class::Reject
        } else if !matches!(exit, RiscVExit::Continue | RiscVExit::Trap(_)) {
            Class::Exit
        } else if is_interpreted {
            Class::Callout
        } else if calls() != helpers {
            Class::Helper
        } else {
            Class::Native
        };
        (class, !matches!(exit, RiscVExit::Trap(_)))
    };
    run();
    run()
}

/// The class of every instruction, and whether any of its encodings retired.
fn classify(xlen: Xlen) -> BTreeMap<&'static str, (Class, bool)> {
    let mut random = Random::new(SEED);
    let mut harts: Vec<(RiscVCpu, CoreContext)> = Vec::new();
    let mut classes = BTreeMap::new();
    for (name, samples) in instructions(xlen) {
        // An encoding that retires tells more than one that traps.
        let mut worst = (false, Class::Native);
        for sample in samples {
            let known = harts
                .iter()
                .position(|(cpu, _)| cpu.config() == &sample.config);
            let index = known.unwrap_or_else(|| {
                let cpu = hart(sample.config, SEED);
                let initial = cpu.checkpoint_state();
                harts.push((cpu, initial));
                harts.len() - 1
            });
            let (cpu, initial) = &mut harts[index];
            for _ in 0..ATTEMPTS {
                let state = State::random(&mut random, false).with_base(&mut random, &sample.insn);
                let (class, retired) = measure(cpu, initial, &state, sample);
                worst = worst.max((retired, class));
                if retired {
                    break;
                }
            }
        }
        classes.insert(name.as_str(), (worst.1, worst.0));
    }
    classes
}

/// Whether generated code can use every extension it has a form for. An x86-64
/// host without them, or with `RAX_JIT_HOST_BASELINE` set, calls helpers for
/// most FP, vector and AES instructions.
pub(super) fn host_has_all_extensions() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::env::var_os("RAX_JIT_HOST_BASELINE").is_none()
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("lzcnt")
            && std::arch::is_x86_feature_detected!("popcnt")
            && std::arch::is_x86_feature_detected!("aes")
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        true
    }
}

/// Every other instruction has generated code that calls nothing in the states
/// that compiled programs produce. On an x86-64 host without all extensions the
/// test only counts these instructions.
#[test]
fn ordinary_states_need_no_helper() {
    /// States for each encoding.
    const STATES: usize = 24;
    let mut random = Random::new(SEED);
    let mut harts: Vec<(RiscVCpu, CoreContext)> = Vec::new();
    let show = std::env::var_os("RAX_RISCV_CENSUS").is_some();
    let mut native_count = 0;
    let mut unexpected = Vec::new();
    for (name, samples) in instructions(Xlen::Rv64) {
        let (mut native, mut retirements) = (0, 0);
        // An integer operation with the destination x0 disappears together with its
        // helper. Hints have no other destination.
        let is_integer =
            |insn: &Insn| insn.len == 4 && matches!(insn.raw & 0x7f, 0x13 | 0x1b | 0x33 | 0x3b);
        let has_result = samples
            .iter()
            .any(|sample| is_integer(&sample.insn) && sample.insn.rd != 0);
        for sample in samples {
            if has_result && sample.insn.rd == 0 {
                continue;
            }
            let known = harts
                .iter()
                .position(|(cpu, _)| cpu.config() == &sample.config);
            let index = known.unwrap_or_else(|| {
                let cpu = hart(sample.config, SEED);
                let initial = cpu.checkpoint_state();
                harts.push((cpu, initial));
                harts.len() - 1
            });
            let (cpu, initial) = &mut harts[index];
            for round in 0..STATES {
                let mut state = State::typical(&mut random);
                // Pointers are too large for some conversions.
                if round % 2 == 0 {
                    state = state.with_base(&mut random, &sample.insn);
                }
                let (class, retired) = measure(cpu, initial, &state, sample);
                if retired {
                    retirements += 1;
                    native += usize::from(class == Class::Native);
                }
            }
        }
        if show && native != retirements {
            println!("{name}: {native} of {retirements} states without a call");
        }
        native_count += usize::from(native != 0);
        let expected =
            [EXITS, HELPERS].into_iter().any(|list| listed(list, name)) || is_unimplemented(name);
        if native == 0 && !expected {
            unexpected.push(format!("{name}: {retirements} states"));
        }
    }
    println!(
        "[census] guest=rv64 host={} ordinary states: total={} native={native_count}",
        std::env::consts::ARCH,
        instructions(Xlen::Rv64).len(),
    );
    assert!(native_count > 0);
    if host_has_all_extensions() && !verify_enabled() {
        assert!(unexpected.is_empty(), "{unexpected:#?}");
    }
}

fn listed(list: &[(&str, &str)], name: &str) -> bool {
    list.iter().any(|(prefix, _)| name.starts_with(prefix))
}

fn census(xlen: Xlen, guest: &str) {
    let classes = classify(xlen);
    let count = |wanted| {
        classes
            .values()
            .filter(|(class, _)| *class == wanted)
            .count()
    };
    println!(
        "[census] guest={guest} host={} total={} native={} helper={} callout={} exit={} reject={}",
        std::env::consts::ARCH,
        classes.len(),
        count(Class::Native),
        count(Class::Helper),
        count(Class::Callout),
        count(Class::Exit),
        count(Class::Reject),
    );
    if std::env::var_os("RAX_RISCV_CENSUS").is_some() {
        for (name, (class, retired)) in &classes {
            if *class != Class::Native {
                let note = if *retired { "" } else { " (always traps)" };
                println!("{class:?} {name}{note}");
            }
        }
    }

    if verify_enabled() {
        return;
    }
    let mut unexpected = Vec::new();
    for (name, &(class, retired)) in &classes {
        let exits = EXITS.iter().any(|(exit, _)| exit == name);
        let expected = if is_unimplemented(name) {
            class == Class::Helper && !retired
        } else {
            let allowed = match class {
                Class::Exit => exits,
                Class::Callout | Class::Reject => false,
                Class::Native | Class::Helper => !exits,
            };
            allowed && retired
        };
        if !expected {
            unexpected.push(format!("{name}: {class:?}, retired: {retired}"));
        }
    }
    assert!(unexpected.is_empty(), "{guest}: {unexpected:#?}");
}

#[test]
fn rv64_instructions_run_in_native_regions() {
    census(Xlen::Rv64, "rv64");
}

#[test]
fn rv32_instructions_run_in_native_regions() {
    census(Xlen::Rv32, "rv32");
}
