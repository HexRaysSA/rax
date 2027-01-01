//! Prints the native code of a program, to be read while working on a lowerer:
//!
//! ```text
//! RAX_A64_LIST="f8408422 8b020000 eb03003f 54ffffa1" cargo test -p rax-isa-arm \
//!     --features smir-jit,vcpu --lib -- --ignored --nocapture lists_native_code |
//!     grep '^0x' | llvm-mc -disassemble -triple=aarch64
//! ```
//!
//! for EL0 or, with `RAX_A64_LEVEL=1`, for EL1, and runs a loop, to be measured from outside with different numbers of rounds:
//!
//! ```text
//! RAX_A64_LOOP="a540a001 e540e021" RAX_A64_ROUNDS=1000000 RAX_A64_WIDE=1 \
//!     /usr/bin/time -l <test program> --ignored runs_a_loop
//! ```
//!
//! X0 and X1 point to data, X3 counts the rounds and all predicates select every
//! element. `RAX_A64_FPCR` is the value of FPCR, `RAX_A64_WITHOUT_AFP` and
//! `RAX_A64_WITHOUT_LSE` hide FEAT_AFP and FEAT_LSE of the host, and with
//! `RAX_A64_WIDE` the vectors have 256 bits. With
//! `RAX_A64_CLUSTER` the CPU has a peer, and with `RAX_A64_TAGS` its memory stores
//! allocation tags, which accesses compare if the value is `checked` and to which
//! native code has no pointers if it is `hidden`. With
//! `RAX_A64_HANDLER`, the code of the handler of its exceptions, the loop runs at EL0
//! instead of EL1. `RAX_A64_STATS` prints the statistics of native code at the end.

use std::collections::BTreeMap;

use super::encodings::{Side, permit_vectors};
use super::tags::{Route, add_tags};
use super::*;

/// The number in the variable `name`, which the caller gives in base `radix`.
fn number(name: &str, radix: u32, default: u64) -> u64 {
    std::env::var(name).map_or(default, |value| u64::from_str_radix(&value, radix).unwrap())
}

/// The instruction words in the variable `name`.
fn words(name: &str) -> Option<Vec<u32>> {
    let words = std::env::var(name).ok()?;
    let word = |word| u32::from_str_radix(word, 16).unwrap();
    Some(words.split_whitespace().map(word).collect())
}

fn is_set(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

#[test]
#[ignore = "runs a loop for a measurement"]
fn runs_a_loop() {
    #[cfg(target_arch = "aarch64")]
    if is_set("RAX_A64_WITHOUT_AFP") {
        return rax_smir::lower::aarch64::without_afp_for_test(run_loop);
    }
    #[cfg(target_arch = "aarch64")]
    if is_set("RAX_A64_WITHOUT_LSE") {
        return rax_smir::lower::aarch64::without_lse_for_test(run_loop);
    }
    run_loop();
}

fn run_loop() {
    const SUB_X3_1: u32 = 0xd100_0463;
    const CBNZ_X3: u32 = 0xb500_0003;
    const DISTANCE: u32 = 0x7ffff;
    let Some(mut program) = words("RAX_A64_LOOP") else {
        return;
    };
    let rounds = number("RAX_A64_ROUNDS", 10, 1_000_000);
    program.push(SUB_X3_1);
    let backwards = (program.len() as u32).wrapping_neg() & DISTANCE;
    program.push(CBNZ_X3 | backwards << 5);
    let end = CODE + 4 * program.len() as u64;

    let mut cpu = Side::with_every_extension(Setup::at(1).sctlr, true).cpu;
    permit_vectors(&mut cpu);
    for (index, &word) in program.iter().enumerate() {
        let address = PHYSICAL + CODE + 4 * index as u64;
        cpu.memory.write_u32(address, word).unwrap();
    }
    // A handler of the exceptions from EL0 makes the loop a program of EL0.
    let handler = words("RAX_A64_HANDLER");
    let has_handler = handler.is_some();
    cpu.current_el = u8::from(!has_handler);
    cpu.sp_sel = !has_handler;
    cpu.sp_el[1] = STACK + 0x800;
    cpu.daif = 0;
    for (index, word) in handler.into_iter().flatten().enumerate() {
        const FROM_LOWER: u64 = 0x400;
        let address = PHYSICAL + VECTORS + FROM_LOWER + 4 * index as u64;
        cpu.memory.write_u32(address, word).unwrap();
    }
    cpu.update_mmu_config();
    if is_set("RAX_A64_CLUSTER") {
        cpu.bind_cluster_coherency(Arc::new(Aarch64ClusterCoherency::new(2)));
    }
    if let Ok(kind) = std::env::var("RAX_A64_TAGS") {
        let route = match kind.as_str() {
            "hidden" => Route::Callbacks,
            _ => Route::Inline,
        };
        add_tags(&mut cpu, BTreeMap::new(), kind == "checked", route);
    }
    let is_wide = is_set("RAX_A64_WIDE");
    cpu.set_wide_vectors(is_wide);
    cpu.sve_p.fill(if is_wide { u32::MAX } else { 0xffff });
    cpu.fpcr = number("RAX_A64_FPCR", 16, 0) as u32;
    cpu.set_x(0, USER_DATA);
    cpu.set_x(1, USER_DATA + 0x800);
    cpu.set_x(3, rounds);
    cpu.set_pc(CODE);
    // They read the clock at every return of native code.
    if !is_set("RAX_A64_STATS") {
        cpu.jit.stats = None;
    }
    while cpu.get_pc() != end {
        let is_lost = took_exception(&cpu) && !has_handler;
        assert!(!is_lost, "ESR = {:#x}", cpu.sysregs.el1.esr);
        cpu.step_system_accelerated(1 << 16).0.unwrap();
    }
    if is_set("RAX_A64_STATS") {
        println!("{:#?}", cpu.jit.stats);
    }
}

#[test]
#[ignore = "prints native code for a developer"]
fn lists_native_code() {
    let Some(program) = words("RAX_A64_LIST") else {
        return;
    };
    let level = number("RAX_A64_LEVEL", 10, 0) as u8;
    let mut cpu = Setup::at(level).cpu(&program, true);
    cpu.sysregs.el1.cpacr = 3 << 20;
    let region = cpu.jit_compile_multi_block().expect("a region");
    let length = region.bytes - region.source.byte_count();
    // SAFETY: The region owns the mapping, which starts with `length` bytes of
    // native code. Nothing changes them while the region exists.
    let code = unsafe { std::slice::from_raw_parts(region.exec.as_ptr(), length) };
    println!("entry at byte {}", region.entry_offset);
    for line in code.chunks(4) {
        let bytes: Vec<String> = line.iter().map(|byte| format!("{byte:#04x}")).collect();
        println!("{}", bytes.join(","));
    }
}
