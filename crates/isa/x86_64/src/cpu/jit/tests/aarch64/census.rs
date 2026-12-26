//! Limits for the census of x86 guests on AArch64 hosts.

use std::collections::BTreeMap;

use vm_memory::{Bytes, GuestAddress};

use super::super::super::profile::InsnClass;
use super::super::census::differential::{Random, fill_x87_stack, prepare};
use super::super::census::encodings::{Map, generate};
use super::super::census::machine::{Direct, Machine, Mode};
use super::super::census::{Census, Class, group, length};
use super::programs::setting;

/// Largest number of encodings that native code may hand to the interpreter.
/// They are system instructions, port I/O, far transfers, ENTER with nested
/// frames, BOUND, INTO and ARPL.
fn callout_limit(mode: Mode) -> usize {
    match mode {
        Mode::Long => 2786,
        Mode::Protected32 => 1404,
        Mode::Real16 => 1223,
    }
}

/// Whether `insn` leaves the instruction stream by itself. HLT stops the CPU
/// until an interrupt arrives.
fn must_exit(insn: &[u8]) -> bool {
    let rest = insn
        .iter()
        .position(|byte| !matches!(byte, 0x66 | 0xF2 | 0xF3 | 0x48));
    match rest.map(|index| &insn[index..]) {
        Some([0xF4]) => true,
        // REX2 with map 0.
        Some([0xD5, payload, 0xF4]) => payload & 0x80 == 0,
        _ => false,
    }
}

/// Every encoding that the interpreter executes has to be part of a region, and
/// only HLT may end one.
pub(in crate::cpu::jit) fn assert_limits(census: &Census) {
    let mode = census.mode;
    let rejected = census.list(Class::Reject);
    assert!(rejected.is_empty(), "{} rejects {rejected:?}", mode.name());
    let exits: Vec<_> = census
        .instructions(Class::Exit)
        .filter(|insn| !must_exit(insn))
        .collect();
    assert!(exits.is_empty(), "{} exits at {exits:02x?}", mode.name());
    let callouts = census.instructions(Class::Callout).count();
    assert!(
        callouts <= callout_limit(mode),
        "{} hands {callouts} encodings to the interpreter",
        mode.name()
    );
}

/// State number of [`prepare`] with valid pointers.
const REGULAR_STATE: u64 = 2;
/// Every encoding whose number is a multiple of this is checked by default.
/// `RAX_CENSUS_STRIDE=1` checks all of them. Operand forms repeat with even
/// distances, so an odd stride meets each group.
const DEFAULT_STRIDE: u64 = 13;
/// Largest count of a repeated string instruction.
const MAX_REPETITIONS: u64 = 0x1F;

/// States in which native code can hand an instruction to the interpreter before
/// it counts as a defect. Random operands can fault or address code.
const ATTEMPTS: u64 = 16;

/// Run CLC and `insn` twice in native code from a state with valid operands.
/// The first run fills the TLBs. Returns whether the second one did without the
/// interpreter, or `None` if the census does not count `insn` as native code.
fn runs_natively(machine: &mut Machine, insn: &[u8]) -> Option<bool> {
    // CLC; the instruction; NOPs; and a jump to itself.
    let pc = machine.load(&[&[0xF8], insn, &[0x90; 6], &[0xEB, 0xFE]].concat());
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .expect("compilation reads only mapped code")?;
    let class = region.profile.class_at(pc + 1);
    if !matches!(class, Some(InsnClass::Native | InsnClass::Helper)) {
        return None;
    }
    let mut native = false;
    for _ in 0..2 {
        set_up(machine, pc);
        let cpu = &mut machine.cpu;
        cpu.jit_host.verify = false;
        let before = cpu.jit_host.interpreter_calls;
        cpu.jit_run_region_native(&region);
        cpu.drain_smc();
        // Native code can also stop in front of the instruction.
        native = cpu.jit_host.interpreter_calls == before && cpu.regs.rip != pc + 1;
    }
    Some(native)
}

/// Repeat [`runs_natively`] from other states. A new machine has no code in the
/// pages of the operands.
fn runs_natively_from_another_state(mode: Mode, insn: &[u8]) -> bool {
    let mut machine = Machine::new(mode);
    (0..ATTEMPTS).any(|_| runs_natively(&mut machine, insn) == Some(true))
}

fn set_up(machine: &mut Machine, pc: u64) {
    prepare(machine, pc, REGULAR_STATE);
    let cpu = &mut machine.cpu;
    fill_x87_stack(cpu, &mut Random(pc));
    cpu.regs.rcx &= MAX_REPETITIONS;
    // DIV and IDIV need the interpreter for dividends of more than 64 bits.
    cpu.regs.rdx = 0;
    cpu.regs.rax &= i64::MAX as u64;
    // POPF only needs the interpreter for a change of system flags.
    let top = GuestAddress(cpu.regs.rsp);
    machine.memory.write_obj(cpu.regs.rflags, top).unwrap();
}

/// A condition that native code never fulfills looks like native code to the
/// census. So the encodings that it counts as native have to run without the
/// interpreter from at least one state.
fn assert_native_encodings_stay_native(mode: Mode) {
    let stride = setting("RAX_CENSUS_STRIDE", DEFAULT_STRIDE) as usize;
    let mut scout = Machine::new(mode);
    let mut machine = Machine::new(mode);
    let mut handed_over: BTreeMap<String, Vec<Vec<u8>>> = BTreeMap::new();
    let mut checked = 0;
    for map in Map::ALL {
        for bytes in generate(map, mode).into_iter().step_by(stride) {
            let outcome = scout.step(&bytes);
            if !matches!(outcome, Direct::Retired(_)) {
                continue;
            }
            let insn = &bytes[..length(mode, &bytes, &outcome)];
            let Some(native) = runs_natively(&mut machine, insn) else {
                continue;
            };
            checked += 1;
            if !native && !runs_natively_from_another_state(mode, insn) {
                let examples = handed_over.entry(group(map, insn)).or_default();
                examples.push(insn.to_vec());
            }
        }
    }
    println!(
        "[census-calls] {} stride={stride} checked={checked} groups={}",
        mode.name(),
        handed_over.len()
    );
    for (name, examples) in &handed_over {
        println!(
            "{} calls the interpreter: {name} x{} {:02x?}",
            mode.name(),
            examples.len(),
            examples[0]
        );
    }
    assert!(checked > 1000);
    assert!(handed_over.is_empty(), "{:?}", handed_over.keys());
}

/// The census does not count encodings whose fault the machine cannot deliver,
/// for example INT3, IRET and far returns, because it has no descriptor tables.
/// They have to be part of regions, too.
#[test]
fn faulting_encodings_are_part_of_regions() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        let mut scout = Machine::new(mode);
        let mut machine = Machine::new(mode);
        let mut checked = 0;
        let mut rejected = BTreeMap::new();
        for map in Map::ALL {
            for bytes in generate(map, mode) {
                let Direct::Missing(reason) = scout.step(&bytes) else {
                    continue;
                };
                checked += 1;
                let pc = machine.load(&[&[0xF8], &bytes[..]].concat());
                machine.reset_cpu();
                machine.cpu.regs.rip = pc;
                let region = machine
                    .cpu
                    .jit_compile_region_with_options(true, true, None)
                    .expect("compilation reads only mapped code");
                let class = region.and_then(|region| region.profile.class_at(pc + 1));
                let admitted = matches!(
                    class,
                    Some(InsnClass::Native | InsnClass::Helper | InsnClass::Callout)
                );
                if !admitted {
                    let example = (bytes.clone(), class, reason);
                    rejected.entry(group(map, &bytes)).or_insert(example);
                }
            }
        }
        println!("[census-faults] {} checked={checked}", mode.name());
        assert!(checked > 100, "{}", mode.name());
        assert!(rejected.is_empty(), "{} {rejected:02x?}", mode.name());
    }
}

/// The page that ENTER writes and probes has to stay in the TLB after the first
/// miss, even if no other instruction writes there.
#[test]
fn enter_only_misses_once() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        for insn in [[0xC8, 0x20, 0x00, 0x00], [0xC8, 0x07, 0x01, 0x00]] {
            let native = runs_natively_from_another_state(mode, &insn);
            assert!(native, "{} {insn:02x?}", mode.name());
        }
    }
}

#[test]
fn mode64_native_encodings_run_without_the_interpreter() {
    assert_native_encodings_stay_native(Mode::Long);
}

#[test]
fn mode32_native_encodings_run_without_the_interpreter() {
    assert_native_encodings_stay_native(Mode::Protected32);
}

#[test]
fn mode16_native_encodings_run_without_the_interpreter() {
    assert_native_encodings_stay_native(Mode::Real16);
}
