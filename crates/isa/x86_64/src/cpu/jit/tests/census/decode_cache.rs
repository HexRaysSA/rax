//! Repeated execution from the decode cache of the interpreter.
//!
//! The first execution of an instruction dispatches on its opcode, and later
//! ones call the handler in the decode cache. Native code depends on both: the
//! interpreter meets an instruction in a callout and again behind the region.

use super::machine::{Machine, Mode};
use super::selected_encodings;

fn assert_repeatable(mode: Mode) {
    let mut machine = Machine::new(mode);
    let mut different = Vec::new();
    for (_, insn) in selected_encodings(mode) {
        let pc = machine.load(&insn);
        let first = machine.step_at(pc);
        machine.reset_cpu();
        let second = machine.step_at(pc);
        if first != second {
            different.push(format!("{insn:02x?}: {first:?}, then {second:?}"));
        }
    }
    let examples = &different[..different.len().min(20)];
    assert!(
        different.is_empty(),
        "{} of {} encodings: {examples:#?}",
        different.len(),
        mode.name()
    );
}

#[test]
fn mode64_instructions_repeat_from_the_decode_cache() {
    assert_repeatable(Mode::Long);
}

#[test]
fn mode32_instructions_repeat_from_the_decode_cache() {
    assert_repeatable(Mode::Protected32);
}

#[test]
fn mode16_instructions_repeat_from_the_decode_cache() {
    assert_repeatable(Mode::Real16);
}

#[test]
fn virtual_8086_instructions_repeat_from_the_decode_cache() {
    assert_repeatable(Mode::Virtual8086);
}
