//! Memory operands of instructions that run through a stack frame.

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::vector_memory_inline::assert_accesses_match;
use super::*;
use vm_memory::{Bytes, GuestAddress};

const ACCESSES: &[(&str, &[u8])] = &[
    ("add [rbx], ah", &[0x00, 0x23]),
    ("adc [rbx], ah", &[0x10, 0x23]),
    ("adc ebp, [rbx]", &[0x13, 0x2B]),
    ("sbb ch, [rbx]", &[0x1A, 0x2B]),
    ("cmp [rbx], dh", &[0x38, 0x33]),
    ("mov [rbx], ah", &[0x88, 0x23]),
    ("xadd [rbx], ch", &[0x0F, 0xC0, 0x2B]),
    ("xadd [rbx], bp", &[0x66, 0x0F, 0xC1, 0x2B]),
    ("cmpxchg [rbx], ah", &[0x0F, 0xB0, 0x23]),
    ("setc [rbx]", &[0x0F, 0x92, 0x03]),
    ("pop [rbx]", &[0x8F, 0x03]),
    ("adcx ebp, [rbx]", &[0x66, 0x0F, 0x38, 0xF6, 0x2B]),
];

fn assert_staged(what: &str, region: &JitRegion, pc: u64) {
    let class = region.profile.class_at(pc);
    assert!(class >= Some(InsnClass::Helper), "{what}: {class:?}");
    let form = region.profile.refusal_at(pc).unwrap_or_default();
    assert!(form.ends_with("staged block"), "{what}: {form}");
}

#[test]
fn staged_accesses_match_the_interpreter_at_page_and_ram_boundaries() {
    assert_accesses_match(ACCESSES, assert_staged);
}

/// `XCHG` with AH, CH, DH and BH is one atomic transaction. The address uses
/// the exchanged register in the last form.
#[test]
fn high_byte_exchanges_match_the_interpreter_at_page_and_ram_boundaries() {
    let accesses: &[(&str, &[u8])] = &[
        ("xchg [rbx], ah", &[0x86, 0x23]),
        ("xchg [rbx], ch", &[0x86, 0x2B]),
        ("lock xchg [rbx], dh", &[0xF0, 0x86, 0x33]),
        ("xchg [rbx], bh", &[0x86, 0x3B]),
    ];
    assert_accesses_match(accesses, |what, region, pc| {
        let class = region.profile.class_at(pc);
        assert!(class >= Some(InsnClass::Helper), "{what}: {class:?}");
    });
}

/// A store to a page with code goes to the interpreter with the registers and
/// the flags from before the instruction.
#[test]
fn staged_store_to_a_code_page_keeps_the_entry_state() {
    // xadd [rbx], ch; hlt
    let code = [0x0F, 0xC0, 0x2B, 0xF4];
    let mut machine = Machine::new(Mode::Long);
    let pc = machine.load(&code);
    let region = machine
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .unwrap();
    assert_staged("xadd [rbx], ch", &region, pc);
    let target = Mode::Long.data() + 0x1000;
    machine
        .memory
        .write_slice(&[0x90], GuestAddress(target))
        .unwrap();
    machine.cpu.regs.rip = target;
    machine.cpu.step().unwrap();

    machine.reset_cpu();
    machine.cpu.regs.rip = pc;
    machine.cpu.regs.rbx = target;
    machine.cpu.regs.rcx = 0x7F00;
    machine.cpu.regs.rflags = 0x202 | flags::bits::CF | flags::bits::ZF;
    let before = format!("{:x?}", machine.cpu.regs);
    machine.cpu.jit_run_region(&region);
    assert_eq!(format!("{:x?}", machine.cpu.regs), before);
    let mut byte = [0];
    machine
        .memory
        .read_slice(&mut byte, GuestAddress(target))
        .unwrap();
    assert_eq!(byte, [0x90]);
}
