//! `BT`, `BTS`, `BTR` and `BTC` with a bit string in memory. The bit offset in
//! a register is signed and selects the element of the string (Intel SDM
//! Vol. 2A, BT, and Vol. 1, section 3.1.1.9, "Bit(BitBase, BitOffset)").

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::*;
use vm_memory::{Bytes, GuestAddress};

const HLT: u8 = 0xF4;
/// Base of the bit strings, in the middle of the first data page.
const BASE: u64 = 0x800;
const DATA: usize = 0x3000;

/// Offsets within the page, below the base, at the ends of an element, across
/// the ends of the page and in the next one.
const OFFSETS: [i64; 16] = [
    0, 1, 7, 15, 16, 31, 32, 63, 64, 1000, -1, -16, -64, -0x3FC1, 0x3FFF, 0x5001,
];

/// Operand sizes in bits with the prefixes that select them.
fn sizes(mode: Mode) -> &'static [(u32, &'static [u8])] {
    match mode {
        Mode::Long => &[(16, &[0x66]), (32, &[]), (64, &[0x48])],
        Mode::Protected32 => &[(16, &[0x66]), (32, &[])],
        Mode::Real16 => &[(16, &[0x67]), (32, &[0x67, 0x66])],
    }
}

fn prepare(machine: &mut Machine, pc: u64, base: u64, offset: u64) {
    let bytes: Vec<u8> = (0..DATA as u32)
        .map(|n| (n * 37 + (n >> 8)) as u8)
        .collect();
    let data = GuestAddress(machine.mode.data());
    machine.memory.write_slice(&bytes, data).unwrap();
    machine.reset_cpu();
    let regs = &mut machine.cpu.regs;
    (regs.rip, regs.rbx, regs.rcx) = (pc, base, offset);
    // The instruction changes no flag except CF.
    regs.rflags = 0x202 | 0x8D5;
}

fn state(machine: &mut Machine) -> (String, Vec<u8>) {
    machine.cpu.materialize_flags();
    let data = machine.data(DATA);
    (format!("{:x?}", machine.cpu.regs), data)
}

#[test]
fn bit_strings_use_the_inline_tlb_and_match_the_interpreter() {
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        let mut native = Machine::new(mode);
        let mut direct = Machine::new(mode);
        for (bits, prefixes) in sizes(mode) {
            // BT, BTS, BTR and BTC [(E)BX], (E)CX.
            for opcode in [0xA3, 0xAB, 0xB3, 0xBB] {
                let mut code = prefixes.to_vec();
                code.extend([0x0F, opcode, 0x0B, HLT]);
                let pc = native.load(&code);
                assert_eq!(direct.load(&code), pc);
                let region = native
                    .cpu
                    .jit_compile_region_with_options(true, true, None)
                    .unwrap()
                    .unwrap();
                let name = format!("{} {bits}-bit 0f {opcode:02x}", mode.name());
                assert_eq!(
                    region.profile.class_at(pc),
                    Some(InsnClass::Native),
                    "{name}: the hot path calls no helper"
                );
                for offset in OFFSETS {
                    // Bits above the operand size do not belong to the offset.
                    let above = if *bits == 64 { 0 } else { 0xA5A5 << bits };
                    let mask = u64::MAX >> (64 - bits);
                    let offset_register = offset as u64 & mask | above;
                    // The second run finds the page in the inline TLB.
                    for run in 0..2 {
                        let what = format!("{name} at {offset:#x}, run {run}");
                        let base = mode.data() + BASE;
                        prepare(&mut native, pc, base, offset_register);
                        prepare(&mut direct, pc, base, offset_register);
                        let before = native.cpu.insn_count;
                        native.cpu.jit_run_region(&region);
                        assert_eq!(native.cpu.insn_count - before, 1, "{what}");
                        assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                        assert_eq!(state(&mut native), state(&mut direct), "{what}");
                    }
                }
            }
        }
    }
}
