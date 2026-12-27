//! Alignment checks of data accesses at CPL 3 with CR0.AM and EFLAGS.AC set
//! (Intel SDM 086 Vol. 3A, 7.15, "Interrupt 17--Alignment Check Exception
//! (#AC)").
//!
//! The census finds the size of each memory operand: with an absent page behind
//! it, an operand that ends in front of the page raises no page fault. The size
//! and Table 7-7 give the alignment. At every other address the instruction has
//! to raise #AC and change nothing. Otherwise the checks have no effect.

use super::differential::{check_from, differences, prepare};
use super::encodings::Map;
use super::group;
use super::machine::{Machine, Mode};
use super::wrapping::{
    MIDDLE, assert_native_operands_agree, assert_none, copy_state, describe, encodings,
    in_parallel, load, machine, place_operand, windows, write_operands,
};
use crate::cpu::X86_64Vcpu;
use crate::flags;
use rax_core::error::Error;
use std::collections::BTreeMap;
use vm_memory::{Bytes, GuestAddress};

const CR0_AM: u64 = 1 << 18;
/// Sizes of memory operands up to the largest image of the x87 state.
const SIZES: [u64; 13] = [1, 2, 4, 6, 8, 10, 14, 16, 28, 32, 64, 94, 108];
/// Distance of an aligned operand to [`MIDDLE`], for operands that have to end in
/// front of it.
const ALIGNED: u64 = 0x100;
/// Offsets from an aligned address. Each one violates another set of alignments.
const OFFSETS: [u64; 4] = [0, 1, 2, 4];

/// Run at CPL 3 with an IOPL of 3 and alignment checks.
fn enter_user_mode(cpu: &mut X86_64Vcpu, mode: Mode) {
    cpu.sregs.cr0 |= CR0_AM;
    cpu.regs.rflags |= flags::bits::AC | flags::bits::IOPL_MASK;
    if mode.is_16_bit() {
        return;
    }
    let sregs = &mut cpu.sregs;
    let data = [
        &mut sregs.ds,
        &mut sregs.es,
        &mut sregs.fs,
        &mut sregs.gs,
        &mut sregs.ss,
    ];
    for segment in data.into_iter().chain([&mut sregs.cs]) {
        segment.selector |= 3;
        segment.dpl = 3;
    }
}

/// Registers for the largest operand and no other faults: all elements are
/// selected, and a bit string starts at its address.
fn select_everything(machine: &mut Machine) {
    let mode = machine.mode;
    let cpu = &mut machine.cpu;
    for register in 0..if mode == Mode::Long { 32 } else { 8 } {
        if !matches!(register, 3..=7 | 16 | 19) {
            cpu.set_reg(register, 0, 8);
        }
    }
    let regs = &mut cpu.regs;
    regs.rcx = 1;
    regs.k = [u64::MAX; 8];
    regs.xmm.as_flattened_mut().fill(u64::MAX);
    regs.ymm_high.as_flattened_mut().fill(u64::MAX);
    regs.zmm_high.as_flattened_mut().fill(u64::MAX);
    regs.zmm_ext.as_flattened_mut().fill(u64::MAX);
}

/// Map, opcode and `reg` field of an instruction without a VEX, EVEX or XOP
/// prefix.
fn legacy_opcode(mode: Mode, insn: &[u8]) -> Option<(u8, u8, u8)> {
    let is_rex = |byte: u8| mode == Mode::Long && byte & 0xF0 == 0x40;
    let start = insn
        .iter()
        .position(|&byte| !matches!(byte, 0x66 | 0xF0 | 0xF2 | 0xF3) && !is_rex(byte))?;
    let (map, opcode) = match insn[start..] {
        [0xC4 | 0xC5 | 0x62, modrm, ..] if mode == Mode::Long || modrm >> 6 == 3 => return None,
        [0x8F, modrm, ..] if modrm & 0x1F >= 8 => return None,
        [0xD5, payload, ..] if mode == Mode::Long => (payload >> 7, start + 2),
        [0x0F, ..] => (1, start + 1),
        _ => (0, start),
    };
    Some((map, *insn.get(opcode)?, insn.get(opcode + 1)? >> 3 & 7))
}

/// Alignment of the memory operand with `size` bytes that #AC enforces.
fn alignment(mode: Mode, map: Map, insn: &[u8], size: u64) -> u64 {
    if map == Map::Xop && matches!(size, 16 | 32) {
        // AMD64 Architecture Programmer's Manual Vol. 6, exceptions of VPCMOV.
        return 16;
    }
    match legacy_opcode(mode, insn) {
        // The offset of a far pointer: CALL, JMP, LES, LDS, LSS, LFS and LGS.
        Some((0, 0xFF, 3 | 5) | (0, 0xC4 | 0xC5, _) | (1, 0xB2 | 0xB4 | 0xB5, _)) if size > 2 => {
            size - 2
        }
        // BOUND has two indices.
        Some((0, 0x62, _)) if size > 1 => size / 2,
        // SGDT and SIDT, which are undefined with a LOCK prefix.
        Some((1, 0x01, 0 | 1)) if insn[0] != 0xF0 => 4,
        // FLDENV, FNSTENV, FRSTOR and FNSAVE.
        Some((0, 0xD9 | 0xDD, 4 | 6)) if size > 8 => match size {
            14 | 94 => 2,
            _ => 4,
        },
        // Operands of 80 bits.
        Some((0, 0xDB | 0xDF, _)) if size == 10 => 8,
        _ if matches!(size, 2 | 4 | 8) => size,
        _ => 1,
    }
}

/// Whether the test cannot place the operand or has other results on its second
/// machine.
fn is_unsuitable(mode: Mode, insn: &[u8]) -> bool {
    match legacy_opcode(mode, insn) {
        // The offset of a bit string is an address: in RBX to RDI, and with REX2
        // in R16.
        Some((1, 0xA3 | 0xAB | 0xB3 | 0xBB, register)) => {
            register > 2 || (register == 0 && insn.contains(&0xD5))
        }
        // MOV with an absolute address, and port I/O, which waits for the device.
        Some((0, 0xA0..=0xA3 | 0x6C..=0x6F | 0xE4..=0xE7 | 0xEC..=0xEF, _)) => true,
        // PUSHF and SYSCALL store EFLAGS.AC.
        Some((0, 0x9C, _) | (1, 0x05, _)) => true,
        _ => has_vector_index(insn),
    }
}

/// The elements of a gather or scatter are operands of their own.
fn has_vector_index(insn: &[u8]) -> bool {
    match *insn {
        [0xC4, map, _, opcode, ..] => map & 0x1F == 2 && matches!(opcode, 0x90..=0x93),
        [0x62, map, _, _, opcode, ..] => {
            map & 7 == 2 && matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7)
        }
        _ => false,
    }
}

/// How an instruction ends.
#[derive(Debug, PartialEq)]
enum Outcome {
    AlignmentCheck,
    PageFault(u64),
    /// Completion or another event.
    Other(String),
}

fn step(cpu: &mut X86_64Vcpu) -> Outcome {
    let result = cpu.step();
    cpu.drain_smc();
    match result {
        Err(Error::PageFault { vaddr, .. }) => Outcome::PageFault(vaddr),
        result => {
            let text = describe(&result);
            if text == "exception 17" {
                Outcome::AlignmentCheck
            } else {
                Outcome::Other(text)
            }
        }
    }
}

struct Machines {
    checked: Machine,
    unchecked: Machine,
    /// State in front of the instruction.
    initial: Machine,
}

impl Machines {
    fn new(mode: Mode) -> Self {
        let [checked, unchecked, initial] = [(); 3].map(|()| machine(mode, false));
        Self {
            checked,
            unchecked,
            initial,
        }
    }

    /// Bytes of the memory operand, or `None` if there are more than in
    /// [`SIZES`].
    fn operand_size(&mut self) -> Option<u64> {
        let mode = self.initial.mode;
        SIZES.into_iter().find(|&size| {
            copy_state(&self.initial, &mut self.unchecked);
            place_operand(&mut self.unchecked.cpu, mode, MIDDLE, size);
            step(&mut self.unchecked.cpu) != Outcome::PageFault(MIDDLE)
        })
    }

    fn compare(&mut self, map: Map, insn: &[u8]) -> Vec<String> {
        let mode = self.initial.mode;
        let windows = windows(mode);
        let pc = load(&mut self.initial, insn);
        assert_eq!(load(&mut self.checked, insn), pc);
        assert_eq!(load(&mut self.unchecked, insn), pc);
        prepare(&mut self.initial, pc, 0);
        write_operands(&self.initial.memory, pc, false);
        select_everything(&mut self.initial);
        enter_user_mode(&mut self.initial.cpu, mode);
        self.initial.cpu.regs.rflags &= !flags::bits::AC;
        let size = self.operand_size();
        let alignment = size.map_or(1, |size| alignment(mode, map, insn, size));

        let mut found = Vec::new();
        for offset in OFFSETS {
            for machine in [&mut self.checked, &mut self.unchecked] {
                copy_state(&self.initial, machine);
                place_operand(&mut machine.cpu, mode, MIDDLE, ALIGNED - offset);
            }
            self.checked.cpu.regs.rflags |= flags::bits::AC;
            let mut expected = step(&mut self.unchecked.cpu);
            let mut reference = &self.unchecked;
            let outcome = step(&mut self.checked.cpu);
            if offset & (alignment - 1) != 0 {
                expected = Outcome::AlignmentCheck;
                place_operand(&mut self.initial.cpu, mode, MIDDLE, ALIGNED - offset);
                reference = &self.initial;
            }
            if outcome != expected {
                found.push(format!(
                    "+{offset}: {outcome:?} instead of {expected:?} (operand of {size:?} bytes)"
                ));
                continue;
            }
            let changes = differences(&self.checked, reference, flags::bits::AC, &windows);
            found.extend(
                changes
                    .into_iter()
                    .take(2)
                    .map(|change| format!("+{offset}: {change}")),
            );
        }
        found
    }
}

/// Every memory operand of the census in the interpreter.
fn assert_operands_are_checked(mode: Mode) {
    let groups = in_parallel(&encodings(mode), |chunk| {
        let mut machines = Machines::new(mode);
        let mut groups = BTreeMap::new();
        for (map, insn) in chunk.iter().filter(|(_, insn)| !is_unsuitable(mode, insn)) {
            let found = machines.compare(*map, insn);
            if !found.is_empty() {
                groups.insert(
                    group(*map, insn),
                    format!("{insn:02x?} {}", found.join("; ")),
                );
            }
        }
        groups
    });
    assert_none(mode, groups);
}

#[test]
fn mode64_operands_have_their_natural_alignment_at_cpl_3() {
    assert_operands_are_checked(Mode::Long);
}

#[test]
fn mode32_operands_have_their_natural_alignment_at_cpl_3() {
    assert_operands_are_checked(Mode::Protected32);
}

fn assert_native_operands_are_checked(mode: Mode) {
    assert_native_operands_agree(mode, |machine, seed| {
        let offset = OFFSETS[(seed >> 48) as usize & 3];
        place_operand(&mut machine.cpu, mode, MIDDLE, ALIGNED - offset);
        enter_user_mode(&mut machine.cpu, mode);
    });
}

#[test]
fn mode64_native_operands_have_their_natural_alignment_at_cpl_3() {
    assert_native_operands_are_checked(Mode::Long);
}

#[test]
fn mode32_native_operands_have_their_natural_alignment_at_cpl_3() {
    assert_native_operands_are_checked(Mode::Protected32);
}

/// A machine at CPL 3 with alignment checks in front of `code`.
fn user_machine(mode: Mode, code: &[u8]) -> Machine {
    let mut machine = machine(mode, true);
    let pc = machine.load(code);
    machine.reset_cpu();
    place_operand(&mut machine.cpu, mode, MIDDLE, ALIGNED);
    enter_user_mode(&mut machine.cpu, mode);
    machine.cpu.regs.rip = pc;
    machine
}

/// Instructions with implicit operands. RSP is `offset` bytes behind an aligned
/// address, and so are RSI and RDI.
#[test]
fn stack_and_string_operands_have_their_natural_alignment_at_cpl_3() {
    const CODE32: &[(&[u8], u64)] = &[
        (&[0x50], 4),             // push eax
        (&[0x66, 0x50], 2),       // push ax
        (&[0x58], 4),             // pop eax
        (&[0x6A, 1], 4),          // push 1
        (&[0x9C], 4),             // pushfd
        (&[0x9D], 4),             // popfd
        (&[0x60], 4),             // pushad
        (&[0x61], 4),             // popad
        (&[0xC3], 4),             // ret
        (&[0xE8, 0, 0, 0, 0], 4), // call
        (&[0xC8, 8, 0, 0], 4),    // enter 8, 0
        (&[0xA4], 1),             // movsb
        (&[0x66, 0xA5], 2),       // movsw
        (&[0xA5], 4),             // movsd
        (&[0xF3, 0xA5], 4),       // rep movsd
        (&[0xF3, 0xAB], 4),       // rep stosd
        (&[0xAD], 4),             // lodsd
        (&[0xAF], 4),             // scasd
        (&[0xA7], 4),             // cmpsd
    ];
    const CODE64: &[(&[u8], u64)] = &[
        (&[0x50], 8),             // push rax
        (&[0x66, 0x50], 2),       // push ax
        (&[0x58], 8),             // pop rax
        (&[0x9C], 8),             // pushfq
        (&[0x9D], 8),             // popfq
        (&[0xC3], 8),             // ret
        (&[0xE8, 0, 0, 0, 0], 8), // call
        (&[0xC8, 8, 0, 0], 8),    // enter 8, 0
        (&[0x48, 0xA5], 8),       // movsq
        (&[0xF3, 0x48, 0xA5], 8), // rep movsq
        (&[0xF3, 0x48, 0xAB], 8), // rep stosq
        (&[0x48, 0xAD], 8),       // lodsq
        (&[0x48, 0xAF], 8),       // scasq
        (&[0x48, 0xA7], 8),       // cmpsq
    ];
    for (mode, instructions) in [(Mode::Protected32, CODE32), (Mode::Long, CODE64)] {
        for &(code, alignment) in instructions {
            for offset in OFFSETS {
                let mut machine = user_machine(mode, code);
                let regs = &mut machine.cpu.regs;
                regs.rcx = 3;
                regs.rsi = mode.data() + offset;
                regs.rdi = mode.data() + 0x100 + offset;
                regs.rsp = mode.stack() - 0x40 + offset;
                let before = regs.clone();
                let outcome = step(&mut machine.cpu);
                let context = format!("{} {code:02x?} +{offset}: {outcome:?}", mode.name());
                let is_unaligned = offset & (alignment - 1) != 0;
                assert_eq!(
                    outcome == Outcome::AlignmentCheck,
                    is_unaligned,
                    "{context}"
                );
                if is_unaligned {
                    assert_eq!(machine.cpu.regs.rip, before.rip, "{context}");
                    assert_eq!(machine.cpu.regs.rsp, before.rsp, "{context}");
                    assert_eq!(machine.cpu.regs.rdi, before.rdi, "{context}");
                }
            }
        }
    }
}

/// CR0.AM, EFLAGS.AC and CPL 3 are necessary, and nothing else.
#[test]
fn alignment_checks_need_cr0_am_and_eflags_ac_and_cpl_3() {
    const LOAD: &[u8] = &[0x64, 0x8B, 0x03]; // mov eax, fs:[rbx]
    for mode in [Mode::Long, Mode::Protected32] {
        for has_am in [false, true] {
            for has_ac in [false, true] {
                for cpl in [0, 3] {
                    let mut machine = user_machine(mode, LOAD);
                    place_operand(&mut machine.cpu, mode, MIDDLE, ALIGNED - 2);
                    let cpu = &mut machine.cpu;
                    if !has_am {
                        cpu.sregs.cr0 &= !CR0_AM;
                    }
                    if !has_ac {
                        cpu.regs.rflags &= !flags::bits::AC;
                    }
                    if cpl == 0 {
                        cpu.sregs.cs.selector &= !3;
                    }
                    let is_checked = step(cpu) == Outcome::AlignmentCheck;
                    let context = format!("{} AM {has_am} AC {has_ac} CPL {cpl}", mode.name());
                    assert_eq!(is_checked, has_am && has_ac && cpl == 3, "{context}");
                }
            }
        }
    }
}

/// Each element of a gather is an operand of its own. The operand of a masked
/// move has more than 8 bytes, and its elements have no alignment check.
#[test]
fn elements_of_a_gather_have_alignment_checks_at_cpl_3() {
    // vpgatherdd xmm1, fs:[rbx + 4 * xmm2], xmm3
    const GATHER: &[u8] = &[0x64, 0xC4, 0xE2, 0x61, 0x90, 0x0C, 0x93];
    // vpmaskmovd xmm1, xmm3, fs:[rbx]
    const MASKED: &[u8] = &[0x64, 0xC4, 0xE2, 0x61, 0x8C, 0x0B];
    for (code, has_checks) in [(GATHER, true), (MASKED, false)] {
        for offset in OFFSETS {
            let mut machine = user_machine(Mode::Long, code);
            place_operand(&mut machine.cpu, Mode::Long, MIDDLE, ALIGNED - offset);
            machine.cpu.regs.xmm[2] = [0; 2];
            machine.cpu.regs.xmm[3] = [u64::MAX; 2];
            let outcome = step(&mut machine.cpu);
            let is_unaligned = has_checks && offset & 3 != 0;
            assert_eq!(
                outcome == Outcome::AlignmentCheck,
                is_unaligned,
                "{code:02x?} +{offset}: {outcome:?}"
            );
        }
    }
}

/// The processor reads a descriptor with supervisor privilege, so that its
/// alignment does not matter.
#[test]
fn descriptor_loads_have_no_alignment_checks_at_cpl_3() {
    const GDT: u64 = 0x2_0001;
    const USER_DATA: u64 = 0x00CF_F300_0000_FFFF;
    let mut machine = user_machine(Mode::Protected32, &[0x8E, 0xD8]); // mov ds, eax
    let entry = GuestAddress(GDT + 8);
    machine.memory.write_obj(USER_DATA, entry).unwrap();
    machine.cpu.sregs.gdt.base = GDT;
    machine.cpu.sregs.gdt.limit = 0xF;
    machine.cpu.regs.rax = 8 | 3;
    let outcome = step(&mut machine.cpu);
    assert_eq!(outcome, Outcome::Other("Ok(None)".into()));
    assert_eq!(machine.cpu.sregs.ds.selector, 8 | 3);
}

/// POPF turns the checks on for the next instruction, also inside of a region.
#[test]
fn native_code_checks_the_alignment_behind_popf() {
    // popfq; mov eax, fs:[rbx]
    const CODE: &[u8] = &[0x9D, 0x64, 0x8B, 0x03];
    let adjust = |machine: &mut Machine, _: u64| {
        place_operand(&mut machine.cpu, Mode::Long, MIDDLE, ALIGNED - 2);
        enter_user_mode(&mut machine.cpu, Mode::Long);
        let cpu = &mut machine.cpu;
        cpu.regs.rflags &= !flags::bits::AC;
        let image = cpu.regs.rflags | flags::bits::AC;
        cpu.mmu
            .write(cpu.regs.rsp, &image.to_le_bytes(), &cpu.sregs)
            .unwrap();
    };
    let [mut native, mut direct] = [(); 2].map(|()| machine(Mode::Long, true));
    let found = check_from(&mut native, &mut direct, CODE, &adjust);
    assert_eq!(found, Some(Vec::new()));
}

#[test]
fn virtual_8086_code_has_alignment_checks() {
    const MODE: Mode = Mode::Virtual8086;
    for offset in [0, 1] {
        let mut machine = Machine::new(MODE);
        let pc = machine.load(&[0x8B, 0x07]); // mov ax, [bx]
        machine.reset_cpu();
        enter_user_mode(&mut machine.cpu, MODE);
        machine.cpu.regs.rbx += offset;
        machine.cpu.regs.rip = pc;
        let is_checked = step(&mut machine.cpu) == Outcome::AlignmentCheck;
        assert_eq!(is_checked, offset != 0);
    }
}
