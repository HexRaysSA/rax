//! The helper for FXSAVE, FXRSTOR and the XSAVE family against the functions of
//! the SMIR interpreter, which work on a complete interpreter context.

use super::super::jit_mxcsr_masks_all_exceptions;
use super::super::memory::rax_jit_xsave;
use super::census::differential::Random;
use super::census::machine::{Machine, Mode};
use super::*;
use rax_smir::abi::x86_64::GuestRegs;
use rax_smir::ir::memory::{FlatMemory, SmirMemory};
use rax_smir::ir::ops::X86XSaveKind;
use rax_smir_interpreter::context::{ArchRegState, SmirContext, X86RegState};
use rax_smir_interpreter::interpret::SmirInterpreter;
use rax_smir_x86_64::lower::{
    X86_XSAVE_TAG_FXRSTOR as FXRSTOR, X86_XSAVE_TAG_FXSAVE as FXSAVE,
    X86_XSAVE_TAG_REX_W_BIT as WIDE, X86_XSAVE_TAG_XRSTOR as XRSTOR,
    X86_XSAVE_TAG_XRSTORS as XRSTORS, X86_XSAVE_TAG_XSAVE as XSAVE, X86_XSAVE_TAG_XSAVEC as XSAVEC,
    X86_XSAVE_TAG_XSAVEOPT as XSAVEOPT, X86_XSAVE_TAG_XSAVES as XSAVES,
};
use vm_memory::{Bytes, GuestAddress};

const KINDS: [u64; 8] = [
    FXSAVE, FXRSTOR, XSAVE, XSAVEOPT, XSAVEC, XSAVES, XRSTOR, XRSTORS,
];
/// All components that XCR0 can enable, and a reserved bit.
const REQUESTS: u64 = 0x802E7;
const FSW_ES: u16 = 1 << 7;

const PAGE: u64 = 0x1000;
/// Page directory entry for the operands of [`Mode::Long`].
const DIRECTORY_ENTRY: GuestAddress = GuestAddress(0x3008);
const PAGE_TABLE: u64 = 0x5000;
const PRESENT: u64 = 0x7;
const DIRTY: u64 = 0x40;
/// Physical pages of the first two linear pages, in the reverse order and not
/// next to each other.
const PHYSICAL: [u64; 2] = [0x20_9000, 0x20_6000];

/// Places of the area: within a page, at its end, and across the end at the
/// legacy region, the header and the components.
const OFFSETS: [u64; 10] = [
    0, 0x340, 0x580, 0x840, 0xA80, 0xC40, 0xDC0, 0xE00, 0xF80, 0xFC0,
];

fn machine() -> Machine {
    let machine = Machine::new(Mode::Long);
    let write = |entry: u64, address| machine.memory.write_obj(entry, address).unwrap();
    for (page, physical) in (0u64..).zip(PHYSICAL) {
        write(physical | PRESENT, GuestAddress(PAGE_TABLE + page * 8));
    }
    write(PAGE_TABLE | PRESENT, DIRECTORY_ENTRY);
    machine
}

fn read_pages(machine: &Machine) -> Vec<u8> {
    let mut pages = vec![0; 2 * PAGE as usize];
    for (bytes, physical) in pages.chunks_mut(PAGE as usize).zip(PHYSICAL) {
        let address = GuestAddress(physical);
        machine.memory.read_slice(bytes, address).unwrap();
    }
    pages
}

fn write_pages(machine: &Machine, pages: &[u8]) {
    for (bytes, physical) in pages.chunks(PAGE as usize).zip(PHYSICAL) {
        let address = GuestAddress(physical);
        machine.memory.write_slice(bytes, address).unwrap();
    }
}

fn registers(context: &SmirContext) -> &X86RegState {
    let ArchRegState::X86_64(registers) = &context.arch_regs else {
        unreachable!("the context belongs to an x86-64 guest");
    };
    registers
}

/// A register file in which each component can have its initial state.
fn random_context(random: &mut Random) -> SmirContext {
    let mut context = SmirContext::new_x86_64();
    let ArchRegState::X86_64(state) = &mut context.arch_regs else {
        unreachable!("the context belongs to an x86-64 guest");
    };
    let filled = random.next();
    let mut value = |component: u32| {
        let value = random.next();
        if filled >> component & 1 == 0 {
            return 0;
        }
        value
    };
    state.x87.init();
    if value(0) != 0 {
        state.x87.control_word = value(0) as u16;
        state.x87.status_word = value(0) as u16 & !FSW_ES;
        state.x87.instr_ptr = value(0);
        state.x87.data_ptr = value(0);
        state.x87.last_opcode = value(0) as u16 & 0x7FF;
        for register in &mut state.x87.regs {
            let (low, high) = (value(0), value(0));
            // Zeros and special values as well as normal numbers.
            let low = if high & 0x3_0000 == 0 { 0 } else { low };
            register[..8].copy_from_slice(&low.to_le_bytes());
            let high = high as u16 & if high & 0xC_0000 == 0 { 0x8000 } else { 0xFFFF };
            register[8..].copy_from_slice(&high.to_le_bytes());
        }
        state.x87.restore_abridged_tag_word(value(0) as u8);
    }
    for (index, lanes) in state.xmm.iter_mut().enumerate() {
        for (lane, word) in lanes[..8].iter_mut().enumerate() {
            *word = value(match (index, lane) {
                (16.., _) => 7,
                (_, 0 | 1) => 1,
                (_, 2 | 3) => 2,
                _ => 6,
            });
        }
    }
    state.k = std::array::from_fn(|_| value(5));
    state.pkru = value(9) as u32;
    for register in &mut state.gpr[16..] {
        *register = value(19);
    }
    let control = random.next();
    // One state in eight has unmasked exceptions.
    let masks = if control >> 32 & 7 == 0 { 0 } else { 0x1F80 };
    state.mxcsr = match control >> 40 & 3 {
        0 => 0x1F80,
        _ => control as u32 & 0xFFFF | masks,
    };
    state.xcr0 = match control >> 48 & 3 {
        0 => 7,
        1 => REQUESTS,
        _ => random.next() & REQUESTS | 1,
    };
    state.cs_l = control >> 56 & 3 != 0;
    context
}

/// The register file of a region with the registers of `context`. `active` is
/// the mode in which it transfers the vector registers.
fn native_registers(context: &SmirContext, machine: &mut Machine, active: u64) -> GuestRegs {
    let from = registers(context);
    let mut to = GuestRegs {
        cr0: machine.cpu.sregs.cr0 & !0xC,
        cr4: machine.cpu.sregs.cr4,
        vector_active: active,
        mxcsr: from.mxcsr,
        pkru: from.pkru,
        xcr0: from.xcr0,
        cs_l: from.cs_l.into(),
        x87_control_word: from.x87.control_word.into(),
        x87_status_word: from.x87.status_word.into(),
        x87_tag_word: from.x87.tag_word.into(),
        x87_data_ptr: from.x87.data_ptr,
        x87_instr_ptr: from.x87.instr_ptr,
        x87_last_opcode: from.x87.last_opcode.into(),
        ..GuestRegs::default()
    };
    to.gpr[16..].copy_from_slice(&from.gpr[16..]);
    for (index, value) in from.x87.regs.iter().enumerate() {
        to.x87_payload[index] = u64::from_le_bytes(*value.first_chunk().unwrap());
        to.x87_payload_high[index] = u16::from_le_bytes(*value.last_chunk().unwrap()).into();
    }
    for (lanes, value) in to.zmm.iter_mut().zip(&from.xmm) {
        lanes.copy_from_slice(&value[..8]);
    }
    if active != 0 {
        to.k = from.k;
    }
    machine.cpu.regs.k = from.k;
    machine.cpu.pkru = from.pkru;
    to.ctx = &raw mut machine.cpu as u64;
    to
}

/// The effect of `tag` on `context` and the area at `address`. `None` if the
/// instruction faults or native code must not go on behind it.
fn interpret(
    context: &SmirContext,
    memory: &mut FlatMemory,
    address: u64,
    tag: u64,
    requested: u64,
    active: u64,
) -> Option<SmirContext> {
    let wide = tag & WIDE != 0;
    let mut result = SmirContext::new_x86_64();
    result.arch_regs = context.arch_regs.clone();
    let mut is_restore = false;
    match tag & 0xFF {
        FXSAVE => {
            // The direct handler checks the whole region in each mode.
            memory.probe(address, 464, true).ok()?;
            let image = SmirInterpreter::x86_fxsave_image(context, wide);
            memory.write(address, &image).ok()?;
        }
        kind @ (XSAVE | XSAVEOPT) => {
            let kind = if kind == XSAVE {
                X86XSaveKind::XSave
            } else {
                X86XSaveKind::XSaveOpt
            };
            SmirInterpreter::save_x86_xsave_standard(
                context, memory, address, wide, requested, kind,
            )
            .ok()?;
        }
        XSAVEC | XSAVES => {
            SmirInterpreter::save_x86_xsave_compacted(context, memory, address, wide, requested)
                .ok()?;
        }
        FXRSTOR => {
            is_restore = true;
            let mut image = [0; 512];
            memory.read(address, &mut image).ok()?;
            if u32::from_le_bytes(image[24..28].try_into().unwrap()) >> 16 != 0 {
                return None;
            }
            SmirInterpreter::restore_x86_fxsave_image(&mut result, &image, wide);
        }
        kind => {
            is_restore = true;
            let supervisor = kind == XRSTORS;
            let is_valid = SmirInterpreter::restore_x86_xsave(
                &mut result,
                memory,
                address,
                wide,
                requested,
                supervisor,
            );
            if !matches!(is_valid, Ok(true)) {
                return None;
            }
        }
    }
    let state = registers(&result);
    let unmasks = active != 0 && !jit_mxcsr_masks_all_exceptions(state.mxcsr);
    if is_restore && (unmasks || state.x87.status_word & FSW_ES != 0) {
        return None;
    }
    Some(result)
}

/// Fill the area at `offset` for a restore from other registers: with an image
/// of the instruction that belongs to `tag`, and sometimes with an invalid one.
fn prepare_area(memory: &mut FlatMemory, offset: u64, tag: u64, random: &mut Random) {
    let source = random_context(random);
    let choice = random.next();
    let wide = choice & 1 != 0;
    let requested = match choice >> 1 & 3 {
        0 => 7,
        1 => REQUESTS,
        _ => random.next(),
    };
    // A restore needs zeros in the reserved part of the header, which the saving
    // instructions leave alone.
    let _ = memory.write(offset + 512, &[0; 64]);
    let saved = if matches!(tag & 0xFF, FXRSTOR) {
        interpret(&source, memory, offset, FXSAVE, 0, 0)
    } else if tag & 0xFF == XRSTORS || choice & 8 == 0 {
        let tag = XSAVEC | if wide { WIDE } else { 0 };
        interpret(&source, memory, offset, tag, requested, 0)
    } else {
        interpret(&source, memory, offset, XSAVE, requested, 0)
    };
    if saved.is_none() || choice >> 8 & 7 != 0 {
        return;
    }
    // Change one byte of the control words, MXCSR or the header.
    let place = match choice >> 16 & 3 {
        0 => 2 + (choice >> 24 & 1),
        1 => 24 + (choice >> 24 & 3),
        _ => 512 + (choice >> 24 & 31),
    };
    let _ = memory.write(offset + place, &[(choice >> 32) as u8]);
}

/// The first part of the register files that differs.
fn difference(first: &GuestRegs, second: &GuestRegs) -> Option<(String, String)> {
    let parts = |state: &GuestRegs| {
        [
            format!("{:x?}", state.gpr),
            format!("{:x?}", state.zmm),
            format!("{:x?}", state.k),
            format!("mxcsr {:x} pkru {:x}", state.mxcsr, state.pkru),
            format!(
                "x87 {:x} {:x} {:x} {:x} {:x} {:x}",
                state.x87_control_word,
                state.x87_status_word,
                state.x87_tag_word,
                state.x87_instr_ptr,
                state.x87_data_ptr,
                state.x87_last_opcode
            ),
            format!("{:x?} {:x?}", state.x87_payload, state.x87_payload_high),
        ]
    };
    let mut pairs = parts(first).into_iter().zip(parts(second));
    pairs.find(|(first, second)| first != second)
}

/// Run the helper with and without the translation of the whole area, against
/// the interpreter. Returns whether the instruction completes.
fn examine(machine: &mut Machine, tag: u64, offset: u64, random: &mut Random) -> bool {
    let context = random_context(random);
    let choice = random.next();
    let active = [0, 1, 3, 4][(choice & 3) as usize];
    let requested = match choice >> 2 & 7 {
        0 => 7,
        1 => u64::MAX,
        _ => random.next(),
    };
    // Without the second page, an access to it faults.
    let has_second = choice >> 5 & 7 != 0;
    let pages = if has_second { 2 } else { 1 };
    let mut expected_memory = FlatMemory::new((pages * PAGE) as usize);
    let fill: Vec<u8> = (0..pages * PAGE / 8)
        .flat_map(|_| random.next().to_le_bytes())
        .collect();
    expected_memory.write(0, &fill).unwrap();
    if matches!(tag & 0xFF, FXRSTOR | XRSTOR | XRSTORS) {
        prepare_area(&mut expected_memory, offset, tag, random);
    }
    let mut before = vec![0; (2 * PAGE) as usize];
    let used = (pages * PAGE) as usize;
    expected_memory.read(0, &mut before[..used]).unwrap();
    let expected = interpret(
        &context,
        &mut expected_memory,
        offset,
        tag,
        requested,
        active,
    );
    let what = format!(
        "tag {tag:#x} at {offset:#x} requests {requested:#x} of {:#x}, mode {active}, second page \
         {has_second}",
        registers(&context).xcr0
    );
    let mut after = before.clone();
    if expected.is_some() {
        expected_memory.read(0, &mut after[..used]).unwrap();
    }

    for logs in [false, true] {
        write_pages(machine, &before);
        let entry = if has_second { PHYSICAL[1] | PRESENT } else { 0 };
        machine
            .memory
            .write_obj(entry, GuestAddress(PAGE_TABLE + 8))
            .unwrap();
        machine.cpu.mmu.flush_tlb();
        let mut state = native_registers(&context, machine, active);
        (state.gpr[0], state.gpr[2]) = (requested & 0xFFFF_FFFF, requested >> 32);
        state.gpr[0] |= 0x55 << 32;
        let old = state;
        machine.cpu.jit_mem_log = logs.then(Vec::new);

        let address = Mode::Long.data() + offset;
        // SAFETY: `state` is alive, and its context is the CPU of this test,
        // which nothing else uses during the call.
        let completed = unsafe { rax_jit_xsave(&mut state, address, tag) };

        machine.cpu.jit_mem_log = None;
        let masks = machine.cpu.regs.k;
        assert_eq!(completed, u64::from(expected.is_some()), "{what}");
        assert_eq!(read_pages(machine), after, "{what}, log {logs}");
        let mut wanted = old;
        let mut wanted_masks = registers(&context).k;
        if let Some(expected) = &expected {
            wanted = native_registers(expected, machine, active);
            (wanted.gpr[0], wanted.gpr[2]) = (old.gpr[0], old.gpr[2]);
            wanted_masks = registers(expected).k;
        }
        if active == 0 {
            assert_eq!(masks, wanted_masks, "{what}, log {logs}");
        }
        assert_eq!(difference(&state, &wanted), None, "{what}, log {logs}");
    }
    expected.is_some()
}

#[test]
fn the_helper_transfers_what_the_interpreter_does() {
    let mut machine = machine();
    let mut random = Random(0x5A7E_A4EA);
    let mut completed = [0; KINDS.len()];
    let mut refused = 0;
    for _ in 0..24 {
        for offset in OFFSETS {
            for (kind, count) in KINDS.into_iter().zip(&mut completed) {
                for tag in [kind, kind | WIDE] {
                    if examine(&mut machine, tag, offset, &mut random) {
                        *count += 1;
                    } else {
                        refused += 1;
                    }
                }
            }
        }
    }
    println!("[save-area] completed={completed:?} refused={refused}");
    assert!(completed.iter().all(|&count| count > 100), "{completed:?}");
    assert!(refused > 100);
}

/// The interpreter has to drop what it derived from the code in a page, also if
/// none of it is native.
#[test]
fn a_save_to_a_page_with_code_is_left_to_the_interpreter() {
    let mut machine = machine();
    let mut context = SmirContext::new_x86_64();
    let ArchRegState::X86_64(state) = &mut context.arch_regs else {
        unreachable!("the context belongs to an x86-64 guest");
    };
    // XSAVEC stores the x87 state because it is not the initial one.
    (state.xcr0, state.cs_l, state.x87.control_word) = (7, true, 0x027F);
    // The area reaches into both pages.
    let address = Mode::Long.data() + PAGE - 256;
    let before = read_pages(&machine);
    for (code, expected) in [(None, 1), (Some(0), 0), (Some(PAGE), 0)] {
        machine.cpu.mmu.clear_code_pages();
        if let Some(page) = code {
            machine.cpu.mmu.mark_code_page(Mode::Long.data() + page);
        }
        for tag in [FXSAVE, XSAVE, XSAVEOPT, XSAVEC, XSAVES] {
            write_pages(&machine, &before);
            let mut state = native_registers(&context, &mut machine, 0);
            state.gpr[0] = 7;
            // SAFETY: as in `examine`.
            let completed = unsafe { rax_jit_xsave(&mut state, address, tag) };
            assert_eq!(completed, expected, "tag {tag}, code at {code:x?}");
            let is_unchanged = read_pages(&machine) == before;
            assert_eq!(is_unchanged, expected == 0, "tag {tag}, code at {code:x?}");
        }
    }
}

/// XRSTOR reads all components with the protection keys in front of it, and the
/// next instruction uses the new ones, also for a page in the inline TLB.
#[test]
fn restored_protection_keys_apply_behind_the_instruction() {
    const CR4_PKE: u64 = 1 << 22;
    const PROTECTION_KEY_1: u64 = 1 << 59;
    const PKRU: u64 = 1 << 9;
    const APX: u64 = 1 << 19;
    /// No access to pages with key 1.
    const DENIED: u64 = 0b1100;
    // MOV RCX, [RBX]; XRSTOR64 [RBX]; MOV RCX, [RBX + 8]; HLT.
    let code = [
        0x48, 0x8B, 0x0B, 0x48, 0x0F, 0xAE, 0x2B, 0x48, 0x8B, 0x4B, 0x08, 0xF4,
    ];
    let registers: [u64; 16] = std::array::from_fn(|index| 0x1111 * (index as u64 + 1));

    let mut machine = machine();
    let word = |machine: &Machine, offset: u64, value: u64| {
        let address = GuestAddress(PHYSICAL[0] + offset);
        machine.memory.write_obj(value, address).unwrap();
    };
    for (page, physical) in (0u64..).zip(PHYSICAL) {
        let entry = GuestAddress(PAGE_TABLE + page * 8);
        let value = physical | PRESENT | PROTECTION_KEY_1;
        machine.memory.write_obj(value, entry).unwrap();
    }
    for verified in [false, true] {
        for pkru in [0, DENIED] {
            let pc = machine.load(&code);
            word(&machine, 0, 0x5555);
            word(&machine, 8, 0x6666);
            for offset in (512..576).step_by(8) {
                word(&machine, offset, 0);
            }
            word(&machine, 512, PKRU | APX);
            word(&machine, 2688, pkru);
            for (index, value) in (0u64..).zip(registers) {
                word(&machine, 960 + 8 * index, value);
            }
            let cpu = &mut machine.cpu;
            cpu.sregs.cr4 |= CR4_PKE;
            cpu.regs.rax = PKRU | APX;
            cpu.regs.rdx = 0;
            cpu.mmu.flush_tlb();
            let region = cpu
                .jit_compile_region_with_options(true, true, None)
                .unwrap()
                .expect("the instructions compile");
            if verified {
                cpu.jit_run_region_verified(&region);
            } else {
                cpu.jit_run_region_native(&region);
            }

            let what = format!("PKRU {pkru:#x}, verified {verified}");
            let (stop, loaded) = if pkru == 0 { (11, 0x6666) } else { (7, 0x5555) };
            assert_eq!(cpu.regs.rip - pc, stop, "{what}");
            assert_eq!(cpu.regs.rcx, loaded, "{what}");
            assert_eq!(u64::from(cpu.pkru), pkru, "{what}");
            let found: [u64; 16] = std::array::from_fn(|index| cpu.get_reg(16 + index as u8, 8));
            assert_eq!(found, registers, "{what}");
        }
    }
}

/// A page without a part of the requested components stays clean.
#[test]
fn a_page_that_the_instruction_does_not_write_stays_clean() {
    const OPMASK: u64 = 1 << 5;
    const LEGACY_IN_FRONT: u64 = PAGE - 512;
    let mut machine = machine();
    let mut context = SmirContext::new_x86_64();
    let ArchRegState::X86_64(state) = &mut context.arch_regs else {
        unreachable!("the context belongs to an x86-64 guest");
    };
    (state.xcr0, state.k, state.cs_l) = (REQUESTS, [7; 8], true);
    for (requested, tag, dirty) in [
        (OPMASK, XSAVE, [false, true]),
        (OPMASK, XSAVEC, [false, true]),
        (OPMASK | 1, XSAVE, [true, true]),
        // The x87 state is the initial one.
        (OPMASK | 1, XSAVEC, [false, true]),
        (0, FXSAVE, [true, false]),
    ] {
        for (page, physical) in (0u64..).zip(PHYSICAL) {
            let entry = GuestAddress(PAGE_TABLE + page * 8);
            machine.memory.write_obj(physical | PRESENT, entry).unwrap();
        }
        machine.cpu.mmu.flush_tlb();
        let mut state = native_registers(&context, &mut machine, 0);
        state.gpr[0] = requested;
        let address = Mode::Long.data() + LEGACY_IN_FRONT;
        // SAFETY: as in `examine`.
        assert_eq!(unsafe { rax_jit_xsave(&mut state, address, tag) }, 1);
        let found = [0, 1].map(|page| {
            let entry = GuestAddress(PAGE_TABLE + page * 8);
            machine.memory.read_obj::<u64>(entry).unwrap() & DIRTY != 0
        });
        assert_eq!(found, dirty, "tag {tag} requests {requested:#x}");
    }
}
