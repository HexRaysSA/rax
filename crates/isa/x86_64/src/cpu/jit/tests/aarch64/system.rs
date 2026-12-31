//! System instructions with a native form, with and without the right to use
//! them.

use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::{Pair, run_region};
use crate::cpu::jit::profile::InsnClass;

const CODE: u64 = 0x10_0000;
/// Distance between two programs.
const SLOT: u64 = 0x40;
const LIMIT: u64 = 100;

const IF: u64 = 1 << 9;
const IOPL: u64 = 3 << 12;
const CR4_PVI: u64 = 1 << 1;
const CR4_FSGSBASE: u64 = 1 << 16;
const CR4_SMAP: u64 = 1 << 21;

type Instruction = (&'static str, &'static [u8]);
type Setting = (&'static str, fn(&mut Machine));

/// Put the CPU at privilege level 3.
fn enter_user_mode(machine: &mut Machine) {
    let sregs = &mut machine.cpu.sregs;
    sregs.cs.selector |= 3;
    sregs.ss.selector |= 3;
}

/// All programs of `length` instructions.
fn programs(instructions: &[Instruction], length: usize) -> Vec<(String, Vec<u8>)> {
    let mut programs = vec![(String::new(), Vec::new())];
    for _ in 0..length {
        programs = programs
            .iter()
            .flat_map(|(name, code)| {
                instructions.iter().map(move |(next, bytes)| {
                    let name = format!("{name}{next}; ");
                    (name, [code.as_slice(), bytes].concat())
                })
            })
            .collect();
    }
    programs
}

/// Run each program twice in every setting. The second run finds the pages in
/// the translation tables of native code.
fn assert_programs_agree(pair: &mut Pair, programs: &[(String, Vec<u8>)], settings: &[Setting]) {
    for ((name, code), pc) in programs.iter().zip((CODE..).step_by(SLOT as usize)) {
        assert!(code.len() < SLOT as usize && pc < CODE + 0x10_0000);
        for (setting, set_up) in settings {
            for round in 0..2 {
                pair.load(pc, code);
                pair.both(set_up);
                pair.assert_agrees(LIMIT, &format!("{name}with {setting}, round {round}"));
            }
        }
    }
}

/// STI inhibits interrupts for one instruction, which can be the last one of a
/// region, fault or need the interpreter.
#[test]
fn the_interrupt_flag_and_its_shadow_match_the_interpreter() {
    const INSTRUCTIONS: [Instruction; 6] = [
        ("sti", &[0xFB]),
        ("cli", &[0xFA]),
        ("inc eax", &[0xFF, 0xC0]),
        ("pushfq; pop rdx", &[0x9C, 0x5A]),
        ("smsw eax", &[0x0F, 0x01, 0xE0]),
        // Behind the memory of the machine.
        (
            "mov rax, [400000h]",
            &[0x48, 0x8B, 0x04, 0x25, 0, 0, 0x40, 0],
        ),
    ];
    const SETTINGS: [Setting; 6] = [
        ("CPL 0, IF 0", |machine| machine.cpu.regs.rflags &= !IF),
        ("CPL 0, IF 1", |machine| machine.cpu.regs.rflags |= IF),
        ("a shadow", |machine| {
            machine.cpu.regs.rflags |= IF;
            machine.cpu.interrupt_inhibit = true;
        }),
        ("CPL 3, IOPL 0", enter_user_mode),
        ("CPL 3, IOPL 3", |machine| {
            enter_user_mode(machine);
            machine.cpu.regs.rflags |= IOPL;
            machine.cpu.regs.rflags &= !IF;
        }),
        ("CPL 3, PVI", |machine| {
            enter_user_mode(machine);
            machine.cpu.sregs.cr4 |= CR4_PVI;
        }),
    ];
    let mut pair = Pair::new(Mode::Long);
    assert_programs_agree(&mut pair, &programs(&INSTRUCTIONS, 3), &SETTINGS);
}

/// The interrupt shadow lasts until the run loop has the fault of the instruction
/// behind STI. Nothing else reports it if the run ends in front of it.
#[test]
fn a_fault_that_is_not_delivered_yet_leaves_the_interrupt_shadow() {
    // STI; MOV RAX, [400000h]
    const PROGRAM: &[u8] = &[0xFB, 0x48, 0x8B, 0x04, 0x25, 0, 0, 0x40, 0];
    for verify in [false, true] {
        let mut pair = Pair::new(Mode::Long);
        pair.load(CODE, PROGRAM);
        let cpu = &mut pair.native.cpu;
        cpu.jit_host.verify = verify;
        cpu.regs.rflags &= !IF;
        assert!(run_region(cpu, LIMIT));
        assert_eq!((cpu.regs.rip, cpu.interrupt_inhibit), (CODE + 1, true));
        // Verification repeats the instruction instead.
        assert_eq!(cpu.jit_report_fault().is_some(), !verify);
        assert_eq!(cpu.interrupt_inhibit, verify);
    }
}

/// Supervisor code reaches user pages only between STAC and CLAC, also if an
/// earlier access has already found the page.
#[test]
fn supervisor_accesses_to_user_pages_follow_ac() {
    // The runtime has a function for each kind of access.
    const INSTRUCTIONS: [Instruction; 8] = [
        ("stac", &[0x0F, 0x01, 0xCB]),
        ("clac", &[0x0F, 0x01, 0xCA]),
        ("add [rbx], rax", &[0x48, 0x01, 0x03]),
        ("mov rdx, [rbx]", &[0x48, 0x8B, 0x13]),
        ("add [rsp], rax", &[0x48, 0x01, 0x04, 0x24]),
        ("smsw ecx", &[0x0F, 0x01, 0xE1]),
        ("movups xmm1, [rbx]", &[0x0F, 0x10, 0x0B]),
        ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B]),
    ];
    const SETTINGS: [Setting; 2] = [
        ("SMAP", |machine| {
            machine.cpu.sregs.cr4 |= CR4_SMAP;
            machine.cpu.regs.rsp = 0x8000;
        }),
        ("SMAP and AC", |machine| {
            machine.cpu.sregs.cr4 |= CR4_SMAP;
            machine.cpu.regs.rsp = 0x8000;
            machine.cpu.regs.rflags |= 1 << 18;
        }),
    ];
    let programs = programs(&INSTRUCTIONS, 4);
    for verify in [false, true] {
        let mut pair = supervisor_code_and_user_data();
        pair.native.cpu.jit_host.verify |= verify;
        assert_programs_agree(&mut pair, &programs, &SETTINGS);
    }
}

/// Two machines in which only the operands are in a user page.
fn supervisor_code_and_user_data() -> Pair {
    const PAGE_DIRECTORY: u64 = 0x3000;
    const SUPERVISOR_PAGE: u64 = 0x83;
    let mut pair = Pair::new(Mode::Long);
    pair.both(|machine| {
        machine
            .memory
            .write_obj(SUPERVISOR_PAGE, GuestAddress(PAGE_DIRECTORY))
            .unwrap();
    });
    pair
}

/// Copies between the kernel and user pages change AC all the time.
#[test]
fn changes_of_ac_keep_the_translations_of_native_code() {
    // L: STAC; MOV RAX, [RBX]; CLAC; ADD [RSP], RAX; DEC ECX; JNZ L.
    const LOOP: [u8; 17] = [
        0x0F, 0x01, 0xCB, 0x48, 0x8B, 0x03, 0x0F, 0x01, 0xCA, 0x48, 0x01, 0x04, 0x24, 0xFF, 0xC9,
        0x75, 0xEF,
    ];
    const PASSES: u64 = 1000;
    let mut pair = supervisor_code_and_user_data();
    pair.native.cpu.jit_host.verify = false;
    pair.load(CODE, &LOOP);
    pair.both(|machine| {
        machine.cpu.sregs.cr4 |= CR4_SMAP;
        machine.cpu.regs.rsp = 0x8000;
        machine.cpu.regs.rcx = PASSES;
    });
    let stop = pair.assert_agrees(PASSES * 10, "loop");
    assert_eq!((stop.reason.as_str(), stop.retired), ("end", PASSES * 6));
    let calls = pair.native.cpu.jit_host.interpreter_calls;
    assert!(calls < 10, "{calls} interpreter calls");

    // Neither of them calls the runtime.
    let cpu = &mut pair.native.cpu;
    cpu.regs.rip = CODE;
    let region = cpu.jit_compile_region_with_edge_exits(true).unwrap();
    let profile = region.expect("the loop is a region").profile;
    for pc in [CODE, CODE + 6] {
        assert_eq!(profile.class_at(pc), Some(InsnClass::Native), "{pc:#x}");
    }
}

#[test]
fn stac_and_clac_need_privilege() {
    const PROGRAMS: [Instruction; 2] = [
        ("inc eax; stac", &[0xFF, 0xC0, 0x0F, 0x01, 0xCB]),
        ("inc eax; clac", &[0xFF, 0xC0, 0x0F, 0x01, 0xCA]),
    ];
    const SETTINGS: [Setting; 2] = [
        ("CPL 3", enter_user_mode),
        ("CPL 3 and AC", |machine| {
            enter_user_mode(machine);
            machine.cpu.regs.rflags |= 1 << 18;
        }),
    ];
    let mut pair = Pair::new(Mode::Long);
    assert_programs_agree(&mut pair, &programs(&PROGRAMS, 1), &SETTINGS);
}

/// Bases that instructions write, read back and use for a load.
#[test]
fn segment_bases_match_the_interpreter() {
    const WRITES: [Instruction; 8] = [
        ("wrfsbase rax", &[0xF3, 0x48, 0x0F, 0xAE, 0xD0]),
        ("wrfsbase eax", &[0xF3, 0x0F, 0xAE, 0xD0]),
        ("wrgsbase rax", &[0xF3, 0x48, 0x0F, 0xAE, 0xD8]),
        ("wrgsbase eax", &[0xF3, 0x0F, 0xAE, 0xD8]),
        ("rdfsbase eax", &[0xF3, 0x0F, 0xAE, 0xC0]),
        ("rdgsbase rax", &[0xF3, 0x48, 0x0F, 0xAE, 0xC8]),
        ("swapgs", &[0x0F, 0x01, 0xF8]),
        (
            "mov rdx, gs:[16]",
            &[0x65, 0x48, 0x8B, 0x14, 0x25, 16, 0, 0, 0],
        ),
    ];
    // RDFSBASE RCX; RDGSBASE RSI; MOV RDI, FS:[16].
    const USES: [u8; 19] = [
        0xF3, 0x48, 0x0F, 0xAE, 0xC1, 0xF3, 0x48, 0x0F, 0xAE, 0xCE, 0x64, 0x48, 0x8B, 0x3C, 0x25,
        16, 0, 0, 0,
    ];
    const SETTINGS: [Setting; 3] = [
        ("CPL 0", |_| {}),
        ("CPL 3", enter_user_mode),
        ("CR4.FSGSBASE = 0", |machine| {
            machine.cpu.sregs.cr4 &= !CR4_FSGSBASE;
        }),
    ];
    let mut pair = Pair::new(Mode::Long);
    let data = pair.native.mode.data();
    let values = [
        data,
        data | (1 << 32),
        0x7FFF_FFFF_FFFF,
        0x8000_0000_0000,
        0xFFFF_7FFF_FFFF_FFFF,
        0xFFFF_8000_0000_0000,
        !0,
    ];
    let programs = programs(&WRITES, 2);
    for ((name, code), pc) in programs.iter().zip((CODE..).step_by(SLOT as usize)) {
        let code = [code.as_slice(), &USES].concat();
        for (setting, set_up) in SETTINGS {
            for value in values {
                pair.load(pc, &code);
                pair.both(|machine| {
                    machine.cpu.regs.rax = value;
                    machine.cpu.sregs.fs.base = data + 0x20;
                    machine.cpu.sregs.gs.base = data + 0x40;
                    machine.cpu.kernel_gs_base = data + 0x60;
                    set_up(machine);
                });
                pair.assert_agrees(LIMIT, &format!("{name}with {setting}, RAX = {value:#x}"));
            }
        }
    }
}

#[test]
fn control_registers_match_the_interpreter() {
    // INC EDX; MOV RAX or R9, CR0, CR2, CR3 or CR4.
    const LONG: [Instruction; 5] = [
        ("mov rax, cr0", &[0xFF, 0xC2, 0x0F, 0x20, 0xC0]),
        ("mov rax, cr2", &[0xFF, 0xC2, 0x0F, 0x20, 0xD0]),
        ("mov rax, cr3", &[0xFF, 0xC2, 0x0F, 0x20, 0xD8]),
        ("mov rax, cr4", &[0xFF, 0xC2, 0x0F, 0x20, 0xE0]),
        ("mov r9, cr2", &[0xFF, 0xC2, 0x41, 0x0F, 0x20, 0xD1]),
    ];
    const SETTINGS: [Setting; 2] = [
        ("CPL 0", |machine| {
            machine.cpu.sregs.cr2 = 0xFFFF_8123_4567_89AB;
        }),
        ("CPL 3", enter_user_mode),
    ];
    for (mode, instructions) in [
        (Mode::Long, &LONG[..]),
        (Mode::Protected32, &LONG[..4]),
        (Mode::Real16, &LONG[..4]),
    ] {
        let mut pair = Pair::new(mode);
        let settings = if mode == Mode::Real16 {
            &SETTINGS[..1]
        } else {
            &SETTINGS
        };
        assert_programs_agree_in(&mut pair, mode, &programs(instructions, 1), settings);
    }
}

/// Like [`assert_programs_agree`] in a mode whose code is somewhere else.
fn assert_programs_agree_in(
    pair: &mut Pair,
    mode: Mode,
    programs: &[(String, Vec<u8>)],
    settings: &[Setting],
) {
    let start = if mode == Mode::Real16 { 0x4000 } else { CODE };
    for ((name, code), pc) in programs.iter().zip((start..).step_by(SLOT as usize)) {
        for (setting, set_up) in settings {
            for round in 0..2 {
                pair.load(pc, code);
                pair.both(set_up);
                let label = format!("{} {name}with {setting}, round {round}", mode.name());
                pair.assert_agrees(LIMIT, &label);
            }
        }
    }
}

/// MONITOR reads the byte at the address in rAX with the faults of a load. RCX
/// has no extensions, and neither instruction is available to user code.
#[test]
fn monitor_and_mwait_match_the_interpreter() {
    const INSTRUCTIONS: [Instruction; 6] = [
        ("inc edx; monitor", &[0xFF, 0xC2, 0x0F, 0x01, 0xC8]),
        ("inc edx; mwait", &[0xFF, 0xC2, 0x0F, 0x01, 0xC9]),
        (
            "inc edx; monitor ss:",
            &[0xFF, 0xC2, 0x36, 0x0F, 0x01, 0xC8],
        ),
        (
            "inc edx; monitor fs:",
            &[0xFF, 0xC2, 0x64, 0x0F, 0x01, 0xC8],
        ),
        (
            "inc edx; monitor gs:",
            &[0xFF, 0xC2, 0x65, 0x0F, 0x01, 0xC8],
        ),
        (
            "inc edx; monitor addr",
            &[0xFF, 0xC2, 0x67, 0x0F, 0x01, 0xC8],
        ),
    ];
    const SETTINGS: [Setting; 7] = [
        ("CPL 0", |_| {}),
        ("ECX = 1", |machine| machine.cpu.regs.rcx = 1),
        ("RCX = 2^32", |machine| machine.cpu.regs.rcx = 1 << 32),
        ("CPL 3", enter_user_mode),
        // Behind the memory of the machine.
        ("an unusable address", |machine| {
            machine.cpu.regs.rax = 0x40_0000
        }),
        ("an address that is not canonical", |machine| {
            machine.cpu.regs.rax |= 1 << 63
        }),
        ("a high address", |machine| {
            machine.cpu.regs.rax |= 0x1234 << 32
        }),
    ];
    for mode in [
        Mode::Long,
        Mode::Protected32,
        Mode::Real16,
        Mode::Virtual8086,
    ] {
        let mut pair = Pair::new(mode);
        let start = if mode.is_16_bit() { 0x4000 } else { CODE };
        for ((name, code), pc) in INSTRUCTIONS.iter().zip((start..).step_by(SLOT as usize)) {
            for (setting, set_up) in &SETTINGS {
                if mode.is_16_bit() && *setting == "CPL 3" {
                    continue;
                }
                for round in 0..2 {
                    pair.load(pc, code);
                    pair.both(|machine| {
                        let data = machine.mode.data();
                        let sregs = &mut machine.cpu.sregs;
                        let segments = [&mut sregs.ss, &mut sregs.fs, &mut sregs.gs];
                        for (segment, distance) in segments.into_iter().zip([0x40, 0x1000, 0x2000])
                        {
                            segment.base = distance;
                        }
                        machine.cpu.regs.rax = data;
                        machine.cpu.regs.rcx = 0;
                        set_up(machine);
                    });
                    let label = format!("{} {name} with {setting}, round {round}", mode.name());
                    pair.assert_agrees(LIMIT, &label);
                }
            }
        }
    }
}

/// The idle loop of a kernel stays in native code.
#[test]
fn monitor_and_mwait_do_not_leave_native_code() {
    // L: MONITOR; MOV RDX, [RAX]; MWAIT; DEC ESI; JNZ L.
    const LOOP: [u8; 13] = [
        0x0F, 0x01, 0xC8, 0x48, 0x8B, 0x10, 0x0F, 0x01, 0xC9, 0xFF, 0xCE, 0x75, 0xF3,
    ];
    const PASSES: u64 = 1000;
    let mut pair = Pair::new(Mode::Long);
    pair.native.cpu.jit_host.verify = false;
    pair.load(CODE, &LOOP);
    pair.both(|machine| {
        let regs = &mut machine.cpu.regs;
        (regs.rax, regs.rcx, regs.rsi) = (machine.mode.data(), 0, PASSES);
    });
    let stop = pair.assert_agrees(PASSES * 10, "loop");
    assert_eq!((stop.reason.as_str(), stop.retired), ("end", PASSES * 5));
    let calls = pair.native.cpu.jit_host.interpreter_calls;
    assert!(calls < 10, "{calls} interpreter calls");

    let cpu = &mut pair.native.cpu;
    cpu.regs.rip = CODE;
    let region = cpu.jit_compile_region_with_edge_exits(true).unwrap();
    let profile = region.expect("the loop is a region").profile;
    for pc in [CODE, CODE + 6] {
        assert_eq!(profile.class_at(pc), Some(InsnClass::Native), "{pc:#x}");
    }
}

/// MOV and PUSH of every selector, with each operand size, to registers and
/// memory.
#[test]
fn stored_selectors_match_the_interpreter() {
    let mut instructions: Vec<(String, Vec<u8>)> = Vec::new();
    for segment in 0..6u8 {
        for prefix in [&[][..], &[0x66], &[0x48]] {
            // EAX and [RBX].
            for modrm in [0xC0, 0x03] {
                let modrm = modrm | (segment << 3);
                let name = format!("mov r/m {modrm:02x}, sreg {prefix:02x?}; ");
                instructions.push((name, [prefix, &[0x8C, modrm]].concat()));
            }
        }
    }
    for opcode in [0xA0, 0xA8] {
        for prefix in [&[][..], &[0x66]] {
            let name = format!("push 0f {opcode:02x} {prefix:02x?}; ");
            instructions.push((name, [prefix, &[0x0F, opcode]].concat()));
        }
    }
    let short = [0x06, 0x0E, 0x16, 0x1E];
    let short = short.into_iter().flat_map(|opcode| {
        [&[][..], &[0x66]].map(|prefix| {
            let name = format!("push {opcode:02x} {prefix:02x?}; ");
            (name, [prefix, &[opcode]].concat())
        })
    });
    let settings: [Setting; 1] = [("distinct selectors", |machine| {
        let sregs = &mut machine.cpu.sregs;
        let segments = [&mut sregs.es, &mut sregs.ds, &mut sregs.fs, &mut sregs.gs];
        for (segment, selector) in segments.into_iter().zip([0x1230, 0x2348, 0x3450, 0xF568]) {
            segment.selector = selector;
        }
        machine.cpu.regs.rax = !0;
        machine.cpu.regs.rbx = machine.mode.data();
        machine.cpu.regs.rsp = machine.mode.data() + 0x80;
    })];
    for mode in [Mode::Long, Mode::Protected32, Mode::Real16] {
        let mut programs = instructions.clone();
        if mode != Mode::Long {
            // 48h is DEC EAX there.
            programs.extend(short.clone());
        }
        let mut pair = Pair::new(mode);
        assert_programs_agree_in(&mut pair, mode, &programs, &settings);
    }
}
