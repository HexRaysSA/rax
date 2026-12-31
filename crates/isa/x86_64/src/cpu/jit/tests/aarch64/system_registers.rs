//! Reads of system registers in native code, and loads of segments that leave a
//! region valid.

use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::Pair;
use crate::cpu::jit::profile::InsnClass;
use crate::execute::system::DR7_GD;

const LIMIT: u64 = 100;
const CR0_TS: u64 = 1 << 3;
const CR4_DE: u64 = 1 << 3;
const CR4_UMIP: u64 = 1 << 11;

const MODES: [Mode; 4] = [
    Mode::Long,
    Mode::Protected32,
    Mode::Real16,
    Mode::Virtual8086,
];

/// SGDT, SIDT, SMSW, SLDT and STR with an operand in memory.
const STORES: [[u8; 2]; 5] = [
    [0x01, 0 << 3],
    [0x01, 1 << 3],
    [0x01, 4 << 3],
    [0x00, 0 << 3],
    [0x00, 1 << 3],
];

fn code(mode: Mode) -> u64 {
    if mode.is_16_bit() { 0x4000 } else { 0x10_0000 }
}

/// Give all registers a value of their own.
fn set_up(machine: &mut Machine) {
    let cpu = &mut machine.cpu;
    let sregs = &mut cpu.sregs;
    (sregs.gdt.base, sregs.gdt.limit) = (0x1122_3344_5566_7788, 0x99AA);
    (sregs.idt.base, sregs.idt.limit) = (0x0123_4567_89AB_CDEF, 0xBBCC);
    (sregs.ldt.selector, sregs.tr.selector) = (0x5678, 0x9ABC);
    (sregs.dr0, sregs.dr1) = (0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
    (sregs.dr2, sregs.dr3) = (0x9999_AAAA_BBBB_CCCC, 0xDDDD_EEEE_FFFF_0000);
    (sregs.dr6, sregs.dr7) = (0xFFFF_0FF0, 0x400);
    sregs.cr0 |= 0x5_0000_0000 * u64::from(sregs.cs.l);
    cpu.tsc_aux = 0x8123_4567;
    cpu.regs.rax = 0x1234_5678_9ABC_DEF0;
    cpu.regs.rbx = machine.mode.data();
}

fn enter_user_mode(machine: &mut Machine) {
    if !machine.mode.is_16_bit() {
        let sregs = &mut machine.cpu.sregs;
        sregs.cs.selector |= 3;
        sregs.ss.selector |= 3;
    }
}

type Setting = (&'static str, fn(&mut Machine));

const SETTINGS: [Setting; 5] = [
    ("CPL 0", |_| {}),
    ("CPL 0 and UMIP", |machine| {
        machine.cpu.sregs.cr4 |= CR4_UMIP
    }),
    ("CPL 3", enter_user_mode),
    ("CPL 3 and UMIP", |machine| {
        machine.cpu.sregs.cr4 |= CR4_UMIP;
        enter_user_mode(machine);
    }),
    ("CR0.TS", |machine| machine.cpu.sregs.cr0 |= CR0_TS),
];

/// Compare `instruction` behind INC EDX with the interpreter. The second run of
/// a pair finds the page of its operand in the TLB.
fn assert_agrees(pair: &mut Pair, instruction: &[u8], change: impl Fn(&mut Machine), label: &str) {
    let mode = pair.native.mode;
    let program = [&[0xFF, 0xC2], instruction].concat();
    for round in 0..2 {
        pair.load(code(mode), &program);
        pair.both(|machine| {
            machine.cpu.invalidate_code_page(code(mode));
            set_up(machine);
            change(machine);
        });
        let label = format!("{} {instruction:02x?} {label}, round {round}", mode.name());
        pair.assert_agrees(LIMIT, &label);
    }
}

/// Distance of the operand from the start of a page: in its middle, across its
/// end with one store or between two stores, and at its last bytes.
const DISTANCES: [u64; 8] = [0, 1, 0xFF6, 0xFF7, 0xFFA, 0xFFE, 0xFFF, 0xFFC];

#[test]
fn stores_match_the_interpreter() {
    for mode in MODES {
        let mut pair = Pair::new(mode);
        for (setting, change) in SETTINGS {
            for [opcode, group] in STORES {
                for prefix in [&[][..], &[0x66], &[0x48]] {
                    if prefix == [0x48] && mode != Mode::Long {
                        continue;
                    }
                    for distance in DISTANCES {
                        // [RBX], or [BX+DI] with DI = 0.
                        let modrm = if mode.is_16_bit() { 0x01 } else { 0x03 };
                        let instruction = [prefix, &[0x0F, opcode, group | modrm]].concat();
                        let change = |machine: &mut Machine| {
                            machine.cpu.regs.rbx += distance;
                            machine.cpu.regs.rdi = 0;
                            change(machine);
                        };
                        let label = format!("{setting}, distance {distance:#x}");
                        assert_agrees(&mut pair, &instruction, change, &label);
                    }
                    // SMSW, SLDT and STR of EAX and ESP.
                    if opcode == 0 || group == 4 << 3 {
                        for register in [0, 4] {
                            let modrm = 0xC0 | group | register;
                            let instruction = [prefix, &[0x0F, opcode, modrm]].concat();
                            assert_agrees(&mut pair, &instruction, change, setting);
                        }
                    }
                }
            }
        }
    }
}

/// A store to memory that does not exist changes nothing, and #GP has priority.
#[test]
fn stores_fault_like_in_the_interpreter() {
    const OUTSIDE: u64 = 0x40_0000;
    for mode in [Mode::Long, Mode::Protected32] {
        let mut pair = Pair::new(mode);
        for (setting, change) in SETTINGS {
            for [opcode, group] in STORES {
                for address in [OUTSIDE, OUTSIDE - 1, OUTSIDE - 2, OUTSIDE - 9] {
                    let change = |machine: &mut Machine| {
                        machine.cpu.regs.rbx = address;
                        change(machine);
                    };
                    let instruction = [0x0F, opcode, group | 0x03];
                    let label = format!("{setting} at {address:#x}");
                    assert_agrees(&mut pair, &instruction, change, &label);
                }
            }
        }
    }
}

#[test]
fn debug_registers_match_the_interpreter() {
    const DEBUG_SETTINGS: [Setting; 6] = [
        ("CPL 0", |_| {}),
        ("CPL 3", enter_user_mode),
        ("CR4.DE", |machine| machine.cpu.sregs.cr4 |= CR4_DE),
        ("DR7.GD", |machine| machine.cpu.sregs.dr7 |= DR7_GD),
        ("DR7.GD and CR4.DE", |machine| {
            machine.cpu.sregs.dr7 |= DR7_GD;
            machine.cpu.sregs.cr4 |= CR4_DE;
        }),
        ("DR7.GD at CPL 3", |machine| {
            machine.cpu.sregs.dr7 |= DR7_GD;
            enter_user_mode(machine);
        }),
    ];
    for mode in MODES {
        let mut pair = Pair::new(mode);
        for (setting, change) in DEBUG_SETTINGS {
            for debug in 0..8 {
                // EAX and ESP.
                for register in [0, 4] {
                    let modrm = 0xC0 | debug << 3 | register;
                    assert_agrees(&mut pair, &[0x0F, 0x21, modrm], change, setting);
                }
                // The next read sees a write of the runtime. RCX has a value that
                // every debug register accepts and that enables nothing.
                let change = |machine: &mut Machine| {
                    machine.cpu.regs.rcx = 0x700;
                    change(machine);
                };
                let modrm = 0xC0 | debug << 3;
                let instructions = [0x0F, 0x23, modrm | 1, 0x0F, 0x21, modrm];
                assert_agrees(&mut pair, &instructions, change, setting);
            }
        }
    }
}

/// CLTS, RDPID EAX, XTEST and CLDEMOTE [RBX], which touches no memory.
#[test]
fn other_instructions_match_the_interpreter() {
    const INSTRUCTIONS: [&[u8]; 4] = [
        &[0x0F, 0x06],
        &[0xF3, 0x0F, 0xC7, 0xF8],
        &[0x0F, 0x01, 0xD6],
        &[0x0F, 0x1C, 0x03],
    ];
    const ALL_STATUS_FLAGS: u64 = 0x8D5;
    for mode in MODES {
        let mut pair = Pair::new(mode);
        for (setting, change) in SETTINGS {
            for instruction in INSTRUCTIONS {
                for status in [0, ALL_STATUS_FLAGS] {
                    // MOV reads the flags of XTEST with a SETZ behind it, and
                    // LAHF the others.
                    let program = [instruction, &[0x0F, 0x94, 0xC2, 0x9F]].concat();
                    let change = |machine: &mut Machine| {
                        machine.cpu.regs.rflags |= status;
                        machine.cpu.regs.rbx = 0x40_0000;
                        change(machine);
                    };
                    let label = format!("{setting}, flags {status:#x}");
                    assert_agrees(&mut pair, &program, change, &label);
                }
            }
        }
    }
}

/// XGETBV, UMWAIT, TPAUSE and UMONITOR of ECX, which also selects the register
/// of XGETBV and has the reserved bits of the waits.
#[test]
fn waits_and_extended_control_match_the_interpreter() {
    const CR4_TSD: u64 = 1 << 2;
    const CR4_OSXSAVE: u64 = 1 << 18;
    const INSTRUCTIONS: [&[u8]; 4] = [
        &[0x0F, 0x01, 0xD0],
        &[0xF2, 0x0F, 0xAE, 0xF1],
        &[0x66, 0x0F, 0xAE, 0xF1],
        &[0xF3, 0x0F, 0xAE, 0xF1],
    ];
    const CONTROL: [Setting; 6] = [
        ("no OSXSAVE", |machine| {
            machine.cpu.sregs.cr4 &= !CR4_OSXSAVE
        }),
        ("OSXSAVE", |machine| machine.cpu.sregs.cr4 |= CR4_OSXSAVE),
        ("CPL 3", |machine| {
            machine.cpu.sregs.cr4 |= CR4_OSXSAVE;
            enter_user_mode(machine);
        }),
        ("TSD", |machine| machine.cpu.sregs.cr4 |= CR4_TSD),
        ("CPL 3 and TSD", |machine| {
            machine.cpu.sregs.cr4 |= CR4_TSD;
            enter_user_mode(machine);
        }),
        ("another XCR0", |machine| {
            machine.cpu.sregs.cr4 |= CR4_OSXSAVE;
            machine.cpu.xcr0 = 3;
        }),
    ];
    for mode in MODES {
        let mut pair = Pair::new(mode);
        for (setting, change) in CONTROL {
            for instruction in INSTRUCTIONS {
                for value in [0, 1, 2, 0x8000_0000, 0x1_0000_0000, 0x1_0000_0001] {
                    let program = [instruction, &[0x0F, 0x94, 0xC3, 0x9F]].concat();
                    let change = |machine: &mut Machine| {
                        machine.cpu.regs.rflags |= 0x8D5;
                        machine.cpu.regs.rcx = value;
                        change(machine);
                    };
                    let label = format!("{setting}, ECX = {value:#x}");
                    assert_agrees(&mut pair, &program, change, &label);
                }
            }
        }
    }
}

#[test]
fn these_instructions_have_host_code() {
    // SGDT; SIDT; SMSW; SLDT; STR [RBX]; MOV RAX, DR7; CLTS; RDPID EAX;
    // XTEST; CLDEMOTE [RBX]; PUSH2 RCX, RDX; XGETBV; TPAUSE ECX; UMWAIT ECX;
    // UMONITOR RBX.
    const INSTRUCTIONS: [&[u8]; 15] = [
        &[0x0F, 0x01, 0x03],
        &[0x0F, 0x01, 0x0B],
        &[0x0F, 0x01, 0x23],
        &[0x0F, 0x00, 0x03],
        &[0x0F, 0x00, 0x0B],
        &[0x0F, 0x21, 0xF8],
        &[0x0F, 0x06],
        &[0xF3, 0x0F, 0xC7, 0xF8],
        &[0x0F, 0x01, 0xD6],
        &[0x0F, 0x1C, 0x03],
        &[0x62, 0xF4, 0x74, 0x18, 0xFF, 0xF2],
        &[0x0F, 0x01, 0xD0],
        &[0x66, 0x0F, 0xAE, 0xF1],
        &[0xF2, 0x0F, 0xAE, 0xF1],
        &[0xF3, 0x0F, 0xAE, 0xF3],
    ];
    let mut machine = Machine::new(Mode::Long);
    machine.cpu.jit_host.verify = false;
    let program = [&INSTRUCTIONS.concat()[..], &[super::HLT]].concat();
    let start = code(Mode::Long);
    let place = GuestAddress(start);
    machine.memory.write_slice(&program, place).unwrap();
    machine.cpu.regs.rip = start;
    let region = super::region_at_rip(&mut machine.cpu).unwrap();
    let mut pc = start;
    for instruction in INSTRUCTIONS {
        let class = region.profile.class_at(pc);
        assert_eq!(class, Some(InsnClass::Native), "{instruction:02x?}");
        pc += instruction.len() as u64;
    }
    // After the first run, all operands are in the TLB.
    for round in 0..2 {
        set_up(&mut machine);
        machine.cpu.regs.rcx = 0;
        machine.cpu.regs.rip = start;
        let before = machine.cpu.jit_host.interpreter_calls;
        assert!(super::run_region(&mut machine.cpu, LIMIT));
        let calls = machine.cpu.jit_host.interpreter_calls - before;
        assert_eq!(machine.cpu.regs.rip, pc);
        assert!(round == 0 || calls == 0, "{calls}");
    }
}

/// Code with segments goes on in its region behind a load of a data segment, and
/// the next access uses the new base.
#[test]
fn a_loaded_segment_applies_to_the_next_access() {
    const PASSES: u64 = 50;
    /// Selectors that the program loads in turn.
    const FIRST: u16 = 0x0900;
    const SECOND: u16 = 0x0910;
    // L: MOV DS, AX; ADD DX, [0]; MOV ES, CX; ADD DX, ES:[0]; PUSH AX; POP SS;
    // ADD DX, SS:[2]; XCHG AX, CX; DEC DI; JNZ L.
    const LOOP: [u8; 27] = [
        0x8E, 0xD8, 0x03, 0x16, 0, 0, 0x8E, 0xC1, 0x26, 0x03, 0x16, 0, 0, 0x50, 0x17, 0x36, 0x03,
        0x16, 2, 0, 0x91, 0x4F, 0x75, 0xE8, 0x90, 0x90, 0x90,
    ];
    for mode in [Mode::Real16, Mode::Virtual8086] {
        let mut pair = Pair::new(mode);
        pair.native.cpu.jit_host.verify = false;
        for round in 0..2 {
            pair.load(code(mode), &LOOP);
            pair.both(|machine| {
                let regs = &mut machine.cpu.regs;
                (regs.rax, regs.rcx) = (FIRST.into(), SECOND.into());
                (regs.rdx, regs.rdi, regs.rsp) = (0, PASSES, 0x800);
                for (selector, value) in [(FIRST, 0x0003_0001u32), (SECOND, 0x0011_0007)] {
                    let place = GuestAddress(u64::from(selector) << 4);
                    machine.memory.write_obj(value, place).unwrap();
                }
            });
            let before = pair.native.cpu.jit_host.interpreter_calls;
            let label = format!("{} round {round}", mode.name());
            let stop = pair.assert_agrees(PASSES * 20, &label);
            assert_eq!(stop.reason, "end", "{label}");
            // 1 + 7 and 3 or 17h for each pass.
            let sum = PASSES * 8 + PASSES / 2 * (3 + 0x11);
            assert_eq!(pair.native.cpu.regs.rdx, sum, "{label}");
            let calls = pair.native.cpu.jit_host.interpreter_calls - before;
            // POP SS inhibits interrupts behind itself, which ends the region.
            assert!(round == 0 || calls <= PASSES + 5, "{label}: {calls}");
        }
    }
}
