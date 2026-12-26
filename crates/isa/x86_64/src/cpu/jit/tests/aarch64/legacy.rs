//! PUSHA, POPA and the adjustments of BCD digits in 16-bit and 32-bit code
//! against their definitions in the Intel SDM Vol. 2A.

use rax_memory::ordering::HostOrdering;
use rax_state::x86_64::Registers;
use vm_memory::{Bytes, GuestAddress};

use super::super::census::machine::{Machine, Mode};
use super::Pair;

/// Program in every mode, and the distance between two of them.
const CODE: u64 = 0x5000;
const SLOT: u64 = 0x20;
const MODES: [Mode; 2] = [Mode::Protected32, Mode::Real16];

const CF: u64 = 1 << 0;
const PF: u64 = 1 << 2;
const AF: u64 = 1 << 4;
const ZF: u64 = 1 << 6;
const SF: u64 = 1 << 7;
const OF: u64 = 1 << 11;

/// AX and the flags after the instruction `opcode`. The undefined flags keep
/// their values.
fn adjust(opcode: u8, ax: u16, flags: u64) -> (u16, u64) {
    let [old_al, ah] = ax.to_le_bytes();
    let (old_carry, old_auxiliary) = (flags & CF != 0, flags & AF != 0);
    let auxiliary = old_al & 0xF > 9 || old_auxiliary;
    if matches!(opcode, 0x37 | 0x3F) {
        let adjusted = match (opcode, auxiliary) {
            (_, false) => ax,
            (0x37, true) => ax.wrapping_add(0x106),
            (_, true) => {
                let [al, ah] = ax.wrapping_sub(6).to_le_bytes();
                u16::from_le_bytes([al, ah.wrapping_sub(1)])
            }
        };
        let mut flags = flags & !(CF | AF);
        if auxiliary {
            flags |= CF | AF;
        }
        return (adjusted & 0xFF0F, flags);
    }
    let (mut al, mut carry) = (old_al, false);
    if auxiliary {
        let (adjusted, carried) = if opcode == 0x27 {
            al.overflowing_add(6)
        } else {
            al.overflowing_sub(6)
        };
        (al, carry) = (adjusted, old_carry || carried);
    }
    if old_al > 0x99 || old_carry {
        al = if opcode == 0x27 {
            al.wrapping_add(0x60)
        } else {
            al.wrapping_sub(0x60)
        };
        carry = true;
    }
    let mut result = flags & !(CF | PF | AF | ZF | SF);
    for (flag, is_set) in [
        (CF, carry),
        (PF, al.count_ones() % 2 == 0),
        (AF, auxiliary),
        (ZF, al == 0),
        (SF, al & 0x80 != 0),
    ] {
        result |= if is_set { flag } else { 0 };
    }
    (u16::from_le_bytes([al, ah]), result)
}

fn flags(machine: &mut Machine) -> u64 {
    machine.cpu.materialize_flags();
    machine.cpu.regs.rflags & (CF | PF | AF | ZF | SF | OF)
}

/// Machines without `RAX_JIT_VERIFY`, because the interpreter repeats the
/// instructions of a verified run.
fn unverified(mode: Mode) -> Pair {
    let mut pair = Pair::new(mode);
    pair.native.cpu.jit_host.verify = false;
    pair
}

fn assert_native(pair: &Pair, label: &str) {
    let cpu = &pair.native.cpu;
    let interpreted = (cpu.jit_host.interpreter_calls, cpu.interpreted);
    assert_eq!(interpreted, (0, 0), "{label}: not native");
}

#[test]
fn digit_adjustments_match_their_definitions() {
    const UPPER: u64 = 0xA5A5_0000;
    for mode in MODES {
        let mut pair = unverified(mode);
        for (slot, opcode) in (0..).zip([0x27, 0x2F, 0x37, 0x3F]) {
            let pc = CODE + slot * SLOT;
            // A segment override means nothing.
            pair.load(pc, &[0x3E, opcode]);
            for al in 0..=0xFFu16 {
                for initial in [0, CF, AF, CF | AF, OF | SF, OF | ZF | PF | AF] {
                    let ax = al | (al ^ 0xFF) << 8;
                    pair.both(|machine| {
                        let regs = &mut machine.cpu.regs;
                        (regs.rip, regs.rflags) = (pc, initial | 2);
                        regs.rax = UPPER | u64::from(ax);
                    });
                    let label = format!("{} {opcode:#x}: {ax:#x}, {initial:#x}", mode.name());
                    pair.assert_agrees(1, &label);
                    let found = flags(&mut pair.native);
                    let (expected, expected_flags) = adjust(opcode, ax, initial);
                    let expected = UPPER | u64::from(expected);
                    assert_eq!(pair.native.cpu.regs.rax, expected, "{label}");
                    assert_eq!(found, expected_flags, "{label}");
                }
            }
        }
        assert_native(&pair, mode.name());
    }
}

/// The adjustments take AF and CF from native code in front of them, and code
/// behind them uses only some of their flags.
#[test]
fn digit_adjustments_work_between_other_instructions() {
    // ADD, SUB, ADC and SBB AL, BL; NEG AL; XOR AL, BL.
    const BEFORE: [&[u8]; 6] = [
        &[0x00, 0xD8],
        &[0x28, 0xD8],
        &[0x10, 0xD8],
        &[0x18, 0xD8],
        &[0xF6, 0xD8],
        &[0x30, 0xD8],
    ];
    // ADC EDX, EDX; SETP DL; SETS DL; SETE DL; LAHF; ADD EDX, EDX.
    const BEHIND: [&[u8]; 6] = [
        &[0x11, 0xD2],
        &[0x0F, 0x9A, 0xC2],
        &[0x0F, 0x98, 0xC2],
        &[0x0F, 0x94, 0xC2],
        &[0x9F],
        &[0x01, 0xD2],
    ];
    for mode in MODES {
        let mut pair = unverified(mode);
        let mut pc = CODE;
        for opcode in [0x27, 0x2F, 0x37, 0x3F] {
            for before in BEFORE {
                for behind in BEHIND {
                    let program = [before, &[opcode], behind].concat();
                    pair.load(pc, &program);
                    for (al, bl) in [(0x99, 1), (0x15, 0x27), (0, 1), (0x9A, 0x66), (9, 8)] {
                        pair.both(|machine| {
                            machine.cpu.clear_lazy_flags();
                            let regs = &mut machine.cpu.regs;
                            (regs.rip, regs.rax, regs.rbx) = (pc, al, bl);
                            (regs.rdx, regs.rflags) = (0x1234, CF | 2);
                        });
                        let label = format!("{} {program:02x?}: {al:#x}, {bl:#x}", mode.name());
                        pair.assert_agrees(3, &label);
                    }
                    pc += SLOT;
                }
            }
        }
        assert_native(&pair, mode.name());
    }
}

/// First address of a page that the tests use as a stack, behind the data.
fn stack_page(mode: Mode) -> u64 {
    mode.data() + 0x6000
}

/// PUSHA or POPA with operands of `bytes` bytes.
fn stack_instruction(mode: Mode, opcode: u8, bytes: u64) -> Vec<u8> {
    let default = if mode == Mode::Real16 { 2 } else { 4 };
    if bytes == default {
        vec![opcode]
    } else {
        vec![0x66, opcode]
    }
}

fn set_registers(regs: &mut Registers, pc: u64, rsp: u64) {
    regs.rip = pc;
    (regs.rax, regs.rcx) = (0xA0A1_A2A3, 0xC0C1_C2C3);
    (regs.rdx, regs.rbx) = (0xD0D1_D2D3, 0xB0B1_B2B3);
    (regs.rsp, regs.rbp) = (rsp, 0x5051_5253);
    (regs.rsi, regs.rdi) = (0x6061_6263, 0x7071_7273);
}

/// The registers in the order in which PUSHA stores them.
fn stored_registers(regs: &Registers) -> [u64; 8] {
    [
        regs.rax, regs.rcx, regs.rdx, regs.rbx, regs.rsp, regs.rbp, regs.rsi, regs.rdi,
    ]
}

#[test]
fn all_registers_go_to_the_stack_and_back() {
    for mode in MODES {
        let mut pair = unverified(mode);
        let top = stack_page(mode) + 0x100;
        for (slot, bytes) in (0..).zip([2u64, 4]) {
            let mask = (1 << (8 * bytes)) - 1;
            let label = format!("{} with {bytes} bytes", mode.name());
            let pc = CODE + 2 * slot * SLOT;
            pair.load(pc, &stack_instruction(mode, 0x60, bytes));
            // The first run fills the TLB.
            for run in 0..2 {
                pair.both(|machine| set_registers(&mut machine.cpu.regs, pc, top));
                let before = pair.native.cpu.jit_host.interpreter_calls;
                let registers = stored_registers(&pair.native.cpu.regs);
                pair.assert_agrees(1, &label);
                let calls = pair.native.cpu.jit_host.interpreter_calls - before;
                assert!(run == 0 || calls == 0, "{label}: not native");
                assert_eq!(pair.native.cpu.regs.rsp, top - 8 * bytes, "{label}");
                for (number, register) in (1..).zip(registers) {
                    let mut stored = [0; 8];
                    let address = GuestAddress(top - number * bytes);
                    pair.native
                        .memory
                        .read_slice(&mut stored[..bytes as usize], address)
                        .unwrap();
                    let stored = u64::from_le_bytes(stored);
                    assert_eq!(stored, register & mask, "{label}: register {number}");
                }
            }

            let pc = pc + SLOT;
            pair.load(pc, &stack_instruction(mode, 0x61, bytes));
            let bottom = top - 8 * bytes;
            for run in 0..2 {
                pair.both(|machine| {
                    let regs = &mut machine.cpu.regs;
                    set_registers(regs, pc, bottom);
                    let saved = regs.clone();
                    for register in [
                        &mut regs.rax,
                        &mut regs.rcx,
                        &mut regs.rdx,
                        &mut regs.rbx,
                        &mut regs.rbp,
                        &mut regs.rsi,
                        &mut regs.rdi,
                    ] {
                        // Only the bits outside of the operand stay.
                        *register ^= mask;
                    }
                    assert_ne!(regs.rax, saved.rax);
                });
                let before = pair.native.cpu.jit_host.interpreter_calls;
                pair.assert_agrees(1, &label);
                let calls = pair.native.cpu.jit_host.interpreter_calls - before;
                assert!(run == 0 || calls == 0, "{label}: not native");
                let mut expected = Registers::default();
                set_registers(&mut expected, pc, top);
                assert_eq!(
                    stored_registers(&pair.native.cpu.regs),
                    stored_registers(&expected),
                    "{label}"
                );
            }
        }
    }
}

/// "FrameTemp := ESP" for a 32-bit operand, also with a 16-bit stack pointer,
/// which leaves the upper half of ESP alone (Intel SDM Vol. 2A, ENTER).
#[test]
fn enter_copies_the_stack_pointer_with_the_operand_size() {
    const UPPER: u64 = 0x7654_0000;
    const TOP: u64 = 0x100;
    for mode in MODES {
        let mut pair = unverified(mode);
        for (slot, bytes) in (0..).zip([2u64, 4]) {
            let label = format!("{} with {bytes} bytes", mode.name());
            let pc = CODE + slot * SLOT;
            let mut code = stack_instruction(mode, 0xC8, bytes);
            code.extend([0x10, 0, 0]);
            pair.load(pc, &code);
            pair.both(|machine| {
                machine.cpu.sregs.ss.base = stack_page(mode);
                machine.cpu.sregs.ss.db = false;
            });
            // The first run fills the TLB.
            for run in 0..2 {
                pair.both(|machine| set_registers(&mut machine.cpu.regs, pc, UPPER | TOP));
                let before = pair.native.cpu.jit_host.interpreter_calls;
                let old_rbp = pair.native.cpu.regs.rbp;
                pair.assert_agrees(1, &label);
                let calls = pair.native.cpu.jit_host.interpreter_calls - before;
                assert!(run == 0 || calls == 0, "{label}: not native");
                let frame = TOP - bytes;
                let upper = if bytes == 4 { UPPER } else { old_rbp & !0xFFFF };
                let regs = &pair.native.cpu.regs;
                assert_eq!(regs.rbp, upper | frame, "{label}");
                assert_eq!(regs.rsp, UPPER | (frame - 0x10), "{label}");
            }
        }
    }
}

/// Stack pointers around the end of a page, the start of the memory and the end
/// of a 16-bit stack, where the operands are not next to each other.
#[test]
fn stack_transfers_at_the_ends_of_pages_and_stacks() {
    for ordering in [
        HostOrdering::Relaxed,
        HostOrdering::AcquireRelease,
        HostOrdering::Barriers,
    ] {
        for mode in MODES {
            let mut pair = Pair::new(mode);
            pair.both(|machine| machine.cpu.mmu.set_host_ordering(ordering));
            let page = stack_page(mode);
            let end = if mode == Mode::Real16 { 0x1_0000 } else { page };
            let pointers = (page - 40..page + 40)
                .chain(0..40)
                .chain(end - 40..end)
                .collect::<Vec<_>>();
            let instructions = [(0x60, 2), (0x60, 4), (0x61, 2), (0x61, 4)];
            for (slot, (opcode, bytes)) in (0..).zip(instructions) {
                let pc = CODE + slot * SLOT;
                let code = stack_instruction(mode, opcode, bytes);
                // A stack in a segment that begins at 0, and in one that does not.
                for base in [0, 0x1238] {
                    pair.load(pc, &code);
                    pair.both(|machine| machine.cpu.sregs.ss.base = base);
                    for &rsp in &pointers {
                        pair.both(|machine| set_registers(&mut machine.cpu.regs, pc, rsp));
                        let label = format!(
                            "{ordering:?} {} {code:02x?} at {base:#x} + {rsp:#x}",
                            mode.name()
                        );
                        pair.assert_agrees(1, &label);
                    }
                }
            }
        }
    }
}
