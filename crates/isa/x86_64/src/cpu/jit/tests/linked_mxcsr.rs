//! Regions that leave the guest MXCSR in the host for the next one.

use std::arch::asm;

use vm_memory::{Bytes, GuestAddress};

use super::census::machine::{Machine, Mode};
use super::chain::{CODE, FUNCTIONS, calls, install, privileged_state, run_chain, system_calls};
use super::*;

const HLT: u8 = 0xF4;
/// Operand of LDMXCSR, on another page than that of the indirect CALL. The result of
/// STMXCSR is 8 bytes behind it.
const OPERAND: u64 = 0x20_1000;
/// Round to plus infinity. The program changes this to zero in every second pass.
const OPERAND_MXCSR: u32 = 0x5F80;

/// ADDSD XMM3, XMM4. The sum is not exact.
const ADD: [u8; 4] = [0xF2, 0x0F, 0x58, 0xDC];
/// DIVSD XMM5, XMM6. The quotient is not exact.
const DIVIDE: [u8; 4] = [0xF2, 0x0F, 0x5E, 0xEE];
/// ADDSD XMM1, XMM2, which is exact.
const EXACT: [u8; 4] = [0xF2, 0x0F, 0x58, 0xCA];

fn host_mxcsr() -> u32 {
    let mut value = 0u32;
    // SAFETY: the instruction writes 32 bits to the variable.
    unsafe { asm!("stmxcsr [{}]", in(reg) &raw mut value, options(nostack, preserves_flags)) };
    value
}

fn set_operands(machine: &mut Machine) {
    let memory = &machine.memory;
    memory
        .write_obj(OPERAND_MXCSR, GuestAddress(OPERAND))
        .unwrap();
    let cpu = &mut machine.cpu;
    (cpu.regs.rsi, cpu.regs.rax) = (OPERAND, 0);
    cpu.mxcsr = OPERAND_MXCSR | 1 << 1;
    let values = [1.0, 1.0, 1.0, 1e-17, 1.0, 1.000_000_1, 3.5];
    for (register, value) in cpu.regs.xmm[1..].iter_mut().zip(values) {
        *register = [f64::to_bits(value), 7];
    }
}

/// Instructions of a pass through [`calls_with_arithmetic`].
const PASS: u64 = 7 + 4 + 2 + 5;

/// A loop with an operation behind each of two CALLs. The first function loads MXCSR,
/// the second one has no vector register, and the third one stores MXCSR.
fn calls_with_arithmetic(mode: Mode) -> Machine {
    let mut machine = calls(mode, 10_000);
    let mut code = vec![0xE8]; // CALL to the first function
    code.extend_from_slice(&((FUNCTIONS[0] - CODE - 5) as u32).to_le_bytes());
    code.extend_from_slice(&ADD);
    code.extend_from_slice(&[0xFF, 0xD1]); // CALL ECX/RCX
    code.extend_from_slice(&DIVIDE);
    code.extend_from_slice(&[0xFF, 0x13]); // CALL [EBX/RBX]
    code.extend_from_slice(&[0xFF, 0xCF]); // DEC EDI
    code.extend_from_slice(&[0x75, 0xEB]); // JNZ to the first CALL
    code.push(HLT);

    let mut first = vec![0x0F, 0xAE, 0x16]; // LDMXCSR [ESI]
    first.extend_from_slice(&EXACT);
    first.extend_from_slice(&[0x81, 0x36, 0, 0x20, 0, 0]); // XOR dword [ESI], RC bit 0
    first.push(0xC3); // RET

    let mut third = vec![0x0F, 0xAE, 0x5E, 0x08]; // STMXCSR [ESI + 8]
    third.extend_from_slice(&[0xF2, 0x0F, 0x2D, 0xC7]); // CVTSD2SI EAX, XMM7
    third.extend_from_slice(&[0x01, 0xC2]); // ADD EDX, EAX
    third.extend_from_slice(&[0x03, 0x56, 0x08]); // ADD EDX, [ESI + 8]
    third.push(0xC3); // RET

    for (code, address) in [(code, CODE), (first, FUNCTIONS[0]), (third, FUNCTIONS[2])] {
        let address = GuestAddress(address);
        machine.memory.write_slice(&code, address).unwrap();
    }
    set_operands(&mut machine);
    machine
}

/// What the program changes.
fn state(machine: &mut Machine) -> impl PartialEq + std::fmt::Debug + use<> {
    let cpu = &mut machine.cpu;
    cpu.materialize_flags();
    let memory: [u32; 3] = machine.memory.read_obj(GuestAddress(OPERAND)).unwrap();
    let vectors: [[u64; 2]; 8] = std::array::from_fn(|index| cpu.regs.xmm[index]);
    let state = privileged_state(cpu);
    (state, cpu.regs.rax, cpu.mxcsr, memory, vectors)
}

/// End the chain at every instruction of three passes, and compare the state with that
/// of the interpreter.
fn compare(mut machine: Machine, mut direct: Machine, entries: &[u64], pass: u64) {
    install(&mut machine.cpu, entries);
    let host = host_mxcsr();
    let mut entered = 0;
    for stride in (1..3 * pass).chain([40 * pass]) {
        let cpu = &mut machine.cpu;
        let key = cpu.jit_cache_key(cpu.regs.rip);
        let retired = if cpu.jit_cache.get(&key).is_some_and(Option::is_some) {
            entered += 1;
            run_chain(cpu, 128, stride)
        } else {
            cpu.step().unwrap();
            1
        };
        assert_eq!(host_mxcsr(), host, "{stride}");
        for _ in 0..retired {
            direct.cpu.step().unwrap();
        }
        assert_eq!(state(&mut machine), state(&mut direct), "{stride}");
    }
    assert!(entered >= pass, "{entered}");

    // The chain does not end between the regions.
    while machine.cpu.regs.rip != CODE {
        machine.cpu.step().unwrap();
    }
    let retired = run_chain(&mut machine.cpu, 1, 30 * pass);
    assert!((30 * pass..32 * pass).contains(&retired), "{retired}");
    assert_eq!(host_mxcsr(), host);
}

/// The modes and flags of each region reach the next ones, also through one that does
/// not use them.
#[test]
fn rounding_and_flags_follow_the_program() {
    for mode in [Mode::Long, Mode::Protected32] {
        let entries = [CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]];
        compare(
            calls_with_arithmetic(mode),
            calls_with_arithmetic(mode),
            &entries,
            PASS,
        );
    }
}

/// SYSCALL and SYSRET between regions that use MXCSR.
#[test]
fn a_change_of_the_privilege_level_keeps_the_guest_mxcsr() {
    let machine = || {
        let mut handler = EXACT.to_vec();
        handler.extend_from_slice(&[0x83, 0xC2, 0x01]); // ADD EDX, 1
        handler.extend_from_slice(&[0x48, 0x0F, 0x07]); // SYSRETQ
        let mut machine = system_calls(10_000, &handler);
        let mut program = ADD.to_vec();
        program.extend_from_slice(&[0xFF, 0xCF]); // DEC EDI
        program.extend_from_slice(&[0x0F, 0x05]); // SYSCALL
        program.extend_from_slice(&DIVIDE);
        program.extend_from_slice(&[0x85, 0xFF]); // TEST EDI, EDI
        program.extend_from_slice(&[0x75, 0xF0]); // JNZ to the ADDSD
        program.push(HLT);
        let address = GuestAddress(CODE);
        machine.memory.write_slice(&program, address).unwrap();
        set_operands(&mut machine);
        machine
    };
    let behind_the_call = CODE + 8;
    let entries = [CODE, behind_the_call, FUNCTIONS[0]];
    compare(machine(), machine(), &entries, 9);
}
