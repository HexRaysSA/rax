//! Far transfers and software interrupts between the regions of a chain, outside
//! of 64-bit code.

use rax_contracts::VCpu;
use rax_model_x86_64::system::x86_real_mode_segment;
use vm_memory::{Bytes, GuestAddress};

use super::census::machine::{Machine, Mode};
use super::chain::{run, run_batch, run_chain, state};
use super::*;
use rax_state::snapshot::Registers;

/// Instructions of one pass of [`far_calls`].
const PASS: u64 = 5 + 3 * 2;
/// Vector of the software interrupt.
const VECTOR: u8 = 0x60;

/// Real-mode segments of the loop, two functions and the interrupt handler.
const SEGMENTS: [u16; 4] = [0x400, 0x500, 0x700, 0x600];
/// The same for 32-bit code. The second function is 16-bit code.
const CODE: [u64; 4] = [0x10_0000, 0x10_1000, 0x10_2000, 0x10_3000];
const GDT: u64 = 0x5000;
const IDT: u64 = 0x5800;
/// Selectors that no far transfer can load into CS.
const DATA: u16 = 0x10;
const ABSENT: u16 = 0x28;

/// A loop that calls one function through an immediate far pointer, one through
/// a far pointer in memory and an interrupt handler, `passes` times.
fn far_calls(mode: Mode, passes: u64) -> Machine {
    let mut machine = Machine::new(mode);
    machine.reset_cpu();
    if mode == Mode::Protected32 {
        load_flat_program(&mut machine);
    } else {
        load_real_program(&mut machine);
    }
    let cpu = &mut machine.cpu;
    cpu.set_apx_enabled(false);
    cpu.set_jit_chained_calls(true);
    (cpu.regs.rdx, cpu.regs.rdi) = (0, passes);
    machine
}

fn write(machine: &Machine, address: u64, code: &[u8]) {
    let memory = &machine.memory;
    memory.write_slice(code, GuestAddress(address)).unwrap();
}

/// Every code segment has another base.
fn load_real_program(machine: &mut Machine) {
    let pointer = machine.cpu.regs.rbx as u16;
    let [low, high] = pointer.to_le_bytes();
    let [start, first, second, handler] = SEGMENTS.map(|segment| u64::from(segment) << 4);
    // CALL 0500:0000; CALL FAR [pointer]; INT 60h
    let calls = [0x9A, 0, 0, 0, 5, 0xFF, 0x1E, low, high, 0xCD, VECTOR];
    write(machine, start, &calls);
    // DEC DI; JNZ to the start; HLT
    write(machine, start + 11, &[0x4F, 0x75, 0xF2, 0xF4]);
    write(machine, first, &[0x83, 0xC2, 1, 0xCB]); // ADD DX, 1; RETF
    // ADD DX, 2710h; RETF 0
    write(machine, second, &[0x81, 0xC2, 0x10, 0x27, 0xCA, 0, 0]);
    write(machine, handler, &[0x83, 0xC2, 100, 0xCF]); // ADD DX, 100; IRET
    write(machine, pointer.into(), &[0, 0, 0, 7]);
    write(machine, 4 * u64::from(VECTOR), &[0, 0, 0, 6]);

    let cpu = &mut machine.cpu;
    cpu.sregs.cs = x86_real_mode_segment(SEGMENTS[0], true);
    cpu.sregs.ss = x86_real_mode_segment(0, false);
    cpu.sregs.ds = x86_real_mode_segment(0, false);
    cpu.sregs.idt.base = 0;
    cpu.sregs.idt.limit = 0x3FF;
    cpu.regs.rip = 0;
}

/// Flat code segments, and one for 16-bit code with a base.
fn load_flat_program(machine: &mut Machine) {
    // The descriptors from 08h on: code, data, code, 16-bit code, and code that
    // is not present.
    const DESCRIPTORS: [u64; 5] = [
        0x00CF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
        0x00CF_9B00_0000_FFFF,
        0x0000_9B10_2000_FFFF,
        0x00CF_1B00_0000_FFFF,
    ];
    let pointer = machine.cpu.regs.rbx as u32;
    // CALL 18h:first; CALL FAR [pointer]; INT 60h
    let mut code = vec![0x9A];
    code.extend_from_slice(&(CODE[1] as u32).to_le_bytes());
    code.extend_from_slice(&[0x18, 0, 0xFF, 0x1D]);
    code.extend_from_slice(&pointer.to_le_bytes());
    // DEC EDI; JNZ to the start; HLT
    code.extend_from_slice(&[0xCD, VECTOR, 0xFF, 0xCF, 0x75, 0xED, 0xF4]);
    write(machine, CODE[0], &code);
    write(machine, CODE[1], &[0x83, 0xC2, 1, 0xCB]); // ADD EDX, 1; RETF
    // ADD EDX, 2710h; RETF 0 with 32-bit operands
    let narrow = [0x66, 0x81, 0xC2, 0x10, 0x27, 0, 0, 0x66, 0xCA, 0, 0];
    write(machine, CODE[2], &narrow);
    write(machine, CODE[3], &[0x83, 0xC2, 100, 0xCF]); // ADD EDX, 100; IRETD
    write(machine, pointer.into(), &[0, 0, 0, 0, 0x20, 0]);
    for (index, descriptor) in (1..).zip(DESCRIPTORS) {
        write(machine, GDT + 8 * index, &descriptor.to_le_bytes());
    }
    let handler = CODE[3];
    let gate = handler & 0xFFFF | 0x8 << 16 | 0x8E00 << 32 | handler >> 16 << 48;
    // Also for #NP and #GP.
    for vector in [VECTOR, 11, 13] {
        write(machine, IDT + 8 * u64::from(vector), &gate.to_le_bytes());
    }

    let cpu = &mut machine.cpu;
    (cpu.sregs.gdt.base, cpu.sregs.gdt.limit) = (GDT, 0x2F);
    (cpu.sregs.idt.base, cpu.sregs.idt.limit) = (IDT, 0x7FF);
    cpu.regs.rip = CODE[0];
}

/// Let the CPU compile the program, and start it again from `regs`.
fn warm_up(machine: &mut Machine, regs: &Registers) {
    let sregs = machine.cpu.sregs.clone();
    run(machine);
    let cpu = &mut machine.cpu;
    cpu.regs = regs.clone();
    cpu.sregs = sregs;
    cpu.insn_count = 0;
    cpu.halted = false;
}

/// [`state`], RFLAGS and the segments.
fn far_state(cpu: &X86_64Vcpu) -> ([u64; 6], u64, [(u16, u64); 2]) {
    let sregs = &cpu.sregs;
    let segments = [&sregs.cs, &sregs.ss].map(|segment| (segment.selector, segment.base));
    (state(cpu), cpu.regs.rflags, segments)
}

/// The chain goes on in the other code segment, also in one with another base
/// or another default size.
#[test]
fn far_transfers_are_part_of_the_chain() {
    for mode in [Mode::Real16, Mode::Protected32] {
        let mut direct = far_calls(mode, 2000);
        let mut machine = far_calls(mode, 2000);
        warm_up(&mut machine, &direct.cpu.regs);
        let cpu = &mut machine.cpu;
        // No region starts at the first CALL.
        cpu.step().unwrap();
        let retired = run_chain(cpu, usize::MAX, u64::MAX);
        assert_eq!(retired, 2000 * PASS - 1, "{mode:?}");

        for _ in 0..2000 * PASS {
            direct.cpu.step().unwrap();
        }
        direct.cpu.materialize_flags();
        assert_eq!(far_state(cpu), far_state(&direct.cpu), "{mode:?}");
    }
}

/// The strides end the chain at every instruction, some of them behind a
/// transfer.
#[test]
fn a_chain_of_far_transfers_ends_at_its_stride() {
    for mode in [Mode::Real16, Mode::Protected32] {
        let mut direct = far_calls(mode, 2000);
        let mut machine = far_calls(mode, 2000);
        warm_up(&mut machine, &direct.cpu.regs);
        let cpu = &mut machine.cpu;
        for stride in (1..3 * PASS).chain([40 * PASS]) {
            let key = cpu.jit_cache_key(cpu.regs.rip);
            let has_region = cpu.jit_cache.get(&key).is_some_and(Option::is_some);
            let retired = if has_region {
                let retired = run_chain(cpu, usize::MAX, stride);
                assert!(
                    (stride..stride + PASS).contains(&retired),
                    "{mode:?} {stride}: {retired}"
                );
                retired
            } else {
                cpu.step().unwrap();
                1
            };
            for _ in 0..retired {
                direct.cpu.step().unwrap();
            }
            direct.cpu.materialize_flags();
            assert_eq!(far_state(cpu), far_state(&direct.cpu), "{mode:?} {stride}");
        }
    }
}

/// Behind an IRET that sets TF, the interpreter raises the trap.
#[test]
fn an_interrupt_return_that_sets_tf_ends_the_chain() {
    // PUSH BP; MOV BP, SP; OR [BP + 6], AX; POP BP; IRET
    let handler = [0x55, 0x8B, 0xEC, 0x09, 0x46, 6, 0x5D, 0xCF];
    let mut machine = far_calls(Mode::Real16, 2000);
    write(&machine, u64::from(SEGMENTS[3]) << 4, &handler);
    machine.cpu.regs.rax = 0;
    let regs = machine.cpu.regs.clone();
    warm_up(&mut machine, &regs);
    let cpu = &mut machine.cpu;
    cpu.regs.rax = flags::bits::TF;
    // No region starts at the first CALL.
    cpu.step().unwrap();
    let retired = run_chain(cpu, 128, u64::MAX);
    // The first function, the CALL of the second one, INT and the handler.
    assert_eq!(retired, 2 + 3 + 6);
    assert_eq!(cpu.regs.rip, 11);
    assert_eq!(cpu.sregs.cs.selector, SEGMENTS[0]);
    assert_ne!(cpu.regs.rflags & flags::bits::TF, 0);
}

/// The handler of the guest gets the address of the transfer that faults. The
/// run loop delivers a `#GP`, so that the chain ends in front of the transfer,
/// and the instruction itself the other exceptions.
#[test]
fn a_fault_of_a_far_transfer_ends_the_chain() {
    for selector in [DATA, ABSENT] {
        let mut machine = far_calls(Mode::Protected32, 2000);
        let regs = machine.cpu.regs.clone();
        warm_up(&mut machine, &regs);
        // The second function gets another segment.
        write(&machine, regs.rbx + 4, &selector.to_le_bytes());
        let cpu = &mut machine.cpu;
        let (stack, transfer) = (cpu.regs.rsp, CODE[0] + 7);
        cpu.step().unwrap();
        assert_eq!(run_chain(cpu, 128, u64::MAX), 2, "{selector:#x}");
        if selector == DATA {
            assert_eq!((cpu.regs.rip, cpu.regs.rsp), (transfer, stack));
            assert_eq!(cpu.sregs.cs.selector, 0x8);
            cpu.run_retirement_budget_inner(1).unwrap();
        }
        let frame = stack - 16;
        assert_eq!((cpu.regs.rip, cpu.regs.rsp), (CODE[3], frame));
        let words: u64 = machine.memory.read_obj(GuestAddress(frame)).unwrap();
        assert_eq!(words, transfer << 32 | u64::from(selector));
    }
}

/// A batch ends at its last instruction, also if that is a transfer.
#[test]
fn a_batch_of_far_transfers_has_its_exact_length() {
    for mode in [Mode::Real16, Mode::Protected32] {
        let mut direct = far_calls(mode, 2000);
        let mut machine = far_calls(mode, 2000);
        warm_up(&mut machine, &direct.cpu.regs);
        let (cpu, direct) = (&mut machine.cpu, &mut direct.cpu);
        run_batch(cpu, direct, 20 * PASS, None);
        for count in (1..3 * PASS).chain([40 * PASS]) {
            run_batch(cpu, direct, count, None);
            assert_eq!(far_state(cpu), far_state(direct), "{mode:?} {count}");
        }
    }
}

/// Instructions per second with and without far transfers in the chain.
#[test]
#[ignore = "measurement"]
fn measure_far_transfers() {
    for mode in [Mode::Real16, Mode::Protected32] {
        let mut machine = far_calls(mode, 2000);
        let regs = machine.cpu.regs.clone();
        warm_up(&mut machine, &regs);
        machine.cpu.regs.rdi = 60_000;
        let start = std::time::Instant::now();
        run(&mut machine);
        let elapsed = start.elapsed();
        let nanoseconds = elapsed.as_nanos() / (60_000 * u128::from(PASS));
        println!("[far] {mode:?}: {nanoseconds} ns per instruction");
    }
}
