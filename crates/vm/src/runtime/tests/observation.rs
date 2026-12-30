//! What an x86 CPU tells about the registers and the memory accesses of single
//! instructions.

use super::fixture::{BSP, Fixture};
use super::*;
use rax_core::attempt::Notice;
use rax_core::registers::x86_64::{CELLS, RAX, RBX, RCX, RFLAGS, RSP, YMM};
use rax_memory::log::{Contents, Part};
use vm_memory::{Bytes, GuestAddress};

const MEMORY: usize = 0x10000;
const DATA: u64 = 0x9000;
const STACK: u64 = 0xe000;
const HANDLER: u64 = 0xa000;

/// An access: whether it writes, its address and its bytes.
type Access = (bool, u64, Vec<u8>);

/// The accesses of a part of the last step.
fn accesses(cpu: &mut dyn VCpu, part: Part) -> Vec<Access> {
    let log = cpu.access_log().unwrap().accesses(part);
    let accesses = log.map(|access| {
        let bytes = match access.contents {
            Contents::Word { size, value } => value.to_le_bytes()[..usize::from(size)].to_vec(),
            Contents::Bytes(bytes) => bytes.to_vec(),
        };
        (access.is_write, access.address, bytes)
    });
    accesses.collect()
}

fn cells(cpu: &dyn VCpu) -> Vec<u64> {
    let mut cells = vec![0; CELLS];
    assert!(cpu.read_registers(&mut cells));
    cells
}

struct Machine(Fixture);

impl Machine {
    fn new() -> Self {
        let machine = Self(Fixture::new(1));
        machine.0.write(HANDLER, &[0x90, 0xf4]);
        for vector in [3, 6, 13] {
            let gate = [0x00, 0xa0, 0x08, 0x00, 0x00, 0x8e, 0x00, 0x00];
            machine.0.write(vector * 8, &gate);
        }
        machine
    }

    fn cpu(&mut self) -> &mut dyn VCpu {
        &mut *self.0.vm.vcpus[0]
    }

    fn memory(&self) -> Vec<u8> {
        let mut bytes = vec![0; MEMORY];
        let memory = self.0.vm.guest_mem.memory();
        memory.read_slice(&mut bytes, GuestAddress(0)).unwrap();
        bytes
    }

    /// Runs one step at `code` while everything is observed.
    fn step(&mut self, code: &[u8], flags: u64) {
        self.0.write(BSP, code);
        let cpu = self.cpu();
        let CpuState::X86_64(mut state) = cpu.get_state().unwrap() else {
            unreachable!()
        };
        let regs = &mut state.regs;
        (regs.rip, regs.rflags) = (BSP, 2 | flags);
        (regs.rax, regs.rbx, regs.rcx) = (0x1122_3344, DATA, 4);
        (regs.rdx, regs.rsi, regs.rdi) = (0x5566_7788, DATA + 0x140, DATA + 0x280);
        (regs.rbp, regs.rsp) = (DATA + 0x300, STACK);
        regs.xmm[0] = [0x8180_8382_8584_8786, 0x0102_0304_0506_0708];
        regs.xmm[1] = [0x80ff_0080_ff00_80ff, 0xff00_ff00_ff00_ff00];
        regs.ymm_high[0] = [11, 12];
        state.sregs.cr4 |= 1 << 9 | 1 << 18;
        (state.sregs.idt.base, state.sregs.idt.limit) = (0, 2047);
        (state.sregs.gdt.base, state.sregs.gdt.limit) = (0x7300, 23);
        cpu.set_state(&CpuState::X86_64(state)).unwrap();
        let log = cpu.attempt_log().unwrap();
        log.set(true);
        log.watch_registers(CELLS);
        cpu.access_log().unwrap().clear();
        cpu.access_log().unwrap().set(true);
        cpu.run_retirement_budget(1).unwrap();
    }
}

#[test]
fn logged_accesses_reproduce_memory() {
    let mut machine = Machine::new();
    let pattern: Vec<u8> = (0..0x800u32).map(|index| (index * 7 + 3) as u8).collect();
    machine.0.write(DATA, &pattern);
    const DOWN: u64 = 1 << 10;
    let instructions: &[(&str, &[u8], u64)] = &[
        ("mov eax, 7", &[0xb8, 7, 0, 0, 0], 0),
        ("push eax", &[0x50], 0),
        ("pusha", &[0x60], 0),
        ("popa", &[0x61], 0),
        ("push [ebx]", &[0xff, 0x33], 0),
        ("pop [ebx]", &[0x8f, 0x03], 0),
        ("call", &[0xe8, 0, 0, 0, 0], 0),
        ("ret", &[0xc3], 0),
        ("enter 16, 2", &[0xc8, 16, 0, 2], 0),
        ("leave", &[0xc9], 0),
        ("mov [ebx], al", &[0x88, 0x03], 0),
        ("mov [ebx], ax", &[0x66, 0x89, 0x03], 0),
        ("mov [ebx], eax", &[0x89, 0x03], 0),
        (
            "mov [0x9fff], ebx",
            &[0x89, 0x1d, 0xff, 0x9f, 0x00, 0x00],
            0,
        ),
        ("xchg [ebx], eax", &[0x87, 0x03], 0),
        ("cmpxchg [ebx], edx", &[0x0f, 0xb1, 0x13], 0),
        ("lock cmpxchg [ebx], edx", &[0xf0, 0x0f, 0xb1, 0x13], 0),
        ("lock xadd [ebx], eax", &[0xf0, 0x0f, 0xc1, 0x03], 0),
        ("lock cmpxchg8b [ebx]", &[0xf0, 0x0f, 0xc7, 0x0b], 0),
        ("inc [ebx]", &[0xff, 0x03], 0),
        ("lock inc [ebx + 1]", &[0xf0, 0xff, 0x43, 0x01], 0),
        ("bts [ebx], 5", &[0x0f, 0xba, 0x2b, 0x05], 0),
        ("movsb", &[0xa4], 0),
        ("lodsd", &[0xad], 0),
        ("rep movsb", &[0xf3, 0xa4], 0),
        ("rep movsd", &[0xf3, 0xa5], 0),
        ("rep movsd, down", &[0xf3, 0xa5], DOWN),
        ("rep stosd", &[0xf3, 0xab], 0),
        ("rep stosb, down", &[0xf3, 0xaa], DOWN),
        ("repne cmpsb", &[0xf2, 0xa6], 0),
        ("repne scasd", &[0xf2, 0xaf], 0),
        ("fld [ebx]", &[0xd9, 0x03], 0),
        ("fstp tword [ebx]", &[0xdb, 0x3b], 0),
        ("fnstenv [ebx]", &[0xd9, 0x33], 0),
        ("fnsave [ebx]", &[0xdd, 0x33], 0),
        ("movaps [ebx], xmm0", &[0x0f, 0x29, 0x03], 0),
        ("movaps xmm0, [ebx]", &[0x0f, 0x28, 0x03], 0),
        ("movups [ebx + 1], xmm0", &[0x0f, 0x11, 0x43, 0x01], 0),
        ("maskmovdqu xmm0, xmm1", &[0x66, 0x0f, 0xf7, 0xc1], 0),
        ("fxsave [ebx]", &[0x0f, 0xae, 0x03], 0),
        ("fxrstor [ebx]", &[0x0f, 0xae, 0x0b], 0),
        ("sgdt [ebx]", &[0x0f, 0x01, 0x03], 0),
    ];
    for (name, code, flags) in instructions {
        machine.0.write(BSP, code);
        let mut shadow = machine.memory();
        machine.step(code, *flags);
        let cpu = machine.cpu();
        assert_eq!(accesses(cpu, Part::Before), [], "{name}");
        assert_eq!(accesses(cpu, Part::After), [], "{name}");
        for (is_write, address, bytes) in accesses(cpu, Part::Instruction) {
            let range = address as usize..address as usize + bytes.len();
            match is_write {
                true => shadow[range].copy_from_slice(&bytes),
                false => assert_eq!(shadow[range], bytes, "{name} reads {address:#x}"),
            }
        }
        let memory = machine.memory();
        let differs = (0..MEMORY).find(|&index| shadow[index] != memory[index]);
        assert_eq!(differs, None, "{name}");
        assert_ne!(machine.cpu().current_pc(), HANDLER, "{name} has failed");
    }
}

#[test]
fn accesses_have_all_their_bytes() {
    let mut machine = Machine::new();
    machine.0.write(DATA + 0x140, &[1, 2, 3, 4]);
    machine.0.write(DATA + 0x280, &[1, 2, 9, 4]);
    let mut check = |code: &[u8], expected: &[Access]| {
        machine.step(code, 0);
        assert_eq!(accesses(machine.cpu(), Part::Instruction), expected);
    };
    let low = 0x8180_8382_8584_8786u64.to_le_bytes().to_vec();
    let high = 0x0102_0304_0506_0708u64.to_le_bytes().to_vec();
    // movups [ebx], xmm0
    let halves = [(true, DATA, low), (true, DATA + 8, high)];
    check(&[0x0f, 0x11, 0x03], &halves);
    // repe cmpsb
    let (left, right) = (DATA + 0x140, DATA + 0x280);
    let compared = [
        (false, left, vec![1]),
        (false, right, vec![1]),
        (false, left + 1, vec![2]),
        (false, right + 1, vec![2]),
        (false, left + 2, vec![3]),
        (false, right + 2, vec![9]),
    ];
    check(&[0xf3, 0xa6], &compared);
}

#[test]
fn registers_surround_an_instruction() {
    let mut machine = Machine::new();
    // add eax, ebx
    machine.step(&[0x01, 0xd8], 0);
    let cpu = machine.cpu();
    let log = cpu.attempt_log().unwrap();
    assert_eq!(log.registers_after(), None);
    let before = log.registers_before().to_vec();
    let after = cells(cpu);
    assert_eq!(before[usize::from(RAX)], 0x1122_3344);
    assert_eq!(before[usize::from(RCX)], 4);
    assert_eq!(before[usize::from(RFLAGS)], 2);
    let vector = usize::from(YMM);
    let expected = [0x8180_8382_8584_8786, 0x0102_0304_0506_0708, 11, 12];
    assert_eq!(before[vector..vector + 4], expected);
    let changed: Vec<usize> = (0..CELLS).filter(|&i| before[i] != after[i]).collect();
    // The parity flag depends on 0x44.
    assert_eq!(changed, [usize::from(RAX), usize::from(RFLAGS)]);
    assert_eq!(after[usize::from(RAX)], 0x1122_3344 + DATA);
    assert_eq!(after[usize::from(RFLAGS)], 2 | 1 << 2);
    let CpuState::X86_64(state) = cpu.get_state().unwrap() else {
        unreachable!()
    };
    assert_eq!(state.regs.rflags, after[usize::from(RFLAGS)]);
    // A shorter row has the same first cells.
    let mut few = [0; 5];
    cpu.read_registers(&mut few);
    assert_eq!(few, after[..5]);
}

#[test]
fn an_exception_does_not_belong_to_its_instruction() {
    // The instruction, its exception, and whether it has written to its stack.
    let cases: &[(&[u8], u64)] = &[
        (&[0x0f, 0x0b], 6),  // ud2
        (&[0xcc], 3),        // int3
        (&[0x8e, 0xd8], 13), // mov ds, ax
    ];
    for (code, vector) in cases {
        let mut machine = Machine::new();
        machine.step(code, 0);
        let cpu = machine.cpu();
        assert_eq!(cpu.current_pc(), HANDLER);
        let instruction = accesses(cpu, Part::Instruction);
        assert!(instruction.iter().all(|access| !access.0));
        let delivery = accesses(cpu, Part::After);
        let gate = (false, vector * 8, 8);
        let read = delivery.iter().map(|(w, a, b)| (*w, *a, b.len()));
        assert!(read.clone().any(|access| access == gate), "{delivery:?}");
        let words = if *vector == 13 { 4 } else { 3 };
        let written: Vec<u64> = delivery.iter().filter(|a| a.0).map(|a| a.1).collect();
        assert!(written.contains(&(STACK - 4)), "{delivery:?}");
        assert!(written.contains(&(STACK - 4 * words)), "{delivery:?}");
        let sp = usize::from(RSP);
        let now = cells(cpu);
        assert_eq!(now[sp], STACK - 4 * words);
        let log = cpu.attempt_log().unwrap();
        assert_eq!(log.registers_before()[sp], STACK);
        assert_eq!(log.registers_after().unwrap()[sp], STACK);
        let notices = log.take_notices();
        assert!(matches!(notices[..], [(true, Notice::Exception(e))] if e.number == *vector));
        // The next instruction, a NOP, does nothing.
        cpu.access_log().unwrap().clear();
        cpu.run_retirement_budget(1).unwrap();
        assert!(cpu.access_log().unwrap().is_empty());
        let log = cpu.attempt_log().unwrap();
        assert_eq!(log.registers_after(), None);
        assert_eq!(log.registers_before(), now);
        assert_eq!(log.registers_before()[usize::from(RBX)], DATA);
    }
}
