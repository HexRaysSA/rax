//! Architectural state at a memory access that native code hands back.

use super::census::differential::{differences, prepare, undefined_flags};
use super::census::machine::{Machine, Mode};
use super::*;
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const CR0_PE: u64 = 1;
const CR0_WP: u64 = 1 << 16;
const EFER_LMA: u64 = 1 << 10;
/// Address without guest memory.
const UNMAPPED: u64 = 0x4_0000;

/// Page directory entry of the operands and of the stack in the test machine,
/// 2 MiB at 2 MiB.
const ENTRY: GuestAddress = GuestAddress(0x3008);
const WRITABLE: u64 = 0x20_0087;
const READ_ONLY: u64 = 0x20_0085;
const DIRTY: u64 = 1 << 6;

fn test_vcpu(code: &[u8]) -> X86_64Vcpu {
    let memory =
        Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x1_0000)]).unwrap());
    memory.write_slice(code, GuestAddress(0)).unwrap();
    let mut vcpu = X86_64Vcpu::new(0, memory);
    vcpu.sregs.cr0 = CR0_PE;
    vcpu.sregs.efer = EFER_LMA;
    vcpu.sregs.cs.l = true;
    vcpu.regs.rip = 0;
    vcpu.regs.rax = 1;
    vcpu.regs.rdi = UNMAPPED;
    vcpu.regs.rsp = 0x9000;
    vcpu.regs.rflags = 0x2;
    vcpu.set_jit_mem(true);
    vcpu.set_jit_call(false);
    vcpu
}

/// Instructions that write [RBX], [RDI] or the stack.
const WRITES: &[(&str, &[u8])] = &[
    ("mov [rbx], ax", &[0x66, 0x89, 0x03]),
    ("mov dword [rbx], 1", &[0xC7, 0x03, 1, 0, 0, 0]),
    ("add [rbx], rax", &[0x48, 0x01, 0x03]),
    ("adc byte [rbx], 1", &[0x80, 0x13, 1]),
    ("neg qword [rbx]", &[0x48, 0xF7, 0x1B]),
    ("inc word [rbx]", &[0x66, 0xFF, 0x03]),
    ("not qword [rbx]", &[0x48, 0xF7, 0x13]),
    ("shl qword [rbx], 3", &[0x48, 0xC1, 0x23, 3]),
    ("rol byte [rbx], 1", &[0xD0, 0x03]),
    ("rcr word [rbx], cl", &[0x66, 0xD3, 0x1B]),
    ("shld [rbx], rax, 3", &[0x48, 0x0F, 0xA4, 0x03, 3]),
    ("bts qword [rbx], 5", &[0x48, 0x0F, 0xBA, 0x2B, 5]),
    ("btr [rbx], ecx", &[0x0F, 0xB3, 0x0B]),
    ("sete [rbx]", &[0x0F, 0x94, 0x03]),
    ("xchg [rbx], rax", &[0x48, 0x87, 0x03]),
    ("xadd [rbx], cx", &[0x66, 0x0F, 0xC1, 0x0B]),
    ("cmpxchg [rbx], cl", &[0x0F, 0xB0, 0x0B]),
    ("cmpxchg [rbx], ch", &[0x0F, 0xB0, 0x2B]),
    ("cmpxchg [rbx], cx", &[0x66, 0x0F, 0xB1, 0x0B]),
    ("cmpxchg [rbx], ecx", &[0x0F, 0xB1, 0x0B]),
    ("cmpxchg [rbx], rcx", &[0x48, 0x0F, 0xB1, 0x0B]),
    ("cmpxchg [rbx], rbp", &[0x48, 0x0F, 0xB1, 0x2B]),
    ("cmpxchg8b [rbx]", &[0x0F, 0xC7, 0x0B]),
    ("cmpxchg16b [rbx]", &[0x48, 0x0F, 0xC7, 0x0B]),
    ("lock add [rbx], rax", &[0xF0, 0x48, 0x01, 0x03]),
    ("lock and [rbx], ecx", &[0xF0, 0x21, 0x0B]),
    ("lock dec dword [rbx]", &[0xF0, 0xFF, 0x0B]),
    ("lock xadd [rbx], rax", &[0xF0, 0x48, 0x0F, 0xC1, 0x03]),
    ("lock bts [rbx], ecx", &[0xF0, 0x0F, 0xAB, 0x0B]),
    ("lock cmpxchg [rbx], cl", &[0xF0, 0x0F, 0xB0, 0x0B]),
    ("lock cmpxchg [rbx], rcx", &[0xF0, 0x48, 0x0F, 0xB1, 0x0B]),
    ("lock cmpxchg8b [rbx]", &[0xF0, 0x0F, 0xC7, 0x0B]),
    ("push rax", &[0x50]),
    ("pushfq", &[0x9C]),
    ("pop qword [rbx]", &[0x8F, 0x03]),
    ("enter 24, 0", &[0xC8, 24, 0, 0]),
    ("movups [rbx], xmm1", &[0x0F, 0x11, 0x0B]),
    ("movq [rbx], xmm1", &[0x66, 0x0F, 0xD6, 0x0B]),
    ("vmovups [rbx], ymm1", &[0xC5, 0xFC, 0x11, 0x0B]),
    ("fstp qword [rbx]", &[0xDD, 0x1B]),
    ("stosq", &[0x48, 0xAB]),
    ("rep stosb", &[0xF3, 0xAA]),
];

/// Execute up to the instruction at `end` or the first exception. Returns the
/// exception and the number of instructions that the interpreter has executed.
fn run_to(machine: &mut Machine, end: u64, native: bool) -> (Option<String>, u64) {
    let mut interpreted = 0;
    while machine.cpu.regs.rip != end {
        let cpu = &mut machine.cpu;
        if native {
            let before = cpu.insn_count;
            let region = cpu.jit_compile_region_with_options(true, true, None);
            if let Some(region) = region.expect("compile") {
                cpu.jit_run_region(&region);
            }
            if cpu.insn_count != before {
                continue;
            }
        }
        interpreted += 1;
        match cpu.step() {
            Ok(None) => {}
            stop => return (Some(format!("{stop:?}")), interpreted),
        }
    }
    (None, interpreted)
}

/// A write to a read-only page raises #PF in front of every change, and a write
/// to another page sets its dirty bit. `CMPXCHG` writes the old value back if the
/// comparison fails (Intel SDM Vol. 2A, CMPXCHG and CMPXCHG8B/CMPXCHG16B).
#[test]
fn every_write_checks_the_page_and_marks_it_as_dirty() {
    const VALUE: u64 = 0x1234_5678_9ABC_DEF0;
    const STACK: u64 = 0x30_0000;
    let address = Mode::Long.data() + 0x40;
    let mut machines = [Machine::new(Mode::Long), Machine::new(Mode::Long)];
    let mut wrong = Vec::new();
    for (index, &(name, write)) in WRITES.iter().enumerate() {
        // ADD R10D, 1; the write; ADD R11D, 1; HLT
        let mut code = vec![0x41, 0x83, 0xC2, 0x01];
        code.extend_from_slice(write);
        code.extend_from_slice(&[0x41, 0x83, 0xC3, 0x01, 0xF4]);
        for entry in [WRITABLE, READ_ONLY] {
            // The comparison of CMPXCHG succeeds and fails.
            for difference in [0, 1] {
                let results = machines.each_mut().map(|machine| {
                    let pc = machine.load(&code);
                    prepare(machine, pc, 2 * index as u64);
                    machine.memory.write_obj(entry, ENTRY).unwrap();
                    let operand = [VALUE, VALUE >> 32];
                    let place = GuestAddress(address);
                    machine.memory.write_obj(operand, place).unwrap();
                    let cpu = &mut machine.cpu;
                    cpu.sregs.cr0 |= CR0_WP;
                    (cpu.regs.rbx, cpu.regs.rcx) = (address, 0x0506);
                    (cpu.regs.rax, cpu.regs.rdx) = (VALUE ^ difference, VALUE >> 32);
                    cpu.mmu.flush_tlb();
                    pc + code.len() as u64 - 1
                });
                let label = format!("{name}, difference {difference}, entry {entry:#x}");
                let [native, direct] = &mut machines;
                let (stop, interpreted) = run_to(native, results[0], true);
                let (expected, _) = run_to(direct, results[1], false);
                let is_fault = expected.is_some();
                assert_eq!(is_fault, entry == READ_ONLY, "{label}: {expected:?}");
                assert_eq!(interpreted, u64::from(is_fault), "{label}: native code");

                let count = direct.cpu.regs.rcx as u8;
                let undefined = undefined_flags(Mode::Long, write, count);
                let windows = [(Mode::Long.data(), 0x1000), (STACK - 0x100, 0x200)];
                let mut found = differences(native, direct, undefined, &windows);
                let entries = [&*native, &*direct]
                    .map(|machine| machine.memory.read_obj::<u64>(ENTRY).unwrap());
                if stop != expected || entries[0] != entries[1] {
                    found.push(format!("{stop:?} {expected:?} {entries:x?}"));
                }
                assert_eq!(entries[1] & DIRTY != 0, !is_fault, "{label}: dirty bit");
                if !found.is_empty() {
                    wrong.push(format!("{label}: {found:?}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `ARPL` changes its destination only if its RPL is lower than the one of the
/// source (Intel SDM Vol. 2A, ARPL). Otherwise it is a read, which a read-only
/// page allows and which leaves the page clean.
#[test]
fn arpl_writes_only_a_selector_that_it_changes() {
    // ADD EDX, 1; ARPL [EBX], CX; ADD ESI, 1; HLT
    const CODE: [u8; 9] = [0x83, 0xC2, 1, 0x63, 0x0B, 0x83, 0xC6, 1, 0xF4];
    let address = Mode::Long.data() + 0x40;
    let mut machines = [Machine::new(Mode::Long), Machine::new(Mode::Long)];
    for entry in [WRITABLE, READ_ONLY] {
        for destination in 0x5558..0x555Cu16 {
            for source in 0x1230..0x1234u16 {
                let end = machines.each_mut().map(|machine| {
                    let pc = machine.load(&CODE);
                    machine.reset_cpu();
                    machine.memory.write_obj(entry, ENTRY).unwrap();
                    let place = GuestAddress(address);
                    machine.memory.write_obj(destination, place).unwrap();
                    let cpu = &mut machine.cpu;
                    cpu.sregs.cr0 |= CR0_WP;
                    cpu.sregs.cs.l = false;
                    for segment in [&mut cpu.sregs.cs, &mut cpu.sregs.ss, &mut cpu.sregs.ds] {
                        segment.db = true;
                    }
                    cpu.regs.rip = pc;
                    // The addition in front sets every status flag but ZF.
                    (cpu.regs.rbx, cpu.regs.rdx) = (address, 0x7FFF_FFFF);
                    cpu.regs.rcx = source.into();
                    cpu.mmu.flush_tlb();
                    pc + CODE.len() as u64 - 1
                });
                let label = format!("ARPL {destination:#x}, {source:#x}, entry {entry:#x}");
                let [native, direct] = &mut machines;
                let (stop, interpreted) = run_to(native, end[0], true);
                let (expected, _) = run_to(direct, end[1], false);
                let is_write = destination & 3 < source & 3;
                let is_fault = is_write && entry == READ_ONLY;
                assert_eq!(expected.is_some(), is_fault, "{label}: {expected:?}");
                assert_eq!(stop, expected, "{label}");
                if cfg!(target_arch = "x86_64") {
                    assert_eq!(interpreted, u64::from(is_fault), "{label}: native code");
                }
                let found = differences(native, direct, 0, &[(Mode::Long.data(), 0x1000)]);
                assert!(found.is_empty(), "{label}: {found:?}");
                for machine in [native, direct] {
                    let entry: u64 = machine.memory.read_obj(ENTRY).unwrap();
                    let is_dirty = entry & DIRTY != 0;
                    assert_eq!(is_dirty, is_write && !is_fault, "{label}: dirty bit");
                }
            }
        }
    }
}

/// The definitions before a refused access are visible to its fault handler,
/// even when later instructions of the region overwrite them.
#[test]
fn a_refused_access_observes_registers_and_flags_that_die_after_it() {
    let programs: [(&str, &[u8]); 2] = [
        (
            "mov eax, 0x11111111; mov rcx, [rdi]; mov eax, 0x22222222; hlt",
            &[
                0xB8, 0x11, 0x11, 0x11, 0x11, // mov eax, 0x11111111
                0x48, 0x8B, 0x0F, // mov rcx, [rdi]
                0xB8, 0x22, 0x22, 0x22, 0x22, // mov eax, 0x22222222
                0xF4,
            ],
        ),
        (
            "cmp eax, 2; mov [rdi], rcx; cmp eax, 1; hlt",
            &[
                0x3D, 0x02, 0x00, 0x00, 0x00, // cmp eax, 2
                0x48, 0x89, 0x0F, // mov [rdi], rcx
                0x3D, 0x01, 0x00, 0x00, 0x00, // cmp eax, 1
                0xF4,
            ],
        ),
    ];
    for (name, code) in programs {
        let mut direct = test_vcpu(code);
        assert!(direct.step().expect("direct step").is_none(), "{name}");

        let mut native = test_vcpu(code);
        let region = native
            .jit_compile_region()
            .expect("compile")
            .unwrap_or_else(|| panic!("{name}: not native eligible"));
        native.jit_run_region_native(&region);

        assert_eq!(native.regs.rip, 5, "{name}: the access must be handed back");
        assert_eq!(native.regs.rax, direct.regs.rax, "{name}: RAX");
        direct.materialize_flags();
        native.materialize_flags();
        assert_eq!(native.regs.rflags, direct.regs.rflags, "{name}: RFLAGS");
    }
}
