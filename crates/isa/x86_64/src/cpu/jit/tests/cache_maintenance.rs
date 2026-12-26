//! Native cache-maintenance boundaries in 64-bit, 32-bit and 16-bit code.

use super::census::machine::{Machine, Mode};
use super::*;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn cpu_with_code(code: &[u8]) -> X86_64Vcpu {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x10000)]).unwrap());
    memory.write_slice(code, GuestAddress(0)).unwrap();
    let mut cpu = X86_64Vcpu::new(0, memory);
    cpu.sregs.efer = 1 << 10;
    cpu.sregs.cs.l = true;
    cpu.sregs.cs.selector = 0;
    cpu.sregs.cr0 = 1 | (1 << 3);
    cpu.regs.rip = 0;
    cpu.regs.rax = 0x1234;
    cpu.regs.rsp = 0x8000;
    cpu.regs.rflags = 0x8d7;
    cpu.set_jit_mem(false);
    cpu.set_jit_call(false);
    cpu
}

#[test]
fn native_cache_maintenance_stops_at_the_exact_next_instruction() {
    for instruction in [&[0x0f, 0x08][..], &[0x0f, 0x09], &[0xf3, 0x0f, 0x09]] {
        let mut code = instruction.to_vec();
        code.extend_from_slice(&[0xb8, 0xad, 0x0b, 0, 0, 0xeb, 0, 0xf4]);
        let mut cpu = cpu_with_code(&code);
        let region = cpu
            .jit_compile_region()
            .unwrap()
            .expect("native cache operation");
        cpu.jit_run_region_native(&region);
        assert_eq!(cpu.regs.rip, instruction.len() as u64);
        assert_eq!(cpu.regs.rax, 0x1234);
        assert_eq!(cpu.sregs.cr0, 1 | (1 << 3));
        assert_eq!(cpu.regs.rflags, 0x8d7);
    }
}

/// A flush or a write back of a line has the checks and faults of a byte load,
/// and sets the accessed flag but not the dirty flag (Intel SDM Vol. 2A,
/// CLFLUSH, CLFLUSHOPT and CLWB).
#[test]
fn a_flushed_address_is_checked_like_a_load() {
    const ENTRY: GuestAddress = GuestAddress(0x3008);
    const ACCESSED: u64 = 0x20;

    let instructions: [&[u8]; 3] = [
        &[0x0F, 0xAE, 0x3B],       // clflush [rbx]
        &[0x66, 0x0F, 0xAE, 0x3B], // clflushopt [rbx]
        &[0x66, 0x0F, 0xAE, 0x33], // clwb [rbx]
    ];
    for instruction in instructions {
        let code = [instruction, &[0xF4]].concat();
        for entry in [0x20_0087u64, 0x20_0085, 0] {
            for is_native in [false, true] {
                let what = format!("{instruction:02x?} entry {entry:#x} native {is_native}");
                let mut machine = Machine::new(Mode::Long);
                let pc = machine.load(&code);
                machine.memory.write_obj(entry, ENTRY).unwrap();
                machine.cpu.mmu.flush_tlb();
                if is_native {
                    let region = machine.cpu.jit_compile_region().unwrap();
                    machine.cpu.jit_run_region(&region.expect("native flush"));
                }
                let mut fault = None;
                if machine.cpu.regs.rip == pc {
                    fault = machine.cpu.step().err();
                }

                let is_present = entry != 0;
                assert_eq!(fault.is_none(), is_present, "{what}: {fault:?}");
                let end = pc + instruction.len() as u64;
                let expected = if is_present { end } else { pc };
                assert_eq!(machine.cpu.regs.rip, expected, "{what}");
                let after: u64 = machine.memory.read_obj(ENTRY).unwrap();
                let accessed = if is_present { ACCESSED } else { 0 };
                assert_eq!(after, entry | accessed, "{what}");
            }
        }
    }
}

#[test]
fn native_cache_maintenance_stops_at_the_next_instruction_outside_long_mode() {
    for instruction in [&[0x0f, 0x08][..], &[0x0f, 0x09], &[0xf3, 0x0f, 0x09]] {
        let mut code = instruction.to_vec();
        code.extend_from_slice(&[0xeb, 0, 0xf4]);
        for default32 in [false, true] {
            let mut cpu = cpu_with_code(&code);
            cpu.sregs.cs.l = false;
            cpu.sregs.cs.db = default32;
            let region = cpu
                .jit_compile_region()
                .unwrap()
                .unwrap_or_else(|| panic!("{instruction:x?} default32={default32}"));
            cpu.jit_run_region_native(&region);
            assert_eq!(cpu.regs.rip, instruction.len() as u64);
            assert_eq!(cpu.regs.rax, 0x1234);
            assert_eq!(cpu.regs.rflags, 0x8d7);
        }
    }
}
