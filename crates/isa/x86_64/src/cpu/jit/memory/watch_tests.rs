//! The helpers leave watched accesses to the interpreter.

use std::sync::Arc;

use rax_contracts::{MemWatch, StopRanges, VCpu};
use rax_smir::abi::x86_64::GuestRegs;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::cpu::X86_64Vcpu;

const WATCHED: u64 = 0x1008;

/// Runs a helper at multiples of `alignment` around the watched byte. It
/// declines the accesses of `size` bytes that contain the byte, without an
/// effect, and completes the others.
fn check(size: u64, alignment: u64, helper: impl Fn(*mut X86_64Vcpu, &mut GuestRegs, u64) -> u64) {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x3000)]).unwrap());
    let mut cpu = X86_64Vcpu::new(0, memory.clone());
    cpu.sregs.cr0 = 1;
    let watch = Arc::new(MemWatch {
        data: StopRanges::of_addresses([WATCHED]),
        fetches: StopRanges::default(),
    });
    assert!(cpu.set_mem_watch(&watch));
    let cpu = &raw mut cpu;

    let first = (WATCHED - 2 * size) & !(alignment - 1);
    for address in (first..=WATCHED + size).step_by(alignment as usize) {
        let place = format!("{size} bytes at {address:#x}");
        memory
            .write_slice(&[0x5a; 0x100], GuestAddress(0xf80))
            .unwrap();
        let mut state = GuestRegs {
            ctx: cpu as u64,
            apx_enabled: 1,
            ..GuestRegs::default()
        };
        let is_watched = (address..address + size).contains(&WATCHED);
        let completed = helper(cpu, &mut state, address);
        assert_eq!(completed, u64::from(!is_watched), "{place}");
        // SAFETY: the helper has returned, and nothing else borrows the CPU.
        let has_watched_access = unsafe { &*cpu }.mmu.has_watched_access();
        assert!(!has_watched_access, "{place}");
        if is_watched {
            let mut bytes = [0; 0x100];
            memory.read_slice(&mut bytes, GuestAddress(0xf80)).unwrap();
            assert_eq!(bytes, [0x5a; 0x100], "{place}");
        }
    }
}

#[test]
fn helpers_decline_watched_accesses() {
    // SAFETY: each helper gets the live CPU and register file of `check`, which
    // nothing else uses at the time.
    unsafe {
        for size in [1, 2, 4, 8] {
            check(size, 1, |cpu, _, address| {
                rax_jit_mem_store(cpu, address, 0, size as u32)
            });
            check(size, 1, |cpu, _, address| {
                rax_jit_mem_load(cpu, address, size as u32, 0).ok
            });
        }
        for size in [16, 32, 64] {
            check(size, 4, |_, state, address| {
                rax_jit_vec_store(state, address, 1, size as u32)
            });
            check(size, 4, |_, state, address| {
                rax_jit_vec_load(state, address, 1, size as u32, 0)
            });
        }
        // PUSH2 stores below the stack pointer.
        check(16, 16, |_, state, address| {
            state.gpr[4] = address + 16;
            rax_jit_pair_store(state, 0, 1)
        });
        check(16, 16, |_, state, address| {
            state.gpr[4] = address;
            rax_jit_pair_load(state, 0, 1)
        });
    }
}
