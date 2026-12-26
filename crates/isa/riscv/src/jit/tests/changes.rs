//! Instructions that change while the runtime reads, compiles or runs them.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use rax_model_riscv::{FlatMemory, MemResult, Memory, RiscVConfig, RiscVExit};
use rax_smir::optimize::OptLevel;

use super::asm::*;
use super::{CODE, MEMORY_LEN, cpu_with_code};
use crate::cpu::RiscVCpu;

/// RAM without host pointers. Another writer replaces one instruction parcel
/// right after the runtime has read it ahead for a chosen number of times.
#[derive(Debug)]
struct ContendedMemory {
    ram: Mutex<FlatMemory>,
    address: u64,
    parcel: u16,
    remaining_reads: AtomicU64,
}

impl Memory for ContendedMemory {
    fn read(&self, address: u64, buffer: &mut [u8]) -> MemResult<()> {
        self.ram.lock().unwrap().read(address, buffer)
    }

    fn write(&mut self, address: u64, data: &[u8]) -> MemResult<()> {
        self.ram.lock().unwrap().write(address, data)
    }

    fn probe(&self, address: u64, size: usize, write: bool) -> MemResult<()> {
        self.ram.lock().unwrap().probe(address, size, write)
    }

    fn probe_fetch(&self, address: u64) -> MemResult<u16> {
        let mut ram = self.ram.lock().unwrap();
        let parcel = ram.read_u16(address)?;
        let remaining = self.remaining_reads.load(Ordering::Relaxed);
        if address == self.address && remaining != 0 {
            self.remaining_reads.store(remaining - 1, Ordering::Relaxed);
            if remaining == 1 {
                ram.write_u16(address, self.parcel)?;
            }
        }
        Ok(parcel)
    }

    fn shared_with_harts(&self) -> bool {
        true
    }
}

#[test]
fn code_that_changes_while_it_is_compiled_is_noticed_after_fence_i() {
    let program = [FENCE_I, addi(5, 0, 1), ECALL];
    let replacement = addi(5, 0, 2);
    let changed = CODE + 6;
    for reads in 1..=6 {
        let mut ram = FlatMemory::new(0, MEMORY_LEN);
        ram.write(CODE, &assemble(&program)).unwrap();
        let memory = ContendedMemory {
            ram: Mutex::new(ram),
            address: changed,
            parcel: (replacement >> 16) as u16,
            remaining_reads: AtomicU64::new(reads),
        };
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(memory));
        cpu.set_pc(CODE);
        assert_eq!(cpu.run_jit(100, OptLevel::O2), RiscVExit::Ecall);
        // The change is complete now, however often the runtime read the code.
        cpu.write_memory(changed, &replacement.to_le_bytes()[2..])
            .unwrap();
        cpu.set_pc(CODE);
        assert_eq!(cpu.run_jit(100, OptLevel::O2), RiscVExit::Ecall);
        assert_eq!(cpu.x(5), 2, "changed after {reads} reads");
    }
}

#[test]
fn a_store_of_the_interpreter_to_compiled_code_takes_effect_at_once() {
    const STORE: u64 = CODE + 0x100;
    let program = [addi(6, 6, 1), addi(5, 5, 1), ECALL];
    let run = |native: bool| {
        let mut cpu = cpu_with_code(RiscVConfig::rv64gc(), &assemble(&program));
        let offset = (CODE as i32) - (STORE as i32 + 4);
        cpu.write_memory(STORE, &assemble(&[sw(7, 1, 0), jal(0, offset)]))
            .unwrap();
        cpu.set_x(1, CODE);
        let step = |cpu: &mut RiscVCpu, budget| match native {
            true => cpu.run_jit(budget, OptLevel::O2),
            false => cpu.run(budget),
        };
        // The first store changes nothing, so all code is compiled before the
        // second one.
        for replacement in [addi(6, 6, 1), addi(6, 6, 16)] {
            cpu.set_x(7, u64::from(replacement));
            cpu.set_pc(STORE);
            // The block of the store is longer than this budget.
            assert_eq!(step(&mut cpu, 1), RiscVExit::Continue);
            assert_eq!(step(&mut cpu, 100), RiscVExit::Ecall);
        }
        cpu
    };
    let (native, direct) = (run(true), run(false));
    assert_eq!(direct.x(6), 1 + 16);
    assert_eq!(native.x(6), direct.x(6));
    assert!(native.checkpoint_state() == direct.checkpoint_state());
}
