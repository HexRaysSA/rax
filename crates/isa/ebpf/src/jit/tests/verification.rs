//! `RAX_JIT_VERIFY`: what the comparison finds and what it leaves behind.

use rax_state::ebpf::MM_BYTECODE_START;

use super::*;
use crate::memory::smir::SbpfMemoryMapping;

const VERIFIED: EbpfJitOptions = EbpfJitOptions {
    verify: true,
    ..EAGER
};

/// Address of the data.
const DATA: u64 = 0x800;

/// Memory whose native view shows other bytes than its methods, as a wrong
/// host address in native code would.
struct Displaced {
    memory: FlatMemory,
    native: FlatMemory,
}

impl EbpfMemory for Displaced {
    fn native_view(&mut self, view: &mut MemoryView) -> bool {
        self.native.native_view(view)
    }

    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        self.memory.read_bytes(addr, buf)
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
        self.memory.write_bytes(addr, data)
    }
}

/// Run `access` through R1 with `native` in place of the first data byte.
fn run_displaced(access: [u8; 8], native: u8) -> EbpfExit {
    let program = [access, le(0xb7, 0, 0, 0, 0), le(0x95, 0, 0, 0, 0)].concat();
    let new_memory = |first: u8| {
        let mut memory = FlatMemory::new(0x1000);
        memory.load(0, &program);
        memory.load(DATA as usize, &[first]);
        memory
    };
    let mut memory = Displaced {
        memory: new_memory(1),
        native: new_memory(native),
    };
    let mut cpu = EbpfCpu::rfc9669();
    cpu.regs.r[1] = DATA;
    EbpfJit::new(VERIFIED).run(&mut cpu, &mut memory)
}

#[test]
fn equal_memories_agree() {
    let load = le(0x79, 2, 1, 0, 0);
    assert_eq!(run_displaced(load, 1), EbpfExit::Exit { r0: 0 });
}

#[test]
#[should_panic(expected = "differs from the interpreter")]
fn a_wrong_inline_load_is_found() {
    run_displaced(le(0x79, 2, 1, 0, 0), 2);
}

#[test]
#[should_panic(expected = "differs from the interpreter")]
fn a_missing_inline_store_is_found() {
    run_displaced(le(0x7a, 1, 0, 0, 7), 1);
}

#[test]
fn helpers_run_once() {
    // Two calls with a store after each.
    let program = [
        le(0x85, 0, 0, 0, 1),
        le(0x7b, 6, 0, 0, 0),
        le(0x85, 0, 0, 0, 1),
        le(0x7b, 6, 0, 8, 0),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat();
    let mut memory = FlatMemory::new(0x1000);
    memory.load(0, &program);
    let mut cpu = EbpfCpu::rfc9669();
    cpu.regs.r[6] = DATA;
    let mut calls = 0;
    cpu.register_syscall(1, move |_, _| {
        calls += 1;
        Ok(calls)
    });
    let mut jit = EbpfJit::new(VERIFIED);
    assert_eq!(jit.run(&mut cpu, &mut memory), EbpfExit::Exit { r0: 2 });
    let stats = jit.stats();
    assert_eq!(stats.interpreted_instructions, 2, "{stats:?}");
    let mut stored = [0; 16];
    memory.read_bytes(DATA, &mut stored).unwrap();
    assert_eq!(u128::from_le_bytes(stored), 2 << 64 | 1);
}

#[test]
fn stores_across_a_frame_gap_are_undone() {
    // The store through R1 starts in the first V0 frame and ends in the
    // memory of the second one, which the store through R2 also reaches.
    let program = [
        le(0x7b, 1, 3, -4, 0),
        le(0x7b, 2, 4, 0, 0),
        le(0x79, 0, 1, -4, 0),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat();
    let config = EbpfConfig::solana(SbpfVersion::V0);
    let first = MM_STACK_START + config.stack_frame_size;
    let second = first + config.stack_frame_size;
    let run = |options| {
        let mut memory = SbpfMemoryMapping::new_solana_with_config(
            &config,
            &program,
            MM_BYTECODE_START,
            &[],
            0x4000,
            0,
            &[],
        )
        .unwrap();
        let mut cpu = EbpfCpu::new(config.clone());
        cpu.regs.pc = MM_BYTECODE_START;
        cpu.regs.r[1..5].copy_from_slice(&[first, second, u64::MAX, 0x1122_3344_5566_7788]);
        let mut jit = EbpfJit::new(options);
        let exit = jit.run(&mut cpu, &mut memory);
        assert_eq!(jit.stats().interpreted_instructions, 0);
        (
            exit,
            memory.region_slice(MM_STACK_START).unwrap()[0xff0..0x1010].to_vec(),
        )
    };
    let r0 = 0x5566_7788_ffff_ffff;
    let (exit, stack) = run(EAGER);
    assert_eq!(exit, EbpfExit::Exit { r0 });
    assert_eq!(run(VERIFIED), (exit, stack));
}
