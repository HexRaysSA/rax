//! Native execution against the interpreter.

mod addresses;
mod behavior;
mod census;
mod lengths;
mod objects;
mod operands;
mod overhead;
mod random;
mod recent;
mod regions;
mod speed;
mod verification;

use rax_model_ebpf::decode::{EbpfDialect, SbpfVersion};
use rax_model_ebpf::{EbpfConfig, EbpfMemFault, EbpfTrap};
use rax_smir::ir::memory::FlatMemory;
use rax_state::Endian;
use rax_state::ebpf::MM_STACK_START;

use super::{EbpfJit, EbpfJitOptions, EbpfJitStats};
use crate::cpu::{EbpfCpu, EbpfExit};
use crate::memory::{EbpfMemory, MemoryView, SharedRam};

/// Compile on first use, so that every program reaches native code.
const EAGER: EbpfJitOptions = EbpfJitOptions {
    enabled: true,
    verify: false,
    warm_up: 0,
};

/// One instruction slot in the byte order of `endian`.
fn slot(endian: Endian, opcode: u8, dst: u8, src: u8, offset: i16, imm: i32) -> [u8; 8] {
    let mut bytes = [0; 8];
    bytes[0] = opcode;
    match endian {
        Endian::Little => {
            bytes[1] = src << 4 | dst;
            bytes[2..4].copy_from_slice(&offset.to_le_bytes());
            bytes[4..].copy_from_slice(&imm.to_le_bytes());
        }
        Endian::Big => {
            bytes[1] = dst << 4 | src;
            bytes[2..4].copy_from_slice(&offset.to_be_bytes());
            bytes[4..].copy_from_slice(&imm.to_be_bytes());
        }
    }
    bytes
}

/// One little-endian instruction slot.
fn le(opcode: u8, dst: u8, src: u8, offset: i16, imm: i32) -> [u8; 8] {
    slot(Endian::Little, opcode, dst, src, offset, imm)
}

/// The store observers of `memory`, if it is shared RAM.
fn observers(memory: &mut dyn EbpfMemory) -> Option<SharedRam> {
    let mut view = MemoryView::default();
    memory.native_view(&mut view);
    view.shared
}

/// Everything a host can observe after a run.
type Observation = (EbpfExit, [u64; 11], u64, u64, usize);

fn observe(exit: EbpfExit, cpu: &EbpfCpu) -> Observation {
    let regs = &cpu.regs;
    (exit, regs.r, regs.pc, cpu.insn_count, cpu.call_frames.len())
}

#[test]
fn a_loop_runs_natively() {
    let program = [
        le(0xb7, 0, 0, 0, 0),
        le(0xb7, 1, 0, 0, 100),
        le(0x0f, 0, 1, 0, 0),
        le(0x17, 1, 0, 0, 1),
        le(0x55, 1, 0, -3, 0),
        le(0x95, 0, 0, 0, 0),
    ]
    .concat();
    let mut memory = FlatMemory::new(0x1000);
    memory.load(0, &program);
    let mut cpu = EbpfCpu::rfc9669();
    let mut jit = EbpfJit::new(EAGER);
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 5050 });
    assert_eq!((cpu.regs.pc, cpu.insn_count), (48, 303));
    let stats = *jit.stats();
    assert_eq!(stats.interpreted_instructions, 0, "{stats:?}");
    assert_eq!((stats.native_instructions, stats.compilations), (303, 1));
}
