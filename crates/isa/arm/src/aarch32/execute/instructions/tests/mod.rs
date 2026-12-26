//! AArch32 and Thumb instruction fixtures.

mod access_controls;
mod exception_return;
mod integer_and_system;
mod memory_and_branches;
mod thumb;
mod vector;

use super::*;
use crate::aarch32::cpu::{FlatMemory, MemoryError, Psr};
use rax_model_arm::ExecutionState;
use rax_model_arm::common::vfp::Fpscr;
use rax_model_arm::decoder::Condition;

fn make_cpu() -> Armv7Cpu {
    Armv7Cpu::new()
}

fn make_mem() -> FlatMemory {
    FlatMemory::new(0x10000, 0)
}

fn make_insn(mnemonic: Mnemonic, raw: u32, sets_flags: bool) -> DecodedInsn {
    let mut insn = DecodedInsn::new(mnemonic, ExecutionState::Arm, raw, 4);
    if sets_flags {
        insn = insn.with_flags();
    }
    insn
}

fn a32_bitfield_raw(rd: u32, rn: u32, lsb: u32, top: u32) -> u32 {
    (rd << 12) | (lsb << 7) | (top << 16) | rn
}

fn cp15_transfer_raw(rt: u32, crn: u32, opc1: u32, crm: u32, opc2: u32) -> u32 {
    (opc1 << 21) | (crn << 16) | (rt << 12) | (15 << 8) | (opc2 << 5) | crm
}

fn rfe_raw(rn: u32, p: bool, u: bool, w: bool) -> u32 {
    ((p as u32) << 24) | ((u as u32) << 23) | ((w as u32) << 21) | (rn << 16)
}

fn srs_raw(mode: ProcessorMode, p: bool, u: bool, w: bool) -> u32 {
    ((p as u32) << 24) | ((u as u32) << 23) | ((w as u32) << 21) | mode as u32
}

fn legacy_fp_instruction(raw: u32, thumb: bool) -> DecodedInsn {
    use rax_model_arm::decoder::{Aarch32Decoder, ThumbDecoder};

    if thumb {
        ThumbDecoder::decode_32bit(raw).unwrap()
    } else {
        Aarch32Decoder::decode(raw).unwrap()
    }
}

fn thumb_cpu(pc: u32) -> Armv7Cpu {
    let mut cpu = make_cpu();
    cpu.regs[15] = pc;
    cpu.cpsr.t = true;
    cpu
}

fn t32(raw: u32) -> DecodedInsn {
    rax_model_arm::decoder::ThumbDecoder::decode_32bit(raw).unwrap()
}

fn a32(raw: u32) -> DecodedInsn {
    rax_model_arm::decoder::Aarch32Decoder::decode(raw).unwrap()
}

#[track_caller]
fn completes(result: ExecResult) {
    assert!(matches!(result, ExecResult::Continue), "{result:?}");
}
