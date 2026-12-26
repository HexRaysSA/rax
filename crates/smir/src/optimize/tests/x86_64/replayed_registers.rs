//! Agreement between the registers of an optimized x86 instruction and the
//! registers that its replayed source bytes use.

use crate::ir::flags::FlagSet;
use crate::ir::types::SourceArch;
use crate::ir::{X86InstructionBytes, X86NativeReplaySpan, x86_native_replay_spans};
use crate::lift::x86_64::X86_64Lifter;
use crate::lift::{LiftContext, SmirLifter};

use super::*;

const PRELUDE: u64 = 0x0F00;
const INSTRUCTION: u64 = 0x1000;
const EPILOGUE: u64 = 0x1100;
/// Trailing byte that serves as the immediate of the forms that have one.
const IMMEDIATE: u8 = 0x51;

/// Values that the general-purpose registers of the instruction hold.
#[derive(Clone, Copy, Debug)]
enum Values {
    Copies,
    Constants,
}

fn general(index: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::gpr(index)))
}

/// Writes of the eight low registers and a comparison. The same operations in
/// front of an instruction and behind it make every one of its results dead and
/// every input a known copy or constant.
fn surroundings(pc: u64, values: Values) -> Vec<SmirOp> {
    let mut kinds: Vec<OpKind> = (0..8)
        .filter(|&index| X86Reg::gpr(index) != X86Reg::Rsp)
        .map(|index| OpKind::Mov {
            dst: general(index),
            src: match values {
                Values::Copies => SrcOperand::Reg(general(8 + index)),
                Values::Constants => SrcOperand::Imm(0x1234_5670 + i64::from(index)),
            },
            width: OpWidth::W64,
        })
        .collect();
    kinds.push(OpKind::Cmp {
        src1: general(14),
        src2: SrcOperand::Reg(general(15)),
        width: OpWidth::W64,
    });
    let operations = kinds.into_iter().enumerate();
    operations
        .map(|(index, kind)| SmirOp::new(OpId(index as u16), pc, kind))
        .collect()
}

/// One lifted instruction between its surroundings.
fn function(bytes: &[u8], ops: &[SmirOp], values: Values) -> SmirFunction {
    let mut builder = FunctionBuilder::new(FunctionId(0), PRELUDE);
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut function = builder.finish();
    let block = &mut function.blocks[0];
    block.ops = surroundings(PRELUDE, values);
    block.ops.extend(ops.iter().cloned());
    block.ops.extend(surroundings(EPILOGUE, values));
    let key = (block.id, INSTRUCTION);
    let bytes = X86InstructionBytes::new(bytes).unwrap();
    function.x86_instruction_bytes.insert(key, bytes);
    function
}

/// The replay of the instruction with its operations.
fn replay(function: &SmirFunction) -> Option<(X86NativeReplaySpan, &[SmirOp])> {
    let block = &function.blocks[0];
    let spans = x86_native_replay_spans(block, &function.x86_instruction_bytes);
    let (start, span) = spans.into_iter().next()?;
    Some((span, &block.ops[start..span.end]))
}

/// Architectural registers whose value from before `ops` the operations use.
/// The rest of a register that they write in part counts as used.
fn inputs(ops: &[SmirOp]) -> Vec<VReg> {
    let mut inputs = Vec::new();
    let mut replaced = Vec::new();
    for op in ops {
        let sources = op.kind.source_vregs();
        let results = op.kind.dests();
        let defines = op_fully_defines(&op.kind);
        let partial = results.iter().filter(|_| !defines);
        for register in sources.iter().chain(partial) {
            let is_new = !replaced.contains(register) && !inputs.contains(register);
            if matches!(register, VReg::Arch(_)) && is_new {
                inputs.push(*register);
            }
        }
        if defines {
            replaced.extend(results);
        }
    }
    inputs
}

fn outputs(ops: &[SmirOp]) -> Vec<VReg> {
    let results = ops.iter().flat_map(|op| op.kind.dests());
    results
        .filter(|register| matches!(register, VReg::Arch(_)))
        .collect()
}

fn flags(ops: &[SmirOp]) -> FlagSet {
    ops.iter()
        .fold(FlagSet::EMPTY, |all, op| all.union(op.kind.flags_written()))
}

/// Every register-only encoding whose bytes the native code can replay, with
/// ModR/M operands in the low registers.
fn encodings() -> Vec<Vec<u8>> {
    let mut encodings = Vec::new();
    // ModR/M.reg = 2, ModR/M.rm = 3 and VEX.vvvv = 1.
    const MODRM: u8 = 0xD3;
    for opcode in 0..=u8::MAX {
        for prefix in [None, Some(0x66), Some(0xF2), Some(0xF3)] {
            for rex in [None, Some(0x48)] {
                for escape in [&[][..], &[0x0F], &[0x0F, 0x38], &[0x0F, 0x3A]] {
                    for modrm in (0xC0..=u8::MAX).filter(|modrm| matches!(modrm & 7, 3 | 7)) {
                        let mut bytes: Vec<u8> = prefix.into_iter().chain(rex).collect();
                        bytes.extend_from_slice(escape);
                        bytes.extend([opcode, modrm, IMMEDIATE]);
                        encodings.push(bytes);
                    }
                }
            }
        }
        for prefix in 0..4 {
            for wide in [0, 0x80] {
                for map in 1..=3 {
                    for length in [0, 4] {
                        let last = wide | (!1 & 0xF) << 3 | length | prefix;
                        encodings.push(vec![0xC4, 0xE0 | map, last, opcode, MODRM, IMMEDIATE]);
                    }
                }
                for map in [1, 2, 3, 5, 6] {
                    for (length, mask) in [(0, 0), (0x20, 0), (0x40, 0), (0, 1), (0x40, 1)] {
                        let second = wide | (!1 & 0xF) << 3 | 4 | prefix;
                        let third = length | 8 | mask;
                        encodings.push(vec![
                            0x62,
                            0xF0 | map,
                            second,
                            third,
                            opcode,
                            MODRM,
                            IMMEDIATE,
                        ]);
                    }
                }
            }
        }
    }
    encodings
}

/// A replayed instruction reads and writes the registers in its encoding. An
/// optimized instruction may be replayed only while its operations still name
/// them, or the pipeline removes a write that the bytes read, or keeps an older
/// value in a register that the bytes write.
#[test]
fn a_replayed_instruction_uses_the_registers_of_its_operations() {
    let mut lifter = X86_64Lifter::new();
    let mut replayed = 0;
    let (mut with_input, mut with_output, mut with_flags) = (0, 0, 0);
    let mut mismatches = Vec::new();
    for bytes in encodings() {
        let mut context = LiftContext::new(SourceArch::X86_64);
        let Ok(lifted) = lifter.lift_insn(INSTRUCTION, &bytes, &mut context) else {
            continue;
        };
        let bytes = &bytes[..lifted.bytes_consumed];
        for values in [Values::Copies, Values::Constants] {
            let mut function = function(bytes, &lifted.ops, values);
            if replay(&function).is_none() {
                continue;
            }
            optimize_function(&mut function, OptLevel::O2);
            let Some((_, ops)) = replay(&function) else {
                continue;
            };
            replayed += 1;
            let (used, written) = (inputs(ops), outputs(ops));
            let is_general = |register: &VReg| (0..8).any(|index| general(index) == *register);
            with_input += usize::from(used.iter().any(is_general));
            with_output += usize::from(written.iter().any(is_general));
            with_flags += usize::from(!flags(ops).is_empty());
            let lost_input = inputs(&lifted.ops)
                .into_iter()
                .find(|register| is_general(register) && !used.contains(register));
            let lost_output = outputs(&lifted.ops)
                .into_iter()
                .find(|register| is_general(register) && !written.contains(register));
            let lost_flags = flags(&lifted.ops).difference(flags(ops));
            if lost_input.is_some() || lost_output.is_some() || !lost_flags.is_empty() {
                mismatches.push(format!(
                    "{bytes:02X?} {values:?}: input {lost_input:?}, output {lost_output:?}, \
                     flags {lost_flags:?}"
                ));
            }
        }
    }
    let counts = [replayed, with_input, with_output, with_flags];
    assert!(
        counts.iter().all(|&count| count > 100),
        "replays, with an input, an output, flags: {counts:?}"
    );
    assert!(
        mismatches.is_empty(),
        "{} of {replayed}:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}
