//! Lifted SIMD&FP register pairs, interpreted before and after optimization,
//! compared with direct AArch64 execution.

use super::*;
use crate::isa::arm::aarch64::{AArch64Config, AArch64Cpu};
use crate::smir::lift::aarch64::Aarch64Lifter;
use crate::smir::lift::{LiftContext, SmirLifter};
use crate::smir::optimize::{OptLevel, optimize_function};
use rax_model_arm::common::cpu::ArmCpu;
use rax_model_arm::common::memory::FlatMemory as ArmFlatMemory;

const ENTRY: u64 = 0x100;
const MEMORY_BYTES: usize = 0x1000;

/// Encodings from `llvm-mc -triple=aarch64`.
const PAIRS: &[(u32, &str)] = &[
    (0x2d41_0821, "ldp s1, s2, [x1, #8]"),
    (0x2cff_1023, "ldp s3, s4, [x1], #-8"),
    (0x2dc1_9845, "ldp s5, s6, [x2, #12]!"),
    (0x2c7e_2067, "ldnp s7, s8, [x3, #-16]"),
    (0x6d41_8821, "ldp d1, d2, [x1, #24]"),
    (0x6cc3_1023, "ldp d3, d4, [x1], #48"),
    (0x6dff_1845, "ldp d5, d6, [x2, #-16]!"),
    (0x6c42_2067, "ldnp d7, d8, [x3, #32]"),
    (0xad41_0821, "ldp q1, q2, [x1, #32]"),
    (0xacc2_1023, "ldp q3, q4, [x1], #64"),
    (0xadff_1845, "ldp q5, q6, [x2, #-32]!"),
    (0xac41_a067, "ldnp q7, q8, [x3, #48]"),
    (0x2d01_0881, "stp s1, s2, [x4, #8]"),
    (0x2c81_0c83, "stp s3, s3, [x4], #8"),
    (0x2dbf_18a5, "stp s5, s6, [x5, #-8]!"),
    (0x2c02_20c7, "stnp s7, s8, [x6, #16]"),
    (0x6d02_0881, "stp d1, d2, [x4, #32]"),
    (0x6c81_0c83, "stp d3, d3, [x4], #16"),
    (0x6d83_18a5, "stp d5, d6, [x5, #48]!"),
    (0x6c04_20c7, "stnp d7, d8, [x6, #64]"),
    (0xad02_0881, "stp q1, q2, [x4, #64]"),
    (0xac83_0c83, "stp q3, q3, [x4], #96"),
    (0xadbf_18a5, "stp q5, q6, [x5, #-32]!"),
    (0xac04_20c7, "stnp q7, q8, [x6, #128]"),
    (0xad40_fffe, "ldp q30, q31, [sp, #16]"),
    (0xadbf_7ffe, "stp q30, q31, [sp, #-32]!"),
];

fn vreg(register: ArmReg) -> VReg {
    VReg::Arch(ArchReg::Arm(register))
}

fn memory_pattern() -> Vec<u8> {
    (0..MEMORY_BYTES)
        .map(|address| (address.wrapping_mul(0x9e37_79b9) >> 11) as u8)
        .collect()
}

fn vector_pattern(index: u8) -> [u64; 2] {
    let low = 0xf0e1_d2c3_b4a5_9687_u64.rotate_left(index.into());
    [low, !low]
}

/// The lifted pair followed by a halt.
fn lift_pair(word: u32) -> SmirFunction {
    let mut context = LiftContext::new(SourceArch::Aarch64);
    let lifted = Aarch64Lifter::new()
        .lift_insn(ENTRY, &word.to_le_bytes(), &mut context)
        .unwrap();
    let mut builder = FunctionBuilder::new(FunctionId(0), ENTRY);
    builder.set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let mut function = builder.finish();
    function.blocks[0].ops = lifted.ops;
    function
}

fn interpreter_context(base: u64) -> SmirContext {
    let mut context = SmirContext::new_aarch64();
    for index in 1..=6 {
        context.write_vreg(vreg(ArmReg::X(index)), base);
    }
    context.write_vreg(vreg(ArmReg::Sp), base & !15);
    let ArchRegState::Aarch64(state) = &mut context.arch_regs else {
        unreachable!("AArch64 context");
    };
    for index in 0..32 {
        state.v[usize::from(index)] = vector_pattern(index);
    }
    context
}

fn direct_cpu(word: u32, base: u64) -> AArch64Cpu {
    let mut cpu = AArch64Cpu::new(
        AArch64Config::default(),
        Box::new(ArmFlatMemory::new(0, MEMORY_BYTES)),
    );
    let mut memory = memory_pattern();
    memory[ENTRY as usize..][..4].copy_from_slice(&word.to_le_bytes());
    cpu.write_memory(0, &memory).unwrap();
    for index in 1..=6 {
        cpu.set_x(index, base);
    }
    cpu.set_current_sp(base & !15);
    for index in 0..32 {
        let [low, high] = vector_pattern(index);
        cpu.set_simd(index, u128::from(low) | (u128::from(high) << 64));
    }
    cpu.set_pc(ENTRY);
    cpu
}

#[test]
fn lifted_pairs_match_direct_execution_at_every_optimization_level() {
    for &(word, name) in PAIRS {
        for base in [0x800, 0x801, 0x804, 0x80f] {
            let mut direct = direct_cpu(word, base);
            direct.step_system().unwrap();
            for level in [OptLevel::O0, OptLevel::O2] {
                let mut function = lift_pair(word);
                optimize_function(&mut function, level);
                let mut context = interpreter_context(base);
                let mut memory = FlatMemory::new(MEMORY_BYTES);
                let mut image = memory_pattern();
                image[ENTRY as usize..][..4].copy_from_slice(&word.to_le_bytes());
                memory.load(0, &image);
                let result = SmirInterpreter::new().execute_block(
                    &mut context,
                    &mut memory,
                    &function.blocks[0],
                );

                let case = format!("{name}, base {base:#x}, {level:?}");
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{case}: {result:?}"
                );
                for index in 1..=6 {
                    assert_eq!(
                        context.read_vreg(vreg(ArmReg::X(index))),
                        direct.get_x(index),
                        "{case}: X{index}"
                    );
                }
                assert_eq!(
                    context.read_vreg(vreg(ArmReg::Sp)),
                    direct.get_sp(),
                    "{case}: SP"
                );
                let ArchRegState::Aarch64(state) = &context.arch_regs else {
                    unreachable!("AArch64 context");
                };
                for index in 0..32 {
                    let [low, high] = state.v[usize::from(index)];
                    assert_eq!(
                        u128::from(low) | (u128::from(high) << 64),
                        direct.get_simd(index),
                        "{case}: V{index}"
                    );
                }
                let mut actual = vec![0; MEMORY_BYTES];
                memory.read(0, &mut actual).unwrap();
                assert!(
                    actual == direct.read_memory(0, MEMORY_BYTES).unwrap(),
                    "{case}: memory"
                );
            }
        }
    }
}

#[test]
fn a_fault_in_the_second_half_changes_no_register_or_memory() {
    for &(word, name, element) in &[
        (0x2cc1_0420_u32, "ldp s0, s1, [x1], #8", 4),
        (0x6cc1_0420, "ldp d0, d1, [x1], #16", 8),
        (0xacc1_0420, "ldp q0, q1, [x1], #32", 16),
        (0x2c81_0460, "stp s0, s1, [x3], #8", 4),
        (0x6c81_0460, "stp d0, d1, [x3], #16", 8),
        (0xac81_0460, "stp q0, q1, [x3], #32", 16),
    ] {
        // The first register's bytes are the last ones in memory.
        let base = MEMORY_BYTES as u64 - element;
        for level in [OptLevel::O0, OptLevel::O2] {
            let mut function = lift_pair(word);
            optimize_function(&mut function, level);
            let mut context = interpreter_context(base);
            let mut memory = FlatMemory::new(MEMORY_BYTES);
            memory.load(0, &memory_pattern());
            let result = SmirInterpreter::new().execute_block(
                &mut context,
                &mut memory,
                &function.blocks[0],
            );

            let case = format!("{name}, {level:?}");
            assert!(
                !matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{case}: the pair must fault"
            );
            for index in [1, 3] {
                let value = context.read_vreg(vreg(ArmReg::X(index)));
                assert_eq!(value, base, "{case}: X{index} writeback");
            }
            let ArchRegState::Aarch64(state) = &context.arch_regs else {
                unreachable!("AArch64 context");
            };
            for index in 0..32 {
                assert_eq!(
                    state.v[usize::from(index)],
                    vector_pattern(index),
                    "{case}: V{index}"
                );
            }
            let mut actual = vec![0; MEMORY_BYTES];
            memory.read(0, &mut actual).unwrap();
            assert!(actual == memory_pattern(), "{case}: memory");
        }
    }
}

#[test]
fn a_pair_width_without_an_encoding_is_reported_as_unsupported() {
    for width in [MemWidth::B1, MemWidth::B2, MemWidth::B32] {
        let pair = [vreg(ArmReg::V(0)), vreg(ArmReg::V(1))];
        for kind in [
            OpKind::LoadPair {
                dst1: pair[0],
                dst2: pair[1],
                addr: Address::Direct(vreg(ArmReg::X(1))),
                width,
            },
            OpKind::StorePair {
                src1: pair[0],
                src2: pair[1],
                addr: Address::Direct(vreg(ArmReg::X(1))),
                width,
            },
        ] {
            let mut builder = FunctionBuilder::new(FunctionId(0), ENTRY);
            builder.push_op(ENTRY, kind);
            builder.set_terminator(Terminator::Trap {
                kind: TrapKind::Halt,
            });
            let function = builder.finish();
            let mut context = interpreter_context(0x800);
            let result = SmirInterpreter::new().execute_block(
                &mut context,
                &mut FlatMemory::new(MEMORY_BYTES),
                &function.blocks[0],
            );
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Unsupported { .. })),
                "{width:?}: {result:?}"
            );
        }
    }
}
