//! Code for x86-64 extensions that the host of the tests may lack.
//!
//! The direct x86-64 CPU executes what the lowerer emits for AArch64
//! instructions, and the direct AArch64 CPU gives the expected registers. This
//! also runs on hosts of other architectures.

#[path = "../../../../support/x86_64/common/mod.rs"]
#[allow(dead_code)]
mod common;

use self::common::{Bytes, CODE_ADDR, DATA_ADDR, GuestAddress, run_until_hlt, setup_vm};
use crate::isa::arm::aarch64::{AArch64Config, AArch64Cpu};
use crate::smir::ir::ops::{ArmHostOp, OpKind, SmirOp};
use crate::smir::ir::types::{FunctionId, OpId, SourceArch};
use crate::smir::ir::{FunctionBuilder, Terminator};
use crate::smir::lift::aarch64::Aarch64Lifter;
use crate::smir::lift::{ControlFlow, LiftContext, SmirLifter};
use crate::smir::lower::cross::aarch64_guest_to_x86_64_host::{
    Aarch64X86_64Lowerer, HostFeatures, lowers_encoded_instruction,
};
use crate::smir::lower::{Aarch64GuestRegs, SmirLowerer};
use crate::vm::vcpu::Registers;
use rax_model_arm::common::{
    cpu::ArmCpu,
    features::ArmFeatures,
    memory::{ArmMemory, FlatMemory},
};

const GUEST_PC: u64 = 0x1000;
/// Offset of the lowered function from the start of the code.
const FUNCTION: usize = 16;

type Vectors = [u128; 32];

/// The registers after the direct AArch64 CPU executes `word`.
fn execute_directly(word: u32, vectors: &Vectors) -> Vectors {
    let mut memory = FlatMemory::new(0, 0x2000);
    memory.write_u32(GUEST_PC, word).unwrap();
    let crypto = ArmFeatures::CRYPTO_AES
        | ArmFeatures::CRYPTO_SHA1
        | ArmFeatures::CRYPTO_SHA256
        | ArmFeatures::CRYPTO_SHA512;
    let config = AArch64Config {
        features: ArmFeatures::armv8_2_base() | crypto | ArmFeatures::DOTPROD,
        gic_config: None,
        ..Default::default()
    };
    let mut cpu = AArch64Cpu::new(config, Box::new(memory));
    for (index, value) in vectors.iter().enumerate() {
        cpu.set_simd(index as u8, *value);
    }
    cpu.set_pc(GUEST_PC);
    cpu.step().unwrap();
    assert_eq!(cpu.get_pc(), GUEST_PC + 4, "{word:#010x}");
    std::array::from_fn(|index| cpu.get_simd(index as u8))
}

/// The operations of `word` in a region: its SMIR and its encoding, as far as
/// it has them.
fn operations(word: u32) -> Vec<Vec<SmirOp>> {
    let mut context = LiftContext::new(SourceArch::Aarch64);
    // Without SMIR, the instruction lifts to a trap that no operation shows.
    let lifted = Aarch64Lifter::strict()
        .lift_insn(GUEST_PC, &word.to_le_bytes(), &mut context)
        .ok()
        .filter(|lifted| {
            matches!(
                lifted.control_flow,
                ControlFlow::NextInsn | ControlFlow::Fallthrough
            )
        })
        .map(|lifted| lifted.ops);
    let encoded = ArmHostOp::decode(word)
        .filter(lowers_encoded_instruction)
        .map(|operation| vec![SmirOp::new(OpId(0), GUEST_PC, OpKind::ArmHost(operation))]);
    lifted.into_iter().chain(encoded).collect()
}

/// A program that calls the code for `operations` and stops. `None` if the code
/// needs the runtime.
fn lower(operations: Vec<SmirOp>, host: HostFeatures) -> Option<Vec<u8>> {
    let mut builder = FunctionBuilder::new(FunctionId(0), GUEST_PC);
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut function = builder.finish();
    function.blocks[0].ops = operations;
    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_host_features(host);
    let lowered = lowerer.lower_function(&function).ok()?;
    if lowerer.hot_helper_calls() != 0 {
        return None;
    }

    let mut code = vec![0xE8]; // CALL rel32
    let distance = (FUNCTION + lowered.entry_offset - 5) as i32;
    code.extend(distance.to_le_bytes());
    code.push(0xF4); // HLT
    code.resize(FUNCTION, 0xCC);
    code.extend(lowerer.finalize().unwrap());
    assert!(CODE_ADDR + code.len() as u64 <= DATA_ADDR);
    Some(code)
}

/// The registers after the direct x86-64 CPU executes `code`.
fn execute_lowered(code: &[u8], vectors: &Vectors) -> Vectors {
    let registers = Registers {
        rdi: DATA_ADDR,
        ..Default::default()
    };
    let (mut vcpu, memory) = setup_vm(code, Some(registers));
    let state = DATA_ADDR + Aarch64GuestRegs::V_OFFSET as u64;
    let address = |index: usize| GuestAddress(state + 16 * index as u64);
    for (index, value) in vectors.iter().enumerate() {
        memory
            .write_slice(&value.to_le_bytes(), address(index))
            .unwrap();
    }
    run_until_hlt(&mut vcpu).unwrap();
    std::array::from_fn(|index| {
        let mut bytes = [0; 16];
        memory.read_slice(&mut bytes, address(index)).unwrap();
        u128::from_le_bytes(bytes)
    })
}

/// Compare all code for `word` on `hosts` with direct execution. Each host has
/// to have some. Returns the expected registers.
fn check(word: u32, vectors: &Vectors, hosts: &[HostFeatures]) -> Vectors {
    let expected = execute_directly(word, vectors);
    let operations = operations(word);
    for &host in hosts {
        let programs = operations
            .iter()
            .filter_map(|operations| lower(operations.clone(), host));
        let mut count = 0;
        for code in programs {
            let actual = execute_lowered(&code, vectors);
            assert_eq!(actual, expected, "{word:#010x} {host:?} {vectors:x?}");
            count += 1;
        }
        assert_ne!(count, 0, "{word:#010x} needs the runtime on {host:?}");
    }
    expected
}

/// xorshift64
struct Random(u64);

impl Random {
    fn new() -> Self {
        Self(0x6a09_e667_f3bc_c908)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn vector(&mut self) -> u128 {
        u128::from(self.next()) << 64 | u128::from(self.next())
    }
}

/// `opcode` with each of several ways to share registers. The low fields of
/// `opcode` are zero.
fn with_registers(opcode: u32, has_third: bool) -> impl Iterator<Item = u32> {
    [[0, 1, 2], [3, 3, 3], [4, 4, 5], [6, 7, 6], [8, 9, 9]]
        .into_iter()
        .map(move |[rd, rn, rm]| opcode | u32::from(has_third) * rm << 16 | rn << 5 | rd)
}

/// Hosts without AVX2, which get other code for vector operations.
fn older_hosts() -> [HostFeatures; 2] {
    let baseline = HostFeatures::baseline();
    [
        baseline,
        HostFeatures {
            sse42: true,
            ..baseline
        },
    ]
}

#[test]
fn integer_vectors_need_no_extension_of_the_host() {
    // LLVM MC encodings with V0 to V2 or V3, of which the test replaces the
    // numbers. None of these can saturate.
    let two_operands = [
        0x4e20_b800, // ABS .16B
        0x4e60_b800, // ABS .8H
        0x4ea0_b800, // ABS .4S
        0x4ee0_b800, // ABS .2D
        0x0f0b_a400, // SSHLL .8H, .8B, #3
        0x6f10_a400, // USHLL2 .4S, .8H, #0
        0x4f27_a400, // SSHLL2 .2D, .4S, #7
        0x2f20_a400, // USHLL .2D, .2S, #0
        0x6ee0_8800, // CMGE .2D, #0
        0x4e20_5800, // CNT .16B
        0x6ea0_4800, // CLZ .4S
        0x4e60_4800, // CLS .8H
        0x6e60_5800, // RBIT .16B
        0x4e20_1800, // REV16 .16B
        0x4e60_0800, // REV64 .8H
        0x4e31_b800, // ADDV B, .16B
        0x6e30_3800, // UADDLV H, .16B
        0x4e31_a800, // SMINV B, .16B
        0x6eb0_a800, // UMAXV S, .4S
        0x4e20_2800, // SADDLP .8H, .16B
        0x6ea0_6800, // UADALP .2D, .4S
        0x6e0b_4c00, // MOV .B[5], .B[9]
        0x6e14_2400, // MOV .S[2], .S[1]
        0x4e07_0400, // DUP .16B, .B[3]
        0x5e14_0400, // DUP S, .S[2]
    ];
    let three_operands = [
        0x4e20_6c00, // SMIN .16B
        0x4e20_6400, // SMAX .16B
        0x6e60_6c00, // UMIN .8H
        0x6e60_6400, // UMAX .8H
        0x4ea0_6c00, // SMIN .4S
        0x4ea0_6400, // SMAX .4S
        0x6ea0_6c00, // UMIN .4S
        0x2ea0_6400, // UMAX .2S
        0x4ea0_9c00, // MUL .4S
        0x4ea0_9400, // MLA .4S
        0x6ee0_8c00, // CMEQ .2D
        0x4ee0_3400, // CMGT .2D
        0x6ee0_3400, // CMHI .2D
        0x6e60_3400, // CMHI .8H
        0x4e00_0000, // TBL .16B, one register
        0x4e00_2000, // TBL .16B, two registers
        0x0e00_1000, // TBX .8B, one register
        0x6e00_2800, // EXT .16B, #5
        0x0ea0_c000, // SMULL .2D, .2S
        0x4ea0_8000, // SMLAL2 .2D, .4S
        0x2e60_c000, // UMULL .4S, .4H
        0x4e80_9400, // SDOT .4S, .16B
        0x6e80_9400, // UDOT .4S, .16B
        0x4e20_4400, // SSHL .16B
        0x6e60_4400, // USHL .8H
        0x4ea0_4400, // SSHL .4S
        0x6ee0_4400, // USHL .2D
        0x4ee0_5400, // SRSHL .2D
        0x2e60_5400, // URSHL .4H
        0x4e60_7c00, // SABA .8H
        0x4e20_7400, // SABD .16B
        0x2ea0_5000, // UABAL .2D, .2S
        0x4e20_a400, // SMAXP .16B
        0x6ea0_ac00, // UMINP .4S
        0x4fa0_8800, // MUL .4S, .S[3]
        0x0fa0_a000, // SMULL .2D, .2S, .S[1]
    ];
    let mut random = Random::new();
    let words = two_operands
        .into_iter()
        .flat_map(|opcode| with_registers(opcode, false))
        .chain(
            three_operands
                .into_iter()
                .flat_map(|opcode| with_registers(opcode, true)),
        );
    for word in words {
        for round in 0..3 {
            // Small numbers in some bytes are counts and indices, and equal
            // elements are ties.
            let mask = [u128::MAX, 0x8f1f_3f0f_ff8f_1f3f_0f8f_1f3f_9f0f_8f1f, 0x81][round];
            let vectors: Vectors = std::array::from_fn(|_| random.vector() & mask);
            check(word, &vectors, &older_hosts());
        }
    }
}

#[test]
fn rounding_needs_no_extension_of_the_host() {
    // LLVM MC encodings. The destination of all of them is a vector register.
    let mut random = Random::new();
    for (opcode, number) in [
        (0x4e21_8800, single_numbers as fn(&mut Random) -> u128), // FRINTN .4S
        (0x0ea1_8800, single_numbers),                            // FRINTP .2S
        (0x1e25_c000, single_numbers),                            // FRINTZ S
        (0x6e21_8800, single_numbers),                            // FRINTA .4S
        (0x4e21_a800, single_numbers),                            // FCVTNS .4S
        (0x4e61_9800, double_numbers),                            // FRINTM .2D
        (0x1e67_4000, double_numbers),                            // FRINTX D
        (0x6ee1_9800, double_numbers),                            // FRINTI .2D
        (0x4e61_c800, double_numbers),                            // FCVTAS .2D
        (0x4ee1_a800, double_numbers),                            // FCVTPS .2D
    ] {
        for word in with_registers(opcode, false) {
            for _ in 0..8 {
                let vectors: Vectors = std::array::from_fn(|_| number(&mut random));
                check(word, &vectors, &older_hosts());
            }
        }
    }
}

/// Numbers in the range of `i32`, of which some are halfway between integers.
fn single_numbers(random: &mut Random) -> u128 {
    (0..4).fold(0, |vector, _| {
        let bits = random.next() as u32;
        let exponent = 0x7d + (bits >> 23 & 0xff) % 32;
        let fraction = if bits & 1 != 0 { 0x7f_ffff } else { 0x60_0000 };
        let number = bits & 1 << 31 | exponent << 23 | bits & fraction;
        vector << 32 | u128::from(number)
    })
}

/// Numbers in the range of `i64`, of which some are halfway between integers.
fn double_numbers(random: &mut Random) -> u128 {
    (0..2).fold(0, |vector, _| {
        let bits = random.next();
        let exponent = 0x3fd + (bits >> 52 & 0x7ff) % 64;
        let fraction = if bits & 1 != 0 {
            (1 << 52) - 1
        } else {
            3 << 50
        };
        let number = bits & 1 << 63 | exponent << 52 | bits & fraction;
        vector << 64 | u128::from(number)
    })
}

#[test]
fn hash_extensions_compute_the_rounds_and_schedules() {
    let host = HostFeatures {
        sse42: true,
        sha: true,
        ..HostFeatures::baseline()
    };
    let mut random = Random::new();
    for (opcode, needs_extension) in [
        (0x5e00_0000, true),  // SHA1C
        (0x5e00_1000, true),  // SHA1P
        (0x5e00_2000, true),  // SHA1M
        (0x5e00_3000, false), // SHA1SU0
        (0x5e00_4000, true),  // SHA256H
        (0x5e00_5000, true),  // SHA256H2
        (0x5e00_6000, false), // SHA256SU1
        (0x5e28_0800, false), // SHA1H
        (0x5e28_1800, false), // SHA1SU1
        (0x5e28_2800, false), // SHA256SU0
    ] {
        let has_third = opcode & 0x0020_0000 == 0;
        let mut hosts = vec![host];
        if !needs_extension {
            hosts.extend(older_hosts());
        }
        for word in with_registers(opcode, has_third) {
            let rd = word as usize & 31;
            for _ in 0..8 {
                let vectors: Vectors = std::array::from_fn(|_| random.vector());
                let expected = check(word, &vectors, &hosts);
                assert_ne!(expected[rd], vectors[rd], "{word:#010x}");
            }
        }
    }
}

#[test]
fn the_rounds_of_sha512_need_no_extension_of_the_host() {
    let mut random = Random::new();
    for opcode in [
        0xce60_8000, // SHA512H
        0xce60_8400, // SHA512H2
    ] {
        for word in with_registers(opcode, true) {
            for _ in 0..8 {
                let vectors: Vectors = std::array::from_fn(|_| random.vector());
                check(word, &vectors, &older_hosts());
            }
        }
    }
}
