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
use crate::smir::ir::ops::{ArmHostOp, OpKind};
use crate::smir::ir::types::FunctionId;
use crate::smir::ir::{FunctionBuilder, Terminator};
use crate::smir::lower::SmirLowerer;
use crate::smir::lower::cross::aarch64_guest_to_x86_64_host::{Aarch64X86_64Lowerer, HostFeatures};
use crate::smir::lower::runtime::Aarch64GuestRegs;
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
    let crypto = ArmFeatures::CRYPTO_AES | ArmFeatures::CRYPTO_SHA1 | ArmFeatures::CRYPTO_SHA256;
    let config = AArch64Config {
        features: ArmFeatures::armv8_2_base() | crypto,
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

/// The registers after the direct x86-64 CPU calls the code for `word`.
fn execute_lowered(word: u32, vectors: &Vectors, host: HostFeatures) -> Vectors {
    let mut builder = FunctionBuilder::new(FunctionId(0), GUEST_PC);
    let operation = ArmHostOp::decode(word).unwrap();
    builder.push_op(GUEST_PC, OpKind::ArmHost(operation));
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_host_features(host);
    let lowered = lowerer.lower_function(&builder.finish()).unwrap();
    assert_eq!(lowerer.hot_helper_calls(), 0, "{word:#010x}");

    let mut code = vec![0xE8]; // CALL rel32
    let distance = (FUNCTION + lowered.entry_offset - 5) as i32;
    code.extend(distance.to_le_bytes());
    code.push(0xF4); // HLT
    code.resize(FUNCTION, 0xCC);
    code.extend(lowerer.finalize().unwrap());
    assert!(CODE_ADDR + code.len() as u64 <= DATA_ADDR);

    let registers = Registers {
        rdi: DATA_ADDR,
        ..Default::default()
    };
    let (mut vcpu, memory) = setup_vm(&code, Some(registers));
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

#[test]
fn hash_extensions_compute_the_rounds_and_schedules() {
    let host = HostFeatures {
        sse42: true,
        sha: true,
        ..HostFeatures::baseline()
    };
    let mut state = 0x6a09_e667_f3bc_c908_u64;
    let mut random = || {
        // xorshift64
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for opcode in [
        0x5e00_0000, // SHA1C
        0x5e00_1000, // SHA1P
        0x5e00_2000, // SHA1M
        0x5e00_3000, // SHA1SU0
        0x5e00_4000, // SHA256H
        0x5e00_5000, // SHA256H2
        0x5e00_6000, // SHA256SU1
        0x5e28_0800, // SHA1H
        0x5e28_1800, // SHA1SU1
        0x5e28_2800, // SHA256SU0
    ] {
        let has_third = opcode & 0x0020_0000 == 0;
        for [rd, rn, rm] in [[0, 1, 2], [3, 3, 3], [4, 4, 5], [6, 7, 6], [8, 9, 9]] {
            let third = if has_third { rm << 16 } else { 0 };
            let word = opcode | third | rn << 5 | rd;
            for _ in 0..8 {
                let vectors: Vectors =
                    std::array::from_fn(|_| u128::from(random()) << 64 | u128::from(random()));
                let expected = execute_directly(word, &vectors);
                assert_ne!(expected[rd as usize], vectors[rd as usize], "{word:#010x}");
                let actual = execute_lowered(word, &vectors, host);
                assert_eq!(actual, expected, "{word:#010x}");
            }
        }
    }
}
