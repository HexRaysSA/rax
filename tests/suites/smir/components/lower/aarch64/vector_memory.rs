//! Emitted host instructions and rejections for checked register-pair and
//! vector memory access. `rax-isa-arm` runs the same forms end to end.

use super::*;
use crate::smir::ir::types::FunctionId;
use crate::smir::lower::LowerError;

/// Base-register field of a load or store. The probe picks the host register.
const RN: u32 = 0x1f << 5;

fn load_pair(first: VReg, second: VReg, width: MemWidth) -> OpKind {
    OpKind::LoadPair {
        dst1: first,
        dst2: second,
        addr: Address::Direct(x(1)),
        width,
    }
}

fn store_pair(first: VReg, second: VReg, width: MemWidth) -> OpKind {
    OpKind::StorePair {
        src1: first,
        src2: second,
        addr: Address::Direct(x(1)),
        width,
    }
}

fn lower(kind: OpKind, fast_tlb: bool, pair_helpers: bool) -> Result<Vec<u32>, LowerError> {
    lower_all(&[kind], fast_tlb, pair_helpers)
}

fn lower_all(kinds: &[OpKind], fast_tlb: bool, pair_helpers: bool) -> Result<Vec<u32>, LowerError> {
    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
    for (guest_pc, kind) in (0x1000..).step_by(4).zip(kinds) {
        builder.push_op(guest_pc, kind.clone());
    }
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    lowerer.set_mem_helpers(true);
    lowerer.set_fast_tlb(fast_tlb);
    lowerer.set_atomic_pair_helpers(pair_helpers);
    lowerer.lower_function(&builder.finish())?;
    let code = lowerer.finalize()?;
    Ok(code
        .chunks_exact(4)
        .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
        .collect())
}

fn occurrences(words: &[u32], instruction: u32, ignored: u32) -> usize {
    words
        .iter()
        .filter(|&&word| word & !ignored == instruction & !ignored)
        .count()
}

#[test]
fn a_tlb_hit_uses_one_host_instruction_of_the_guest_width() {
    // Encodings from `llvm-mc -triple=aarch64`.
    for (kind, instruction, name) in [
        (
            load_pair(v(2), v(3), MemWidth::B4),
            0x2d40_0c02,
            "ldp s2, s3",
        ),
        (
            load_pair(v(2), v(3), MemWidth::B8),
            0x6d40_0c02,
            "ldp d2, d3",
        ),
        (
            load_pair(v(2), v(3), MemWidth::B16),
            0xad40_0c02,
            "ldp q2, q3",
        ),
        (
            store_pair(v(2), v(3), MemWidth::B4),
            0x2d00_0c02,
            "stp s2, s3",
        ),
        (
            store_pair(v(2), v(3), MemWidth::B8),
            0x6d00_0c02,
            "stp d2, d3",
        ),
        (
            store_pair(v(2), v(2), MemWidth::B16),
            0xad00_0802,
            "stp q2, q2",
        ),
        (
            OpKind::VLoad {
                dst: v(2),
                addr: Address::Direct(x(1)),
                width: VecWidth::V64,
            },
            0xfd40_0002,
            "ldr d2",
        ),
        (
            OpKind::VLoad {
                dst: v(2),
                addr: Address::Direct(x(1)),
                width: VecWidth::V128,
            },
            0x3dc0_0002,
            "ldr q2",
        ),
        (
            OpKind::VStore {
                src: v(2),
                addr: Address::Direct(x(1)),
                width: VecWidth::V64,
            },
            0xfd00_0002,
            "str d2",
        ),
        (
            OpKind::VStore {
                src: v(2),
                addr: Address::Direct(x(1)),
                width: VecWidth::V128,
            },
            0x3d80_0002,
            "str q2",
        ),
    ] {
        // The register-file spill around the callback also stores vectors, but
        // its base is always the state pointer, X28.
        let inline = |words: &[u32]| {
            occurrences(words, instruction, RN) - occurrences(words, instruction | (28 << 5), 0)
        };
        let words = lower(kind.clone(), true, true).unwrap();
        assert_eq!(inline(&words), 1, "{name}: inline access");
        let words = lower(kind, false, true).unwrap();
        assert_eq!(inline(&words), 0, "{name}: callback only");
    }
}

#[test]
fn a_literal_address_is_a_constant_in_the_probe_and_in_the_callback() {
    const RD: u32 = 0x1f;
    // Encodings from `llvm-mc -triple=aarch64` for 0x1234_5678 - 8.
    const LOW_HALF: u32 = 0xd28a_ce00; // movz x0, #0x5670
    const HIGH_HALF: u32 = 0xf2a2_4680; // movk x0, #0x1234, lsl #16
    let addr = Address::PcRel {
        offset: -8,
        disp_size: DispSize::Auto,
        base: Some(0x1234_5678),
    };
    let scalar = OpKind::Load {
        dst: x(2),
        addr: addr.clone(),
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    let vector = |width| OpKind::VLoad {
        dst: v(2),
        addr: addr.clone(),
        width,
    };
    for (kind, access, name) in [
        (scalar, 0xf940_0000, "ldr x"),
        (vector(VecWidth::V64), 0xfd40_0002, "ldr d2"),
        (vector(VecWidth::V128), 0x3dc0_0002, "ldr q2"),
    ] {
        let fast = lower(kind.clone(), true, true).unwrap();
        let slow = lower(kind, false, true).unwrap();
        // The inline form adds the probe and keeps the callback behind it.
        for (words, addresses) in [(&fast, 2), (&slow, 1)] {
            let built = words
                .windows(2)
                .filter(|pair| {
                    pair[0] & !RD == LOW_HALF
                        && pair[1] & !RD == HIGH_HALF
                        && pair[0] & RD == pair[1] & RD
                })
                .count();
            assert_eq!(built, addresses, "{name}: address constants");
        }
        // Other loads use X28 or SP as their base, or an offset.
        let inline = |words: &[u32]| {
            words
                .iter()
                .filter(|&&word| {
                    let base = (word >> 5) & 0x1f;
                    word & !(RN | RD) == access & !RD && !matches!(base, 28 | 31)
                })
                .count()
        };
        assert_eq!(inline(&slow), 0, "{name}: callback only");
        assert_eq!(inline(&fast), 1, "{name}: inline access");
    }
}

#[test]
fn a_general_purpose_pair_hit_transfers_the_guest_registers() {
    // Encodings from `llvm-mc -triple=aarch64`, with X0 for the base.
    for (kind, instruction, name) in [
        (
            load_pair(x(2), x(3), MemWidth::B4),
            0x2940_0c02,
            "ldp w2, w3",
        ),
        (
            load_pair(x(2), x(3), MemWidth::B8),
            0xa940_0c02,
            "ldp x2, x3",
        ),
        (
            store_pair(x(2), x(3), MemWidth::B4),
            0x2900_0c02,
            "stp w2, w3",
        ),
        (
            store_pair(x(2), x(3), MemWidth::B8),
            0xa900_0c02,
            "stp x2, x3",
        ),
        (
            store_pair(x(2), x(2), MemWidth::B8),
            0xa900_0802,
            "stp x2, x2",
        ),
    ] {
        let words = lower(kind.clone(), true, true).unwrap();
        assert_eq!(occurrences(&words, instruction, RN), 1, "{name}: inline");
        let words = lower(kind, false, true).unwrap();
        assert_eq!(occurrences(&words, instruction, RN), 0, "{name}: callback");
    }
}

#[test]
fn a_pair_load_never_names_one_register_twice() {
    // The host's behavior for equal destinations is constrained unpredictable.
    const REGISTERS: u32 = RN | 0x1f | (0x1f << 10);
    let kind = load_pair(x(2), x(2), MemWidth::B8);
    let words = lower(kind, true, true).unwrap();
    let pairs = words
        .iter()
        .filter(|&&word| word & !REGISTERS == 0xa940_0000)
        .map(|word| [word & 0x1f, (word >> 10) & 0x1f]);
    let mut count = 0;
    for [first, second] in pairs {
        assert_ne!(first, second);
        count += 1;
    }
    assert!(count >= 1, "no inline access");
}

#[test]
fn a_region_full_of_accesses_reaches_every_slow_path() {
    // The largest region that `rax-isa-arm` compiles. Its slow paths follow the
    // last block, further from the first access than a TBNZ can branch.
    const MAX_INSTRUCTIONS: usize = 256;
    const TBNZ_WORDS: usize = 1 << 13;
    let load = |width| OpKind::Load {
        dst: x(2),
        addr: Address::Direct(x(1)),
        width,
        sign: SignExtend::Zero,
    };
    let vector_load = OpKind::VLoad {
        dst: v(2),
        addr: Address::Direct(x(1)),
        width: VecWidth::V128,
    };
    for forms in [
        vec![load(MemWidth::B8)],
        vec![load_pair(x(2), x(3), MemWidth::B8)],
        vec![vector_load.clone()],
        vec![store_pair(v(2), v(3), MemWidth::B16)],
        vec![
            load(MemWidth::B1),
            vector_load,
            store_pair(x(2), x(3), MemWidth::B4),
            load_pair(v(4), v(5), MemWidth::B4),
        ],
    ] {
        let kinds: Vec<_> = forms
            .iter()
            .cycle()
            .take(MAX_INSTRUCTIONS)
            .cloned()
            .collect();
        let words = lower_all(&kinds, true, true)
            .unwrap_or_else(|error| panic!("{:?}: {error:?}", forms[0]));
        assert!(words.len() > 2 * TBNZ_WORDS, "{:?}", forms[0]);
    }
}

#[test]
fn pairs_without_a_checked_form_are_rejected() {
    for fast_tlb in [false, true] {
        for kind in [
            load_pair(v(2), v(2), MemWidth::B16),
            load_pair(v(2), x(3), MemWidth::B8),
            store_pair(x(2), v(3), MemWidth::B8),
            load_pair(v(2), v(3), MemWidth::B2),
            store_pair(v(2), v(3), MemWidth::B32),
            load_pair(x(2), x(3), MemWidth::B16),
        ] {
            let result = lower(kind.clone(), fast_tlb, true);
            assert!(result.is_err(), "{kind:?}, fast TLB {fast_tlb}");
        }
        // Two scalar callbacks could store one half before the other faults.
        for kind in [
            load_pair(v(2), v(3), MemWidth::B8),
            store_pair(v(2), v(3), MemWidth::B16),
        ] {
            let result = lower(kind.clone(), fast_tlb, false);
            assert!(result.is_err(), "{kind:?} without the pair callback");
        }
    }
}
