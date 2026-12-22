//! Native replay coverage for register-only EVEX floating-point comparisons.

use super::*;

const PC: u64 = 0xC200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CompareKind {
    PackedF16,
    PackedF32,
    PackedF64,
    ScalarF16,
    ScalarF32,
    ScalarF64,
}

impl CompareKind {
    const ALL: [Self; 6] = [
        Self::PackedF16,
        Self::PackedF32,
        Self::PackedF64,
        Self::ScalarF16,
        Self::ScalarF32,
        Self::ScalarF64,
    ];

    fn fields(self) -> (u8, u8, bool, bool, bool, usize) {
        match self {
            Self::PackedF16 => (3, 0, false, false, true, 2),
            Self::PackedF32 => (1, 0, false, false, false, 4),
            Self::PackedF64 => (1, 1, true, false, false, 8),
            Self::ScalarF16 => (3, 2, false, true, true, 2),
            Self::ScalarF32 => (1, 2, false, true, false, 4),
            Self::ScalarF64 => (1, 3, true, true, false, 8),
        }
    }

    const CONTROLS: [(u8, bool); 7] = [
        (0, false),
        (0, true),
        (1, false),
        (1, true),
        (2, false),
        (2, true),
        (3, true),
    ];
}

fn requirements(kind: CompareKind, ll: u8, suppress_exceptions: bool) -> (bool, bool) {
    let (_, _, _, scalar, fp16, _) = kind.fields();
    (!scalar && !suppress_exceptions && ll != 2, fp16)
}

fn encoding(
    kind: CompareKind,
    ll: u8,
    suppress_exceptions: bool,
    destination: u8,
    source1: u8,
    source2: u8,
    writemask: u8,
    predicate: u8,
) -> [u8; 7] {
    let (map, pp, w, scalar, _, _) = kind.fields();
    assert!(ll < 4);
    assert!(destination < 8 && source1 < 32 && source2 < 32 && writemask < 8);
    assert!(predicate < 32);
    assert!(scalar || suppress_exceptions || ll < 3);

    let mut p0 = 0xF0 | map;
    if source2 & 0x08 != 0 {
        p0 &= !0x20;
    }
    if source2 & 0x10 != 0 {
        p0 &= !0x40;
    }
    [
        0x62,
        p0,
        (((!source1) & 0x0F) << 3) | 0x04 | pp | if w { 0x80 } else { 0 },
        (ll << 5)
            | if suppress_exceptions { 0x10 } else { 0 }
            | if source1 < 16 { 0x08 } else { 0 }
            | writemask,
        0xC2,
        0xC0 | (destination << 3) | (source2 & 0x07),
        predicate,
    ]
}

fn function(bytes: &[u8]) -> rax_smir::ir::SmirFunction {
    use rax_smir::ir::{SmirBlock, SmirFunction, X86InstructionBytes};
    use rax_smir::lift::x86_64::X86_64Lifter;
    use rax_smir::lift::{LiftContext, SmirLifter};

    let mut lifter = X86_64Lifter::strict();
    let mut context = LiftContext::new(rax_smir::ir::types::SourceArch::X86_64);
    let result = lifter
        .lift_insn(PC, bytes, &mut context)
        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
    assert_eq!(result.bytes_consumed, bytes.len(), "{bytes:02X?}");

    let mut block = SmirBlock::new(BlockId(0), PC);
    block.ops = result.ops;
    block.set_terminator(Terminator::Return { values: Vec::new() });
    let mut function = SmirFunction::new(FunctionId(0), block.id, PC);
    function.add_block(block);
    function
        .x86_instruction_bytes
        .insert((BlockId(0), PC), X86InstructionBytes::new(bytes).unwrap());
    function
}

#[test]
fn replay_feature_aggregation_requires_bw_and_exact_vl_fp16_features() {
    for (kind, ll, suppress_exceptions) in [
        (CompareKind::PackedF16, 0, false),
        (CompareKind::PackedF16, 3, true),
        (CompareKind::PackedF32, 1, false),
        (CompareKind::PackedF64, 2, true),
        (CompareKind::ScalarF16, 3, true),
        (CompareKind::ScalarF32, 2, false),
        (CompareKind::ScalarF64, 3, true),
    ] {
        let bytes = encoding(kind, ll, suppress_exceptions, 7, 17, 24, 1, 31);
        let function = function(&bytes);
        let expected = requirements(kind, ll, suppress_exceptions);
        let actual =
            x86_native_replay_feature_requirements(&function, &std::collections::HashMap::new());
        assert!(actual.any, "{bytes:02X?}");
        assert!(actual.needs_avx512bw, "{bytes:02X?}");
        assert_eq!(actual.needs_avx512vl, expected.0, "{bytes:02X?}");
        assert!(!actual.needs_avx512dq, "{bytes:02X?}");
        assert_eq!(actual.needs_avx512fp16, expected.1, "{bytes:02X?}");
        assert!(!actual.needs_avx512cd, "{bytes:02X?}");
        assert!(!actual.needs_gfni, "{bytes:02X?}");
        assert!(!actual.needs_avx512vp2intersect, "{bytes:02X?}");
        assert!(!actual.needs_vpclmulqdq, "{bytes:02X?}");

        let excluded = std::collections::HashMap::from([(BlockId(0), PC)]);
        assert_eq!(
            x86_native_replay_feature_requirements(&function, &excluded),
            X86NativeReplayFeatureRequirements::default(),
            "{bytes:02X?}"
        );
    }
}

#[test]
fn replay_admits_and_emits_630_optimized_legal_encodings_and_fails_closed() {
    use crate::SmirLowerer;
    use crate::lower::X86_64Lowerer;

    let operands = [
        (0u8, 1u8, 2u8, 0u8),
        (1, 9, 10, 1),
        (7, 17, 18, 6),
        (5, 25, 26, 5),
        (3, 31, 31, 7),
    ];
    let mut admitted = 0usize;
    let mut missing_provenance_checked = false;
    let mut memory_metadata_checked = false;
    let mut reserved_control_checked = false;

    for kind in CompareKind::ALL {
        for (ll, suppress_exceptions) in CompareKind::CONTROLS {
            let (needs_vl, needs_fp16) = requirements(kind, ll, suppress_exceptions);
            for (destination, source1, source2, writemask) in operands {
                let predicate = ((admitted * 17) & 31) as u8;
                let bytes = encoding(
                    kind,
                    ll,
                    suppress_exceptions,
                    destination,
                    source1,
                    source2,
                    writemask,
                    predicate,
                );
                let function = function(&bytes);
                if !missing_provenance_checked {
                    let mut missing = function.clone();
                    missing.x86_instruction_bytes.clear();
                    rax_smir::optimize::optimize_function(
                        &mut missing,
                        rax_smir::optimize::OptLevel::O2,
                    );
                    assert!(!is_native_clobber_safe(&missing));
                    missing_provenance_checked = true;
                }
                if !memory_metadata_checked {
                    let mut memory = bytes;
                    memory[5] &= 0x3F;
                    let mut malformed = function.clone();
                    malformed.x86_instruction_bytes.insert(
                        (BlockId(0), PC),
                        rax_smir::ir::X86InstructionBytes::new(&memory).unwrap(),
                    );
                    assert!(!is_native_clobber_safe(&malformed));
                    memory_metadata_checked = true;
                }
                if !reserved_control_checked {
                    let invalid = encoding(CompareKind::ScalarF32, 3, false, 1, 9, 10, 1, 3);
                    let mut reserved = function.clone();
                    reserved.x86_instruction_bytes.insert(
                        (BlockId(0), PC),
                        rax_smir::ir::X86InstructionBytes::new(&invalid).unwrap(),
                    );
                    assert!(!is_native_clobber_safe(&reserved));
                    reserved_control_checked = true;
                }

                for level in [
                    rax_smir::optimize::OptLevel::O0,
                    rax_smir::optimize::OptLevel::O1,
                    rax_smir::optimize::OptLevel::O2,
                ] {
                    let mut optimized = function.clone();
                    rax_smir::optimize::optimize_function(&mut optimized, level);
                    assert!(is_native_clobber_safe(&optimized), "{level:?} {bytes:02X?}");
                    assert!(
                        uses_x86_native_vectors_excluding(
                            &optimized,
                            &std::collections::HashMap::new()
                        ),
                        "{level:?} {bytes:02X?}"
                    );

                    #[cfg(target_arch = "x86_64")]
                    let expected_features = std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512bw")
                        && (!needs_vl || std::is_x86_feature_detected!("avx512vl"))
                        && (!needs_fp16 || std::is_x86_feature_detected!("avx512fp16"));
                    #[cfg(not(target_arch = "x86_64"))]
                    let expected_features = false;
                    assert_eq!(
                        x86_native_vector_features_supported_excluding(
                            &optimized,
                            &std::collections::HashMap::new()
                        ),
                        expected_features,
                        "{level:?} {bytes:02X?}"
                    );

                    let mut lowerer = X86_64Lowerer::new();
                    lowerer
                        .lower_function(&optimized)
                        .unwrap_or_else(|error| panic!("{level:?} {bytes:02X?}: {error:?}"));
                    let code = lowerer
                        .finalize()
                        .unwrap_or_else(|error| panic!("{level:?} {bytes:02X?}: {error:?}"));
                    assert!(
                        code.windows(bytes.len()).any(|window| window == bytes),
                        "{level:?} {bytes:02X?}"
                    );
                    admitted += 1;
                }
            }
        }
    }

    assert!(missing_provenance_checked && memory_metadata_checked && reserved_control_checked);
    assert_eq!(admitted, 630);
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct CompareState {
    gprs: [u64; 32],
    vectors: [[u64; 8]; 32],
    masks: [u64; 8],
    rflags: u64,
    mxcsr: u32,
}

#[cfg(target_arch = "x86_64")]
const F16_PATTERNS: [u64; 14] = [
    0x0000, 0x8000, 0x3C00, 0x4000, 0x4400, 0x0001, 0x8001, 0x0400, 0x7C00, 0xFC00, 0x7E01, 0x7C01,
    0xBC00, 0x3555,
];
#[cfg(target_arch = "x86_64")]
const F32_PATTERNS: [u64; 14] = [
    0x0000_0000,
    0x8000_0000,
    0x3F80_0000,
    0x4000_0000,
    0x4080_0000,
    0x0000_0001,
    0x8000_0001,
    0x0080_0000,
    0x7F80_0000,
    0xFF80_0000,
    0x7FC0_0001,
    0x7F80_0001,
    0xBF80_0000,
    0x3F00_0001,
];
#[cfg(target_arch = "x86_64")]
const F64_PATTERNS: [u64; 14] = [
    0x0000_0000_0000_0000,
    0x8000_0000_0000_0000,
    0x3FF0_0000_0000_0000,
    0x4000_0000_0000_0000,
    0x4010_0000_0000_0000,
    0x0000_0000_0000_0001,
    0x8000_0000_0000_0001,
    0x0010_0000_0000_0000,
    0x7FF0_0000_0000_0000,
    0xFFF0_0000_0000_0000,
    0x7FF8_0000_0000_0001,
    0x7FF0_0000_0000_0001,
    0xBFF0_0000_0000_0000,
    0x3FE0_0000_0000_0001,
];

#[cfg(target_arch = "x86_64")]
fn patterned_vector(kind: CompareKind, register: usize) -> [u64; 8] {
    let element_size = kind.fields().5;
    let patterns: &[u64] = match element_size {
        2 => &F16_PATTERNS,
        4 => &F32_PATTERNS,
        8 => &F64_PATTERNS,
        _ => unreachable!(),
    };
    let mut bytes = [0u8; 64];
    for lane in 0..64 / element_size {
        let value = patterns[(lane + register * 3) % patterns.len()].to_le_bytes();
        let base = lane * element_size;
        bytes[base..base + element_size].copy_from_slice(&value[..element_size]);
    }
    std::array::from_fn(|index| {
        u64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
    })
}

#[cfg(target_arch = "x86_64")]
fn initial_state(kind: CompareKind, mxcsr: u32) -> CompareState {
    let masks = [
        0x6996_F00F_3CC3_A55A,
        0xA55A_3CC3_F00F_9696,
        0,
        u64::MAX,
        0x0123_4567_89AB_CDEF,
        0x5555_AAAA_3333_CCCC,
        0x8000_0000_0000_0001,
        0xF0F0_0F0F_A5A5_5A5A,
    ];
    CompareState {
        gprs: std::array::from_fn(|register| {
            0x0123_4567_89AB_CDEFu64.rotate_left((register * 7) as u32)
                ^ (register as u64).wrapping_mul(0x1020_4081_0204_0810)
        }),
        vectors: std::array::from_fn(|register| patterned_vector(kind, register)),
        masks,
        rflags: 0x2 | 0x8D5,
        mxcsr,
    }
}

#[cfg(target_arch = "x86_64")]
fn interpret(bytes: &[u8], initial: &CompareState) -> CompareState {
    use rax_smir::ir::TrapKind;
    use rax_smir::ir::memory::FlatMemory;
    use rax_smir_interpreter::context::{ArchRegState, ExitReason, SmirContext};
    use rax_smir_interpreter::interpret::{BlockResult, SmirInterpreter};

    let mut function = function(bytes);
    function.blocks[0].set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let mut context = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut context.arch_regs {
        x86.gpr = initial.gprs;
        for (index, value) in initial.vectors.iter().enumerate() {
            x86.xmm[index][..8].copy_from_slice(value);
        }
        x86.k = initial.masks;
        x86.rflags = initial.rflags;
        x86.mxcsr = initial.mxcsr;
    }
    let mut memory = FlatMemory::new(1);
    let result =
        SmirInterpreter::new().execute_block(&mut context, &mut memory, &function.blocks[0]);
    assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));

    let ArchRegState::X86_64(x86) = &context.arch_regs else {
        unreachable!()
    };
    let mut vectors = [[0u64; 8]; 32];
    for (index, value) in vectors.iter_mut().enumerate() {
        value.copy_from_slice(&x86.xmm[index][..8]);
    }
    CompareState {
        gprs: x86.gpr,
        vectors,
        masks: x86.k,
        rflags: x86.rflags,
        mxcsr: x86.mxcsr,
    }
}

#[cfg(target_arch = "x86_64")]
fn execute_native(bytes: &[u8], initial: &CompareState) -> CompareState {
    use crate::SmirLowerer;
    use crate::lower::X86_64Lowerer;

    let function = function(bytes);
    let mut lowerer = X86_64Lowerer::new();
    let lowered = lowerer
        .lower_function(&function)
        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
    let code = lowerer
        .finalize()
        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
    assert!(code.windows(bytes.len()).any(|window| window == bytes));
    let exec = ExecMem::new(&code).expect("map EVEX floating-point compare replay");
    let mut registers = GuestRegs {
        gpr: initial.gprs,
        rflags: initial.rflags,
        vector_active: 1,
        k: initial.masks,
        mxcsr: initial.mxcsr,
        ..GuestRegs::default()
    };
    for (index, value) in initial.vectors.iter().enumerate() {
        registers.set_zmm(index, *value);
    }
    exec.run(lowered.entry_offset, &mut registers);

    let mut vectors = [[0u64; 8]; 32];
    for (index, value) in vectors.iter_mut().enumerate() {
        *value = registers.get_zmm(index);
    }
    CompareState {
        gprs: registers.gpr,
        vectors,
        masks: registers.k,
        rflags: registers.rflags,
        mxcsr: registers.mxcsr,
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn replay_matches_interpreter_for_all_predicates_formats_sae_masks_extensions_and_mxcsr() {
    if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("avx512bw") {
        eprintln!(
            "skipping native EVEX floating-point compare differential: host lacks AVX-512F/BW"
        );
        return;
    }
    let has_vl = std::is_x86_feature_detected!("avx512vl");
    let has_fp16 = std::is_x86_feature_detected!("avx512fp16");
    let operands = [
        (0u8, 1u8, 2u8),
        (1, 9, 10),
        (7, 17, 18),
        (5, 25, 26),
        (3, 31, 31),
        (5, 25, 25),
        (1, 1, 3),
        (2, 3, 2),
    ];
    let writemasks = [0u8, 1, 2, 3, 7];
    let mut executed = 0usize;
    let mut available_controls = 0usize;

    for kind in CompareKind::ALL {
        for (ll, suppress_exceptions) in CompareKind::CONTROLS {
            let (needs_vl, needs_fp16) = requirements(kind, ll, suppress_exceptions);
            if (needs_vl && !has_vl) || (needs_fp16 && !has_fp16) {
                continue;
            }
            available_controls += 1;
            for predicate in 0u8..32 {
                let case = available_controls * 32 + usize::from(predicate);
                let (destination, source1, source2) = operands[case % operands.len()];
                let writemask = writemasks[(case / operands.len()) % writemasks.len()];
                let bytes = encoding(
                    kind,
                    ll,
                    suppress_exceptions,
                    destination,
                    source1,
                    source2,
                    writemask,
                    predicate,
                );
                // Native vector execution is admitted only while all SIMD
                // exception masks remain set. Vary pre-existing status, RC,
                // DAZ, and FTZ; comparisons may add invalid/denormal status.
                let prior_status = if case % 3 == 0 { 1 << 5 } else { 0 };
                let rc = ((case as u32) & 3) << 13;
                let denormal_controls = if case & 1 == 0 {
                    0
                } else {
                    (1 << 6) | (1 << 15)
                };
                let initial = initial_state(kind, 0x1F80 | prior_status | rc | denormal_controls);
                let interpreted = interpret(&bytes, &initial);
                let native = execute_native(&bytes, &initial);
                assert_eq!(native, interpreted, "{kind:?} {bytes:02X?} case={case}");
                executed += 1;
            }
        }
    }

    assert!(
        available_controls > 0,
        "feature-selected floating-point comparison controls"
    );

    // Destination/writemask aliasing must consume the incoming mask before
    // overwriting it; both high vector sources alias as well.
    let alias = encoding(CompareKind::PackedF32, 2, false, 5, 25, 25, 5, 19);
    let alias_initial = initial_state(CompareKind::PackedF32, 0x1F80);
    assert_eq!(
        execute_native(&alias, &alias_initial),
        interpret(&alias, &alias_initial),
        "{alias:02X?}"
    );
    executed += 1;

    // Force scalar QNaN/SNaN inputs through active non-SAE, active SAE, and
    // masked-off non-SAE cases. This isolates invalid/denormal status updates,
    // SAE suppression, and inactive-lane exception suppression for each
    // element format instead of relying on the packed-lane pattern sweep.
    let mut scalar_exception_cases = 0usize;
    for kind in [
        CompareKind::ScalarF16,
        CompareKind::ScalarF32,
        CompareKind::ScalarF64,
    ] {
        if kind.fields().4 && !has_fp16 {
            continue;
        }
        for (suppress_exceptions, writemask) in [(false, 3), (true, 3), (false, 2)] {
            let bytes = encoding(kind, 2, suppress_exceptions, 5, 22, 27, writemask, 19);
            let initial = initial_state(kind, 0x1F80);
            assert_eq!(
                execute_native(&bytes, &initial),
                interpret(&bytes, &initial),
                "{kind:?} {bytes:02X?}"
            );
            scalar_exception_cases += 1;
            executed += 1;
        }
    }

    assert_eq!(
        executed,
        available_controls * 32 + 1 + scalar_exception_cases
    );
}
