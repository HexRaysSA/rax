//! Native replay coverage for register-only EVEX opmask-to-vector conversions.

use super::*;

const PC: u64 = 0x3900;
type MaskToVectorShape = (u8, bool, u8);

fn mask_to_vector_shapes() -> Vec<MaskToVectorShape> {
    let mut shapes = Vec::new();
    for opcode in [0x28, 0x38] {
        for w in [false, true] {
            for ll in 0..=2 {
                shapes.push((opcode, w, ll));
            }
        }
    }
    shapes
}

fn mask_to_vector_encoding(
    shape: MaskToVectorShape,
    destination: u8,
    source: u8,
    ignored_x: bool,
    ignored_b: bool,
) -> [u8; 6] {
    let (opcode, w, ll) = shape;
    assert!(destination < 32 && source < 8);
    let mut p0 = 0xF2;
    if destination & 0x08 != 0 {
        p0 &= !0x80;
    }
    if destination & 0x10 != 0 {
        p0 &= !0x10;
    }
    if ignored_x {
        p0 &= !0x40;
    }
    if ignored_b {
        p0 &= !0x20;
    }
    [
        0x62,
        p0,
        0x7E | if w { 0x80 } else { 0 },
        (ll << 5) | 0x08,
        opcode,
        0xC0 | ((destination & 0x07) << 3) | source,
    ]
}

fn mask_to_vector_function(bytes: &[u8]) -> rax_smir::ir::SmirFunction {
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
fn mask_to_vector_replay_admits_and_emits_192_register_encodings() {
    use crate::SmirLowerer;
    use crate::lower::X86_64Lowerer;

    let shapes = mask_to_vector_shapes();
    assert_eq!(shapes.len(), 12);
    assert_eq!(
        mask_to_vector_encoding((0x38, true, 2), 25, 7, false, false),
        [0x62, 0x62, 0xFE, 0x48, 0x38, 0xCF]
    );

    let mut admitted = 0usize;
    for shape in shapes {
        for (destination, source) in [(1, 0), (9, 2), (17, 5), (25, 7)] {
            for ignored_x in [false, true] {
                for ignored_b in [false, true] {
                    let bytes =
                        mask_to_vector_encoding(shape, destination, source, ignored_x, ignored_b);
                    let (needs_vl, needs_dq) = rax_smir::ir::X86InstructionBytes::new(&bytes)
                        .unwrap()
                        .evex_register_mask_to_vector_requirements()
                        .unwrap_or_else(|| panic!("{bytes:02X?}"));
                    let mut function = mask_to_vector_function(&bytes);
                    if admitted == 0 {
                        let mut missing_provenance = function.clone();
                        missing_provenance.x86_instruction_bytes.clear();
                        rax_smir::optimize::optimize_function(
                            &mut missing_provenance,
                            rax_smir::optimize::OptLevel::O2,
                        );
                        assert!(!is_native_clobber_safe(&missing_provenance));
                    }

                    rax_smir::optimize::optimize_function(
                        &mut function,
                        rax_smir::optimize::OptLevel::O2,
                    );
                    assert!(is_native_clobber_safe(&function), "{bytes:02X?}");
                    assert!(
                        uses_x86_native_vectors_excluding(
                            &function,
                            &std::collections::HashMap::new()
                        ),
                        "{bytes:02X?}"
                    );

                    #[cfg(target_arch = "x86_64")]
                    let expected_features = std::is_x86_feature_detected!("avx512f")
                        && std::is_x86_feature_detected!("avx512bw")
                        && (!needs_vl || std::is_x86_feature_detected!("avx512vl"))
                        && (!needs_dq || std::is_x86_feature_detected!("avx512dq"));
                    #[cfg(not(target_arch = "x86_64"))]
                    let expected_features = false;
                    assert_eq!(
                        x86_native_vector_features_supported_excluding(
                            &function,
                            &std::collections::HashMap::new()
                        ),
                        expected_features,
                        "{bytes:02X?}"
                    );

                    let mut lowerer = X86_64Lowerer::new();
                    lowerer
                        .lower_function(&function)
                        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
                    let code = lowerer
                        .finalize()
                        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
                    assert!(
                        code.windows(bytes.len()).any(|window| window == bytes),
                        "{bytes:02X?}"
                    );
                    admitted += 1;
                }
            }
        }

        // A fabricated memory provenance record must not convert the semantic
        // mask expansion sequence into raw native replay.
        let register = mask_to_vector_encoding(shape, 1, 0, false, false);
        let mut memory = register;
        memory[5] &= 0x3F;
        let mut memory_metadata = mask_to_vector_function(&register);
        memory_metadata.x86_instruction_bytes.insert(
            (BlockId(0), PC),
            rax_smir::ir::X86InstructionBytes::new(&memory).unwrap(),
        );
        assert!(!is_native_clobber_safe(&memory_metadata), "{memory:02X?}");
    }
    assert_eq!(admitted, 192);
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct MaskToVectorState {
    vectors: [[u64; 8]; 32],
    masks: [u64; 8],
    mxcsr: u32,
}

#[cfg(target_arch = "x86_64")]
fn interpret_mask_to_vector(bytes: &[u8], initial: &MaskToVectorState) -> MaskToVectorState {
    use rax_smir::ir::TrapKind;
    use rax_smir::ir::memory::FlatMemory;
    use rax_smir_interpreter::context::{ArchRegState, ExitReason, SmirContext};
    use rax_smir_interpreter::interpret::{BlockResult, SmirInterpreter};

    let mut function = mask_to_vector_function(bytes);
    function.blocks[0].set_terminator(Terminator::Trap {
        kind: TrapKind::Halt,
    });
    let mut context = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut context.arch_regs {
        for (index, value) in initial.vectors.iter().enumerate() {
            x86.xmm[index][..8].copy_from_slice(value);
        }
        x86.k = initial.masks;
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
    MaskToVectorState {
        vectors,
        masks: x86.k,
        mxcsr: x86.mxcsr,
    }
}

#[cfg(target_arch = "x86_64")]
fn execute_native_mask_to_vector(bytes: &[u8], initial: &MaskToVectorState) -> MaskToVectorState {
    use crate::SmirLowerer;
    use crate::lower::X86_64Lowerer;

    let function = mask_to_vector_function(bytes);
    let mut lowerer = X86_64Lowerer::new();
    let lowered = lowerer
        .lower_function(&function)
        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
    let code = lowerer
        .finalize()
        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
    assert!(code.windows(bytes.len()).any(|window| window == bytes));
    let exec = ExecMem::new(&code).expect("map EVEX mask-to-vector replay");
    let mut registers = GuestRegs {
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
    MaskToVectorState {
        vectors,
        masks: registers.k,
        mxcsr: registers.mxcsr,
    }
}

#[cfg(target_arch = "x86_64")]
fn assert_native_mask_to_vector_matches_interpreter(bytes: &[u8], initial: &MaskToVectorState) {
    let interpreted = interpret_mask_to_vector(bytes, initial);
    let native = execute_native_mask_to_vector(bytes, initial);
    assert_eq!(native, interpreted, "{bytes:02X?}");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn mask_to_vector_replay_matches_interpreter_for_all_shapes_extensions_and_aliases() {
    if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("avx512bw") {
        eprintln!("skipping native mask-to-vector differential: host lacks AVX-512F/BW");
        return;
    }
    let has_vl = std::is_x86_feature_detected!("avx512vl");
    let has_dq = std::is_x86_feature_detected!("avx512dq");
    let vectors = std::array::from_fn(|register| {
        std::array::from_fn(|lane| {
            0x807F_FF00_0123_FEDCu64.rotate_left((register * 17 + lane * 11) as u32)
                ^ ((register as u64) << 57)
                ^ (lane as u64 * 0x8102_0408_1020_4081)
        })
    });
    let masks = std::array::from_fn(|index| {
        0xA55A_3CC3_F00F_9696u64.rotate_left((index * 9) as u32) ^ (1u64 << index)
    });
    let initial = MaskToVectorState {
        vectors,
        masks,
        mxcsr: 0x1F80,
    };

    let destinations = [1u8, 9, 17, 25];
    let ignored_fields = [(false, false), (true, false), (false, true), (true, true)];
    let mut executed = 0usize;
    for (shape_index, shape) in mask_to_vector_shapes().into_iter().enumerate() {
        if (shape.2 != 2 && !has_vl) || (shape.0 == 0x38 && !has_dq) {
            continue;
        }
        for (destination_index, destination) in destinations.into_iter().enumerate() {
            for (ignored_index, (ignored_x, ignored_b)) in ignored_fields.into_iter().enumerate() {
                let source = ((shape_index + destination_index + ignored_index) & 7) as u8;
                let bytes =
                    mask_to_vector_encoding(shape, destination, source, ignored_x, ignored_b);
                assert_native_mask_to_vector_matches_interpreter(&bytes, &initial);
                executed += 1;
            }
        }
    }
    let shapes_per_opcode = if has_vl { 6 } else { 2 };
    assert_eq!(
        executed,
        shapes_per_opcode * if has_dq { 2 } else { 1 } * 16
    );
}
