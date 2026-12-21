//! Native replay coverage for register-only EVEX VPALIGNR/VDBPSADBW.

use super::*;

const PC: u64 = 0x3F00;
type BwImmediateShape = (u8, u8, bool);

fn shapes() -> Vec<BwImmediateShape> {
    let mut shapes = Vec::new();
    for ll in 0..=2 {
        for w in [false, true] {
            shapes.push((0x0F, ll, w));
        }
        shapes.push((0x42, ll, false));
    }
    shapes
}

fn encoding(
    shape: BwImmediateShape,
    destination: u8,
    source1: u8,
    source2: u8,
    mask: u8,
    zeroing: bool,
    immediate: u8,
) -> [u8; 7] {
    let (opcode, ll, w) = shape;
    assert!(opcode == 0x0F || (opcode == 0x42 && !w));
    assert!(destination < 32 && source1 < 32 && source2 < 32 && ll < 3);
    assert!(mask < 8 && (!zeroing || mask != 0));
    let mut p0 = 0xF3;
    if destination & 0x08 != 0 {
        p0 &= !0x80;
    }
    if destination & 0x10 != 0 {
        p0 &= !0x10;
    }
    if source2 & 0x08 != 0 {
        p0 &= !0x20;
    }
    if source2 & 0x10 != 0 {
        p0 &= !0x40;
    }
    [
        0x62,
        p0,
        (((!source1) & 0x0F) << 3) | 0x05 | if w { 0x80 } else { 0 },
        (ll << 5) | if source1 < 16 { 0x08 } else { 0 } | mask | if zeroing { 0x80 } else { 0 },
        opcode,
        0xC0 | ((destination & 0x07) << 3) | (source2 & 0x07),
        immediate,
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
fn replay_admits_and_emits_324_legal_register_encodings() {
    use crate::SmirLowerer;
    use crate::lower::X86_64Lowerer;

    assert_eq!(
        encoding((0x0F, 2, true), 25, 26, 27, 2, true, 0x1F),
        [0x62, 0x03, 0xAD, 0xC2, 0x0F, 0xCB, 0x1F]
    );
    let operands = [(1u8, 2u8, 3u8), (9, 10, 11), (17, 18, 19), (25, 26, 27)];
    let mut admitted = 0usize;
    let mut missing_provenance_checked = false;
    for shape in shapes() {
        for (destination, source1, source2) in operands {
            for (mask, zeroing) in [(0u8, false), (1, false), (2, true)] {
                for immediate in [0u8, 0x1F, 0xFF] {
                    let bytes = encoding(
                        shape,
                        destination,
                        source1,
                        source2,
                        mask,
                        zeroing,
                        immediate,
                    );
                    let needs_vl = rax_smir::ir::X86InstructionBytes::new(&bytes)
                        .unwrap()
                        .evex_register_bw_immediate_needs_vl()
                        .unwrap_or_else(|| panic!("{bytes:02X?}"));
                    let mut function = function(&bytes);
                    if !missing_provenance_checked && mask != 0 {
                        let mut missing_provenance = function.clone();
                        missing_provenance.x86_instruction_bytes.clear();
                        rax_smir::optimize::optimize_function(
                            &mut missing_provenance,
                            rax_smir::optimize::OptLevel::O2,
                        );
                        assert!(!is_native_clobber_safe(&missing_provenance));
                        missing_provenance_checked = true;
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
                        && (!needs_vl || std::is_x86_feature_detected!("avx512vl"));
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

        let register = encoding(shape, 1, 2, 3, 1, false, 0x1F);
        let mut memory = register;
        memory[5] &= 0x3F;
        let mut memory_metadata = function(&register);
        memory_metadata.x86_instruction_bytes.insert(
            (BlockId(0), PC),
            rax_smir::ir::X86InstructionBytes::new(&memory).unwrap(),
        );
        assert!(!is_native_clobber_safe(&memory_metadata), "{memory:02X?}");

        let mut embedded_broadcast = register;
        embedded_broadcast[3] |= 0x10;
        let mut broadcast_metadata = function(&register);
        broadcast_metadata.x86_instruction_bytes.insert(
            (BlockId(0), PC),
            rax_smir::ir::X86InstructionBytes::new(&embedded_broadcast).unwrap(),
        );
        assert!(
            !is_native_clobber_safe(&broadcast_metadata),
            "{embedded_broadcast:02X?}"
        );
    }
    assert!(missing_provenance_checked);
    assert_eq!(admitted, 324);
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Debug, PartialEq, Eq)]
struct BwImmediateState {
    gprs: [u64; 32],
    vectors: [[u64; 8]; 32],
    masks: [u64; 8],
    rflags: u64,
    mxcsr: u32,
}

#[cfg(target_arch = "x86_64")]
fn interpret(bytes: &[u8], initial: &BwImmediateState) -> BwImmediateState {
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
    BwImmediateState {
        gprs: x86.gpr,
        vectors,
        masks: x86.k,
        rflags: x86.rflags,
        mxcsr: x86.mxcsr,
    }
}

#[cfg(target_arch = "x86_64")]
fn execute_native(bytes: &[u8], initial: &BwImmediateState) -> BwImmediateState {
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
    let exec = ExecMem::new(&code).expect("map AVX-512BW immediate replay");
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
    BwImmediateState {
        gprs: registers.gpr,
        vectors,
        masks: registers.k,
        rflags: registers.rflags,
        mxcsr: registers.mxcsr,
    }
}

#[cfg(target_arch = "x86_64")]
#[test]
fn replay_matches_interpreter_for_shapes_wig_extensions_aliases_masks_and_edges() {
    if !std::is_x86_feature_detected!("avx512f") || !std::is_x86_feature_detected!("avx512bw") {
        eprintln!("skipping native AVX-512BW immediate differential: host lacks AVX-512F/BW");
        return;
    }
    let has_vl = std::is_x86_feature_detected!("avx512vl");
    let initial = BwImmediateState {
        gprs: std::array::from_fn(|register| {
            0x0123_4567_89AB_CDEFu64.rotate_left((register * 7) as u32)
                ^ (register as u64 * 0x1020_4081_0204_0810)
        }),
        vectors: std::array::from_fn(|register| {
            std::array::from_fn(|lane| {
                0x807F_FF00_0123_FEDCu64.rotate_left((register * 17 + lane * 11) as u32)
                    ^ ((register as u64) << 57)
                    ^ (lane as u64 * 0x8102_0408_1020_4081)
            })
        }),
        masks: std::array::from_fn(|index| {
            0xA55A_3CC3_F00F_9696u64.rotate_left((index * 9) as u32) ^ (1u64 << index)
        }),
        rflags: 0x2 | 0x8D5,
        mxcsr: 0x1F80,
    };
    let operands = [
        (1u8, 2u8, 3u8),
        (9, 10, 11),
        (17, 18, 19),
        (25, 26, 27),
        (1, 1, 2),
        (1, 2, 1),
        (1, 1, 1),
    ];

    let mut maximum_sad = initial.clone();
    maximum_sad.vectors[2] = [0; 8];
    maximum_sad.vectors[3] = [u64::MAX; 8];
    let bytes = encoding((0x42, 2, false), 1, 2, 3, 0, false, 0xFF);
    let native = execute_native(&bytes, &maximum_sad);
    assert_eq!(native, interpret(&bytes, &maximum_sad), "{bytes:02X?}");
    assert_eq!(native.vectors[1], [0x03FC_03FC_03FC_03FC; 8]);

    for immediate in [0x20, 0xFF] {
        let bytes = encoding((0x0F, 2, true), 1, 2, 3, 0, false, immediate);
        let native = execute_native(&bytes, &initial);
        assert_eq!(native, interpret(&bytes, &initial), "{bytes:02X?}");
        assert_eq!(native.vectors[1], [0; 8], "{bytes:02X?}");
    }

    let mut executed = 0usize;
    for shape in shapes() {
        if shape.1 != 2 && !has_vl {
            continue;
        }
        for (destination, source1, source2) in operands {
            for (mask, zeroing) in [(0u8, false), (1, false), (2, true)] {
                for immediate in [0u8, 1, 15, 16, 31, 0xFF] {
                    let bytes = encoding(
                        shape,
                        destination,
                        source1,
                        source2,
                        mask,
                        zeroing,
                        immediate,
                    );
                    assert_eq!(
                        execute_native(&bytes, &initial),
                        interpret(&bytes, &initial),
                        "{bytes:02X?}"
                    );
                    executed += 1;
                }
            }
        }
    }
    let available_shapes = if has_vl { 9 } else { 3 };
    assert_eq!(executed, available_shapes * 126);
}
