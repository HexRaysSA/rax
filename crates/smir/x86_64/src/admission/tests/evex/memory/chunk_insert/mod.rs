//! Exact helper-backed EVEX vector-chunk insert memory coverage.

use std::collections::HashMap;

use crate::SmirLowerer;
use crate::admission::{
    X86JitEvexChunkInsertMemorySequence, is_native_clobber_safe_excluding,
    is_x86_aarch64_native_clobber_safe_excluding, uses_x86_native_vectors_excluding,
    x86_jit_evex_chunk_insert_memory_sequence, x86_native_replay_feature_requirements,
    x86_native_vector_features_supported_excluding,
    x86_native_vector_uses_avx_ymm16_only_excluding,
};
use crate::lower::X86_64Lowerer;
use rax_smir::ir::ops::{OpKind, SmirOp};
use rax_smir::ir::types::{
    ArchReg, BlockId, FunctionId, OpId, OpWidth, SignExtend, SourceArch, SrcOperand, VReg,
    VecElementType, VecWidth, VirtualId, X86Reg,
};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator, X86InstructionBytes};
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};
use rax_smir::optimize::OptLevel;

mod semantics;

#[cfg(target_arch = "x86_64")]
mod native;

const PC: u64 = 0x7D40;
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct InsertKind {
    name: &'static str,
    opcode: u8,
    elem: VecElementType,
    chunk_width: VecWidth,
}

impl InsertKind {
    const ALL: [Self; 8] = [
        Self::new("VINSERTF32X4", 0x18, VecElementType::F32, VecWidth::V128),
        Self::new("VINSERTF64X2", 0x18, VecElementType::F64, VecWidth::V128),
        Self::new("VINSERTI32X4", 0x38, VecElementType::I32, VecWidth::V128),
        Self::new("VINSERTI64X2", 0x38, VecElementType::I64, VecWidth::V128),
        Self::new("VINSERTF32X8", 0x1A, VecElementType::F32, VecWidth::V256),
        Self::new("VINSERTF64X4", 0x1A, VecElementType::F64, VecWidth::V256),
        Self::new("VINSERTI32X8", 0x3A, VecElementType::I32, VecWidth::V256),
        Self::new("VINSERTI64X4", 0x3A, VecElementType::I64, VecWidth::V256),
    ];

    const fn new(
        name: &'static str,
        opcode: u8,
        elem: VecElementType,
        chunk_width: VecWidth,
    ) -> Self {
        Self {
            name,
            opcode,
            elem,
            chunk_width,
        }
    }

    const fn w(self) -> bool {
        matches!(self.elem, VecElementType::F64 | VecElementType::I64)
    }

    const fn needs_dq(self) -> bool {
        self.w() != matches!(self.chunk_width, VecWidth::V256)
    }

    fn widths(self) -> &'static [VecWidth] {
        match self.chunk_width {
            VecWidth::V128 => &[VecWidth::V256, VecWidth::V512],
            VecWidth::V256 => &[VecWidth::V512],
            _ => unreachable!(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MaskControl {
    None,
    Merge,
    Zero,
}

impl MaskControl {
    const ALL: [Self; 3] = [Self::None, Self::Merge, Self::Zero];

    const fn fields(self) -> (u8, bool) {
        match self {
            Self::None => (0, false),
            Self::Merge => (3, false),
            Self::Zero => (1, true),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChunkInsertMemoryCase {
    kind: InsertKind,
    width: VecWidth,
    destination: u8,
    source1: u8,
    control: MaskControl,
    immediate: u8,
}

impl ChunkInsertMemoryCase {
    const fn ll(self) -> u8 {
        match self.width {
            VecWidth::V256 => 1,
            VecWidth::V512 => 2,
            _ => unreachable!(),
        }
    }

    const fn mask(self) -> u8 {
        self.control.fields().0
    }

    const fn zeroing(self) -> bool {
        self.control.fields().1
    }

    const fn memory_size(self) -> u32 {
        self.kind.chunk_width.bytes()
    }

    fn scratch(self) -> u8 {
        (0..16)
            .find(|candidate| *candidate != self.destination && *candidate != self.source1)
            .expect("two operands leave a low vector scratch")
    }

    fn bytes(self) -> Vec<u8> {
        memory_encoding(self, false)
    }

    fn expected_replay(self) -> Vec<u8> {
        register_encoding(self, self.scratch())
    }
}

fn memory_encoding(case: ChunkInsertMemoryCase, sib: bool) -> Vec<u8> {
    assert!(case.kind.widths().contains(&case.width));
    assert!(case.destination < 32 && case.source1 < 32);
    assert!(case.mask() < 8 && (!case.zeroing() || case.mask() != 0));
    let p0 = 0x63
        | if case.destination & 8 == 0 { 0x80 } else { 0 }
        | if case.destination & 16 == 0 { 0x10 } else { 0 };
    let p1 = (u8::from(case.kind.w()) << 7) | (((!case.source1) & 0x0F) << 3) | 0x05;
    let p2 = (u8::from(case.zeroing()) << 7)
        | (case.ll() << 5)
        | if case.source1 & 16 == 0 { 0x08 } else { 0 }
        | case.mask();
    let mut bytes = vec![
        0x62,
        p0,
        p1,
        p2,
        case.kind.opcode,
        ((case.destination & 7) << 3) | if sib { 4 } else { 2 },
    ];
    if sib {
        bytes.push(0x48); // [RAX + RCX*2]
    }
    bytes.push(case.immediate);
    bytes
}

fn register_encoding(case: ChunkInsertMemoryCase, scratch: u8) -> Vec<u8> {
    assert!(scratch < 16);
    let p0 = 0x43
        | if case.destination & 8 == 0 { 0x80 } else { 0 }
        | if case.destination & 16 == 0 { 0x10 } else { 0 }
        | if scratch & 8 == 0 { 0x20 } else { 0 };
    let p1 = (u8::from(case.kind.w()) << 7) | (((!case.source1) & 0x0F) << 3) | 0x05;
    let p2 = (u8::from(case.zeroing()) << 7)
        | (case.ll() << 5)
        | if case.source1 & 16 == 0 { 0x08 } else { 0 }
        | case.mask();
    vec![
        0x62,
        p0,
        p1,
        p2,
        case.kind.opcode,
        0xC0 | ((case.destination & 7) << 3) | (scratch & 7),
        case.immediate,
    ]
}

fn lift_bytes(bytes: &[u8]) -> SmirFunction {
    let mut lifter = X86_64Lifter::strict();
    let mut context = LiftContext::new(SourceArch::X86_64);
    let result = lifter
        .lift_insn(PC, bytes, &mut context)
        .unwrap_or_else(|error| panic!("{bytes:02X?}: {error:?}"));
    assert_eq!(result.bytes_consumed, bytes.len(), "{bytes:02X?}");
    assert!(matches!(result.control_flow, ControlFlow::Fallthrough));

    let mut block = SmirBlock::new(BlockId(0), PC);
    block.ops = result.ops;
    block.set_terminator(Terminator::return_to(rax_smir::ir::types::VReg::Imm(0)));
    let mut function = SmirFunction::new(FunctionId(0), block.id, PC);
    function.add_block(block);
    function.x86_instruction_bytes.insert(
        (BlockId(0), PC),
        X86InstructionBytes::new(bytes).expect("EVEX chunk-insert provenance"),
    );
    function
}

fn lift_case(case: ChunkInsertMemoryCase) -> SmirFunction {
    lift_bytes(&case.bytes())
}

fn optimize(mut function: SmirFunction, level: OptLevel) -> SmirFunction {
    rax_smir::optimize::optimize_function(&mut function, level);
    function
}

fn virtual_counts(function: &SmirFunction) -> (HashMap<VReg, usize>, HashMap<VReg, usize>) {
    let mut definitions = HashMap::new();
    let mut uses = HashMap::new();
    for op in &function.blocks[0].ops {
        for register in op.kind.dests() {
            if matches!(register, VReg::Virtual(_)) {
                *definitions.entry(register).or_insert(0) += 1;
            }
        }
        for register in op.kind.source_vregs() {
            if matches!(register, VReg::Virtual(_)) {
                *uses.entry(register).or_insert(0) += 1;
            }
        }
    }
    (definitions, uses)
}

fn sequence(
    function: &SmirFunction,
    allow_mem: bool,
) -> Option<X86JitEvexChunkInsertMemorySequence> {
    let (definitions, uses) = virtual_counts(function);
    let index = usize::from(matches!(
        function.blocks[0].ops.first().map(|op| &op.kind),
        Some(OpKind::X86RequireApx)
    ));
    x86_jit_evex_chunk_insert_memory_sequence(
        &function.blocks[0],
        index,
        allow_mem,
        &function.x86_instruction_bytes,
        &definitions,
        &uses,
    )
}

fn lower(function: &SmirFunction, case: ChunkInsertMemoryCase) -> (Vec<u8>, usize) {
    let excluded = HashMap::new();
    assert!(is_native_clobber_safe_excluding(function, &excluded, true));
    assert!(!is_native_clobber_safe_excluding(
        function, &excluded, false
    ));
    assert!(!is_x86_aarch64_native_clobber_safe_excluding(
        function, &excluded
    ));
    assert!(uses_x86_native_vectors_excluding(function, &excluded));
    assert!(!x86_native_vector_uses_avx_ymm16_only_excluding(
        function, &excluded
    ));

    let requirements = x86_native_replay_feature_requirements(function, &excluded);
    assert!(requirements.any, "{case:?}");
    assert!(requirements.needs_avx, "{case:?}");
    assert!(requirements.needs_avx512bw, "{case:?}");
    assert_eq!(
        requirements.needs_avx512vl,
        case.width == VecWidth::V256,
        "{case:?}"
    );
    assert_eq!(
        requirements.needs_avx512dq,
        case.kind.needs_dq(),
        "{case:?}"
    );
    assert!(!requirements.needs_avx512fp16, "{case:?}");
    assert!(!requirements.all_spans_support_avx_ymm16, "{case:?}");
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        x86_native_vector_features_supported_excluding(function, &excluded),
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && (case.width == VecWidth::V512 || std::is_x86_feature_detected!("avx512vl"))
            && (!case.kind.needs_dq() || std::is_x86_feature_detected!("avx512dq")),
        "{case:?}"
    );
    #[cfg(not(target_arch = "x86_64"))]
    assert!(!x86_native_vector_features_supported_excluding(
        function, &excluded
    ));

    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    lowerer.set_preserve_vector_mem_helpers(true);
    lowerer.set_avx_ymm16_vector_state(false);
    lowerer.set_jit_fault_deopt_guards(true);
    let result = lowerer
        .lower_function(function)
        .unwrap_or_else(|error| panic!("{case:?}: chunk-insert lowering: {error:?}"));
    assert!(result.relocations.is_empty(), "{case:?}");
    (
        lowerer.finalize().expect("finalize EVEX chunk insert"),
        result.entry_offset,
    )
}

fn case_immediate(kind: InsertKind, width: VecWidth, destination: u8, source1: u8) -> u8 {
    destination
        .wrapping_mul(17)
        .wrapping_add(source1.wrapping_mul(29))
        .wrapping_add(width.bytes() as u8)
        .wrapping_add(kind.opcode)
        .wrapping_add(u8::from(kind.w()).wrapping_mul(0x5B))
}

fn shape_cases() -> Vec<(InsertKind, VecWidth)> {
    let mut shapes = Vec::new();
    for kind in InsertKind::ALL {
        for &width in kind.widths() {
            shapes.push((kind, width));
        }
    }
    shapes
}

fn all_cases() -> Vec<ChunkInsertMemoryCase> {
    let mut cases = Vec::new();
    for (kind, width) in shape_cases() {
        for (destination, source1) in [(0, 0), (9, 10), (17, 17)] {
            for control in MaskControl::ALL {
                cases.push(ChunkInsertMemoryCase {
                    kind,
                    width,
                    destination,
                    source1,
                    control,
                    immediate: case_immediate(kind, width, destination, source1),
                });
            }
        }
    }
    cases
}

fn assert_rejected(name: &str, function: &SmirFunction) {
    assert!(
        sequence(function, true).is_none(),
        "{name}: exact sequence admitted malformed graph"
    );
    assert!(
        !is_native_clobber_safe_excluding(function, &HashMap::new(), true),
        "{name}: clobber gate admitted malformed graph"
    );
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    lowerer.set_preserve_vector_mem_helpers(true);
    lowerer.set_avx_ymm16_vector_state(false);
    lowerer.set_jit_fault_deopt_guards(true);
    assert!(
        lowerer.lower_function(function).is_err(),
        "{name}: lowerer admitted malformed graph"
    );
}

#[test]
fn rewrites_match_eight_independent_llvm_23_anchors() {
    let anchors: &[(&[u8], &[u8])] = &[
        (
            &[0x62, 0xF3, 0x6D, 0xAA, 0x18, 0x0A, 0xA5],
            &[0x62, 0xF3, 0x6D, 0xAA, 0x18, 0xC8, 0xA5],
        ),
        (
            &[0x62, 0x73, 0xAD, 0x4B, 0x18, 0x0C, 0x24, 0x5A],
            &[0x62, 0x73, 0xAD, 0x4B, 0x18, 0xC8, 0x5A],
        ),
        (
            &[0x62, 0xE3, 0x6D, 0x40, 0x38, 0x0B, 0x4E],
            &[0x62, 0xE3, 0x6D, 0x40, 0x38, 0xC8, 0x4E],
        ),
        (
            &[0x62, 0x63, 0xAD, 0xA1, 0x38, 0x0C, 0x48, 0x1B],
            &[0x62, 0x63, 0xAD, 0xA1, 0x38, 0xC8, 0x1B],
        ),
        (
            &[0x62, 0xF3, 0x6D, 0xCA, 0x1A, 0x0A, 0xFF],
            &[0x62, 0xF3, 0x6D, 0xCA, 0x1A, 0xC8, 0xFF],
        ),
        (
            &[0x62, 0x73, 0xAD, 0x4B, 0x1A, 0x0C, 0x24, 0x5A],
            &[0x62, 0x73, 0xAD, 0x4B, 0x1A, 0xC8, 0x5A],
        ),
        (
            &[0x62, 0xE3, 0x6D, 0x40, 0x3A, 0x0B, 0x4E],
            &[0x62, 0xE3, 0x6D, 0x40, 0x3A, 0xC8, 0x4E],
        ),
        (
            &[0x62, 0x63, 0xAD, 0xC1, 0x3A, 0x0C, 0x48, 0x1B],
            &[0x62, 0x63, 0xAD, 0xC1, 0x3A, 0xC8, 0x1B],
        ),
    ];
    for (memory, expected) in anchors {
        let classified = X86InstructionBytes::new(memory)
            .unwrap()
            .evex_chunk_insert_memory_encoding()
            .unwrap_or_else(|| panic!("{memory:02X?}"));
        assert_eq!(
            classified.register_instruction.as_slice(),
            *expected,
            "{memory:02X?}"
        );
    }
}

#[test]
fn classifier_exhausts_131072_opcode_w_ll_b_pp_and_length_cells() {
    let base = ChunkInsertMemoryCase {
        kind: InsertKind::ALL[0],
        width: VecWidth::V256,
        destination: 1,
        source1: 2,
        control: MaskControl::Merge,
        immediate: 0xA5,
    };
    let canonical = base.bytes();
    let mut cells = 0usize;
    let mut accepted = 0usize;
    for opcode in u8::MIN..=u8::MAX {
        for w in [false, true] {
            for ll in 0u8..4 {
                for b in [false, true] {
                    for pp in 0u8..4 {
                        for variant in 0u8..8 {
                            let mut bytes = canonical.clone();
                            bytes[2] = (bytes[2] & !0x83) | (u8::from(w) << 7) | pp;
                            bytes[3] = (bytes[3] & !0x70) | (ll << 5) | (u8::from(b) << 4);
                            bytes[4] = opcode;
                            match variant {
                                0 => {}
                                1 => {
                                    bytes.pop();
                                }
                                2 => bytes.push(0),
                                3 => bytes.extend_from_slice(&[0, 1]),
                                4 => bytes[5] |= 0xC0,
                                5 => {
                                    bytes[5] = (bytes[5] & 0x38) | 0x42;
                                }
                                6 => {
                                    bytes[5] = (bytes[5] & 0x38) | 0x42;
                                    bytes.insert(6, 0x7F);
                                }
                                7 => {
                                    bytes[5] = (bytes[5] & 0x38) | 0x82;
                                    bytes.splice(6..6, 0x1122_3344u32.to_le_bytes());
                                }
                                _ => unreachable!(),
                            }
                            let actual = X86InstructionBytes::new(&bytes)
                                .and_then(|instruction| {
                                    instruction.evex_chunk_insert_memory_encoding()
                                })
                                .is_some();
                            let operation = matches!(opcode, 0x18 | 0x1A | 0x38 | 0x3A);
                            let chunk256 = matches!(opcode, 0x1A | 0x3A);
                            let legal_ll = if chunk256 {
                                ll == 2
                            } else {
                                matches!(ll, 1 | 2)
                            };
                            let expected = operation
                                && legal_ll
                                && !b
                                && pp == 1
                                && matches!(variant, 0 | 6 | 7);
                            assert_eq!(actual, expected, "{bytes:02X?}");
                            cells += 1;
                            accepted += usize::from(actual);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(cells, 131_072);
    assert_eq!(accepted, 36);
}

#[test]
fn classifier_exhausts_737280_operand_mask_and_apx_cells() {
    let mut accepted = 0usize;
    for (kind, width) in shape_cases() {
        for destination in 0u8..32 {
            for source1 in 0u8..32 {
                for mask in 0u8..8 {
                    for zeroing in [false, true] {
                        if zeroing && mask == 0 {
                            continue;
                        }
                        let case = ChunkInsertMemoryCase {
                            kind,
                            width,
                            destination,
                            source1,
                            control: MaskControl::None,
                            immediate: case_immediate(kind, width, destination, source1),
                        };
                        let mut canonical = memory_encoding(case, true);
                        canonical[3] = (canonical[3] & !0x87) | mask | (u8::from(zeroing) << 7);
                        for base_high in [false, true] {
                            for index_high in [false, true] {
                                let mut bytes = canonical.clone();
                                bytes[1] |= u8::from(base_high) << 3;
                                if index_high {
                                    bytes[2] &= !0x04;
                                }
                                let encoding = X86InstructionBytes::new(&bytes)
                                    .unwrap()
                                    .evex_chunk_insert_memory_encoding()
                                    .unwrap_or_else(|| panic!("{bytes:02X?}"));
                                assert_eq!(encoding.width, width, "{bytes:02X?}");
                                assert_eq!(encoding.chunk_width, kind.chunk_width, "{bytes:02X?}");
                                assert_eq!(encoding.elem, kind.elem, "{bytes:02X?}");
                                assert_eq!(encoding.destination, destination, "{bytes:02X?}");
                                assert_eq!(encoding.source1, source1, "{bytes:02X?}");
                                assert_eq!(encoding.writemask, (mask != 0).then_some(mask));
                                assert_eq!(encoding.zeroing, zeroing);
                                assert_eq!(encoding.immediate, case.immediate);
                                assert_eq!(encoding.memory_size, case.memory_size());
                                assert_eq!(encoding.needs_avx512vl, width == VecWidth::V256);
                                assert_eq!(encoding.needs_avx512dq, kind.needs_dq());
                                assert_ne!(encoding.scratch, destination);
                                assert_ne!(encoding.scratch, source1);
                                let mut expected = case.expected_replay();
                                expected[3] =
                                    (expected[3] & !0x87) | mask | (u8::from(zeroing) << 7);
                                assert_eq!(encoding.register_instruction.as_slice(), expected);
                                accepted += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(accepted, 737_280);
}

#[test]
fn classifier_preserves_all_9216_imm8_semantic_cells() {
    let mut accepted = 0usize;
    for (kind, width) in shape_cases() {
        for control in MaskControl::ALL {
            for immediate in u8::MIN..=u8::MAX {
                let case = ChunkInsertMemoryCase {
                    kind,
                    width,
                    destination: 25,
                    source1: 26,
                    control,
                    immediate,
                };
                let encoding = X86InstructionBytes::new(&case.bytes())
                    .unwrap()
                    .evex_chunk_insert_memory_encoding()
                    .unwrap_or_else(|| panic!("{case:?}"));
                assert_eq!(encoding.immediate, immediate);
                assert_eq!(
                    encoding.register_instruction.as_slice().last(),
                    Some(&immediate)
                );
                accepted += 1;
            }
        }
    }
    assert_eq!(accepted, 12 * 3 * 256);
}

#[test]
fn classifier_rejects_reserved_nonowned_and_trailing_shapes() {
    let case = ChunkInsertMemoryCase {
        kind: InsertKind::ALL[0],
        width: VecWidth::V256,
        destination: 1,
        source1: 2,
        control: MaskControl::Merge,
        immediate: 0x4E,
    };
    let valid = case.bytes();
    let mut malformed = vec![valid[..valid.len() - 1].to_vec()];
    let mut trailing = valid.clone();
    trailing.push(0);
    malformed.push(trailing);
    let mut register = valid.clone();
    register[5] |= 0xC0;
    malformed.push(register);
    for (index, mask) in [(1, 0x01), (2, 0x01), (4, 0x01)] {
        let mut bytes = valid.clone();
        bytes[index] ^= mask;
        malformed.push(bytes);
    }
    let mut broadcast = valid.clone();
    broadcast[3] |= 0x10;
    malformed.push(broadcast);
    let mut ll128 = valid.clone();
    ll128[3] &= !0x60;
    malformed.push(ll128);
    let mut reserved_ll = valid.clone();
    reserved_ll[3] |= 0x60;
    malformed.push(reserved_ll);
    let mut zero_k0 = valid.clone();
    zero_k0[3] = (zero_k0[3] & !7) | 0x80;
    malformed.push(zero_k0);
    let mut forbidden_legacy = valid.clone();
    forbidden_legacy.insert(0, 0x66);
    malformed.push(forbidden_legacy);
    for bytes in malformed {
        assert!(
            X86InstructionBytes::new(&bytes)
                .unwrap()
                .evex_chunk_insert_memory_encoding()
                .is_none(),
            "{bytes:02X?}"
        );
    }
    for prefix in [0x26, 0x2E, 0x36, 0x3E, 0x64, 0x65, 0x67] {
        let mut bytes = vec![prefix];
        bytes.extend_from_slice(&valid);
        assert!(
            X86InstructionBytes::new(&bytes)
                .unwrap()
                .evex_chunk_insert_memory_encoding()
                .is_some(),
            "{bytes:02X?}"
        );
    }
}

#[test]
fn all_108_memory_cells_optimize_admit_and_lower_exactly() {
    let cases = all_cases();
    assert_eq!(cases.len(), 108);
    let mut lowerings = 0usize;
    for case in cases {
        for level in LEVELS {
            let function = optimize(lift_case(case), level);
            let exact = sequence(&function, true)
                .unwrap_or_else(|| panic!("{level:?} {case:?}: {:#?}", function.blocks[0].ops));
            assert_eq!(exact.encoding.width, case.width);
            assert_eq!(exact.encoding.chunk_width, case.kind.chunk_width);
            assert_eq!(exact.encoding.elem, case.kind.elem);
            assert_eq!(exact.encoding.destination, case.destination);
            assert_eq!(exact.encoding.source1, case.source1);
            assert_eq!(
                exact.encoding.writemask,
                (case.mask() != 0).then_some(case.mask())
            );
            assert_eq!(exact.encoding.zeroing, case.zeroing());
            assert_eq!(exact.encoding.immediate, case.immediate);
            assert_eq!(exact.encoding.memory_size, case.memory_size());
            assert_eq!(exact.consumed, function.blocks[0].ops.len());

            let (code, _) = lower(&function, case);
            let expected = case.expected_replay();
            assert!(
                code.windows(expected.len())
                    .any(|window| window == expected),
                "{level:?} {case:?}: missing {expected:02X?} in {} bytes",
                code.len()
            );
            lowerings += 1;
        }
    }
    assert_eq!(lowerings, 108 * LEVELS.len());
}

#[test]
fn e6nf_graphs_retain_one_unconditional_exact_tuple_access() {
    for case in all_cases() {
        for level in LEVELS {
            let function = optimize(lift_case(case), level);
            let loads: Vec<_> = function.blocks[0]
                .ops
                .iter()
                .filter_map(|op| match op.kind {
                    OpKind::VLoad { width, .. } => Some(width),
                    _ => None,
                })
                .collect();
            let scalar = function.blocks[0]
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Load { .. }))
                .count();
            let predicated = function.blocks[0]
                .ops
                .iter()
                .filter(|op| matches!(op.kind, OpKind::PredLoad { .. }))
                .count();
            assert_eq!(loads, [case.kind.chunk_width], "{level:?} {case:?}");
            assert_eq!((scalar, predicated), (0, 0), "{level:?} {case:?}");
        }
    }
}

#[test]
fn sequence_fails_closed_for_provenance_immediate_graph_ssa_and_frontier_mutations() {
    let case = ChunkInsertMemoryCase {
        kind: InsertKind::ALL[3],
        width: VecWidth::V512,
        destination: 9,
        source1: 10,
        control: MaskControl::Zero,
        immediate: 0xA5,
    };
    let function = optimize(lift_case(case), OptLevel::O2);
    assert!(sequence(&function, false).is_none());
    let mut mutations = Vec::<(&str, SmirFunction)>::new();

    let mut missing_provenance = function.clone();
    missing_provenance.x86_instruction_bytes.clear();
    mutations.push(("missing provenance", missing_provenance));

    let mut wrong_immediate = function.clone();
    let mut bytes = case.bytes();
    *bytes.last_mut().unwrap() ^= 0x01;
    wrong_immediate
        .x86_instruction_bytes
        .insert((BlockId(0), PC), X86InstructionBytes::new(&bytes).unwrap());
    mutations.push(("immediate provenance", wrong_immediate));

    let mut spurious_apx = function.clone();
    spurious_apx.blocks[0]
        .ops
        .insert(0, SmirOp::new(OpId(0xFFF0), PC, OpKind::X86RequireApx));
    mutations.push(("spurious APX guard", spurious_apx));

    let mut wrong_width = function.clone();
    let load = wrong_width.blocks[0]
        .ops
        .iter_mut()
        .find(|op| matches!(op.kind, OpKind::VLoad { .. }))
        .unwrap();
    if let OpKind::VLoad { width, .. } = &mut load.kind {
        *width = VecWidth::V256;
    }
    mutations.push(("tuple width", wrong_width));

    let mut wrong_seed = function.clone();
    let seed = wrong_seed.blocks[0]
        .ops
        .iter_mut()
        .find(|op| matches!(op.kind, OpKind::VAnd { .. }))
        .unwrap();
    if let OpKind::VAnd { src2, .. } = &mut seed.kind {
        *src2 = VReg::Arch(ArchReg::X86(X86Reg::Zmm(11)));
    }
    mutations.push(("source1 seed", wrong_seed));

    let mut wrong_extract = function.clone();
    let extract = wrong_extract.blocks[0]
        .ops
        .iter_mut()
        .find(|op| matches!(op.kind, OpKind::VExtractLane { .. }))
        .unwrap();
    if let OpKind::VExtractLane { lane, sign, .. } = &mut extract.kind {
        *lane = lane.wrapping_add(1);
        *sign = SignExtend::Sign;
    }
    mutations.push(("source tuple lane", wrong_extract));

    let mut wrong_insert = function.clone();
    let insert = wrong_insert.blocks[0]
        .ops
        .iter_mut()
        .find(|op| matches!(op.kind, OpKind::VInsertLane { .. }))
        .unwrap();
    if let OpKind::VInsertLane { lane, .. } = &mut insert.kind {
        *lane = lane.wrapping_add(1);
    }
    mutations.push(("immediate-selected destination lane", wrong_insert));

    let mut escaped_raw = function.clone();
    let raw = escaped_raw.blocks[0]
        .ops
        .iter()
        .find_map(|op| match op.kind {
            OpKind::VInsertLane { dst, .. } if matches!(dst, VReg::Virtual(_)) => Some(dst),
            _ => None,
        })
        .unwrap();
    escaped_raw.blocks[0].ops.push(SmirOp::new(
        OpId(0xFFF1),
        PC + 1,
        OpKind::VMov {
            dst: VReg::Virtual(VirtualId(0xFFF1)),
            src: raw,
            width: case.width,
        },
    ));
    mutations.push(("escaped raw vector", escaped_raw));

    let mut wrong_commit = function.clone();
    let commit = wrong_commit.blocks[0]
        .ops
        .iter_mut()
        .find(|op| {
            matches!(
                op.kind,
                OpKind::VInsertLane {
                    dst: VReg::Arch(_),
                    ..
                }
            )
        })
        .unwrap();
    if let OpKind::VInsertLane { dst, .. } = &mut commit.kind {
        *dst = VReg::Arch(ArchReg::X86(X86Reg::Zmm(19)));
    }
    mutations.push(("destination commit", wrong_commit));

    let mut same_pc_tail = function.clone();
    same_pc_tail.blocks[0].ops.push(SmirOp::new(
        OpId(0xFFF2),
        PC,
        OpKind::Mov {
            dst: VReg::Virtual(VirtualId(0xFFF2)),
            src: SrcOperand::Imm(0),
            width: OpWidth::W64,
        },
    ));
    mutations.push(("same-PC tail", same_pc_tail));

    for (name, mutation) in mutations {
        assert_rejected(name, &mutation);
    }
}

#[test]
fn segment_addr32_sib_displacements_rip_and_apx_addresses_admit_and_lower() {
    for kind in [InsertKind::ALL[0], InsertKind::ALL[4]] {
        let case = ChunkInsertMemoryCase {
            kind,
            width: VecWidth::V512,
            destination: 25,
            source1: 26,
            control: MaskControl::Zero,
            immediate: 0x5A,
        };
        let direct = case.bytes();
        let sib = memory_encoding(case, true);
        let mut disp8 = direct.clone();
        disp8[5] = (disp8[5] & 0x38) | 0x42;
        disp8.insert(6, 0xFE);
        let mut disp32 = direct.clone();
        disp32[5] = (disp32[5] & 0x38) | 0x82;
        disp32.splice(6..6, 0x1122_3344u32.to_le_bytes());
        let mut rip = direct.clone();
        rip[5] = (rip[5] & 0x38) | 0x05;
        rip.splice(6..6, 0x20u32.to_le_bytes());
        let mut fs_addr32_sib = sib.clone();
        fs_addr32_sib.insert(0, 0x67);
        fs_addr32_sib.insert(0, 0x64);

        for (name, bytes) in [
            ("direct", direct),
            ("SIB", sib.clone()),
            ("disp8", disp8),
            ("disp32", disp32),
            ("RIP-relative", rip),
            ("FS addr32 SIB", fs_addr32_sib),
        ] {
            let base = lift_bytes(&bytes);
            for level in LEVELS {
                let function = optimize(base.clone(), level);
                sequence(&function, true).unwrap_or_else(|| {
                    panic!(
                        "{name} {level:?} {bytes:02X?}: {:#?}",
                        function.blocks[0].ops
                    )
                });
                lower(&function, case);
            }
        }

        // Extended-EVEX B4/X4 select R16/R17 only for helper address
        // evaluation. Exact replay clears both extensions and retains the
        // dynamic APX guard before the unconditional E6NF access.
        let mut apx = sib;
        apx[1] |= 0x08;
        apx[2] &= !0x04;
        let base = lift_bytes(&apx);
        for level in LEVELS {
            let function = optimize(base.clone(), level);
            assert!(matches!(
                function.blocks[0].ops.first().map(|op| &op.kind),
                Some(OpKind::X86RequireApx)
            ));
            sequence(&function, true).unwrap_or_else(|| panic!("{level:?} {apx:02X?}"));
            lower(&function, case);
        }
        let mut missing_guard = optimize(base, OptLevel::O2);
        missing_guard.blocks[0].ops.remove(0);
        assert_rejected("APX address without its dynamic guard", &missing_guard);
    }
}

#[test]
fn unmasked_commit_and_avx_only_bridge_fail_closed() {
    let case = ChunkInsertMemoryCase {
        kind: InsertKind::ALL[0],
        width: VecWidth::V512,
        destination: 17,
        source1: 18,
        control: MaskControl::None,
        immediate: 0x4E,
    };
    let function = optimize(lift_case(case), OptLevel::O2);
    let mut wrong_commit = function.clone();
    let commit = wrong_commit.blocks[0]
        .ops
        .iter_mut()
        .rfind(|op| matches!(op.kind, OpKind::VMov { .. }))
        .unwrap();
    if let OpKind::VMov { dst, .. } = &mut commit.kind {
        *dst = VReg::Arch(ArchReg::X86(X86Reg::Zmm(19)));
    }
    assert_rejected("unmasked destination commit", &wrong_commit);

    for (kind, width) in shape_cases() {
        let case = ChunkInsertMemoryCase {
            kind,
            width,
            control: MaskControl::Zero,
            ..case
        };
        let function = optimize(lift_case(case), OptLevel::O2);
        let mut lowerer = X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        lowerer.set_preserve_vector_mem_helpers(true);
        lowerer.set_avx_ymm16_vector_state(true);
        let error = lowerer
            .lower_function(&function)
            .expect_err("AVX-only bridge must reject EVEX chunk insert");
        assert!(format!("{error:?}").contains("AVX-only vector bridge"));
    }
}
