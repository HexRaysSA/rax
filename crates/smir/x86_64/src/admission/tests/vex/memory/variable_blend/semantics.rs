//! Independent variable-blend model and native helper-boundary differential.

use super::*;

fn words_to_bytes(words: [u64; 8]) -> [u8; 64] {
    let mut bytes = [0; 64];
    for (chunk, word) in bytes.chunks_exact_mut(8).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn bytes_to_words(bytes: [u8; 64]) -> [u64; 8] {
    std::array::from_fn(|index| {
        u64::from_le_bytes(bytes[index * 8..index * 8 + 8].try_into().unwrap())
    })
}

fn memory_vector(ordinal: usize) -> [u64; 8] {
    let mut memory = [0u8; 64];
    for (index, byte) in memory.iter_mut().enumerate() {
        *byte = 0x2Du8
            .wrapping_add((ordinal as u8).wrapping_mul(0x1D))
            .wrapping_add((index as u8).wrapping_mul(11));
    }
    bytes_to_words(memory)
}

fn mask_vector(case: BlendMemoryCase, ordinal: usize) -> [u64; 8] {
    let mut mask = [0u8; 64];
    let element_bytes = case.blend.element().bytes() as usize;
    let lanes = 64 / element_bytes;
    for lane in 0..lanes {
        let start = lane * element_bytes;
        for byte in 0..element_bytes {
            mask[start + byte] = 0x15u8
                .wrapping_add((ordinal as u8).wrapping_mul(0x23))
                .wrapping_add((lane as u8).wrapping_mul(0x11))
                .wrapping_add(byte as u8);
        }
        let negative = (lane + ordinal + usize::from(case.ignored_low)) % 3 != 1;
        let sign_byte = start + element_bytes - 1;
        mask[sign_byte] = (mask[sign_byte] & 0x7F) | if negative { 0x80 } else { 0 };
    }
    bytes_to_words(mask)
}

/// Select raw element bits from memory when the signed mask element is
/// negative and from source 1 otherwise. The mask is tested only through its
/// element most-significant bit. Bytes above the VEX vector length are zeroed.
fn architectural_destination(
    case: BlendMemoryCase,
    source1: [u64; 8],
    memory: [u64; 8],
    mask: [u64; 8],
) -> [u64; 8] {
    let source1 = words_to_bytes(source1);
    let memory = words_to_bytes(memory);
    let mask = words_to_bytes(mask);
    let mut destination = [0u8; 64];
    let element_bytes = case.blend.element().bytes() as usize;
    let lanes = case.width.bytes() as usize / element_bytes;
    for lane in 0..lanes {
        let start = lane * element_bytes;
        let sign_byte = start + element_bytes - 1;
        let source = if mask[sign_byte] & 0x80 != 0 {
            &memory
        } else {
            &source1
        };
        destination[start..start + element_bytes]
            .copy_from_slice(&source[start..start + element_bytes]);
    }
    bytes_to_words(destination)
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Debug)]
struct VectorMemoryContext {
    value: [u64; 8],
    ok: u64,
    calls: u64,
    last_addr: u64,
    last_index: u32,
    last_size: u32,
    last_zero_upper: u32,
}

#[cfg(target_arch = "x86_64")]
extern "C" fn vector_load_helper(
    state: *mut GuestRegs,
    addr: u64,
    destination: u32,
    size: u32,
    zero_upper: u32,
) -> u64 {
    let state = unsafe { &mut *state };
    let context = unsafe { &mut *(state.ctx as *mut VectorMemoryContext) };
    context.calls += 1;
    context.last_addr = addr;
    context.last_index = destination;
    context.last_size = size;
    context.last_zero_upper = zero_upper;
    if context.ok == 0
        || destination != crate::X86_JIT_VECTOR_SCRATCH_INDEX
        || !matches!(size, 16 | 32)
    {
        return 0;
    }
    let mut value = if zero_upper != 0 {
        [0; 8]
    } else {
        state.vector_scratch
    };
    value[..(size / 8) as usize].copy_from_slice(&context.value[..(size / 8) as usize]);
    state.vector_scratch = value;
    1
}

#[cfg(target_arch = "x86_64")]
fn full_guest_regs(case: BlendMemoryCase, ordinal: usize) -> GuestRegs {
    let mut registers = GuestRegs {
        gpr: std::array::from_fn(|index| {
            0x1003u64
                .wrapping_add((index as u64) * 0x101)
                .wrapping_add((ordinal as u64) * 0x10)
        }),
        rflags: 0x2 | (((ordinal as u64).wrapping_mul(0x145)) & 0x8D5),
        exit_pc: 0xAAAA_BBBB_CCCC_DDDD,
        k: std::array::from_fn(|index| 0x0102_0304_0506_0708u64.rotate_left((index * 7) as u32)),
        vector_active: X86_VECTOR_STATE_YMM16,
        mxcsr: 0x1F80 | ((ordinal as u32) & 0x3F),
        vector_scratch: [0xCCDD_EEFF_0011_2233; 8],
        ..GuestRegs::default()
    };
    for (index, value) in registers.zmm.iter_mut().enumerate() {
        *value = std::array::from_fn(|word| {
            0xF0E1_D2C3_B4A5_9687u64.rotate_left((index * 11 + word * 5) as u32)
                ^ (index as u64).wrapping_mul(0x1111_2222_3333_4444)
                ^ (word as u64).wrapping_mul(0x0102_0408_1020_4081)
                ^ (ordinal as u64).wrapping_mul(0x0F1E_2D3C_4B5A_6978)
        });
    }
    registers.zmm[usize::from(case.mask)] = mask_vector(case, ordinal);
    registers.gpr[usize::from(case.base)] = 0x2003 + ((ordinal & 0x0F) as u64) * 0x40;
    registers
}

#[cfg(target_arch = "x86_64")]
fn expected_success(
    mut registers: GuestRegs,
    case: BlendMemoryCase,
    memory: [u64; 8],
) -> GuestRegs {
    let source1 = registers.zmm[usize::from(case.source1)];
    let mask = registers.zmm[usize::from(case.mask)];
    registers.zmm[usize::from(case.destination)] =
        architectural_destination(case, source1, memory, mask);
    let words = (case.width.bytes() / 8) as usize;
    registers.vector_scratch =
        std::array::from_fn(|word| if word < words { memory[word] } else { 0 });
    registers
}

#[cfg(target_arch = "x86_64")]
fn assert_interpreter_matches(
    function: &SmirFunction,
    initial: &GuestRegs,
    expected: &GuestRegs,
    memory_value: [u64; 8],
    address: u64,
    case: BlendMemoryCase,
    level: OptLevel,
) {
    use rax_smir::ir::flags::MaterializedFlags;
    use rax_smir::ir::memory::FlatMemory;
    use rax_smir_interpreter::context::{ArchRegState, ExitReason, SmirContext};
    use rax_smir_interpreter::interpret::{BlockResult, SmirInterpreter};

    let mut context = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(x86) = &mut context.arch_regs {
        x86.gpr = initial.gpr;
        for (index, value) in initial.zmm.iter().enumerate() {
            x86.xmm[index][..8].copy_from_slice(value);
        }
        x86.k = initial.k;
        x86.rflags = initial.rflags;
        x86.mxcsr = initial.mxcsr;
    }
    context.flags.materialized = MaterializedFlags::from_rflags(initial.rflags);
    context.flags.lazy = None;
    let mut memory = FlatMemory::new(0x10000);
    let memory_bytes = words_to_bytes(memory_value);
    memory.load(
        address as usize,
        &memory_bytes[..case.width.bytes() as usize],
    );
    let result =
        SmirInterpreter::new().execute_block(&mut context, &mut memory, &function.blocks[0]);
    assert!(
        matches!(result, BlockResult::Exit(ExitReason::Return { .. })),
        "{level:?} {case:?}: {result:?}"
    );

    let ArchRegState::X86_64(x86) = &context.arch_regs else {
        unreachable!()
    };
    assert_eq!(x86.gpr, expected.gpr, "{level:?} {case:?}: GPRs");
    for (index, value) in expected.zmm.iter().enumerate() {
        assert_eq!(
            &x86.xmm[index][..8],
            value,
            "{level:?} {case:?}: ZMM{index}"
        );
    }
    assert_eq!(x86.k, expected.k, "{level:?} {case:?}: masks");
    assert_eq!(x86.rflags, expected.rflags, "{level:?} {case:?}: RFLAGS");
    assert_eq!(x86.mxcsr, expected.mxcsr, "{level:?} {case:?}: MXCSR");
}

#[cfg(target_arch = "x86_64")]
#[test]
fn native_blends_match_independent_model_interpreter_aliases_and_precise_faults() {
    use crate::admission::ExecMem;

    if !std::is_x86_feature_detected!("avx") {
        eprintln!("skipping native VEX variable-blend memory differential: host lacks AVX");
        return;
    }

    let avx2 = std::is_x86_feature_detected!("avx2");
    let cases = semantic_cases()
        .into_iter()
        .filter(|case| avx2 || !case.blend.needs_avx2(case.width))
        .collect::<Vec<_>>();
    let expected_executions = cases.len() * DIFFERENTIAL_LEVELS.len();
    let mut successes = 0usize;
    let mut faults = 0usize;
    for (ordinal, case) in cases.into_iter().enumerate() {
        for level in DIFFERENTIAL_LEVELS {
            let function = optimize(lift_case(case), level);
            let (code, entry, _) = lower(&function, case);
            let exec =
                ExecMem::new(&code).unwrap_or_else(|error| panic!("{level:?} {case:?}: {error:?}"));
            let memory_value = memory_vector(ordinal);

            let mut context = VectorMemoryContext {
                value: memory_value,
                ok: 1,
                calls: 0,
                last_addr: 0,
                last_index: 0,
                last_size: 0,
                last_zero_upper: 0,
            };
            let mut registers = full_guest_regs(case, ordinal);
            let address = registers.gpr[usize::from(case.base)].wrapping_add(DISP as u64);
            registers.ctx = (&mut context as *mut VectorMemoryContext) as u64;
            registers.vec_load_fn = vector_load_helper as usize as u64;
            let initial = registers;
            let mut expected = expected_success(registers, case, memory_value);

            exec.run(entry, &mut registers);
            expected.host_mxcsr = registers.host_mxcsr;
            assert_eq!(registers, expected, "{level:?} {case:?}: success");
            assert_eq!(context.calls, 1, "{level:?} {case:?}");
            assert_eq!(context.last_addr, address, "{level:?} {case:?}");
            assert_eq!(
                context.last_index,
                crate::X86_JIT_VECTOR_SCRATCH_INDEX,
                "{level:?} {case:?}"
            );
            assert_eq!(context.last_size, case.width.bytes(), "{level:?} {case:?}");
            assert_eq!(context.last_zero_upper, 1, "{level:?} {case:?}");
            assert_interpreter_matches(
                &function,
                &initial,
                &expected,
                memory_value,
                address,
                case,
                level,
            );
            successes += 1;

            let fault_ordinal = ordinal ^ 0x55;
            let memory_value = memory_vector(fault_ordinal);
            let mut context = VectorMemoryContext {
                value: memory_value,
                ok: 0,
                calls: 0,
                last_addr: 0,
                last_index: 0,
                last_size: 0,
                last_zero_upper: 0,
            };
            let mut registers = full_guest_regs(case, fault_ordinal);
            let address = registers.gpr[usize::from(case.base)].wrapping_add(DISP as u64);
            registers.ctx = (&mut context as *mut VectorMemoryContext) as u64;
            registers.vec_load_fn = vector_load_helper as usize as u64;
            let mut expected = registers;
            expected.exit_pc = PC;

            exec.run(entry, &mut registers);
            expected.host_mxcsr = registers.host_mxcsr;
            assert_eq!(registers, expected, "{level:?} {case:?}: fault");
            assert_eq!(context.calls, 1, "fault {level:?} {case:?}");
            assert_eq!(context.last_addr, address, "fault {level:?} {case:?}");
            assert_eq!(
                context.last_index,
                crate::X86_JIT_VECTOR_SCRATCH_INDEX,
                "fault {level:?} {case:?}"
            );
            assert_eq!(
                context.last_size,
                case.width.bytes(),
                "fault {level:?} {case:?}"
            );
            assert_eq!(context.last_zero_upper, 1, "fault {level:?} {case:?}");
            faults += 1;
        }
    }

    assert!(expected_executions > 0);
    assert_eq!(successes, expected_executions);
    assert_eq!(faults, expected_executions);
    eprintln!(
        "executed {successes} successful and {faults} faulting native VEX variable-blend memory cases"
    );
}
