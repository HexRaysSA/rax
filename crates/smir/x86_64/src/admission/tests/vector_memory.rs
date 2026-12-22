//! Vector load callback, source operands and interpreter reference shared by the
//! VEX and EVEX memory replay tests.

use super::*;
use rax_smir::ir::SmirFunction;

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Debug)]
pub(super) struct VectorMemoryContext {
    pub(super) value: [u64; 8],
    pub(super) ok: u64,
    pub(super) calls: u64,
    pub(super) last_addr: u64,
    pub(super) last_index: u32,
    pub(super) last_size: u32,
    pub(super) last_zero_upper: u32,
}

#[cfg(target_arch = "x86_64")]
pub(super) extern "C" fn vector_load_helper(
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
        || !matches!(size, 16 | 32 | 64)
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

pub(super) fn role_vector(w: bool, data_case: usize, role: usize) -> [u64; 8] {
    const F32: [[[u32; 4]; 3]; 4] = [
        [
            [0x3F80_0000, 0xC000_0000, 0x4040_0000, 0xC080_0000],
            [0x4000_0000, 0x4040_0000, 0xC080_0000, 0xC0A0_0000],
            [0x4120_0000, 0x4130_0000, 0xC140_0000, 0xC150_0000],
        ],
        [
            [0x3F80_0001, 0x3F7F_FFFF, 0x3F80_0000, 0xBF80_0000],
            [0xBF80_0000, 0x3F80_0000, 0x3380_0000, 0xB380_0000],
            [0x3F7F_FFFF, 0x3F80_0001, 0x3F80_0000, 0x3F80_0000],
        ],
        [
            [0x7FC0_0011, 0x7F80_0001, 0, 0x7F80_0000],
            [0x7FC0_0022, 0x3F80_0000, 0xFF80_0000, 0],
            [0x7FC0_0033, 0x4000_0000, 0x7F80_0000, 0x7F80_0000],
        ],
        [
            [0x0080_0000, 0x7F7F_FFFF, 1, 0x8000_0000],
            [0, 0, 1, 0],
            [0x3F00_0000, 0x4000_0000, 0x3F80_0000, 0x8000_0000],
        ],
    ];
    const F64: [[[u64; 4]; 3]; 4] = [
        [
            [
                0x3FF0_0000_0000_0000,
                0xC000_0000_0000_0000,
                0x4008_0000_0000_0000,
                0xC010_0000_0000_0000,
            ],
            [
                0x4000_0000_0000_0000,
                0x4008_0000_0000_0000,
                0xC010_0000_0000_0000,
                0xC014_0000_0000_0000,
            ],
            [
                0x4024_0000_0000_0000,
                0x4026_0000_0000_0000,
                0xC028_0000_0000_0000,
                0xC02A_0000_0000_0000,
            ],
        ],
        [
            [
                0x3FF0_0000_0000_0001,
                0x3FEF_FFFF_FFFF_FFFF,
                0x3FF0_0000_0000_0000,
                0xBFF0_0000_0000_0000,
            ],
            [
                0xBFF0_0000_0000_0000,
                0x3FF0_0000_0000_0000,
                0x3CA0_0000_0000_0000,
                0xBCA0_0000_0000_0000,
            ],
            [
                0x3FEF_FFFF_FFFF_FFFF,
                0x3FF0_0000_0000_0001,
                0x3FF0_0000_0000_0000,
                0x3FF0_0000_0000_0000,
            ],
        ],
        [
            [
                0x7FF8_0000_0000_0011,
                0x7FF0_0000_0000_0001,
                0,
                0x7FF0_0000_0000_0000,
            ],
            [
                0x7FF8_0000_0000_0022,
                0x3FF0_0000_0000_0000,
                0xFFF0_0000_0000_0000,
                0,
            ],
            [
                0x7FF8_0000_0000_0033,
                0x4000_0000_0000_0000,
                0x7FF0_0000_0000_0000,
                0x7FF0_0000_0000_0000,
            ],
        ],
        [
            [0x0010_0000_0000_0000, 0x7FEF_FFFF_FFFF_FFFF, 1, 1 << 63],
            [0, 0, 1, 0],
            [
                0x3FE0_0000_0000_0000,
                0x4000_0000_0000_0000,
                0x3FF0_0000_0000_0000,
                1 << 63,
            ],
        ],
    ];

    let mut bytes = [0xA5; 64];
    if w {
        for lane in 0..8 {
            bytes[lane * 8..lane * 8 + 8]
                .copy_from_slice(&F64[data_case % F64.len()][role][lane & 3].to_le_bytes());
        }
    } else {
        for lane in 0..16 {
            bytes[lane * 4..lane * 4 + 4]
                .copy_from_slice(&F32[data_case % F32.len()][role][lane & 3].to_le_bytes());
        }
    }
    std::array::from_fn(|word| {
        u64::from_le_bytes(bytes[word * 8..word * 8 + 8].try_into().unwrap())
    })
}

fn source_bytes(source: [u64; 8]) -> [u8; 64] {
    let mut bytes = [0; 64];
    for (chunk, word) in bytes.chunks_exact_mut(8).zip(source) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

pub(super) fn interpreter_success(
    function: &SmirFunction,
    initial: &GuestRegs,
    source: [u64; 8],
    address: u64,
    width: VecWidth,
) -> GuestRegs {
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
        x86.fs_base = initial.fs_base;
        x86.gs_base = initial.gs_base;
        x86.apx_enabled = true;
    }
    context.flags.materialized = MaterializedFlags::from_rflags(initial.rflags);
    context.flags.lazy = None;
    let mut memory = FlatMemory::new(0x10000);
    let bytes = source_bytes(source);
    memory.load(address as usize, &bytes[..width.bytes() as usize]);
    let result =
        SmirInterpreter::new().execute_block(&mut context, &mut memory, &function.blocks[0]);
    assert!(matches!(
        result,
        BlockResult::Exit(ExitReason::Return { .. })
    ));

    let ArchRegState::X86_64(x86) = &context.arch_regs else {
        unreachable!()
    };
    let mut expected = *initial;
    expected.gpr = x86.gpr;
    for (index, value) in x86.xmm.iter().enumerate() {
        expected.zmm[index].copy_from_slice(&value[..8]);
    }
    expected.k = x86.k;
    expected.rflags = x86.rflags;
    expected.mxcsr = x86.mxcsr;
    let words = (width.bytes() / 8) as usize;
    expected.vector_scratch =
        std::array::from_fn(|word| if word < words { source[word] } else { 0 });
    expected
}
