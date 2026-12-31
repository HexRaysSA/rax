//! Vector instructions that use the host address of their memory operand.

use std::collections::{HashMap, HashSet};

use super::*;
use crate::SmirLowerer;
use crate::lower::X86VectorFrame;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::BlockId;
use rax_smir::ir::{SmirBlock, X86InstructionBytes};

const PC: u64 = 0x1000;

/// Lower one instruction with memory helpers and a YMM16 state.
fn lower(bytes: &[u8]) -> (Vec<u8>, usize) {
    lower_with(bytes, false)
}

/// As [`lower`]. The code transfers its vector registers itself with `framed`.
fn lower_with(bytes: &[u8], framed: bool) -> (Vec<u8>, usize) {
    lower_in(bytes, framed, false)
}

/// As [`lower_with`]. With `lends`, the instruction is in a region that lends the
/// registers of the guest which it does not name to its probes. Two more
/// instructions behind it do not execute.
fn lower_in(bytes: &[u8], framed: bool, lends: bool) -> (Vec<u8>, usize) {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_sse_alignment_checks(true);
    let mut context = LiftContext::new(SourceArch::X86_64);
    let lifted = lifter
        .lift_insn(PC, bytes, &mut context)
        .unwrap_or_else(|error| panic!("lift {bytes:02X?}: {error:?}"));
    assert_eq!(lifted.bytes_consumed, bytes.len(), "{bytes:02X?}");

    let mut block = SmirBlock::new(BlockId(0), PC);
    block.ops = lifted.ops;
    block.set_terminator(Terminator::Return { values: vec![] });
    let mut function = SmirFunction::new(FunctionId(0), block.id, PC);
    let instruction = X86InstructionBytes::new(bytes).expect("an x86 instruction");
    let copies = if lends { 3 } else { 1 };
    for id in (0..copies).map(BlockId) {
        let mut copy = block.clone();
        copy.id = id;
        function.add_block(copy);
        function.x86_instruction_bytes.insert((id, PC), instruction);
    }

    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_mem_helpers(true);
    lowerer.set_preserve_vector_mem_helpers(true);
    lowerer.set_avx_ymm16_vector_state(true);
    lowerer.set_borrowed_registers(lends);
    if framed {
        let is_scalar = |kind: &OpKind| matches!(kind, OpKind::Load { .. } | OpKind::Store { .. });
        let (exits, split_blocks) = (HashMap::new(), HashSet::new());
        let frame = X86VectorFrame::of(&function, &exits, &split_blocks, is_scalar, false);
        lowerer.set_vector_frame(Some(frame.expect("a frame")));
    }
    let result = lowerer
        .lower_function(&function)
        .unwrap_or_else(|error| panic!("lower {bytes:02X?}: {error:?}"));
    assert!(result.relocations.is_empty());
    (lowerer.finalize().expect("finalize"), result.entry_offset)
}

fn contains(code: &[u8], sequence: &[u8]) -> bool {
    code.windows(sequence.len()).any(|bytes| bytes == sequence)
}

#[test]
fn the_instruction_runs_with_the_host_address() {
    let cases: [(&[u8], &[u8]); 6] = [
        // addsd xmm1, [rbx+8]
        (&[0xF2, 0x0F, 0x58, 0x4B, 0x08], &[0xF2, 0x0F, 0x58, 0x0E]),
        // comisd xmm9, [r12]
        (
            &[0x66, 0x45, 0x0F, 0x2F, 0x0C, 0x24],
            &[0x66, 0x44, 0x0F, 0x2F, 0x0E],
        ),
        // vaddpd ymm1, ymm2, [r8+r9]
        (
            &[0xC4, 0x81, 0x6D, 0x58, 0x0C, 0x08],
            &[0xC4, 0xE1, 0x6D, 0x58, 0x0E],
        ),
        // vextracti128 [rbx], ymm1, 1
        (
            &[0xC4, 0xE3, 0x7D, 0x39, 0x0B, 0x01],
            &[0xC4, 0xE3, 0x7D, 0x39, 0x0E, 0x01],
        ),
        // vcvttsd2si r9, [rbx]
        (
            &[0xC4, 0x61, 0xFB, 0x2C, 0x0B],
            &[0xC4, 0x61, 0xFB, 0x2C, 0x0E],
        ),
        // vcvttsd2si rsi, [rbx], which computes in RAX
        (
            &[0xC4, 0xE1, 0xFB, 0x2C, 0x33],
            &[0xC4, 0xE1, 0xFB, 0x2C, 0x06],
        ),
    ];
    for (bytes, with_rsi) in cases {
        let (code, _) = lower(bytes);
        assert!(contains(&code, with_rsi), "{bytes:02X?}: {code:02X?}");

        let _borrowed = crate::lower::BorrowedOperands::new();
        let (code, _) = lower(bytes);
        assert!(!contains(&code, with_rsi), "{bytes:02X?}: {code:02X?}");
    }
}

#[cfg(target_arch = "x86_64")]
mod execution {
    use super::*;
    use crate::admission::{ExecMem, GuestRegs, X86_VECTOR_STATE_INACTIVE, X86_VECTOR_STATE_YMM16};

    /// Linear address of the only mapped page.
    const PAGE: u64 = 0x7654_3000;
    /// Offset of the operand in that page.
    const OPERAND: usize = 0x40;
    /// CF, PF, AF, ZF, SF and OF.
    const STATUS: u64 = 0x8D5;
    /// Contents of `vector_scratch` that no instruction produces.
    const UNUSED: [u64; 8] = [0x5AC2_A5C2_5AC2_A5C2; 8];

    #[repr(C, align(4096))]
    struct Memory {
        words: [u64; 512],
        accesses: u32,
    }

    extern "C" fn load(
        state: *mut GuestRegs,
        address: u64,
        register: u32,
        size: u32,
        clear: u32,
    ) -> u64 {
        // SAFETY: the test passes its own live state, and `ctx` points to the
        // memory of the test. Nothing else borrows either of them meanwhile.
        let (state, memory) = unsafe { (&mut *state, &mut *((*state).ctx as *mut Memory)) };
        memory.accesses += 1;
        let first = (address - PAGE) as usize / 8;
        let words = (size as usize).div_ceil(8);
        if register != crate::X86_JIT_VECTOR_SCRATCH_INDEX || clear == 0 {
            return 0;
        }
        state.vector_scratch = [0; 8];
        state.vector_scratch[..words].copy_from_slice(&memory.words[first..first + words]);
        1
    }

    extern "C" fn store(state: *mut GuestRegs, address: u64, register: u32, size: u32) -> u64 {
        // SAFETY: as in `load`.
        let (state, memory) = unsafe { (&mut *state, &mut *((*state).ctx as *mut Memory)) };
        memory.accesses += 1;
        let first = (address - PAGE) as usize / 8;
        let words = size as usize / 8;
        if register != crate::X86_JIT_VECTOR_SCRATCH_INDEX {
            return 0;
        }
        if size == 4 {
            const LOW: u64 = 0xFFFF_FFFF;
            let word = &mut memory.words[first];
            *word = *word & !LOW | state.vector_scratch[0] & LOW;
            return 1;
        }
        memory.words[first..first + words].copy_from_slice(&state.vector_scratch[..words]);
        1
    }

    /// What an instruction changes.
    #[derive(Clone, Copy)]
    enum Change {
        Vector(usize, [u64; 8]),
        Register(usize, u64),
        Flags(u64),
        Operand([u64; 2]),
    }

    /// How an instruction gets its operands.
    #[derive(Clone, Copy, Debug)]
    struct Access {
        /// The lookup of the linear address succeeds.
        mapped: bool,
        /// A register that the instruction does not name carries the operand.
        borrowed: bool,
        /// The code transfers the vector registers that the instruction names.
        framed: bool,
        /// The address is 8 bytes too high for an operand of 16.
        misaligned: bool,
    }

    fn cases() -> [(&'static str, &'static [u8], Change); 11] {
        let bits = f64::to_bits;
        // ADDSD keeps the rest of its destination, and a VEX instruction clears
        // the part above its vector length.
        let sum = |high: [u64; 3]| [bits(3.75), high[0], high[1], high[2], 0, 0, 0, 0];
        [
            (
                "addsd xmm1, [rbx]",
                &[0xF2, 0x0F, 0x58, 0x0B],
                Change::Vector(1, sum([bits(8.0), bits(16.0), bits(32.0)])),
            ),
            (
                "vaddsd xmm3, xmm1, [rbx]",
                &[0xC5, 0xF3, 0x58, 0x1B],
                Change::Vector(3, sum([bits(8.0), 0, 0])),
            ),
            (
                "vaddpd ymm9, ymm1, [rbx]",
                &[0xC5, 0x75, 0x58, 0x0B],
                Change::Vector(9, sum([bits(6.0), bits(16.5), bits(32.25)])),
            ),
            (
                "comisd xmm1, [rbx]",
                &[0x66, 0x0F, 0x2F, 0x0B],
                Change::Flags(0x01), // below
            ),
            (
                "vptest xmm1, [rbx]",
                &[0xC4, 0xE2, 0x79, 0x17, 0x0B],
                Change::Flags(0x00),
            ),
            (
                "cvttsd2si rax, [rbx]",
                &[0xF2, 0x48, 0x0F, 0x2C, 0x03],
                Change::Register(0, 2),
            ),
            (
                "cvttsd2si rsp, [rbx]",
                &[0xF2, 0x48, 0x0F, 0x2C, 0x23],
                Change::Register(4, 2),
            ),
            (
                "cvttsd2si rbp, [rbx]",
                &[0xF2, 0x48, 0x0F, 0x2C, 0x2B],
                Change::Register(5, 2),
            ),
            (
                "vcvttsd2si rsi, [rbx]",
                &[0xC4, 0xE1, 0xFB, 0x2C, 0x33],
                Change::Register(6, 2),
            ),
            (
                "vcvttsd2si r9d, [rbx]",
                &[0xC5, 0x7B, 0x2C, 0x0B],
                Change::Register(9, 2),
            ),
            (
                "vextractf128 [rbx], ymm1, 1",
                &[0xC4, 0xE3, 0x7D, 0x19, 0x0B, 0x01],
                Change::Operand([bits(16.0), bits(32.0)]),
            ),
        ]
    }

    fn run_cases(borrowed: bool, framed: bool) {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        for (what, bytes, change) in cases() {
            run_case(what, bytes, change, borrowed, framed);
        }
    }

    fn run_case(what: &str, bytes: &[u8], change: Change, borrowed: bool, framed: bool) {
        let (code, entry) = lower_with(bytes, framed);
        let exec = ExecMem::new(&code).expect("executable memory");
        for mapped in [true, false] {
            let access = Access {
                mapped,
                borrowed,
                framed,
                misaligned: false,
            };
            run(what, &exec, entry, access, change);
        }
    }

    /// Moves of registers, and instructions that need an aligned operand.
    fn moves() -> [(&'static str, &'static [u8], Change); 9] {
        let bits = f64::to_bits;
        let (first, second) = (bits(2.25), bits(-2.0));
        let quarter = [first, second, bits(0.5), bits(0.25), 0, 0, 0, 0];
        let low = first & !0xFFFF_FFFF | 9;
        [
            (
                "movups xmm2, [rbx]",
                &[0x0F, 0x10, 0x13],
                Change::Vector(2, [first, second, 2, 2, 0, 0, 0, 0]),
            ),
            (
                "movapd xmm9, [rbx]",
                &[0x66, 0x44, 0x0F, 0x28, 0x0B],
                Change::Vector(9, [first, second, 9, 9, 0, 0, 0, 0]),
            ),
            (
                "vmovupd ymm9, [rbx]",
                &[0xC5, 0x7D, 0x10, 0x0B],
                Change::Vector(9, quarter),
            ),
            (
                "movsd xmm1, [rbx]",
                &[0xF2, 0x0F, 0x10, 0x0B],
                Change::Vector(1, [first, 0, bits(16.0), bits(32.0), 0, 0, 0, 0]),
            ),
            (
                "mulpd xmm1, [rbx]",
                &[0x66, 0x0F, 0x59, 0x0B],
                Change::Vector(
                    1,
                    [bits(3.375), bits(-16.0), bits(16.0), bits(32.0), 0, 0, 0, 0],
                ),
            ),
            (
                "movaps [rbx], xmm1",
                &[0x0F, 0x29, 0x0B],
                Change::Operand([bits(1.5), bits(8.0)]),
            ),
            (
                "movupd [rbx], xmm9",
                &[0x66, 0x44, 0x0F, 0x11, 0x0B],
                Change::Operand([9, 9]),
            ),
            (
                "movsd [rbx], xmm1",
                &[0xF2, 0x0F, 0x11, 0x0B],
                Change::Operand([bits(1.5), second]),
            ),
            (
                "movss [rbx], xmm9",
                &[0xF3, 0x44, 0x0F, 0x11, 0x0B],
                Change::Operand([low, second]),
            ),
        ]
    }

    /// The probe and the state pointer have registers that the region does not
    /// use, so the instruction needs no frame. A misaligned operand leaves in
    /// front of the instruction.
    #[test]
    fn a_region_with_lent_registers_needs_no_frame() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        for (what, bytes, change) in cases().into_iter().chain(moves()) {
            let (code, entry) = lower_in(bytes, false, true);
            let exec = ExecMem::new(&code).expect("executable memory");
            let is_test = what.starts_with("vptest");
            // PUSH RAX; PUSH RSI; PUSH RDI; LAHF
            let old_frame = [0x50, 0x56, 0x57, 0x9F];
            assert_eq!(contains(&code, &old_frame), is_test, "{what}");
            let needs_alignment = ["movapd", "movaps", "mulpd"]
                .iter()
                .any(|name| what.starts_with(name));
            for (mapped, misaligned) in [(true, false), (false, false), (true, true), (false, true)]
            {
                if misaligned && !needs_alignment {
                    continue;
                }
                let access = Access {
                    mapped,
                    borrowed: false,
                    framed: false,
                    misaligned,
                };
                run(what, &exec, entry, access, change);
            }
        }
    }

    #[test]
    fn a_hit_needs_neither_a_helper_nor_the_scratch_slot() {
        run_cases(false, false);
    }

    /// The registers of the host have no guest value at the entry, and the state
    /// keeps the value of each register that the instruction does not name.
    #[cfg(not(windows))]
    #[test]
    fn a_vector_frame_transfers_the_registers_of_the_instruction() {
        run_cases(false, true);
        let _borrowed = crate::lower::BorrowedOperands::new();
        run_cases(true, true);
    }

    /// The conversion writes its result to a register that the instruction does not
    /// name. A frame does not load that register, so the host has no guest value in
    /// it.
    #[test]
    fn a_converting_store_keeps_the_register_that_it_borrows() {
        if !std::is_x86_feature_detected!("f16c") {
            return;
        }
        // The upper halves of 1.5, 8.0, 16.0 and 32.0 are 1.9375, 2.5, 2.75 and 3.0
        // in single precision.
        let halves = Change::Operand([0x4100_0000_3FC0_0000, 0x4200_0000_4180_0000]);
        let bytes = [0xC4, 0xE3, 0x7D, 0x1D, 0x0B, 0x00];
        for framed in [false, cfg!(not(windows))] {
            run_case("vcvtps2ph [rbx], ymm1, 0", &bytes, halves, true, framed);
        }
    }

    fn run(what: &str, exec: &ExecMem, entry: usize, access: Access, change: Change) {
        let what = format!("{what}, {access:?}");
        let mapped = access.mapped;
        let mut memory = Box::new(Memory {
            words: std::array::from_fn(|index| index as u64),
            accesses: 0,
        });
        let first = OPERAND / 8;
        let operand = [2.25f64, -2.0, 0.5, 0.25].map(f64::to_bits);
        memory.words[first..first + 4].copy_from_slice(&operand);
        // One entry holds a tag and the distance to the host address.
        let mut table = vec![[u64::MAX, 0]; 1024];
        if mapped {
            let host = memory.words.as_mut_ptr() as u64;
            table[(PAGE >> 12) as usize & 0x3FF] = [PAGE, host.wrapping_sub(PAGE)];
        }

        let mut state = GuestRegs {
            gpr: std::array::from_fn(|index| 0xF00D_0000_0000_0000 | index as u64),
            rflags: 2 | STATUS,
            exit_pc: 0x55,
            mxcsr: 0x1F80,
            vector_active: if access.framed {
                X86_VECTOR_STATE_INACTIVE
            } else {
                X86_VECTOR_STATE_YMM16
            },
            vector_scratch: UNUSED,
            ctx: &mut *memory as *mut Memory as u64,
            jit_read_tlb: table.as_ptr() as u64,
            jit_write_tlb: table.as_ptr() as u64,
            vec_load_fn: load as usize as u64,
            vec_store_fn: store as usize as u64,
            ..GuestRegs::default()
        };
        state.gpr[3] = PAGE + OPERAND as u64 + 8 * u64::from(access.misaligned);
        for register in 0..16 {
            state.zmm[register][..4].fill(register as u64);
        }
        state.zmm[1][..4].copy_from_slice(&[1.5f64, 8.0, 16.0, 32.0].map(f64::to_bits));

        let mut expected = state;
        let mut words = memory.words;
        match change {
            _ if access.misaligned => {}
            Change::Vector(register, value) => expected.zmm[register] = value,
            Change::Register(register, value) => expected.gpr[register] = value,
            Change::Flags(flags) => expected.rflags = 2 | flags,
            Change::Operand(value) => words[first..first + 2].copy_from_slice(&value),
        }

        exec.run(entry, &mut state);

        // The instruction has completed, or the region has left in front of it.
        let exit_pc = if access.misaligned { PC } else { 0x55 };
        assert_eq!(state.exit_pc, exit_pc, "{what}: exit");
        let calls = u32::from(!mapped && !access.misaligned);
        assert_eq!(memory.accesses, calls, "{what}: helper calls");
        let direct = (mapped || access.misaligned) && !access.borrowed;
        assert_eq!(state.vector_scratch == UNUSED, direct, "{what}: scratch");
        assert_eq!(state.gpr, expected.gpr, "{what}");
        assert_eq!(state.rflags, expected.rflags, "{what}");
        assert_eq!(state.zmm, expected.zmm, "{what}");
        assert!(memory.words == words, "{what}: memory");
    }
}
