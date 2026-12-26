//! Code that a region contains once and all of its uses share.

use super::*;
use crate::SmirLowerer;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{MemWidth, SignExtend};

/// Above 4 GiB, so that both halves of an exit address matter.
const PC: u64 = 0x7_0000_1000;

fn gpr(index: u8) -> VReg {
    VReg::Arch(ArchReg::X86(X86Reg::gpr(index)))
}

fn at(base: u8, offset: i64) -> Address {
    Address::BaseOffset {
        base: gpr(base),
        offset,
        disp_size: DispSize::Auto,
    }
}

/// `mov rax, [rbx]`, `mov [rcx+8], rax`, `mov r9, [r13+10h]` and
/// `mov [rsi], r9`, one byte apart.
fn four_accesses() -> SmirFunction {
    let load = |dst, addr| OpKind::Load {
        dst: gpr(dst),
        addr,
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    let store = |src, addr| OpKind::Store {
        src: gpr(src),
        addr,
        width: MemWidth::B8,
    };
    let mut builder = FunctionBuilder::new(FunctionId(0), PC);
    builder.push_op(PC, load(0, at(3, 0)));
    builder.push_op(PC + 1, store(0, at(1, 8)));
    builder.push_op(PC + 2, load(9, at(13, 0x10)));
    builder.push_op(PC + 3, store(9, at(6, 0)));
    builder.set_terminator(Terminator::Return { values: vec![] });
    builder.finish()
}

fn lower(function: &SmirFunction, inline: bool) -> (Vec<u8>, usize) {
    let mut lowerer = X86_64Lowerer::new();
    lowerer.set_inline_shared_code(inline);
    lowerer.set_mem_helpers(true);
    let result = lowerer
        .lower_function(function)
        .expect("lower four accesses");
    assert!(result.relocations.is_empty());
    (lowerer.finalize().expect("finalize"), result.entry_offset)
}

fn count(code: &[u8], sequence: &[u8]) -> usize {
    code.windows(sequence.len())
        .filter(|window| *window == sequence)
        .count()
}

#[test]
fn a_region_contains_each_register_transfer_once() {
    // `mov r14, [rcx+70h]; mov r15, [rcx+78h]; mov rcx, [rcx+8]` ends a reload,
    // and `mov [rax+70h], r14; mov [rax+78h], r15` ends a spill.
    const RELOAD: [u8; 12] = [
        0x4C, 0x8B, 0x71, 0x70, 0x4C, 0x8B, 0x79, 0x78, 0x48, 0x8B, 0x49, 0x08,
    ];
    const SPILL: [u8; 8] = [0x4C, 0x89, 0x70, 0x70, 0x4C, 0x89, 0x78, 0x78];

    let function = four_accesses();
    let (inline, _) = lower(&function, true);
    let (shared, _) = lower(&function, false);
    // Each access reloads behind its helper call and in its fault exit.
    assert_eq!(count(&inline, &RELOAD), 8);
    assert_eq!(count(&inline, &SPILL), 4);
    // The shared helper call saves only what the helper can change.
    assert_eq!(count(&shared, &RELOAD), 0);
    assert_eq!(count(&shared, &SPILL), 0);
    assert!(
        shared.len() * 2 < inline.len(),
        "{} and {} bytes",
        shared.len(),
        inline.len()
    );
}

#[test]
fn code_outside_a_function_contains_its_sequences() {
    let mut lowerer = X86_64Lowerer::new();
    lowerer.emit_native_exit(PC);
    let code = lowerer.code.data();
    // There is nothing behind the code that a jump could go to.
    assert_eq!(code.last(), Some(&0xC3), "{code:02X?}");
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod native {
    use super::*;
    use crate::admission::{ExecMem, GuestRegs};

    /// Memory of 256 bytes at address 0 that refuses one access.
    struct Memory {
        words: [u64; 32],
        accesses: usize,
        refused: usize,
    }

    #[repr(C)]
    struct Loaded {
        value: u64,
        ok: u64,
    }

    extern "C" fn load(memory: *mut Memory, addr: u64, size: u64) -> Loaded {
        // SAFETY: the state holds a pointer to a live `Memory` that nothing
        // else uses while the region runs.
        let memory = unsafe { &mut *memory };
        assert_eq!(size, 8);
        memory.accesses += 1;
        Loaded {
            value: memory.words[addr as usize / 8],
            ok: u64::from(memory.accesses != memory.refused),
        }
    }

    extern "C" fn store(memory: *mut Memory, addr: u64, value: u64, size: u64) -> u64 {
        // SAFETY: as in `load`.
        let memory = unsafe { &mut *memory };
        assert_eq!(size, 8);
        memory.accesses += 1;
        if memory.accesses == memory.refused {
            return 0;
        }
        memory.words[addr as usize / 8] = value;
        1
    }

    #[test]
    fn every_access_leaves_the_region_at_its_own_instruction() {
        const FLAGS: u64 = 0x8D5;
        let (code, entry) = lower(&four_accesses(), false);
        let exec = ExecMem::new(&code).expect("executable memory");
        for refused in 0..=4 {
            let mut memory = Memory {
                words: std::array::from_fn(|index| 0x0101_0101_0101_0101 * (index as u64 + 1)),
                accesses: 0,
                refused,
            };
            let mut words = memory.words;
            let mut state = GuestRegs::default();
            state.gpr = std::array::from_fn(|index| 0xF00D_0000_0000_0000 | index as u64);
            for (register, address) in [(3, 0x20), (1, 0x40), (13, 0x60), (6, 0xA0)] {
                state.gpr[register] = address;
            }
            state.rflags = 2 | FLAGS;
            state.exit_pc = 0x55;
            state.ctx = (&mut memory as *mut Memory) as u64;
            state.load_fn = load as usize as u64;
            state.store_fn = store as usize as u64;

            // The instructions in front of the refused access have completed.
            let mut gpr = state.gpr;
            let completed = if refused == 0 { 4 } else { refused - 1 };
            if completed > 0 {
                gpr[0] = words[4];
            }
            if completed > 1 {
                words[9] = gpr[0];
            }
            if completed > 2 {
                gpr[9] = words[14];
            }
            if completed > 3 {
                words[20] = gpr[9];
            }
            let exit_pc = match refused {
                0 => 0x55,
                refused => PC + refused as u64 - 1,
            };

            exec.run(entry, &mut state);

            assert_eq!(state.gpr, gpr, "access {refused} refused");
            assert_eq!(memory.words, words, "access {refused} refused");
            assert_eq!(state.rflags & FLAGS, FLAGS, "access {refused} refused");
            assert_eq!(state.exit_pc, exit_pc, "access {refused} refused");
        }
    }
}
