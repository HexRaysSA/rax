//! LDR (literal): direct execution, SMIR interpretation and lowered code on
//! either host, with fast-TLB hits, callbacks and refused accesses.
//!
//! The literal's address is relative to the load, not to the block that
//! contains it, so every program puts an instruction before the load.
//! Expected results follow `aarch64_memory_literal_simdfp` and
//! `aarch64_memory_literal_general` in
//! `docs/architecture/arm/asl/arm_instrs.asl`.

use rax::isa::arm::common::memory::ArmMemory;
use rax::smir::ir::memory::FlatMemory as SmirFlatMemory;

use super::{
    AArch64Config, BlockResult, CODE_ADDR, ExitReason, FlatMemory, MEMORY_SIZE, OptLevel,
    ProgramState, execute_direct, execute_direct_in, initial_state, interpret_smir, lift_program,
    optimize_function, program_bytes,
};

const BEFORE: u32 = 0x9100_0529; // add x9, x9, #1
const AFTER: u32 = 0x9100_054a; // add x10, x10, #1
const LOAD_PC: u64 = CODE_ADDR + 4;
const PAGE_BYTES: u64 = 0x1000;

struct LiteralLoad {
    /// The encoding with a zero offset and Rt = 0.
    word: u32,
    name: &'static str,
    bytes: usize,
    destination: Destination,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Destination {
    Vector,
    General,
    GeneralSigned,
}

const LOADS: &[LiteralLoad] = &[
    LiteralLoad {
        word: 0x5c00_0000,
        name: "ldr dt",
        bytes: 8,
        destination: Destination::Vector,
    },
    LiteralLoad {
        word: 0x9c00_0000,
        name: "ldr qt",
        bytes: 16,
        destination: Destination::Vector,
    },
    LiteralLoad {
        word: 0x1800_0000,
        name: "ldr wt",
        bytes: 4,
        destination: Destination::General,
    },
    LiteralLoad {
        word: 0x5800_0000,
        name: "ldr xt",
        bytes: 8,
        destination: Destination::General,
    },
    LiteralLoad {
        word: 0x9800_0000,
        name: "ldrsw xt",
        bytes: 4,
        destination: Destination::GeneralSigned,
    },
];

/// Offsets from the load: its own block, the first literal behind the code,
/// both sides of a page end, page crossings by 4, 8 and 12 bytes, and the
/// lowest and a distant address of the memory.
const OFFSETS: &[i64] = &[
    -4,
    8,
    0xfec,
    0xff0,
    0xff4,
    0xff8,
    0xffc,
    -(LOAD_PC as i64),
    0x7000,
];

fn literal_address(offset: i64) -> u64 {
    LOAD_PC.wrapping_add_signed(offset)
}

fn program(load: &LiteralLoad, rt: u32, offset: i64) -> [u32; 3] {
    let imm19 = ((offset >> 2) as u32) & 0x7_ffff;
    [BEFORE, load.word | (imm19 << 5) | rt, AFTER]
}

/// Memory with distinct bytes, which hold the program at its address.
fn memory_image(program: &[u32]) -> Vec<u8> {
    let mut image: Vec<_> = (0..MEMORY_SIZE as u64)
        .map(|address| (address.wrapping_mul(0x9e37_79b9) >> 11) as u8)
        .collect();
    let code = program_bytes(program);
    image[CODE_ADDR as usize..][..code.len()].copy_from_slice(&code);
    image
}

fn before_load(rt: usize) -> ProgramState {
    let mut state = initial_state(0x8123_abcd_4567_fedc);
    state.v[rt] = [u64::MAX; 2];
    if rt < 31 && !matches!(rt, 9 | 10) {
        state.x[rt] = u64::MAX;
    }
    state
}

fn after_first_instruction(initial: &ProgramState) -> ProgramState {
    let mut state = initial.clone();
    state.x[9] = state.x[9].wrapping_add(1);
    state
}

fn expected(
    load: &LiteralLoad,
    rt: usize,
    offset: i64,
    image: &[u8],
    initial: &ProgramState,
) -> ProgramState {
    let mut state = after_first_instruction(initial);
    let address = literal_address(offset) as usize;
    let mut bytes = [0; 16];
    bytes[..load.bytes].copy_from_slice(&image[address..][..load.bytes]);
    let value = u128::from_le_bytes(bytes);
    let low = value as u64;
    match load.destination {
        Destination::Vector => state.v[rt] = [low, (value >> 64) as u64],
        _ if rt == 31 => {}
        Destination::General => state.x[rt] = low,
        Destination::GeneralSigned => state.x[rt] = i64::from(low as i32) as u64,
    }
    state.x[10] = state.x[10].wrapping_add(1);
    state
}

/// Calls `check` for every form, destination and offset.
fn for_each_load(offsets: &[i64], mut check: impl FnMut(&LiteralLoad, u32, i64, &str)) {
    for load in LOADS {
        for rt in [0, 1, 18, 28, 30, 31] {
            for &offset in offsets {
                let case = format!("{}, t={rt}, offset {offset:#x}", load.name);
                check(load, rt, offset, &case);
            }
        }
    }
}

#[test]
fn literal_loads_use_the_address_of_the_load_itself() {
    for_each_load(OFFSETS, |load, rt, offset, case| {
        let program = program(load, rt, offset);
        let image = memory_image(&program);
        let initial = before_load(rt as usize);
        let expected = expected(load, rt as usize, offset, &image, &initial);

        let mut memory = FlatMemory::new(0, MEMORY_SIZE);
        memory.write(0, &image).unwrap();
        assert_eq!(
            execute_direct_in(memory, AArch64Config::default(), &program, &initial),
            expected,
            "{case}: direct execution"
        );
        let function = lift_program(&program);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut optimized = function.clone();
            optimize_function(&mut optimized, level);
            let mut memory = SmirFlatMemory::new(MEMORY_SIZE);
            memory.load(0, &image);
            let (exit, state) = interpret_smir(&optimized, &initial, &mut memory);
            assert!(
                matches!(exit, BlockResult::Exit(ExitReason::Return { .. })),
                "{case}: SMIR {level:?} exit {exit:?}"
            );
            assert_eq!(state, expected, "{case}: SMIR {level:?}");
        }
    });
}

#[test]
fn a_faulting_literal_load_keeps_its_destination() {
    // The literal starts behind the end of this memory, or crosses it.
    const LIMIT: usize = 0x2000;
    let offset = LIMIT as i64 - LOAD_PC as i64;
    for_each_load(&[offset, offset - 4], |load, rt, offset, case| {
        if literal_address(offset) as usize + load.bytes <= LIMIT {
            return;
        }
        let program = program(load, rt, offset);
        let initial = before_load(rt as usize);
        let function = lift_program(&program);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut optimized = function.clone();
            optimize_function(&mut optimized, level);
            let mut memory = SmirFlatMemory::new(LIMIT);
            memory.load(0, &memory_image(&program)[..LIMIT]);
            let (exit, state) = interpret_smir(&optimized, &initial, &mut memory);
            assert!(
                matches!(
                    exit,
                    BlockResult::Exit(ExitReason::MemoryFault { write: false, .. })
                ),
                "{case}: SMIR {level:?} exit {exit:?}"
            );
            let expected = after_first_instruction(&initial);
            assert_eq!(state, expected, "{case}: SMIR {level:?}");
        }
    });
}

#[test]
fn direct_execution_agrees_when_the_literal_is_code() {
    // The word behind the load is the literal of a load with offset 4.
    let program = [BEFORE, 0x1800_0020, AFTER];
    let mut expected = initial_state(0x8123_abcd_4567_fedc);
    let initial = expected.clone();
    expected.x[0] = AFTER.into();
    expected.x[9] = expected.x[9].wrapping_add(1);
    expected.x[10] = expected.x[10].wrapping_add(1);
    assert_eq!(execute_direct(&program, &initial), expected);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
mod native {
    use rax::smir::lower::runtime::{
        A64_FAST_TLB_SIZE, A64FastTlbEntry, A64LoadRet, Aarch64GuestRegs,
    };

    use super::super::native_host::NativeCode;
    use super::super::{native_registers, program_state};
    use super::*;

    /// Guest memory behind the callbacks, which count their calls.
    struct CallbackMemory {
        image: Vec<u8>,
        refuse: bool,
        calls: u32,
    }

    impl CallbackMemory {
        fn read(&mut self, address: u64, size: usize) -> Option<[u8; 16]> {
            self.calls += 1;
            if self.refuse {
                return None;
            }
            let start = usize::try_from(address).ok()?;
            let source = self.image.get(start..start.checked_add(size)?)?;
            let mut bytes = [0; 16];
            bytes[..size].copy_from_slice(source);
            Some(bytes)
        }
    }

    unsafe extern "C" fn load(ctx: u64, address: u64, size: u32, signed: u32) -> A64LoadRet {
        // SAFETY: `run` installs an exclusively borrowed `CallbackMemory` that
        // outlives the synchronous native call.
        let memory = unsafe { &mut *(ctx as *mut CallbackMemory) };
        let Some(bytes) = memory.read(address, size as usize) else {
            return A64LoadRet { value: 0, ok: 0 };
        };
        let value = u128::from_le_bytes(bytes) as u64;
        let value = if signed != 0 && size == 4 {
            i64::from(value as i32) as u64
        } else {
            value
        };
        A64LoadRet { value, ok: 1 }
    }

    unsafe extern "C" fn load_vector(
        state: *mut Aarch64GuestRegs,
        address: u64,
        index: u32,
        size: u32,
    ) -> u64 {
        // SAFETY: native code passes the live state that `run` installed, whose
        // context is the `CallbackMemory` described above.
        let (state, memory) = unsafe {
            let state = &mut *state;
            let memory = &mut *(state.ctx as *mut CallbackMemory);
            (state, memory)
        };
        let Some(bytes) = memory.read(address, size as usize) else {
            return 0;
        };
        let value = u128::from_le_bytes(bytes);
        let slot = 2 * index as usize;
        state.v[slot] = value as u64;
        state.v[slot + 1] = (value >> 64) as u64;
        1
    }

    /// Runs the code with `tlb` as the read TLB, or without one.
    fn run(
        code: &NativeCode,
        initial: &ProgramState,
        memory: &mut CallbackMemory,
        tlb: Option<&[A64FastTlbEntry]>,
    ) -> Aarch64GuestRegs {
        let mut registers = native_registers(initial);
        registers.pc = CODE_ADDR;
        registers.ctx = std::ptr::from_mut(memory) as u64;
        registers.load_fn = load as *const () as u64;
        registers.vec_load_fn = load_vector as *const () as u64;
        registers.read_tlb_ptr = tlb.map_or(0, |entries| entries.as_ptr() as u64);
        code.run(&mut registers);
        registers
    }

    /// A TLB with a valid entry for every page of the image.
    fn warm_tlb(image: &[u8]) -> Vec<A64FastTlbEntry> {
        let host_addend = image.as_ptr() as u64;
        (0..A64_FAST_TLB_SIZE as u64)
            .map(|page| {
                if page * PAGE_BYTES < image.len() as u64 {
                    A64FastTlbEntry {
                        vpage_tag: page * PAGE_BYTES,
                        host_addend,
                    }
                } else {
                    A64FastTlbEntry::INVALID
                }
            })
            .collect()
    }

    #[test]
    fn literal_loads_hit_and_miss_the_inline_tlb_in_native_code() {
        let cold = vec![A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE];
        for_each_load(OFFSETS, |load, rt, offset, case| {
            let program = program(load, rt, offset);
            let image = memory_image(&program);
            let initial = before_load(rt as usize);
            let expected = expected(load, rt as usize, offset, &image, &initial);
            let warm = warm_tlb(&image);
            let in_page = literal_address(offset) % PAGE_BYTES;
            let crosses = in_page + load.bytes as u64 > PAGE_BYTES;
            // An x86-64 host makes an access of 16 bytes itself if the TLB has both of
            // its pages. An AArch64 host does that in linked regions, and this is none.
            let uses_both_pages = cfg!(target_arch = "x86_64") && load.bytes == 16;
            let calls_if_warm = u32::from(crosses && !uses_both_pages);

            let function = lift_program(&program);
            for level in [OptLevel::O0, OptLevel::O2] {
                let mut optimized = function.clone();
                optimize_function(&mut optimized, level);
                for (inline, tlb, calls) in [
                    (true, Some(&warm), calls_if_warm),
                    (true, Some(&cold), 1),
                    (true, None, 1),
                    (false, Some(&warm), 1),
                ] {
                    let warm = tlb.is_some_and(|tlb| tlb[0] != A64FastTlbEntry::INVALID);
                    let case = format!("{case}, {level:?}, inline {inline}, warm {warm}");
                    let code = NativeCode::compile(&optimized, inline, &case);
                    let mut memory = CallbackMemory {
                        image: image.clone(),
                        refuse: false,
                        calls: 0,
                    };
                    let tlb = tlb.map(Vec::as_slice);
                    let registers = run(&code, &initial, &mut memory, tlb);
                    assert_eq!(program_state(&registers), expected, "{case}");
                    assert_eq!(memory.calls, calls, "{case}: callbacks");
                }
            }
        });
    }

    #[test]
    fn a_refused_literal_load_exits_at_the_load_with_its_destination_intact() {
        let cold = vec![A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE];
        for_each_load(&[8, 0xff8], |load, rt, offset, case| {
            let program = program(load, rt, offset);
            let initial = before_load(rt as usize);
            let function = lift_program(&program);
            for level in [OptLevel::O0, OptLevel::O2] {
                let mut optimized = function.clone();
                optimize_function(&mut optimized, level);
                for inline in [true, false] {
                    let case = format!("{case}, {level:?}, inline {inline}");
                    let code = NativeCode::compile(&optimized, inline, &case);
                    let mut memory = CallbackMemory {
                        image: memory_image(&program),
                        refuse: true,
                        calls: 0,
                    };
                    let registers = run(&code, &initial, &mut memory, Some(&cold));
                    assert_eq!(
                        registers.exit_reason,
                        Aarch64GuestRegs::EXIT_REASON_FAULT,
                        "{case}: exit reason"
                    );
                    assert_eq!(registers.pc, LOAD_PC, "{case}: exit PC");
                    assert_eq!(memory.calls, 1, "{case}: callbacks");
                    let expected = after_first_instruction(&initial);
                    assert_eq!(program_state(&registers), expected, "{case}");
                }
            }
        });
    }
}
