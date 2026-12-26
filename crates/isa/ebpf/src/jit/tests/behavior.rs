//! Exits, calls, helpers and changing code, one scenario each.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use rax_memory::code_pages::CodePageDirectory;
use rax_model_ebpf::decode::EbpfMemWidth;
use rax_model_ebpf::platform::EbpfMap;
use rax_smir::ir::memory::SmirMemory;
use rax_state::ebpf::{MM_BYTECODE_START, MM_INPUT_START};
use vm_memory::{Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use super::*;
use crate::memory::smir::SbpfMemoryMapping;

const MOV64_IMM: u8 = 0xb7;
const MOV64_REG: u8 = 0xbf;
const ADD64_IMM: u8 = 0x07;
const ADD64_REG: u8 = 0x0f;
const JNE_IMM: u8 = 0x55;
const JA: u8 = 0x05;
const CALL: u8 = 0x85;
const CALLX: u8 = 0x8d;
const EXIT: u8 = 0x95;
const LDXDW: u8 = 0x79;
const STXDW: u8 = 0x7b;
const STDW: u8 = 0x7a;
const ATOMIC64: u8 = 0xdb;
const ATOMIC32: u8 = 0xc3;

const MEMORY_BYTES: usize = 0x1_0000;
const FRAME: u64 = 0x8000;

fn memory(program: &[[u8; 8]]) -> FlatMemory {
    let mut memory = FlatMemory::new(MEMORY_BYTES);
    memory.load(0, &program.concat());
    memory
}

fn contents(memory: &mut FlatMemory) -> Vec<u8> {
    let mut bytes = vec![0; MEMORY_BYTES];
    SmirMemory::read(memory, 0, &mut bytes).unwrap();
    bytes
}

fn shared_memory(program: &[[u8; 8]]) -> GuestMemoryMmap {
    let memory = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), MEMORY_BYTES)]).unwrap();
    memory
        .write_slice(&program.concat(), GuestAddress(0))
        .unwrap();
    memory
}

fn cpu(config: EbpfConfig) -> EbpfCpu {
    let mut cpu = EbpfCpu::new(config);
    cpu.regs.r[10] = FRAME;
    cpu
}

/// Run `program` in the interpreter and natively, compare everything the host
/// observes, and return the exit and the native counters.
fn compare(
    program: &[[u8; 8]],
    config: &EbpfConfig,
    prepare: impl Fn(&mut EbpfCpu),
) -> (EbpfExit, EbpfJitStats) {
    let mut expected_memory = memory(program);
    let mut expected = cpu(config.clone());
    prepare(&mut expected);
    let expected_exit = expected.run(&mut expected_memory);

    let mut native_memory = memory(program);
    let mut native = cpu(config.clone());
    prepare(&mut native);
    let mut jit = EbpfJit::new(EAGER);
    let exit = jit.run(&mut native, &mut native_memory);
    assert_eq!(observe(exit, &native), observe(expected_exit, &expected));
    assert_eq!(native.call_frames, expected.call_frames);
    assert_eq!(contents(&mut native_memory), contents(&mut expected_memory));
    (expected_exit, *jit.stats())
}

#[test]
fn helpers_without_a_handler_leave_and_resume() {
    let program = [
        le(MOV64_IMM, 6, 0, 0, 5),
        le(CALL, 0, 0, 0, 77),
        le(ADD64_REG, 0, 6, 0, 0),
        le(CALL, 0, 2, 0, 9),
        le(ADD64_REG, 0, 6, 0, 0),
        le(EXIT, 0, 0, 0, 0),
    ];
    let mut memory = memory(&program);
    let mut cpu = cpu(EbpfConfig::default());
    let mut jit = EbpfJit::new(EAGER);

    let exit = jit.run(&mut cpu, &mut memory);
    let next_pc = 16;
    assert_eq!(exit, EbpfExit::Syscall { key: 77, next_pc });
    assert_eq!((cpu.regs.pc, cpu.insn_count), (next_pc, 2));

    cpu.regs.r[0] = 100;
    let exit = jit.run(&mut cpu, &mut memory);
    let next_pc = 32;
    assert_eq!(exit, EbpfExit::BtfHelper { id: 9, next_pc });
    assert_eq!((cpu.regs.pc, cpu.insn_count), (next_pc, 4));

    cpu.regs.r[0] += 1000;
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 1110 });
    assert_eq!(cpu.insn_count, 6);
    assert_eq!(jit.stats().interpreted_instructions, 0);
}

#[test]
fn handlers_see_and_change_registers_and_memory() {
    let program = [
        le(MOV64_IMM, 1, 0, 0, 0x4000),
        le(MOV64_IMM, 7, 0, 0, 3),
        le(CALL, 0, 0, 0, 1),
        le(CALL, 0, 2, 0, 1),
        le(LDXDW, 2, 1, 0, 0),
        le(ADD64_REG, 0, 2, 0, 0),
        le(ADD64_REG, 0, 7, 0, 0),
        le(EXIT, 0, 0, 0, 0),
    ];
    let (exit, stats) = compare(&program, &EbpfConfig::default(), |cpu| {
        cpu.register_syscall(1, |registers, memory| {
            let value = registers[7] + 0x100;
            memory
                .write_bytes(registers[1], &value.to_le_bytes())
                .map_err(|fault| EbpfTrap::MemoryFault { pc: 0, fault })?;
            registers[7] = 0x1_0000;
            Ok(value)
        });
        cpu.register_btf_helper(1, |registers, _| Ok(registers[0] << 32));
    });
    assert_eq!(
        exit,
        EbpfExit::Exit {
            r0: 0x103_0001_0103
        }
    );
    assert_eq!(stats.interpreted_instructions, 0);
}

#[test]
fn one_key_can_name_a_handler_and_a_function() {
    let program = [
        le(CALL, 0, 0, 0, 7),
        le(ADD64_IMM, 0, 0, 0, 1),
        le(EXIT, 0, 0, 0, 0),
        le(ADD64_IMM, 0, 0, 0, 0x100),
        le(EXIT, 0, 0, 0, 0),
    ];
    for version in [SbpfVersion::V0, SbpfVersion::V1, SbpfVersion::V2] {
        let config = EbpfConfig::solana(version);
        let (exit, stats) = compare(&program, &config, |cpu| {
            cpu.register_syscall(7, |_, _| Ok(0x1_0000));
            cpu.register_function(7, 24);
        });
        assert_eq!(exit, EbpfExit::Exit { r0: 0x1_0101 }, "{version:?}");
        assert_eq!(stats.interpreted_instructions, 0, "{version:?}");
    }
}

#[test]
fn a_call_that_traps_after_its_handler_names_the_call() {
    let program = [
        le(MOV64_IMM, 6, 0, 0, 1),
        le(CALL, 0, 0, 0, 7),
        le(EXIT, 0, 0, 0, 0),
        le(EXIT, 0, 0, 0, 0),
    ];
    let outside = 0x100;
    for (max_call_depth, function, trap) in [
        (1, 24, EbpfTrap::CallDepthExceeded { pc: 8 }),
        (
            64,
            outside,
            EbpfTrap::CallOutsideTextSegment {
                pc: 8,
                target_pc: outside,
            },
        ),
    ] {
        for version in [SbpfVersion::V0, SbpfVersion::V1, SbpfVersion::V2] {
            let config = EbpfConfig {
                max_call_depth,
                text_range: Some((0, 32)),
                ..EbpfConfig::solana(version)
            };
            let (exit, _) = compare(&program, &config, |cpu| {
                // The store to the program ends the native activation.
                cpu.register_syscall(7, |_, memory| {
                    memory
                        .write_bytes(16, &le(ADD64_IMM, 0, 0, 0, 1))
                        .map_err(|fault| EbpfTrap::MemoryFault { pc: 0, fault })?;
                    Ok(5)
                });
                cpu.register_function(7, function);
            });
            assert_eq!(exit, EbpfExit::Trap(trap.clone()), "{version:?}");
        }
    }
}

#[test]
fn the_end_of_the_text_traps_at_the_jump_or_behind_it() {
    // Readable code follows the text of two slots.
    const TEXT_END: u64 = 16;
    let trap = |pc| {
        EbpfExit::Trap(EbpfTrap::CallOutsideTextSegment {
            pc,
            target_pc: TEXT_END,
        })
    };
    let add = le(ADD64_IMM, 6, 0, 0, 1);
    let jump = le(JA, 0, 0, 0, 0);
    let jump_unless_zero = le(JNE_IMM, 6, 0, 0, 0);
    for (last, r6, expected) in [
        (jump, 0, trap(8)),
        (jump_unless_zero, 0, trap(8)),
        // This jump is not taken.
        (jump_unless_zero, u64::MAX, trap(TEXT_END)),
        (add, 0, trap(TEXT_END)),
    ] {
        let program = [add, last, add, le(EXIT, 0, 0, 0, 0)];
        let config = EbpfConfig {
            text_range: Some((0, TEXT_END)),
            ..EbpfConfig::default()
        };
        let (exit, _) = compare(&program, &config, |cpu| cpu.regs.r[6] = r6);
        assert_eq!(exit, expected, "{last:x?}, r6 {r6:#x}");
    }
}

#[test]
fn programs_end_where_their_text_or_memory_ends() {
    const LDDW: u8 = 0x18;
    let lasts = [
        le(ADD64_IMM, 0, 0, 0, 1),
        // Its second slot is outside.
        le(LDDW, 0, 0, 0, 5),
        le(LDXDW, 0, 1, 0, 0),
        le(JA, 0, 0, 0, 0),
        le(JA, 0, 0, 100, 0),
        le(JA, 0, 0, -4, 0),
        le(JNE_IMM, 0, 0, 0, 7),
        le(JNE_IMM, 0, 0, -4, 7),
        le(CALL, 0, 1, 0, 0),
        le(CALL, 0, 1, 0, -100),
        le(CALL, 0, 0, 0, 1),
    ];
    let add = le(ADD64_IMM, 0, 0, 0, 1);
    for last in lasts {
        // The program ends the memory, or only the text while the memory
        // goes on with the second slot of an LDDW.
        let ends = [vec![add, add, last], vec![add, add, last, [0; 8]]];
        for (program, text_range) in ends.into_iter().zip([None, Some((0, 24))]) {
            let bytes = program.concat();
            let config = EbpfConfig {
                text_range,
                max_instructions: Some(50),
                ..EbpfConfig::default()
            };
            let run = |native: Option<EbpfJitOptions>, shared: bool| {
                let mut cpu = cpu(config.clone());
                cpu.register_syscall(1, |registers, _| Ok(registers[0] + 1));
                let mut run = |memory: &mut dyn EbpfMemory| match native {
                    Some(options) => EbpfJit::new(options).run(&mut cpu, memory),
                    None => cpu.run(memory),
                };
                let exit = if shared {
                    let ranges = [(GuestAddress(0), bytes.len())];
                    let mut memory = GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap();
                    memory.write_slice(&bytes, GuestAddress(0)).unwrap();
                    run(&mut memory)
                } else {
                    let mut memory = FlatMemory::new(bytes.len());
                    memory.load(0, &bytes);
                    run(&mut memory)
                };
                observe(exit, &cpu)
            };
            for shared in [false, true] {
                let expected = run(None, shared);
                assert!(matches!(expected.0, EbpfExit::Trap(_)), "{expected:?}");
                for verify in [false, true] {
                    let options = EbpfJitOptions { verify, ..EAGER };
                    let native = run(Some(options), shared);
                    assert_eq!(native, expected, "{last:x?} {text_range:?} {shared}");
                }
            }
        }
    }
}

#[test]
fn a_register_call_is_resolved_once() {
    // for r6 in (1..=1000).rev() { r0 += f() }, with f in r7
    let program = [
        le(MOV64_IMM, 6, 0, 0, 1000),
        le(MOV64_IMM, 7, 0, 0, 48),
        le(CALLX, 7, 0, 0, 0),
        le(ADD64_IMM, 6, 0, 0, -1),
        le(JNE_IMM, 6, 0, -3, 0),
        le(EXIT, 0, 0, 0, 0),
        le(ADD64_IMM, 0, 0, 0, 2),
        le(EXIT, 0, 0, 0, 0),
    ];
    let config = EbpfConfig::solana(SbpfVersion::V3);
    let (exit, stats) = compare(&program, &config, |_| {});
    assert_eq!(exit, EbpfExit::Exit { r0: 2000 });
    assert_eq!(stats.interpreted_instructions, 0);
    assert!(stats.activations <= 4, "{stats:?}");
}

#[test]
fn calls_reach_code_of_an_earlier_compilation() {
    let program = [
        le(MOV64_IMM, 6, 0, 0, 500),
        le(CALL, 0, 1, 0, 3),
        le(ADD64_IMM, 6, 0, 0, -1),
        le(JNE_IMM, 6, 0, -3, 0),
        le(EXIT, 0, 0, 0, 0),
        le(ADD64_IMM, 0, 0, 0, 3),
        le(EXIT, 0, 0, 0, 0),
    ];
    let mut memory = memory(&program);
    let mut cpu = cpu(EbpfConfig::default());
    let mut jit = EbpfJit::new(EAGER);
    cpu.regs.pc = 40;
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 3 });

    cpu.regs.pc = 0;
    cpu.regs.r[0] = 0;
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 1500 });
    let stats = jit.stats();
    assert_eq!((stats.compilations, stats.interpreted_instructions), (2, 0));
    assert!(stats.activations <= 4, "{stats:?}");
}

#[test]
fn branches_cross_more_than_a_mebibyte_of_code() {
    // The backward branch covers nearly the whole range of its offset field.
    const BODY: usize = 32_000;
    let mut program = vec![le(MOV64_IMM, 6, 0, 0, 3)];
    for index in 0..BODY as i16 {
        program.push(match index % 2 {
            0 => le(STXDW, 1, 6, -8 * (index % 64), 0),
            _ => le(LDXDW, 0, 1, -8 * (index % 64 - 1), 0),
        });
    }
    program.push(le(JNE_IMM, 6, 0, 1, 3));
    program.push(le(ADD64_IMM, 7, 0, 0, 1));
    program.push(le(ADD64_IMM, 6, 0, 0, -1));
    program.push(le(JNE_IMM, 6, 0, -(BODY as i16) - 4, 0));
    program.push(le(EXIT, 0, 0, 0, 0));

    let bytes = program.concat();
    let mut memory = FlatMemory::new(bytes.len() + 0x1000);
    memory.load(0, &bytes);
    let mut cpu = cpu(EbpfConfig::default());
    // The frame and the data follow the program.
    cpu.regs.r[1] = bytes.len() as u64 + 0x800;
    cpu.regs.r[10] = bytes.len() as u64 + 0x1000;
    let mut jit = EbpfJit::new(EAGER);
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 1 });
    assert_eq!(cpu.regs.r[7], 1);
    assert_eq!(cpu.insn_count, 3 + 3 * (BODY as u64 + 3));
    let stats = jit.stats();
    assert_eq!(stats.interpreted_instructions, 0);
    assert!(stats.native_bytes > 1 << 20, "{stats:?}");
}

#[test]
fn a_long_function_with_shared_checks_compiles() {
    // Accesses that share a check have little inline code and much more out of
    // line, which their branches have to reach.
    const LOADS: usize = 40_000;
    let mut program: Vec<[u8; 8]> = (0..LOADS)
        .map(|index| le(LDXDW, 0, 1, 8 * (index % 64) as i16, 0))
        .collect();
    program.push(le(EXIT, 0, 0, 0, 0));
    let config = EbpfConfig::solana(SbpfVersion::V3);
    let input: Vec<u8> = (0..64u64).flat_map(u64::to_le_bytes).collect();
    let mut memory = SbpfMemoryMapping::new_solana_with_config(
        &config,
        &program.concat(),
        0,
        &[],
        0x1000,
        0,
        &input,
    )
    .unwrap();
    let mut jit = EbpfJit::new(EAGER);
    for (address, expected) in [
        (MM_INPUT_START, EbpfExit::Exit { r0: 63 }),
        // The last field of the object is outside the region.
        (
            MM_INPUT_START + 8,
            EbpfExit::Trap(EbpfTrap::MemoryFault {
                pc: MM_BYTECODE_START + 63 * 8,
                fault: EbpfMemFault {
                    addr: MM_INPUT_START + 64 * 8,
                    size: 8,
                    write: false,
                },
            }),
        ),
    ] {
        let mut cpu = cpu(config.clone());
        cpu.regs.pc = MM_BYTECODE_START;
        cpu.regs.r[1] = address;
        assert_eq!(jit.run(&mut cpu, &mut memory), expected);
    }
    let stats = jit.stats();
    assert_eq!(
        (stats.rejections, stats.interpreted_instructions),
        (0, 0),
        "{stats:?}"
    );
}

#[test]
fn a_rejected_function_is_not_compiled_at_each_instruction() {
    // Longer than the pause that follows a rejection.
    const ROUNDS: i32 = 600_000;
    let program = [
        le(MOV64_IMM, 6, 0, 0, ROUNDS),
        le(ADD64_IMM, 6, 0, 0, -1),
        le(JNE_IMM, 6, 0, -2, 0),
        le(EXIT, 0, 0, 0, 0),
    ];
    let mut memory = memory(&program);
    let mut cpu = cpu(EbpfConfig::default());
    let mut jit = EbpfJit::new(EAGER);
    jit.cache.reject = true;
    assert_eq!(jit.run(&mut cpu, &mut memory), EbpfExit::Exit { r0: 0 });
    let stats = *jit.stats();
    assert_eq!(stats.rejections, 2, "{stats:?}");
    assert_eq!(stats.interpreted_instructions, 2 * ROUNDS as u64 + 2);
}

#[test]
fn a_program_can_end_at_the_last_address() {
    let program = [
        le(ADD64_IMM, 0, 0, 0, 1),
        le(JNE_IMM, 0, 0, -2, 1000),
        le(EXIT, 0, 0, 0, 0),
    ]
    .concat();
    let start = (program.len() as u64).wrapping_neg();
    let mut memory = FlatMemory::with_base(start, program.len());
    memory.load(0, &program);
    let mut cpu = cpu(EbpfConfig::default());
    cpu.regs.pc = start;
    let mut jit = EbpfJit::new(EAGER);
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 1000 });
    assert_eq!((cpu.regs.pc, cpu.insn_count), (0, 2001));
    // The interpreter runs the slot whose end is not an address.
    assert_eq!(jit.stats().interpreted_instructions, 1);
}

/// Calls itself `r6` times, storing to each frame.
fn recursion() -> [[u8; 8]; 7] {
    [
        le(STXDW, 10, 6, -8, 0),
        le(JNE_IMM, 6, 0, 1, 0),
        le(EXIT, 0, 0, 0, 0),
        le(ADD64_IMM, 6, 0, 0, -1),
        le(CALL, 0, 1, 0, -5),
        le(ADD64_IMM, 0, 0, 0, 1),
        le(EXIT, 0, 0, 0, 0),
    ]
}

#[test]
fn recursion_beyond_one_activation_and_beyond_the_limit() {
    let mut config = EbpfConfig {
        max_call_depth: 10_000,
        stack_frame_size: 8,
        max_instructions: Some(1_000_000),
        ..EbpfConfig::default()
    };
    let start = |depth: u64| move |cpu: &mut EbpfCpu| cpu.regs.r[6] = depth;
    let (exit, stats) = compare(&recursion(), &config, start(4000));
    assert_eq!(exit, EbpfExit::Exit { r0: 4000 });
    assert_eq!(stats.interpreted_instructions, 0);

    // The frames grow into the program and replace it.
    compare(&recursion(), &config, start(9000));

    config.max_call_depth = 100;
    let (exit, _) = compare(&recursion(), &config, start(100));
    assert_eq!(exit, EbpfExit::Trap(EbpfTrap::CallDepthExceeded { pc: 32 }));
}

#[test]
fn recursion_deeper_than_the_frames_of_one_activation() {
    // V1 and V2 calls leave the frame pointer alone.
    let mut program = recursion();
    program[0] = le(MOV64_REG, 9, 6, 0, 0);
    program[4] = le(CALL, 0, 0, 0, 1);
    let config = EbpfConfig {
        max_call_depth: 10_000,
        ..EbpfConfig::solana(SbpfVersion::V1)
    };
    let (exit, stats) = compare(&program, &config, |cpu| {
        cpu.register_function(1, 0);
        cpu.regs.r[6] = 9000;
    });
    assert_eq!(exit, EbpfExit::Exit { r0: 9000 });
    assert_eq!(stats.interpreted_instructions, 0);
}

#[test]
fn deep_recursion_fits_in_a_small_host_stack() {
    // Guest calls are host calls, and the call depth of the guest can be much
    // larger than the host stack.
    const DEPTH: u64 = 200_000;
    let mut program = recursion();
    program[0] = le(MOV64_REG, 9, 6, 0, 0);
    program[4] = le(CALL, 0, 0, 0, 1);
    let run = move || {
        let mut memory = memory(&program);
        let mut cpu = cpu(EbpfConfig {
            max_call_depth: 1 << 20,
            ..EbpfConfig::solana(SbpfVersion::V1)
        });
        cpu.register_function(1, 0);
        cpu.regs.r[6] = DEPTH;
        let mut jit = EbpfJit::new(EAGER);
        let exit = jit.run(&mut cpu, &mut memory);
        assert_eq!(jit.stats().interpreted_instructions, 0);
        exit
    };
    let thread = std::thread::Builder::new().stack_size(512 << 10);
    let exit = thread.spawn(run).unwrap().join().unwrap();
    assert_eq!(exit, EbpfExit::Exit { r0: DEPTH });
}

#[test]
fn traps_leave_the_state_before_the_instruction() {
    const SDIV64_REG: u8 = 0xde;
    const UDIV32_REG: u8 = 0x4e;
    let config = EbpfConfig::solana(SbpfVersion::V2);
    let divide = |opcode| {
        [
            le(ADD64_IMM, 1, 0, 0, 1),
            le(opcode, 1, 2, 0, 0),
            le(ADD64_IMM, 1, 0, 0, 1),
            le(EXIT, 0, 0, 0, 0),
        ]
    };
    for (opcode, divisor, trap) in [
        (UDIV32_REG, 0, EbpfTrap::DivideByZero { pc: 8 }),
        (UDIV32_REG, 1 << 32, EbpfTrap::DivideByZero { pc: 8 }),
        (SDIV64_REG, 0, EbpfTrap::DivideByZero { pc: 8 }),
        (SDIV64_REG, u64::MAX, EbpfTrap::DivideOverflow { pc: 8 }),
    ] {
        let (exit, stats) = compare(&divide(opcode), &config, |cpu| {
            cpu.regs.r[1] = i64::MIN as u64 - 1;
            cpu.regs.r[2] = divisor;
        });
        assert_eq!(exit, EbpfExit::Trap(trap));
        assert_eq!(stats.interpreted_instructions, 0);
    }
}

#[test]
fn a_program_that_changes_its_code_runs_the_new_code() {
    // Turns `r0 += 1` into `r0 += 256` halfway through the loop.
    let program = [
        le(MOV64_IMM, 6, 0, 0, 10),
        le(ADD64_IMM, 0, 0, 0, 1),
        le(ADD64_IMM, 6, 0, 0, -1),
        le(JNE_IMM, 6, 0, 1, 5),
        le(STXDW, 7, 8, 0, 0),
        le(JNE_IMM, 6, 0, -5, 0),
        le(EXIT, 0, 0, 0, 0),
    ];
    let (exit, stats) = compare(&program, &EbpfConfig::default(), |cpu| {
        cpu.regs.r[7] = 8;
        cpu.regs.r[8] = u64::from_le_bytes(le(ADD64_IMM, 0, 0, 0, 256));
    });
    assert_eq!(exit, EbpfExit::Exit { r0: 5 + 5 * 256 });
    assert_eq!(stats.invalidations, 1);
    assert!(stats.native_instructions > stats.interpreted_instructions);
}

#[test]
fn a_helper_can_change_code_through_another_handle() {
    let program = [
        le(CALL, 0, 0, 0, 1),
        le(MOV64_IMM, 0, 0, 0, 1),
        le(EXIT, 0, 0, 0, 0),
    ];
    let mut memory = shared_memory(&program);
    let mut cpu = cpu(EbpfConfig::default());
    let other = memory.clone();
    cpu.register_syscall(1, move |_, _| {
        let replacement = le(MOV64_IMM, 0, 0, 0, 2);
        other.write_slice(&replacement, GuestAddress(8)).unwrap();
        Ok(0)
    });
    let mut jit = EbpfJit::new(EAGER);
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 2 });
    assert_eq!(jit.stats().invalidations, 1);
}

#[test]
fn direct_stores_stop_while_other_code_is_compiled() {
    let program = [le(STDW, 1, 0, 0, 5), le(EXIT, 0, 0, 0, 0)];
    let mut memory = shared_memory(&program);
    let pages = CodePageDirectory::for_memory(&memory);
    let page = 0x4000;
    let mut jit = EbpfJit::new(EAGER);
    let mut store = |memory: &mut GuestMemoryMmap| {
        let mut cpu = cpu(EbpfConfig::default());
        cpu.regs.r[1] = page;
        assert_eq!(jit.run(&mut cpu, memory), EbpfExit::Exit { r0: 0 });
    };
    store(&mut memory);
    let host = memory.get_host_address(GuestAddress(page)).unwrap() as usize;
    let before = pages.mark_code_page(host, None);
    store(&mut memory);
    assert_ne!(pages.page_write_epoch(host), before);
    pages.unmark_code_page(host);
}

#[test]
fn atomics_are_indivisible_between_threads() {
    const THREADS: u64 = 4;
    const ROUNDS: i32 = 20_000;
    const COUNTER: u64 = 0x4000;
    // AArch64 hosts without single-instruction atomics use exclusive loops.
    for (endian, exclusive_loops) in [
        (Endian::Little, false),
        (Endian::Little, true),
        (Endian::Big, false),
        (Endian::Big, true),
    ] {
        // Each round adds one with every operator that can: fetch-and-add, a
        // plain addition, a compare-and-exchange loop, and a 32-bit addition.
        let program: Vec<[u8; 8]> = [
            (MOV64_IMM, 6, 0, 0, ROUNDS),
            (MOV64_IMM, 2, 0, 0, 1),
            (ATOMIC64, 1, 2, 0, 0x01),
            (MOV64_IMM, 2, 0, 0, 1),
            (ATOMIC64, 1, 2, 0, 0x00),
            (LDXDW, 0, 1, 0, 0),
            (MOV64_REG, 3, 0, 0, 0),
            (MOV64_REG, 4, 0, 0, 0),
            (ADD64_IMM, 4, 0, 0, 1),
            (ATOMIC64, 1, 4, 0, 0xf1),
            (0x5d, 0, 3, -6, 0),
            (ATOMIC32, 1, 2, 8, 0x00),
            (ADD64_IMM, 6, 0, 0, -1),
            (JNE_IMM, 6, 0, -13, 0),
            (EXIT, 0, 0, 0, 0),
        ]
        .into_iter()
        .map(|(opcode, dst, src, offset, imm)| slot(endian, opcode, dst, src, offset, imm))
        .collect();
        let memory = shared_memory(&program);
        std::thread::scope(|scope| {
            for _ in 0..THREADS {
                let mut memory = memory.clone();
                scope.spawn(move || {
                    let mut cpu = cpu(EbpfConfig {
                        endian,
                        ..EbpfConfig::default()
                    });
                    cpu.regs.r[1] = COUNTER;
                    let mut jit = EbpfJit::new(EAGER);
                    jit.cache.large_system_extensions &= !exclusive_loops;
                    let exit = jit.run(&mut cpu, &mut memory);
                    assert!(matches!(exit, EbpfExit::Exit { .. }), "{exit:?}");
                    assert_eq!(jit.stats().interpreted_instructions, 0);
                });
            }
        });
        let mut memory = memory;
        let mut load = |address, width| {
            let memory: &mut dyn EbpfMemory = &mut memory;
            memory.load(address, width, false, endian)
        };
        let wide = load(COUNTER, EbpfMemWidth::B8);
        let narrow = load(COUNTER + 8, EbpfMemWidth::B4);
        let rounds = THREADS * ROUNDS as u64;
        assert_eq!((wide, narrow), (Ok(3 * rounds), Ok(rounds)), "{endian:?}");
    }
}

#[test]
fn one_engine_follows_changes_of_the_cpu() {
    const REGISTERED: u32 = 0x1000;
    let program = [
        le(MOV64_REG, 6, 10, 0, 0),
        le(CALL, 0, 0, 0, REGISTERED as i32),
        le(LDXDW, 1, 10, -8, 0),
        le(EXIT, 0, 0, 0, 0),
        // Two functions.
        le(STDW, 10, 0, -8, 1),
        le(EXIT, 0, 0, 0, 0),
        le(STDW, 10, 0, -8, 2),
        le(ADD64_REG, 0, 10, 0, 0),
        le(EXIT, 0, 0, 0, 0),
    ];
    let mut jit = EbpfJit::new(EAGER);
    let mut check = |config: &EbpfConfig, prepare: &dyn Fn(&mut EbpfCpu)| {
        let mut outcome = |run: &mut dyn FnMut(&mut EbpfCpu, &mut FlatMemory) -> EbpfExit| {
            let mut memory = memory(&program);
            let mut cpu = cpu(config.clone());
            prepare(&mut cpu);
            let exit = run(&mut cpu, &mut memory);
            (observe(exit, &cpu), contents(&mut memory))
        };
        let expected = outcome(&mut |cpu, memory| cpu.run(memory));
        let native = outcome(&mut |cpu, memory| jit.run(cpu, memory));
        assert_eq!(native.0, expected.0, "{config:?}");
        assert!(native.1 == expected.1, "{config:?}");
        expected.0.0
    };
    let first = |cpu: &mut EbpfCpu| cpu.register_function(REGISTERED, 32);
    let second = |cpu: &mut EbpfCpu| cpu.register_function(REGISTERED, 48);
    let helper = |cpu: &mut EbpfCpu| cpu.register_syscall(REGISTERED, |_, _| Ok(9));
    for version in [SbpfVersion::V0, SbpfVersion::V1, SbpfVersion::V3] {
        let config = EbpfConfig::solana(version);
        for _ in 0..2 {
            let unknown = check(&config, &|_| {});
            assert!(matches!(
                unknown,
                EbpfExit::Trap(EbpfTrap::UnsupportedSyscall { pc: 8, .. })
                    | EbpfExit::Syscall { next_pc: 16, .. }
            ));
            check(&config, &first);
            check(&config, &second);
            assert_eq!(check(&config, &helper), EbpfExit::Exit { r0: 9 });
            for stack_frame_size in [64, 256, 8192] {
                let config = EbpfConfig {
                    stack_frame_size,
                    ..config.clone()
                };
                check(&config, &second);
            }
            for max_call_depth in [0, 1, 2] {
                let config = EbpfConfig {
                    max_call_depth,
                    ..config.clone()
                };
                check(&config, &first);
            }
            for text_range in [(0, 72), (0, 48), (0, 8), (8, 72)] {
                let config = EbpfConfig {
                    text_range: Some(text_range),
                    ..config.clone()
                };
                check(&config, &second);
            }
            for max_instructions in 0..8 {
                let config = EbpfConfig {
                    max_instructions: Some(max_instructions),
                    ..config.clone()
                };
                check(&config, &first);
            }
        }
    }
    // The same bytes in another dialect and byte order.
    for (dialect, endian) in super::random::DIALECTS {
        let config = EbpfConfig {
            dialect,
            endian,
            ..EbpfConfig::default()
        };
        check(&config, &first);
    }
}

#[test]
fn a_bound_map_can_move() {
    let program = [
        le(0x18, 0, 1, 0, 3),
        le(0, 0, 0, 0, 0),
        le(EXIT, 0, 0, 0, 0),
    ];
    let mut memory = memory(&program);
    let mut jit = EbpfJit::new(EAGER);
    for address in [0x1000, 0x2000] {
        let mut config = EbpfConfig::default();
        let map = EbpfMap {
            address,
            value_address: None,
        };
        config.platform.maps_by_fd.insert(3, map);
        let mut cpu = cpu(config);
        let exit = jit.run(&mut cpu, &mut memory);
        assert_eq!(exit, EbpfExit::Exit { r0: address });
    }
    let exit = jit.run(&mut cpu(EbpfConfig::default()), &mut memory);
    assert!(matches!(exit, EbpfExit::Trap(_)), "{exit:?}");
}

#[test]
fn a_panic_in_a_helper_reaches_the_caller() {
    let program = [
        le(CALL, 0, 0, 0, 1),
        le(MOV64_IMM, 0, 0, 0, 4),
        le(EXIT, 0, 0, 0, 0),
    ];
    let mut memory = memory(&program);
    let mut cpu = cpu(EbpfConfig::default());
    cpu.register_syscall(1, |registers, _| {
        if registers[1] == 0 {
            std::panic::panic_any(17u32);
        }
        Ok(0)
    });
    let mut jit = EbpfJit::new(EAGER);
    let run = AssertUnwindSafe(|| jit.run(&mut cpu, &mut memory));
    let payload = catch_unwind(run).unwrap_err();
    assert_eq!(payload.downcast_ref::<u32>(), Some(&17));

    cpu.regs.pc = 0;
    cpu.regs.r[1] = 1;
    let exit = jit.run(&mut cpu, &mut memory);
    assert_eq!(exit, EbpfExit::Exit { r0: 4 });
}

/// `r6` rounds of a two-instruction loop.
fn countdown() -> [[u8; 8]; 3] {
    [
        le(ADD64_IMM, 6, 0, 0, -1),
        le(JNE_IMM, 6, 0, -2, 0),
        le(EXIT, 0, 0, 0, 0),
    ]
}

#[test]
fn programs_compile_after_the_warm_up() {
    let options = EbpfJitOptions {
        warm_up: 100,
        ..EAGER
    };
    let mut memory = memory(&countdown());
    let mut cpu = cpu(EbpfConfig::default());
    let mut jit = EbpfJit::new(options);
    cpu.regs.r[6] = 40;
    assert_eq!(jit.run(&mut cpu, &mut memory), EbpfExit::Exit { r0: 0 });
    let stats = *jit.stats();
    assert_eq!(
        (stats.interpreted_instructions, stats.compilations),
        (81, 0)
    );

    cpu.regs.pc = 0;
    cpu.regs.r[6] = 40;
    assert_eq!(jit.run(&mut cpu, &mut memory), EbpfExit::Exit { r0: 0 });
    let stats = *jit.stats();
    assert_eq!(
        (stats.interpreted_instructions, stats.compilations),
        (100, 1)
    );
    assert_eq!(stats.native_instructions, 62);
}

#[test]
fn a_disabled_engine_interprets() {
    let options = EbpfJitOptions {
        enabled: false,
        ..EAGER
    };
    let mut memory = memory(&countdown());
    let mut cpu = cpu(EbpfConfig::default());
    cpu.regs.r[6] = 40;
    let mut jit = EbpfJit::new(options);
    assert_eq!(jit.run(&mut cpu, &mut memory), EbpfExit::Exit { r0: 0 });
    let stats = jit.stats();
    assert_eq!(
        (stats.interpreted_instructions, stats.native_instructions),
        (81, 0)
    );
}

#[test]
fn memory_without_a_view_is_interpreted() {
    struct Plain(FlatMemory);

    impl EbpfMemory for Plain {
        fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
            self.0.read_bytes(addr, buf)
        }

        fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
            self.0.write_bytes(addr, data)
        }
    }

    let mut memory = Plain(memory(&countdown()));
    let mut cpu = cpu(EbpfConfig::default());
    cpu.regs.r[6] = 40;
    let mut jit = EbpfJit::new(EAGER);
    assert_eq!(jit.run(&mut cpu, &mut memory), EbpfExit::Exit { r0: 0 });
    assert_eq!(jit.stats().native_instructions, 0);
}

#[test]
fn an_endless_loop_stops_at_every_bound() {
    let program = [le(JA, 0, 0, -1, 0)];
    let mut memory = Arc::new(shared_memory(&program));
    let mut cpu = cpu(EbpfConfig {
        max_instructions: Some(5_000_000),
        ..EbpfConfig::default()
    });
    let mut jit = EbpfJit::new(EAGER);
    let memory: &mut GuestMemoryMmap = Arc::get_mut(&mut memory).unwrap();
    assert_eq!(jit.run_bounded(&mut cpu, memory, 12_345), None);
    assert_eq!((cpu.regs.pc, cpu.insn_count), (0, 12_345));
    let exit = jit.run(&mut cpu, memory);
    let trap = EbpfTrap::ExceededMaxInstructions { pc: 0 };
    assert_eq!(exit, EbpfExit::Trap(trap));
    assert_eq!(cpu.insn_count, 5_000_000);
}
