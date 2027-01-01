//! Loops, exits, traps, code changes and requests in multi-block regions.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use rax_core::sync::kick::kick_bits;
use rax_model_riscv::{FlatMemory, Isa, Priv, RiscVConfig, RiscVExit, Trap, Xlen, cause};
use rax_smir::optimize::OptLevel;

use super::super::SliceOptions;
use super::super::runtime::NativeOutcome;
use super::asm::*;
use super::board::{Board, DEVICE};
use super::{CODE, DATA, MEMORY_LEN, config, cpu_with_code};
use crate::cpu::RiscVCpu;
use crate::jit::verify_enabled;

const MSTATUS: u32 = 0x300;
const MIE: u32 = 0x304;
const MTVEC: u32 = 0x305;
const MSCRATCH: u32 = 0x340;
const MEPC: u32 = 0x341;
const CYCLE: u32 = 0xc00;
const MSTATUS_MIE: u64 = 1 << 3;
const MIP_MSIP: u64 = 1 << cause::INT_M_SOFTWARE;

/// Run `program` for `budget` instructions natively and directly from the state
/// that `prepare` sets up, and compare exits, registers and memory. Returns the
/// native hart.
pub(super) fn compare(
    config: RiscVConfig,
    program: &[u32],
    budget: u64,
    prepare: impl Fn(&mut RiscVCpu),
) -> (RiscVCpu, RiscVExit) {
    let run = |native: bool| {
        let mut cpu = cpu_with_code(config, &assemble(program));
        prepare(&mut cpu);
        let exit = if native {
            cpu.run_jit(budget, OptLevel::O2)
        } else {
            cpu.run(budget)
        };
        (cpu, exit)
    };
    let (native, native_exit) = run(true);
    let (direct, direct_exit) = run(false);
    assert_eq!(native_exit, direct_exit, "budget {budget}");
    assert_eq!(
        native.checkpoint_state(),
        direct.checkpoint_state(),
        "budget {budget}"
    );
    let memory = |cpu: &RiscVCpu| {
        let mut bytes = vec![0; MEMORY_LEN];
        cpu.read_memory(0, &mut bytes).unwrap();
        bytes
    };
    assert!(memory(&native) == memory(&direct), "budget {budget}");
    (native, native_exit)
}

/// Sums the numbers from x5 down to one into x6 and stores every partial sum.
const SUM_LOOP: [u32; 5] = [
    0x0053_0333, // add x6, x6, x5
    0x0060_a023, // sw x6, 0(x1)
    0xfff2_8293, // addi x5, x5, -1
    0xfe02_9ae3, // bne x5, x0, -12
    0x0000_0073, // ecall
];

fn prepare_sum(count: u64) -> impl Fn(&mut RiscVCpu) {
    move |cpu| {
        cpu.set_x(1, DATA);
        cpu.set_x(5, count);
    }
}

#[test]
fn the_sum_loop_is_encoded_as_documented() {
    let expected = [
        add(6, 6, 5),
        sw(6, 1, 0),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    assert_eq!(SUM_LOOP, expected);
}

#[test]
fn budgets_stop_loops_at_every_instruction() {
    for config in [
        RiscVConfig::rv64gc(),
        config(Xlen::Rv32, Isa::rv64gc()),
        config(
            Xlen::Rv64,
            Isa {
                c: false,
                ..Isa::rv64gc()
            },
        ),
    ] {
        for budget in 0..=30 {
            compare(config, &SUM_LOOP, budget, prepare_sum(7));
        }
    }
}

#[test]
fn a_loop_stays_in_native_code() {
    let (cpu, exit) = compare(
        RiscVConfig::rv64gc(),
        &SUM_LOOP,
        u64::MAX,
        prepare_sum(10_000),
    );
    assert_eq!(exit, RiscVExit::Ecall);
    assert_eq!(cpu.instret(), 40_000);
    let stats = cpu.jit_stats();
    assert!(
        stats.native_executions == 1 || verify_enabled(),
        "{stats:?}"
    );
    // The runtime executes the `ecall`.
    assert_eq!(stats.interpreter_fallbacks, 1, "{stats:?}");
}

/// The fast copy of a loop over a page does not compare its instructions with the
/// budget. The guard in front of it does, at the latest every 16,384 instructions.
#[test]
fn budgets_stop_the_fast_copy_of_a_loop() {
    const SLICE: u64 = 1 << 14;
    // Skips the store for odd numbers.
    let two_paths = [
        add(6, 6, 5),
        andi(7, 5, 1),
        bne(7, 0, 8),
        sw(6, 1, 0),
        lw(8, 1, 4),
        addi(5, 5, -1),
        bne(5, 0, -24),
        ECALL,
    ];
    for program in [&SUM_LOOP[..], &two_paths] {
        for end in [1_000, SLICE, 2 * SLICE] {
            for budget in end - 7..end + 7 {
                let config = RiscVConfig::rv64gc();
                let (cpu, _) = compare(config, program, budget, prepare_sum(10_000));
                assert_eq!(cpu.instret(), budget);
            }
        }
    }
}

/// Both divisions test the divisor for zero. The jump puts them into two blocks
/// of one region, and the second block needs a comparison of its own.
#[test]
fn divisions_by_one_register_in_two_blocks_have_their_results() {
    let program = [
        0x02c5_7533, // remu a0, a0, a2
        jal(1, 4),
        0x02c5_d6b3, // divu a3, a1, a2
        jal(1, 4),
        0x02c5_c733, // div a4, a1, a2
        ECALL,
    ];
    for xlen in [Xlen::Rv64, Xlen::Rv32] {
        for divisor in [0, 1, 7, u64::MAX] {
            for budget in 1..=6 {
                compare(config(xlen, Isa::rv64gc()), &program, budget, |cpu| {
                    cpu.set_x(10, 100);
                    cpu.set_x(11, 5);
                    cpu.set_x(12, divisor);
                });
            }
        }
    }
}

/// RV32 uses five bits of a count. The optimizer knows the count here and
/// computes with what the operations say.
#[test]
fn rv32_shifts_by_known_counts_use_five_bits() {
    let program = [
        addi(12, 0, 56),
        0x00c5_96b3, // sll x13, x11, x12
        0x00c5_d733, // srl x14, x11, x12
        0x40c5_d7b3, // sra x15, x11, x12
        0x28c5_9833, // bset x16, x11, x12
        0x48c5_98b3, // bclr x17, x11, x12
        0x68c5_9933, // binv x18, x11, x12
        0x48c5_d9b3, // bext x19, x11, x12
        0x60c5_9a33, // rol x20, x11, x12
        0x60c5_dab3, // ror x21, x11, x12
        ECALL,
    ];
    let (cpu, _) = compare(
        config(Xlen::Rv32, Isa::rv64gc()),
        &program,
        u64::MAX,
        |cpu| cpu.set_x(11, 0x8123_4567),
    );
    let expected = [
        0x6700_0000,
        0x0000_0081,
        0xffff_ff81,
        0x8123_4567,
        0x8023_4567,
        0x8023_4567,
        1,
        0x6781_2345,
        0x2345_6781,
    ];
    let results: Vec<u32> = (13..22).map(|register| cpu.x(register) as u32).collect();
    assert_eq!(results, expected);
}

#[test]
fn a_loop_with_system_instructions_stays_in_native_code() {
    let program = [
        csrrw(7, MSCRATCH, 6),
        csrr(8, CYCLE),
        0x0ff0_000f, // fence iorw, iorw
        0x0100_000f, // pause
        0x0010_a00f, // cbo.clean (x1)
        0x00d0_0073, // wrs.nto
        add(6, 6, 8),
        addi(5, 5, -1),
        bne(5, 0, -32),
        ECALL,
    ];
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, prepare_sum(500));
    assert_eq!(exit, RiscVExit::Ecall);
    let stats = cpu.jit_stats();
    assert!(
        stats.native_executions == 1 || verify_enabled(),
        "{stats:?}"
    );
}

#[test]
fn cache_block_management_without_translation_is_native() {
    let program = [
        0x0000_a00f, // cbo.inval (x1)
        0x0010_a00f, // cbo.clean (x1)
        0x0020_a00f, // cbo.flush (x1)
        addi(5, 5, -1),
        bne(5, 0, -16),
        ECALL,
    ];
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let hart = config(xlen, Isa::rv64gc());
        // An address outside memory raises no exception without translation.
        for address in [DATA, u64::from(u32::MAX) << 4] {
            let (cpu, exit) = compare(hart, &program, u64::MAX, |cpu| {
                cpu.set_x(1, address);
                cpu.set_x(5, 100);
            });
            assert_eq!(exit, RiscVExit::Ecall);
            let stats = cpu.jit_stats();
            // Only `ecall` leaves native code.
            assert!(stats.interpreter_fallbacks <= 1, "{xlen:?}: {stats:?}");
        }
    }
}

#[test]
fn regions_that_call_each_other_are_chained() {
    // Two procedures more than a region apart, reached through `jalr`.
    let program = [
        jalr(1, 10, 0),
        jalr(1, 11, 0),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    let procedure = |word: u32| assemble(&[word, jalr(0, 1, 0)]);
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, |cpu| {
        cpu.write_memory(CODE + 0x800, &procedure(addi(6, 6, 3)))
            .unwrap();
        cpu.write_memory(CODE + 0x900, &procedure(add(6, 6, 5)))
            .unwrap();
        cpu.set_x(10, CODE + 0x800);
        cpu.set_x(11, CODE + 0x900);
        cpu.set_x(5, 5000);
    });
    assert_eq!(exit, RiscVExit::Ecall);
    let stats = cpu.jit_stats();
    // Every return address and procedure becomes a region once.
    assert!(
        stats.native_executions <= 8 || verify_enabled(),
        "{stats:?}"
    );
    assert_eq!(cpu.instret(), 5000 * 8);
}

#[test]
fn a_trap_inside_a_block_keeps_the_instructions_before_it() {
    let program = [
        addi(6, 6, 1),
        sw(6, 1, 0),
        lw(7, 2, 0),
        addi(6, 6, 1),
        ECALL,
    ];
    for xlen in [Xlen::Rv64, Xlen::Rv32] {
        let (cpu, exit) = compare(config(xlen, Isa::rv64gc()), &program, 100, |cpu| {
            cpu.set_x(1, DATA);
            cpu.set_x(2, MEMORY_LEN as u64);
        });
        let trap = Trap {
            cause: cause::LOAD_ACCESS_FAULT,
            tval: MEMORY_LEN as u64,
        };
        assert_eq!(exit, RiscVExit::Trap(trap));
        assert_eq!(cpu.instret(), 2);
        assert_eq!(cpu.csr_read(MEPC as u16), Ok(CODE + 8));
        assert_eq!(cpu.jit_stats().native_executions, 1);
    }
}

#[test]
fn a_reserved_rounding_mode_keeps_the_register_write_before_it() {
    const FRM: u32 = 0x002;
    let fadd_d = |mode: u32| 0x0231_00d3 | mode << 12;
    // The first write to x6 is visible only because the second one never runs.
    for (mode, frm) in [(5, 0), (6, 0), (7, 5), (7, 7)] {
        let program = [
            csrrw(0, FRM, 7),
            addi(6, 0, 5),
            fadd_d(mode),
            addi(6, 0, 9),
            ECALL,
        ];
        let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 100, |cpu| {
            cpu.set_x(7, frm);
        });
        let RiscVExit::Trap(trap) = exit else {
            panic!("{exit:?}");
        };
        assert_eq!(trap.cause, cause::ILLEGAL_INSTR);
        assert_eq!((cpu.x(6), cpu.instret()), (5, 2), "mode {mode}, frm {frm}");
        assert_eq!(cpu.csr_read(MEPC as u16), Ok(CODE + 8));
    }
}

#[test]
fn accesses_across_a_page_and_misaligned_accesses_complete() {
    let program = [
        sd(6, 1, 0),
        ld(7, 1, 0),
        lw(8, 1, 3),
        sw(8, 1, 1),
        lhu(9, 1, 1),
        ECALL,
    ];
    for offset in [1, 5, 0xffb, 0xffd, 0xfff] {
        let (cpu, _) = compare(RiscVConfig::rv64gc(), &program, 100, |cpu| {
            cpu.set_x(1, DATA + offset);
            cpu.set_x(6, 0x0123_4567_89ab_cdef);
        });
        assert_eq!(cpu.x(7), 0x0123_4567_89ab_cdef);
        assert_eq!(cpu.jit_stats().interpreter_fallbacks, 1);
    }
}

#[test]
fn a_vector_fault_reports_the_element_in_vstart() {
    let program = [
        0x0201_e407, // vle32.v v8, (x3)
        ECALL,
    ];
    for vstart in 0..2 {
        let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 1, |cpu| {
            cpu.set_x(3, MEMORY_LEN as u64 - 8);
            cpu.set_vl_vtype(4, 0b010 << 3);
            cpu.set_vstart(vstart);
            cpu.write_memory(MEMORY_LEN as u64 - 8, &[0x5a; 8]).unwrap();
        });
        assert_eq!(
            exit,
            RiscVExit::Trap(Trap {
                cause: cause::LOAD_ACCESS_FAULT,
                tval: MEMORY_LEN as u64,
            })
        );
        assert_eq!(cpu.vstart(), 2);
        assert_eq!(cpu.jit_stats().native_executions, 1);
        assert_eq!(cpu.jit_stats().interpreter_fallbacks, 0);
    }
}

/// An element that continues where the memory ends has no effect, but those
/// before it have.
#[test]
fn a_vector_element_that_leaves_the_memory_faults_as_a_whole() {
    const ELEMENTS: u32 = 3 << 15 | 6 << 12 | 8 << 7;
    const UNMASKED: u32 = 1 << 25;
    const STRIDED: u32 = 0b10 << 26 | UNMASKED | 4 << 20 | ELEMENTS;
    const INDEXED: u32 = 0b01 << 26 | UNMASKED | 16 << 20 | ELEMENTS;
    const PAIRS: u32 = 1 << 29;
    // The first access finds the translation of the last page.
    let load = 0x0001_b283; // ld x5, (x3)
    let store = 0x0051_b023; // sd x5, (x3)
    for (form, first) in [
        (ELEMENTS, 2),
        (STRIDED, 2),
        (INDEXED, 2),
        (PAIRS | ELEMENTS, 1),
        (PAIRS | STRIDED, 1),
    ] {
        for (opcode, cause) in [
            (0x07, cause::LOAD_ACCESS_FAULT),
            (0x27, cause::STORE_ACCESS_FAULT),
        ] {
            let bytes = 4u64 << (form >> 29);
            let program = [load, store, form | opcode, ECALL];
            let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 3, |cpu| {
                // Half of the element after `first` others is in the memory.
                let base = MEMORY_LEN as u64 - first * bytes - 2;
                cpu.set_x(3, base);
                cpu.set_x(4, bytes);
                cpu.set_vl_vtype(4, 0b010 << 3);
                cpu.set_vreg(0, &[0xff; 16]);
                let mut offsets = [0; 16];
                for (index, lane) in offsets.chunks_exact_mut(4).enumerate() {
                    lane[0] = 4 * index as u8;
                }
                cpu.set_vreg(16, &offsets);
                cpu.set_vreg(8, &std::array::from_fn(|index| 0x40 + index as u8));
                cpu.set_vreg(9, &std::array::from_fn(|index| 0x60 + index as u8));
                cpu.write_memory(base, &[0x5a; 8]).unwrap();
            });
            let what = format!("{form:#010x} {opcode:#x}");
            let RiscVExit::Trap(trap) = exit else {
                panic!("{exit:?} {what}");
            };
            assert_eq!(trap.cause, cause, "{what}");
            assert_eq!(cpu.vstart(), first, "{what}");
            assert_eq!(cpu.jit_stats().native_executions, 1, "{what}");
            assert_eq!(cpu.jit_stats().interpreter_fallbacks, 0, "{what}");
        }
    }
}

#[test]
fn code_that_reads_doubles_as_singles_stays_native() {
    let program = [
        0x0021_00d3, // fadd.s f1, f2, f2, rne
        0x1021_01d3, // fmul.s f3, f2, f2, rne
        0x0820_8253, // fsub.s f4, f1, f2, rne
        ECALL,
    ];
    const BOXED: u64 = 0xffff_ffff_4040_0000;
    let code = assemble(&program);
    let mut native = cpu_with_code(RiscVConfig::rv64gc(), &code);
    let mut direct = cpu_with_code(RiscVConfig::rv64gc(), &code);
    // The program also runs with the values that it expects.
    let values = [1.5f64.to_bits(); 20].into_iter().chain([BOXED; 3]);
    for value in values {
        for cpu in [&mut native, &mut direct] {
            cpu.set_pc(CODE);
            cpu.set_f(2, value);
        }
        let before = native.jit_stats().interpreter_fallbacks;
        assert_eq!(native.run_jit(3, OptLevel::O2), RiscVExit::Continue);
        assert_eq!(direct.run(3), RiscVExit::Continue);
        assert_eq!(native.checkpoint_state(), direct.checkpoint_state());
        assert!(native.pc() == CODE + 12 && native.jit_stats().cache_entries < 8);
        if native.x(31) >= 12 {
            assert_eq!(native.jit_stats().interpreter_fallbacks, before);
        }
        for cpu in [&mut native, &mut direct] {
            cpu.set_x(31, cpu.x(31) + 1);
        }
    }
}

#[test]
fn a_procedure_called_with_changing_vector_types_stays_native() {
    const E8: u32 = 0b000 << 3;
    const E16: u32 = 0b001 << 3;
    const E32: u32 = 0b010 << 3;
    const ROUNDS: u64 = 1000;
    // The region of the procedure does not contain the `vsetvli`.
    let procedure = assemble(&[vadd_vi(8, 8, 1), vadd_vi(9, 8, 2), jalr(0, 1, 0)]);
    let program = [
        vsetvli(0, 12, E32),
        jalr(1, 10, 0),
        vsetvli(0, 12, E8),
        jalr(1, 10, 0),
        vsetvli(0, 12, E16),
        jalr(1, 10, 0),
        addi(5, 5, -1),
        bne(5, 0, -28),
        ECALL,
    ];
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, |cpu| {
        cpu.write_memory(CODE + 0x800, &procedure).unwrap();
        cpu.set_x(5, ROUNDS);
        cpu.set_x(10, CODE + 0x800);
        cpu.set_x(12, 64);
    });
    assert_eq!(exit, RiscVExit::Ecall);
    let stats = cpu.jit_stats();
    assert!(stats.interpreter_fallbacks < 40, "{stats:?}");
    assert!(
        stats.native_executions < 80 || verify_enabled(),
        "{stats:?}"
    );
    assert!(stats.cache_misses < 20, "{stats:?}");
}

/// Generated code does not write `vl` when the elements of the old type fit the
/// new one, and an exit at any place still shows the correct configuration.
#[test]
fn a_new_vector_type_keeps_or_shortens_the_length() {
    const VL: u32 = 0xc20;
    const VTYPE: u32 = 0xc21;
    // e8,m1; e8,m8; e16,mf4; e32,m1; e64,m1; e64,m2
    const TYPES: [u32; 6] = [0x00, 0x03, 0x0e, 0x10, 0x18, 0x19];
    for old in TYPES {
        for new in TYPES {
            // vsetivli x5, 3, old
            let constant = 0b11 << 30 | old << 20 | 3 << 15 | 7 << 12 | 5 << 7 | 0x57;
            let program = |first| {
                [
                    first,
                    vadd_vi(8, 8, 1),
                    vsetvli(0, 0, new),
                    vadd_vi(16, 8, 2),
                    csrr(6, VL),
                    vsetvli(0, 0, new),
                    csrr(7, VTYPE),
                    vadd_vi(24, 16, 3),
                    ECALL,
                ]
            };
            for budget in [1, 2, 3, 4, 6, 100] {
                compare(RiscVConfig::rv64gc(), &program(constant), budget, |_| {});
                for length in [0, 1, 2, 3, 5, 200] {
                    let first = vsetvli(5, 12, old);
                    compare(RiscVConfig::rv64gc(), &program(first), budget, |cpu| {
                        cpu.set_x(12, length);
                    });
                }
            }
        }
    }
}

#[test]
fn stack_instructions_complete_partially_before_a_fault() {
    let zcmp = config(
        Xlen::Rv64,
        Isa {
            zcmp: true,
            ..Isa::rv64gc()
        },
    );
    // cm.push {ra, s0-s1}, -32 and cm.pop {ra, s0-s1}, 32, both before c.nop.
    // The lowest stack pointers push below address zero, the highest ones pop
    // above the end of memory.
    let end = MEMORY_LEN as u64;
    for (word, stacks) in [
        (0x0001_b862, [0x20, 0x18, 0x10, 0x08]),
        (0x0001_ba62, [end - 40, end - 32, end - 24, end - 16]),
    ] {
        let mut traps = 0;
        for stack in stacks {
            let (cpu, exit) = compare(zcmp, &[word, ECALL], 2, |cpu| {
                cpu.set_x(2, stack);
                cpu.set_x(1, 0x1111);
                cpu.set_x(8, 0x2222);
                cpu.set_x(9, 0x3333);
            });
            traps += u32::from(matches!(exit, RiscVExit::Trap(_)));
            assert_eq!(cpu.jit_stats().native_executions, 1);
            assert_eq!(cpu.jit_stats().interpreter_fallbacks, 0);
        }
        assert_eq!(traps, 2, "{word:#010x}");
    }
}

#[test]
fn table_jumps_run_natively_and_replay_their_faults() {
    let zcmt = config(
        Xlen::Rv64,
        Isa {
            zcmt: true,
            ..Isa::rv64gc()
        },
    );
    // cm.jalt 32 at the entry; the target increments x6 and returns.
    let jump = 0xa002u32 | (32 << 2);
    let program = [jump | (0x0001 << 16), addi(5, 5, -1), bne(5, 0, -8), ECALL];
    let (cpu, exit) = compare(zcmt, &program, 1000, |cpu| {
        cpu.set_x(5, 20);
        cpu.jvt = DATA;
        let target = CODE + 0x100;
        cpu.write_memory(DATA + 32 * 8, &target.to_le_bytes())
            .unwrap();
        cpu.write_memory(target, &assemble(&[addi(6, 6, 1), jalr(0, 1, 0)]))
            .unwrap();
    });
    assert_eq!(exit, RiscVExit::Ecall);
    assert_eq!(cpu.x(6), 20);
    assert_eq!(cpu.jit_stats().interpreter_fallbacks, 1);

    let (cpu, exit) = compare(zcmt, &program, 1000, |cpu| {
        cpu.jvt = MEMORY_LEN as u64;
    });
    assert!(matches!(exit, RiscVExit::Trap(_)));
    assert_eq!(cpu.instret(), 0);
}

#[test]
fn an_interrupt_is_taken_right_after_the_instruction_that_enables_it() {
    let program = [
        addi(6, 6, 1),
        csrrs(0, MSTATUS, 7),
        addi(6, 6, 1),
        addi(6, 6, 1),
        ECALL,
    ];
    for budget in 1..8 {
        let (cpu, _) = compare(RiscVConfig::rv64gc(), &program, budget, |cpu| {
            cpu.csr_write(MTVEC as u16, CODE + 0x100).unwrap();
            cpu.write_memory(CODE + 0x100, &assemble(&[addi(8, 8, 1), jal(0, -4)]))
                .unwrap();
            cpu.csr_write(MIE as u16, MIP_MSIP).unwrap();
            cpu.set_interrupt_pending(MIP_MSIP, true);
            cpu.set_x(7, MSTATUS_MIE);
        });
        if budget >= 3 {
            assert_eq!(cpu.csr_read(MEPC as u16), Ok(CODE + 8));
            assert_eq!(cpu.x(6), 1);
        }
    }
}

#[test]
fn returns_between_privileges_continue_natively() {
    // Machine code enters user code, which comes back through an illegal
    // instruction.
    let program = [
        addi(5, 5, -1),
        beq(5, 0, 16),
        csrrw(0, MEPC, 10),
        MRET,
        NOP,
        ECALL,
    ];
    let user = [
        addi(6, 6, 1),
        csrr(9, MSCRATCH), // illegal in user mode
    ];
    let (cpu, exit) = {
        let run = |native: bool| {
            let mut cpu = cpu_with_code(RiscVConfig::rv64gc(), &assemble(&program));
            cpu.write_memory(CODE + 0x200, &assemble(&user)).unwrap();
            cpu.csr_write(MTVEC as u16, CODE).unwrap();
            cpu.set_x(5, 200);
            cpu.set_x(10, CODE + 0x200);
            let exit = loop {
                let exit = if native {
                    cpu.run_jit(1_000_000, OptLevel::O2)
                } else {
                    cpu.run(1_000_000)
                };
                if !matches!(exit, RiscVExit::Trap(_)) {
                    break exit;
                }
            };
            (cpu, exit)
        };
        let (native, native_exit) = run(true);
        let (direct, direct_exit) = run(false);
        assert_eq!(native_exit, direct_exit);
        assert_eq!(native.checkpoint_state(), direct.checkpoint_state());
        (native, native_exit)
    };
    assert_eq!(exit, RiscVExit::Ecall);
    assert_eq!(cpu.x(6), 199);
    // One burst from each trap to the next.
    let stats = cpu.jit_stats();
    assert!(
        stats.native_executions <= 210 || verify_enabled(),
        "{stats:?}"
    );
}

#[test]
fn code_that_modifies_itself_runs_the_new_instructions_after_fence_i() {
    // The first instruction is replaced by the one in x8, which alternates
    // between two immediates.
    let program = [
        addi(6, 6, 1),
        sw(8, 1, 0),
        FENCE_I,
        0x0094_4433, // xor x8, x8, x9
        addi(5, 5, -1),
        bne(5, 0, -20),
        ECALL,
    ];
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 10_000, |cpu| {
        cpu.set_x(1, CODE);
        cpu.set_x(8, u64::from(addi(6, 6, 5)));
        cpu.set_x(9, u64::from(addi(6, 6, 5) ^ addi(6, 6, 1)));
        cpu.set_x(5, 40);
    });
    assert_eq!(exit, RiscVExit::Ecall);
    assert_eq!(cpu.x(6), 1 + 20 * 5 + 19);
}

#[test]
fn a_store_to_the_next_instruction_takes_effect_at_once() {
    let stores = [
        sw(7, 1, 0),
        sc_w(10, 1, 7),
        0x0870_a02f, // amoswap.w x0, x7, (x1)
        0x0200_e427, // vse32.v v8, (x1)
    ];
    let replacement = addi(6, 6, 7);
    for store in stores {
        let program = [lr_w(0, 1), store, addi(6, 6, 1), addi(6, 6, 16), ECALL];
        let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, 100, |cpu| {
            cpu.set_x(1, CODE + 8);
            cpu.set_x(7, u64::from(replacement));
            let mut lanes = [0; 16];
            lanes[..4].copy_from_slice(&replacement.to_le_bytes());
            cpu.set_vreg(8, &lanes);
            cpu.set_vl_vtype(1, 0b010 << 3);
        });
        assert_eq!(exit, RiscVExit::Ecall);
        assert_eq!(cpu.x(6), 7 + 16, "{store:#010x}");
    }
}

#[test]
fn a_store_to_the_code_page_keeps_unrelated_regions() {
    let (mut cpu, _) = compare(
        RiscVConfig::rv64gc(),
        &SUM_LOOP,
        u64::MAX,
        prepare_sum(1000),
    );
    let compiled = cpu.jit_stats().cache_misses;
    // Data in the same page as the loop, but in other bytes.
    cpu.set_pc(CODE);
    cpu.set_x(1, CODE + 0x800);
    cpu.set_x(5, 1000);
    assert_eq!(cpu.run_jit(u64::MAX, OptLevel::O2), RiscVExit::Ecall);
    let stats = cpu.jit_stats();
    assert_eq!(stats.cache_misses, compiled, "{stats:?}");
    assert!(
        stats.native_executions == 2 || verify_enabled(),
        "{stats:?}"
    );
}

#[test]
fn external_code_changes_are_noticed_after_an_invalidation() {
    let (mut cpu, _) = compare(RiscVConfig::rv64gc(), &SUM_LOOP, u64::MAX, prepare_sum(100));
    cpu.write_memory(CODE, &add(6, 6, 0).to_le_bytes()).unwrap();
    cpu.invalidate_jit_fast_tlb();
    cpu.set_pc(CODE);
    cpu.set_x(5, 100);
    cpu.set_x(6, 9);
    assert_eq!(cpu.run_jit(u64::MAX, OptLevel::O2), RiscVExit::Ecall);
    assert_eq!(cpu.x(6), 9);

    // The same through a notification of another hart.
    cpu.write_memory(CODE, &add(6, 6, 5).to_le_bytes()).unwrap();
    cpu.kick().raise(kick_bits::SMC);
    cpu.set_pc(CODE);
    cpu.set_x(5, 3);
    assert_eq!(cpu.run_jit(u64::MAX, OptLevel::O2), RiscVExit::Ecall);
    assert_eq!(cpu.x(6), 15);
}

#[test]
fn a_stop_request_ends_an_endless_loop() {
    // The second loop always reads the same word, so its translation holds for
    // every iteration.
    let loops = [
        vec![addi(6, 6, 1), jal(0, -4)],
        vec![addi(6, 6, 1), lw(7, 1, 0), jal(0, -8)],
    ];
    for program in loops {
        let mut cpu = cpu_with_code(RiscVConfig::rv64gc(), &assemble(&program));
        cpu.set_x(1, CODE);
        let kick = Arc::clone(cpu.kick());
        let request = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            kick.raise(kick_bits::STOP);
        });
        assert_eq!(cpu.run_jit(u64::MAX, OptLevel::O2), RiscVExit::Continue);
        request.join().unwrap();
        assert_eq!(cpu.instret(), cpu.cycle);
        let length = program.len() as u64;
        assert_eq!(cpu.x(6), cpu.instret().div_ceil(length));
        // The request stays pending, but every call still makes progress.
        let before = cpu.instret();
        assert_eq!(cpu.run_jit(100, OptLevel::O2), RiscVExit::Continue);
        assert!(cpu.instret() > before);
    }
}

#[test]
fn a_device_access_ends_a_slice_before_the_instruction() {
    let board = Board::new(0, MEMORY_LEN, 0..MEMORY_LEN as u64, false);
    let controls = board.controls();
    let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(board));
    let program = [
        addi(6, 6, 1),
        sw(6, 1, 0),
        lw(7, 1, 4),
        addi(6, 6, 1),
        jal(0, -16),
    ];
    cpu.write_memory(CODE, &assemble(&program)).unwrap();
    cpu.set_pc(CODE);
    cpu.set_x(1, DEVICE);
    let mut native = 0;
    let mut device = 0;
    for _ in 0..400 {
        let run = cpu.run_native_slice(100, &SliceOptions::default());
        native += run.consumed;
        if run.outcome == NativeOutcome::Interpret {
            let written = controls.device_writes.lock().unwrap().len() as u64;
            let read = controls.device_reads.load(Ordering::Relaxed);
            assert_eq!(written + read, device);
            assert_eq!(cpu.step(), RiscVExit::Continue);
            device += u64::from([CODE + 8, CODE + 12].contains(&cpu.pc()));
        }
    }
    assert!(controls.deferrals.load(Ordering::Relaxed) > 20);
    assert!(native > 100, "{native}");
    let writes = controls.device_writes.lock().unwrap();
    for (index, (offset, value)) in writes.iter().enumerate() {
        assert_eq!((*offset, value.len()), (0, 4));
        let expected = 1 + 2 * index as u32;
        assert_eq!(value.as_slice(), expected.to_le_bytes());
    }
    assert_eq!(cpu.instret(), cpu.cycle);
}

/// The hosts cannot round to nearest with ties away from zero. Regions that
/// expect one of the other modes make way for code that checks the mode in every
/// operation, which the reserved modes trap.
#[test]
fn loops_stay_native_in_a_rounding_mode_that_the_host_lacks() {
    const AWAY: u32 = 4;
    const RESERVED: u32 = 5;
    let program = [
        0x02b5_7553, // fadd.d fa0, fa0, fa1
        0x0ac5_f5d3, // fsub.d fa1, fa1, fa2
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    let prepare = |frm: u32| {
        move |cpu: &mut RiscVCpu| {
            cpu.set_x(5, 2000);
            cpu.set_f(10, 1f64.to_bits());
            // Half of the last place of one, so that the first sum is a tie.
            cpu.set_f(11, (f64::EPSILON / 2.0).to_bits());
            cpu.set_f(12, (f64::EPSILON / 4096.0).to_bits());
            cpu.set_fcsr(frm << 5);
        }
    };
    let config = RiscVConfig::rv64gc();
    let (cpu, exit) = compare(config, &program, u64::MAX, prepare(AWAY));
    assert_eq!(exit, RiscVExit::Ecall);
    let stats = cpu.jit_stats();
    assert!(stats.interpreter_fallbacks < 100, "{stats:?}");
    let (_, exit) = compare(config, &program, u64::MAX, prepare(RESERVED));
    assert!(matches!(exit, RiscVExit::Trap(_)), "{exit:?}");
    for budget in 0..20 {
        compare(config, &program, budget, prepare(AWAY));
    }
}

/// AArch64 branches conditionally over at most 1 MiB. The code of this loop is
/// larger as a single region, so it has to become several.
#[test]
fn a_loop_whose_code_exceeds_the_reach_of_a_branch_is_native() {
    const ROUNDS: u64 = 4;
    // vfrec7.v v8, v16
    let estimate = 0b010011 << 26 | 1 << 25 | 16 << 20 | 5 << 15 | 1 << 12 | 8 << 7 | 0x57;
    // e32, m8
    let mut program = vec![vsetvli(0, 6, 2 << 3 | 3)];
    program.resize(180, estimate);
    let length = 4 * program.len() as i32;
    program.extend([addi(5, 5, -1), bne(5, 0, -length - 4), ECALL]);
    let prepare = |cpu: &mut RiscVCpu| {
        cpu.set_x(5, ROUNDS);
        cpu.set_x(6, 29);
    };
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, prepare);
    assert_eq!(exit, RiscVExit::Ecall);
    let stats = cpu.jit_stats();
    assert!(stats.interpreter_fallbacks < 10, "{stats:?}");
}

#[test]
fn a_slice_returns_before_a_native_stop() {
    let stop = CODE + 8;
    let program = [
        addi(5, 5, 1),
        addi(6, 6, 1),
        addi(7, 7, 1),
        bne(5, 0, -8),
        addi(8, 0, 1),
    ];
    let mut cpu = cpu_with_code(RiscVConfig::rv64gc(), &assemble(&program));
    let run = |cpu: &mut RiscVCpu, stops: &[u64]| {
        cpu.set_native_stops(stops);
        let mut native = 0;
        for _ in 0..400 {
            let from = cpu.pc();
            let run = cpu.run_native_slice(9, &SliceOptions::default());
            native += run.consumed;
            let passed = from <= stop && from + 4 * run.consumed > stop;
            assert!(stops.is_empty() || !passed, "{from:#x} {run:?}");
            if run.outcome == NativeOutcome::Interpret {
                assert_eq!(cpu.step(), RiscVExit::Continue);
            }
        }
        native
    };
    assert!(run(&mut cpu, &[stop]) > 100);
    // Code without the stop replaces the code that ended there.
    let native = run(&mut cpu, &[]);
    assert!(native > 2000, "{native}");
    // The loop's instructions retired in turns.
    assert!(cpu.x(6) - cpu.x(7) <= 1);
    assert_eq!(cpu.x(8), 0);
}

#[test]
fn privilege_is_part_of_the_translation_but_not_of_the_code() {
    // Without Sv39 the same regions serve machine and user mode.
    let mut cpu = RiscVCpu::new(
        RiscVConfig::rv64gc(),
        Box::new(FlatMemory::new(0, MEMORY_LEN)),
    );
    cpu.write_memory(CODE, &assemble(&SUM_LOOP)).unwrap();
    for privilege in [Priv::Machine, Priv::User] {
        cpu.set_privilege(privilege);
        cpu.set_pc(CODE);
        prepare_sum(1000)(&mut cpu);
        assert_eq!(cpu.run_jit(u64::MAX, OptLevel::O2), RiscVExit::Ecall);
    }
    let stats = cpu.jit_stats();
    assert_eq!(stats.cache_misses, 1);
    assert!(
        stats.native_executions == 2 || verify_enabled(),
        "{stats:?}"
    );
}
