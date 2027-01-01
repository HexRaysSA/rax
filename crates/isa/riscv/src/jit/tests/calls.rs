//! Calls and returns inside one region.

use rax_model_riscv::{Isa, RiscVConfig, RiscVExit, Xlen};

use super::asm::*;
use super::profile::region_at;
use super::regions::compare;
use super::walker::{Random, seed_or};
use super::{CODE, DATA, MEMORY_LEN, config};
use crate::jit::verify_enabled;

const RA: u32 = 1;
const SP: u32 = 2;
const T0: u32 = 5;
const A0: u32 = 10;
/// Highest stack address of the programs.
const STACK: u64 = MEMORY_LEN as u64 - 16;

/// Computes the Fibonacci number of `n` with two recursive calls.
fn fibonacci(n: i32) -> [u32; 20] {
    [
        addi(A0, 0, n),
        jal(RA, 8),
        ECALL,
        // The procedure at offset 12.
        sltiu(T0, A0, 2),
        beq(T0, 0, 8),
        jalr(0, RA, 0),
        addi(SP, SP, -24),
        sd(RA, SP, 0),
        sd(A0, SP, 8),
        addi(A0, A0, -1),
        jal(RA, -28),
        sd(A0, SP, 16),
        ld(A0, SP, 8),
        addi(A0, A0, -2),
        jal(RA, -44),
        ld(T0, SP, 16),
        add(A0, A0, T0),
        ld(RA, SP, 0),
        addi(SP, SP, 24),
        jalr(0, RA, 0),
    ]
}

#[test]
fn recursive_procedures_stay_in_one_region() {
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &fibonacci(15), u64::MAX, |cpu| {
        cpu.set_x(SP as u8, STACK);
    });
    assert_eq!(exit, RiscVExit::Ecall);
    assert_eq!(cpu.x(A0 as u8), 610);
    if !verify_enabled() {
        let stats = cpu.jit_stats();
        assert_eq!(stats.native_executions, 1, "{stats:?}");
        assert_eq!(stats.cache_misses, 1, "{stats:?}");
    }
}

/// The returns to a computed address in the region at the first instruction.
fn host_returns(cpu: &mut crate::cpu::RiscVCpu) -> usize {
    let region = region_at(cpu, 0).expect("the program has run");
    let code = region.code.executable().as_ptr().cast::<u8>();
    // SAFETY: the region owns its code, which has this size and can be read.
    let code = unsafe { std::slice::from_raw_parts(code, region.code.size()) };
    if cfg!(target_arch = "aarch64") {
        // RET Xn with another register than X30.
        let words = code.chunks_exact(4);
        let words = words.map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")));
        words
            .filter(|word| word & 0xffff_fc1f == 0xd65f_0000 && word >> 5 & 31 != 30)
            .count()
    } else {
        // PUSH RDX; RET
        code.windows(2)
            .filter(|bytes| *bytes == [0x52, 0xc3])
            .count()
    }
}

#[test]
fn only_recursive_procedures_return_with_the_host() {
    let prepare = |cpu: &mut crate::cpu::RiscVCpu| cpu.set_x(SP as u8, STACK);
    let program = fibonacci(9);
    let (mut cpu, _) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, prepare);
    // A leaf, and the end of a procedure that calls.
    assert_eq!(host_returns(&mut cpu), 2);

    // The inner calls now enter another procedure.
    let mut program = [&program[..], &[addi(A0, A0, 1), jalr(0, RA, 0)]].concat();
    program[10] = jal(RA, 40);
    program[14] = jal(RA, 24);
    let (mut cpu, _) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, prepare);
    assert_eq!(host_returns(&mut cpu), 0);
}

#[test]
fn budgets_stop_at_every_instruction_of_a_call() {
    for budget in 0..=180 {
        compare(RiscVConfig::rv64gc(), &fibonacci(4), budget, |cpu| {
            cpu.set_x(SP as u8, STACK);
        });
    }
}

#[test]
fn procedures_are_called_through_both_link_registers_and_far_calls() {
    let program = [
        jal(T0, 32),  // to 32, returns through t0
        jal(RA, 36),  // to 40
        auipc(RA, 0), // far call to 48
        jalr(RA, RA, 40),
        auipc(12, 0), // jump to 28 through another register
        jalr(0, 12, 12),
        ECALL,
        jal(0, 28), // to 56
        addi(6, 6, 1),
        jalr(0, T0, 0),
        addi(6, 6, 2),
        jalr(0, RA, 0),
        addi(6, 6, 4),
        jalr(0, RA, 0),
        addi(11, 11, -1),
        bne(11, 0, -60),
        ECALL,
    ];
    let prepare = |cpu: &mut crate::cpu::RiscVCpu| cpu.set_x(11, 100);
    for budget in 0..40 {
        compare(RiscVConfig::rv64gc(), &program, budget, prepare);
    }
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let (cpu, exit) = compare(config(xlen, Isa::rv64gc()), &program, u64::MAX, prepare);
        assert_eq!(exit, RiscVExit::Ecall);
        assert_eq!((cpu.x(6), cpu.x(11)), (700, 0));
        if !verify_enabled() {
            let stats = cpu.jit_stats();
            assert_eq!(stats.native_executions, 1, "{stats:?}");
        }
    }
}

#[test]
fn a_return_to_an_unexpected_address_leaves_the_region() {
    // The procedure at 16 returns behind the instruction after its call when
    // x6 is odd.
    let program = [
        jal(RA, 16),
        addi(7, 7, 1),
        bne(6, 0, -8),
        ECALL,
        addi(6, 6, -1),
        andi(8, 6, 1),
        slli(8, 8, 2),
        add(RA, RA, 8),
        jalr(0, RA, 0),
    ];
    let (cpu, exit) = compare(RiscVConfig::rv64gc(), &program, u64::MAX, |cpu| {
        cpu.set_x(6, 1000);
    });
    assert_eq!(exit, RiscVExit::Ecall);
    assert_eq!(cpu.x(7), 500);
}

#[test]
fn stack_instructions_return_inside_the_region() {
    let zcmp = |xlen| {
        config(
            xlen,
            Isa {
                zcmp: true,
                ..Isa::rv64gc()
            },
        )
    };
    // `cm.push {ra, s0-s1}, -32; c.nop` and `cm.popret {ra, s0-s1}, 32; c.nop`.
    const PUSH: u32 = 0x0001_b862;
    const POPRET: u32 = 0x0001_be62;
    let program = [
        jal(RA, 16),
        addi(12, 12, -1),
        bne(12, 0, -8),
        ECALL,
        PUSH,
        addi(8, 8, 1),
        jal(RA, 12),
        add(10, 10, 8),
        POPRET,
        addi(9, 9, 3),
        jalr(0, RA, 0),
    ];
    for xlen in [Xlen::Rv32, Xlen::Rv64] {
        let (cpu, exit) = compare(zcmp(xlen), &program, u64::MAX, |cpu| {
            cpu.set_x(SP as u8, STACK);
            cpu.set_x(12, 50);
        });
        assert_eq!(exit, RiscVExit::Ecall);
        assert_eq!((cpu.x(8), cpu.x(9), cpu.x(10)), (0, 0, 50));
        if !verify_enabled() {
            let stats = cpu.jit_stats();
            assert_eq!(stats.native_executions, 1, "{stats:?}");
        }
    }
}

/// Procedures that call each other in random places between random integer
/// instructions, memory accesses and forward branches.
fn random_procedures(random: &mut Random) -> Vec<u32> {
    const PROCEDURES: usize = 6;
    // Data registers. x15 holds the address of the data.
    let register = |random: &mut Random| 16 + random.below(8) as u32;
    let mut words = vec![jal(RA, 0), ECALL];
    let mut starts = Vec::new();
    for procedure in 0..PROCEDURES {
        starts.push(words.len());
        words.extend([addi(SP, SP, -8), sd(RA, SP, 0)]);
        for _ in 0..random.below(12) {
            let (rd, rs1, rs2) = (register(random), register(random), register(random));
            let word = match random.below(8) {
                0 | 1 => add(rd, rs1, rs2),
                2 => mul(rd, rs1, rs2),
                3 => addi(rd, rs1, random.below(4096) as i32 - 2048),
                4 => sd(rs1, 15, 8 * random.below(32) as i32),
                5 => ld(rd, 15, 8 * random.below(32) as i32),
                6 => {
                    // Skip the next instruction.
                    words.push(blt(rs1, rs2, 8));
                    andi(rd, rs1, 0xff)
                }
                _ if procedure > 0 => {
                    let callee = starts[random.below(procedure as u64) as usize];
                    let offset = 4 * (callee as i32 - words.len() as i32);
                    jal(RA, offset)
                }
                _ => NOP,
            };
            words.push(word);
        }
        words.extend([ld(RA, SP, 0), addi(SP, SP, 8), jalr(0, RA, 0)]);
    }
    words[0] = jal(RA, 4 * starts[PROCEDURES - 1] as i32);
    words
}

#[test]
fn random_call_graphs_match_direct_execution() {
    let mut random = Random::new(seed_or(0x5ca1_ab1e_0dd5_eed5));
    for round in 0..200 {
        let words = random_procedures(&mut random);
        assert!(CODE as usize + 4 * words.len() < DATA as usize);
        let values: [u64; 8] = std::array::from_fn(|_| random.next());
        let budget = if round % 2 == 0 {
            u64::MAX
        } else {
            random.below(300)
        };
        let (cpu, _) = compare(RiscVConfig::rv64gc(), &words, budget, |cpu| {
            cpu.set_x(SP as u8, STACK);
            cpu.set_x(15, DATA);
            for (register, value) in (16..).zip(values) {
                cpu.set_x(register, value);
            }
        });
        let stats = cpu.jit_stats();
        assert!(
            stats.native_executions <= 1 || verify_enabled(),
            "round {round}: {stats:?}"
        );
    }
}
