//! One-instruction contract of `RiscVCpu::step_jit`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use rax_model_riscv::{
    FlatMemory, Isa, MemError, Memory, Priv, RiscVConfig, RiscVExit, Trap, Xlen, cause,
};
use rax_smir::optimize::OptLevel;

use super::asm::bne;
use super::{CODE, DATA, MEMORY_LEN, config, cpu_with_code};
use crate::cpu::RiscVCpu;

#[derive(Debug)]
struct CountingMemory {
    bytes: Vec<u8>,
    watched_addr: u64,
    watched_reads: Arc<AtomicUsize>,
}

impl CountingMemory {
    fn new(watched_addr: u64, watched_reads: Arc<AtomicUsize>) -> Self {
        Self {
            bytes: vec![0; MEMORY_LEN],
            watched_addr,
            watched_reads,
        }
    }

    fn range(&self, addr: u64, size: usize) -> Result<std::ops::Range<usize>, MemError> {
        let start = usize::try_from(addr).map_err(|_| MemError::OutOfBounds { addr, size })?;
        let end = start
            .checked_add(size)
            .filter(|end| *end <= self.bytes.len())
            .ok_or(MemError::OutOfBounds { addr, size })?;
        Ok(start..end)
    }
}

impl Memory for CountingMemory {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        if addr == self.watched_addr {
            self.watched_reads.fetch_add(1, Ordering::SeqCst);
        }
        let range = self.range(addr, buf.len())?;
        buf.copy_from_slice(&self.bytes[range]);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), MemError> {
        let range = self.range(addr, data.len())?;
        self.bytes[range].copy_from_slice(data);
        Ok(())
    }
}

fn cpu_with_counted_memory(watched_addr: u64) -> (RiscVCpu, Arc<AtomicUsize>) {
    let reads = Arc::new(AtomicUsize::new(0));
    let memory = CountingMemory::new(watched_addr, Arc::clone(&reads));
    (
        RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(memory)),
        reads,
    )
}

fn lw_x0_from_x1() -> u32 {
    (1 << 15) | (0b010 << 12) | 0x03
}

fn cpu_with_word(word: u32) -> RiscVCpu {
    cpu_with_config_word(RiscVConfig::rv64gc(), word)
}

fn cpu_with_config_word(config: RiscVConfig, word: u32) -> RiscVCpu {
    cpu_with_code(config, &word.to_le_bytes())
}

#[test]
fn jit_fallback_counts_only_normally_completed_instructions_as_retired() {
    for level in [OptLevel::O0, OptLevel::O2] {
        for (word, expected_exit, expected_instret) in [
            (0x1050_0073, RiscVExit::Wfi, 1),
            (0x0000_0073, RiscVExit::Ecall, 0),
            (0x0010_0073, RiscVExit::Ebreak, 0),
        ] {
            let mut cpu = cpu_with_word(word);
            assert_eq!(cpu.step_jit(level), expected_exit, "{level:?}");
            assert_eq!(cpu.cycle, 1, "{level:?}, word={word:#010x}");
            assert_eq!(
                cpu.instret(),
                expected_instret,
                "{level:?}, word={word:#010x}"
            );
        }
    }
}

#[test]
fn jit_fallback_rejects_rv32_only_counter_high_csrs_on_rv64() {
    for level in [OptLevel::O0, OptLevel::O2] {
        let mut cpu = cpu_with_word(0xC800_20F3); // csrr x1, cycleh
        cpu.set_x(1, 0xfeed_face);
        assert_eq!(
            cpu.step_jit(level),
            RiscVExit::Trap(Trap::illegal(0)),
            "{level:?}"
        );
        assert_eq!(cpu.x(1), 0xfeed_face, "{level:?}");
        assert_eq!(cpu.instret(), 0, "{level:?}");
    }
}

#[test]
fn jit_fallback_preserves_csr_privilege_and_counter_traps() {
    let cases = [
        (0x3050_20f3, Trap::illegal(0x3050_20f3)), // csrr x1, mtvec
        (0xc000_20f3, Trap::illegal(0)),           // csrr x1, cycle with CY=0
    ];
    for level in [OptLevel::O0, OptLevel::O2] {
        for (word, trap) in cases {
            let mut cpu = cpu_with_word(word);
            cpu.set_privilege(Priv::User);
            cpu.set_x(1, 0xfeed_face);
            assert_eq!(cpu.step_jit(level), RiscVExit::Trap(trap), "{level:?}");
            assert_eq!(cpu.x(1), 0xfeed_face, "{level:?}");
            assert_eq!(cpu.instret(), 0, "{level:?}");
            assert_eq!(cpu.jit_stats().native_executions, 0, "{level:?}");
            assert_eq!(cpu.jit_stats().interpreter_fallbacks, 1, "{level:?}");
        }
    }
}

#[test]
fn jit_checks_fetch_alignment_before_execution() {
    let config = RiscVConfig::rv32(Isa {
        c: false,
        ..Isa::rv64gc()
    });
    for level in [OptLevel::O0, OptLevel::O2] {
        let mut cpu = RiscVCpu::new(config, Box::new(FlatMemory::new(0, MEMORY_LEN)));
        cpu.write_memory(CODE + 2, &0x0000_0013u32.to_le_bytes())
            .unwrap();
        cpu.set_pc(CODE + 2);
        assert_eq!(
            cpu.step_jit(level),
            RiscVExit::Trap(Trap {
                cause: cause::INSTR_MISALIGNED,
                tval: CODE + 2,
            }),
            "{level:?}"
        );
        assert_eq!(cpu.cycle, 0, "{level:?}");
        assert_eq!(cpu.instret(), 0, "{level:?}");
        assert_eq!(cpu.jit_stats().native_executions, 0, "{level:?}");
        assert_eq!(cpu.jit_stats().interpreter_fallbacks, 0, "{level:?}");
    }
}

#[test]
fn jit_executes_rv32_zfa_doubleword_moves_at_o0_and_o2() {
    let config = RiscVConfig::rv32(Isa::rv64gc());
    let fmvh_x_d = (0b1110001 << 25) | (1 << 20) | (10 << 15) | (11 << 7) | 0x53;
    let fmvp_d_x = (0b1011001 << 25) | (12 << 20) | (11 << 15) | (10 << 7) | 0x53;

    for level in [OptLevel::O0, OptLevel::O2] {
        let mut high = cpu_with_config_word(config, fmvh_x_d);
        high.set_f(10, 0x89ab_cdef_0123_4567);
        assert_eq!(high.step_jit(level), RiscVExit::Continue, "{level:?}");
        assert_eq!(high.x(11), 0x89ab_cdef, "{level:?}");
        assert_eq!(high.jit_stats().native_executions, 1, "{level:?}");

        let mut pack = cpu_with_config_word(config, fmvp_d_x);
        pack.set_x(11, 0x7654_3210);
        pack.set_x(12, 0xfedc_ba98);
        assert_eq!(pack.step_jit(level), RiscVExit::Continue, "{level:?}");
        assert_eq!(pack.f(10), 0xfedc_ba98_7654_3210, "{level:?}");
        assert_eq!(pack.jit_stats().native_executions, 1, "{level:?}");
    }
}

#[test]
fn jit_executes_hlvx_wu_on_rv32_at_o0_and_o2() {
    let config = RiscVConfig::rv32(Isa::rv64gc());
    let hlvx_wu = (0x34 << 25) | (3 << 20) | (10 << 15) | (0b100 << 12) | (5 << 7) | 0x73;

    for level in [OptLevel::O0, OptLevel::O2] {
        let mut cpu = cpu_with_config_word(config, hlvx_wu);
        cpu.write_memory(DATA, &0xfedc_ba98u32.to_le_bytes())
            .unwrap();
        cpu.set_x(10, DATA);
        assert_eq!(cpu.step_jit(level), RiscVExit::Continue, "{level:?}");
        assert_eq!(cpu.x(5), 0xfedc_ba98, "{level:?}");
        assert_eq!(cpu.jit_stats().native_executions, 1, "{level:?}");
    }
}

#[test]
fn jit_leaves_predecoded_illegal_compressed_encodings_to_the_interpreter() {
    let full = Isa::rv64gc();
    let cases = [
        ("C.LUI nzimm=0", config(Xlen::Rv64, full), 0x6001),
        ("C.ADDIW rd=x0", config(Xlen::Rv64, full), 0x2005),
        ("RV32 C.SLLI shamt[5]=1", config(Xlen::Rv32, full), 0x1402),
        (
            "C.MUL without M",
            config(Xlen::Rv64, Isa { m: false, ..full }),
            0x9C45,
        ),
        (
            "C.SEXT.B without Zbb",
            config(Xlen::Rv64, Isa { zbb: false, ..full }),
            0x9C65,
        ),
        (
            "C.ZEXT.W without Zba",
            config(Xlen::Rv64, Isa { zba: false, ..full }),
            0x9C71,
        ),
        (
            "C.FLD without D",
            config(Xlen::Rv64, Isa { d: false, ..full }),
            0x2000,
        ),
    ];

    for level in [OptLevel::O0, OptLevel::O2] {
        for (name, config, half) in cases {
            let half: u16 = half;
            let expected = RiscVExit::Trap(Trap::illegal(half.into()));

            let mut direct = cpu_with_code(config, &half.to_le_bytes());
            assert_eq!(direct.step(), expected, "direct: {name}");
            assert_eq!(direct.instret(), 0, "direct: {name}");

            let mut jit = cpu_with_code(config, &half.to_le_bytes());
            assert_eq!(jit.step_jit(level), expected, "{level:?}: {name}");
            assert_eq!(jit.instret(), 0, "{level:?}: {name}");
            assert_eq!(jit.jit_stats().native_executions, 0, "{level:?}: {name}");
            assert_eq!(
                jit.jit_stats().interpreter_fallbacks,
                1,
                "{level:?}: {name}"
            );
        }
    }
}

#[test]
fn jit_leaves_reserved_rv32_shift_immediates_to_the_interpreter() {
    let shift_imm = |funct6: u32, funct3: u32| {
        (funct6 << 26) | (0b10_0000 << 20) | (2 << 15) | (funct3 << 12) | (1 << 7) | 0x13
    };
    let words = [
        shift_imm(0b000000, 0b001), // slli
        shift_imm(0b001010, 0b001), // bseti
        shift_imm(0b010010, 0b001), // bclri
        shift_imm(0b011010, 0b001), // binvi
        shift_imm(0b000000, 0b101), // srli
        shift_imm(0b010000, 0b101), // srai
        shift_imm(0b011000, 0b101), // rori
        shift_imm(0b010010, 0b101), // bexti
    ];
    let config = RiscVConfig::rv32(Isa::rv64gc());

    for level in [OptLevel::O0, OptLevel::O2] {
        for word in words {
            let expected = RiscVExit::Trap(Trap::illegal(word));

            let mut direct = cpu_with_config_word(config, word);
            assert_eq!(direct.step(), expected, "direct: {word:#010x}");
            assert_eq!(direct.instret(), 0, "direct: {word:#010x}");

            let mut jit = cpu_with_config_word(config, word);
            assert_eq!(jit.step_jit(level), expected, "{level:?}: {word:#010x}");
            assert_eq!(jit.instret(), 0, "{level:?}: {word:#010x}");
            assert_eq!(
                jit.jit_stats().native_executions,
                0,
                "{level:?}: {word:#010x}"
            );
            assert_eq!(
                jit.jit_stats().interpreter_fallbacks,
                1,
                "{level:?}: {word:#010x}"
            );
        }
    }
}

#[test]
fn a_conditional_branch_is_one_native_step_on_both_sides() {
    for level in [OptLevel::O0, OptLevel::O2] {
        for (value, target) in [(0, CODE + 4), (1, CODE - 8)] {
            let mut cpu = cpu_with_word(bne(5, 0, -8));
            cpu.set_x(5, value);
            assert_eq!(cpu.step_jit(level), RiscVExit::Continue);
            assert_eq!((cpu.pc(), cpu.instret()), (target, 1), "{level:?}");
            assert_eq!(cpu.jit_stats().native_executions, 1, "{level:?}");
        }
    }
}

#[test]
fn production_jit_keeps_successful_load_to_x0_side_effects_at_o0_and_o2() {
    for level in [OptLevel::O0, OptLevel::O2] {
        let (mut cpu, reads) = cpu_with_counted_memory(DATA);
        cpu.write_memory(CODE, &lw_x0_from_x1().to_le_bytes())
            .expect("write test instruction");
        cpu.write_memory(DATA, &0x1234_5678u32.to_le_bytes())
            .expect("write test data");
        cpu.set_pc(CODE);
        cpu.set_x(1, DATA);

        assert_eq!(cpu.step_jit(level), RiscVExit::Continue);
        assert_eq!(cpu.x(0), 0);
        assert_eq!(reads.load(Ordering::SeqCst), 1, "{level:?}");
        assert_eq!(cpu.jit_stats().native_executions, 1, "{level:?}");
        assert_eq!(cpu.jit_stats().interpreter_fallbacks, 0, "{level:?}");
    }
}

#[test]
fn production_jit_keeps_faulting_load_to_x0_at_o0_and_o2() {
    let fault_addr = MEMORY_LEN as u64;
    for level in [OptLevel::O0, OptLevel::O2] {
        let (mut cpu, reads) = cpu_with_counted_memory(fault_addr);
        cpu.write_memory(CODE, &lw_x0_from_x1().to_le_bytes())
            .expect("write test instruction");
        cpu.set_pc(CODE);
        cpu.set_x(1, fault_addr);

        assert_eq!(
            cpu.step_jit(level),
            RiscVExit::Trap(Trap {
                cause: cause::LOAD_ACCESS_FAULT,
                tval: fault_addr,
            }),
            "{level:?}"
        );
        assert_eq!(cpu.x(0), 0);
        assert_eq!(reads.load(Ordering::SeqCst), 1, "{level:?}");
        assert_eq!(cpu.jit_stats().native_executions, 1, "{level:?}");
        assert_eq!(cpu.jit_stats().interpreter_fallbacks, 0, "{level:?}");
    }
}
