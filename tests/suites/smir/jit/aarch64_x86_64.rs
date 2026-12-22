//! End-to-end AArch64 guest -> x86-64 host SMIR JIT differential tests.
//!
//! Exercises:
//! 1. Production `AArch64Cpu` bounded JIT promotion (`step_system`) vs pure
//!    interpreter (`set_jit_enabled(false)`) across hot integer loops, memory
//!    loads/stores + unmapped fault non-replay, LSE atomics (`LDADDAL`,
//!    `CASAL`, `CASPAL`), scalar FP across all FPCR rounding modes + NaNs +
//!    FPSR flags, NEON SSE2 + helper-backed saturating (`QC`)/long/narrow/
//!    `ZIP1`/`TBL`/`ADDV`, CRC32C, and PAuth (`PACIASP`/`AUTIASP`).
//! 2. Direct `Aarch64X86_64Lowerer` + `ExecMem::run_aarch64` multi-block hot
//!    loops and helper-backed FP/SIMD parity against `AArch64Cpu`.

#![cfg(all(feature = "smir-jit", target_arch = "x86_64"))]

use std::collections::HashMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};

use rax::isa::arm::common::memory::{ArmMemory, FlatMemory, MemResult, MemoryError, MmioHandler};
use rax::isa::arm::{AArch64Config, AArch64Cpu, ArmCpu, ArmError, ArmFeatures, CpuExit};
use rax::smir::ir::Terminator;
use rax::smir::ir::types::SourceArch;
use rax::smir::lift::aarch64::Aarch64Lifter;
use rax::smir::lift::{LiftContext, MemoryReader, SmirLifter};
use rax::smir::lower::SmirLowerer;
use rax::smir::lower::cross::aarch64_guest_to_x86_64_host::Aarch64X86_64Lowerer;
use rax::smir::lower::runtime::{
    Aarch64GuestRegs, ExecMem, aarch64_x86_fp_helper, aarch64_x86_simd_helper,
    is_aarch64_x86_64_native_safe_excluding,
};
use rax::smir::optimize::{OptLevel, optimize_function};

const CODE_ADDR: u64 = 0x1000;
const DATA_ADDR: u64 = 0x4000;
const MEM_SIZE: usize = 0x10000;

fn encode_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn make_cpu(words: &[u32], features: ArmFeatures, jit_enabled: bool, jit_mem: bool) -> AArch64Cpu {
    let mut cfg = AArch64Config::default();
    cfg.features |= features;
    cfg.gic_config = None;
    let mut cpu = AArch64Cpu::new(cfg, Box::new(FlatMemory::new(0, MEM_SIZE)));
    cpu.write_memory(CODE_ADDR, &encode_words(words)).unwrap();
    cpu.set_pc(CODE_ADDR);
    cpu.set_current_sp(0x8000);
    cpu.set_jit_enabled(jit_enabled);
    cpu.set_jit_mem(jit_mem);
    cpu
}

fn assert_cpu_parity(jit: &AArch64Cpu, interp: &AArch64Cpu, context: &str) {
    assert_eq!(jit.get_pc(), interp.get_pc(), "{context}: pc mismatch");
    assert_eq!(jit.get_sp(), interp.get_sp(), "{context}: sp mismatch");
    assert_eq!(
        jit.nzcv_bits(),
        interp.nzcv_bits(),
        "{context}: nzcv mismatch"
    );
    assert_eq!(
        jit.get_fpcr().unwrap(),
        interp.get_fpcr().unwrap(),
        "{context}: fpcr mismatch"
    );
    assert_eq!(
        jit.get_fpsr().unwrap(),
        interp.get_fpsr().unwrap(),
        "{context}: fpsr mismatch"
    );
    assert_eq!(
        jit.instruction_count(),
        interp.instruction_count(),
        "{context}: insn_count mismatch"
    );
    for i in 0..31 {
        assert_eq!(jit.get_x(i), interp.get_x(i), "{context}: X{i} mismatch");
    }
    for i in 0..32 {
        assert_eq!(
            jit.get_simd(i),
            interp.get_simd(i),
            "{context}: V{i} mismatch"
        );
    }
}

fn run_until_pc(cpu: &mut AArch64Cpu, stop_pc: u64, max_steps: usize) -> usize {
    for step in 0..max_steps {
        if cpu.get_pc() == stop_pc {
            return step;
        }
        match cpu.step_system_with_fault_exit() {
            Ok(CpuExit::Continue) => {}
            other => panic!(
                "unexpected exit at step {step} pc={:#x}: {other:?}",
                cpu.get_pc()
            ),
        }
    }
    panic!(
        "did not reach {stop_pc:#x} within {max_steps} steps; pc={:#x}",
        cpu.get_pc()
    );
}

fn cbnz_x2_back(insns_back: i32) -> u32 {
    let imm19 = ((-insns_back) as u32) & 0x7ffff;
    0xb500_0002 | (imm19 << 5)
}

#[test]
fn hot_integer_and_crc32c_loop_matches_interpreter() {
    // 0: add x0, x0, x1
    // 1: crc32cx w0, w0, x1
    // 2: sub x2, x2, #1
    // 3: cbnz x2, .-12 (back to 0)
    // 4: brk #0
    let program = [
        0x8b01_0000,
        0x9ac1_5c00,
        0xd100_0442,
        cbnz_x2_back(3),
        0xd420_0000,
    ];
    let init = |cpu: &mut AArch64Cpu| {
        cpu.set_x(0, 0x1234_5678);
        cpu.set_x(1, 0x0123_4567_89ab_cdef);
        cpu.set_x(2, 160); // > hot threshold (64), exercises JIT promotion & execution
    };

    let mut interp = make_cpu(&program, ArmFeatures::CRC32, false, false);
    let mut jit = make_cpu(&program, ArmFeatures::CRC32, true, false);
    init(&mut interp);
    init(&mut jit);

    let stop_pc = CODE_ADDR + (program.len() as u64 - 1) * 4;
    let s_interp = run_until_pc(&mut interp, stop_pc, 2000);
    let s_jit = run_until_pc(&mut jit, stop_pc, 2000);
    assert_eq!(s_jit, s_interp);
    assert_cpu_parity(&jit, &interp, "hot_integer_and_crc32c_loop");
}

#[test]
fn hot_scalar_fp_loop_all_rounding_modes_nans_and_fpsr_match_interpreter() {
    // Exercise FADD, FSUB, FMUL, FDIV, FSQRT, FMADD, FCMP, FCVT, SCVTF, FCVTZS, FRINTN
    // in a hot loop (>64 iterations) under all 4 FPCR rounding modes.
    let program = [
        0x1e62_2820, // fadd d0, d1, d2
        0x1e62_3803, // fsub d3, d0, d2
        0x1e61_0864, // fmul d4, d3, d1
        0x1e62_1885, // fdiv d5, d4, d2
        0x1e61_c0a6, // fsqrt d6, d5
        0x1f42_0c27, // fmadd d7, d1, d2, d3
        0x1e60_20e0, // fcmp d7, d0
        0x1e62_40e8, // fcvt s8, d7
        0x9e62_0009, // scvtf d9, x0
        0x9e78_012a, // fcvtzs x10, d9
        0x1e64_40eb, // frintn d11, d7
        0x9100_0400, // add x0, x0, #1
        0xd100_0442, // sub x2, x2, #1
        cbnz_x2_back(13),
        0xd420_0000, // brk #0
    ];

    let test_pairs: &[(f64, f64)] = &[
        (3.25, 1.5),
        (-0.0, 0.0),
        (f64::from_bits(0x7ff8_0000_0000_0042), 2.0), // qNaN payload propagation
        (f64::INFINITY, 3.0),
    ];

    for rmode in 0u32..4 {
        for &(a, b) in test_pairs {
            let init = |cpu: &mut AArch64Cpu| {
                cpu.set_fpcr(rmode << 22).unwrap();
                cpu.set_fpsr(0).unwrap();
                cpu.set_x(0, (-17i64) as u64);
                cpu.set_x(2, 80);
                cpu.set_simd(1, u128::from(a.to_bits()));
                cpu.set_simd(2, u128::from(b.to_bits()));
            };
            let mut interp = make_cpu(&program, ArmFeatures::empty(), false, false);
            let mut jit = make_cpu(&program, ArmFeatures::empty(), true, false);
            init(&mut interp);
            init(&mut jit);

            let stop_pc = CODE_ADDR + (program.len() as u64 - 1) * 4;
            run_until_pc(&mut interp, stop_pc, 4000);
            run_until_pc(&mut jit, stop_pc, 4000);
            assert_cpu_parity(&jit, &interp, &format!("fp rmode={rmode} a={a:?} b={b:?}"));
        }
    }
}

#[test]
fn hot_neon_sse2_and_helper_ops_match_interpreter_including_qc() {
    // Mix SSE2-inline (ADD/SUB), FP NEON (FADD), saturating (SQADD -> sets FPSR.QC),
    // long/narrow (SADDL/SQXTN), permute (ZIP1), table lookup (TBL), and VReduce (ADDV).
    let program = [
        0x4ea2_8420, // add v0.4s, v1.4s, v2.4s
        0x6e22_8403, // sub v3.16b, v0.16b, v2.16b
        0x4e22_d424, // fadd v4.4s, v1.4s, v2.4s
        0x4e62_0c25, // sqadd v5.8h, v1.8h, v2.8h  (saturates -> FPSR.QC)
        0x0e62_0026, // saddl v6.4s, v1.4h, v2.4h
        0x0e61_48c7, // sqxtn v7.4h, v6.4s
        0x4e82_3828, // zip1 v8.4s, v1.4s, v2.4s
        0x4e03_2029, // tbl v9.16b, {v1.16b, v2.16b}, v3.16b
        0x4eb1_b82a, // addv s10, v1.4s
        0xd100_0442, // sub x2, x2, #1
        cbnz_x2_back(10),
        0xd420_0000, // brk #0
    ];

    let init = |cpu: &mut AArch64Cpu| {
        cpu.set_fpsr(0).unwrap();
        cpu.set_x(2, 90);
        // Set V1/V2 with values that saturate signed 16-bit addition (0x7fff + 0x0002)
        // and carry non-trivial float32 patterns + byte indices for TBL.
        cpu.set_simd(1, 0x7fff_4040_0000_3f80_0000_7fff_0102_0304u128);
        cpu.set_simd(2, 0x0005_4000_0000_3f00_0000_0002_1011_1213u128);
    };

    let mut interp = make_cpu(&program, ArmFeatures::empty(), false, false);
    let mut jit = make_cpu(&program, ArmFeatures::empty(), true, false);
    init(&mut interp);
    init(&mut jit);

    let stop_pc = CODE_ADDR + (program.len() as u64 - 1) * 4;
    run_until_pc(&mut interp, stop_pc, 4000);
    run_until_pc(&mut jit, stop_pc, 4000);
    assert_cpu_parity(&jit, &interp, "hot_neon_loop");
    assert_ne!(
        jit.get_fpsr().unwrap() & (1 << 27),
        0,
        "SQADD saturation must set sticky FPSR.QC"
    );
}

#[test]
fn hot_memory_and_lse_atomics_match_interpreter() {
    // 0: ldr x3, [x1]
    // 1: str x3, [x1, #8]
    // 2: ldaddal x2, x0, [x1]
    // 3: casal x4, x5, [x1]
    // 4: caspal x6, x7, x8, x9, [x1]
    // 5: sub x10, x10, #1
    // 6: cbnz x10, .-24
    // 7: brk #0
    let cbnz_x10_back6 = 0xb500_000a | ((((-6i32) as u32) & 0x7ffff) << 5);
    let program = [
        0xf940_0023,
        0xf900_0423,
        0xf8e2_0020,
        0xc8e4_fc25,
        0x4866_fc28,
        0xd100_054a,
        cbnz_x10_back6,
        0xd420_0000,
    ];

    let init = |cpu: &mut AArch64Cpu| {
        cpu.write_memory(DATA_ADDR, &100u64.to_le_bytes()).unwrap();
        cpu.write_memory(DATA_ADDR + 8, &200u64.to_le_bytes())
            .unwrap();
        cpu.set_x(1, DATA_ADDR);
        cpu.set_x(2, 3);
        cpu.set_x(4, 103); // matches on first iteration after LDADDAL
        cpu.set_x(5, 500);
        cpu.set_x(6, 500);
        cpu.set_x(7, 100); // written to [DATA_ADDR+8] by STR
        cpu.set_x(8, 0x1111);
        cpu.set_x(9, 0x2222);
        cpu.set_x(10, 90);
    };

    let mut interp = make_cpu(&program, ArmFeatures::LSE, false, true);
    let mut jit = make_cpu(&program, ArmFeatures::LSE, true, true);
    init(&mut interp);
    init(&mut jit);

    let stop_pc = CODE_ADDR + (program.len() as u64 - 1) * 4;
    run_until_pc(&mut interp, stop_pc, 4000);
    run_until_pc(&mut jit, stop_pc, 4000);
    assert_cpu_parity(&jit, &interp, "hot_memory_and_lse_atomics");

    let mem_interp = interp.read_memory(DATA_ADDR, 16).unwrap();
    let mem_jit = jit.read_memory(DATA_ADDR, 16).unwrap();
    assert_eq!(mem_jit, mem_interp, "guest memory must match interpreter");
}

#[test]
fn hot_pauth_paciasp_autiasp_matches_interpreter() {
    // 0: paciasp
    // 1: autiasp
    // 2: sub x2, x2, #1
    // 3: cbnz x2, .-12
    // 4: brk #0
    let program = [
        0xd503_233f,
        0xd503_23bf,
        0xd100_0442,
        cbnz_x2_back(3),
        0xd420_0000,
    ];
    let init = |cpu: &mut AArch64Cpu| {
        cpu.set_x(30, 0x0000_0000_0000_1234);
        cpu.set_x(2, 90);
    };
    let mut interp = make_cpu(&program, ArmFeatures::PACA, false, false);
    let mut jit = make_cpu(&program, ArmFeatures::PACA, true, false);
    init(&mut interp);
    init(&mut jit);

    let stop_pc = CODE_ADDR + (program.len() as u64 - 1) * 4;
    run_until_pc(&mut interp, stop_pc, 2000);
    run_until_pc(&mut jit, stop_pc, 2000);
    assert_cpu_parity(&jit, &interp, "hot_pauth");
}

#[derive(Debug)]
struct CountingFaultMem {
    ram: FlatMemory,
    fail: Arc<AtomicBool>,
    reads: Arc<Mutex<Vec<u64>>>,
}

impl ArmMemory for CountingFaultMem {
    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        if addr == DATA_ADDR {
            self.reads.lock().unwrap().push(addr);
            if self.fail.load(Ordering::Relaxed) {
                return Err(MemoryError::BusError { addr });
            }
        }
        self.ram.read(addr, buf)
    }
    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        self.ram.write(addr, data)
    }
    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        self.ram.mark_exclusive(addr, size);
    }
    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        self.ram.check_exclusive(addr, size)
    }
    fn clear_exclusive(&mut self) {
        self.ram.clear_exclusive();
    }
    fn requires_alignment(&self) -> bool {
        false
    }
    fn register_mmio(&mut self, base: u64, size: u64, handler: Box<dyn MmioHandler>) {
        self.ram.register_mmio(base, size, handler);
    }
    fn unregister_mmio(&mut self, base: u64) {
        self.ram.unregister_mmio(base);
    }
}

#[test]
fn bounded_jit_memory_fault_does_not_replay_or_corrupt_dest() {
    // Hot LDR X3, [X1] promoted to x86-64 JIT, then the next read faults.
    // The fault must be reported once without replaying the bus access or
    // modifying X3 / PC / insn_count.
    let program = [
        0xf940_0023, // ldr x3, [x1]
        0xd100_0442, // sub x2, x2, #1
        cbnz_x2_back(2),
        0xd420_0000, // brk #0
    ];
    let mut ram = FlatMemory::new(0, MEM_SIZE);
    ram.write(CODE_ADDR, &encode_words(&program)).unwrap();
    ram.write(DATA_ADDR, &0xdead_beef_cafe_babe_u64.to_le_bytes())
        .unwrap();

    let fail = Arc::new(AtomicBool::new(false));
    let reads = Arc::new(Mutex::new(Vec::new()));
    let mut cfg = AArch64Config::default();
    cfg.gic_config = None;
    let mut cpu = AArch64Cpu::new(
        cfg,
        Box::new(CountingFaultMem {
            ram,
            fail: fail.clone(),
            reads: reads.clone(),
        }),
    );
    cpu.set_pc(CODE_ADDR);
    cpu.set_x(1, DATA_ADDR);
    cpu.set_x(2, 100);
    cpu.set_jit_enabled(true);
    cpu.set_jit_mem(true);

    // Run 75 full iterations (225 instructions) so PC=CODE_ADDR is promoted and
    // executing natively via bounded x86-64 JIT.
    for _ in 0..(75 * 3) {
        assert_eq!(
            cpu.step_system_with_fault_exit().unwrap(),
            CpuExit::Continue
        );
    }
    assert_eq!(cpu.get_pc(), CODE_ADDR);
    assert_eq!(cpu.get_x(3), 0xdead_beef_cafe_babe);

    // Arm fault for the next native LDR at CODE_ADDR.
    cpu.set_x(3, 0x5555_6666_7777_8888);
    let insn_before = cpu.instruction_count();
    reads.lock().unwrap().clear();
    fail.store(true, Ordering::Relaxed);

    let err = cpu.step_system_with_fault_exit().unwrap_err();
    assert!(
        matches!(err, ArmError::MemoryError(ref info) if info.address == DATA_ADDR),
        "expected bus fault at DATA_ADDR, got {err:?}"
    );
    assert_eq!(
        reads.lock().unwrap().len(),
        1,
        "faulting native LDR must not replay the bus read"
    );
    assert_eq!(cpu.get_pc(), CODE_ADDR);
    assert_eq!(cpu.get_x(3), 0x5555_6666_7777_8888);
    assert_eq!(cpu.instruction_count(), insn_before);
}

#[test]
fn direct_multiblock_aarch64_x86_64_lowerer_loop_matches_direct_cpu() {
    // Lift a real multi-block AArch64 loop (FP + NEON + integer counter) with
    // Aarch64Lifter, optimize at O2, validate with is_aarch64_x86_64_native_safe_excluding,
    // lower with Aarch64X86_64Lowerer, and execute natively via ExecMem::run_aarch64.
    let program = [
        0x1e62_2820, // fadd d0, d1, d2
        0x4ea2_8420, // add v0.4s, v1.4s, v2.4s (overwrites v0)
        0x4e62_0c25, // sqadd v5.8h, v1.8h, v2.8h
        0x8b01_0000, // add x0, x0, x1
        0xd100_0442, // sub x2, x2, #1
        cbnz_x2_back(5),
        0xd420_0000, // brk #0 (frontier)
    ];
    let bytes = encode_words(&program);

    struct SliceReader<'a>(&'a [u8]);
    impl MemoryReader for SliceReader<'_> {
        fn read(
            &self,
            addr: u64,
            size: usize,
        ) -> Result<Vec<u8>, rax::smir::ir::memory::MemoryError> {
            let off = addr
                .checked_sub(CODE_ADDR)
                .filter(|&o| (o as usize) < self.0.len())
                .ok_or(rax::smir::ir::memory::MemoryError::OutOfBounds { addr })?
                as usize;
            let n = (self.0.len() - off).min(size);
            Ok(self.0[off..off + n].to_vec())
        }
    }

    let mut lifter = Aarch64Lifter::new();
    let mut lctx = LiftContext::new(SourceArch::Aarch64);
    let mut func = lifter
        .lift_function(CODE_ADDR, &SliceReader(&bytes), &mut lctx)
        .expect("lift AArch64 loop");
    optimize_function(&mut func, OptLevel::O2);

    let mut exits = HashMap::new();
    for b in &func.blocks {
        if matches!(
            b.terminator,
            Terminator::Trap { .. }
                | Terminator::Return { .. }
                | Terminator::IndirectBranch { .. }
                | Terminator::Call { .. }
                | Terminator::Unreachable
        ) {
            exits.insert(b.id, b.guest_pc);
        }
    }
    assert!(!exits.is_empty());
    assert!(is_aarch64_x86_64_native_safe_excluding(
        &func, &exits, false
    ));

    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_native_exits(exits);
    let lowered = lowerer.lower_function(&func).expect("lower to x86-64");
    assert!(lowered.relocations.is_empty());
    let exec = ExecMem::new(&lowerer.finalize().unwrap()).unwrap();

    let mut regs = Aarch64GuestRegs::default();
    regs.fp_op_fn = aarch64_x86_fp_helper as usize as u64;
    regs.simd_op_fn = aarch64_x86_simd_helper as usize as u64;
    regs.x[0] = 7;
    regs.x[1] = 13;
    regs.x[2] = 50;
    let v1: u128 = 0x7fff_0001_0002_0003_0004_0005_0006_0007;
    let v2: u128 = 0x0010_0001_0002_0003_0004_0005_0006_0007;
    regs.v[2] = v1 as u64;
    regs.v[3] = (v1 >> 64) as u64;
    regs.v[4] = v2 as u64;
    regs.v[5] = (v2 >> 64) as u64;
    exec.run_aarch64(lowered.entry_offset, &mut regs);

    // Compare against pure interpreter AArch64Cpu
    let mut cpu = make_cpu(&program, ArmFeatures::empty(), false, false);
    cpu.set_x(0, 7);
    cpu.set_x(1, 13);
    cpu.set_x(2, 50);
    cpu.set_simd(1, v1);
    cpu.set_simd(2, v2);
    let stop_pc = CODE_ADDR + (program.len() as u64 - 1) * 4;
    run_until_pc(&mut cpu, stop_pc, 1000);

    assert_eq!(regs.pc, cpu.get_pc());
    assert_eq!(regs.x[0], cpu.get_x(0));
    assert_eq!(regs.x[2], cpu.get_x(2));
    assert_eq!(
        u128::from(regs.v[0]) | (u128::from(regs.v[1]) << 64),
        cpu.get_simd(0)
    );
    assert_eq!(
        u128::from(regs.v[10]) | (u128::from(regs.v[11]) << 64),
        cpu.get_simd(5)
    );
    assert_eq!(regs.fpsr as u32, cpu.get_fpsr().unwrap());
}

#[test]
fn unified_multi_block_jit_chains_bl_ret_with_stp_ldp_and_fast_tlb() {
    // Caller loop at CODE_ADDR:
    //   0: bl callee (+6 words = +24 bytes -> 0x1018)
    //   4: sub x2, x2, #1
    //   8: cbnz x2, -2 (back to 0)
    //  12: brk #0
    //  16: nop
    //  20: nop
    // callee at CODE_ADDR + 24:
    //  24: stp x29, x30, [sp, #-16]!  (0xa9bf_7bfd)
    //  28: ldr x4, [x1]               (0xf940_0024)
    //  32: add x0, x0, x4             (0x8b04_0000)
    //  36: str x0, [x1, #8]           (0xf900_0420)
    //  40: ldp x29, x30, [sp], #16    (0xa8c1_7bfd)
    //  44: ret                        (0xd65f_03c0)
    let program = [
        0x9400_0006, // bl +24 (callee)
        0xd100_0442, // sub x2, x2, #1
        cbnz_x2_back(2),
        0xd420_0000, // brk #0
        0xd503_201f, // nop
        0xd503_201f, // nop
        0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
        0xf940_0024, // ldr x4, [x1]
        0x8b04_0000, // add x0, x0, x4
        0xf900_0420, // str x0, [x1, #8]
        0xa8c1_7bfd, // ldp x29, x30, [sp], #16
        0xd65f_03c0, // ret
    ];

    let setup = |cpu: &mut AArch64Cpu| {
        cpu.write_memory(DATA_ADDR, &7u64.to_le_bytes()).unwrap();
        cpu.set_x(0, 10);
        cpu.set_x(1, DATA_ADDR);
        cpu.set_x(2, 40);
        cpu.set_x(29, 0xaaaa_bbbb_cccc_dddd);
        cpu.set_current_sp(DATA_ADDR + 0x800);
    };

    let mut interp = make_cpu(&program, ArmFeatures::empty(), false, false);
    setup(&mut interp);
    let stop_pc = CODE_ADDR + 12;
    run_until_pc(&mut interp, stop_pc, 2000);

    let mut jit = make_cpu(&program, ArmFeatures::empty(), true, true);
    setup(&mut jit);
    let mut total_native = 0u64;
    for _ in 0..200 {
        if jit.get_pc() == stop_pc {
            break;
        }
        let r = jit.jit_try_multi_block(512);
        if r > 0 {
            total_native += r;
        } else {
            jit.step_system().unwrap();
        }
    }
    assert_eq!(jit.get_pc(), stop_pc);
    assert!(
        total_native >= 40 * 9,
        "expected full loop + callee BL/RET chaining to retire natively, got {total_native}"
    );
    assert_eq!(jit.get_x(0), interp.get_x(0));
    assert_eq!(jit.get_x(2), 0);
    assert_eq!(jit.get_x(29), 0xaaaa_bbbb_cccc_dddd);
    assert_eq!(jit.get_sp(), interp.get_sp());
    let out = jit.read_memory(DATA_ADDR + 8, 8).unwrap();
    assert_eq!(u64::from_le_bytes(out.try_into().unwrap()), 10 + 40 * 7);
}

#[test]
fn pre_index_stp_fault_in_multiblock_jit_preserves_sp_precisely() {
    // 0: add x0, x0, #1           (0x9100_0400)
    // 4: stp x29, x30, [sp, #-16]! (0xa9bf_7bfd) -> faults when SP points to unmapped addr!
    // 8: add x0, x0, #99          (0x9101_8c00)
    // 12: brk #0
    let program = [0x9100_0400, 0xa9bf_7bfd, 0x9101_8c00, 0xd420_0000];
    let mut jit = make_cpu(&program, ArmFeatures::empty(), true, true);
    jit.set_x(0, 5);
    jit.set_x(29, 0x1111);
    jit.set_x(30, 0x2222);
    // Point SP outside FlatMemory (MEM_SIZE = 256 KiB) so STP faults.
    let bad_sp = 0x8000_0000_u64;
    jit.set_current_sp(bad_sp);

    let retired = jit.jit_try_multi_block(64);
    assert_eq!(
        retired, 1,
        "only the instruction before faulting STP retires"
    );
    assert_eq!(jit.get_pc(), CODE_ADDR + 4, "must bail at exact STP PC");
    assert_eq!(jit.get_x(0), 6, "pre-fault ADD must commit");
    assert_eq!(
        jit.get_sp(),
        bad_sp,
        "pre-index writeback MUST NOT mutate SP when STP faults"
    );
}

#[test]
fn smc_write_to_compiled_code_page_bails_and_invalidates_multiblock_cache() {
    // 0: add x0, x0, #1     (0x9100_0400) -> patched to `add x0, x0, #10` (0x9100_2800)
    // 4: str w3, [x1]       (0xb900_0023) -> writes into CODE_ADDR!
    // 8: sub x2, x2, #1     (0xd100_0442)
    // 12: cbnz x2, -3       (cbnz_x2_back(3))
    // 16: brk #0
    let program = [
        0x9100_0400,
        0xb900_0023,
        0xd100_0442,
        cbnz_x2_back(3),
        0xd420_0000,
    ];
    let setup = |cpu: &mut AArch64Cpu| {
        cpu.set_x(0, 0);
        cpu.set_x(1, CODE_ADDR);
        cpu.set_x(2, 5);
        cpu.set_x(3, 0x9100_2800); // add x0, x0, #10
    };

    let mut interp = make_cpu(&program, ArmFeatures::empty(), false, false);
    setup(&mut interp);
    let stop_pc = CODE_ADDR + 16;
    run_until_pc(&mut interp, stop_pc, 200);

    let mut jit = make_cpu(&program, ArmFeatures::empty(), true, true);
    setup(&mut jit);
    for _ in 0..200 {
        if jit.get_pc() == stop_pc {
            break;
        }
        if jit.jit_try_multi_block(64) == 0 {
            jit.step_system().unwrap();
        }
    }
    assert_eq!(jit.get_pc(), stop_pc);
    // Iteration 1 adds 1, patches CODE_ADDR to add 10; iterations 2..=5 add 10 each -> 41!
    assert_eq!(interp.get_x(0), 41);
    assert_eq!(jit.get_x(0), 41);
}

#[test]
fn fmsub_fnmadd_fnmsub_and_fixed_ucvtf_and_simd_ldp_stp_match_interpreter() {
    // Exercises SIMD register pairs and the FP multiply-negate forms in one
    // multi-block JIT region that ends at a fixed-point UCVTF from a W register,
    // which the interpreter executes. The fallback callback also counts as
    // retirement, so `rax-isa-arm` checks separately that pairs are lowered:
    //   0: stp q0, q1, [sp, #-32]!  (0xadbf_07e0) -> SIMD pair store
    //   4: ldp q2, q3, [sp], #32    (0xacc2_0fe2) -> SIMD pair load
    //   8: fmsub  d4, d0, d1, d2    (0x1f41_8804) -> d2 - d0*d1
    //  12: fnmadd d5, d0, d1, d2    (0x1f61_0805) -> -d2 - d0*d1
    //  16: fnmsub d6, d0, d1, d2    (0x1f61_8806) -> -d2 + d0*d1
    //  20: ucvtf  s7, w8, #1        (0x1e03_fd07) -> (w8 as f32) / 2.0 (fixed-point!)
    //  24: brk #0
    let program = [
        0xadbf_07e0, // stp q0, q1, [sp, #-32]!
        0xacc2_0fe2, // ldp q2, q3, [sp], #32
        0x1f41_8804, // fmsub  d4, d0, d1, d2
        0x1f61_0805, // fnmadd d5, d0, d1, d2
        0x1f61_8806, // fnmsub d6, d0, d1, d2
        0x1e03_fd07, // ucvtf  s7, w8, #1
        0xd420_0000, // brk #0
    ];
    let setup = |cpu: &mut AArch64Cpu| {
        cpu.set_current_sp(DATA_ADDR + 0x800);
        cpu.set_x(8, 7); // 7 / 2.0 = 3.5f32
        cpu.set_simd(0, u128::from(3.25_f64.to_bits()));
        cpu.set_simd(1, u128::from(2.5_f64.to_bits()));
        cpu.set_simd(2, u128::from(10.0_f64.to_bits()));
    };

    let mut interp = make_cpu(&program, ArmFeatures::empty(), false, false);
    setup(&mut interp);
    let stop_pc = CODE_ADDR + 24;
    run_until_pc(&mut interp, stop_pc, 64);

    let mut jit = make_cpu(&program, ArmFeatures::empty(), true, true);
    setup(&mut jit);
    assert_eq!(
        jit.jit_try_multi_block(64),
        5,
        "one region must cover the pairs and the multiply-negate forms"
    );
    assert_eq!(jit.get_pc(), CODE_ADDR + 20);
    jit.step_system().unwrap();
    assert_eq!(jit.get_pc(), stop_pc);
    assert_eq!(jit.get_sp(), interp.get_sp());
    for reg in 0..8 {
        assert_eq!(jit.get_simd(reg), interp.get_simd(reg), "V{reg} mismatch");
    }
    assert_eq!(jit.get_simd(7) as u32, 3.5_f32.to_bits());
}
