//! Track 4 RISC-V JIT, RVV memory fault-precision, Zicboz atomic cbo.zero,
//! bitmanip (`orc.b`/`zip`/`unzip`), and x86-64/AArch64 cross-lowerer parity tests.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use rax::isa::arm::aarch64::{AArch64Config, AArch64Cpu};
use rax::isa::arm::memory::FlatMemory as ArmFlatMemory;
use rax::isa::arm::{ArmCpu, CpuExit as ArmCpuExit};
use rax::isa::riscv::{MemError, MemResult, Memory, Trap};
use rax::smir::ir::CallTarget;
use rax::smir::ir::flags::FlagUpdate;
use rax::smir::ir::types::{Address, AtomicOp, Condition, DispSize, MemWidth, MemoryOrder};
use rax::smir::lower::cross::riscv_guest_to_aarch64_host::RiscVAarch64Lowerer;

use super::*;

#[derive(Debug)]
struct GuardedCountingMemory {
    bytes: Vec<u8>,
    writable_end: usize,
    readable_end: usize,
    writes: Arc<AtomicUsize>,
}

impl GuardedCountingMemory {
    fn new(len: usize, readable_end: usize, writable_end: usize, writes: Arc<AtomicUsize>) -> Self {
        Self {
            bytes: vec![0xa5; len],
            writable_end,
            readable_end,
            writes,
        }
    }
}

impl Memory for GuardedCountingMemory {
    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        let start = usize::try_from(addr).map_err(|_| MemError::OutOfBounds {
            addr,
            size: buf.len(),
        })?;
        let end = start.checked_add(buf.len()).ok_or(MemError::OutOfBounds {
            addr,
            size: buf.len(),
        })?;
        if end > self.readable_end || end > self.bytes.len() {
            return Err(MemError::OutOfBounds {
                addr,
                size: buf.len(),
            });
        }
        buf.copy_from_slice(&self.bytes[start..end]);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        self.writes.fetch_add(1, Ordering::SeqCst);
        let start = usize::try_from(addr).map_err(|_| MemError::OutOfBounds {
            addr,
            size: data.len(),
        })?;
        let end = start.checked_add(data.len()).ok_or(MemError::OutOfBounds {
            addr,
            size: data.len(),
        })?;
        if end > self.writable_end || end > self.bytes.len() {
            return Err(MemError::OutOfBounds {
                addr,
                size: data.len(),
            });
        }
        self.bytes[start..end].copy_from_slice(data);
        Ok(())
    }
}

#[test]
fn production_jit_executes_orcb_zip_unzip_natively() {
    let orcb = (0x287u32 << 20) | (10 << 15) | (0b101 << 12) | (11 << 7) | 0x13;
    let zip = (0x08fu32 << 20) | (10 << 15) | (0b001 << 12) | (11 << 7) | 0x13;
    let unzip = (0x08fu32 << 20) | (10 << 15) | (0b101 << 12) | (11 << 7) | 0x13;

    for level in [OptLevel::O0, OptLevel::O2] {
        // RV64 orc.b
        for &val in &[0u64, 0x0100_8000_ff00_7f81, 0x8000_0000_0000_0000, u64::MAX] {
            let make = || {
                RiscVCpu::new(
                    RiscVConfig::rv64gc(),
                    Box::new(RvMemory::new(0, MEMORY_LEN)),
                )
            };
            let (mut expected, mut actual) = (make(), make());
            for cpu in [&mut expected, &mut actual] {
                write_production_code(cpu, &[orcb]);
                cpu.set_x(10, val);
            }
            assert_eq!(expected.step(), RiscVExit::Continue);
            assert_eq!(actual.step_jit(level), RiscVExit::Continue);
            assert_production_cpu_equivalent(&actual, &expected);
            assert_eq!(actual.jit_stats().native_executions, 1);
            assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);
        }

        // RV32 orc.b, zip, unzip
        let rv32 = RiscVConfig::rv32(RvIsa::rv64gc());
        for &(word, val) in &[
            (orcb, 0x8000_0100u64),
            (orcb, 0x007f_0081u64),
            (zip, 0x1234_5678u64),
            (zip, 0xffff_0000u64),
            (unzip, 0xaaaa_5555u64),
            (unzip, 0x89ab_cdefu64),
        ] {
            let make = || RiscVCpu::new(rv32, Box::new(RvMemory::new(0, MEMORY_LEN)));
            let (mut expected, mut actual) = (make(), make());
            for cpu in [&mut expected, &mut actual] {
                write_production_code(cpu, &[word]);
                cpu.set_x(10, val);
            }
            assert_eq!(expected.step(), RiscVExit::Continue);
            assert_eq!(actual.step_jit(level), RiscVExit::Continue);
            assert_production_cpu_equivalent(&actual, &expected);
            assert_eq!(actual.jit_stats().native_executions, 1);
            assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);
        }
    }
}

#[test]
fn production_jit_executes_rvv_load_store_without_f_and_partial_commit_faults_without_replay() {
    const E32_M1: u64 = 0x10;
    let vle32: u32 = (1 << 25) | (10 << 15) | (6 << 12) | (1 << 7) | 0x07; // vle32.v v1, (x10)
    let vse32: u32 = (1 << 25) | (10 << 15) | (6 << 12) | (1 << 7) | 0x27; // vse32.v v1, (x10)
    let vle32ff: u32 = (1 << 25) | (0b10000 << 20) | (10 << 15) | (6 << 12) | (1 << 7) | 0x07;

    // 1. V enabled without F: vle32.v + vse32.v execute natively.
    let v_only_cfg = RiscVConfig {
        xlen: RvXlen::Rv64,
        isa: RvIsa {
            v: true,
            f: false,
            d: false,
            ..RvIsa::rv_i()
        },
    };
    for level in [OptLevel::O0, OptLevel::O2] {
        let make = || RiscVCpu::new(v_only_cfg, Box::new(RvMemory::new(0, MEMORY_LEN)));
        let (mut expected, mut actual) = (make(), make());
        for cpu in [&mut expected, &mut actual] {
            write_production_code(cpu, &[vle32, vse32]);
            cpu.set_x(10, DATA);
            cpu.set_vl_vtype(2, E32_M1);
            cpu.write_memory(DATA, &0x1122_3344u32.to_le_bytes())
                .unwrap();
            cpu.write_memory(DATA + 4, &0x5566_7788u32.to_le_bytes())
                .unwrap();
        }
        assert_eq!(expected.step(), RiscVExit::Continue);
        assert_eq!(actual.step_jit(level), RiscVExit::Continue);
        assert_production_cpu_equivalent(&actual, &expected);
        assert_eq!(actual.jit_stats().native_executions, 1);
        assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);

        expected.set_x(10, DATA + 0x40);
        actual.set_x(10, DATA + 0x40);
        assert_eq!(expected.step(), RiscVExit::Continue);
        assert_eq!(actual.step_jit(level), RiscVExit::Continue);
        assert_production_cpu_equivalent(&actual, &expected);
        assert_eq!(actual.jit_stats().native_executions, 2);
        assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);
    }

    // 2. Partial-commit faulting vle32.v: 2 valid lanes, 3rd lane OOB -> vstart=2, zero replay.
    let fault_addr = (DATA + 8) as usize;
    for level in [OptLevel::O0, OptLevel::O2] {
        let make = || {
            let writes = Arc::new(AtomicUsize::new(0));
            let mut mem = GuardedCountingMemory::new(MEMORY_LEN, fault_addr, MEMORY_LEN, writes);
            mem.bytes[CODE as usize..CODE as usize + 4].copy_from_slice(&vle32.to_le_bytes());
            mem.bytes[DATA as usize..DATA as usize + 4]
                .copy_from_slice(&0xdead_beefu32.to_le_bytes());
            mem.bytes[DATA as usize + 4..DATA as usize + 8]
                .copy_from_slice(&0xcafe_babeu32.to_le_bytes());
            let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(mem));
            cpu.set_pc(CODE);
            cpu.set_x(10, DATA);
            cpu.set_vl_vtype(4, E32_M1);
            cpu.set_vreg(1, &[0x77; 16]);
            cpu
        };
        let (mut expected, mut actual) = (make(), make());
        let expected_exit = expected.step();
        let actual_exit = actual.step_jit(level);
        assert_eq!(
            actual_exit,
            RiscVExit::Trap(Trap {
                cause: 5, // LOAD_ACCESS_FAULT
                tval: fault_addr as u64,
            })
        );
        assert_eq!(actual_exit, expected_exit);
        assert_eq!(actual.pc(), expected.pc());
        assert_eq!(actual.csr_read(0x341), expected.csr_read(0x341));
        assert_eq!(actual.csr_read(0x342), expected.csr_read(0x342));
        assert_eq!(actual.csr_read(0x343), expected.csr_read(0x343));
        assert_eq!(actual.vl(), expected.vl());
        assert_eq!(actual.vstart(), expected.vstart());
        for reg in 0..32u8 {
            assert_eq!(actual.vreg(reg), expected.vreg(reg), "v{reg}");
        }
        assert_eq!(actual.vstart(), 2);
        assert_eq!(&actual.vreg(1)[0..4], &0xdead_beefu32.to_le_bytes());
        assert_eq!(&actual.vreg(1)[4..8], &0xcafe_babeu32.to_le_bytes());
        assert_eq!(&actual.vreg(1)[8..16], &[0x77; 8]);
        assert_eq!(actual.instret(), 0);
        assert_eq!(actual.jit_stats().native_executions, 1);
        assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);
    }

    // 3. Partial-commit faulting vse32.v: verify element 0 written ONCE (zero replay!).
    let write_limit = (DATA + 4) as usize;
    for level in [OptLevel::O0, OptLevel::O2] {
        let expected_writes = Arc::new(AtomicUsize::new(0));
        let actual_writes = Arc::new(AtomicUsize::new(0));
        let make = |writes: Arc<AtomicUsize>| {
            let mut mem = GuardedCountingMemory::new(MEMORY_LEN, MEMORY_LEN, write_limit, writes);
            mem.bytes[CODE as usize..CODE as usize + 4].copy_from_slice(&vse32.to_le_bytes());
            let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(mem));
            cpu.set_pc(CODE);
            cpu.set_x(10, DATA);
            cpu.set_vl_vtype(2, E32_M1);
            let mut v1 = [0u8; 16];
            v1[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
            v1[4..8].copy_from_slice(&0x9abc_def0u32.to_le_bytes());
            cpu.set_vreg(1, &v1);
            cpu
        };
        let mut expected = make(Arc::clone(&expected_writes));
        let mut actual = make(Arc::clone(&actual_writes));
        let expected_exit = expected.step();
        let actual_exit = actual.step_jit(level);
        assert_eq!(
            actual_exit,
            RiscVExit::Trap(Trap {
                cause: 7, // STORE_ACCESS_FAULT
                tval: write_limit as u64,
            })
        );
        assert_eq!(actual_exit, expected_exit);
        assert_production_cpu_equivalent(&actual, &expected);
        assert_eq!(actual.vstart(), 1);
        assert_eq!(
            actual_writes.load(Ordering::SeqCst),
            expected_writes.load(Ordering::SeqCst),
            "faulting RVV store must not replay earlier elements"
        );
        assert_eq!(actual.jit_stats().native_executions, 1);
        assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);
    }

    // 4. Fault-only-first vle32ff.v: faulting at element 2 trims vl=2 without trapping;
    //    faulting at element 0 traps with vstart=0 and zero replay.
    for (start_addr, expect_trap) in [(DATA, false), (fault_addr as u64, true)] {
        let make = || {
            let writes = Arc::new(AtomicUsize::new(0));
            let mut mem = GuardedCountingMemory::new(MEMORY_LEN, fault_addr, MEMORY_LEN, writes);
            mem.bytes[CODE as usize..CODE as usize + 4].copy_from_slice(&vle32ff.to_le_bytes());
            mem.bytes[DATA as usize..DATA as usize + 4]
                .copy_from_slice(&0x1111_2222u32.to_le_bytes());
            mem.bytes[DATA as usize + 4..DATA as usize + 8]
                .copy_from_slice(&0x3333_4444u32.to_le_bytes());
            let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(mem));
            cpu.set_pc(CODE);
            cpu.set_x(10, start_addr);
            cpu.set_vl_vtype(4, E32_M1);
            cpu
        };
        let (mut expected, mut actual) = (make(), make());
        let expected_exit = expected.step();
        let actual_exit = actual.step_jit(OptLevel::O2);
        assert_eq!(actual_exit, expected_exit);
        assert_eq!(actual.pc(), expected.pc());
        assert_eq!(actual.vl(), expected.vl());
        assert_eq!(actual.vstart(), expected.vstart());
        for reg in 0..32u8 {
            assert_eq!(actual.vreg(reg), expected.vreg(reg), "v{reg}");
        }
        if expect_trap {
            assert!(matches!(actual_exit, RiscVExit::Trap(_)));
            assert_eq!(actual.vstart(), 0);
        } else {
            assert_eq!(actual_exit, RiscVExit::Continue);
            assert_eq!(actual.vl(), 2);
            assert_eq!(actual.vstart(), 0);
        }
        assert_eq!(actual.jit_stats().native_executions, 1);
        assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);
    }
}

#[test]
fn production_jit_executes_zicboz_cbo_zero_atomically_at_o0_and_o2() {
    let cbo_zero = (0x004u32 << 20) | (10 << 15) | (2 << 12) | 0x0f;
    let addi_x10_17 = i_type(17, 10, 0, 10, 0x13);

    for level in [OptLevel::O0, OptLevel::O2] {
        for cfg in [RiscVConfig::rv64gc(), RiscVConfig::rv32(RvIsa::rv64gc())] {
            // Fused ALU + cbo.zero with unaligned pointer inside a 64-byte block.
            let make = || {
                let mut cpu = RiscVCpu::new(cfg, Box::new(RvMemory::new(0, MEMORY_LEN)));
                write_production_code(&mut cpu, &[addi_x10_17, cbo_zero]);
                cpu.set_x(10, DATA + 6); // + 17 = DATA + 23 -> aligns down to DATA
                cpu.write_memory(DATA - 8, &[0xdd; 80]).unwrap();
                cpu
            };
            let (mut expected, mut actual) = (make(), make());
            assert_eq!(expected.run(2), RiscVExit::Continue);
            assert_eq!(actual.run_jit(2, level), RiscVExit::Continue);
            assert_production_cpu_equivalent(&actual, &expected);

            let mut guard_before = [0u8; 8];
            let mut block = [0u8; 64];
            let mut guard_after = [0u8; 8];
            actual.read_memory(DATA - 8, &mut guard_before).unwrap();
            actual.read_memory(DATA, &mut block).unwrap();
            actual.read_memory(DATA + 64, &mut guard_after).unwrap();
            assert_eq!(guard_before, [0xdd; 8]);
            assert_eq!(block, [0x00; 64]);
            assert_eq!(guard_after, [0xdd; 8]);
            assert_eq!(actual.jit_stats().native_executions, 1);
            assert_eq!(actual.jit_stats().interpreter_fallbacks, 0);
        }

        // Faulting cbo.zero on a partially writable 64-byte block must leave ZERO partial writes.
        let writes = Arc::new(AtomicUsize::new(0));
        let mut mem =
            GuardedCountingMemory::new(MEMORY_LEN, MEMORY_LEN, (DATA + 32) as usize, writes);
        mem.bytes[CODE as usize..CODE as usize + 4].copy_from_slice(&cbo_zero.to_le_bytes());
        mem.bytes[DATA as usize..DATA as usize + 64].fill(0x5a);
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(mem));
        cpu.set_pc(CODE);
        cpu.set_x(10, DATA + 19);
        assert_eq!(
            cpu.step_jit(level),
            RiscVExit::Trap(Trap {
                cause: 7, // STORE_ACCESS_FAULT
                tval: DATA,
            })
        );
        let mut after = [0u8; 64];
        cpu.read_memory(DATA, &mut after).unwrap();
        assert_eq!(
            after, [0x5a; 64],
            "faulting cbo.zero must not partially zero bytes before the boundary"
        );
        assert_eq!(cpu.instret(), 0);
        assert_eq!(cpu.jit_stats().native_executions, 1);
        assert_eq!(cpu.jit_stats().interpreter_fallbacks, 0);
    }
}

/// Emulate `RiscVAarch64Lowerer`'s emitted AAPCS64 code on RAX's `AArch64Cpu`
/// interpreter and return the resulting `RiscVGuestRegs`.
fn run_emulated_riscv_aarch64(func: &SmirFunction, initial: RiscVGuestRegs) -> RiscVGuestRegs {
    const A64_CODE: usize = 0x1000;
    const A64_STATE: usize = 0x8000;
    const A64_STACK: u64 = 0xf000;
    const A64_MEM_SIZE: usize = 0x10000;

    let mut lowerer = RiscVAarch64Lowerer::new();
    let lowered = lowerer
        .lower_function(func)
        .expect("RiscVAarch64Lowerer should lower parity function");
    let code = lowerer.finalize().expect("finalize AArch64 code");

    let mut image = vec![0u8; A64_MEM_SIZE];
    image[A64_CODE..A64_CODE + code.len()].copy_from_slice(&code);
    let ret_sentinel = A64_CODE + code.len();
    image[ret_sentinel..ret_sentinel + 4].copy_from_slice(&0xd420_0000u32.to_le_bytes()); // brk #0

    // SAFETY: `RiscVGuestRegs` is `#[repr(C)]` plain old data.
    let state_bytes = unsafe {
        std::slice::from_raw_parts(
            (&initial as *const RiscVGuestRegs).cast::<u8>(),
            std::mem::size_of::<RiscVGuestRegs>(),
        )
    };
    image[A64_STATE..A64_STATE + state_bytes.len()].copy_from_slice(state_bytes);

    let mut cpu = AArch64Cpu::new(
        AArch64Config::default(),
        Box::new(ArmFlatMemory::with_data(0, image)),
    );
    cpu.set_jit_enabled(false);
    cpu.set_pc((A64_CODE + lowered.entry_offset) as u64);
    cpu.set_current_sp(A64_STACK);
    cpu.set_x(0, A64_STATE as u64);
    cpu.set_x(30, ret_sentinel as u64);

    let mut hit_return = false;
    for _ in 0..8192 {
        match cpu.step().expect("emulate lowered AArch64 instruction") {
            ArmCpuExit::Continue => {}
            ArmCpuExit::Breakpoint(_) => {
                assert!(
                    cpu.get_pc() == ret_sentinel as u64 || cpu.get_pc() == ret_sentinel as u64 + 4,
                    "unexpected breakpoint PC {:#x} (sentinel {:#x})",
                    cpu.get_pc(),
                    ret_sentinel
                );
                hit_return = true;
                break;
            }
            other => panic!("unexpected AArch64 emulator exit: {other:?}"),
        }
    }
    assert!(hit_return, "lowered AArch64 function did not return");

    let mut out = RiscVGuestRegs::default();
    let raw = cpu
        .read_memory(A64_STATE as u64, std::mem::size_of::<RiscVGuestRegs>())
        .expect("read RiscVGuestRegs back from AArch64 memory");
    // SAFETY: `RiscVGuestRegs` is `#[repr(C)]` plain old data of matching size.
    unsafe {
        std::ptr::copy_nonoverlapping(
            raw.as_ptr(),
            (&mut out as *mut RiscVGuestRegs).cast::<u8>(),
            raw.len(),
        );
    }
    out
}

fn run_native_riscv_x86_64(func: &SmirFunction, mut state: RiscVGuestRegs) -> RiscVGuestRegs {
    let mut lowerer = RiscVX86_64Lowerer::new();
    let lowered = lowerer
        .lower_function(func)
        .expect("RiscVX86_64Lowerer should lower parity function");
    let code = lowerer.finalize().expect("finalize x86-64 code");
    let executable = ExecMem::new(&code).expect("map x86-64 code");
    executable.run_riscv(lowered.entry_offset, &mut state);
    state
}

fn assert_x86_and_a64_parity(func: &SmirFunction, initial: RiscVGuestRegs) -> RiscVGuestRegs {
    let x86 = run_native_riscv_x86_64(func, initial);
    let a64 = run_emulated_riscv_aarch64(func, initial);
    assert_eq!(x86, a64, "x86-64 and AArch64 RISC-V lowerers diverged");
    x86
}

fn rv_x(n: u8) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::X(n)))
}

fn single_block_func(ops: Vec<SmirOp>, terminator: Terminator) -> SmirFunction {
    let mut func = SmirFunction::new(FunctionId(0), BlockId(0), CODE);
    func.blocks = vec![SmirBlock {
        id: BlockId(0),
        guest_pc: CODE,
        phis: vec![],
        ops,
        terminator,
        extent: None,
        exec_count: 0,
    }];
    func.calling_convention = CallingConv::RiscVStd;
    func
}

#[test]
fn cross_lowerers_parity_neg_truncate_narrow_cmp_and_narrow_shifts() {
    let op = |id: u16, kind: OpKind| SmirOp::new(OpId(id), CODE, kind);

    // 1. Neg & Truncate across W8/W16/W32/W64.
    let func = single_block_func(
        vec![
            op(
                0,
                OpKind::Neg {
                    dst: rv_x(1),
                    src: rv_x(10),
                    width: OpWidth::W8,
                    flags: FlagUpdate::None,
                },
            ),
            op(
                1,
                OpKind::Neg {
                    dst: rv_x(2),
                    src: rv_x(10),
                    width: OpWidth::W16,
                    flags: FlagUpdate::None,
                },
            ),
            op(
                2,
                OpKind::Neg {
                    dst: rv_x(3),
                    src: rv_x(10),
                    width: OpWidth::W32,
                    flags: FlagUpdate::None,
                },
            ),
            op(
                3,
                OpKind::Neg {
                    dst: rv_x(4),
                    src: rv_x(10),
                    width: OpWidth::W64,
                    flags: FlagUpdate::None,
                },
            ),
            op(
                4,
                OpKind::Truncate {
                    dst: rv_x(5),
                    src: rv_x(11),
                    from_width: OpWidth::W64,
                    to_width: OpWidth::W8,
                },
            ),
            op(
                5,
                OpKind::Truncate {
                    dst: rv_x(6),
                    src: rv_x(11),
                    from_width: OpWidth::W64,
                    to_width: OpWidth::W16,
                },
            ),
            op(
                6,
                OpKind::Truncate {
                    dst: rv_x(7),
                    src: rv_x(11),
                    from_width: OpWidth::W64,
                    to_width: OpWidth::W32,
                },
            ),
        ],
        Terminator::Return { values: vec![] },
    );
    let mut init = RiscVGuestRegs::default();
    init.x[10] = 0x1234_5678_9abc_8080;
    init.x[11] = 0xfedc_ba98_7654_3210;
    let out = assert_x86_and_a64_parity(&func, init);
    assert_eq!(out.x[1], 0x80);
    assert_eq!(out.x[2], 0x7f80);
    assert_eq!(out.x[3], (0u32.wrapping_sub(0x9abc_8080)) as u64);
    assert_eq!(out.x[4], 0u64.wrapping_sub(0x1234_5678_9abc_8080));
    assert_eq!(out.x[5], 0x10);
    assert_eq!(out.x[6], 0x3210);
    assert_eq!(out.x[7], 0x7654_3210);

    // 2. W8/W16 Cmp: signed (-1 < +1) vs unsigned (0xff > 0x01), with dirty upper bits!
    for (width, a, b) in [
        (OpWidth::W8, 0xdead_00ffu64, 0xbeef_0001u64),
        (OpWidth::W16, 0xdead_ffffu64, 0xbeef_0001u64),
    ] {
        let cmp_func = single_block_func(
            vec![
                op(
                    0,
                    OpKind::Cmp {
                        src1: rv_x(10),
                        src2: SrcOperand::Reg(rv_x(11)),
                        width,
                    },
                ),
                op(
                    1,
                    OpKind::SetCC {
                        dst: rv_x(1),
                        cond: Condition::Slt,
                        width: OpWidth::W64,
                    },
                ),
                op(
                    2,
                    OpKind::Cmp {
                        src1: rv_x(10),
                        src2: SrcOperand::Reg(rv_x(11)),
                        width,
                    },
                ),
                op(
                    3,
                    OpKind::SetCC {
                        dst: rv_x(2),
                        cond: Condition::Ugt,
                        width: OpWidth::W64,
                    },
                ),
            ],
            Terminator::Return { values: vec![] },
        );
        let mut init = RiscVGuestRegs::default();
        init.x[10] = a;
        init.x[11] = b;
        let out = assert_x86_and_a64_parity(&cmp_func, init);
        assert_eq!(out.x[1], 1, "{width:?} signed -1 < +1");
        assert_eq!(out.x[2], 1, "{width:?} unsigned max > 1");
    }

    // 3. W8/W16 shifts & rotates (imm and reg, including count 0 and count >= width).
    for width in [OpWidth::W8, OpWidth::W16] {
        for &count in &[0i64, 3, 7, 8, 15, 16, 23] {
            let shift_func = single_block_func(
                vec![
                    op(
                        0,
                        OpKind::Shl {
                            dst: rv_x(1),
                            src: rv_x(10),
                            amount: SrcOperand::Imm(count),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        1,
                        OpKind::Shr {
                            dst: rv_x(2),
                            src: rv_x(10),
                            amount: SrcOperand::Imm(count),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        2,
                        OpKind::Sar {
                            dst: rv_x(3),
                            src: rv_x(10),
                            amount: SrcOperand::Imm(count),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        3,
                        OpKind::Ror {
                            dst: rv_x(4),
                            src: rv_x(10),
                            amount: SrcOperand::Imm(count),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        4,
                        OpKind::Rol {
                            dst: rv_x(5),
                            src: rv_x(10),
                            amount: SrcOperand::Imm(count),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        5,
                        OpKind::Shl {
                            dst: rv_x(6),
                            src: rv_x(10),
                            amount: SrcOperand::Reg(rv_x(11)),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        6,
                        OpKind::Shr {
                            dst: rv_x(7),
                            src: rv_x(10),
                            amount: SrcOperand::Reg(rv_x(11)),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        7,
                        OpKind::Sar {
                            dst: rv_x(8),
                            src: rv_x(10),
                            amount: SrcOperand::Reg(rv_x(11)),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        8,
                        OpKind::Ror {
                            dst: rv_x(9),
                            src: rv_x(10),
                            amount: SrcOperand::Reg(rv_x(11)),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                    op(
                        9,
                        OpKind::Rol {
                            dst: rv_x(12),
                            src: rv_x(10),
                            amount: SrcOperand::Reg(rv_x(11)),
                            width,
                            flags: FlagUpdate::None,
                        },
                    ),
                ],
                Terminator::Return { values: vec![] },
            );
            let mut init = RiscVGuestRegs::default();
            init.x[10] = 0xdead_beef_0000_a5c3;
            init.x[11] = count as u64;
            let out = assert_x86_and_a64_parity(&shift_func, init);
            assert_eq!(out.x[1], out.x[6], "{width:?} count={count} shl");
            assert_eq!(out.x[2], out.x[7], "{width:?} count={count} shr");
            assert_eq!(out.x[3], out.x[8], "{width:?} count={count} sar");
            assert_eq!(out.x[4], out.x[9], "{width:?} count={count} ror");
            assert_eq!(out.x[5], out.x[12], "{width:?} count={count} rol");
        }
    }
}

#[test]
fn cross_lowerers_parity_switch_call_tailcall_atomics_and_fail_closed_guards() {
    let op = |id: u16, kind: OpKind| SmirOp::new(OpId(id), CODE, kind);

    // 1. Terminator::Switch with Virtual index -> cases 0, 1, 2, default.
    let v_idx = VReg::Virtual(VirtualId(0));
    let mut switch_func = SmirFunction::new(FunctionId(0), BlockId(0), CODE);
    switch_func.calling_convention = CallingConv::RiscVStd;
    switch_func.blocks = vec![
        SmirBlock {
            id: BlockId(0),
            guest_pc: CODE,
            phis: vec![],
            ops: vec![op(
                0,
                OpKind::Mov {
                    dst: v_idx,
                    src: SrcOperand::Reg(rv_x(10)),
                    width: OpWidth::W64,
                },
            )],
            terminator: Terminator::Switch {
                index: v_idx,
                targets: vec![BlockId(1), BlockId(2), BlockId(3)],
                default: BlockId(4),
            },
            extent: None,
            exec_count: 0,
        },
        SmirBlock {
            id: BlockId(1),
            guest_pc: CODE + 4,
            phis: vec![],
            ops: vec![op(
                1,
                OpKind::Mov {
                    dst: rv_x(11),
                    src: SrcOperand::Imm(100),
                    width: OpWidth::W64,
                },
            )],
            terminator: Terminator::Return { values: vec![] },
            extent: None,
            exec_count: 0,
        },
        SmirBlock {
            id: BlockId(2),
            guest_pc: CODE + 8,
            phis: vec![],
            ops: vec![op(
                2,
                OpKind::Mov {
                    dst: rv_x(11),
                    src: SrcOperand::Imm(200),
                    width: OpWidth::W64,
                },
            )],
            terminator: Terminator::Return { values: vec![] },
            extent: None,
            exec_count: 0,
        },
        SmirBlock {
            id: BlockId(3),
            guest_pc: CODE + 12,
            phis: vec![],
            ops: vec![op(
                3,
                OpKind::Mov {
                    dst: rv_x(11),
                    src: SrcOperand::Imm(300),
                    width: OpWidth::W64,
                },
            )],
            terminator: Terminator::Return { values: vec![] },
            extent: None,
            exec_count: 0,
        },
        SmirBlock {
            id: BlockId(4),
            guest_pc: CODE + 16,
            phis: vec![],
            ops: vec![op(
                4,
                OpKind::Mov {
                    dst: rv_x(11),
                    src: SrcOperand::Imm(999),
                    width: OpWidth::W64,
                },
            )],
            terminator: Terminator::Return { values: vec![] },
            extent: None,
            exec_count: 0,
        },
    ];
    for (idx, expected_val) in [(0, 100), (1, 200), (2, 300), (3, 999), (u64::MAX, 999)] {
        let mut init = RiscVGuestRegs::default();
        init.x[10] = idx;
        let out = assert_x86_and_a64_parity(&switch_func, init);
        assert_eq!(out.x[11], expected_val, "switch index={idx}");
        assert_eq!(out.exit_reason, 0);
    }

    // 2. Terminator::Call & TailCall (GuestAddr and Indirect(Virtual)).
    let v_target = VReg::Virtual(VirtualId(1));
    let call_direct = single_block_func(
        vec![],
        Terminator::Call {
            target: CallTarget::GuestAddr(0x5000),
            args: vec![],
            continuation: BlockId(1),
        },
    );
    let out = assert_x86_and_a64_parity(&call_direct, RiscVGuestRegs::default());
    assert_eq!(out.pc, 0x5000);
    assert_eq!(out.exit_reason, 0);

    let tail_indirect = single_block_func(
        vec![op(
            0,
            OpKind::Mov {
                dst: v_target,
                src: SrcOperand::Reg(rv_x(10)),
                width: OpWidth::W64,
            },
        )],
        Terminator::TailCall {
            target: CallTarget::Indirect(v_target),
            args: vec![v_target],
        },
    );
    let mut init = RiscVGuestRegs::default();
    init.x[10] = 0x6780;
    let out = assert_x86_and_a64_parity(&tail_indirect, init);
    assert_eq!(out.pc, 0x6780);
    assert_eq!(out.exit_reason, 0);

    // 3. B1 / B2 atomics lower cleanly on BOTH x86-64 and AArch64 lowerers.
    for width in [MemWidth::B1, MemWidth::B2] {
        let atomic_func = single_block_func(
            vec![op(
                0,
                OpKind::AtomicRmw {
                    dst: rv_x(1),
                    addr: Address::BaseOffset {
                        base: rv_x(10),
                        offset: 0,
                        disp_size: DispSize::Auto,
                    },
                    src: rv_x(11),
                    op: AtomicOp::Add,
                    width,
                    order: MemoryOrder::AcqRel,
                },
            )],
            Terminator::Return { values: vec![] },
        );
        assert!(
            RiscVX86_64Lowerer::new()
                .lower_function(&atomic_func)
                .is_ok()
        );
        assert!(
            RiscVAarch64Lowerer::new()
                .lower_function(&atomic_func)
                .is_ok()
        );
    }

    // 4. Store(B64, Imm(0)) with null cbo_zero_fn fails closed with EXIT_TRAP (no NULL deref!).
    let cbo_null_func = single_block_func(
        vec![op(
            0,
            OpKind::Store {
                src: VReg::Imm(0),
                addr: Address::Direct(rv_x(10)),
                width: MemWidth::B64,
            },
        )],
        Terminator::Return { values: vec![] },
    );
    let mut init = RiscVGuestRegs::default();
    init.x[10] = DATA;
    init.cbo_zero_fn = 0;
    let out = assert_x86_and_a64_parity(&cbo_null_func, init);
    assert_eq!(out.exit_reason, 1);
    assert_eq!(out.pc, CODE);

    // 5. Fail-closed width guards across BOTH lowerers.
    let invalid_ops = [
        op(
            0,
            OpKind::Bswap {
                dst: rv_x(1),
                src: rv_x(10),
                width: OpWidth::W16,
            },
        ),
        op(
            0,
            OpKind::Clz {
                dst: rv_x(1),
                src: rv_x(10),
                width: OpWidth::W8,
            },
        ),
        op(
            0,
            OpKind::Ctz {
                dst: rv_x(1),
                src: rv_x(10),
                width: OpWidth::W16,
            },
        ),
        op(
            0,
            OpKind::Rbit {
                dst: rv_x(1),
                src: rv_x(10),
                width: OpWidth::W8,
            },
        ),
        op(
            0,
            OpKind::Shl {
                dst: rv_x(1),
                src: rv_x(10),
                amount: SrcOperand::Imm(1),
                width: OpWidth::W128,
                flags: FlagUpdate::None,
            },
        ),
        op(
            0,
            OpKind::Store {
                src: rv_x(11),
                addr: Address::Direct(rv_x(10)),
                width: MemWidth::B64,
            },
        ),
    ];
    for bad in invalid_ops {
        let f = single_block_func(vec![bad.clone()], Terminator::Return { values: vec![] });
        assert!(
            RiscVX86_64Lowerer::new().lower_function(&f).is_err(),
            "x86-64 lowerer should reject {bad:?}"
        );
        assert!(
            RiscVAarch64Lowerer::new().lower_function(&f).is_err(),
            "AArch64 lowerer should reject {bad:?}"
        );
    }
}
