//! Production JIT integration tests for `RiscVVcpu` covering all 6 execution
//! and checkpoint invariants.

use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::super::platform::{BASE as CLINT_BASE, LEN as CLINT_LEN, Platform, UART_BASE};
use super::{Caller, RiscVVcpu, RvUserTrap};
use rax_contracts::{RetirementStop, VCpu, VcpuExit};
use rax_core::error::{Error, GuestMemoryFault, MemoryAccessKind};
use rax_core::timing::{ClockMode, RETIREMENT_FREQUENCY_HZ, TimingContext};
use rax_isa_riscv::RiscVConfig;
use rax_memory::FlatTranslation;
use rax_state::snapshot::CpuState;

fn write_words(mem: &GuestMemoryMmap, addr: u64, words: &[u32]) {
    for (idx, word) in words.iter().enumerate() {
        mem.write_slice(&word.to_le_bytes(), GuestAddress(addr + idx as u64 * 4))
            .unwrap();
    }
}

fn addi(rd: u32, rs1: u32, imm: i32) -> u32 {
    (((imm as u32) & 0xfff) << 20) | (rs1 << 15) | (rd << 7) | 0x13
}

fn sb(rs2: u32, rs1: u32, imm: i32) -> u32 {
    let imm = (imm as u32) & 0xfff;
    ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | ((imm & 0x1f) << 7) | 0x23
}

fn sw(rs2: u32, rs1: u32, imm: i32) -> u32 {
    let imm = (imm as u32) & 0xfff;
    ((imm >> 5) << 25) | (rs2 << 20) | (rs1 << 15) | (0b010 << 12) | ((imm & 0x1f) << 7) | 0x23
}

/// Translation mapping only page 0x1000 (RWX) and 0x3000 (RW); page 0x2000 is unmapped.
struct SplitPages;

impl FlatTranslation for SplitPages {
    fn translate(&self, address: u64, access: MemoryAccessKind) -> Result<u64, GuestMemoryFault> {
        let page = address & !0xfff;
        match page {
            0x1000 => Ok(address),
            0x3000 if access != MemoryAccessKind::Fetch => Ok(address),
            _ => Err(GuestMemoryFault::unmapped(address, 1, access)),
        }
    }
}

#[test]
fn system_run_fuses_alu_regions_and_drains_uart_mmio_immediately() {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    // 3 ALU ops fused + sb x6, 0(x5) (UART write) + addi x7, x7, 1 + ecall
    let code = [
        addi(6, 0, b'A' as i32),
        addi(7, 0, 10),
        addi(7, 7, 5),
        sb(6, 5, 0),
        addi(7, 7, 1),
        0x0000_0073, // ecall
    ];
    write_words(&mem, 0x1000, &code);

    let mut jit = RiscVVcpu::new(0, mem.clone());
    let mut direct = RiscVVcpu::new(0, mem);
    jit.set_jit_enabled(true);
    direct.set_jit_enabled(false);

    for vcpu in [&mut jit, &mut direct] {
        vcpu.cpu.set_pc(0x1000);
        vcpu.cpu.set_x(5, UART_BASE);
    }

    let jit_exit = jit.run().unwrap();
    let direct_exit = direct.run().unwrap();
    assert!(
        matches!(jit_exit, VcpuExit::MmioWrite { addr, ref data } if addr == UART_BASE && data == b"A")
    );
    assert!(
        matches!(direct_exit, VcpuExit::MmioWrite { addr, ref data } if addr == UART_BASE && data == b"A")
    );
    // Region stopped immediately at the UART store before `addi x7, x7, 1`.
    assert_eq!(jit.cpu.x(7), 15);
    assert_eq!(jit.instruction_count(), 4);
    assert_eq!(jit.current_pc(), 0x1010);
    assert!(jit.jit_stats().native_executions >= 1);
    assert_eq!(direct.jit_stats().native_executions, 0);

    // Resume after UART exit: completes `addi x7, x7, 1` and hits `ecall` -> Shutdown.
    assert!(matches!(jit.run().unwrap(), VcpuExit::Shutdown));
    assert!(matches!(direct.run().unwrap(), VcpuExit::Shutdown));
    assert_eq!(jit.cpu.x(7), 16);
    assert_eq!(jit.cpu.x(7), direct.cpu.x(7));
}

#[test]
fn step_insn_and_retirement_budget_keep_exact_single_step_and_timer_deadlines() {
    const UNITS_PER_TICK: u64 = RETIREMENT_FREQUENCY_HZ / 10_000_000;
    const MTIP: u64 = 1 << 7;
    const VECTOR: u64 = 0x1800;

    let timing = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let mem = Arc::new(
        GuestMemoryMmap::from_ranges(&[
            (GuestAddress(0), 0x4000),
            (GuestAddress(CLINT_BASE), CLINT_LEN as usize),
        ])
        .unwrap(),
    );
    // Straight-line pure ALU loop: addi x5, x5, 1; addi x5, x5, 1; ...; jal x0, -12
    let code = [
        addi(5, 5, 1),
        addi(5, 5, 1),
        addi(5, 5, 1),
        0xff5f_f06f, // jal x0, -12
    ];
    write_words(&mem, 0x1000, &code);
    // Trap handler at VECTOR: addi x6, x0, 99; ecall
    write_words(&mem, VECTOR, &[addi(6, 0, 99), 0x0000_0073]);

    let platform = Arc::new(Platform::new(1, 0x2000, timing.clone(), true).unwrap());
    platform
        .write(CLINT_BASE + 0x4000, &1u64.to_le_bytes())
        .unwrap();

    let mut hart = RiscVVcpu::new_in_platform(0, mem, RiscVConfig::rv64gc(), platform).unwrap();
    hart.set_jit_enabled(true);
    hart.cpu.set_pc(0x1000);
    hart.cpu.csr_write(0x305, VECTOR).unwrap();
    hart.cpu.csr_write(0x304, MTIP).unwrap();
    hart.cpu.csr_write(0x300, 8).unwrap(); // mstatus.MIE

    // step_insn() must retire strictly 1 instruction even in a straight-line ALU sequence.
    // Native code for one instruction does not pay, so it compiles nothing.
    assert!(hart.step_insn().unwrap().is_none());
    assert_eq!(hart.instruction_count(), 1);
    assert_eq!(hart.cpu.x(5), 1);
    assert_eq!(hart.jit_stats().compilations, 0);

    // Native bursts end exactly at the budget and at the timer assertion.
    let _guard = timing.enter();
    let run1 = hart.run_retirement_budget(UNITS_PER_TICK - 1).unwrap();
    assert!(matches!(run1.stop, RetirementStop::BudgetExhausted));
    assert_eq!(run1.retired, UNITS_PER_TICK - 1);
    assert_eq!(hart.cpu.csr_read(0x344).unwrap() & MTIP, 0);

    // Next 1 retired instruction triggers MTIP; the following step takes the interrupt (StateChange).
    let run2 = hart.run_retirement_budget(1).unwrap();
    assert!(matches!(run2.stop, RetirementStop::BudgetExhausted));
    assert_eq!(hart.cpu.csr_read(0x344).unwrap() & MTIP, MTIP);

    let run3 = hart.run_retirement_budget(1).unwrap();
    assert!(matches!(run3.stop, RetirementStop::StateChange));
    assert_eq!(hart.current_pc(), VECTOR);
    let stats = hart.jit_stats();
    assert_ne!(stats.native_executions, 0);
    // Most of the instructions ran in bursts.
    assert!(stats.native_executions + stats.interpreter_fallbacks < UNITS_PER_TICK / 2);
}

#[test]
fn budgets_that_end_anywhere_compile_no_code_of_their_own() {
    const PROGRAM: u64 = 0x1000;
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    // Seven instructions in a loop, so that budgets of 1000 end at each of them.
    let mut code = vec![addi(5, 5, 1); 6];
    code.push(0xfe9f_f06f); // jal x0, -24
    write_words(&mem, PROGRAM, &code);

    let mut hart = RiscVVcpu::new(0, mem);
    hart.set_jit_enabled(true);
    hart.cpu.set_pc(PROGRAM);
    for _ in 0..64 {
        let run = hart.run_retirement_budget(1000).unwrap();
        assert!(matches!(run.stop, RetirementStop::BudgetExhausted));
        assert_eq!(run.retired, 1000);
    }
    assert_eq!(hart.instruction_count(), 64_000);
    assert_eq!(hart.cpu.x(5), 64_000 / 7 * 6 + 64_000 % 7);
    // Budgets start at each instruction, which can therefore have a region. The
    // interpreter executes the last instruction of a budget.
    let stats = hart.jit_stats();
    assert!(stats.compilations <= 7, "{stats:?}");
}

#[test]
fn user_mode_jit_reports_post_step_ecall_ebreak_pc_and_suppresses_lookahead_fault() {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());

    // 1. Multi-insn ALU prefix before ECALL: post-step PC must be exact ECALL PC!
    write_words(
        &mem,
        0x1000,
        &[
            addi(10, 0, 7),
            addi(10, 10, 35),
            0x0000_0073, // ecall at 0x1008
            addi(11, 0, 1),
            0x0010_0073, // ebreak at 0x1010
        ],
    );
    let mut user = RiscVVcpu::new_user(0, mem.clone(), RiscVConfig::rv64gc(), Arc::new(SplitPages));
    user.set_jit_enabled(true);
    user.cpu.set_pc(0x1000);

    assert!(matches!(user.run().unwrap(), VcpuExit::SystemCall));
    assert_eq!(user.cpu.x(10), 42);
    assert_eq!(user.current_pc(), 0x100c);
    assert_eq!(
        user.take_user_trap(),
        Some(RvUserTrap::Ecall { pc: 0x1008 })
    );
    assert!(user.jit_stats().native_executions >= 1);

    // Resume from 0x100c -> executes addi at 0x100c, then hits EBREAK at 0x1010.
    let err = user.run().unwrap_err();
    assert!(matches!(err, Error::GuestEvent { vector: 3 }));
    assert_eq!(user.cpu.x(11), 1);
    assert_eq!(user.current_pc(), 0x1010);
    assert_eq!(
        user.take_user_trap(),
        Some(RvUserTrap::Exception {
            cause: 3,
            tval: 0x1010,
            pc: 0x1010,
        })
    );

    // 2. Speculative lookahead into unmapped page 0x2000 from 0x1ff8..0x2000:
    //    `prepare_native_region` fetches 0x1ff8 (addi), 0x1ffc (addi), then
    //    speculatively probes 0x2000 (unmapped!). That lookahead fault MUST be
    //    cleared before executing the 2-insn region so `last_fault` stays None.
    write_words(
        &mem,
        0x1ff8,
        &[
            addi(5, 0, 10),
            addi(5, 5, 32), // at 0x1ffc; lookahead probes unmapped 0x2000
        ],
    );
    let mut user2 =
        RiscVVcpu::new_user(0, mem.clone(), RiscVConfig::rv64gc(), Arc::new(SplitPages));
    user2.set_jit_enabled(true);
    user2.cpu.set_pc(0x1ff8);

    let (exit, consumed) = user2.step_user(Caller::Run, 16).unwrap();
    assert!(exit.is_none());
    assert_eq!(consumed, 2);
    assert_eq!(user2.cpu.x(5), 42);
    assert_eq!(user2.current_pc(), 0x2000);
    assert!(
        user2
            .user
            .as_ref()
            .unwrap()
            .last_fault
            .lock()
            .unwrap()
            .is_none(),
        "speculative lookahead fetch fault at 0x2000 must be cleared"
    );

    // 3. A faulting store at 0x1ffc reports its exact write fault address (0x4000).
    write_words(&mem, 0x1ff8, &[addi(5, 0, 123), sw(5, 6, 0)]);
    let mut user3 = RiscVVcpu::new_user(0, mem, RiscVConfig::rv64gc(), Arc::new(SplitPages));
    user3.set_jit_enabled(true);
    user3.cpu.set_pc(0x1ff8);
    user3.cpu.set_x(6, 0x4000); // unmapped write address

    let err = user3.run().unwrap_err();
    match err {
        Error::GuestAccess(fault) => {
            assert_eq!(fault.address, 0x4000, "exact write fault must be reported");
            assert_eq!(fault.access, MemoryAccessKind::Write);
        }
        other => panic!("expected GuestAccess write fault at 0x4000, got {other:?}"),
    }
    assert_eq!(user3.cpu.x(5), 123);
    assert_eq!(user3.current_pc(), 0x1ffc);
}

#[test]
fn checkpoints_exclude_derived_jit_config_and_preserve_target_jit_setting() {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x4000)]).unwrap());
    // addi x5, x5, 1; jal x0, -4
    write_words(&mem, 0x1000, &[addi(5, 5, 1), 0xffdf_f06f]);
    let run = |hart: &mut RiscVVcpu| {
        let result = hart.run_retirement_budget(64).unwrap();
        assert!(matches!(result.stop, RetirementStop::BudgetExhausted));
        assert_eq!(result.retired, 64);
    };

    let mut jit = RiscVVcpu::new(0, mem.clone());
    let mut direct = RiscVVcpu::new(0, mem.clone());
    jit.set_jit_enabled(true);
    direct.set_jit_enabled(false);
    jit.cpu.set_pc(0x1000);
    direct.cpu.set_pc(0x1000);

    run(&mut jit);
    run(&mut direct);
    assert_ne!(jit.jit_stats().native_executions, 0);
    assert_eq!(direct.jit_stats().native_executions, 0);

    // Serialized architectural contexts must be byte-for-byte identical regardless of JIT state.
    let jit_bytes = jit.save_context().unwrap();
    let direct_bytes = direct.save_context().unwrap();
    assert_eq!(jit_bytes, direct_bytes);

    // Restoring into a target preserves the target's own derived `jit_enabled` switch.
    let mut target_off = RiscVVcpu::new(0, mem.clone());
    target_off.set_jit_enabled(false);
    target_off.restore_context(&jit_bytes).unwrap();
    assert!(!target_off.jit_enabled());
    run(&mut target_off);
    assert_eq!(target_off.cpu.x(5), 64);
    assert_eq!(target_off.jit_stats().native_executions, 0);

    let mut target_on = RiscVVcpu::new(0, mem);
    target_on.set_jit_enabled(true);
    target_on.restore_context(&direct_bytes).unwrap();
    assert!(target_on.jit_enabled());
    run(&mut target_on);
    assert_eq!(target_on.cpu.x(5), 64);
    assert_ne!(target_on.jit_stats().native_executions, 0);
    let CpuState::RiscV(state) = target_on.get_state().unwrap() else {
        panic!();
    };
    assert_eq!(state.regs.x[5], 64);
}
