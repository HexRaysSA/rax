//! Native slices of the GSC board compared with single steps.

use super::*;
use crate::riscv::test_asm::{
    EBREAK, ECALL, MRET, WFI, add, addi, andi, bge, bne, csrr, csrw, jal, jalr, jump, lw, sw,
    write_words,
};
use rax_contracts::RetirementStop;

const PROGRAM: u64 = 0x1000;
const HANDLER: u64 = 0x2000;
const DATA: u64 = 0x1_0000;
const MCAUSE: u32 = 0x342;
const MEPC: u32 = 0x341;

fn board(program: u64, configure: impl Fn(&mut GscVcpu)) -> GscVcpu {
    let ranges = [(GuestAddress(0), 0x20_0000)];
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
    let mut cpu = GscVcpu::new(0, memory);
    let mut registers = RiscVRegisters::default();
    registers.pc = program;
    cpu.set_state(&CpuState::riscv(registers)).unwrap();
    configure(&mut cpu);
    cpu
}

fn load(cpu: &GscVcpu, address: u64, words: &[u32]) {
    write_words(&cpu.bridge.mem, address, words);
}

/// Everything a guest or the console shows.
fn observe(cpu: &GscVcpu) -> (Vec<u8>, Vec<u8>, Vec<u8>, u32) {
    let mut memory = vec![0; 0x20_0000];
    cpu.bridge
        .mem
        .read_slice(&mut memory, GuestAddress(0))
        .unwrap();
    let context = rax_core::codec::serialize(&cpu.cpu.checkpoint_state()).unwrap();
    (context, memory, cpu.console(), cpu.reset_count)
}

/// Run two equal boards, one in native slices and one in single steps, and
/// compare them after each of many budgets. Returns the native one.
fn compare(make: impl Fn() -> GscVcpu, runs: u64) -> GscVcpu {
    let (mut native, mut direct) = (make(), make());
    for index in 0..runs {
        let budget = 1 + index * index * 37 % 1500;
        let run = native.run_retirement_budget(budget).unwrap();
        let mut retired = 0;
        let stop = loop {
            if retired == budget {
                break RetirementStop::BudgetExhausted;
            }
            let before = direct.cpu.instret();
            let exit = direct.step_insn().unwrap();
            let delta = direct.cpu.instret() - before;
            retired += delta;
            match exit {
                Some(exit) => break RetirementStop::Exit(exit),
                None if delta == 0 => break RetirementStop::StateChange,
                None => {}
            }
        };
        assert_eq!(run.retired, retired, "run {index}");
        assert_eq!(
            format!("{:?}", run.stop),
            format!("{stop:?}"),
            "run {index}"
        );
        assert!(observe(&native) == observe(&direct), "run {index}");
    }
    let stats = native.cpu.jit_stats();
    assert!(stats.native_executions != 0, "{stats:?}");
    native
}

#[test]
fn a_firmware_loop_sees_the_same_timer_devices_and_traps() {
    let program = [
        lw(6, 13, 0),
        addi(6, 6, 1),
        sw(6, 13),
        add(7, 7, 6),
        addi(5, 5, 1),
        andi(8, 5, 31),
        bne(8, 0, -24),
        // The counter, the console, a kernel call and a wait.
        lw(9, 14, 0),
        add(10, 10, 9),
        sw(17, 15),
        ECALL,
        WFI,
        jump(-48),
    ];
    let handler = [
        csrr(31, MCAUSE),
        bge(31, 0, 24),
        lw(30, 14, 0),
        addi(30, 30, 20),
        sw(30, 16),
        addi(27, 27, 1),
        MRET,
        // Continue after the kernel call.
        csrr(30, MEPC),
        addi(30, 30, 4),
        csrw(MEPC, 30),
        addi(26, 26, 1),
        MRET,
    ];
    let make = || {
        let cpu = board(PROGRAM, |cpu| {
            cpu.cpu.set_x(13, DATA);
            cpu.cpu.set_x(14, TIMER_COUNT_LO);
            cpu.cpu.set_x(15, DEFAULT_UART_BASE + UART_WDATA);
            cpu.cpu.set_x(16, TIMER_COMPARE_LO);
            cpu.cpu.set_x(17, u64::from(b'.'));
            cpu.cpu.csr_write(0x305, HANDLER).unwrap();
            cpu.cpu.csr_write(0x304, MIP_MTIP).unwrap();
            cpu.cpu.csr_write(0x300, 8).unwrap();
            cpu.shared.lock().unwrap().timer_compare = 20;
        });
        load(&cpu, PROGRAM, &program);
        load(&cpu, HANDLER, &handler);
        cpu
    };
    let native = compare(make, 300);
    assert!(native.cpu.x(27) > 50, "timer interrupts");
    assert!(native.cpu.x(26) > 50, "kernel calls");
    assert!(native.console().len() > 50);
}

#[test]
fn hooks_run_between_native_instructions() {
    // A call of the hooked random function, whose own code must not run, and an
    // instruction whose operand another hook replaces.
    let program = AP_RO_VERIFY_RETURN - 16;
    let to_random = (TPM_RAND_GENERATE - program) as i32;
    let make = || {
        let cpu = board(program, |cpu| {
            cpu.ap_ro_stub = true;
            cpu.cpu.set_x(11, DATA);
            cpu.cpu.set_x(12, 8);
        });
        let code = [
            jal(1, to_random),
            add(7, 7, 10),
            addi(12, 12, 1),
            andi(12, 12, 15),
            add(6, 6, 10),
            addi(12, 12, 1),
            jump(-24),
        ];
        load(&cpu, program, &code);
        load(&cpu, TPM_RAND_GENERATE, &[EBREAK]);
        cpu
    };
    let native = compare(make, 100);
    assert!(!native.halted, "the hooked function ran");
    assert_eq!(native.cpu.x(6), 0, "the hook clears the verifier result");
    assert_ne!(native.cpu.x(7), 0);
    assert_ne!(
        native
            .bridge
            .mem
            .read_obj::<u64>(GuestAddress(DATA))
            .unwrap(),
        0
    );
}

#[test]
fn programming_the_flash_changes_the_code_that_runs() {
    let function = DEFAULT_FLASH_IMG_BASE + 0x400;
    let make = || {
        let cpu = board(PROGRAM, |cpu| {
            cpu.cpu.set_x(13, function);
            cpu.cpu.set_x(20, FLASH_TRANS);
            cpu.cpu.set_x(21, (0x400 / 4) << 7);
            cpu.cpu.set_x(22, FLASH_WR_DATA0);
            cpu.cpu.set_x(23, u64::from(addi(5, 5, 1)));
            cpu.cpu.set_x(24, FLASH_WR_DATA1);
            cpu.cpu.set_x(25, u64::from(jalr(0, 1)));
            cpu.cpu.set_x(26, FLASH_PE_EN);
            cpu.cpu.set_x(27, u64::from(FLASH_PE_EN_MAGIC));
            cpu.cpu.set_x(28, FLASH_PE_CONTROL0);
            cpu.cpu.set_x(29, u64::from(FLASH_OP_CR50_PROGRAM));
            cpu.cpu.set_x(18, 200);
        });
        let code = [
            jalr(1, 13),
            addi(6, 6, 1),
            bne(6, 18, -8),
            sw(21, 20),
            sw(23, 22),
            sw(25, 24),
            sw(27, 26),
            sw(29, 28),
            jalr(1, 13),
            jump(-4),
        ];
        load(&cpu, PROGRAM, &code);
        // Programming clears the bit that makes the immediate 3.
        load(&cpu, function, &[addi(5, 5, 3), jalr(0, 1)]);
        cpu
    };
    let native = compare(make, 60);
    let calls = native.cpu.x(5) - 3 * 200;
    assert!(calls > 200, "{calls}");
    // Verification compares every region alone and does not chain them.
    if std::env::var_os("RAX_JIT_VERIFY").is_none() {
        assert!(native.cpu.jit_stats().native_executions < native.cpu.instret() / 100);
    }
}

#[test]
fn a_breakpoint_stops_a_native_loop_at_its_occurrence() {
    let make = || {
        let cpu = board(PROGRAM, |cpu| {
            cpu.break_pc = Some(PROGRAM + 4);
            cpu.break_hit = 1000;
            cpu.break_stop = true;
        });
        load(&cpu, PROGRAM, &[addi(5, 5, 1), addi(6, 6, 1), jump(-8)]);
        cpu
    };
    let mut native = make();
    let run = native.run_retirement_budget(u64::MAX).unwrap();
    assert!(matches!(
        run.stop,
        RetirementStop::Exit(VcpuExit::Unknown(_))
    ));
    assert_eq!((native.cpu.x(5), native.cpu.x(6)), (1000, 999));
    assert_eq!(run.retired, 999 * 3 + 1);
}
