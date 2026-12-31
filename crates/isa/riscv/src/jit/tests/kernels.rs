//! What kernels and firmware do all the time: switches between address spaces,
//! calls to their own mode, fences and waits. None of it needs the interpreter.

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use rax_model_riscv::{FlatMemory, MemResult, Memory, Priv, RiscVConfig, RiscVExit, cause};
use rax_smir::optimize::OptLevel;

use super::super::helpers;
use super::asm::*;
use super::modes::{
    CLEAR, COUNT, EBREAK, INSTRET, MEPC, SATP, SCOUNTEREN, SEPC, SSTATUS, Setup, USER_CALLS,
    handler, passes,
};
use super::translation::{
    A, D, FUNCTIONS, Hart, KERNEL, PROGRAM, R, RAM, U, V, VALUE, VALUES, W, entry, leaf, satp, xor,
};
use super::{CODE, MEMORY_LEN, cpu_with_code};
use crate::cpu::RiscVCpu;
use crate::cpu::spin_wait::HINTS;
use crate::jit::verify_enabled;

/// Global pages belong to every address space.
const G: u64 = 1 << 5;

const PAUSE: u32 = 0x0100_000f;
const WRS_NTO: u32 = 0x00d0_0073;
const WRS_STO: u32 = 0x01d0_0073;

/// Every call of a task continues in the next one, which has other code at the
/// same address. All of them have the kernel, in global pages or in their own.
#[test]
fn switches_between_tasks_need_no_runtime() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7), addi(6, 6, 1)]);
    let mut other = program.clone();
    other[3] = addi(8, 8, 1);
    for (tasks, kernel) in [(2, 0), (4, G), (32, G), (32, 0)] {
        // x20 alternates between two page tables, and x19 is the identifier.
        let supervisor = handler(
            SEPC,
            &[
                xor(20, 20, 21),
                addi(19, 19, 1),
                andi(19, 19, tasks - 1),
                slli(18, 19, 44),
                add(18, 18, 20),
                csrrw(0, SATP, 18),
                addi(9, 9, 1),
            ],
            SRET,
        );
        let setup = Setup {
            program: &program,
            supervisor: &supervisor,
            machine: &[0],
            delegated: USER_CALLS,
            prepare: &|hart| {
                hart.words(FUNCTIONS[1], &other);
                for space in 0..2 {
                    let root = (satp(space, 0) & ((1 << 44) - 1)) << 12;
                    hart.double(root + (RAM >> 30) * 8, entry(RAM, KERNEL | kernel));
                }
                hart.cpu.set_x(20, satp(0, 0));
                hart.cpu.set_x(21, satp(0, 0) ^ satp(1, 0));
            },
        };
        let (hart, calls) = setup.compare();
        assert_eq!(hart.cpu.x(6), (3 + 5 + 1) * COUNT / 2, "{tasks} tasks");
        assert_eq!(hart.cpu.x(8), COUNT / 2, "{tasks} tasks");
        assert_eq!(hart.cpu.x(9), COUNT, "{tasks} tasks");
        // The first pass of each task finds its page.
        let expected = 40 + 4 * tasks as u64;
        assert!(
            calls <= expected || verify_enabled(),
            "{tasks} tasks: {calls} calls"
        );
    }
}

/// A supervisor calls itself where such calls are delegated, and firmware always
/// does.
#[test]
fn calls_to_the_own_mode_need_no_runtime() {
    let program = passes(&[ECALL, addi(6, 6, 1)]);
    for (mode, epc, back) in [(Priv::Supervisor, SEPC, SRET), (Priv::Machine, MEPC, MRET)] {
        let own = handler(epc, &[addi(9, 9, 1)], back);
        let (hart, calls) = Setup {
            program: &[0],
            supervisor: &own,
            machine: &own,
            delegated: 1 << cause::ECALL_S,
            prepare: &|hart| {
                hart.words(PROGRAM, &program);
                hart.cpu.set_pc(PROGRAM);
                hart.cpu.set_privilege(mode);
            },
        }
        .compare();
        assert_eq!((hart.cpu.x(6), hart.cpu.x(9)), (COUNT, COUNT), "{mode:?}");
        assert!(calls <= 40 || verify_enabled(), "{mode:?}: {calls} calls");
    }
}

/// Firmware returns with SRET, which leaves machine mode as well.
#[test]
fn a_supervisor_return_of_firmware_needs_no_runtime() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7)]);
    let machine = [
        addi(10, 10, 1),
        csrr(31, MEPC),
        addi(31, 31, 4),
        csrrw(0, SEPC, 31),
        SRET,
    ];
    let (hart, calls) = Setup {
        program: &program,
        supervisor: &[0],
        machine: &machine,
        delegated: 0,
        prepare: &|_| {},
    }
    .compare();
    assert_eq!((hart.cpu.x(6), hart.cpu.x(10)), (3 * COUNT, COUNT));
    assert!(calls <= 40 || verify_enabled(), "{calls} calls");
}

/// A hart gives its host thread away once in [`HINTS`] hints that follow each
/// other closely.
#[test]
fn hints_need_the_runtime_only_in_a_long_wait() {
    for hint in [PAUSE, WRS_NTO, WRS_STO] {
        for (length, long_waits) in [(1, COUNT / u64::from(HINTS)), (80, 0)] {
            let mut body = vec![NOP; length];
            body[0] = hint;
            let program = passes(&body);
            let run = |native: bool| {
                let mut cpu = cpu_with_code(RiscVConfig::rv64gc(), &assemble(&program));
                cpu.set_x(5, COUNT);
                run_to_the_end(&mut cpu, native);
                cpu
            };
            let native = run(true);
            let direct = run(false);
            assert_eq!(native.checkpoint_state(), direct.checkpoint_state());
            assert_eq!(native.spin_wait.last, direct.spin_wait.last);
            assert_eq!(native.spin_wait.hints, direct.spin_wait.hints);
            let stats = native.jit_stats();
            // The runtime executes the EBREAK as well.
            assert!(
                stats.runtime_instructions == long_waits + 1 || verify_enabled(),
                "{hint:#x} {length}: {stats:?}"
            );
        }
    }
}

/// FENCE.I has nothing to do while nobody has changed compiled code. The program
/// stores to its own page, but not to instructions.
#[test]
fn a_fence_for_unchanged_code_needs_no_runtime() {
    for stores in [false, true] {
        let store = if stores { sw(5, 15, 0x7f0) } else { NOP };
        let program = passes(&[store, FENCE_I, jalr(1, 12, 0)]);
        let run = |native: bool| {
            let mut hart = Hart::new(&program);
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(15, PROGRAM);
            run_to_the_end(&mut hart.cpu, native);
            hart
        };
        let before = helpers::calls();
        let native = run(true);
        let calls = helpers::calls() - before;
        let direct = run(false);
        assert_eq!(native.cpu.checkpoint_state(), direct.cpu.checkpoint_state());
        assert!(native.memory() == direct.memory());
        assert_eq!(native.cpu.x(6), COUNT * (3 + 1));

        if verify_enabled() {
            continue;
        }
        let stats = native.cpu.jit_stats();
        assert!(stats.runtime_instructions <= 4, "{stats:?}");
        assert!(stats.native_executions <= 8, "{stats:?}");
        // The runtime performs stores to pages with compiled code.
        let expected = if stores { COUNT } else { 0 };
        assert!(calls <= expected + 16, "{calls} calls");
    }
}

fn run_to_the_end(cpu: &mut RiscVCpu, native: bool) {
    let exit = if native {
        cpu.run_jit(u64::MAX, OptLevel::O2)
    } else {
        cpu.run(u64::MAX)
    };
    assert_eq!(exit, RiscVExit::Ebreak);
}

/// A memory that reports all writes to watched pages, but gives no host address
/// of a page, so that none is watched.
#[derive(Debug)]
struct Unwatched {
    ram: Arc<Mutex<FlatMemory>>,
    epoch: AtomicU64,
}

impl Memory for Unwatched {
    fn read(&self, address: u64, buffer: &mut [u8]) -> MemResult<()> {
        self.ram.lock().unwrap().read(address, buffer)
    }

    fn write(&mut self, address: u64, data: &[u8]) -> MemResult<()> {
        self.ram.lock().unwrap().write(address, data)
    }

    fn probe(&self, address: u64, size: usize, write: bool) -> MemResult<()> {
        self.ram.lock().unwrap().probe(address, size, write)
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        Some(&self.epoch)
    }
}

#[test]
fn a_fence_compares_code_whose_writers_nobody_reports() {
    let program = [FENCE_I, addi(5, 0, 1), EBREAK];
    let mut ram = FlatMemory::new(0, MEMORY_LEN);
    ram.write(CODE, &assemble(&program)).unwrap();
    let ram = Arc::new(Mutex::new(ram));
    let memory = Unwatched {
        ram: ram.clone(),
        epoch: AtomicU64::new(0),
    };
    let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(memory));
    for value in 1..20 {
        let instruction = addi(5, 0, value).to_le_bytes();
        ram.lock().unwrap().write(CODE + 4, &instruction).unwrap();
        cpu.set_pc(CODE);
        run_to_the_end(&mut cpu, true);
        assert_eq!(cpu.x(5), value as u64);
    }
}

/// A memory with another writer, which stores a word to an instruction whenever
/// the hart stores it to `trigger`.
#[derive(Debug)]
struct Crowded {
    ram: FlatMemory,
    trigger: u64,
    instruction: u64,
}

impl Memory for Crowded {
    fn read(&self, address: u64, buffer: &mut [u8]) -> MemResult<()> {
        self.ram.read(address, buffer)
    }

    fn write(&mut self, address: u64, data: &[u8]) -> MemResult<()> {
        self.ram.write(address, data)?;
        if address == self.trigger {
            self.ram.write(self.instruction, data)?;
        }
        Ok(())
    }

    fn probe(&self, address: u64, size: usize, write: bool) -> MemResult<()> {
        self.ram.probe(address, size, write)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        self.ram.jit_ram_page_host_ptr(page, write)
    }

    fn watch_code_page(&mut self, host_page: *const u8) {
        self.ram.watch_code_page(host_page);
    }

    fn unwatch_code_page(&mut self, host_page: *const u8) {
        self.ram.unwatch_code_page(host_page);
    }

    fn code_epoch(&self) -> u64 {
        self.ram.code_epoch()
    }

    fn code_epoch_counter(&self) -> Option<&AtomicU64> {
        self.ram.code_epoch_counter()
    }
}

/// The hart stores to data in the page of its code while somebody else changes
/// the code. Its next fence finds the change behind its own store.
#[test]
fn a_store_of_the_hart_hides_no_other_writer() {
    let program = passes(&[sw(7, 15, 0), xor(7, 7, 16), FENCE_I, addi(6, 6, 1)]);
    let words = [addi(6, 6, 1), addi(6, 6, 9)].map(u64::from);
    let trigger = CODE + 0x800;
    let run = |native: bool| {
        let mut ram = FlatMemory::new(0, MEMORY_LEN);
        ram.write(CODE, &assemble(&program)).unwrap();
        let memory = Crowded {
            ram,
            trigger,
            instruction: CODE + 12,
        };
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(memory));
        cpu.set_pc(CODE);
        cpu.set_x(5, COUNT);
        cpu.set_x(7, words[1]);
        cpu.set_x(15, trigger);
        cpu.set_x(16, words[0] ^ words[1]);
        run_to_the_end(&mut cpu, native);
        cpu
    };
    let (native, direct) = (run(true), run(false));
    assert_eq!(direct.x(6), COUNT / 2 * (1 + 9));
    assert_eq!(native.checkpoint_state(), direct.checkpoint_state());
}

/// A kernel unmaps, maps and fences one page at a time. The code of the kernel
/// and of other address spaces stays available to native exits.
#[test]
fn a_fence_for_a_data_page_keeps_the_code() {
    for (fence, keeps) in [
        (sfence_vma(13, 0), true),
        (sfence_vma(13, 17), true),
        (sfence_vma(0, 18), true),
        (sfence_vma(0, 0), false),
        (sfence_vma(0, 17), false),
    ] {
        let program = passes(&[
            lw(7, 13, 0),
            add(9, 9, 7),
            sd(14, 15, 0),
            fence,
            xor(14, 14, 16),
            jalr(1, 12, 0),
        ]);
        let entries = VALUES.map(|page| entry(page, V | R | W | A | D));
        let run = |native: bool| {
            let mut hart = Hart::new(&program);
            for (register, value) in [
                (5, COUNT),
                (14, entries[1]),
                (15, leaf(0, VALUE)),
                (16, entries[0] ^ entries[1]),
                (17, 1),
                (18, 2),
            ] {
                hart.cpu.set_x(register, value);
            }
            let before = hart.cpu.jit_stats().cache_hits;
            run_to_the_end(&mut hart.cpu, native);
            let lookups = hart.cpu.jit_stats().cache_hits - before;
            (hart, lookups)
        };
        let (native, lookups) = run(true);
        let (direct, _) = run(false);
        // The hart uses a changed entry at the latest after the fence. Without a
        // fence of this space it can use both.
        if fence != sfence_vma(0, 18) {
            assert_eq!(native.cpu.checkpoint_state(), direct.cpu.checkpoint_state());
            assert_eq!(native.cpu.x(9), COUNT / 2 * (3 + 5));
        }
        if verify_enabled() {
            continue;
        }
        let stats = native.cpu.jit_stats();
        assert!(stats.runtime_instructions <= 4, "{fence:#x}: {stats:?}");
        assert!(stats.native_executions <= 8, "{fence:#x}: {stats:?}");
        if keeps {
            assert!(lookups <= 16, "{fence:#x}: {lookups} lookups");
        }
    }
}

/// The last handler of a pass changes the counters that user mode reads.
#[test]
fn a_change_of_the_counter_enables_needs_no_runtime() {
    let program = passes(&[ECALL, csrr(7, INSTRET), add(6, 6, 7)]);
    let changes = [csrrs(0, SCOUNTEREN, 17), csrrw(0, SCOUNTEREN, 18)];
    let supervisor = handler(SEPC, &changes, SRET);
    let (hart, calls) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &[0],
        delegated: USER_CALLS,
        prepare: &|hart| {
            hart.cpu.set_x(17, 1);
            hart.cpu.set_x(18, 4);
        },
    }
    .compare();
    assert_ne!(hart.cpu.x(6), 0);
    assert!(calls <= 40 || verify_enabled(), "{calls} calls");
}

/// The kernel gives a user page away between two calls. A task that keeps
/// running after a fence for its page alone sees the other one.
#[test]
fn a_user_page_can_change_between_calls() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7)]);
    for fence in [sfence_vma(13, 0), sfence_vma(13, 17), sfence_vma(0, 17)] {
        let supervisor = handler(
            SEPC,
            &[
                sd(14, 15, 0),
                fence,
                xor(14, 14, 16),
                csrrs(0, SSTATUS, 11),
                lw(8, 13, 0),
                add(9, 9, 8),
                csrrs(0, SSTATUS, 11) | CLEAR,
            ],
            SRET,
        );
        let entries = VALUES.map(|page| entry(page, KERNEL | U));
        let (hart, _) = Setup {
            program: &program,
            supervisor: &supervisor,
            machine: &[0],
            delegated: USER_CALLS,
            prepare: &|hart| {
                hart.cpu.set_x(11, 1 << 18);
                hart.cpu.set_x(14, entries[1]);
                hart.cpu.set_x(15, leaf(0, VALUE));
                hart.cpu.set_x(16, entries[0] ^ entries[1]);
                hart.cpu.set_x(17, 1);
            },
        }
        .compare();
        assert_eq!(hart.cpu.x(6), COUNT / 2 * (3 + 5), "{fence:#x}");
        assert_eq!(hart.cpu.x(9), COUNT / 2 * (3 + 5), "{fence:#x}");
    }
}

/// Firmware that returns to a supervisor with other page tables.
#[test]
fn firmware_can_change_the_address_space_of_the_supervisor() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7)]);
    let machine = handler(MEPC, &[xor(20, 20, 21), csrrw(0, SATP, 20)], MRET);
    let (hart, calls) = Setup {
        program: &program,
        supervisor: &[0],
        machine: &machine,
        delegated: 0,
        prepare: &|hart| {
            hart.cpu.set_x(20, satp(0, 1));
            hart.cpu.set_x(21, satp(0, 1) ^ satp(1, 2));
        },
    }
    .compare();
    assert_eq!(hart.cpu.x(6), COUNT / 2 * (3 + 5));
    assert!(calls <= 40 || verify_enabled(), "{calls} calls");
}
