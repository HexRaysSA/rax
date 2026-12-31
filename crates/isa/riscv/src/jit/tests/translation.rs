//! Changes of the address space, page tables and access rules inside regions.
//!
//! Every program runs in one address range that maps RAM onto itself with a
//! 1 GiB page. The tests change the pages of a second range below it.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use rax_model_riscv::{Priv, RiscVConfig, RiscVExit, Trap, cause};
use rax_smir::optimize::OptLevel;

use super::super::helpers;
use super::asm::*;
use super::board::{Board, Controls, DEVICE};
use crate::cpu::RiscVCpu;
use crate::jit::verify_enabled;
use crate::memory::SATP_MODE_SV39;

pub(super) const RAM: u64 = 0x8000_0000;
const RAM_LEN: usize = 0x2_0000;
pub(super) const PROGRAM: u64 = RAM + 0x1000;
const HANDLER: u64 = RAM + 0x2000;
/// Physical pages that the tests map at [`FUNCTION`] and [`VALUE`].
pub(super) const FUNCTIONS: [u64; 2] = [RAM + 0x4000, RAM + 0x5000];
pub(super) const VALUES: [u64; 2] = [RAM + 0x8000, RAM + 0x9000];
/// Tables of two address spaces. Each has a root, a middle and a leaf table.
const TABLES: [u64; 2] = [RAM + 0x1_0000, RAM + 0x1_3000];
const LEAF_OFFSET: u64 = 0x2000;

pub(super) const FUNCTION: u64 = 0x4000;
pub(super) const VALUE: u64 = 0x8000;

const MSTATUS: u32 = 0x300;
const MEDELEG: u32 = 0x302;
const MTVEC: u32 = 0x305;
const MEPC: u32 = 0x341;
const SSTATUS: u32 = 0x100;
const STVEC: u32 = 0x105;
const SEPC: u32 = 0x141;
const STVAL: u32 = 0x143;
const SATP: u32 = 0x180;

const MPRV: u64 = 1 << 17;
const SUM: u64 = 1 << 18;
const MXR: u64 = 1 << 19;
const fn mpp(privilege: u64) -> u64 {
    privilege << 11
}

pub(super) const V: u64 = 1;
pub(super) const R: u64 = 1 << 1;
pub(super) const W: u64 = 1 << 2;
pub(super) const X: u64 = 1 << 3;
pub(super) const U: u64 = 1 << 4;
pub(super) const A: u64 = 1 << 6;
pub(super) const D: u64 = 1 << 7;
pub(super) const KERNEL: u64 = V | R | W | X | A | D;

pub(super) const fn entry(physical: u64, flags: u64) -> u64 {
    physical >> 12 << 10 | flags
}

pub(super) const fn xor(rd: u32, rs1: u32, rs2: u32) -> u32 {
    rs2 << 20 | rs1 << 15 | 4 << 12 | rd << 7 | 0x33
}

pub(super) fn satp(space: usize, identifier: u64) -> u64 {
    (SATP_MODE_SV39 << 60) | (identifier << 44) | (TABLES[space] >> 12)
}

/// Address of the leaf entry that maps `address` in `space`.
pub(super) fn leaf(space: usize, address: u64) -> u64 {
    TABLES[space] + LEAF_OFFSET + (address >> 12) * 8
}

pub(super) struct Hart {
    pub cpu: RiscVCpu,
    controls: Arc<Controls>,
}

impl Hart {
    /// A hart in supervisor mode with both address spaces set up and the first
    /// one selected.
    pub fn new(program: &[u32]) -> Self {
        let executable = RAM..RAM + RAM_LEN as u64;
        let board = Board::new(RAM, RAM_LEN, executable, true);
        let controls = board.controls();
        let mut hart = Self {
            cpu: RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(board)),
            controls,
        };
        hart.words(PROGRAM, program);
        for (index, (function, value)) in FUNCTIONS.into_iter().zip(VALUES).enumerate() {
            // Adds the value of the page and one to x6 or x8.
            let sum = 6 + 2 * index as u32;
            let body = [
                lw(7, 13, 0),
                add(sum, sum, 7),
                addi(sum, sum, 1),
                jalr(0, 1, 0),
            ];
            hart.words(function, &body);
            hart.words(value, &[3 + 2 * index as u32]);

            let root = TABLES[index];
            hart.double(root, entry(root + 0x1000, V));
            hart.double(root + (RAM >> 30) * 8, entry(RAM, KERNEL));
            hart.double(root + 0x1000, entry(root + LEAF_OFFSET, V));
            hart.double(leaf(index, FUNCTION), entry(function, KERNEL));
            hart.double(leaf(index, VALUE), entry(value, KERNEL));
        }
        // Counts the trap in x9, clears x7 and skips the instruction.
        for (vector, code) in [
            (STVEC, [csrr(31, SEPC), csrrw(0, SEPC, 31), SRET]),
            (MTVEC, [csrr(31, MEPC), csrrw(0, MEPC, 31), MRET]),
        ] {
            let address = HANDLER + u64::from(vector);
            let [read, write, back] = code;
            let body = [
                addi(9, 9, 1),
                addi(7, 0, 0),
                read,
                addi(31, 31, 4),
                write,
                back,
            ];
            // Trap vectors have bit 0 and bit 1 clear.
            hart.words(address & !3, &body);
            hart.cpu.csr_write(vector as u16, address & !3).unwrap();
        }
        let delegated = 1 << cause::INSTR_PAGE_FAULT
            | 1 << cause::LOAD_PAGE_FAULT
            | 1 << cause::STORE_PAGE_FAULT;
        hart.cpu.csr_write(MEDELEG as u16, delegated).unwrap();
        hart.cpu.write_satp(satp(0, 1));
        hart.cpu.set_privilege(Priv::Supervisor);
        hart.cpu.set_pc(PROGRAM);
        hart.cpu.set_x(12, FUNCTION);
        hart.cpu.set_x(13, VALUE);
        hart
    }

    pub fn words(&mut self, address: u64, words: &[u32]) {
        self.cpu.write_memory(address, &assemble(words)).unwrap();
    }

    pub fn double(&mut self, address: u64, value: u64) {
        self.cpu
            .write_memory(address, &value.to_le_bytes())
            .unwrap();
    }

    /// Run until the program executes `ecall`.
    pub fn finish(&mut self, native: bool) {
        for _ in 0..10_000 {
            let exit = if native {
                self.cpu.run_jit(1_000_000, OptLevel::O2)
            } else {
                self.cpu.run(1_000_000)
            };
            match exit {
                RiscVExit::Trap(_) => {}
                RiscVExit::Ecall => return,
                exit => panic!("{exit:?} at {:#x}", self.cpu.pc()),
            }
        }
        panic!("the program does not end");
    }

    pub fn memory(&self) -> Vec<u8> {
        let mut bytes = vec![0; RAM_LEN];
        self.cpu.read_memory(RAM, &mut bytes).unwrap();
        bytes
    }
}

/// Run `program` natively and directly from the state that `prepare` sets up,
/// compare both and return the native hart.
fn compare(program: &[u32], prepare: impl Fn(&mut Hart)) -> Hart {
    let run = |native: bool| {
        let mut hart = Hart::new(program);
        prepare(&mut hart);
        hart.finish(native);
        hart
    };
    let native = run(true);
    let direct = run(false);
    assert_eq!(native.cpu.checkpoint_state(), direct.cpu.checkpoint_state());
    assert!(native.memory() == direct.memory());
    native
}

const COUNT: u64 = 400;

#[test]
fn a_new_address_space_selects_other_code_and_data() {
    let program = [
        csrrw(0, SATP, 10),
        jalr(1, 12, 0),
        csrrw(0, SATP, 11),
        jalr(1, 12, 0),
        addi(5, 5, -1),
        bne(5, 0, -20),
        ECALL,
    ];
    let hart = compare(&program, |hart| {
        hart.cpu.set_x(5, COUNT);
        hart.cpu.set_x(10, satp(0, 1));
        hart.cpu.set_x(11, satp(1, 2));
    });
    assert_eq!(hart.cpu.x(6), COUNT * (3 + 1));
    assert_eq!(hart.cpu.x(8), COUNT * (5 + 1));
    // Both functions are compiled once although they share their address.
    let stats = hart.cpu.jit_stats();
    assert!(stats.cache_misses <= 8, "{stats:?}");
}

/// Fault handlers read the root of the page table. TVM takes it from supervisor
/// mode.
#[test]
fn the_address_space_is_read_without_the_runtime() {
    const TVM: u64 = 1 << 20;
    let program = [
        csrr(7, SATP),
        add(6, 6, 7),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    for (privilege, status, is_read) in [
        (Priv::Supervisor, 0, true),
        (Priv::Supervisor, TVM, false),
        (Priv::Machine, 0, true),
        (Priv::Machine, TVM, true),
    ] {
        let before = helpers::calls();
        let hart = compare(&program, |hart| {
            hart.cpu.csr_write(MSTATUS as u16, status).unwrap();
            hart.cpu.set_privilege(privilege);
            hart.cpu.set_x(5, COUNT);
        });
        let expected = if is_read { satp(0, 1) } else { 0 };
        assert_eq!(hart.cpu.x(6), expected.wrapping_mul(COUNT));
        assert_eq!(hart.cpu.x(9), if is_read { 0 } else { COUNT });
        let calls = helpers::calls() - before;
        assert!(
            calls <= 4 || status == TVM || verify_enabled(),
            "{privilege:?} {status:#x}: {calls}"
        );
    }
}

#[test]
fn a_fence_makes_a_changed_data_mapping_visible() {
    for fence in [sfence_vma(0, 0), sfence_vma(13, 0), sfence_vma(13, 17)] {
        let program = [
            lw(7, 13, 0),
            add(6, 6, 7),
            sd(14, 15, 0),
            fence,
            xor(14, 14, 16),
            addi(5, 5, -1),
            bne(5, 0, -24),
            ECALL,
        ];
        let entries = VALUES.map(|page| entry(page, KERNEL));
        let hart = compare(&program, |hart| {
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(14, entries[1]);
            hart.cpu.set_x(15, leaf(0, VALUE));
            hart.cpu.set_x(16, entries[0] ^ entries[1]);
            hart.cpu.set_x(17, 1);
        });
        assert_eq!(hart.cpu.x(6), COUNT / 2 * (3 + 5));
        let stats = hart.cpu.jit_stats();
        assert!(stats.cache_misses <= 4, "{stats:?}");
    }
}

/// A fence invalidates the context of every chain table entry. The regions behind
/// it are found again without a return to the run loop.
#[test]
fn a_fence_continues_in_native_code() {
    for fence in [
        FENCE_I,
        sfence_vma(0, 0),
        sfence_vma(12, 0),
        sfence_vma(0, 17),
    ] {
        let program = [
            fence,
            addi(6, 6, 1),
            jalr(1, 12, 0),
            addi(5, 5, -1),
            bne(5, 0, -16),
            ECALL,
        ];
        let hart = compare(&program, |hart| {
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(17, 1);
        });
        assert_eq!(hart.cpu.x(6), COUNT * (1 + 3 + 1));
        let stats = hart.cpu.jit_stats();
        assert!(
            stats.native_executions < COUNT / 10 || verify_enabled(),
            "{fence:#x}: {stats:?}"
        );
    }
}

#[test]
fn a_fence_makes_a_changed_code_mapping_visible() {
    for fence in [sfence_vma(0, 0), sfence_vma(12, 0), sfence_vma(0, 17)] {
        let program = [
            jalr(1, 12, 0),
            sd(14, 15, 0),
            fence,
            xor(14, 14, 16),
            addi(5, 5, -1),
            bne(5, 0, -20),
            ECALL,
        ];
        let entries = FUNCTIONS.map(|page| entry(page, KERNEL));
        let hart = compare(&program, |hart| {
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(14, entries[1]);
            hart.cpu.set_x(15, leaf(0, FUNCTION));
            hart.cpu.set_x(16, entries[0] ^ entries[1]);
            hart.cpu.set_x(17, 1);
        });
        assert_eq!(hart.cpu.x(6), COUNT / 2 * (3 + 1));
        assert_eq!(hart.cpu.x(8), COUNT / 2 * (3 + 1));
    }
}

#[test]
fn a_store_through_another_mapping_changes_the_code() {
    // The store uses the range of the program, the call the second range.
    let program = [
        jalr(1, 12, 0),
        sw(14, 15, 8),
        FENCE_I,
        xor(14, 14, 16),
        addi(5, 5, -1),
        bne(5, 0, -20),
        ECALL,
    ];
    let words = [addi(6, 6, 1), addi(6, 6, 9)].map(u64::from);
    let hart = compare(&program, |hart| {
        hart.cpu.set_x(5, COUNT);
        hart.cpu.set_x(14, words[1]);
        hart.cpu.set_x(15, FUNCTIONS[0]);
        hart.cpu.set_x(16, words[0] ^ words[1]);
    });
    assert_eq!(hart.cpu.x(6), COUNT / 2 * (3 + 1 + 3 + 9));
}

#[test]
fn status_bits_grant_and_revoke_loads_inside_a_region() {
    let program = [
        lw(7, 13, 0),
        add(6, 6, 7),
        csrr(17, SSTATUS),
        xor(17, 17, 18),
        csrrw(0, SSTATUS, 17),
        addi(5, 5, -1),
        bne(5, 0, -24),
        ECALL,
    ];
    for (flags, bit) in [(V | R | U | A | D, SUM), (V | X | A, MXR)] {
        let hart = compare(&program, |hart| {
            hart.double(leaf(0, VALUE), entry(VALUES[0], flags));
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(18, bit);
        });
        // The first load and every second one after it trap.
        assert_eq!(hart.cpu.x(9), COUNT / 2);
        assert_eq!(hart.cpu.x(6), COUNT / 2 * 3);
        assert_eq!(hart.cpu.csr_read(STVAL as u16), Ok(VALUE));
    }
}

/// The kernel copies between its own memory and a user page.
#[test]
fn accesses_to_user_pages_need_no_runtime() {
    const CLEAR: u32 = 1 << 12;
    let program = [
        csrrs(0, SSTATUS, 17),
        lw(7, 13, 0),
        add(6, 6, 7),
        sw(6, 13, 8),
        csrrs(0, SSTATUS, 17) | CLEAR,
        sd(6, 15, 0),
        ld(8, 15, 0),
        addi(5, 5, -1),
        bne(5, 0, -32),
        ECALL,
    ];
    let before = helpers::calls();
    let hart = compare(&program, |hart| {
        hart.double(leaf(0, VALUE), entry(VALUES[0], KERNEL | U));
        hart.cpu.set_x(5, COUNT);
        hart.cpu.set_x(15, VALUES[1]);
        hart.cpu.set_x(17, SUM);
    });
    assert_eq!(hart.cpu.x(8), COUNT * 3);
    let calls = helpers::calls() - before;
    assert!(calls <= 16 || verify_enabled(), "{calls}");
}

/// The kernel exchanges a word of a user page. A burst that ends after the LR
/// still has the access rules that generated code selected itself.
#[test]
fn a_budget_can_end_between_a_pair_on_a_user_page() {
    const CLEAR: u32 = 1 << 12;
    let program = [
        csrrs(0, SSTATUS, 17),
        lr_w(7, 13),
        // Never taken. Bursts end before the blocks that exceed their budget.
        beq(7, 0, 12),
        addi(7, 7, 1),
        sc_w(8, 13, 7),
        csrrs(0, SSTATUS, 17) | CLEAR,
        add(6, 6, 8),
        sd(7, 15, 0),
        addi(5, 5, -1),
        bne(5, 0, -36),
        ECALL,
    ];
    let instructions = program.len() as u64 - 1;
    // The first passes fill the TLBs of both rules.
    for budget in 8 * instructions..10 * instructions {
        let run = |native: bool| {
            let mut hart = Hart::new(&program);
            hart.double(leaf(0, VALUE), entry(VALUES[0], KERNEL | U));
            hart.cpu.set_x(5, COUNT);
            hart.cpu.set_x(15, VALUES[1]);
            hart.cpu.set_x(17, SUM);
            let exit = if native {
                hart.cpu.run_jit(budget, OptLevel::O2)
            } else {
                hart.cpu.run(budget)
            };
            assert_eq!(exit, RiscVExit::Continue);
            let ended = hart.cpu.checkpoint_state();
            hart.finish(native);
            // Every SC succeeded.
            assert_eq!(hart.cpu.x(6), 0, "budget {budget}, native {native}");
            (ended, hart.cpu.checkpoint_state())
        };
        assert_eq!(run(true), run(false), "budget {budget}");
    }
}

#[test]
fn machine_mode_loads_follow_mprv_and_mpp() {
    let program = [
        csrrw(0, MSTATUS, 17),
        lw(7, 13, 0),
        add(6, 6, 7),
        csrrw(0, MSTATUS, 18),
        lw(7, 13, 0),
        add(6, 6, 7),
        csrrw(0, MSTATUS, 19),
        lw(7, 13, 0),
        add(6, 6, 7),
        csrrw(0, MSTATUS, 20),
        lw(7, 15, 0),
        add(6, 6, 7),
        addi(5, 5, -1),
        bne(5, 0, -52),
        ECALL,
    ];
    let hart = compare(&program, |hart| {
        hart.double(leaf(0, VALUE), entry(VALUES[0], V | R | U | A));
        hart.cpu.set_privilege(Priv::Machine);
        hart.cpu.set_x(5, COUNT);
        // User mode reads the page, supervisor mode only with SUM.
        hart.cpu.set_x(17, MPRV | mpp(0));
        hart.cpu.set_x(18, MPRV | mpp(1));
        hart.cpu.set_x(19, MPRV | mpp(1) | SUM);
        // Machine mode uses physical addresses.
        hart.cpu.set_x(20, MPRV | mpp(3));
        hart.cpu.set_x(15, VALUES[1]);
    });
    assert_eq!(hart.cpu.x(6), COUNT * (3 + 3 + 5));
    assert_eq!(hart.cpu.x(9), COUNT);
}

#[test]
fn the_first_store_to_a_page_sets_its_dirty_bit() {
    // The load makes the translation available to generated code.
    let program = [
        lw(7, 13, 0),
        sw(5, 13, 4),
        ld(8, 15, 0),
        andi(8, 8, D as i32),
        add(6, 6, 8),
        sd(14, 15, 0),
        sfence_vma(13, 0),
        addi(5, 5, -1),
        bne(5, 0, -32),
        ECALL,
    ];
    let clean = entry(VALUES[0], V | R | W);
    let hart = compare(&program, |hart| {
        hart.double(leaf(0, VALUE), clean);
        hart.cpu.set_x(5, COUNT);
        hart.cpu.set_x(14, clean);
        hart.cpu.set_x(15, leaf(0, VALUE));
    });
    assert_eq!(hart.cpu.x(6), COUNT * D);
}

#[test]
fn code_that_runs_into_an_unmapped_page_faults_at_the_right_address() {
    // The second half of a 32-bit instruction is in the next page, or the next
    // instruction is. No handler can skip these faults.
    for (start, faulting) in [(0xff6u64, 0xffe), (0xff8, 0x1000)] {
        let run = |native: bool| {
            let mut hart = Hart::new(&[]);
            let mut address = FUNCTIONS[0] + start;
            while address < FUNCTIONS[1] - 3 {
                hart.words(address, &[addi(6, 6, 1)]);
                address += 4;
            }
            if faulting != 0x1000 {
                hart.cpu
                    .write_memory(FUNCTIONS[0] + 0xffe, &[0x13, 0x03])
                    .unwrap();
            }
            hart.cpu.set_pc(FUNCTION + start);
            let exit = if native {
                hart.cpu.run_jit(100, OptLevel::O2)
            } else {
                hart.cpu.run(100)
            };
            (hart, exit)
        };
        let (native, native_exit) = run(true);
        let (direct, direct_exit) = run(false);
        assert_eq!(native_exit, direct_exit);
        assert_eq!(native.cpu.checkpoint_state(), direct.cpu.checkpoint_state());
        let RiscVExit::Trap(trap) = native_exit else {
            panic!("{native_exit:?}");
        };
        assert_eq!(trap.cause, cause::INSTR_PAGE_FAULT);
        assert_eq!(trap.tval, FUNCTION + 0x1000);
        assert_eq!(native.cpu.csr_read(SEPC as u16), Ok(FUNCTION + faulting));
        assert_eq!(native.cpu.x(6), 2);
    }
}

#[test]
fn a_mapped_page_that_memory_does_not_execute_is_not_compiled() {
    // The page tables allow fetches from all of RAM, the memory itself only
    // from the page of the program.
    let target = FUNCTIONS[0];
    let program = [addi(6, 6, 1), jal(0, (target - PROGRAM - 4) as i32)];
    let run = |native: bool| {
        let board = Board::new(RAM, RAM_LEN, PROGRAM..PROGRAM + 0x1000, true);
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(board));
        cpu.write_memory(PROGRAM, &assemble(&program)).unwrap();
        cpu.write_memory(target, &assemble(&[addi(6, 6, 1), ECALL]))
            .unwrap();
        let root = TABLES[0] + (RAM >> 30) * 8;
        cpu.write_memory(root, &entry(RAM, KERNEL).to_le_bytes())
            .unwrap();
        cpu.write_satp(satp(0, 1));
        cpu.set_privilege(Priv::Supervisor);
        cpu.set_pc(PROGRAM);
        let exit = if native {
            cpu.run_jit(100, OptLevel::O2)
        } else {
            cpu.run(100)
        };
        (exit, cpu.checkpoint_state())
    };
    let (native_exit, native) = run(true);
    let (direct_exit, direct) = run(false);
    let fault = Trap {
        cause: cause::INSTR_ACCESS_FAULT,
        tval: target,
    };
    assert_eq!(direct_exit, RiscVExit::Trap(fault));
    assert_eq!(native_exit, direct_exit);
    assert!(native == direct);
}

#[test]
fn a_mapped_device_is_never_accessed_through_a_host_pointer() {
    let program = [
        lw(7, 13, 0),
        sw(7, 13, 8),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    let hart = compare(&program, |hart| {
        hart.double(leaf(0, VALUE), entry(DEVICE, V | R | W | A | D));
        hart.cpu.set_x(5, COUNT);
    });
    assert_eq!(hart.controls.device_reads.load(Ordering::Relaxed), COUNT);
    let writes = hart.controls.device_writes.lock().unwrap();
    assert_eq!(writes.len() as u64, COUNT);
    for (index, (offset, value)) in writes.iter().enumerate() {
        assert_eq!(*offset, 8);
        assert_eq!(value.as_slice(), (index as u32).to_le_bytes());
    }
}
