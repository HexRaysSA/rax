//! Environment calls and trap returns between user, supervisor and machine mode.
//!
//! The program runs in user mode and calls a handler in every pass. Between two
//! changes of the mode the handler changes what the modes may access, so an
//! access with the rules of another mode or of an earlier pass gives another
//! result.

use rax_model_riscv::{Priv, RiscVExit, cause};

use super::super::runtime::NativeOutcome;
use super::super::{SliceOptions, SliceTime, helpers};
use super::asm::*;
use super::translation::{
    A, FUNCTION, FUNCTIONS, Hart, KERNEL, RAM, U, V, VALUE, VALUES, X, entry, leaf, satp, xor,
};
use crate::jit::verify_enabled;

pub(super) const COUNT: u64 = 400;
pub(super) const EBREAK: u32 = 0x0010_0073;
/// Bit of CSRRS that makes it CSRRC.
pub(super) const CLEAR: u32 = 1 << 12;
const HANDLER: u64 = RAM + 0x3000;
const FIRMWARE: u64 = RAM + 0x3800;

pub(super) const SSTATUS: u32 = 0x100;
pub(super) const SCOUNTEREN: u32 = 0x106;
const STVEC: u32 = 0x105;
pub(super) const SEPC: u32 = 0x141;
const SCAUSE: u32 = 0x142;
const SIP: u32 = 0x144;
pub(super) const SATP: u32 = 0x180;
const MSTATUS: u32 = 0x300;
const MEDELEG: u32 = 0x302;
const MTVEC: u32 = 0x305;
const MCOUNTEREN: u32 = 0x306;
pub(super) const MEPC: u32 = 0x341;
const CYCLE: u32 = 0xc00;
pub(super) const INSTRET: u32 = 0xc02;

const SUM: u64 = 1 << 18;
const MXR: u64 = 1 << 19;
const TSR: u64 = 1 << 22;

/// `body` once per pass, with the count in x5.
pub(super) fn passes(body: &[u32]) -> Vec<u32> {
    let mut program = body.to_vec();
    let start = -4 * (body.len() as i32 + 1);
    program.extend([addi(5, 5, -1), bne(5, 0, start), EBREAK]);
    program
}

/// A handler that continues after the trapping instruction. Uses x31.
pub(super) fn handler(epc: u32, body: &[u32], back: u32) -> Vec<u32> {
    let mut code = body.to_vec();
    code.extend([csrr(31, epc), addi(31, 31, 4), csrrw(0, epc, 31), back]);
    code
}

/// Runs of the same program in native code and by single steps.
pub(super) struct Setup<'a> {
    pub program: &'a [u32],
    pub supervisor: &'a [u32],
    pub machine: &'a [u32],
    /// Traps for supervisor mode.
    pub delegated: u64,
    pub prepare: &'a dyn Fn(&mut Hart),
}

impl Setup<'_> {
    /// A hart in user mode at the start of the program.
    fn hart(&self) -> Hart {
        let mut hart = Hart::new(&[]);
        for (space, function) in FUNCTIONS.into_iter().enumerate() {
            hart.words(function, self.program);
            hart.double(leaf(space, FUNCTION), entry(function, KERNEL | U));
            hart.double(leaf(space, VALUE), entry(VALUES[space], KERNEL | U));
        }
        hart.words(HANDLER, self.supervisor);
        hart.words(FIRMWARE, self.machine);
        let registers = [
            (STVEC, HANDLER),
            (MTVEC, FIRMWARE),
            (MEDELEG, self.delegated),
            (MCOUNTEREN, 7),
            (SCOUNTEREN, 7),
        ];
        for (csr, value) in registers {
            hart.cpu.csr_write(csr as u16, value).unwrap();
        }
        hart.cpu.set_x(5, COUNT);
        hart.cpu.set_x(15, VALUES[1]);
        hart.cpu.set_pc(FUNCTION);
        hart.cpu.set_privilege(Priv::User);
        (self.prepare)(&mut hart);
        hart
    }

    fn run(&self, native: bool) -> Hart {
        let mut hart = self.hart();
        let options = SliceOptions {
            continues_in_handlers: true,
            time: SliceTime::Fixed,
            ..SliceOptions::default()
        };
        for _ in 0..100 * COUNT {
            let outcome = if native {
                hart.cpu.run_native_slice(100_000, &options).outcome
            } else {
                NativeOutcome::Interpret
            };
            let exit = match outcome {
                NativeOutcome::Boundary | NativeOutcome::Device(_) => continue,
                NativeOutcome::Interpret => hart.cpu.step(),
                NativeOutcome::Exit(exit) => exit,
            };
            match exit {
                RiscVExit::Continue | RiscVExit::Trap(_) => {}
                RiscVExit::Ecall => hart.cpu.deliver_ecall_trap(),
                RiscVExit::Ebreak => return hart,
                exit => panic!("{exit:?} at {:#x}", hart.cpu.pc()),
            }
        }
        panic!("the program does not end");
    }

    /// Compare both runs. Returns the native hart and the calls from its code.
    pub fn compare(&self) -> (Hart, u64) {
        let before = helpers::calls();
        let native = self.run(true);
        let calls = helpers::calls() - before;
        let direct = self.run(false);
        assert_eq!(native.cpu.checkpoint_state(), direct.cpu.checkpoint_state());
        assert!(native.memory() == direct.memory());
        (native, calls)
    }
}

pub(super) const USER_CALLS: u64 = 1 << cause::ECALL_U;

/// Every mode loads from a page of its own and from one that it may not read,
/// which machine mode skips.
#[test]
fn every_mode_has_its_own_accesses() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7), lw(7, 15, 0)]);
    let supervisor = handler(SEPC, &[lw(8, 15, 0), add(9, 9, 8), lw(8, 13, 0)], SRET);
    let machine = handler(MEPC, &[addi(10, 10, 1)], MRET);
    let (hart, _) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &machine,
        delegated: USER_CALLS,
        prepare: &|_| {},
    }
    .compare();
    assert_eq!(hart.cpu.x(6), 3 * COUNT);
    assert_eq!(hart.cpu.x(9), 5 * COUNT);
    // Both page faults of a pass.
    assert_eq!(hart.cpu.x(10), 2 * COUNT);
}

/// The first pass after a fault finds no fields of the other modes.
#[test]
fn accesses_fault_in_the_mode_that_a_call_entered() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7), addi(12, 12, -1)]);
    // One pass in 64 loads from the page of user mode.
    let supervisor = handler(
        SEPC,
        &[
            andi(30, 5, 63),
            addi(29, 15, 0),
            bne(30, 0, 8),
            addi(29, 13, 0),
            lw(8, 29, 0),
            add(9, 9, 8),
        ],
        SRET,
    );
    let machine = handler(MEPC, &[addi(10, 10, 1), addi(8, 0, 0)], MRET);
    let (hart, _) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &machine,
        delegated: USER_CALLS,
        prepare: &|_| {},
    }
    .compare();
    assert_eq!(hart.cpu.x(6), 3 * COUNT);
    assert_eq!(hart.cpu.x(10), COUNT / 64);
    assert_eq!(hart.cpu.x(9), 5 * (COUNT - COUNT / 64));
}

#[test]
fn calls_and_returns_need_no_runtime() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7)]);
    let supervisor = handler(SEPC, &[lw(8, 15, 0), add(9, 9, 8), ECALL], SRET);
    let machine = handler(MEPC, &[addi(10, 10, 1)], MRET);
    let from_supervisor = |delegated| Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &machine,
        delegated,
        prepare: &|_| {},
    };
    let (hart, calls) = from_supervisor(USER_CALLS).compare();
    assert_eq!(hart.cpu.x(6), 3 * COUNT);
    assert_eq!(hart.cpu.x(9), 5 * COUNT);
    assert_eq!(hart.cpu.x(10), COUNT);
    assert!(calls <= 40 || verify_enabled(), "{calls} calls");

    // Machine mode answers user mode itself.
    let (hart, calls) = from_supervisor(0).compare();
    assert_eq!((hart.cpu.x(6), hart.cpu.x(9)), (3 * COUNT, 0));
    assert_eq!(hart.cpu.x(10), COUNT);
    assert!(calls <= 40 || verify_enabled(), "{calls} calls");
}

/// The handler returns with another SUM than it had at its entry in every pass.
#[test]
fn a_handler_can_keep_its_access_to_user_pages() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7)]);
    let supervisor = handler(
        SEPC,
        &[
            lw(8, 13, 0),
            add(9, 9, 8),
            addi(8, 0, 0),
            csrr(30, SSTATUS),
            xor(30, 30, 17),
            csrrw(0, SSTATUS, 30),
        ],
        SRET,
    );
    let machine = handler(MEPC, &[addi(10, 10, 1), addi(8, 0, 0)], MRET);
    let (hart, _) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &machine,
        delegated: USER_CALLS,
        prepare: &|hart| hart.cpu.set_x(17, SUM),
    }
    .compare();
    assert_eq!(hart.cpu.x(6), 3 * COUNT);
    assert_eq!(hart.cpu.x(9), 3 * COUNT / 2);
    assert_eq!(hart.cpu.x(10), COUNT / 2);
}

/// The handler continues in another address space after every call. There are
/// more of them than fast TLBs.
#[test]
fn a_handler_can_change_the_address_space() {
    const SPACES: u64 = 16;
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7)]);
    // x20 alternates between two page tables, and x19 is the identifier.
    let supervisor = handler(
        SEPC,
        &[
            csrrs(0, SSTATUS, 17),
            lw(8, 13, 0),
            add(9, 9, 8),
            csrrs(0, SSTATUS, 17) | CLEAR,
            xor(20, 20, 21),
            addi(19, 19, 1),
            andi(19, 19, SPACES as i32 - 1),
            slli(18, 19, 44),
            add(18, 18, 20),
            csrrw(0, SATP, 18),
            csrrs(0, SSTATUS, 17),
            lw(8, 13, 0),
            add(9, 9, 8),
            csrrs(0, SSTATUS, 17) | CLEAR,
        ],
        SRET,
    );
    let (hart, _) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &[0],
        delegated: USER_CALLS,
        prepare: &|hart| {
            hart.cpu.set_x(17, SUM);
            hart.cpu.set_x(20, satp(0, 0));
            hart.cpu.set_x(21, satp(0, 0) ^ satp(1, 0));
        },
    }
    .compare();
    assert_eq!(hart.cpu.x(6), (3 + 5) * COUNT / 2);
    assert_eq!(hart.cpu.x(9), (3 + 5) * COUNT);
}

/// Firmware changes MXR, with which supervisor and user mode read a page that
/// they may only execute.
#[test]
fn firmware_can_change_the_access_rules() {
    let program = passes(&[ECALL, addi(7, 0, 0), lw(7, 13, 0), add(6, 6, 7)]);
    let supervisor = handler(SEPC, &[ECALL], SRET);
    let machine = [
        csrr(30, 0x342),
        addi(30, 30, -(cause::ECALL_S as i32)),
        bne(30, 0, 16),
        csrr(29, MSTATUS),
        xor(29, 29, 16),
        csrrw(0, MSTATUS, 29),
        addi(10, 10, 1),
        csrr(31, MEPC),
        addi(31, 31, 4),
        csrrw(0, MEPC, 31),
        MRET,
    ];
    let (hart, _) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &machine,
        delegated: USER_CALLS,
        prepare: &|hart| {
            hart.double(leaf(0, VALUE), entry(VALUES[0], V | X | U | A));
            hart.cpu.set_x(16, MXR);
        },
    }
    .compare();
    assert_eq!(hart.cpu.x(6), 3 * COUNT / 2);
    // Each call of the handler and each load without MXR.
    assert_eq!(hart.cpu.x(10), COUNT + COUNT / 2);
}

/// Counters exclude the calls, and the handler can take them from user mode.
#[test]
fn a_handler_can_change_the_readable_counters() {
    let program = passes(&[
        ECALL,
        addi(7, 0, 0),
        csrr(7, INSTRET),
        add(6, 6, 7),
        addi(8, 0, 0),
        csrr(8, CYCLE),
        add(9, 9, 8),
    ]);
    let supervisor = handler(
        SEPC,
        &[xor(18, 18, 16), csrrw(0, SCOUNTEREN, 18), csrr(11, INSTRET)],
        SRET,
    );
    let machine = handler(MEPC, &[addi(10, 10, 1)], MRET);
    let setup = |change| {
        let (hart, calls) = Setup {
            program: &program,
            supervisor: &supervisor,
            machine: &machine,
            delegated: USER_CALLS,
            prepare: &|hart| {
                hart.cpu.set_x(18, 7);
                hart.cpu.set_x(16, change);
            },
        }
        .compare();
        (hart.cpu.x(10), calls)
    };
    assert_eq!(setup(7).0, COUNT);
    assert_eq!(setup(4).0, COUNT / 2);
    let (traps, _) = setup(0);
    assert_eq!(traps, 0);
}

/// An interrupt that the handler makes pending is taken right after the return,
/// before the next instruction of user mode.
#[test]
fn a_return_can_enable_a_pending_interrupt() {
    let software = 1u64 << cause::INT_S_SOFTWARE;
    let program = passes(&[ECALL, add(6, 6, 10)]);
    let supervisor = [
        csrr(30, SCAUSE),
        blt(30, 0, 28),
        csrrs(0, SIP, 16),
        csrr(31, SEPC),
        addi(31, 31, 4),
        csrrw(0, SEPC, 31),
        SRET,
        NOP,
        csrrs(0, SIP, 16) | CLEAR,
        addi(10, 10, 1),
        SRET,
    ];
    let (hart, _) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &[0],
        delegated: USER_CALLS,
        prepare: &|hart| {
            hart.cpu.csr_write(0x303, software).unwrap();
            hart.cpu.csr_write(0x304, software).unwrap();
            hart.cpu.set_x(16, software);
        },
    }
    .compare();
    assert_eq!(hart.cpu.x(10), COUNT);
    assert_eq!(hart.cpu.x(6), COUNT * (COUNT + 1) / 2);
}

/// A return to the same mode enables an interrupt that was pending before. The
/// handler returns with interrupts disabled.
#[test]
fn a_return_to_the_same_mode_can_enable_a_pending_interrupt() {
    for (mode, status, epc, cause_register, pending, back) in [
        (
            Priv::Supervisor,
            SSTATUS,
            SEPC,
            SCAUSE,
            cause::INT_S_SOFTWARE,
            SRET,
        ),
        (
            Priv::Machine,
            MSTATUS,
            MEPC,
            0x342,
            cause::INT_M_SOFTWARE,
            MRET,
        ),
    ] {
        // The previous mode with and without its interrupts.
        let (previous, enable) = match mode {
            Priv::Machine => (0b11u64 << 11, 1 << 7),
            _ => (1 << 8, 1 << 5),
        };
        let program = passes(&[
            csrrs(0, status, 16),
            auipc(31, 0),
            addi(31, 31, 16),
            csrrw(0, epc, 31),
            back,
            add(6, 6, 10),
        ]);
        let handler = [
            csrr(30, cause_register),
            addi(10, 10, 1),
            csrrs(0, status, 17) | CLEAR,
            back,
        ];
        let (hart, _) = Setup {
            program: &[0],
            supervisor: &handler,
            machine: &handler,
            delegated: 0,
            prepare: &|hart| {
                hart.words(RAM + 0x1000, &program);
                hart.cpu.set_pc(RAM + 0x1000);
                hart.cpu.set_privilege(mode);
                let interrupts = 1 << pending;
                hart.cpu
                    .csr_write(0x303, 1 << cause::INT_S_SOFTWARE)
                    .unwrap();
                hart.cpu.csr_write(0x304, interrupts).unwrap();
                hart.cpu.set_interrupt_pending(interrupts, true);
                hart.cpu.set_x(16, previous | enable);
                hart.cpu.set_x(17, enable);
            },
        }
        .compare();
        assert_eq!(hart.cpu.x(10), COUNT, "{mode:?}");
        assert_eq!(hart.cpu.x(6), COUNT * (COUNT + 1) / 2, "{mode:?}");
    }
}

/// With TSR, firmware returns to user mode for the supervisor.
#[test]
fn firmware_can_take_the_returns_of_supervisor_mode() {
    let program = passes(&[ECALL, lw(7, 13, 0), add(6, 6, 7)]);
    let supervisor = handler(SEPC, &[addi(9, 9, 1)], SRET);
    let machine = [
        addi(10, 10, 1),
        csrr(31, SEPC),
        csrrw(0, MEPC, 31),
        csrrs(0, MSTATUS, 16) | CLEAR,
        MRET,
    ];
    let (hart, _) = Setup {
        program: &program,
        supervisor: &supervisor,
        machine: &machine,
        delegated: USER_CALLS,
        prepare: &|hart| {
            hart.cpu.csr_write(MSTATUS as u16, TSR).unwrap();
            hart.cpu.set_x(16, 0b11 << 11);
        },
    }
    .compare();
    assert_eq!(hart.cpu.x(6), 3 * COUNT);
    assert_eq!((hart.cpu.x(9), hart.cpu.x(10)), (COUNT, COUNT));
}
