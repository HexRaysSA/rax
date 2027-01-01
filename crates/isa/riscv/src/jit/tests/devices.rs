//! Instructions that access a device during native execution, or after native
//! code has returned.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use rax_model_riscv::{
    FlatMemory, Isa, MemError, MemResult, Memory, RiscVConfig, RiscVExit, Trap, cause,
};
use rax_smir::optimize::OptLevel;

use super::super::SliceOptions;
use super::super::helpers::fetches;
use super::super::runtime::{NativeOutcome, Policy, TimeSource};
use super::MEMORY_LEN;
use super::asm::*;
use super::board::{Board, COUNTER, DEVICE, INTERRUPT, REQUEST};
use crate::cpu::RiscVCpu;
use crate::jit::verify_enabled;

const MSCRATCH: u32 = 0x340;
const MIP: u32 = 0x344;
const VL: u32 = 0xc20;
/// RAM that ends where the device registers begin.
const RAM: u64 = DEVICE - MEMORY_LEN as u64;

/// Result of a program that ends with an `ecall`.
struct Finished {
    cpu: RiscVCpu,
    device_reads: u64,
    device_writes: Vec<(u64, Vec<u8>)>,
}

/// Run `program` as a machine does, with native slices and single steps, or
/// with single steps alone.
fn run(program: &[u32], native: bool, prepare: impl Fn(&mut RiscVCpu)) -> Finished {
    const STEP_LIMIT: usize = 10_000;
    let board = Board::new(RAM, MEMORY_LEN, RAM..DEVICE, false);
    let controls = board.controls();
    let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(board));
    cpu.write_memory(RAM, &assemble(program)).unwrap();
    cpu.set_pc(RAM);
    prepare(&mut cpu);
    let mut consumed = 0;
    let exit = (0..STEP_LIMIT).find_map(|_| {
        if native {
            let run = cpu.run_native_slice(100, &SliceOptions::default());
            consumed += run.consumed;
            match run.outcome {
                NativeOutcome::Boundary | NativeOutcome::Device(_) => return None,
                NativeOutcome::Exit(exit) => return Some(exit),
                NativeOutcome::Interpret => {}
            }
        }
        Some(cpu.step()).filter(|&exit| exit != RiscVExit::Continue)
    });
    assert_eq!(exit, Some(RiscVExit::Ecall), "native {native}");
    // The verification leaves accesses of devices to the interpreter.
    let is_native = consumed > 50 || verify_enabled();
    assert!(!native || is_native, "{consumed}");
    let device_writes = controls.device_writes.lock().unwrap().clone();
    Finished {
        cpu,
        device_reads: controls.device_reads.load(Ordering::Relaxed),
        device_writes,
    }
}

fn compare(program: &[u32], prepare: impl Fn(&mut RiscVCpu)) -> Finished {
    let native = run(program, true, &prepare);
    let direct = run(program, false, &prepare);
    for register in 1..32 {
        assert_eq!(
            native.cpu.x(register),
            direct.cpu.x(register),
            "x{register}"
        );
    }
    assert_eq!(native.device_reads, direct.device_reads);
    assert_eq!(native.device_writes, direct.device_writes);
    assert!(native.cpu.checkpoint_state() == direct.cpu.checkpoint_state());
    direct
}

/// What the embedder of [`run_devices`] has seen.
struct Machine {
    cpu: RiscVCpu,
    device_reads: u64,
    device_writes: Vec<(u64, Vec<u8>)>,
    /// `instret` when the embedder took a request.
    requests: Vec<u64>,
    /// Steps that the embedder executed itself.
    steps: u64,
}

/// Run `program`, whose interrupt handler is `handler`, in slices or in single
/// steps. The device is accessed during slices, and the embedder samples it
/// between two of them.
fn run_devices(isa: Isa, program: &[u32], handler: &[u32], native: bool) -> Machine {
    const STEP_LIMIT: usize = 100_000;
    const HANDLER: u64 = RAM + 0x1000;
    const MEIP: u64 = 1 << cause::INT_M_EXTERNAL;
    const MSTATUS_MIE: u64 = 1 << 3;
    let board = Board::new(RAM, MEMORY_LEN, RAM..DEVICE, false);
    let controls = board.controls();
    controls.admits.store(true, Ordering::Relaxed);
    let config = RiscVConfig {
        isa,
        ..RiscVConfig::rv64gc()
    };
    let mut cpu = RiscVCpu::new(config, Box::new(board));
    cpu.write_memory(RAM, &assemble(program)).unwrap();
    cpu.write_memory(HANDLER, &assemble(handler)).unwrap();
    cpu.set_pc(RAM);
    for (register, value) in [
        (1, DEVICE - 8),
        (2, COUNTER),
        (3, INTERRUPT),
        (4, REQUEST),
        (5, 400),
        (9, 16),
        (20, 1),
    ] {
        cpu.set_x(register, value);
    }
    cpu.csr_write(0x305, HANDLER).unwrap();
    cpu.csr_write(0x304, MEIP).unwrap();
    cpu.csr_write(0x300, MSTATUS_MIE).unwrap();
    let mut requests = Vec::new();
    let mut steps = 0;
    let exit = (0..STEP_LIMIT).find_map(|index| {
        if controls.requests.swap(0, Ordering::Relaxed) != 0 {
            requests.push(cpu.instret());
        }
        let level = controls.interrupt.load(Ordering::Relaxed);
        cpu.set_interrupt_pending(MEIP, level);
        if native {
            let budget = 1 + index as u64 * 37 % 300;
            let run = cpu.run_native_slice(budget, &SliceOptions::default());
            match run.outcome {
                NativeOutcome::Exit(exit) => return Some(exit),
                _ if run.consumed != 0 => return None,
                _ => {}
            }
        }
        controls.instret.store(cpu.instret(), Ordering::Relaxed);
        steps += 1;
        Some(cpu.step()).filter(|&exit| exit != RiscVExit::Continue)
    });
    assert_eq!(exit, Some(RiscVExit::Ecall), "native {native}");
    let device_writes = controls.device_writes.lock().unwrap().clone();
    Machine {
        cpu,
        device_reads: controls.device_reads.load(Ordering::Relaxed),
        device_writes,
        requests,
        steps,
    }
}

/// The device sees the retirement of each instruction, its interrupt is taken
/// behind the store that raised it, and the embedder acts before the next
/// instruction when the device needs it. Instructions with several accesses, of
/// which some reach RAM, need neither the embedder nor a second execution.
#[test]
fn devices_are_accessed_during_a_slice() {
    let vendor = Isa {
        xthead: true,
        ..Isa::rv64gc()
    };
    let program = [
        vsetvli(0, 9, 0), // e8, m1
        ld(7, 2, 0),
        add(10, 10, 7),
        lw(8, 1, 12),
        add(11, 11, 8),
        0xf870_d30b, // th.sdd x6, x7, (x1), 0
        0x0200_8427, // vse8.v v8, (x1)
        0x0200_8407, // vle8.v v8, (x1)
        csrr(6, MIP),
        add(12, 12, 6),
        ld(21, 2, 0),
        add(22, 22, 21),
        addi(5, 5, -1),
        andi(13, 5, 7),
        bne(13, 0, 12),
        sw(20, 3, 0),
        sw(5, 4, 0),
        bne(5, 0, -64),
        ECALL,
    ];
    let handler = [
        ld(14, 2, 0),
        add(15, 15, 14),
        csrr(16, MIP),
        add(17, 17, 16),
        sw(0, 3, 0),
        csrr(16, MIP),
        add(18, 18, 16),
        addi(19, 19, 1),
        MRET,
    ];
    let native = run_devices(vendor, &program, &handler, true);
    let direct = run_devices(vendor, &program, &handler, false);
    assert_eq!(native.cpu.x(19), 50, "interrupts");
    assert_eq!(native.cpu.x(18), 0, "the handler ends the request");
    assert_eq!(native.device_reads, direct.device_reads);
    assert_eq!(native.device_writes, direct.device_writes);
    assert_eq!(native.requests, direct.requests);
    assert_eq!(native.requests.len(), 50);
    assert!(native.cpu.checkpoint_state() == direct.cpu.checkpoint_state());
    // The embedder executes the first passes, takes the interrupts and finishes
    // budgets that are shorter than a block.
    let steps = (native.steps, direct.steps);
    assert!(steps.0 * 5 < steps.1 || verify_enabled(), "{steps:?}");
}

/// The embedder acts before the next block also in the copy of a loop whose guard
/// has looked up the page of `x26`. The guard does not know the address in `x25`, so
/// it must not answer for the slice. A store ends the slice at once, and a load at the
/// end of its block.
#[test]
fn devices_end_the_slice_of_a_copied_loop() {
    const OTHER: i32 = 72; // from x1 to a register without an effect
    for (what, access, behind) in [("store", sw(5, 25, 0), 0), ("load", lw(12, 25, 0), 3)] {
        let program = [
            // One of 16 addresses in a table of 400 is that of REQUEST.
            auipc(26, 0x2000),
            addi(27, 26, 0),
            addi(28, 1, OTHER),
            andi(13, 5, 15),
            add(29, 28, 0),
            bne(13, 0, 8),
            add(29, 4, 0),
            sd(29, 27, 0),
            addi(27, 27, 8),
            addi(5, 5, -1),
            bne(5, 0, -28),
            addi(5, 0, 400),
            ld(25, 26, 0),
            access,
            add(10, 10, 12),
            andi(13, 5, 1),
            bne(13, 0, 8),
            addi(11, 11, 1),
            addi(26, 26, 8),
            addi(5, 5, -1),
            bne(5, 0, -32),
            ECALL,
        ];
        let native = run_devices(Isa::rv64gc(), &program, &[MRET], true);
        let direct = run_devices(Isa::rv64gc(), &program, &[MRET], false);
        assert_eq!(direct.requests.len(), 25, "{what}");
        assert_eq!(native.requests.len(), 25, "{what}");
        for (taken, made) in native.requests.iter().zip(&direct.requests) {
            let range = *made..=made + behind;
            assert!(range.contains(taken), "{what}: {taken}, not {range:?}");
        }
        assert_eq!(native.device_writes, direct.device_writes, "{what}");
        assert!(
            native.cpu.checkpoint_state() == direct.cpu.checkpoint_state(),
            "{what}"
        );
        let steps = (native.steps, direct.steps);
        let is_native = steps.0 * 4 < steps.1;
        assert!(is_native || verify_enabled(), "{what}: {steps:?}");
    }
}

/// One pass over `body` for every value of x5. The first passes run in short
/// slices, the others in one. Returns the hart, the traffic of the device, the
/// instructions that the interpreter fetched and those that the runtime executed
/// in the last slice.
fn run_passes(
    isa: Isa,
    body: &[u32],
    native: bool,
) -> (RiscVCpu, (u64, Vec<(u64, Vec<u8>)>), u64, u64) {
    const PASSES: u64 = 200;
    const WARM: u64 = 60;
    let board = Board::new(RAM, MEMORY_LEN, RAM..DEVICE, false);
    let controls = board.controls();
    controls.admits.store(true, Ordering::Relaxed);
    let config = RiscVConfig {
        isa,
        ..RiscVConfig::rv64gc()
    };
    let mut cpu = RiscVCpu::new(config, Box::new(board));
    let mut program = vec![vsetvli(0, 9, 0)]; // e8, m1
    program.extend_from_slice(body);
    let length = 4 * body.len() as i32 + 4;
    program.extend([addi(5, 5, -1), bne(5, 0, -length), ECALL]);
    cpu.write_memory(RAM, &assemble(&program)).unwrap();
    // Offsets of an indexed access: vid.v v12.
    cpu.write_memory(RAM + 0x800, &assemble(&[0x5208_a657, ECALL]))
        .unwrap();
    cpu.set_x(9, 16);
    cpu.set_pc(RAM + 0x800 - 4);
    cpu.write_memory(RAM + 0x800 - 4, &assemble(&[vsetvli(0, 9, 0)]))
        .unwrap();
    assert_eq!(cpu.run(10), RiscVExit::Ecall);
    for (register, value) in [
        (1, DEVICE - 8),
        (2, DEVICE + 16),
        (3, DEVICE + 64),
        (5, PASSES),
        (6, 3),
        (7, 5),
        (8, 7),
        (10, DEVICE + 0xffc),
        (11, 2),
    ] {
        cpu.set_x(register, value);
    }
    cpu.set_pc(RAM);
    if !native {
        assert_eq!(cpu.run(1_000_000), RiscVExit::Ecall);
        let writes = controls.device_writes.lock().unwrap().clone();
        let traffic = (controls.device_reads.load(Ordering::Relaxed), writes);
        return (cpu, traffic, 0, 0);
    }
    while cpu.x(5) > PASSES - WARM {
        let run = cpu.run_native_slice(100, &SliceOptions::default());
        match run.outcome {
            NativeOutcome::Interpret => assert_eq!(cpu.step(), RiscVExit::Continue),
            NativeOutcome::Exit(exit) => panic!("{exit:?} at {:#x}", cpu.pc()),
            NativeOutcome::Boundary | NativeOutcome::Device(_) => {}
        }
    }
    // The code at the end of a budget is not hot.
    while cpu.pc() != RAM + 4 {
        assert_eq!(cpu.step(), RiscVExit::Continue);
    }
    let (fetched, before) = (fetches(), cpu.jit_stats().runtime_instructions);
    let run = cpu.run_native_slice(1_000_000, &SliceOptions::default());
    let fetched = fetches() - fetched;
    if run.outcome == NativeOutcome::Interpret {
        // The end of the program may not be compiled, and the verification
        // leaves accesses of devices to the interpreter.
        let steps = if verify_enabled() { 1_000_000 } else { 1 };
        assert_eq!(cpu.run(steps), RiscVExit::Ecall);
    } else {
        assert_eq!(run.outcome, NativeOutcome::Exit(RiscVExit::Ecall));
    }
    let performed = cpu.jit_stats().runtime_instructions - before;
    let writes = controls.device_writes.lock().unwrap().clone();
    let traffic = (controls.device_reads.load(Ordering::Relaxed), writes);
    (cpu, traffic, fetched, performed)
}

/// Atomic, vector and multiple accesses that reach the device are executed
/// without the interpreter, and native code goes on behind them.
#[test]
fn the_runtime_executes_instructions_with_several_device_accesses() {
    const C_NOP: u32 = 0x0001 << 16;
    let standard = Isa::rv64gc();
    let vendor = Isa {
        xthead: true,
        ..standard
    };
    let stack = Isa {
        zcmp: true,
        ..standard
    };
    let pairs = Isa {
        zacas: true,
        ..standard
    };
    let blocks = Isa {
        zicboz: true,
        ..standard
    };
    for (what, isa, body) in [
        ("amoadd.w x6, x7, (x3)", standard, &[0x0071_a32f][..]),
        ("lr.w and sc.w", standard, &[lr_w(6, 3), sc_w(12, 3, 7)]),
        ("amocas.q x6, x8, (x3)", pairs, &[0x2881_c32f]),
        ("vle8.v v8, (x1)", standard, &[0x0200_8407]),
        ("vse8.v v8, (x1)", standard, &[0x0200_8427]),
        ("vlse8.v v8, (x1), x11", standard, &[0x0ab0_8407]),
        ("vsoxei8.v v8, (x1), v12", standard, &[0x0ec0_8427]),
        ("vlseg2e8.v v8, (x1)", standard, &[0x2200_8407]),
        ("vle8ff.v v8, (x1)", standard, &[0x0300_8407]),
        ("th.ldd x6, x7, (x1), 0", vendor, &[0xf870_c30b]),
        ("th.sdd x6, x7, (x1), 0", vendor, &[0xf870_d30b]),
        ("cm.push {ra, s0}", stack, &[addi(2, 2, 16), 0xb852 | C_NOP]),
        (
            "cm.pop {ra, s0}",
            stack,
            &[addi(2, 2, -16), 0xba52 | C_NOP, addi(1, 0, 0)],
        ),
        ("cbo.zero (x3)", blocks, &[0x0041_a00f]),
        ("ld over two pages", standard, &[ld(6, 10, 0)]),
        ("sd over two pages", standard, &[sd(6, 10, 0)]),
    ] {
        println!("{what}");
        let direct = run_passes(isa, body, false);
        let native = run_passes(isa, body, true);
        assert!(
            native.0.checkpoint_state() == direct.0.checkpoint_state(),
            "{what}"
        );
        assert_eq!(native.1, direct.1, "{what}");
        assert!(native.1.0 + native.1.1.len() as u64 > 100, "{what}");
        if !verify_enabled() {
            assert_eq!(native.2, 0, "{what}: fetched");
            assert!(native.3 > 100, "{what}: {} performed", native.3);
        }
    }
}

/// A memory without devices has nothing to say about an instruction that native
/// code leaves because it changes compiled code.
#[test]
fn the_runtime_executes_stores_to_compiled_code() {
    const PASSES: u64 = 500;
    // The loop replaces the instruction at 16 with one of two others.
    let program = [
        andi(6, 5, 1),
        slli(6, 6, 21),
        add(6, 6, 7),
        sw(6, 1, 16),
        addi(8, 8, 1),
        addi(5, 5, -1),
        bne(5, 0, -24),
        ECALL,
    ];
    let [(native, fetched), (direct, _)] = [true, false].map(|native| {
        let board = Board::new(RAM, MEMORY_LEN, RAM..DEVICE, false);
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(board));
        cpu.write_memory(RAM, &assemble(&program)).unwrap();
        cpu.set_pc(RAM);
        cpu.set_x(1, RAM);
        cpu.set_x(5, PASSES);
        cpu.set_x(7, u64::from(addi(8, 8, 1)));
        let before = fetches();
        let exit = if native {
            cpu.run_user_jit(u64::MAX)
        } else {
            cpu.run(1_000_000)
        };
        assert_eq!(exit, RiscVExit::Ecall, "native {native}");
        (cpu, fetches() - before)
    });
    assert_eq!(direct.x(8), PASSES + 2 * (PASSES / 2));
    assert!(native.checkpoint_state() == direct.checkpoint_state());
    assert!(
        fetched < PASSES || verify_enabled(),
        "{fetched} fetched, {:?}",
        native.jit_stats()
    );
}

#[test]
fn a_fault_only_first_load_reads_the_device_after_ram() {
    // The refused device access is not the end of readable memory, and the CSR
    // swap after the load runs exactly once.
    let loads = [
        0x0300_8407, // vle8ff.v v8, (x1)
        0x2300_8407, // vlseg2e8ff.v v8, (x1)
    ];
    for load in loads {
        let program = [
            vsetvli(0, 9, 0), // e8, m1
            load,
            csrrw(7, MSCRATCH, 7),
            csrr(8, VL),
            add(6, 6, 8),
            addi(5, 5, -1),
            bne(5, 0, -24),
            ECALL,
        ];
        let finished = compare(&program, |cpu| {
            cpu.set_x(1, DEVICE - 8);
            cpu.set_x(5, 41);
            cpu.set_x(7, 0x1111);
            cpu.set_x(9, 16);
            cpu.csr_write(MSCRATCH as u16, 0x2222).unwrap();
        });
        assert_eq!(finished.cpu.x(6), 41 * 16);
        assert!(finished.device_reads > 0);
    }
}

/// Run a program that ends with an `ecall` in RAM at `ram`, with verified native
/// code and with direct execution. The result is the number of device reads and
/// writes.
fn compare_verified(
    config: RiscVConfig,
    ram: u64,
    program: &[u32],
    prepare: impl Fn(&mut RiscVCpu),
) -> (u64, usize) {
    let code = ram + MEMORY_LEN as u64 / 2;
    let run = |verify: bool| {
        let board = Board::new(ram, MEMORY_LEN, ram..ram + MEMORY_LEN as u64, false);
        let controls = board.controls();
        let mut cpu = RiscVCpu::new(config, Box::new(board));
        cpu.write_memory(code, &assemble(program)).unwrap();
        cpu.set_pc(code);
        prepare(&mut cpu);
        let exit = if verify {
            let policy = Policy {
                level: OptLevel::O2,
                eager: true,
                verify: true,
                defers_devices: false,
                time: TimeSource::Hart,
                continues_in_handlers: false,
                deliver: RiscVCpu::deliver_trap,
            };
            cpu.run_regions(1000, &policy)
        } else {
            cpu.run(1000)
        };
        assert_eq!(exit, RiscVExit::Ecall);
        let mut memory = vec![0; MEMORY_LEN];
        cpu.read_memory(ram, &mut memory).unwrap();
        let reads = controls.device_reads.load(Ordering::Relaxed);
        let writes = controls.device_writes.lock().unwrap().clone();
        (cpu.checkpoint_state(), memory, reads, writes)
    };
    let (verified, direct) = (run(true), run(false));
    assert!(verified.0 == direct.0);
    assert!(verified.1 == direct.1);
    assert_eq!(verified.2, direct.2);
    assert_eq!(verified.3, direct.3);
    (direct.2, direct.3.len())
}

/// Run 20 passes over 16 bytes, of which the last 8 belong to the device, with
/// [`compare_verified`].
fn compare_verified_vectors(program: &[u32], mask: [u8; 16]) -> (u64, usize) {
    compare_verified(RiscVConfig::rv64gc(), RAM, program, |cpu| {
        cpu.set_x(1, DEVICE - 8);
        cpu.set_x(5, 20);
        cpu.set_x(9, 16);
        cpu.set_vreg(0, &mask);
        cpu.set_vreg(8, &[0x5a; 16]);
    })
}

/// The interpreter repeats a store whose last elements belong to the device, so
/// the comparison must not expect the first ones after the native run.
#[test]
fn verification_undoes_the_elements_of_a_repeated_vector_store() {
    let program = [
        vsetvli(0, 9, 0), // e8, m1
        0x0200_8427,      // vse8.v v8, (x1)
        vadd_vi(8, 8, 3),
        addi(5, 5, -1),
        bne(5, 0, -12),
        ECALL,
    ];
    assert_eq!(compare_verified_vectors(&program, [0; 16]), (0, 20 * 8));
}

/// These instructions access RAM first and then the device. What native code has
/// done of them before it leaves is not part of the compared instructions.
#[test]
fn verification_stops_before_an_instruction_whose_second_access_waits() {
    const ABOVE: u64 = DEVICE + 0x1000;
    const C_NOP: u32 = 0x0001 << 16;
    let standard = Isa::rv64gc();
    let vendor = Isa {
        xthead: true,
        ..standard
    };
    let stack = Isa {
        zcmp: true,
        ..standard
    };
    // The stack pointer, the access and an instruction that restores the pointer.
    let push = (ABOVE + 8, 0xb852 | C_NOP, addi(2, 2, 16));
    let pop = (ABOVE - 8, 0xba52 | C_NOP, addi(2, 2, -16));
    let (sdd, swd) = ((0, 0xf870_d30b, NOP), (0, 0xe071_d30b, NOP));
    for (what, isa, ram, (sp, access, restore), expected) in [
        ("th.sdd x6, x7, (x1), 0", vendor, RAM, sdd, (0, 20)),
        ("th.swd x6, x7, (x3), 0", vendor, RAM, swd, (0, 20)),
        ("cm.push {ra, s0}", stack, ABOVE, push, (0, 20)),
        ("cm.pop {ra, s0}", stack, ABOVE, pop, (20, 0)),
    ] {
        let program = [
            addi(6, 6, 3),
            addi(8, 8, 5),
            access,
            restore,
            add(7, 7, 6),
            addi(5, 5, -1),
            bne(5, 0, -24),
            ECALL,
        ];
        let config = RiscVConfig {
            isa,
            ..RiscVConfig::rv64gc()
        };
        let accesses = compare_verified(config, ram, &program, |cpu| {
            cpu.set_x(1, DEVICE - 8);
            cpu.set_x(2, sp);
            cpu.set_x(3, DEVICE - 4);
            cpu.set_x(5, 20);
        });
        assert_eq!(accesses, expected, "{what}");
    }
}

/// Generated code skips inactive elements and calls the runtime for the first
/// active one. The access waits there, with `vstart` naming that element.
#[test]
fn verification_accepts_an_access_that_waits_at_its_first_active_element() {
    // Elements 9 and 12 to 15.
    let mut mask = [0; 16];
    mask[1] = 0xf2;
    for (access, expected) in [
        (0x0000_8407, (20 * 5, 0)), // vle8.v v8, (x1), v0.t
        (0x0000_8427, (0, 20 * 5)), // vse8.v v8, (x1), v0.t
    ] {
        let program = [
            vsetvli(0, 9, 0), // e8, m1
            access,
            vadd_vi(8, 8, 3),
            addi(5, 5, -1),
            bne(5, 0, -12),
            ECALL,
        ];
        assert_eq!(
            compare_verified_vectors(&program, mask),
            expected,
            "{access:#x}"
        );
    }
}

/// RAM whose second half refuses stores. It counts the reads there, which can
/// give a page of a process its frame.
#[derive(Debug)]
struct HalfWritable {
    ram: FlatMemory,
    reads: Arc<AtomicU64>,
}

const READ_ONLY: u64 = MEMORY_LEN as u64 / 2;

impl Memory for HalfWritable {
    fn read(&self, address: u64, buffer: &mut [u8]) -> MemResult<()> {
        if address >= READ_ONLY {
            self.reads.fetch_add(1, Ordering::Relaxed);
        }
        self.ram.read(address, buffer)
    }

    fn write(&mut self, address: u64, data: &[u8]) -> MemResult<()> {
        self.probe(address, data.len(), true)?;
        self.ram.write(address, data)
    }

    fn probe(&self, address: u64, size: usize, write: bool) -> MemResult<()> {
        if write && address >= READ_ONLY {
            return Err(MemError::OutOfBounds {
                addr: address,
                size,
            });
        }
        self.ram.probe(address, size, write)
    }
}

/// The log of replaced bytes contains nothing of a store that faults, and the
/// page is not read for it.
#[test]
fn verification_does_not_read_where_a_store_faults() {
    const CODE: u64 = 0x1000;
    let program = [
        sd(2, 1, 0),
        addi(1, 1, 8),
        addi(5, 5, 1),
        bne(1, 3, -12),
        ECALL,
    ];
    for verify in [false, true] {
        let reads = Arc::new(AtomicU64::new(0));
        let memory = HalfWritable {
            ram: FlatMemory::new(0, MEMORY_LEN),
            reads: Arc::clone(&reads),
        };
        let mut cpu = RiscVCpu::new(RiscVConfig::rv64gc(), Box::new(memory));
        cpu.write_memory(CODE, &assemble(&program)).unwrap();
        cpu.set_pc(CODE);
        for (register, value) in [(1, READ_ONLY - 80), (2, 0x55), (3, READ_ONLY + 80)] {
            cpu.set_x(register, value);
        }
        let policy = Policy {
            level: OptLevel::O2,
            eager: true,
            verify,
            defers_devices: false,
            time: TimeSource::Hart,
            continues_in_handlers: false,
            deliver: RiscVCpu::deliver_trap,
        };
        let trap = Trap {
            cause: cause::STORE_ACCESS_FAULT,
            tval: READ_ONLY,
        };
        assert_eq!(cpu.run_regions(1000, &policy), RiscVExit::Trap(trap));
        assert_eq!(cpu.x(5), 10, "verify {verify}");
        assert_eq!(reads.load(Ordering::Relaxed), 0, "verify {verify}");
    }
}

#[test]
fn a_store_conditional_to_a_device_keeps_its_reservation() {
    let program = [
        lr_w(10, 1),
        sc_w(11, 1, 5),
        bne(11, 0, -8),
        addi(5, 5, -1),
        bne(5, 0, -16),
        ECALL,
    ];
    let finished = compare(&program, |cpu| {
        cpu.set_x(1, DEVICE);
        cpu.set_x(5, 200);
    });
    assert_eq!(finished.device_writes.len(), 200);
    assert_eq!(finished.device_reads, 200);
}
