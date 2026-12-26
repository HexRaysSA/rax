//! Instructions whose device access waits until native code has returned.

use std::sync::atomic::Ordering;

use rax_model_riscv::{Isa, RiscVConfig, RiscVExit};
use rax_smir::optimize::OptLevel;

use super::super::SliceOptions;
use super::super::runtime::{NativeOutcome, Policy, TimeSource};
use super::MEMORY_LEN;
use super::asm::*;
use super::board::{Board, DEVICE};
use crate::cpu::RiscVCpu;

const MSCRATCH: u32 = 0x340;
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
                NativeOutcome::Boundary => return None,
                NativeOutcome::Exit(exit) => return Some(exit),
                NativeOutcome::Interpret => {}
            }
        }
        Some(cpu.step()).filter(|&exit| exit != RiscVExit::Continue)
    });
    assert_eq!(exit, Some(RiscVExit::Ecall), "native {native}");
    assert!(!native || consumed > 50, "{consumed}");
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
