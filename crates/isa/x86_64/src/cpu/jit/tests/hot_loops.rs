//! Loops that the run loop promotes to native code and that then meet an event
//! native code cannot handle by itself.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use rax_contracts::{VCpu, VcpuExit};
use rax_core::error::Result;
use rax_devices_core::bus::MmioDevice;
use rax_devices_core::pci::{Bar, ConfigSpace, PciStub};
use vm_memory::{Bytes, GuestAddress};

use super::batches::repeats_native_code;
use super::census::machine::{Machine, Mode};
use super::*;

const CODE: u64 = 0x10_0000;
const HLT: u8 = 0xF4;
/// Address behind the memory of the machine.
const END: u64 = 0x40_0000;

/// A device register that counts its reads, as a FIFO does.
struct Fifo(Arc<AtomicU32>);

impl MmioDevice for Fifo {
    fn read(&mut self, _addr: u64, data: &mut [u8]) {
        data.fill(0);
        data[0] = self.0.fetch_add(1, Ordering::Relaxed) as u8;
    }

    fn write(&mut self, _addr: u64, _data: &[u8]) {}
}

/// Put a [`Fifo`] at `base` and return its counter.
pub(super) fn attach_fifo(machine: &mut Machine, base: u64) -> Arc<AtomicU32> {
    const SIZE: u32 = 0x1000;
    const COMMAND: usize = 4;
    const MEMORY_SPACE: u16 = 2;
    const BAR0: usize = 0x10;
    let reads = Arc::new(AtomicU32::new(0));
    let mut space = ConfigSpace::device(1, 1, 0, 0).with_bar(0, Bar::mem32(SIZE));
    space.set_u16(COMMAND, MEMORY_SPACE);
    space.set_u32(BAR0, base as u32);
    let mut bridge = PciStub::new();
    let device = Box::new(Fifo(Arc::clone(&reads)));
    bridge.attach_mmio(0, 1, 0, space, 0, device);
    let bridge = Arc::new(Mutex::new(bridge));
    let end = base + u64::from(SIZE);
    machine.cpu.mmu.set_pci_bridge(bridge, base, end);
    reads
}

/// Run until the guest halts or a fault cannot be delivered.
fn run(machine: &mut Machine) -> Result<()> {
    loop {
        // The run loop also returns `Hlt` at the end of a time slice.
        let exit = machine.cpu.run()?;
        assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
        if machine.cpu.halted {
            return Ok(());
        }
    }
}

/// Every pass maps another page at the address of the running loop and reloads
/// CR3 with the value that it has. The rest of the pass comes from the new page.
#[test]
fn a_loop_follows_the_mapping_of_its_code() {
    const FRAMES: [u64; 2] = [0, 0x20_0000];
    /// Present, writable, accessed, dirty and 2 MiB large.
    const LARGE_PAGE: u64 = 0xE7;
    /// The last 2 MiB of the page directory, which the machine leaves empty.
    const ALIAS: u64 = 511 * 0x20_0000;
    const ALIAS_ENTRY: u64 = 0x3000 + 511 * 8;
    const PASSES: u64 = 2000;

    let mut machine = Machine::new(Mode::Long);
    for (frame, value) in FRAMES.into_iter().zip([1u8, 100]) {
        let code = [
            &[0x48, 0x89, 0x03][..],       // MOV [RBX], RAX
            &[0x0F, 0x22, 0xD9],           // MOV CR3, RCX
            &[0x48, 0x83, 0xC2, value],    // ADD RDX, value
            &[0x48, 0x96],                 // XCHG RAX, RSI
            &[0xFF, 0xCF],                 // DEC EDI
            &[0x75, 0u8.wrapping_sub(16)], // JNZ to the first MOV
            &[HLT],
        ]
        .concat();
        machine
            .memory
            .write_slice(&code, GuestAddress(frame + CODE))
            .unwrap();
    }
    machine
        .memory
        .write_obj(LARGE_PAGE, GuestAddress(ALIAS_ENTRY))
        .unwrap();
    machine.reset_cpu();
    let regs = &mut machine.cpu.regs;
    regs.rip = ALIAS + CODE;
    regs.rbx = ALIAS_ENTRY;
    [regs.rax, regs.rsi] = FRAMES.map(|frame| frame | LARGE_PAGE);
    regs.rcx = machine.cpu.sregs.cr3;
    regs.rdx = 0;
    regs.rdi = PASSES;

    run(&mut machine).unwrap();
    assert_eq!(machine.cpu.regs.rdx, PASSES / 2 * (1 + 100));
}

/// Every pass loads CR3, and the two address spaces have different functions at
/// one address. The loop itself can be in a global page.
#[test]
fn a_loop_changes_the_address_space() {
    const PML4: u64 = 0x1000;
    /// PML4, page directory pointer table and page directory of the second
    /// address space.
    const TABLES: [u64; 3] = [0x8000, 0x9000, 0xA000];
    const PAGE_DIRECTORY: u64 = 0x3000;
    const SIZE: u64 = 0x20_0000;
    const LARGE_PAGE: u64 = 0xE7;
    const GLOBAL: u64 = 1 << 8;
    const CR4_PGE: u64 = 1 << 7;
    /// Page of the function, the third one of the page directories.
    const FUNCTION: u64 = 2 * SIZE + CODE + 0x1000;
    const PASSES: u64 = 2000;
    const LOOP: [u8; 13] = [
        0x0F, 0x22, 0xD9, // MOV CR3, RCX
        0x48, 0x87, 0xF1, // XCHG RCX, RSI
        0xFF, 0xD3, // CALL RBX
        0xFF, 0xCF, // DEC EDI
        0x75, 0xF4, // JNZ to the first MOV
        HLT,
    ];

    for global in [false, true] {
        let mut machine = Machine::new(Mode::Long);
        let write = |address: u64, value: u64| {
            machine
                .memory
                .write_obj(value, GuestAddress(address))
                .unwrap();
        };
        let kernel = if global { GLOBAL } else { 0 };
        write(TABLES[0], TABLES[1] | 7);
        write(TABLES[1], TABLES[2] | 7);
        for (directory, frame) in [(PAGE_DIRECTORY, 0), (TABLES[2], SIZE)] {
            write(directory, LARGE_PAGE | kernel);
            write(directory + 8, SIZE | LARGE_PAGE);
            write(directory + 16, frame | LARGE_PAGE);
        }
        for (frame, value) in [(0, 1u8), (SIZE, 100)] {
            // ADD RDX, value; RET.
            let function = [0x48, 0x83, 0xC2, value, 0xC3];
            let address = GuestAddress(frame + CODE + 0x1000);
            machine.memory.write_slice(&function, address).unwrap();
        }
        machine
            .memory
            .write_slice(&LOOP, GuestAddress(CODE))
            .unwrap();
        machine.reset_cpu();
        if global {
            machine.cpu.sregs.cr4 |= CR4_PGE;
        }
        let regs = &mut machine.cpu.regs;
        (regs.rip, regs.rbx, regs.rdi) = (CODE, FUNCTION, PASSES);
        (regs.rcx, regs.rsi, regs.rdx) = (PML4, TABLES[0], 0);

        run(&mut machine).unwrap();
        assert_eq!(machine.cpu.regs.rdx, PASSES / 2 * (1 + 100), "{global}");
    }
}

/// The run loop delivers the faults of native code, and the handler becomes
/// native code as well.
#[test]
fn a_loop_faults_in_every_pass() {
    const GDT: u64 = 0x5000;
    const IDT: u64 = 0x6000;
    const PAGE_FAULT: u64 = 14;
    const HANDLER: u64 = CODE + 0x1000;
    const PASSES: u64 = 2000;
    const LOOP: [u8; 11] = [
        0x48, 0x8B, 0x06, // MOV RAX, [RSI]
        0x48, 0xFF, 0xC2, // INC RDX
        0xFF, 0xCF, // DEC EDI
        0x75, 0xF6, // JNZ to the MOV
        HLT,
    ];
    const HANDLER_CODE: [u8; 14] = [
        0x49, 0xFF, 0xC0, // INC R8
        0x48, 0x83, 0xC4, 0x08, // ADD RSP, 8
        0x48, 0x83, 0x04, 0x24, 0x03, // ADD QWORD [RSP], 3
        0x48, 0xCF, // IRETQ
    ];

    let mut machine = Machine::new(Mode::Long);
    let memory = &machine.memory;
    for (index, descriptor) in [0u64, 0x00AF_9B00_0000_FFFF, 0x00CF_9300_0000_FFFF]
        .into_iter()
        .enumerate()
    {
        let address = GuestAddress(GDT + index as u64 * 8);
        memory.write_obj(descriptor, address).unwrap();
    }
    // Present interrupt gate for selector 8.
    let gate = (HANDLER & 0xFFFF) | (8 << 16) | (0x8E << 40) | ((HANDLER >> 16) << 48);
    let address = GuestAddress(IDT + PAGE_FAULT * 16);
    memory.write_obj(gate, address).unwrap();
    memory.write_slice(&LOOP, GuestAddress(CODE)).unwrap();
    memory
        .write_slice(&HANDLER_CODE, GuestAddress(HANDLER))
        .unwrap();
    machine.reset_cpu();
    let sregs = &mut machine.cpu.sregs;
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 23);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
    let regs = &mut machine.cpu.regs;
    (regs.rip, regs.rsi, regs.rdi) = (CODE, END, PASSES);
    (regs.rdx, regs.r8) = (0, 0);

    run(&mut machine).unwrap();
    let regs = &machine.cpu.regs;
    assert_eq!((regs.rdx, regs.r8), (PASSES, PASSES));
    assert!(machine.cpu.jit_region_count() != 0);
}

/// The run loop polls the timers between two time slices, also while the guest
/// waits in a loop that calls a function in each pass.
#[test]
fn a_loop_with_a_call_ends_with_its_time_slice() {
    const FLAG: u64 = 0x20_0000;
    const SLICES: usize = 60;
    const PATIENCE: Duration = Duration::from_secs(20);
    const PROGRAM: [u8; 16] = [
        0xE8, 0x06, 0x00, 0x00, 0x00, // CALL to the INC
        0x83, 0x3B, 0x00, // CMP DWORD [RBX], 0
        0x74, 0xF6, // JE to the CALL
        HLT, 0xFF, 0xC2, // INC EDX
        0xFF, 0xC2, // INC EDX
        0xC3, // RET
    ];

    let mut machine = Machine::new(Mode::Long);
    let memory = Arc::clone(&machine.memory);
    memory.write_slice(&PROGRAM, GuestAddress(CODE)).unwrap();
    memory.write_obj(0u32, GuestAddress(FLAG)).unwrap();
    machine.reset_cpu();
    (machine.cpu.regs.rip, machine.cpu.regs.rbx) = (CODE, FLAG);

    let (finished, wait) = mpsc::channel::<()>();
    let watchdog = std::thread::spawn(move || {
        // Ends the loop if the slice does not.
        if wait.recv_timeout(PATIENCE).is_err() {
            memory.write_obj(1u32, GuestAddress(FLAG)).unwrap();
        }
    });
    for slice in 0..SLICES {
        let exit = machine.cpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
        assert!(!machine.cpu.halted, "slice {slice} did not end");
    }
    assert!(machine.cpu.jit_region_count() != 0);
    drop(finished);
    watchdog.join().unwrap();
}

/// Programs that never leave a branch to itself, some of them after a loop of
/// one instruction that counts RCX down. A second branch ends the region behind
/// a conditional one.
fn branches_to_themselves(mode: Mode) -> Vec<(&'static str, Vec<u8>, u64)> {
    /// Passes of the loops that end.
    const PASSES: u64 = 40_000;
    let near = if mode.is_16_bit() {
        vec![0xE9, 0xFD, 0xFF]
    } else {
        vec![0xE9, 0xFB, 0xFF, 0xFF, 0xFF]
    };
    vec![
        ("jmp short", vec![0xEB, 0xFE], PASSES),
        ("jmp near", near, PASSES),
        ("jmp rax", vec![0xFF, 0xE0], PASSES),
        ("jnz", vec![0x75, 0xFE, 0xEB, 0xFE], PASSES),
        ("jrcxz", vec![0xE3, 0xFE, 0xEB, 0xFE], 0),
        ("loop; jmp", vec![0xE2, 0xFE, 0xEB, 0xFE], PASSES),
        ("loopne; jmp", vec![0xE0, 0xFE, 0xEB, 0xFE], PASSES),
    ]
}

const MODES: [Mode; 4] = [
    Mode::Long,
    Mode::Protected32,
    Mode::Real16,
    Mode::Virtual8086,
];

/// A machine in front of `code` with ZF clear, `rcx` in RCX and the address of
/// the code in RAX.
fn in_front_of(mode: Mode, code: &[u8], rcx: u64) -> Machine {
    let mut machine = Machine::new(mode);
    let pc = machine.load(code);
    let regs = &mut machine.cpu.regs;
    (regs.rax, regs.rcx) = (pc, rcx);
    regs.rflags &= !flags::bits::ZF;
    machine
}

/// A branch to itself is a loop of one instruction. It becomes native code, and
/// a budget ends it exactly.
#[test]
fn a_branch_to_itself_becomes_native_code() {
    const BUDGET: u64 = 100_001;
    /// Instructions in front of the native code, for each loop of a program.
    const SAMPLES: u64 = 200;

    for mode in MODES {
        for (name, code, rcx) in branches_to_themselves(mode) {
            let case = format!("{mode:?} {name}");
            let mut direct = in_front_of(mode, &code, rcx).cpu;
            let mut native = in_front_of(mode, &code, rcx).cpu;
            for _ in 0..BUDGET {
                assert!(direct.step().unwrap().is_none(), "{case}");
            }
            direct.materialize_flags();
            let retired = native.insn_count;
            let run = native.run_retirement_budget_inner(BUDGET).unwrap();
            assert_eq!(run.retired, BUDGET, "{case}: {:?}", run.stop);
            assert_eq!(native.insn_count - retired, BUDGET, "{case}");
            let [expected, actual] = [&direct, &native].map(|cpu| format!("{:?}", cpu.regs));
            assert_eq!(actual, expected, "{case}");
            let interpreted = native.interpreted;
            assert!(
                interpreted <= 2 * SAMPLES || repeats_native_code(),
                "{case}: {interpreted}"
            );
        }
    }
}

/// Time of one pass through each of the loops.
#[test]
#[ignore = "a measurement"]
fn measure_branches_to_themselves() {
    const BUDGET: u64 = 20_000_000;
    for (name, code, rcx) in branches_to_themselves(Mode::Long) {
        let mut cpu = in_front_of(Mode::Long, &code, rcx).cpu;
        let start = std::time::Instant::now();
        let run = cpu.run_retirement_budget_inner(BUDGET).unwrap();
        let nanoseconds = start.elapsed().as_nanos() as f64;
        assert_eq!(run.retired, BUDGET);
        println!("{name}: {:.2} ns", nanoseconds / BUDGET as f64);
    }
}

/// Neither the end of a time slice nor an interrupt waits for a branch to
/// itself.
#[test]
fn a_branch_to_itself_ends_with_its_time_slice() {
    const SLICES: usize = 3;
    for mode in MODES {
        for (name, code, rcx) in branches_to_themselves(mode) {
            let case = format!("{mode:?} {name}");
            let mut cpu = in_front_of(mode, &code, rcx).cpu;
            for _ in 0..SLICES {
                let exit = cpu.run().unwrap();
                assert!(matches!(exit, VcpuExit::Hlt), "{case}: {exit:?}");
                assert!(!cpu.halted, "{case}");
            }
            assert!(
                cpu.insn_count > cpu.interpreted || repeats_native_code(),
                "{case}"
            );
            assert!(cpu.jit_region_count() != 0, "{case}");

            cpu.regs.rflags |= flags::bits::IF;
            cpu.request_interrupt_window(true);
            while cpu.irq_window_requested {
                cpu.run().unwrap();
            }
            assert!(cpu.can_inject_interrupt(), "{case}");
        }
    }
}

/// An instruction reads a device register and faults at its other operand. The
/// fault must not lead to a second read.
#[test]
fn a_fault_behind_a_device_access_does_not_repeat_it() {
    const DEVICE: u64 = 0x38_0000;
    const PASSES: u64 = 0x100;
    // Both loops end with JMP to the first instruction.
    let programs: [(&str, &[u8]); 3] = [
        ("movsb", &[0xA4, 0xEB, 0xFD]),
        ("push qword [rsi]", &[0xFF, 0x36, 0xEB, 0xFC]),
        ("pop qword [rdi]", &[0x8F, 0x07, 0xEB, 0xFC]),
    ];
    for (name, code) in programs {
        let mut machine = Machine::new(Mode::Long);
        let reads = attach_fifo(&mut machine, DEVICE);
        machine
            .memory
            .write_slice(code, GuestAddress(CODE))
            .unwrap();
        machine.reset_cpu();
        let regs = &mut machine.cpu.regs;
        regs.rip = CODE;
        regs.rsi = DEVICE;
        regs.rdi = END - PASSES;
        // PUSH stores below 0, where nothing is mapped, after `PASSES` rounds.
        regs.rsp = PASSES * 8;
        let expected = if name.starts_with("pop") {
            // The destination of POP is absent from the beginning.
            regs.rdi = END;
            regs.rsp = DEVICE;
            1
        } else {
            PASSES + 1
        };

        run(&mut machine).expect_err(name);
        assert_eq!(machine.cpu.regs.rip, CODE, "{name}");
        let promoted = machine.cpu.jit_region_count() != 0;
        assert_eq!(promoted, expected > 1, "{name}");
        assert_eq!(u64::from(reads.load(Ordering::Relaxed)), expected, "{name}");
    }
}

/// A region ends in front of a device access at the head of a loop. The back
/// edge of the loop leaves the region at the same address, so the verifier has
/// to tell the two exits apart by the number of instructions. It ends the
/// process if they differ.
#[cfg(target_arch = "x86_64")]
#[test]
fn verification_stops_in_front_of_a_loop_head_that_did_not_run() {
    const DEVICE: u64 = 0x38_0000;
    // INC EAX; head: MOVSB; JMP head
    const PROGRAM: [u8; 5] = [0xFF, 0xC0, 0xA4, 0xEB, 0xFD];
    const HEAD: u64 = CODE + 2;
    for entry in [CODE, HEAD] {
        let mut machine = Machine::new(Mode::Long);
        let reads = attach_fifo(&mut machine, DEVICE);
        machine
            .memory
            .write_slice(&PROGRAM, GuestAddress(CODE))
            .unwrap();
        machine.reset_cpu();
        let cpu = &mut machine.cpu;
        cpu.regs.rip = entry;
        cpu.regs.rax = 0;
        cpu.regs.rsi = DEVICE;
        let retired = u64::from(entry != HEAD);
        let first = cpu.insn_count;

        let region = cpu.jit_compile_region().unwrap().unwrap();
        assert!(region.yielded_backward_exit_pcs.contains(&HEAD));
        cpu.jit_run_region_verified(&region);
        assert_eq!(cpu.regs.rip, HEAD, "{entry:#x}");
        assert_eq!(cpu.insn_count - first, retired, "{entry:#x}");
        assert_eq!(cpu.regs.rax, retired, "{entry:#x}");
        assert_eq!(cpu.regs.rsi, DEVICE, "{entry:#x}");
        assert_eq!(reads.load(Ordering::Relaxed), 0, "{entry:#x}");
    }
}
