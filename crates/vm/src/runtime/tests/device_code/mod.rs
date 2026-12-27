//! Devices that replace native code while a processor runs.
//!
//! One or two processors on threads of their own wait for requests. For each one
//! a device first replaces a page of guest memory and then completes the
//! request. Every second time the page holds a function, which the guest calls
//! after the synchronization that its architecture requires for new code. In
//! between the page holds data, which the guest reads and writes. An old
//! instruction gives a wrong sum.
//!
//! x86 guests get the pages from the NVMe controller of the PC, whose transfers
//! run on an I/O worker. No machine of the other guests has a device that
//! writes memory beside its processors, so these guests get them through
//! [`DeviceMemory`], which is what such a device model has to use. The boards
//! with devices on the thread of the processor have tests beside their models.
//!
//! The programs for AArch64 and RISC-V also work without the report of the
//! device, because `IC IVAU` and `FENCE.I` check or drop native code by
//! themselves. All other programs then execute old code.

mod machine;
mod nvme;
mod programs;

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use rax_backend_emulator::arm::aarch64::Aarch64Vcpu;
use rax_backend_emulator::riscv::RiscVVcpu;
use rax_contracts::{RetirementStop, VCpu};
use rax_isa_arm::aarch32::adapter::Aarch32Vcpu;
use rax_isa_arm::aarch64::cpu::Aarch64ClusterCoherency;
use rax_isa_hexagon::HexagonVcpu;
use rax_isa_x86_64::X86_64Vcpu;
use vm_memory::{Bytes, GuestAddress, GuestMemory, GuestMemoryMmap};

use self::programs::{Program, X86Sync};
use crate::config::{Endianness, HexagonIsa};
use crate::memory::code_pages::CodePageDirectory;
use crate::memory::reservations::DeviceMemory;
use crate::vcpu::{CpuState, Segment};

const MEMORY_SIZE: usize = 0x4_0000;
const PROGRAM: u64 = 0x1000;
/// The virtual address of the replaced page.
const PAGE: u64 = 0x4000;
/// The physical address of the page in the second address space.
const OTHER_PAGE: u64 = 0x6000;
const PAGE_SIZE: usize = 0x1000;
/// The stacks of x86 processors.
const STACKS: [u64; 2] = [0xF000, 0xE000];
/// The mailboxes of the processors. Each has the request, an unused word, the
/// sum, and the last completed request. The request is the last word of a block,
/// so a drive that writes it does not write the answers of the processor.
const MAILBOXES: [u64; 2] = [0x1_01FC, 0x1_05FC];
/// The first page table of x86 guests. That of the second address space
/// follows after 0x2000 bytes, because [`X86Sync::SwitchCr3`] changes this bit.
const PAGE_TABLES: u64 = 0x1_4000;

const ROUNDS: u32 = 60;
/// The calls of a new function. All processors compile it after fewer calls.
const CALLS: u32 = 400;

/// One request to the guest.
struct Round {
    request: u32,
    /// The physical address of the page and its new contents.
    address: u64,
    page: Vec<u8>,
    /// The sum of the guest if it uses the new contents.
    sum: u32,
}

/// The requests to the guest with `program`. With `switches` the guest changes
/// between two address spaces before it calls a new function.
fn rounds(program: &Program, switches: bool) -> Vec<Round> {
    (1..=ROUNDS)
        .map(|request| {
            let mut page = vec![request as u8; PAGE_SIZE];
            let is_code = request % 2 == 1;
            let sum = if is_code {
                let value = 1 + (request * 37 % 250) as u8;
                let function = (program.function)(value);
                page[..function.len()].copy_from_slice(&function);
                CALLS * u32::from(value)
            } else {
                let words = (0..16).map(|index| (request + index).wrapping_mul(0x9E37_79B9));
                for (bytes, word) in page.chunks_exact_mut(4).zip(words.clone()) {
                    bytes.copy_from_slice(&word.to_le_bytes());
                }
                words.fold(0, u32::wrapping_add)
            };
            let in_second_space = switches && request.div_ceil(2) % 2 == 1;
            Round {
                request,
                address: if in_second_space { OTHER_PAGE } else { PAGE },
                page,
                sum,
            }
        })
        .collect()
}

fn memory(program: &Program) -> Arc<GuestMemoryMmap> {
    let ranges = [(GuestAddress(0), MEMORY_SIZE)];
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&ranges).unwrap());
    load(program, &memory);
    memory
}

fn load(program: &Program, memory: &GuestMemoryMmap) {
    memory
        .write_slice(&program.code, GuestAddress(PROGRAM))
        .unwrap();
    memory
        .write_slice(&program.nop, GuestAddress(PAGE - 4))
        .unwrap();
}

/// Executes up to `budget` instructions as the run loops of a VM do.
fn retire(cpu: &mut impl VCpu, budget: u64) {
    use RetirementStop::{BudgetExhausted, StateChange};
    let stop = cpu.run_retirement_budget(budget).unwrap().stop;
    assert!(matches!(stop, BudgetExhausted | StateChange), "{stop:?}");
}

/// Executes up to `budget` instructions. AArch32 processors with a budget of
/// retired instructions do not use native code.
fn step(cpu: &mut Aarch32Vcpu, budget: u64) {
    let mut attempted = 0;
    let exit = cpu.step_insns(budget, None, &mut attempted).unwrap();
    assert!(exit.is_none(), "{exit:?} at {attempted:#x}");
}

/// Writes to the pages with code, at places that no guest uses, until `running`
/// is false. The processors drop and compile code all the time, so the other
/// transfers meet them at every point of that.
fn disturb(memory: &Arc<GuestMemoryMmap>, running: &AtomicBool) {
    const FIRST_UNUSED: u64 = 0xC00;
    const LONGEST: usize = 256;
    let device = DeviceMemory::new(memory.clone());
    let mut state = 0x5EED_2512_0001_u64;
    let mut random = |limit: u64| {
        // xorshift64
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 16) % limit
    };
    while running.load(Ordering::Relaxed) {
        let page = [PROGRAM, PAGE, OTHER_PAGE][random(3) as usize];
        let bytes = [random(256) as u8; LONGEST];
        let bytes = &bytes[..1 + random(LONGEST as u64) as usize];
        let offset = FIRST_UNUSED + random(PAGE_SIZE as u64 - FIRST_UNUSED - bytes.len() as u64);
        device.write(page + offset, bytes).unwrap();
        // Long pauses let the processors execute native code.
        let longest_pause = 1 << random(12);
        let end = Instant::now() + Duration::from_micros(random(longest_pause));
        while Instant::now() < end {
            std::thread::yield_now();
        }
    }
}

/// What a processor did wrong.
#[derive(Debug, PartialEq, Eq)]
enum Failure {
    /// It completed the request with another sum.
    OldContents { processor: usize, request: u32 },
    /// It did not complete the request.
    Incomplete { processor: usize, request: u32 },
    /// No processor compiled a function in the page, although it compiled other
    /// code. The right sums only show that no old instruction was interpreted.
    OnlyInterpreted,
}

/// Whether native code of the function at `address` exists. AArch64 processors
/// do not tell.
fn is_compiled(memory: &GuestMemoryMmap, address: u64) -> bool {
    let page = memory.get_host_address(GuestAddress(address)).unwrap();
    CodePageDirectory::for_memory(memory).is_code_page(page as usize)
}

/// Has `deliver` write the page and the requests of each round, and checks the
/// answers of `processors` processors, while `is_running` tells that they run.
fn hand_over(
    memory: &GuestMemoryMmap,
    processors: usize,
    is_running: impl Fn(usize) -> bool,
    rounds: &[Round],
    mut deliver: impl FnMut(&Round),
) -> Vec<Failure> {
    let word = |address: u64| -> u32 {
        memory
            .load(GuestAddress(address), Ordering::Acquire)
            .unwrap()
    };
    let mut failures = Vec::new();
    let (mut compiled, mut compiled_program) = (false, false);
    for round in rounds {
        deliver(round);
        let request = round.request;
        let deadline = Instant::now() + Duration::from_secs(60);
        for (processor, mailbox) in MAILBOXES.into_iter().enumerate().take(processors) {
            while word(mailbox + 12) != request {
                if !is_running(processor) || Instant::now() > deadline {
                    failures.push(Failure::Incomplete { processor, request });
                    return failures;
                }
                std::thread::yield_now();
            }
            if word(mailbox + 8) != round.sum {
                failures.push(Failure::OldContents { processor, request });
            }
        }
        compiled |= is_compiled(memory, round.address);
        compiled_program |= is_compiled(memory, PROGRAM);
    }
    if failures.is_empty() && compiled_program && !compiled {
        failures.push(Failure::OnlyInterpreted);
    }
    failures
}

/// Writes the page and the requests of `round`.
fn write_round(device: &DeviceMemory, round: &Round) {
    device.write(round.address, &round.page).unwrap();
    for mailbox in MAILBOXES {
        device.write(mailbox, &round.request.to_le_bytes()).unwrap();
    }
}

/// Repeats `execute` for each of `cpus` on its own thread, and has `deliver`
/// write the page and the requests of each round.
fn exchange<C: Send>(
    cpus: &mut [C],
    execute: impl Fn(&mut C) + Sync,
    memory: &Arc<GuestMemoryMmap>,
    disturbed: bool,
    rounds: &[Round],
    deliver: impl FnMut(&Round),
) -> Vec<Failure> {
    let running = AtomicBool::new(true);
    std::thread::scope(|scope| {
        let (running, execute) = (&running, &execute);
        let workers: Vec<_> = cpus
            .iter_mut()
            .map(|cpu| {
                scope.spawn(move || {
                    while running.load(Ordering::Relaxed) {
                        execute(cpu);
                    }
                })
            })
            .collect();
        if disturbed {
            scope.spawn(move || disturb(memory, running));
        }
        let is_running = |processor: usize| !workers[processor].is_finished();
        let failures = hand_over(memory, workers.len(), is_running, rounds, deliver);
        running.store(false, Ordering::Relaxed);
        failures
    })
}

/// How [`check`] runs a program.
struct Run {
    program: Program,
    processors: u32,
    /// The instructions of a processor between two returns to its thread.
    slice: u64,
    /// Whether another device writes to the pages with code, see [`disturb`].
    disturbed: bool,
}

/// Checks the results of `program` in long and in short slices of instructions,
/// with one and two processors, and beside other transfers. `exchange` handles
/// all rounds of a run. It returns the wrong ones and how much native code each
/// processor executed.
///
/// A guest that writes its data pages reports by this that their code changed.
/// Only the guest without these stores shows that the device reports it.
fn check(program: impl Fn() -> Program, exchange: impl Fn(&Run) -> (Vec<Failure>, Vec<u64>)) {
    let runs = [
        (1, 1_000_000, false),
        (1, 1000, false),
        (2, 1_000_000, false),
        (1, 1_000_000, true),
        (2, 1_000_000, true),
    ];
    for (processors, slice, disturbed) in runs {
        for program in [program().read_only(), program()] {
            let run = Run {
                program,
                processors,
                slice,
                disturbed,
            };
            let (mut failures, native) = exchange(&run);
            if disturbed {
                // The other transfers drop the native code all the time, so it
                // may be absent after each round.
                failures.retain(|failure| *failure != Failure::OnlyInterpreted);
            }
            let run = format!(
                "{processors} processors in slices of {slice}, other transfers: {disturbed}"
            );
            assert_eq!(failures, [], "{run}");
            if std::env::var_os("RAX_NO_JIT").is_none() {
                assert!(!native.contains(&0), "no native code: {run}");
            }
        }
    }
}

/// Checks `program` on processors for which `execute` runs a slice and `native`
/// tells how much native code it executed. `connect` tells the processors of a
/// run of each other. The pages come through [`DeviceMemory`].
fn check_directly<C: VCpu>(
    program: fn() -> Program,
    new: impl Fn(u32, &Arc<GuestMemoryMmap>) -> C,
    connect: fn(&mut [C]),
    execute: fn(&mut C, u64),
    native: impl Fn(&C) -> u64,
) {
    check(program, |run| {
        let memory = memory(&run.program);
        let mut cpus: Vec<C> = (0..run.processors).map(|id| new(id, &memory)).collect();
        connect(&mut cpus);
        let device = DeviceMemory::new(memory.clone());
        let failures = exchange(
            &mut cpus,
            |cpu| execute(cpu, run.slice),
            &memory,
            run.disturbed,
            &rounds(&run.program, false),
            |round| write_round(&device, round),
        );
        (failures, cpus.iter().map(&native).collect())
    });
}

fn x86_64(id: u32, memory: &Arc<GuestMemoryMmap>) -> X86_64Vcpu {
    let mut cpu = X86_64Vcpu::new(id, memory.clone());
    prepare_x86_64(&mut cpu, id, memory);
    cpu
}

/// Puts an x86-64 processor in 64-bit mode with two address spaces. Both map
/// the first 2 MiB to themselves, except that the second one has the page at
/// [`PAGE`] at [`OTHER_PAGE`].
fn prepare_x86_64(cpu: &mut dyn VCpu, id: u32, memory: &GuestMemoryMmap) {
    const PRESENT_WRITABLE: u64 = 3;
    for space in 0..2 {
        let root = PAGE_TABLES + 0x2000 * space;
        let lower = PAGE_TABLES + 0x4000 + 0x2000 * space;
        let entry = |address: u64, value: u64| {
            memory
                .write_obj(value | PRESENT_WRITABLE, GuestAddress(address))
                .unwrap();
        };
        entry(root, root + 0x1000);
        entry(root + 0x1000, lower);
        entry(lower, lower + 0x1000);
        for page in 0..512 {
            entry(lower + 0x1000 + 8 * page, page << 12);
        }
        if space == 1 {
            entry(lower + 0x1000 + 8 * (PAGE >> 12), OTHER_PAGE);
        }
    }
    let CpuState::X86_64(mut state) = cpu.get_state().unwrap() else {
        unreachable!();
    };
    state.regs.rip = PROGRAM;
    state.regs.rsi = MAILBOXES[id as usize];
    state.regs.rsp = STACKS[id as usize];
    state.regs.rflags = 2;
    state.sregs.cr0 = 0x8000_0031;
    state.sregs.cr3 = PAGE_TABLES;
    state.sregs.cr4 = 0x20;
    state.sregs.efer = 0x500;
    let code = Segment {
        selector: 8,
        limit: u32::MAX,
        type_: 11,
        present: true,
        s: true,
        l: true,
        g: true,
        ..Default::default()
    };
    let data = Segment {
        selector: 16,
        type_: 3,
        db: true,
        l: false,
        ..code.clone()
    };
    state.sregs.cs = code;
    state.sregs.ds = data.clone();
    state.sregs.es = data.clone();
    state.sregs.ss = data;
    cpu.set_state(&CpuState::X86_64(state)).unwrap();
}

/// Checks an x86-64 guest that uses `sync`. The NVMe controller replaces its
/// pages.
fn check_with_drive(sync: X86Sync) {
    /// The blocks of a page. On the drive, a block with the request follows.
    const PAGE_BLOCKS: usize = PAGE_SIZE / nvme::BLOCK;
    let program = || programs::x86(sync);
    let rounds = rounds(&program(), sync == X86Sync::SwitchCr3);
    let mut image = Vec::new();
    for round in &rounds {
        image.extend(&round.page);
        image.extend([0; nvme::BLOCK - 4]);
        image.extend(round.request.to_le_bytes());
    }
    check(program, |run| {
        let memory = memory(&run.program);
        let mut cpus: Vec<_> = (0..run.processors).map(|id| x86_64(id, &memory)).collect();
        let mut drive = nvme::Drive::new(&memory, &image);
        // A transfer drops regions, so there can be none at the end.
        let regions = STACKS.map(|_| AtomicU64::new(0));
        let failures = exchange(
            &mut cpus,
            |cpu| {
                retire(cpu, run.slice);
                let count = cpu.jit_region_count() as u64;
                regions[cpu.id() as usize].fetch_max(count, Ordering::Relaxed);
            },
            &memory,
            run.disturbed,
            &rounds,
            |round| {
                let first = (round.request as usize - 1) * (PAGE_BLOCKS + 1);
                drive.read(first, PAGE_BLOCKS, round.address);
                for mailbox in MAILBOXES {
                    let block = mailbox + 4 - nvme::BLOCK as u64;
                    drive.read(first + PAGE_BLOCKS, 1, block);
                }
            },
        );
        let native = regions.into_iter().map(AtomicU64::into_inner);
        (failures, native.take(cpus.len()).collect())
    });
}

#[test]
fn an_x86_guest_executes_code_from_a_drive_after_cpuid() {
    check_with_drive(X86Sync::Cpuid);
}

#[test]
fn an_x86_guest_executes_code_from_a_drive_after_a_cr3_reload() {
    check_with_drive(X86Sync::ReloadCr3);
}

/// Each new function is in another physical page than the one before it. The
/// page that had the address before still holds an older function.
#[test]
fn an_x86_guest_executes_code_from_a_drive_in_a_new_address_space() {
    check_with_drive(X86Sync::SwitchCr3);
}

#[test]
fn an_aarch64_guest_executes_code_from_a_device() {
    let new = |id: u32, memory: &Arc<GuestMemoryMmap>| {
        let mut cpu = Aarch64Vcpu::new(id, memory.clone());
        let CpuState::Aarch64(mut state) = cpu.get_state().unwrap() else {
            unreachable!();
        };
        state.regs.pc = PROGRAM;
        state.regs.x[19] = MAILBOXES[id as usize];
        cpu.set_state(&CpuState::Aarch64(state)).unwrap();
        cpu
    };
    // Native code of one alone takes no maintenance by others into account.
    let connect = |cpus: &mut [Aarch64Vcpu]| {
        if cpus.len() > 1 {
            let peers = Arc::new(Aarch64ClusterCoherency::new(cpus.len() as u8));
            for (index, cpu) in cpus.iter_mut().enumerate() {
                cpu.join_peers(peers.clone(), index);
            }
        }
    };
    // These processors do not mark the pages of their code for the device. The
    // maintenance of a peer can drop the last function at the end of a run.
    let compiled = Cell::new(std::env::var_os("RAX_NO_JIT").is_some());
    let native = |cpu: &Aarch64Vcpu| {
        compiled.set(compiled.get() || cpu.has_native_code_of(PAGE));
        u64::from(cpu.has_native_code_of(PROGRAM))
    };
    check_directly(programs::aarch64, new, connect, retire, native);
    assert!(compiled.get());
}

#[test]
fn a_riscv_guest_executes_code_from_a_device() {
    let new = |id: u32, memory: &Arc<GuestMemoryMmap>| {
        let mut cpu = RiscVVcpu::new(id, memory.clone());
        let CpuState::RiscV(mut state) = cpu.get_state().unwrap() else {
            unreachable!();
        };
        state.regs.pc = PROGRAM;
        state.regs.x[8] = MAILBOXES[id as usize];
        cpu.set_state(&CpuState::RiscV(state)).unwrap();
        cpu
    };
    let native = VCpu::bounded_native_test_count;
    check_directly(programs::riscv, new, |_| {}, retire, native);
}

fn aarch32(id: u32, memory: &Arc<GuestMemoryMmap>, thumb: bool) -> Aarch32Vcpu {
    let mut cpu = Aarch32Vcpu::new(id, memory.clone());
    let CpuState::Aarch32(mut state) = cpu.get_state().unwrap() else {
        unreachable!();
    };
    state.regs.pc = PROGRAM as u32;
    state.regs.r[4] = MAILBOXES[id as usize] as u32;
    // Supervisor mode with interrupts masked.
    state.regs.cpsr = 0xD3 | u32::from(thumb) << 5;
    cpu.set_state(&CpuState::Aarch32(state)).unwrap();
    cpu
}

#[test]
fn an_arm_guest_executes_code_from_a_device() {
    let new = |id: u32, memory: &Arc<GuestMemoryMmap>| aarch32(id, memory, false);
    check_directly(programs::arm, new, |_| {}, step, Aarch32Vcpu::jit_hits);
}

#[test]
fn a_thumb_guest_executes_code_from_a_device() {
    let new = |id: u32, memory: &Arc<GuestMemoryMmap>| aarch32(id, memory, true);
    check_directly(programs::thumb, new, |_| {}, step, Aarch32Vcpu::jit_hits);
}

#[test]
fn a_hexagon_guest_executes_code_from_a_device() {
    let new = |id: u32, memory: &Arc<GuestMemoryMmap>| {
        let isa = HexagonIsa::V68;
        let mut cpu = HexagonVcpu::new(id, memory.clone(), isa, Endianness::Little);
        let CpuState::Hexagon(mut state) = cpu.get_state().unwrap() else {
            unreachable!();
        };
        state.regs.set_pc(PROGRAM as u32);
        state.regs.r[16] = MAILBOXES[id as usize] as u32;
        cpu.set_state(&CpuState::Hexagon(state)).unwrap();
        cpu
    };
    let native = |cpu: &HexagonVcpu| cpu.jit_stats().region_packets;
    check_directly(programs::hexagon, new, |_| {}, retire, native);
}
