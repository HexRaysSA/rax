//! Random programs of a user under a small kernel, in native code and in the
//! interpreter.
//!
//! The kernel runs from guest memory with its own IDT, TSS and page tables. The
//! system calls of the program take pages away, make them read-only, exchange
//! them, change their protection key, switch to a second address space and store
//! to the code of the program. The accesses of the program then fault, and the
//! kernel repairs the page and returns. Code pages of the program have a second,
//! writable mapping, and the second address space has other code at two of them.
//! The program is 64-bit code or 32-bit code of compatibility mode.
//!
//! Native code runs in two ways. The run loop promotes and runs everything by
//! itself up to the end of the program. Slices end at random instructions, at an
//! address or at an interrupt window, where the complete state has to agree and an
//! interrupt can arrive.
//!
//! `RAX_KERNEL_SEED` and `RAX_KERNEL_COUNT` replace the defaults, and
//! `RAX_KERNEL_FIRST` is the number of the first program.

mod kernel;
mod program;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use rax_contracts::{RetirementRun, RetirementStop, VCpu};
use rax_core::sync::kick::kick_bits;
use vm_memory::{Bytes, GuestAddress, GuestMemory};

#[cfg(target_arch = "aarch64")]
use super::aarch64::{randomize, setting};
use super::batches::repeats_native_code;
use super::census::differential::{Random, differences};
use super::census::machine::{Machine, Mode, set_apx};
use super::host::with_sparing;
#[cfg(target_arch = "x86_64")]
use super::random_operands::{randomize, setting};
#[cfg(target_arch = "x86_64")]
use crate::cpu::ChainLimit;
use crate::cpu::X86_64Vcpu;
use crate::cpu::jit::JitRegion;
use kernel::load_kernel;
use program::{Image, Program, below, pick};

const SEED: u64 = 0x2612_2026;
const PROGRAMS: u64 = 60;
const PAGE: u64 = 0x1000;

// Physical and, for the supervisor, linear addresses of the kernel.
const GDT: u64 = 0x5000;
const IDT: u64 = 0x6000;
const TSS: u64 = 0x7000;
/// Page tables of the first address space. Those of the second one follow at
/// [`SPACE`], so that XOR changes between them.
const TABLES: u64 = 0x1_0000;
const SPACE: u64 = 0x8000;
/// Offset of the table with the pages of the program.
const USER_TABLE: u64 = 0x3000;
const KERNEL_STACK: u64 = 0x2_4000;
const CALL_STACK: u64 = 0x2_3000;
const KERNEL_DATA: u64 = 0x2_5000;
const KERNEL_BUFFER: u64 = 0x2_6000;
const KERNEL_CODE: u64 = 0x10_0000;

// Words of the kernel data.
const TABLE_WORD: u64 = KERNEL_DATA + 24;
const HASH_WORD: u64 = KERNEL_DATA + 32;
const FAULTS_WORD: u64 = KERNEL_DATA + 40;
const OTHERS_WORD: u64 = KERNEL_DATA + 48;
const RESUME_WORD: u64 = KERNEL_DATA + 56;
const INTERRUPTS_WORD: u64 = KERNEL_DATA + 64;
/// Selector of the code segment of the program.
const USER_CODE_WORD: u64 = KERNEL_DATA + 88;
/// Descriptor of INVPCID.
const DESCRIPTOR_WORDS: u64 = KERNEL_DATA + 96;

// Linear addresses of the program.
const DATA: u64 = 0x40_0000;
const DATA_PAGES: u64 = 8;
const STACK: u64 = DATA + DATA_PAGES * PAGE;
/// Pages that the kernel changes and repairs: the data and two of the stack.
const CHANGING_PAGES: u64 = DATA_PAGES + 2;
/// Page with the counters of 32-bit programs, which the kernel does not change.
const COUNTERS: u64 = DATA + COUNTER_PAGE * PAGE;
const COUNTER_PAGE: u64 = 12;
const CODE: u64 = DATA + 16 * PAGE;
const CODE_PAGES: u64 = 4;
/// Code pages that are the same in both address spaces.
const SHARED_CODE_PAGES: u64 = 2;
/// Writable mapping of the code of the first address space, and behind it of
/// the second one.
const ALIAS: u64 = DATA + 24 * PAGE;

// Physical addresses of the program.
const CODE_FRAMES: u64 = 0x20_0000;
const DATA_FRAMES: u64 = 0x21_0000;

const CR0_WP: u64 = 1 << 16;
const CR4_SMAP: u64 = 1 << 21;
const CR4_PKE: u64 = 1 << 22;
const CR4_PGE: u64 = 1 << 7;
/// Bits of a page table entry. Two CPUs may mark a page as accessed at different
/// times.
const ACCESSED: u64 = 1 << 5;
const DIRTY: u64 = 1 << 6;
const INTERRUPT: u8 = 0x40;
/// Vector of the system calls of a 32-bit program.
const SYSTEM_CALL: u8 = 0x80;
/// Number of the system call that ends the program.
const EXIT: u8 = 15;

/// Machine with the kernel and the program, at the first instruction of the
/// program.
fn boot(program: &Program, image: &Image) -> Machine {
    const RIGHTS: u64 = 7;
    // A program can return to an address that it has overwritten. Random bytes
    // must not run, because only `image.undefined` tells which instructions leave
    // flags undefined.
    const EXECUTE_DISABLE: u64 = 1 << 63;
    let environment = program.environment;
    let mut machine = Machine::new(Mode::Long);
    // This also fills the memory where the code of the program follows.
    randomize(&mut machine, environment.state);
    let entries = load_kernel(&machine);
    let write = |value: u64, address: u64| {
        let address = GuestAddress(address);
        machine.memory.write_obj(value, address).unwrap();
    };

    // The supervisor has the first 2 MiB. A translation of a global page can
    // outlive the change to the other address space, so that only one of the CPUs
    // reads the entry there. It is accessed and dirty from the start.
    let global = if environment.global_kernel {
        0x100 | ACCESSED | DIRTY
    } else {
        0
    };
    for (space, base) in [TABLES, TABLES + SPACE].into_iter().enumerate() {
        let space = space as u64;
        write((base + 0x1000) | RIGHTS, base);
        write((base + 0x2000) | RIGHTS, base + 0x1000);
        write(0x83 | global, base + 0x2000);
        write((base + USER_TABLE) | RIGHTS, base + 0x2000 + 2 * 8);
        let map = |page: u64, frame: u64| {
            let is_code = (16..16 + CODE_PAGES).contains(&page);
            let rights = RIGHTS | if is_code { 0 } else { EXECUTE_DISABLE };
            write(frame | rights, base + USER_TABLE + page * 8);
        };
        for page in 0..CHANGING_PAGES {
            // The data has another order in the second address space.
            let frame = if page < DATA_PAGES {
                page ^ (space * 3)
            } else {
                page
            };
            map(page, DATA_FRAMES + frame * PAGE);
        }
        if !environment.is_64_bit {
            map(COUNTER_PAGE, DATA_FRAMES + COUNTER_PAGE * PAGE);
        }
        for page in 0..CODE_PAGES {
            let is_own = space != 0 && page >= SHARED_CODE_PAGES;
            let frame = CODE_FRAMES + (page + if is_own { CODE_PAGES } else { 0 }) * PAGE;
            map(16 + page, frame);
            map(24 + page, CODE_FRAMES + page * PAGE);
            map(28 + page, CODE_FRAMES + (page + CODE_PAGES) * PAGE);
        }
    }

    let mut random = Random(environment.state | 1);
    let data: Vec<u8> = (0..CHANGING_PAGES * PAGE)
        .map(|_| random.next() as u8)
        .collect();
    let memory = &machine.memory;
    memory
        .write_slice(&data, GuestAddress(DATA_FRAMES))
        .unwrap();
    for (offset, code) in &image.parts {
        for copy in [0, CODE_PAGES * PAGE] {
            let address = GuestAddress(CODE_FRAMES + copy + offset);
            memory.write_slice(code, address).unwrap();
        }
    }
    for address in &image.patched {
        // Other values in the second address space.
        let address = CODE_FRAMES + CODE_PAGES * PAGE + (address - CODE);
        write(0x7777_0001, address);
        // The code behind the immediate is in the first four bytes behind it.
        let source = GuestAddress(address - CODE_PAGES * PAGE + 4);
        let tail: u32 = memory.read_obj(source).unwrap();
        memory.write_obj(tail, GuestAddress(address + 4)).unwrap();
    }

    // The descriptors from 10h on: code and data of the kernel, 32-bit code of a
    // user, its data and its 64-bit code, and the TSS.
    let descriptors = [
        0x00AF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
        0x00CF_FB00_0000_FFFF,
        0x00CF_F300_0000_FFFF,
        0x00AF_FB00_0000_FFFF,
        0x0000_8B00_0000_0067 | TSS << 16,
        0,
    ];
    for (index, descriptor) in descriptors.into_iter().enumerate() {
        write(descriptor, GDT + 0x10 + 8 * index as u64);
    }
    write(KERNEL_STACK, TSS + 4);
    // The I/O map is behind the limit of the TSS, so that a program that jumps
    // into the middle of an instruction has no access to a port.
    write(0x68 << 48, TSS + 0x60);
    for vector in 0..=SYSTEM_CALL {
        let (handler, rights) = match vector {
            14 => (entries.page_fault, 0x8E00),
            8 | 10..=13 | 17 | 21 => (entries.error_code, 0x8E00),
            INTERRUPT => (entries.interrupt, 0x8E00),
            SYSTEM_CALL => (entries.software_interrupt, 0xEE00),
            _ => (entries.no_error_code, 0x8E00),
        };
        let gate = handler & 0xFFFF | 0x10 << 16 | rights << 32 | (handler >> 16 & 0xFFFF) << 48;
        write(gate, IDT + 16 * u64::from(vector));
        write(handler >> 32, IDT + 16 * u64::from(vector) + 8);
    }
    write(CALL_STACK, KERNEL_DATA + 8);
    write(TABLES + USER_TABLE, TABLE_WORD);
    write(image.resume, RESUME_WORD);
    let user_code = if environment.is_64_bit { 0x33 } else { 0x23 };
    write(user_code, USER_CODE_WORD);

    let cpu = &mut machine.cpu;
    let sregs = &mut cpu.sregs;
    (sregs.gdt.base, sregs.gdt.limit) = (GDT, 0x47);
    (sregs.idt.base, sregs.idt.limit) = (IDT, 0xFFF);
    sregs.tr.selector = 0x40;
    (sregs.tr.base, sregs.tr.limit) = (TSS, 0x67);
    (sregs.tr.unusable, sregs.tr.s) = (false, false);
    sregs.cr3 = TABLES;
    for (is_set, bit) in [
        (environment.smap, CR4_SMAP),
        (environment.protection_keys, CR4_PKE),
        (environment.global_kernel, CR4_PGE),
    ] {
        sregs.cr4 |= if is_set { bit } else { 0 };
    }
    if environment.write_protect {
        sregs.cr0 |= CR0_WP;
    }
    sregs.star = 0x0023_0010 << 32;
    sregs.lstar = entries.system_call;
    sregs.fmask = crate::flags::bits::IF | crate::flags::bits::DF | crate::flags::bits::AC;
    sregs.fs.base = DATA + 0x100;
    sregs.gs.base = DATA + 0x5100;
    cpu.kernel_gs_base = KERNEL_DATA;
    set_apx(cpu, environment.apx);
    (cpu.regs.rcx, cpu.regs.r11) = (image.start, 0x202);
    cpu.mmu.flush_tlb();
    let has_returned = crate::execute::system::return_from_system_call(cpu, environment.is_64_bit);
    assert!(has_returned);
    machine
}

/// Differences in the state and the memory without the bits `ignored` of the page
/// tables.
fn compare(
    native: &Machine,
    direct: &Machine,
    image: &Image,
    whole: bool,
    ignored: u64,
) -> Vec<String> {
    // The memory that the kernel and the program use.
    const USED: [(u64, u64); 4] = [
        (GDT, TABLES),
        (TABLES, TABLES + 2 * SPACE),
        (TABLES + 2 * SPACE, KERNEL_BUFFER + PAGE),
        (CODE_FRAMES, DATA_FRAMES + (COUNTER_PAGE + 1) * PAGE),
    ];
    let undefined = if image.undefined.contains(&direct.cpu.regs.rip) {
        0x8D5
    } else {
        0
    };
    let mut found = differences(native, direct, undefined, &[]);
    let counts = [native, direct].map(|machine| machine.cpu.insn_count);
    if counts[0] != counts[1] {
        found.push(format!(
            "retired: native={} interpreter={}",
            counts[0], counts[1]
        ));
    }
    let levels = [native, direct].map(|machine| machine.cpu.sregs.cs.selector);
    if levels[0] != levels[1] {
        found.push(format!(
            "CS: native={:#x} interpreter={:#x}",
            levels[0], levels[1]
        ));
    }
    let len = native.memory.last_addr().0 as usize + 1;
    let slices =
        [native, direct].map(|machine| machine.memory.get_slice(GuestAddress(0), len).unwrap());
    // SAFETY: the mappings hold `len` bytes and live as long as the machines, no
    // CPU runs here, and the start of the memory is aligned.
    let [native, direct] = slices.each_ref().map(|slice| unsafe {
        std::slice::from_raw_parts(slice.ptr_guard().as_ptr().cast::<u64>(), len / 8)
    });
    let tables = TABLES as usize / 8..(TABLES + 2 * SPACE) as usize / 8;
    let is_different = |&index: &usize| {
        let mut difference = native[index] ^ direct[index];
        if tables.contains(&index) {
            difference &= !ignored;
        }
        difference != 0
    };
    let words = |(start, end): (u64, u64)| start as usize / 8..end as usize / 8;
    let ranges = if whole {
        vec![0..len / 8]
    } else {
        USED.map(words).to_vec()
    };
    let ranges = ranges
        .into_iter()
        .filter(|range| native[range.clone()] != direct[range.clone()]);
    for index in ranges.flatten().filter(is_different).take(4) {
        found.push(format!(
            "memory at {:#x}: native={:x} interpreter={:x}",
            index * 8,
            native[index],
            direct[index]
        ));
    }
    found
}

/// Run up to the HLT of the kernel in the interpreter. Returns false if the
/// program changes its counter or its way back, so that it does not end.
fn interpret(machine: &mut Machine) -> Result<bool, Vec<String>> {
    const LIMIT: u64 = 4_000_000;
    machine.cpu.jit_disabled_by_embedder = true;
    while !machine.cpu.halted {
        if machine.cpu.insn_count > LIMIT {
            return Ok(false);
        }
        if let Err(error) = ended(machine.cpu.run_retirement_budget_inner(100_000)) {
            return Err(vec![format!("the interpreter ends with {error}")]);
        }
    }
    Ok(true)
}

/// Let the run loop of the CPU execute the program, while another thread sends
/// requests.
///
/// Returns the number of instructions that the interpreter did not execute.
fn run_freely(program: &Program, image: &Image, direct: &Machine) -> Result<u64, Vec<String>> {
    let mut native = boot(program, image);
    let is_done = AtomicBool::new(false);
    let kick = Arc::clone(&native.cpu.kick);
    let has_requests = program.environment.state >> 50 & 1 != 0;
    let mut random = Random(program.environment.state | 1);
    let result = std::thread::scope(|scope| {
        if has_requests {
            scope.spawn(|| {
                while !is_done.load(Relaxed) {
                    // A store to code clears the counts of the branch targets.
                    // Frequent ones would leave everything to the interpreter.
                    let bits = if below(&mut random, 32) == 0 {
                        [kick_bits::SMC, kick_bits::TLB | kick_bits::SMC]
                    } else {
                        [kick_bits::TLB, kick_bits::IRQ]
                    };
                    kick.raise(pick(&mut random, &bits));
                    std::thread::sleep(std::time::Duration::from_micros(150));
                }
            });
        }
        let mut result = Ok(());
        while !native.cpu.halted && result.is_ok() {
            result = native.cpu.run().map(|_| ());
            if native.cpu.insn_count > direct.cpu.insn_count + 1_000_000 {
                break;
            }
        }
        is_done.store(true, Relaxed);
        result
    });
    let mut found = compare(&native, direct, image, true, ACCESSED);
    if let Err(error) = result {
        found.push(format!("the run loop ends with {error:?}"));
    }
    if found.is_empty() {
        // An attempt that ends with an exception does not retire.
        Ok(native.cpu.insn_count.saturating_sub(native.cpu.interpreted))
    } else {
        Err(found)
    }
}

/// Execute some instructions as the run loop does it, or as many single steps up
/// to the address `until`. A region is compiled as soon as its start is reached.
/// Returns the address if the slice had to stop there.
fn run_slice(
    cpu: &mut X86_64Vcpu,
    random: &mut Random,
    until: Option<u64>,
) -> Result<Option<u64>, String> {
    if cpu.interrupt_inhibit {
        // The instruction behind POP SS or STI can fault, too.
        return ended(cpu.run_retirement_budget_inner(1)).map(|()| None);
    }
    cpu.drain_smc();
    let budget = pick(random, &[1, 1, 2, 5, 30, 300, 3000]);
    let before = cpu.insn_count;
    match below(random, 8) {
        0 | 1 => {
            let run = cpu.run_retirement_budget_inner(budget);
            return ended(run).map(|()| None);
        }
        2 => {
            let result = cpu.step_insns(budget, until, &mut 0);
            let retired = cpu.insn_count - before;
            assert!(retired <= budget, "{retired} instead of {budget}");
            return match result {
                Ok(_) => Ok(until),
                Err(error) => Err(format!("{error:?}")),
            };
        }
        _ => {}
    }
    let key = cpu.jit_cache_key(cpu.regs.rip);
    if !cpu.jit_cache.contains_key(&key) && below(random, 3) == 0 {
        let region = cpu
            .jit_unwritten_translation(key, true)
            .or_else(|| cpu.jit_match_translation(key, true))
            .or_else(|| cpu.jit_compile_hot_translation(key, true));
        #[cfg(target_arch = "x86_64")]
        if let Some(region) = &region {
            cpu.jit_insert_continuations(region, key.1);
        }
        cpu.jit_cache.insert(key, region);
    }
    let region = cpu.jit_cache.get(&key).cloned().flatten();
    let region = region.filter(|region| cpu.jit_source_pages_accessible(region));
    let may_continue = region.is_some_and(|region| run_region(cpu, &region, budget, random));
    // A run that the interpreter repeats can end between two elements of a string
    // instruction. The number of instructions does not tell that.
    if !may_continue || repeats_native_code() && !cpu.halted {
        ended(cpu.run_retirement_budget_inner(1))?;
    }
    Ok(None)
}

/// Wait in the run loop for the first instruction in front of which the CPU can
/// take an interrupt. The system calls and the handlers run with IF clear.
fn run_to_window(cpu: &mut X86_64Vcpu) -> Result<(), String> {
    cpu.request_interrupt_window(true);
    let mut result = Ok(());
    while result.is_ok() && cpu.irq_window_requested && !cpu.halted {
        result = cpu.run().map(|_| ());
    }
    cpu.request_interrupt_window(false);
    result.map_err(|error| format!("{error:?}"))
}

/// Enter `region`, which starts at RIP. Returns whether native code can go on.
#[cfg(target_arch = "x86_64")]
fn run_region(
    cpu: &mut X86_64Vcpu,
    region: &Arc<JitRegion>,
    budget: u64,
    random: &mut Random,
) -> bool {
    let (rip, tag, before) = (cpu.regs.rip, cpu.jit_mode_tag(), cpu.insn_count);
    let mut batch = 0;
    let chain = if region.fast_chainable {
        let hops = pick(random, &[1, 2, 128]);
        let limit = ChainLimit::Poll(budget);
        cpu.jit_run_fast_chain(region, rip, tag, &mut batch, hops, limit)
    } else {
        None
    };
    let may_continue = match chain {
        Some((deopted, _)) => !deopted,
        None => {
            let iterations = 1 + below(random, 5) as u64;
            cpu.jit_run_region_with_budget(region, iterations);
            cpu.insn_count != before || cpu.regs.rip != rip
        }
    };
    // The helper of a CALL can yield to the VMM.
    cpu.jit_callout_exit = None;
    may_continue
}

/// Enter `region`, which starts at RIP. Returns whether native code can go on.
/// The interpreter has to report a fault that native code could not deliver.
#[cfg(target_arch = "aarch64")]
fn run_region(
    cpu: &mut X86_64Vcpu,
    region: &Arc<JitRegion>,
    budget: u64,
    _random: &mut Random,
) -> bool {
    let (rip, before) = (cpu.regs.rip, cpu.insn_count);
    cpu.jit_run_cached_region(region, budget);
    let retired = cpu.insn_count - before;
    assert!(
        retired <= budget,
        "{retired} instructions instead of {budget}"
    );
    (cpu.insn_count != before || cpu.regs.rip != rip) && !cpu.jit_has_fault()
}

/// The kernel handles every exception.
fn ended(run: rax_core::error::Result<RetirementRun>) -> Result<(), String> {
    match run {
        Ok(RetirementRun {
            stop: RetirementStop::Fault(error),
            ..
        })
        | Err(error) => Err(format!("{error:?}")),
        Ok(_) => Ok(()),
    }
}

/// Bring the interpreter to the instruction in front of which native code is.
/// `stops` tells whether native code had to stop at a place between the two.
fn follow(
    direct: &mut Machine,
    native: &Machine,
    stops: impl Fn(&X86_64Vcpu) -> bool,
) -> Result<(), String> {
    let mut attempts = 0;
    let mut is_first = true;
    while direct.cpu.insn_count < native.cpu.insn_count
        || direct.cpu.regs.rip != native.cpu.regs.rip && attempts < 4
    {
        if direct.cpu.insn_count >= native.cpu.insn_count {
            // Only the delivery of an exception does not retire.
            attempts += 1;
        } else if !is_first && stops(&direct.cpu) {
            return Err(format!(
                "native code has passed {:#x} at instruction {}",
                direct.cpu.regs.rip, direct.cpu.insn_count
            ));
        }
        is_first = false;
        ended(direct.cpu.run_retirement_budget_inner(1))?;
    }
    Ok(())
}

/// The first bytes of the code at `address`. A program can also run in its data.
fn bytes_at(machine: &mut Machine, address: u64) -> String {
    let mut bytes = [0; 32];
    let cpu = &mut machine.cpu;
    let mut sregs = cpu.sregs.clone();
    // CR4.SMAP
    sregs.cr4 &= !(1 << 21);
    match cpu.mmu.read_supervisor(address, &mut bytes, &sregs) {
        Ok(()) => bytes.iter().map(|byte| format!("{byte:02x}")).collect(),
        Err(error) => format!("{error:?}"),
    }
}

/// Run slices of native code, each of which the interpreter follows.
fn run_slices(program: &Program, image: &Image) -> Result<(), Vec<String>> {
    const SLICES: usize = 4000;
    let mut native = boot(program, image);
    let mut direct = boot(program, image);
    direct.cpu.jit_disabled_by_embedder = true;
    let mut random = Random(program.environment.state.rotate_left(17) | 1);
    // Where the last slices have started. Many are in a loop.
    let mut starts = [CODE; 16];
    for number in 0..SLICES {
        if native.cpu.halted {
            break;
        }
        match below(&mut random, 60) {
            0 => native.cpu.mmu.flush_tlb(),
            1 => native.cpu.kick.raise(kick_bits::TLB | kick_bits::SMC),
            _ => {}
        }
        let (rip, before) = (native.cpu.regs.rip, native.cpu.insn_count);
        starts[number % starts.len()] = rip;
        let waits = !native.cpu.can_inject_interrupt() && below(&mut random, 8) == 0;
        let mut result = if waits {
            run_to_window(&mut native.cpu)
                .and_then(|()| follow(&mut direct, &native, |cpu| cpu.can_inject_interrupt()))
        } else {
            let until = (below(&mut random, 4) != 0).then(|| pick(&mut random, &starts));
            run_slice(&mut native.cpu, &mut random, until)
                .and_then(|until| follow(&mut direct, &native, |cpu| until == Some(cpu.regs.rip)))
        };
        let mut found = compare(&native, &direct, image, false, ACCESSED);
        if result.is_ok()
            && !found.is_empty()
            && compare(&native, &direct, image, false, ACCESSED | DIRTY).is_empty()
        {
            // Native code has marked the page of a store as dirty that it leaves
            // to the interpreter.
            result = ended(native.cpu.run_retirement_budget_inner(1));
            result = result.and_then(|()| follow(&mut direct, &native, |_| false));
            found = compare(&native, &direct, image, false, ACCESSED);
        }
        if let Err(error) = result {
            found.push(format!("the slice ends with {error}"));
        }
        if !found.is_empty() {
            found.push(format!(
                "slice of {} from {rip:#x} ({}) to {:#x}, up to {} instructions",
                native.cpu.insn_count - before,
                bytes_at(&mut direct, rip),
                native.cpu.regs.rip,
                native.cpu.insn_count
            ));
            return Err(found);
        }
        let at = direct.cpu.regs.rip;
        if (waits || below(&mut random, 12) == 0)
            && !image.undefined.contains(&at)
            && !direct.cpu.halted
            && native.cpu.can_inject_interrupt()
        {
            for machine in [&mut native, &mut direct] {
                machine.cpu.materialize_flags();
                assert!(machine.cpu.inject_interrupt(INTERRUPT).unwrap());
            }
        }
    }
    Ok(())
}

#[derive(Default)]
struct Outcome {
    endless: u64,
    native: u64,
    retired: u64,
    faults: u64,
    others: u64,
    /// Regions that keep registers in the state.
    spared: u64,
}

fn check(program: &Program) -> Result<Outcome, Vec<String>> {
    let spares = program.environment.state >> 51 & 1 != 0;
    let (outcome, spared) = with_sparing(spares, || check_regions(program));
    outcome.map(|outcome| Outcome { spared, ..outcome })
}

fn check_regions(program: &Program) -> Result<Outcome, Vec<String>> {
    let image = program.assemble();
    let mut direct = boot(program, &image);
    let ends = interpret(&mut direct)?;
    run_slices(program, &image).map_err(|mut found| {
        found.push("in slices".into());
        found
    })?;
    if !ends {
        return Ok(Outcome {
            endless: 1,
            ..Outcome::default()
        });
    }
    let native = run_freely(program, &image, &direct)?;
    let word = |address| direct.memory.read_obj(GuestAddress(address)).unwrap();
    Ok(Outcome {
        endless: 0,
        native,
        retired: direct.cpu.insn_count,
        faults: word(FAULTS_WORD),
        others: word(OTHERS_WORD),
        spared: 0,
    })
}

/// Remove instructions as long as the machines still disagree.
fn minimize(program: &Program) -> (Program, Vec<String>) {
    let mut program = program.clone();
    let fails = |program: &Program| (0..3).find_map(|_| check(program).err());
    let mut message = fails(&program).unwrap_or_else(|| vec!["does not fail again".into()]);
    for _ in 0..2 {
        for part in 0..=program.functions.len() {
            let mut index = 0;
            loop {
                let mut shorter = program.clone();
                let items = match part {
                    0 => &mut shorter.main,
                    _ => &mut shorter.functions[part - 1],
                };
                if index >= items.len() {
                    break;
                }
                items.remove(index);
                if let Some(found) = fails(&shorter) {
                    (program, message) = (shorter, found);
                } else {
                    index += 1;
                }
            }
        }
    }
    (program, message)
}

fn run_programs(is_64_bit: bool) {
    let seed = setting("RAX_KERNEL_SEED", SEED);
    let count = setting("RAX_KERNEL_COUNT", PROGRAMS);
    let first = setting("RAX_KERNEL_FIRST", 0);
    let mut total = Outcome::default();
    let mut failures = Vec::new();
    for index in first..first + count {
        // Adjacent states of the generator would give programs that share items.
        let mut random = Random(Random(seed ^ index.rotate_left(32)).next() | 1);
        let program = Program::new(&mut random, is_64_bit);
        match check(&program) {
            Ok(outcome) => {
                total.endless += outcome.endless;
                total.native += outcome.native;
                total.retired += outcome.retired;
                total.faults += outcome.faults;
                total.others += outcome.others;
                total.spared += outcome.spared;
            }
            Err(found) => {
                let (shorter, message) = minimize(&program);
                let image = shorter.assemble();
                let listing: Vec<String> = image
                    .parts
                    .iter()
                    .map(|(offset, code)| {
                        let bytes: String = code.iter().map(|byte| format!("{byte:02x}")).collect();
                        format!("{:#x}: {bytes}", CODE + offset)
                    })
                    .collect();
                failures.push(format!(
                    "program={index} {found:#?}\nshortest: main {:?}\nfunctions {:?}\n\
                     passes={} {:?}\n{listing:#?}\n{message:#?}",
                    shorter.main, shorter.functions, shorter.passes, shorter.environment
                ));
                if failures.len() >= 3 {
                    break;
                }
            }
        }
    }
    let Outcome {
        endless,
        native,
        retired,
        faults,
        others,
        spared,
    } = total;
    let bits = if is_64_bit { 64 } else { 32 };
    println!(
        "[random-kernel] bits={bits} seed={seed} programs={count} endless={endless} \
         retired={retired} native={native} faults={faults} others={others} \
         spared={spared}"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    if count < 20 {
        // Some programs, not a sample of them.
        return;
    }
    assert!(
        endless <= count.div_ceil(20),
        "too many programs without an end: {endless}"
    );
    assert!(
        native > retired / 4 || repeats_native_code(),
        "too little native code: {native} of {retired}"
    );
    assert!(faults > count, "too few page faults: {faults}");
    assert!(
        spared > count / 4 || !is_64_bit || cfg!(target_arch = "aarch64"),
        "only {spared} regions keep registers in the state"
    );
}

#[test]
fn programs_under_a_kernel_match_the_interpreter() {
    run_programs(true);
}

#[test]
fn programs_in_compatibility_mode_under_a_kernel_match_the_interpreter() {
    run_programs(false);
}
