//! Random programs of several code segments outside of 64-bit mode, in native code
//! and in the interpreter.
//!
//! The segments hold 16-bit code and 32-bit code at both privilege levels, code of
//! virtual-8086 mode and real-mode code, and have other bases and limits. A main
//! loop and the segments enter each other with far CALL and JMP, call gates,
//! software interrupts, IRET and SYSENTER, and return with RETF and IRET, some of
//! them in an interrupt shadow. They load segment registers, change flags of the
//! system and descriptors, transfer data through ports and store to their code. An
//! exception starts the next pass of the main loop.
//!
//! Native code runs in four ways, and the interpreter follows it: in slices of
//! regions, chains, budgets and batches up to an address, with interrupts between
//! them; up to every interrupt window; and in the run loop up to the end. The
//! registers, the hidden parts of the segment registers, the number of
//! instructions and the memory have to agree.
//!
//! `RAX_SEGMENT_SEED` and `RAX_SEGMENT_COUNT` replace the defaults, and
//! `RAX_SEGMENT_FIRST` is the number of the first program.

mod program;

use std::collections::VecDeque;
use std::sync::Arc;

use rax_contracts::{RetirementRun, RetirementStop, VCpu, VcpuExit};
use rax_core::sync::kick::kick_bits;
use rax_model_x86_64::system::x86_real_mode_segment;
use rax_state::snapshot::SystemRegisters;
use vm_memory::{Bytes, GuestAddress, GuestMemory};

use super::batches::repeats_native_code;
use super::census::differential::{Random, differences};
use super::census::machine::{Machine, Mode, set_apx};
use super::host::{run_alone, run_regions};
use super::random_operands::{randomize, setting};
use super::random_programs::{below, pick};
use crate::cpu::X86_64Vcpu;
use program::{Generator, Image, Program};

const SEED: u64 = 0x5E67_2026;
const PROGRAMS: u64 = 24;
/// Instructions after which a program has no end.
const LIMIT: u64 = 2_000_000;
const STATUS_FLAGS: u64 = 0x8D5;

// Offsets of the handlers.
const RESTART: u64 = program::HANDLERS;
const LEAVE_USER: u64 = program::HANDLERS + 0x80;
const LEAVE_VIRTUAL: u64 = program::HANDLERS + 0x90;
const INTERRUPT: u64 = program::HANDLERS + 0xA0;
const FAST_CALL: u64 = program::HANDLERS + 0xC0;
const REAL_RESTART: u64 = program::HANDLERS + 0x100;
const REAL_INTERRUPT: u64 = program::HANDLERS + 0x180;

/// `opcode` with a 32-bit operand at an address below 64 KiB, in code of the
/// given size.
fn absolute(wide: bool, prefixes: &[u8], opcode: &[u8], address: u64) -> Vec<u8> {
    let mut code = prefixes.to_vec();
    if !wide {
        code.push(0x66);
    }
    code.extend(opcode);
    let last = code.last_mut().expect("the opcode has a ModR/M byte");
    *last |= if wide { 5 } else { 6 };
    code.extend(&address.to_le_bytes()[..if wide { 4 } else { 2 }]);
    code
}

/// Reset the stack, the data segments, the flags and the floating-point state, and
/// go on at the end of the main loop.
fn restart_code(program: &Program, image: &Image) -> Vec<u8> {
    let wide = !program.is_real;
    let data = if wide { program::FLAT_DATA } else { 0 };
    let size: &[u8] = if wide { &[] } else { &[0x66] };
    let ss: &[u8] = &[0x36];
    // MOV EAX, selector; MOV SS, AX; MOV ESP, stack
    let mut code = [size, &[0xB8], &u32::from(data).to_le_bytes(), &[0x8E, 0xD0]].concat();
    code.extend([size, &[0xBC], &(program::STACK as u32).to_le_bytes()].concat());
    for register in [3u8, 0, 4, 5] {
        code.extend([0x8E, 0xC0 | register << 3]);
    }
    if wide {
        // MOV [ESP0], ESP
        code.extend(absolute(wide, ss, &[0x89, 4 << 3], program::TSS + 4));
    }
    code.extend([0xDB, 0xE3]); // FNINIT
    let mut load = absolute(true, ss, &[0x0F, 0xAE, 2 << 3], program::MXCSR);
    if !wide {
        load = [&[0x36, 0x0F, 0xAE, 2 << 3 | 6][..], &load[4..6]].concat();
    }
    code.extend(load);
    code.extend(absolute(wide, ss, &[0xFF, 0], program::FAULTS)); // INC
    code.extend([size, &[0x68], &program.flags.to_le_bytes(), size, &[0x9D]].concat());
    let (selector, offset) = image.next;
    code.extend([size, &[0xEA], &(offset as u32).to_le_bytes()].concat());
    code.extend(selector.to_le_bytes());
    code
}

fn write(machine: &Machine, address: u64, bytes: &[u8]) {
    let memory = &machine.memory;
    memory.write_slice(bytes, GuestAddress(address)).unwrap();
}

/// Handlers of a program in protected mode, and what its real-mode code needs.
fn load_protected_handlers(machine: &Machine, program: &Program, image: &Image) {
    write(machine, RESTART, &restart_code(program, image));
    // ADD ESP, size of the frame; RETF
    write(machine, LEAVE_USER, &[0x83, 0xC4, 20, 0xCB]);
    write(machine, LEAVE_VIRTUAL, &[0x83, 0xC4, 36, 0xCB]);
    // INC DWORD SS:[count]; IRETD
    let mut code = absolute(true, &[0x36], &[0xFF, 0], program::INTERRUPTS);
    code.push(0xCF);
    write(machine, INTERRUPT, &code);
    // MOV ESP, ECX; STI; RETF
    write(machine, FAST_CALL, &[0x89, 0xCC, 0xFB, 0xCB]);
    // CLI; LIDT CS:[]; MOV EAX, CR0; OR AL, 1; MOV CR0, EAX; JMP FAR to the restart
    let mut code = vec![0xFA, 0x2E, 0x0F, 0x01, 3 << 3 | 6];
    code.extend((program::PROTECTED_IDTR as u16).to_le_bytes());
    code.extend([0x0F, 0x20, 0xC0, 0x0C, 1, 0x0F, 0x22, 0xC0, 0x66, 0xEA]);
    code.extend((RESTART as u32).to_le_bytes());
    code.extend(program::FLAT_CODE.to_le_bytes());
    write(machine, REAL_RESTART, &code);

    let flat = u64::from(program::FLAT_CODE);
    let gate = |vector: u8, offset: u64, dpl: u64| {
        let gate = program::gate(flat, offset, 0xE, dpl, 0);
        let address = program::IDT + 8 * u64::from(vector);
        write(machine, address, &gate.to_le_bytes());
    };
    for vector in 0..32 {
        gate(vector, RESTART, if matches!(vector, 3 | 4) { 3 } else { 0 });
    }
    gate(program::LEAVE_USER, LEAVE_USER, 3);
    gate(program::LEAVE_VIRTUAL, LEAVE_VIRTUAL, 3);
    gate(program::INTERRUPT, INTERRUPT, 0);

    // ESP0, SS0 and the I/O permission bitmap behind the limit.
    let stack = (program::STACK as u32).to_le_bytes();
    write(machine, program::TSS + 4, &stack);
    write(machine, program::TSS + 8, &program::FLAT_DATA.to_le_bytes());
    write(machine, program::TSS + 0x66, &0x68u16.to_le_bytes());
    let tables = [
        (program::PROTECTED_IDTR, IDT_LIMIT, program::IDT),
        (program::REAL_IDTR, 0x3FF, program::VECTORS),
    ];
    for (address, limit, base) in tables {
        write(machine, address, &limit.to_le_bytes());
        write(machine, address + 2, &(base as u32).to_le_bytes());
    }
}

const IDT_LIMIT: u16 = 8 * (program::INTERRUPT as u16 + 1) - 1;

/// Machine in front of the first pass.
fn boot(program: &Program, image: &Image) -> Machine {
    let mode = if program.is_real {
        Mode::Real16
    } else {
        Mode::Protected32
    };
    let mut machine = Machine::new(mode);
    randomize(&mut machine, program.state);
    let mut random = Random(program.state | 1);
    // Data of 16-bit code in protected mode.
    let data: Vec<u8> = (0..0x1000).map(|_| random.next() as u8).collect();
    write(&machine, program::DATA, &data);

    // Handlers of real mode.
    let mut code = absolute(false, &[0x36], &[0xFF, 0], program::INTERRUPTS);
    code.push(0xCF);
    write(&machine, REAL_INTERRUPT, &code);
    for vector in 0..=0xFFu64 {
        let handler = if vector == u64::from(program::INTERRUPT) {
            REAL_INTERRUPT
        } else {
            REAL_RESTART
        };
        let pointer = (handler as u32).to_le_bytes();
        write(&machine, program::VECTORS + 4 * vector, &pointer);
    }
    for &(vector, selector, offset) in &image.vectors {
        let pointer = (u32::from(selector) << 16 | offset as u32).to_le_bytes();
        write(&machine, program::VECTORS + 4 * u64::from(vector), &pointer);
    }
    write(&machine, program::MXCSR, &0x1F80u32.to_le_bytes());
    write(&machine, program::COUNTER, &program.passes.to_le_bytes());
    if program.is_real {
        write(&machine, REAL_RESTART, &restart_code(program, image));
    } else {
        load_protected_handlers(&machine, program, image);
    }
    for (address, descriptor) in &image.descriptors {
        write(&machine, *address, &descriptor.to_le_bytes());
    }
    for (address, bytes) in &image.parts {
        write(&machine, *address, bytes);
    }

    let cpu = &mut machine.cpu;
    set_apx(cpu, false);
    #[cfg(target_arch = "x86_64")]
    cpu.set_jit_chained_calls(program.state >> 41 & 3 != 0);
    let sregs = &mut cpu.sregs;
    if program.state >> 43 & 3 == 0 {
        // Code at CPL 3 can now set EFLAGS.AC and check its alignment.
        const AM: u64 = 1 << 18;
        sregs.cr0 |= AM;
    }
    if program.is_real {
        sregs.cs = x86_real_mode_segment(0, true);
        (sregs.idt.base, sregs.idt.limit) = (program::VECTORS, 0x3FF);
        cpu.regs.rip = REAL_RESTART;
    } else {
        (sregs.gdt.base, sregs.gdt.limit) = (program::GDT, program::GDT_LIMIT);
        (sregs.idt.base, sregs.idt.limit) = (program::IDT, IDT_LIMIT);
        sregs.tr.selector = program::TASK;
        (sregs.tr.base, sregs.tr.limit) = (program::TSS, 0x67);
        (sregs.tr.unusable, sregs.tr.s) = (false, false);
        // The descriptor behind this one is that of the stack.
        sregs.sysenter_cs = program::FLAT_CODE.into();
        (sregs.sysenter_eip, sregs.sysenter_esp) = (FAST_CALL, program::STACK);
        cpu.regs.rip = RESTART;
    }
    machine
}

/// Place in the program. The same RIP can belong to several segments.
fn place(cpu: &X86_64Vcpu) -> (u64, u16, u64) {
    let cs = &cpu.sregs.cs;
    (cpu.regs.rip, cs.selector, cs.base)
}

fn linear(cpu: &X86_64Vcpu) -> u64 {
    cpu.regs.rip.wrapping_add(cpu.sregs.cs.base) & 0xFFFF_FFFF
}

/// Whether the CPU executes something else than the program and its handlers. No
/// comparison follows there behind an instruction that leaves flags undefined.
fn has_strayed(cpu: &X86_64Vcpu, image: &Image) -> bool {
    let address = linear(cpu);
    let is_program = image
        .parts
        .iter()
        .any(|(start, code)| (*start..*start + code.len() as u64).contains(&address));
    !is_program && !(RESTART..RESTART + 0x200).contains(&address)
}

struct Pair<'a> {
    native: Machine,
    direct: Machine,
    image: &'a Image,
    /// Addresses of instructions that the interpreter has executed.
    recent: VecDeque<u64>,
    has_strayed: bool,
}

impl<'a> Pair<'a> {
    fn new(program: &Program, image: &'a Image) -> Self {
        let mut direct = boot(program, image);
        direct.cpu.jit_disabled_by_embedder = true;
        Self {
            native: boot(program, image),
            direct,
            image,
            recent: VecDeque::new(),
            has_strayed: false,
        }
    }

    fn compare(&self, whole: bool) -> Vec<String> {
        let (native, direct) = (&self.native, &self.direct);
        let is_undefined = self.image.undefined.contains(&linear(&direct.cpu));
        let undefined = if is_undefined { STATUS_FLAGS } else { 0 };
        let mut found = differences(native, direct, undefined, &[]);
        let counts = [native, direct].map(|machine| machine.cpu.insn_count);
        if counts[0] != counts[1] {
            found.push(format!("retired: {} and {}", counts[0], counts[1]));
        }
        let sregs = [native, direct].map(|machine| &machine.cpu.sregs);
        if sregs[0] != sregs[1] {
            let segments = sregs.map(|sregs| {
                let SystemRegisters { cs, ss, ds, es, .. } = sregs;
                [cs, ss, ds, es, &sregs.fs, &sregs.gs, &sregs.tr]
            });
            let names = ["CS", "SS", "DS", "ES", "FS", "GS", "TR"];
            let pairs = segments[0].into_iter().zip(segments[1]);
            let mut different: Vec<_> = names
                .into_iter()
                .zip(pairs)
                .filter(|(_, (native, direct))| native != direct)
                .map(|(name, pair)| format!("{name}: {pair:x?}"))
                .collect();
            if different.is_empty() {
                different.push(format!("system registers: {sregs:x?}"));
            }
            found.extend(different);
        }
        let end = native.memory.last_addr().0 as usize + 1;
        let ranges = if whole {
            vec![(0, end)]
        } else {
            let wide = program::WIDE_DATA as usize;
            vec![(0, 0x1_0000), (wide, wide + 0x2000)]
        };
        for (start, end) in ranges {
            let slices = [native, direct].map(|machine| {
                let address = GuestAddress(start as u64);
                machine.memory.get_slice(address, end - start).unwrap()
            });
            // SAFETY: the mappings hold the bytes and live as long as the machines,
            // and no CPU runs here.
            let [native, direct] = slices.each_ref().map(|slice| unsafe {
                std::slice::from_raw_parts(slice.ptr_guard().as_ptr(), end - start)
            });
            if native != direct {
                let offset = (0..native.len()).find(|&index| native[index] != direct[index]);
                let offset = offset.expect("the slices differ");
                let last = (offset + 16).min(native.len());
                found.push(format!(
                    "memory at {:#x}: native={:02x?} interpreter={:02x?}",
                    start + offset,
                    &native[offset..last],
                    &direct[offset..last]
                ));
            }
        }
        found
    }

    fn step_direct(&mut self) -> Result<(), String> {
        let cpu = &mut self.direct.cpu;
        if self.recent.len() == 64 {
            self.recent.pop_front();
        }
        self.recent.push_back(cpu.regs.rip);
        run_budget(cpu, 1)?;
        self.has_strayed |= has_strayed(cpu, self.image);
        Ok(())
    }

    /// Bring the interpreter to the instruction in front of which native code is.
    /// `stops` tells whether native code had to stop at a place between the two.
    fn follow(&mut self, stops: impl Fn(&X86_64Vcpu) -> bool) -> Result<(), String> {
        let mut attempts = 0;
        let mut is_first = true;
        while self.direct.cpu.insn_count < self.native.cpu.insn_count
            || place(&self.direct.cpu) != place(&self.native.cpu) && attempts < 4
        {
            if self.direct.cpu.insn_count >= self.native.cpu.insn_count {
                // Only the delivery of an exception does not retire.
                attempts += 1;
            } else if !is_first && !self.has_strayed && stops(&self.direct.cpu) {
                return Err(format!(
                    "native code has passed {:x?} at instruction {}",
                    place(&self.direct.cpu),
                    self.direct.cpu.insn_count
                ));
            }
            is_first = false;
            self.step_direct()?;
        }
        Ok(())
    }

    /// Inject an interrupt into both CPUs. Returns false if both cannot deliver it,
    /// for example because the program has left no stack for the frame.
    fn inject(&mut self) -> bool {
        let [native, direct] = [&mut self.native, &mut self.direct].map(|machine| {
            machine.cpu.materialize_flags();
            let accepted = machine.cpu.inject_interrupt(program::INTERRUPT);
            accepted.map_err(|error| format!("{error:?}"))
        });
        assert_eq!(native, direct);
        assert_ne!(native, Ok(false));
        native.is_ok()
    }

    /// Whether both CPUs can take an interrupt that leaves equal memory.
    fn can_inject(&self) -> bool {
        !self.image.undefined.contains(&linear(&self.direct.cpu))
            && !self.direct.cpu.halted
            && !self.direct.cpu.interrupt_inhibit
            && self.native.cpu.can_inject_interrupt()
    }
}

/// Execute up to `budget` instructions, or up to a transfer through a port. The
/// program handles every exception. An error means that a delivery failed.
fn run_budget(cpu: &mut X86_64Vcpu, budget: u64) -> Result<(), String> {
    match cpu.run_retirement_budget_inner(budget) {
        Ok(RetirementRun {
            stop: RetirementStop::Fault(error),
            ..
        })
        | Err(error) => Err(format!("{error:?}")),
        Ok(RetirementRun {
            stop: RetirementStop::Exit(exit),
            ..
        }) => complete_transfer(cpu, exit),
        Ok(_) => Ok(()),
    }
}

/// Reply to an exit for a port. The input depends on the number of instructions
/// only, which both CPUs have in common.
fn complete_transfer(cpu: &mut X86_64Vcpu, exit: VcpuExit) -> Result<(), String> {
    let first = cpu.insn_count as u8 ^ 0x5A;
    match exit {
        VcpuExit::IoIn { size, .. } => {
            let bytes: Vec<u8> = (0..size).map(|index| first.wrapping_add(index)).collect();
            cpu.complete_io_in(&bytes);
            Ok(())
        }
        VcpuExit::IoOut { .. } => cpu.complete_io_out().map_err(|error| error.to_string()),
        VcpuExit::Hlt => Ok(()),
        exit => Err(format!("unexpected exit {exit:?}")),
    }
}

/// Region at RIP. Some of the missing ones are compiled now.
fn region(cpu: &mut X86_64Vcpu, random: &mut Random) -> Option<Arc<super::JitRegion>> {
    let key = cpu.jit_cache_key(cpu.regs.rip);
    if !cpu.jit_cache.contains_key(&key) && below(random, 2) == 0 {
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
    region.filter(|region| cpu.jit_source_pages_accessible(region))
}

/// Execute some instructions in one of the ways of the run loop. Returns the
/// address at which a batch ends.
fn run_slice(
    cpu: &mut X86_64Vcpu,
    random: &mut Random,
    recent: &VecDeque<u64>,
) -> Result<Option<u64>, String> {
    let budget = pick(random, &[1, 2, 5, 30, 300, 3000]);
    let before = cpu.insn_count;
    let choice = below(random, 8);
    if choice < 2 || cpu.interrupt_inhibit {
        let run = run_budget(cpu, budget);
        let retired = cpu.insn_count - before;
        assert!(retired <= budget, "{retired} instead of {budget}");
        return run.map(|()| None);
    }
    if choice < 4 {
        let until = if recent.is_empty() || below(random, 3) == 0 {
            None
        } else {
            Some(recent[below(random, recent.len())])
        };
        let exit = cpu.step_insns(budget, until, &mut 0);
        let retired = cpu.insn_count - before;
        assert!(retired <= budget, "{retired} instead of {budget}");
        return match exit {
            Ok(Some(exit)) => complete_transfer(cpu, exit).map(|()| until),
            Ok(None) => Ok(until),
            Err(error) => Err(format!("{error:?}")),
        };
    }
    cpu.drain_smc();
    let Some(region) = region(cpu, random) else {
        return run_budget(cpu, 1).map(|()| None);
    };
    let start = place(cpu);
    let chain = if choice < 7 {
        let hops = pick(random, &[1, 2, 128]);
        run_regions(cpu, &region, hops, budget)
    } else {
        None
    };
    let may_continue = chain.unwrap_or_else(|| {
        run_alone(cpu, &region, 1 + below(random, 5) as u64);
        cpu.insn_count != before || place(cpu) != start
    });
    // The helper of a CALL can yield to the VMM, and a port belongs to it.
    if let Some(exit) = cpu.jit_callout_exit.take() {
        complete_transfer(cpu, exit)?;
    } else if !may_continue {
        run_budget(cpu, 1)?;
    }
    Ok(None)
}

fn describe(pair: &Pair, mut found: Vec<String>, context: String) -> Vec<String> {
    let cpu = &pair.direct.cpu;
    let mut bytes = [0u8; 16];
    let address = GuestAddress(linear(cpu));
    let _ = pair.direct.memory.read_slice(&mut bytes, address);
    found.push(format!(
        "{context} up to {:x?} ({bytes:02x?}) at instruction {}",
        place(cpu),
        cpu.insn_count
    ));
    found
}

/// Run slices of native code, each of which the interpreter follows.
fn run_slices(program: &Program, image: &Image) -> Result<(), Vec<String>> {
    const SLICES: usize = 2500;
    let mut pair = Pair::new(program, image);
    let mut random = Random(program.state.rotate_left(17) | 1);
    for _ in 0..SLICES {
        if pair.native.cpu.halted {
            break;
        }
        match below(&mut random, 60) {
            0 => pair.native.cpu.mmu.flush_tlb(),
            1 => pair.native.cpu.kick.raise(kick_bits::TLB | kick_bits::SMC),
            _ => {}
        }
        let start = place(&pair.native.cpu);
        let slice = run_slice(&mut pair.native.cpu, &mut random, &pair.recent);
        let (until, failure) = match slice {
            Ok(until) => (until, None),
            Err(error) => (None, Some(error)),
        };
        let followed = pair.follow(|cpu| until == Some(cpu.regs.rip));
        // Both CPUs fail to deliver an exception. The attempt ends an interrupt
        // shadow.
        let both_fail = failure.is_some() && pair.step_direct().is_err();
        if pair.has_strayed {
            return Ok(());
        }
        let mut found = pair.compare(false);
        if both_fail && found.is_empty() {
            return Ok(());
        }
        found.extend(failure.map(|error| format!("the slice ends with {error}")));
        found.extend(followed.err());
        if !found.is_empty() {
            return Err(describe(&pair, found, format!("slice from {start:x?}")));
        }
        if below(&mut random, 12) == 0 && pair.can_inject() && !pair.inject() {
            return Ok(());
        }
    }
    Ok(())
}

/// Wait for an interrupt window as a VMM does, and inject an interrupt there.
fn run_windows(program: &Program, image: &Image) -> Result<u64, Vec<String>> {
    const WINDOWS: u64 = 150;
    let mut pair = Pair::new(program, image);
    let mut random = Random(program.state.rotate_left(29) | 1);
    let mut windows = 0;
    while windows < WINDOWS && !pair.native.cpu.halted && pair.native.cpu.insn_count < LIMIT {
        let start = place(&pair.native.cpu);
        // Without a request up to a random instruction.
        let budget = pick(&mut random, &[1, 1, 7, 400]);
        let mut result = run_budget(&mut pair.native.cpu, budget);
        let mut followed = pair.follow(|_| false);
        if result.is_ok() && followed.is_ok() {
            let cpu = &mut pair.native.cpu;
            cpu.request_interrupt_window(true);
            // A program can also loop for ever with IF clear.
            while result.is_ok()
                && cpu.irq_window_requested
                && !cpu.halted
                && cpu.insn_count < 2 * LIMIT
            {
                result = match cpu.run() {
                    Ok(exit) => complete_transfer(cpu, exit),
                    Err(error) => Err(format!("{error:?}")),
                };
            }
            cpu.request_interrupt_window(false);
            followed = pair.follow(|cpu| cpu.can_inject_interrupt());
        }
        // Both CPUs fail to deliver an exception, or neither.
        let both_fail = result.is_err() && pair.step_direct().is_err();
        if pair.has_strayed {
            break;
        }
        let mut found = pair.compare(false);
        if both_fail && found.is_empty() {
            break;
        }
        found.extend(followed.err());
        found.extend(result.err());
        if !found.is_empty() {
            return Err(describe(&pair, found, format!("window from {start:x?}")));
        }
        if pair.can_inject() {
            if !pair.inject() {
                break;
            }
            windows += 1;
        }
    }
    Ok(windows)
}

/// Run up to the HLT. Returns false if the program does not reach it.
fn interpret(pair: &mut Pair) -> bool {
    while !pair.direct.cpu.halted {
        let is_over = pair.direct.cpu.insn_count > LIMIT;
        if is_over || pair.has_strayed || pair.step_direct().is_err() {
            return false;
        }
    }
    true
}

#[derive(Default)]
struct Outcome {
    endless: u64,
    native: u64,
    retired: u64,
    faults: u64,
    windows: u64,
}

fn check(program: &Program) -> Result<Outcome, Vec<String>> {
    let image = program.assemble();
    let within = |name: &str, mut found: Vec<String>| {
        found.push(format!("in {name}"));
        found
    };
    run_slices(program, &image).map_err(|found| within("slices", found))?;
    let windows = run_windows(program, &image).map_err(|found| within("windows", found))?;
    let mut pair = Pair::new(program, &image);
    if !interpret(&mut pair) {
        return Ok(Outcome {
            endless: 1,
            windows,
            ..Outcome::default()
        });
    }
    let cpu = &mut pair.native.cpu;
    while !cpu.halted && cpu.insn_count < 2 * LIMIT {
        let result = match cpu.run() {
            Ok(exit) => complete_transfer(cpu, exit),
            Err(error) => Err(format!("{error:?}")),
        };
        result.map_err(|error| within("the run loop", vec![error]))?;
    }
    let found = pair.compare(true);
    if !found.is_empty() {
        return Err(within("the run loop", found));
    }
    let cpu = &pair.native.cpu;
    let faults = GuestAddress(program::FAULTS);
    let faults: u32 = pair.direct.memory.read_obj(faults).unwrap();
    Ok(Outcome {
        endless: 0,
        native: cpu.insn_count.saturating_sub(cpu.interpreted),
        retired: cpu.insn_count,
        faults: faults.into(),
        windows,
    })
}

/// Remove parts as long as the machines still disagree.
fn minimize(program: &Program, mut message: Vec<String>) -> (Program, Vec<String>) {
    let mut program = program.clone();
    for _ in 0..2 {
        for node in 0..program.nodes.len() {
            let mut index = 0;
            while index < program.nodes[node].parts.len() {
                let mut shorter = program.clone();
                shorter.nodes[node].parts.remove(index);
                if let Err(found) = check(&shorter) {
                    (program, message) = (shorter, found);
                } else {
                    index += 1;
                }
            }
        }
    }
    (program, message)
}

fn run_programs(is_real: bool) {
    let seed = setting("RAX_SEGMENT_SEED", SEED);
    let count = setting("RAX_SEGMENT_COUNT", PROGRAMS);
    let first = setting("RAX_SEGMENT_FIRST", 0);
    let mut generator = Generator::new();
    let mut total = Outcome::default();
    let mut failures = Vec::new();
    for index in first..first + count {
        // Adjacent states of the generator would give programs that share items.
        let mut random = Random(seed ^ index.rotate_left(32));
        let program = generator.program(is_real, random.next());
        match check(&program) {
            Ok(outcome) => {
                total.endless += outcome.endless;
                total.native += outcome.native;
                total.retired += outcome.retired;
                total.faults += outcome.faults;
                total.windows += outcome.windows;
            }
            Err(found) => {
                let (shorter, message) = minimize(&program, found.clone());
                let image = shorter.assemble();
                failures.push(format!(
                    "program={index} {found:#?}\nshortest: {shorter:02x?}\n{:02x?}\n\
                     {message:#?}",
                    image.parts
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
        windows,
    } = total;
    println!(
        "[random-segments] real={is_real} seed={seed} programs={count} endless={endless} \
         retired={retired} native={native} faults={faults} windows={windows}"
    );
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
    if count < 20 {
        // Some programs, not a sample of them.
        return;
    }
    assert!(endless <= count / 4, "programs without an end: {endless}");
    assert!(
        native > retired / 10 || repeats_native_code(),
        "too little native code: {native} of {retired}"
    );
    assert!(windows > count, "too few interrupt windows: {windows}");
}

#[test]
fn programs_with_several_code_segments_match_the_interpreter() {
    run_programs(false);
}

#[test]
fn real_mode_programs_with_several_code_segments_match_the_interpreter() {
    run_programs(true);
}
