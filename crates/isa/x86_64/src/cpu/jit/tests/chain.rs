//! Regions that follow one another without the run loop.

use std::sync::Arc;

use rax_contracts::{VCpu, VcpuExit};
use rax_core::sync::kick::kick_bits;
use rax_core::timing::{ClockMode, TimingContext};
use vm_memory::{Bytes, GuestAddress};

use super::census::machine::{Machine, Mode};
use super::*;

/// The loop and, behind it, the operand of its memory-indirect CALL.
pub(super) const CODE: u64 = 0x10_0000;
const TARGET: u64 = 0x20_0000;
pub(super) const FUNCTIONS: [u64; 3] = [CODE + 0x1000, CODE + 0x2000, CODE + 0x3000];
const HLT: u8 = 0xF4;
/// Guest PCs behind the three CALLs of [`calls`].
const RETURNS: [u64; 3] = [CODE + 5, CODE + 7, CODE + 9];
/// Instructions of one pass through [`calls`].
const PASS: u64 = 11;

/// A loop that calls one function directly, one through a register and one
/// through memory, `passes` times.
pub(super) fn calls(mode: Mode, passes: u64) -> Machine {
    let mut machine = Machine::new(mode);
    let mut code = vec![0xE8]; // CALL to the first function
    code.extend_from_slice(&((FUNCTIONS[0] - RETURNS[0]) as u32).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xD1]); // CALL ECX/RCX
    code.extend_from_slice(&[0xFF, 0x13]); // CALL [EBX/RBX]
    code.extend_from_slice(&[0xFF, 0xCF]); // DEC EDI
    code.extend_from_slice(&[0x75, 0xF3]); // JNZ to the first CALL
    code.push(HLT);
    let memory = &machine.memory;
    memory.write_slice(&code, GuestAddress(CODE)).unwrap();
    for (function, value) in FUNCTIONS.into_iter().zip([1u32, 100, 10_000]) {
        let mut code = vec![0x81, 0xC2]; // ADD EDX, value
        code.extend_from_slice(&value.to_le_bytes());
        code.push(0xC3); // RET
        memory.write_slice(&code, GuestAddress(function)).unwrap();
    }
    memory
        .write_obj(FUNCTIONS[2], GuestAddress(TARGET))
        .unwrap();
    machine.reset_cpu();
    // `extended_registers` has the CPU with APX.
    machine.cpu.set_apx_enabled(false);
    machine.cpu.set_jit_chained_calls(true);
    let regs = &mut machine.cpu.regs;
    (regs.rip, regs.rbx, regs.rcx) = (CODE, TARGET, FUNCTIONS[1]);
    (regs.rdx, regs.rdi) = (0, passes);
    machine
}

/// [`calls`] in 64-bit code with another first function.
pub(super) fn calls_with(passes: u64, function: &[u8]) -> Machine {
    let machine = calls(Mode::Long, passes);
    let memory = &machine.memory;
    memory
        .write_slice(function, GuestAddress(FUNCTIONS[0]))
        .unwrap();
    machine
}

/// Compile the regions at `entries` and continue at the old RIP.
pub(super) fn install(cpu: &mut X86_64Vcpu, entries: &[u64]) {
    let start = cpu.regs.rip;
    for &entry in entries {
        cpu.regs.rip = entry;
        // As the run loop does it, with native returns.
        let region = cpu.jit_compile_region_with_edge_exits(true).unwrap();
        let region = Arc::new(region.unwrap_or_else(|| panic!("no region at {entry:#x}")));
        assert!(region.fast_chainable, "{entry:#x}");
        let key = cpu.jit_cache_key(entry);
        cpu.jit_insert_continuations(&region, key.1);
        cpu.jit_cache.insert(key, Some(region));
    }
    cpu.regs.rip = start;
}

/// Run native code from RIP. `max_hops` counts the regions that Rust enters.
/// Returns the retired instructions.
pub(super) fn run_chain(cpu: &mut X86_64Vcpu, max_hops: usize, stride: u64) -> u64 {
    let (rip, before) = (cpu.regs.rip, cpu.insn_count);
    let exceptions = cpu.exception_entries;
    let key = cpu.jit_cache_key(rip);
    let region = cpu.jit_cache.get(&key).cloned().flatten();
    let region = region.unwrap_or_else(|| panic!("no region at {rip:#x}"));
    assert!(cpu.jit_source_pages_accessible(&region));
    let mut batch = 0;
    let limit = ChainLimit::Poll(stride);
    cpu.jit_run_fast_chain(&region, rip, key.1, &mut batch, max_hops, limit)
        .expect("nothing records this CPU");
    let retired = cpu.insn_count - before;
    // An exception uses up the limit like an instruction.
    assert_eq!(batch, retired + cpu.exception_entries - exceptions);
    retired
}

/// Run until the guest halts.
pub(super) fn run(machine: &mut Machine) {
    while !machine.cpu.halted {
        // The run loop also returns `Hlt` at the end of a time slice.
        let exit = machine.cpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
    }
    machine.cpu.materialize_flags();
}

/// Like [`run`] in the interpreter.
fn run_direct(machine: &mut Machine) {
    while !machine.cpu.halted {
        machine.cpu.step().unwrap();
    }
    machine.cpu.materialize_flags();
}

pub(super) fn state(cpu: &X86_64Vcpu) -> [u64; 6] {
    let regs = &cpu.regs;
    let flags = regs.rflags & 0x8D5;
    [
        regs.rip,
        regs.rsp,
        regs.rdx,
        regs.rdi,
        flags,
        cpu.insn_count,
    ]
}

#[test]
fn calls_and_returns_stay_in_native_code() {
    for mode in [Mode::Long, Mode::Protected32] {
        let mut machine = calls(mode, 1000);
        let cpu = &mut machine.cpu;
        install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
        // The first pass fills the table. The caller has an entry at its start
        // and behind each CALL.
        run_chain(cpu, 128, 2 * PASS);
        assert_eq!(cpu.jit_chain.len(), 7, "{mode:?}");
        // Then Rust enters a single region.
        let retired = run_chain(cpu, 1, 100 * PASS);
        assert!(
            (100 * PASS..102 * PASS).contains(&retired),
            "{mode:?}: {retired}"
        );
        run_chain(cpu, 1, u64::MAX);
        assert_eq!(cpu.regs.rip, CODE + 13, "{mode:?}");

        let mut direct = calls(mode, 1000);
        while direct.cpu.regs.rip != CODE + 13 {
            direct.cpu.step().unwrap();
        }
        direct.cpu.materialize_flags();
        assert_eq!(state(cpu), state(&direct.cpu), "{mode:?}");
        assert_eq!(cpu.regs.rdx, 1000 * 10_101, "{mode:?}");
    }
}

#[test]
fn a_chain_ends_at_its_stride() {
    let mut machine = calls(Mode::Long, 1000);
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    run_chain(cpu, 128, 2 * PASS);
    // No region here has more than three instructions.
    for stride in 1..40 {
        let retired = run_chain(cpu, 1, stride);
        assert!(
            (stride..stride + 3).contains(&retired),
            "{stride}: {retired}"
        );
    }
}

/// Run a batch of the C API and compare it with single steps of `direct`.
pub(super) fn run_batch(
    cpu: &mut X86_64Vcpu,
    direct: &mut X86_64Vcpu,
    count: u64,
    until: Option<u64>,
) {
    let (start, before) = (cpu.regs.rip, cpu.insn_count);
    let exit = cpu.step_insns(count, until, &mut 0).unwrap();
    assert!(exit.is_none(), "{exit:?}");
    let retired = cpu.insn_count - before;
    assert!(retired == count || until == Some(cpu.regs.rip));
    for _ in 0..retired {
        direct.step().unwrap();
        assert!(until != Some(direct.regs.rip) || direct.insn_count == cpu.insn_count);
    }
    direct.materialize_flags();
    let context = format!("{count} from {start:#x} until {until:x?}");
    assert_eq!(state(cpu), state(direct), "{context}");
}

/// A batch of [`VCpu::step_insns`] stays in native code and ends behind the
/// instruction with its number.
#[test]
fn a_batch_chains_its_regions_up_to_its_last_instruction() {
    const PASSES: u64 = 1_000_000;
    for mode in [Mode::Long, Mode::Protected32] {
        let mut machine = calls(mode, PASSES);
        let mut direct = calls(mode, PASSES);
        let (cpu, direct) = (&mut machine.cpu, &mut direct.cpu);
        run_batch(cpu, direct, 20_000, None);
        for count in (2..120).chain([1000, 1001, 4099, 65_537]) {
            cpu.jit_start_counting();
            run_batch(cpu, direct, count, None);
            // No region has more than three instructions.
            let interpreted = cpu.jit_interpreted();
            assert!(interpreted < 6, "{mode:?} {count}: {interpreted}");
            // Rust enters a region for each change of the limits.
            let runs = cpu.jit_native_runs();
            assert!(runs <= 12, "{mode:?} {count}: {runs} runs");
        }
    }
}

/// Time of an instruction in batches of different sizes, with and without the
/// chain.
#[test]
#[ignore = "measurement"]
fn measure_batches() {
    const INSTRUCTIONS: u64 = 10_000_000;
    for count in [100, 1000, 50_000] {
        for chained in [false, true] {
            let mut machine = calls(Mode::Long, 10_000_000);
            let cpu = &mut machine.cpu;
            cpu.set_jit_chained_calls(chained);
            cpu.step_insns(200_000, None, &mut 0).unwrap();
            let start = std::time::Instant::now();
            for _ in 0..INSTRUCTIONS / count {
                cpu.step_insns(count, None, &mut 0).unwrap();
            }
            let picoseconds = start.elapsed().as_nanos() * 1000 / u128::from(INSTRUCTIONS);
            println!("batches of {count}, chained={chained}: {picoseconds} ps per instruction");
        }
    }
}

/// The address at which a batch ends can be the start of a region that the
/// table for other batches has, or an instruction within one.
#[test]
fn a_batch_ends_in_front_of_an_address() {
    let mut machine = calls(Mode::Long, 1_000_000);
    let mut direct = calls(Mode::Long, 1_000_000);
    let (cpu, direct) = (&mut machine.cpu, &mut direct.cpu);
    run_batch(cpu, direct, 20_000, None);
    let addresses = [
        FUNCTIONS[1],
        RETURNS[2],
        FUNCTIONS[2] + 6, // RET
        CODE,
        RETURNS[2] + 2, // JNZ
    ];
    for until in addresses {
        for _ in 0..3 {
            run_batch(cpu, direct, 1000, Some(until));
            assert_eq!(cpu.regs.rip, until);
            run_batch(cpu, direct, 5000, None);
        }
    }

    // The program never reaches this address.
    run_batch(cpu, direct, 20_000, Some(TARGET));
    cpu.jit_start_counting();
    run_batch(cpu, direct, 50_000, Some(TARGET));
    assert!(cpu.jit_interpreted() < 6, "{}", cpu.jit_interpreted());
    assert!(cpu.jit_native_runs() <= 12, "{}", cpu.jit_native_runs());
}

/// Loops of the regions behind a transfer take part in the limit.
#[test]
fn a_batch_counts_the_loops_of_every_region() {
    let looping_calls = || {
        let mut machine = calls(Mode::Long, 1_000_000);
        // MOV EAX, imm32; DEC EAX; JNZ to the DEC; INC EDX; RET
        for (function, passes) in FUNCTIONS.into_iter().zip([3u8, 9, 40]) {
            let code = [
                0xB8, passes, 0, 0, 0, 0xFF, 0xC8, 0x75, 0xFC, 0xFF, 0xC2, 0xC3,
            ];
            let address = GuestAddress(function);
            machine.memory.write_slice(&code, address).unwrap();
        }
        machine
    };
    let (mut machine, mut direct) = (looping_calls(), looping_calls());
    let (cpu, direct) = (&mut machine.cpu, &mut direct.cpu);
    run_batch(cpu, direct, 100_000, None);
    for count in (2..200).chain([1000, 1001, 4099, 65_537]) {
        cpu.jit_start_counting();
        run_batch(cpu, direct, count, None);
        // A batch can start in the middle of a region and end in front of one
        // that has five instructions.
        let interpreted = cpu.jit_interpreted();
        assert!(interpreted < 8, "{count}: {interpreted}");
    }
}

/// Native code leaves a locked operation on a page with code to the interpreter.
/// A pending kick, which ends every chain, does not keep the batch in front of
/// that instruction.
#[test]
fn a_batch_with_a_pending_kick_gets_past_an_interpreted_access() {
    let new_machine = || {
        let mut machine = Machine::new(Mode::Long);
        // LOCK INC DWORD [RBX]; DEC EDI; JNZ to the start
        let code = [0xF0, 0xFF, 0x03, 0xFF, 0xCF, 0x75, 0xF9];
        machine
            .memory
            .write_slice(&code, GuestAddress(CODE))
            .unwrap();
        machine.reset_cpu();
        machine.cpu.set_apx_enabled(false);
        machine.cpu.set_jit_chained_calls(true);
        let regs = &mut machine.cpu.regs;
        (regs.rip, regs.rbx, regs.rdi) = (CODE, TARGET, 1_000_000);
        machine
    };
    let (mut machine, mut direct) = (new_machine(), new_machine());
    let (cpu, direct) = (&mut machine.cpu, &mut direct.cpu);
    run_batch(cpu, direct, 20_001, None);

    let own_page = CODE + 0x800;
    (cpu.regs.rbx, direct.regs.rbx) = (own_page, own_page);
    cpu.kick.raise(kick_bits::IRQ);
    // `step_insns` would take the kick.
    let run = cpu.run_retirement_budget_inner(3000).unwrap();
    assert_eq!(run.retired, 3000);
    assert!(cpu.kick.is_pending());
    for _ in 0..3000 {
        direct.step().unwrap();
    }
    direct.materialize_flags();
    assert_eq!(state(cpu), state(direct));
}

/// A linear address that the machine does not use.
const ALIAS: u64 = 0x40_0000;

/// Map the 2 MiB at [`ALIAS`] to `frame`.
fn map_alias(machine: &Machine, frame: u64) {
    const PAGE_DIRECTORY: u64 = 0x3000;
    const LARGE_PAGE: u64 = 0x87;
    let entry = GuestAddress(PAGE_DIRECTORY + ALIAS / 0x20_0000 * 8);
    machine.memory.write_obj(frame | LARGE_PAGE, entry).unwrap();
}

/// The table has an entry only for code that the CPU still finds at its
/// address.
#[test]
fn a_flush_keeps_the_table_unless_the_code_moves() {
    let mut machine = calls(Mode::Long, 1000);
    map_alias(&machine, 0);
    let entries = [CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]];
    machine.cpu.regs.rip = ALIAS + CODE;
    install(&mut machine.cpu, &entries.map(|entry| ALIAS + entry));
    // The indirect CALLs leave the alias.
    install(&mut machine.cpu, &entries);
    run_chain(&mut machine.cpu, 128, 2 * PASS);
    let filled = machine.cpu.jit_chain.len();
    assert!(filled > 4, "{filled}");

    let tag = machine.cpu.jit_mode_tag();
    machine.cpu.mmu.flush_tlb();
    assert!(machine.cpu.jit_select_chain(tag, false));
    assert_eq!(machine.cpu.jit_chain.len(), filled);

    // The code is not in the other page.
    map_alias(&machine, 0x20_0000);
    machine.cpu.mmu.flush_tlb();
    assert!(machine.cpu.jit_select_chain(tag, false));
    assert_eq!(machine.cpu.jit_chain.len(), 0);
}

/// The region table is empty for a new address space, but the code of its regions
/// can be known already.
#[test]
fn a_chain_continues_in_the_regions_of_another_address_space() {
    let mut machine = calls(Mode::Long, 1000);
    let cpu = &mut machine.cpu;
    for entry in [CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]] {
        cpu.regs.rip = entry;
        let key = cpu.jit_cache_key(entry);
        assert!(cpu.jit_compile_hot_translation(key, true).is_some());
    }
    cpu.regs.rip = CODE;
    let new_address_space = |cpu: &mut X86_64Vcpu| {
        cpu.clear_jit_lookup_tables();
        let key = cpu.jit_cache_key(cpu.regs.rip);
        let region = cpu.jit_unwritten_translation(key, true).unwrap();
        cpu.jit_insert_continuations(&region, key.1);
        cpu.jit_cache.insert(key, Some(region));
    };

    new_address_space(cpu);
    let retired = run_chain(cpu, 128, 10 * PASS);
    assert!((10 * PASS..11 * PASS).contains(&retired), "{retired}");
    // Four regions, and three entries of the first one behind its CALLs.
    assert_eq!(cpu.jit_cache.len(), 7);
    assert_eq!(cpu.jit_chain.len(), 7);
    while cpu.regs.rip != CODE {
        cpu.step().unwrap();
    }

    // The CPU has stored to the page of the second function.
    let data = 0xCCu8.to_le_bytes();
    cpu.mmu
        .write(FUNCTIONS[1] + 0x800, &data, &cpu.sregs)
        .unwrap();
    cpu.drain_smc();
    new_address_space(cpu);
    // CALL, ADD, RET and CALL
    assert_eq!(run_chain(cpu, 128, 10 * PASS), 4);
    assert_eq!(cpu.regs.rip, FUNCTIONS[1]);
}

/// A system call and a switch between processes come back to the entries of the
/// last time.
#[test]
fn each_state_of_the_cpu_keeps_its_table() {
    let mut machine = calls(Mode::Long, 1000);
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    run_chain(cpu, 128, 2 * PASS);
    let (kernel, cr3) = (cpu.sregs.cs.selector, cpu.sregs.cr3);
    let entries = |cpu: &mut X86_64Vcpu, selector: u16, cr3: u64| {
        (cpu.sregs.cs.selector, cpu.sregs.cr3) = (selector, cr3);
        let tag = cpu.jit_mode_tag();
        assert!(cpu.jit_select_chain(tag, false));
        cpu.jit_chain.len()
    };
    let others = [
        (kernel | 3, cr3),
        (kernel, cr3 + 0x10_0000),
        (kernel | 3, cr3 + 0x10_0000),
        (kernel, cr3 + 0x20_0000),
        (kernel | 3, cr3 + 0x20_0000),
        (kernel, cr3 + 0x30_0000),
        (kernel | 3, cr3 + 0x30_0000),
    ];
    for _ in 0..2 {
        assert_eq!(entries(cpu, kernel, cr3), 7);
        for (selector, cr3) in others {
            assert_eq!(entries(cpu, selector, cr3), 0);
        }
    }
    // The state after these takes the table that was used first.
    assert_eq!(entries(cpu, kernel, cr3), 7);
    assert_eq!(entries(cpu, kernel, cr3 + 0x40_0000), 0);
    assert_eq!(entries(cpu, kernel, cr3), 7);
    for (selector, cr3) in others {
        entries(cpu, selector, cr3);
    }
    entries(cpu, kernel, cr3 + 0x40_0000);
    assert_eq!(entries(cpu, kernel, cr3), 0);

    // Without a region table there is no entry in any of them.
    install(cpu, &[CODE]);
    run_chain(cpu, 1, 1);
    assert_ne!(entries(cpu, kernel, cr3), 0);
    entries(cpu, kernel | 3, cr3);
    cpu.jit_chain.clear();
    assert_eq!(entries(cpu, kernel, cr3), 0);
}

/// The instructions at the entry and the exit of a kernel change flags and the
/// GS base in the register file only.
#[test]
fn kernel_controls_are_part_of_the_chain() {
    const KERNEL_PASS: u64 = 5 + 5 + 6 + 4;

    let kernel_calls = || {
        let mut machine = calls(Mode::Long, 1000);
        let functions: [&[u8]; 3] = [
            // PUSHFQ; CLI; ADD EDX, 1; POPFQ; RET
            &[0x9C, 0xFA, 0x81, 0xC2, 1, 0, 0, 0, 0x9D, 0xC3],
            // SWAPGS; STAC; ADD EDX, GS:[RAX]; CLAC; SWAPGS; RET
            &[
                0x0F, 0x01, 0xF8, 0x0F, 0x01, 0xCB, 0x65, 0x03, 0x10, 0x0F, 0x01, 0xCA, 0x0F, 0x01,
                0xF8, 0xC3,
            ],
            // CLI; ADD EDX, 10000; STI; RET
            &[0xFA, 0x81, 0xC2, 0x10, 0x27, 0, 0, 0xFB, 0xC3],
        ];
        for (address, code) in FUNCTIONS.into_iter().zip(functions) {
            let memory = &machine.memory;
            memory.write_slice(code, GuestAddress(address)).unwrap();
        }
        for (offset, value) in [(0x100, 5u32), (0x200, 7)] {
            let address = GuestAddress(TARGET + offset);
            machine.memory.write_obj(value, address).unwrap();
        }
        let cpu = &mut machine.cpu;
        cpu.regs.rax = 0;
        cpu.regs.rflags |= flags::bits::IF;
        cpu.sregs.gs.base = TARGET + 0x100;
        cpu.kernel_gs_base = TARGET + 0x200;
        machine
    };
    let mut machine = kernel_calls();
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    run_chain(cpu, 128, 2 * KERNEL_PASS);
    assert_eq!(cpu.jit_chain.len(), 7);
    let retired = run_chain(cpu, 1, 100 * KERNEL_PASS);
    assert!(
        (100 * KERNEL_PASS..101 * KERNEL_PASS).contains(&retired),
        "{retired}"
    );
    run_chain(cpu, 1, u64::MAX);
    assert_eq!(cpu.regs.rip, CODE + 13);

    let mut direct = kernel_calls();
    while direct.cpu.regs.rip != CODE + 13 {
        direct.cpu.step().unwrap();
    }
    direct.cpu.materialize_flags();
    assert_eq!(state(cpu), state(&direct.cpu));
    assert_eq!(cpu.regs.rflags, direct.cpu.regs.rflags);
    assert_eq!(cpu.regs.rdx, 1000 * 10_008);
    assert_eq!(cpu.sregs.gs.base, TARGET + 0x100);
    assert_eq!(cpu.kernel_gs_base, TARGET + 0x200);
}

/// Kernels save and restore IF around each critical section. In 32-bit code the
/// operands have 4 bytes.
#[test]
fn saved_flags_are_part_of_the_chain() {
    const FLAGS_PASS: u64 = PASS + 3;

    for mode in [Mode::Long, Mode::Protected32] {
        for interrupts in [0, flags::bits::IF] {
            let flag_calls = || {
                let mut machine = calls(mode, 1000);
                // PUSHF; CLI; ADD EDX, 1; POPF; RET
                let code = [0x9C, 0xFA, 0x83, 0xC2, 1, 0x9D, 0xC3];
                machine
                    .memory
                    .write_slice(&code, GuestAddress(FUNCTIONS[0]))
                    .unwrap();
                machine.cpu.regs.rflags |= interrupts;
                machine
            };
            let case = (mode, interrupts);
            let mut machine = flag_calls();
            let cpu = &mut machine.cpu;
            install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
            run_chain(cpu, 128, 2 * FLAGS_PASS);
            assert_eq!(cpu.jit_chain.len(), 7, "{case:?}");
            let retired = run_chain(cpu, 1, 100 * FLAGS_PASS);
            assert!(
                (100 * FLAGS_PASS..101 * FLAGS_PASS).contains(&retired),
                "{case:?}: {retired}"
            );
            run_chain(cpu, 1, u64::MAX);
            assert_eq!(cpu.regs.rip, CODE + 13, "{case:?}");

            let mut direct = flag_calls();
            while direct.cpu.regs.rip != CODE + 13 {
                direct.cpu.step().unwrap();
            }
            direct.cpu.materialize_flags();
            assert_eq!(state(cpu), state(&direct.cpu), "{case:?}");
            assert_eq!(cpu.regs.rflags, direct.cpu.regs.rflags, "{case:?}");
            let address = GuestAddress(cpu.regs.rsp - 16);
            let slot = machine.memory.read_obj::<u64>(address);
            let expected = direct.memory.read_obj::<u64>(address);
            assert_eq!(slot.unwrap(), expected.unwrap(), "{case:?}");
        }
    }
}

/// Native code reads the registers of the system, and writes the base of FS, in
/// the register file. The callee has 3 more instructions than an ADD.
#[test]
fn system_queries_are_part_of_the_chain() {
    const QUERY_PASS: u64 = PASS + 3;
    const PASSES: u64 = 1000;

    // The first function without its RET.
    let functions: [(&str, &[Mode], &[u8]); 9] = [
        (
            "MOV EAX, DS; ADD EDX, EAX; NOP; NOP",
            &[Mode::Long, Mode::Protected32],
            &[0x8C, 0xD8, 0x01, 0xC2, 0x90, 0x90],
        ),
        (
            "SMSW EAX; ADD EDX, EAX; NOP; NOP",
            &[Mode::Long, Mode::Protected32],
            &[0x0F, 0x01, 0xE0, 0x01, 0xC2, 0x90, 0x90],
        ),
        (
            "VERR DI; SETZ AL; ADD EDX, EAX; NOP",
            &[Mode::Long, Mode::Protected32],
            &[0x0F, 0x00, 0xE7, 0x0F, 0x94, 0xC0, 0x01, 0xC2, 0x90],
        ),
        (
            "LAR EAX, EDI; SETZ AL; ADD EDX, EAX; NOP",
            &[Mode::Long, Mode::Protected32],
            &[0x0F, 0x02, 0xC7, 0x0F, 0x94, 0xC0, 0x01, 0xC2, 0x90],
        ),
        (
            "ENTER 16, 0; ADD EDX, EDI; LEAVE; NOP",
            &[Mode::Long, Mode::Protected32],
            &[0xC8, 0x10, 0x00, 0x00, 0x01, 0xFA, 0xC9, 0x90],
        ),
        (
            "SGDT [ESI]; ADD EDX, [ESI]; NOP; NOP",
            &[Mode::Long, Mode::Protected32],
            &[0x0F, 0x01, 0x06, 0x03, 0x16, 0x90, 0x90],
        ),
        (
            "CLFLUSH [ESI]; ADD EDX, [ESI]; NOP; NOP",
            &[Mode::Long, Mode::Protected32],
            &[0x0F, 0xAE, 0x3E, 0x03, 0x16, 0x90, 0x90],
        ),
        (
            "RDPID RAX; ADD EDX, EAX; NOP; NOP",
            &[Mode::Long],
            &[0xF3, 0x0F, 0xC7, 0xF8, 0x01, 0xC2, 0x90, 0x90],
        ),
        (
            "WRFSBASE RDI; ADD EDX, FS:[200000h]; RDFSBASE RAX; ADD EDX, EAX",
            &[Mode::Long],
            &[
                0xF3, 0x48, 0x0F, 0xAE, 0xD7, 0x64, 0x03, 0x14, 0x25, 0, 0, 0x20, 0, 0xF3, 0x48,
                0x0F, 0xAE, 0xC0, 0x01, 0xC2,
            ],
        ),
    ];
    for (name, modes, body) in functions {
        for &mode in modes {
            let query_calls = || {
                let mut machine = calls(mode, PASSES);
                let code = [body, &[0xC3]].concat();
                machine
                    .memory
                    .write_slice(&code, GuestAddress(FUNCTIONS[0]))
                    .unwrap();
                let cpu = &mut machine.cpu;
                // On another page than the target of the memory-indirect CALL.
                cpu.regs.rsi = TARGET + 0x1000;
                cpu.regs.rax = 0;
                cpu.tsc_aux = 0x1234;
                cpu.sregs.gdt.base = 0x5000;
                cpu.sregs.gdt.limit = 0x37;
                machine
            };
            let mut machine = query_calls();
            let cpu = &mut machine.cpu;
            install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
            run_chain(cpu, 128, 2 * QUERY_PASS);
            assert_eq!(cpu.jit_chain.len(), 7, "{name} {mode:?}");
            // The first region of the next chain has no such instruction.
            while cpu.regs.rip != FUNCTIONS[1] {
                run_chain(cpu, 1, 1);
            }
            let retired = run_chain(cpu, 1, 100 * QUERY_PASS);
            assert!(
                (100 * QUERY_PASS..102 * QUERY_PASS).contains(&retired),
                "{name} {mode:?}: {retired}"
            );
            run_chain(cpu, 1, u64::MAX);

            let mut direct = query_calls();
            while direct.cpu.regs.rip != CODE + 13 {
                direct.cpu.step().unwrap();
            }
            direct.cpu.materialize_flags();
            assert_eq!(state(cpu), state(&direct.cpu), "{name} {mode:?}");
            assert_eq!(cpu.regs.rax, direct.cpu.regs.rax, "{name} {mode:?}");
            let bases = |cpu: &X86_64Vcpu| (cpu.sregs.fs.base, cpu.sregs.gs.base);
            assert_eq!(bases(cpu), bases(&direct.cpu), "{name} {mode:?}");
        }
    }
}

/// Selector of the first segment of [`segment_calls`] with a base.
const FIRST_SEGMENT: u64 = 0x18;
/// Its bases, for the selectors 18h and 20h.
const SEGMENT_BASES: [u64; 2] = [TARGET + 0x2000, TARGET + 0x3000];

/// `calls` with `body` in front of the RET of the first function. EAX is a
/// selector, and ESI an offset in both segments. `table` is the address of the
/// descriptors, which nothing has loaded yet.
fn segment_calls(mode: Mode, passes: u64, table: u64, body: &[u8]) -> Machine {
    let mut machine = calls(mode, passes);
    let code = [body, &[0xC3]].concat();
    let memory = &machine.memory;
    memory
        .write_slice(&code, GuestAddress(FUNCTIONS[0]))
        .unwrap();
    let bases = [0, SEGMENT_BASES[0], SEGMENT_BASES[1]];
    for (index, base) in bases.into_iter().enumerate() {
        // Data of 4 GiB, writable, not accessed.
        let descriptor = 0x00CF_9200_0000_FFFF | base << 16;
        let address = GuestAddress(table + 0x10 + 8 * index as u64);
        memory.write_obj(descriptor, address).unwrap();
        let value = 100u32 << (4 * index);
        memory.write_obj(value, GuestAddress(base + 0x120)).unwrap();
    }
    let cpu = &mut machine.cpu;
    cpu.sregs.gdt.base = table;
    cpu.sregs.gdt.limit = 0x27;
    cpu.regs.rax = FIRST_SEGMENT;
    cpu.regs.rsi = 0x120;
    machine
}

/// What a load of a segment register changes, behind [`state`].
fn segment_state(cpu: &X86_64Vcpu) -> [(u16, u64); 5] {
    let sregs = &cpu.sregs;
    [&sregs.es, &sregs.ss, &sregs.ds, &sregs.fs, &sregs.gs]
        .map(|segment| (segment.selector, segment.base))
}

/// Time of a load of a segment register, and of one with its use, in 32-bit code.
#[test]
#[ignore = "measurement"]
fn measure_segment_loads() {
    const PASSES: u64 = 300_000;
    let bodies: [(&str, &[u8]); 3] = [
        ("NOP", &[0x66, 0x90]),
        ("MOV FS, EAX", &[0x8E, 0xE0]),
        ("PUSH EAX; POP FS", &[0x50, 0x0F, 0xA1]),
    ];
    for (name, body) in bodies {
        let mut machine = segment_calls(Mode::Protected32, PASSES, 0x5000, body);
        let start = std::time::Instant::now();
        run(&mut machine);
        let nanoseconds = start.elapsed().as_nanos() as f64 / PASSES as f64;
        println!("[segment] {name}: {nanoseconds:.1} ns per pass");
    }
}

/// The next region uses the new base. Outside 64-bit mode the handler of the
/// interpreter loads the register without leaving the chain, and without
/// fetching and decoding the instruction again.
#[test]
fn segment_loads_are_part_of_the_chain() {
    const PASSES: u64 = 1000;

    // The names are those in 32-bit code.
    let functions: [(&str, u64, &[u8]); 3] = [
        (
            "XOR EAX, 38h; MOV FS, EAX; ADD EDX, FS:[ESI]",
            3,
            &[0x83, 0xF0, 0x38, 0x8E, 0xE0, 0x64, 0x03, 0x16],
        ),
        (
            "XOR EAX, 38h; MOV GS, EAX; ADD EDX, GS:[ESI]",
            3,
            &[0x83, 0xF0, 0x38, 0x8E, 0xE8, 0x65, 0x03, 0x16],
        ),
        (
            "XOR EAX, 38h; PUSH EAX; POP FS; ADD EDX, FS:[ESI]",
            4,
            &[0x83, 0xF0, 0x38, 0x50, 0x0F, 0xA1, 0x64, 0x03, 0x16],
        ),
    ];
    for mode in [Mode::Long, Mode::Protected32] {
        for (name, instructions, body) in functions {
            // They replace one ADD.
            let pass = PASS + instructions - 1;
            let mut machine = segment_calls(mode, PASSES, 0x5000, body);
            let behind_load = FUNCTIONS[0] + body.len() as u64 - 3;
            let entries = [CODE, FUNCTIONS[0], behind_load, FUNCTIONS[1], FUNCTIONS[2]];
            let cpu = &mut machine.cpu;
            install(cpu, &entries);
            // The first loads also mark the descriptors as accessed.
            run_chain(cpu, 128, 4 * pass);
            let interpreted = cpu.interpreted;
            let retired = run_chain(cpu, 128, 100 * pass);
            assert!(retired >= 100 * pass, "{name} {mode:?}: {retired}");
            assert_eq!(cpu.interpreted, interpreted, "{name} {mode:?}");
            if mode != Mode::Long {
                // Rust enters no region in between.
                let retired = run_chain(cpu, 1, 100 * pass);
                assert!(retired >= 100 * pass, "{name}: {retired}");
            }
            run(&mut machine);

            let mut direct = segment_calls(mode, PASSES, 0x5000, body);
            run_direct(&mut direct);
            let (cpu, direct) = (&machine.cpu, &direct.cpu);
            assert_eq!(state(cpu), state(direct), "{name} {mode:?}");
            assert_eq!(segment_state(cpu), segment_state(direct), "{name} {mode:?}");
            let sum = PASSES / 2 * (1600 + 25_600) + PASSES * 10_100;
            assert_eq!(cpu.regs.rdx, sum, "{name} {mode:?}");
        }
    }
}

/// `segment_calls` with a `body` that loads `selector` from EAX.
fn selector_calls(mode: Mode, selector: u64, body: &[u8]) -> Machine {
    let mut machine = segment_calls(mode, 3, 0x5000, body);
    machine.cpu.regs.rax = selector;
    machine
}

/// A load of SS delays interrupts up to the end of the next instruction. The chain
/// goes on behind it, and the CPU has the delay if it ends there.
#[test]
fn a_load_of_the_stack_segment_is_part_of_the_chain() {
    const SELECTOR: u64 = 0x10;
    // MOV ESI, EAX; MOV SS, EAX; HLT
    const HALTING: [u8; 5] = [0x89, 0xC6, 0x8E, 0xD0, 0xF4];
    // MOV ESI, EAX; MOV SS, EAX; NOP; NOP; NOP
    const CONTINUING: [u8; 7] = [0x89, 0xC6, 0x8E, 0xD0, 0x90, 0x90, 0x90];

    for mode in [Mode::Long, Mode::Protected32] {
        for body in [&HALTING[..], &CONTINUING] {
            let machine = || selector_calls(mode, SELECTOR, body);
            let case = (mode, body);
            let (mut machine, mut direct) = (machine(), machine());
            let cpu = &mut machine.cpu;
            install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
            if body == CONTINUING && mode == Mode::Long {
                // The region ends behind the native load.
                install(cpu, &[FUNCTIONS[0] + 4]);
            }
            let retired = run_chain(cpu, 128, u64::MAX);
            for _ in 0..retired {
                direct.cpu.step().unwrap();
            }
            direct.cpu.materialize_flags();
            assert_eq!(state(cpu), state(&direct.cpu), "{case:?}");
            assert_eq!(segment_state(cpu), segment_state(&direct.cpu), "{case:?}");
            assert_eq!(cpu.interrupt_inhibit, body == HALTING, "{case:?}");
            assert_eq!(direct.cpu.interrupt_inhibit, body == HALTING, "{case:?}");
            // Only the HLT is left.
            direct.cpu.step().unwrap();
            assert!(direct.cpu.halted, "{case:?}: {retired}");
        }
    }
}

/// The regions behind a load that changes whether the segments of 32-bit code are
/// flat are other ones.
#[test]
fn a_segment_load_can_end_the_chain() {
    // MOV ES, EAX; NOP; NOP; NOP
    let machine = || {
        let body = [0x8E, 0xC0, 0x90, 0x90, 0x90];
        selector_calls(Mode::Protected32, FIRST_SEGMENT, &body)
    };
    let (mut machine, mut direct) = (machine(), machine());
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    assert_eq!(run_chain(cpu, 128, u64::MAX), 2);
    assert_eq!(cpu.regs.rip, FUNCTIONS[0] + 2);
    direct.cpu.step().unwrap();
    direct.cpu.step().unwrap();
    direct.cpu.materialize_flags();
    assert_eq!(state(cpu), state(&direct.cpu));
    assert_eq!(segment_state(cpu), segment_state(&direct.cpu));

    run(&mut machine);
    run_direct(&mut direct);
    assert_eq!(state(&machine.cpu), state(&direct.cpu));
}

/// The first load of a segment sets a bit of its descriptor. If that is on a page
/// with code, the chain ends and the run loop drops the regions of the page. The
/// native form of 64-bit code leaves such a load to the interpreter.
#[test]
fn a_segment_load_that_writes_to_a_page_with_code_ends_the_chain() {
    const TABLE: u64 = FUNCTIONS[0] + 0x800;
    // MOV FS, EAX; ADD EDX, FS:[ESI]; NOP
    const BODY: [u8; 6] = [0x8E, 0xE0, 0x64, 0x03, 0x16, 0x90];

    for mode in [Mode::Long, Mode::Protected32] {
        let mut machine = segment_calls(mode, 3, TABLE, &BODY);
        let cpu = &mut machine.cpu;
        install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
        assert_eq!(run_chain(cpu, 128, u64::MAX), 2, "{mode:?}");
        let end = FUNCTIONS[0] + 2;
        assert_eq!(cpu.regs.rip, end, "{mode:?}");
        assert!(cpu.mmu.has_smc_dirty(), "{mode:?}");
        if mode == Mode::Protected32 {
            // A callout waits for the run loop as well then.
            cpu.regs.rip = FUNCTIONS[0];
            let interpreted = cpu.interpreted;
            assert_eq!(run_chain(cpu, 128, u64::MAX), 0);
            assert_eq!(cpu.interpreted, interpreted);
            cpu.regs.rip = end;
        }
        run(&mut machine);

        let mut direct = segment_calls(mode, 3, TABLE, &BODY);
        run_direct(&mut direct);
        assert_eq!(state(&machine.cpu), state(&direct.cpu), "{mode:?}");
        let states = [&machine.cpu, &direct.cpu].map(segment_state);
        assert_eq!(states[0], states[1], "{mode:?}");
    }
}

/// The run loop advances a clock that counts instructions behind native code, so
/// a region that reads it does not follow another one.
#[test]
fn a_region_with_the_time_waits_for_the_retired_clock() {
    let mut machine = calls(Mode::Long, 1000);
    // RDTSC; ADD EDX, 1; RET
    let code = [0x0F, 0x31, 0x83, 0xC2, 0x01, 0xC3];
    machine
        .memory
        .write_slice(&code, GuestAddress(FUNCTIONS[0]))
        .unwrap();
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    assert!(run_chain(cpu, 128, 100 * PASS) >= 100 * PASS);
    while cpu.regs.rip != CODE {
        cpu.step().unwrap();
    }
    cpu.materialize_flags();

    let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
    let _binding = clock.enter();
    // The CALL, and nothing behind it.
    assert_eq!(run_chain(cpu, 128, u64::MAX), 1);
    assert_eq!(cpu.regs.rip, FUNCTIONS[0]);
    let key = cpu.jit_cache_key(FUNCTIONS[0]);
    let region = cpu.jit_cache.get(&key).cloned().flatten().unwrap();
    let limit = ChainLimit::Poll(u64::MAX);
    let result = cpu.jit_run_fast_chain(&region, FUNCTIONS[0], key.1, &mut 0, 128, limit);
    assert_eq!(result, None);
}

/// Instructions of the user program of [`system_calls`] in one pass.
const USER_PASS: u64 = 4;
/// Its instruction behind SYSCALL.
pub(super) const SYSTEM_RETURN: u64 = CODE + 4;

/// A program at CPL 3 that makes `passes` system calls. `handler` is the code of
/// the kernel.
pub(super) fn system_calls(passes: u64, handler: &[u8]) -> Machine {
    const GDT: u64 = 0x5000;
    // The descriptors from 10h on: code and data of the kernel, code of a 32-bit
    // program, data and code of a 64-bit one.
    const DESCRIPTORS: [u64; 5] = [
        0x00AF_9B00_0000_FFFF,
        0x00CF_9300_0000_FFFF,
        0x00CF_FB00_0000_FFFF,
        0x00CF_F300_0000_FFFF,
        0x00AF_FB00_0000_FFFF,
    ];

    let mut machine = calls(Mode::Long, passes);
    let memory = &machine.memory;
    // DEC EDI; SYSCALL; TEST EDI, EDI; JNZ to the DEC; HLT
    let program = [0xFF, 0xCF, 0x0F, 0x05, 0x85, 0xFF, 0x75, 0xF8, HLT];
    memory.write_slice(&program, GuestAddress(CODE)).unwrap();
    memory
        .write_slice(handler, GuestAddress(FUNCTIONS[0]))
        .unwrap();
    for (index, descriptor) in DESCRIPTORS.into_iter().enumerate() {
        let address = GuestAddress(GDT + 0x10 + 8 * index as u64);
        memory.write_obj(descriptor, address).unwrap();
    }
    let cpu = &mut machine.cpu;
    cpu.sregs.gdt.base = GDT;
    cpu.sregs.gdt.limit = 0x37;
    cpu.sregs.star = 0x0023_0010 << 32;
    cpu.sregs.lstar = FUNCTIONS[0];
    cpu.sregs.fmask = flags::bits::IF | flags::bits::DF;
    cpu.sregs.gs.base = TARGET + 0x100;
    cpu.kernel_gs_base = TARGET + 0x200;
    // The return of the kernel to the program at its first instruction.
    cpu.regs.rcx = CODE;
    cpu.regs.r11 = 0x202 | flags::bits::DF;
    assert!(crate::execute::system::return_from_system_call(cpu, true));
    machine
}

/// What a system call and its return change, and the results of the program.
pub(super) fn privileged_state(cpu: &X86_64Vcpu) -> [u64; 14] {
    let (regs, sregs) = (&cpu.regs, &cpu.sregs);
    [
        regs.rip,
        regs.rsp,
        regs.rcx,
        regs.rdx,
        regs.rdi,
        regs.r11,
        regs.rflags,
        u64::from(sregs.cs.selector),
        u64::from(sregs.ss.selector),
        u64::from(sregs.cs.dpl),
        sregs.fs.base,
        sregs.gs.base,
        cpu.kernel_gs_base,
        cpu.insn_count,
    ]
}

/// SWAPGS; ADD EDX, 1; STI; CLI; SWAPGS; SYSRETQ
pub(super) const SYSTEM_RETURN_HANDLER: [u8; 14] = [
    0x0F, 0x01, 0xF8, 0x83, 0xC2, 0x01, 0xFB, 0xFA, 0x0F, 0x01, 0xF8, 0x48, 0x0F, 0x07,
];
/// SWAPGS; MOV RAX, RSP; PUSH 2Bh; PUSH RAX; PUSH R11; PUSH 33h; PUSH RCX;
/// ADD EDX, 1; SWAPGS; IRETQ
pub(super) const INTERRUPT_RETURN_HANDLER: [u8; 22] = [
    0x0F, 0x01, 0xF8, 0x48, 0x89, 0xE0, 0x6A, 0x2B, 0x50, 0x41, 0x53, 0x6A, 0x33, 0x51, 0x83, 0xC2,
    0x01, 0x0F, 0x01, 0xF8, 0x48, 0xCF,
];
/// WRFSBASE RDI; SYSRETQ
pub(super) const THREAD_BASE_HANDLER: [u8; 8] = [0xF3, 0x48, 0x0F, 0xAE, 0xD7, 0x48, 0x0F, 0x07];

/// The CPU changes its privilege level twice in each pass, without the run loop
/// and the interpreter.
#[test]
fn system_calls_and_their_returns_are_part_of_the_chain() {
    let handlers = [
        (&SYSTEM_RETURN_HANDLER[..], 6),
        (&INTERRUPT_RETURN_HANDLER[..], 10),
        (&THREAD_BASE_HANDLER[..], 2),
    ];
    for (handler, instructions) in handlers {
        let pass = USER_PASS + instructions;
        let mut machine = system_calls(1000, handler);
        let mut direct = system_calls(1000, handler);
        let cpu = &mut machine.cpu;
        install(cpu, &[CODE, SYSTEM_RETURN, FUNCTIONS[0]]);
        assert_eq!(privileged_state(cpu), privileged_state(&direct.cpu));

        // The strides end the chain at every instruction, some behind a transfer.
        for stride in (1..3 * pass).chain([40 * pass]) {
            let interpreted = cpu.interpreted;
            let has_region = {
                let key = cpu.jit_cache_key(cpu.regs.rip);
                cpu.jit_cache.get(&key).is_some_and(Option::is_some)
            };
            let retired = if has_region {
                let retired = run_chain(cpu, 128, stride);
                assert!(
                    (stride..stride + instructions).contains(&retired),
                    "{stride}: {retired}"
                );
                assert_eq!(cpu.interpreted, interpreted);
                retired
            } else {
                cpu.step().unwrap();
                1
            };
            for _ in 0..retired {
                direct.cpu.step().unwrap();
            }
            direct.cpu.materialize_flags();
            assert_eq!(
                privileged_state(cpu),
                privileged_state(&direct.cpu),
                "{handler:02X?} {stride}"
            );
        }
    }
}

/// SYSRETQ raises #GP(0) for a return address that is not canonical, and the
/// interpreter delivers it.
#[test]
fn a_faulting_system_return_ends_the_chain_in_front_of_it() {
    // SHL RCX, 32; SYSRETQ
    let mut machine = system_calls(1000, &[0x48, 0xC1, 0xE1, 0x20, 0x48, 0x0F, 0x07]);
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, SYSTEM_RETURN, FUNCTIONS[0]]);
    assert_eq!(run_chain(cpu, 128, u64::MAX), 3);
    assert_eq!(cpu.regs.rip, FUNCTIONS[0] + 4);
    assert_eq!(cpu.regs.rcx, SYSTEM_RETURN << 32);
    assert_eq!(cpu.sregs.cs.selector, 0x10);
    assert!(cpu.step().is_err());
}

/// The interpreter raises the single-step traps behind a return that sets TF.
#[test]
fn a_system_return_that_sets_tf_ends_the_chain() {
    // OR R11, 100h; SYSRETQ
    let handler = [0x49, 0x81, 0xCB, 0, 1, 0, 0, 0x48, 0x0F, 0x07];
    let mut machine = system_calls(1000, &handler);
    let cpu = &mut machine.cpu;
    install(cpu, &[CODE, SYSTEM_RETURN, FUNCTIONS[0]]);
    assert_eq!(run_chain(cpu, 128, u64::MAX), 4);
    assert_eq!(cpu.regs.rip, SYSTEM_RETURN);
    assert_eq!(cpu.sregs.cs.selector, 0x33);
    assert_ne!(cpu.regs.rflags & flags::bits::TF, 0);
}

/// The table has an entry for the function that a store changes through another
/// mapping of its page. The chain ends behind the store, and the run loop removes
/// the entries.
#[test]
fn a_store_to_code_ends_the_chain() {
    let mut machine = calls(Mode::Long, 1000);
    map_alias(&machine, 0);
    // MOVDQU [RSI], XMM0; RET
    machine
        .memory
        .write_slice(&[0xF3, 0x0F, 0x7F, 0x06, 0xC3], GuestAddress(FUNCTIONS[0]))
        .unwrap();
    let cpu = &mut machine.cpu;
    cpu.regs.rsi = TARGET + 0x1000;
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    run_chain(cpu, 128, 2 * PASS);
    let filled = cpu.jit_chain.len();
    assert_eq!(filled, 7);
    while cpu.regs.rip != FUNCTIONS[0] {
        run_chain(cpu, 1, 1);
    }
    cpu.regs.rsi = ALIAS + FUNCTIONS[1];
    let retired = run_chain(cpu, 128, 100 * PASS);
    assert_eq!((retired, cpu.regs.rip), (1, FUNCTIONS[0] + 4));
    assert_eq!(cpu.jit_chain.len(), filled);
    assert!(cpu.mmu.has_smc_dirty());
    cpu.drain_smc();
    assert_eq!(cpu.jit_chain.len(), 0);
}

/// Every pass changes a function that has run before.
#[test]
fn stores_to_code_change_the_next_call() {
    const PASSES: u64 = 2000;
    let mut machine = calls(Mode::Long, PASSES);
    // The first function stores to the immediate of the second one.
    // MOV [RCX + 2], DIL; RET
    let code = [0x40, 0x88, 0x79, 0x02, 0xC3];
    machine
        .memory
        .write_slice(&code, GuestAddress(FUNCTIONS[0]))
        .unwrap();
    run(&mut machine);
    let sum: u64 = (1..=PASSES).map(|pass| pass & 0xFF).sum();
    assert_eq!(machine.cpu.regs.rdx, sum + PASSES * 10_000);
}

/// A callee with x87 instructions follows a caller without them. Native code
/// reaches it through the table, whose entries decide which registers are loaded.
#[test]
fn x87_regions_are_part_of_the_chain() {
    /// Instructions of a pass with two more ones in the first function.
    const X87_PASS: u64 = PASS + 2;
    const PASSES: u64 = 1000;
    const QUARTER: [u8; 10] = [0, 0, 0, 0, 0, 0, 0, 0x80, 0xFD, 0x3F];

    for mode in [Mode::Long, Mode::Protected32] {
        let x87_calls = || {
            let mut machine = calls(mode, PASSES);
            // FLD1; FADDP ST(1), ST(0); FNSTSW AX; RET
            let code = [0xD9, 0xE8, 0xDE, 0xC1, 0xDF, 0xE0, 0xC3];
            machine
                .memory
                .write_slice(&code, GuestAddress(FUNCTIONS[0]))
                .unwrap();
            let fpu = &mut machine.cpu.fpu;
            fpu.st[5] = QUARTER;
            fpu.top = 5;
            fpu.status_word = 5 << 11;
            fpu.restore_abridged_tag_word(1 << 5);
            machine
        };
        let mut machine = x87_calls();
        let cpu = &mut machine.cpu;
        install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
        run_chain(cpu, 128, 2 * X87_PASS);
        assert_eq!(cpu.jit_chain.len(), 7, "{mode:?}");
        // The first region of the next chain has no x87 instruction.
        while cpu.regs.rip != FUNCTIONS[1] {
            run_chain(cpu, 1, 1);
        }
        let retired = run_chain(cpu, 1, 100 * X87_PASS);
        assert!(
            (100 * X87_PASS..102 * X87_PASS).contains(&retired),
            "{mode:?}: {retired}"
        );
        run_chain(cpu, 1, u64::MAX);

        let mut direct = x87_calls();
        while direct.cpu.regs.rip != CODE + 13 {
            direct.cpu.step().unwrap();
        }
        direct.cpu.materialize_flags();
        assert_eq!(state(cpu), state(&direct.cpu), "{mode:?}");
        assert_eq!(cpu.regs.rax, direct.cpu.regs.rax, "{mode:?}");
        let mut differences = Vec::new();
        let expected = &direct.cpu.fpu;
        expected.append_jit_verify_diffs(&cpu.fpu, &mut differences);
        assert!(differences.is_empty(), "{mode:?}: {differences:?}");
        // 1000.25
        let sum = [0, 0, 0, 0, 0, 0, 0x10, 0xFA, 0x08, 0x40];
        assert_eq!(cpu.fpu.st[5], sum, "{mode:?}");
    }
}

/// The first function loads MXCSR, changes the operand for its next call and
/// stores MXCSR. `conversion` is one instruction of 4 bytes that sets EAX.
fn mxcsr_calls(mode: Mode, passes: u64, conversion: [u8; 4]) -> Machine {
    let mut machine = calls(mode, passes);
    let mut code = vec![0x0F, 0xAE, 0x16]; // LDMXCSR [ESI]
    code.extend_from_slice(&conversion);
    code.extend_from_slice(&[0x01, 0xC2]); // ADD EDX, EAX
    code.extend_from_slice(&[0x81, 0x36, 0, 0x20, 0, 0]); // XOR dword [ESI], RC bit 0
    code.extend_from_slice(&[0x0F, 0xAE, 0x5E, 0x08]); // STMXCSR [ESI + 8]
    code.push(0xC3); // RET
    let memory = &machine.memory;
    memory
        .write_slice(&code, GuestAddress(FUNCTIONS[0]))
        .unwrap();
    memory
        .write_obj(0x1F80u32, GuestAddress(MXCSR_OPERAND))
        .unwrap();
    machine.cpu.regs.rsi = MXCSR_OPERAND;
    machine.cpu.regs.rax = 0;
    machine.cpu.regs.xmm[1] = [f64::to_bits(3.5), 0];
    machine
}

/// On another page than the target of the memory-indirect CALL.
const MXCSR_OPERAND: u64 = TARGET + 0x1000;
/// CVTSD2SI EAX, XMM1
const CONVERT: [u8; 4] = [0xF2, 0x0F, 0x2D, 0xC1];
/// MOV EAX, [ESI + 8]
const RELOAD: [u8; 4] = [0x8B, 0x44, 0x26, 0x08];

/// A region goes on behind LDMXCSR, with the new rounding mode, if the masks of
/// the exceptions stay as they are.
#[test]
fn mxcsr_transfers_are_part_of_the_chain() {
    /// Instructions of a pass with four more ones in the first function.
    const MXCSR_PASS: u64 = PASS + 4;

    for mode in [Mode::Long, Mode::Protected32] {
        for conversion in [CONVERT, RELOAD] {
            let case = (mode, conversion);
            let mut machine = mxcsr_calls(mode, 1000, conversion);
            let cpu = &mut machine.cpu;
            install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
            run_chain(cpu, 128, 2 * MXCSR_PASS);
            assert_eq!(cpu.jit_chain.len(), 7, "{case:?}");
            let retired = run_chain(cpu, 1, 100 * MXCSR_PASS);
            assert!(
                (100 * MXCSR_PASS..102 * MXCSR_PASS).contains(&retired),
                "{case:?}: {retired}"
            );
            run_chain(cpu, 1, u64::MAX);

            let mut direct = mxcsr_calls(mode, 1000, conversion);
            while direct.cpu.regs.rip != CODE + 13 {
                direct.cpu.step().unwrap();
            }
            direct.cpu.materialize_flags();
            assert_eq!(state(cpu), state(&direct.cpu), "{case:?}");
            assert_eq!(cpu.mxcsr, direct.cpu.mxcsr, "{case:?}");
            if conversion == CONVERT {
                // 4 with the nearest integer, and 3 below it.
                assert_eq!(cpu.regs.rdx, 1000 * 10_100 + 500 * 7, "{case:?}");
                assert_eq!(cpu.mxcsr & 0x3F, 1 << 5, "{case:?}");
            }
        }
    }
}

/// Other exception masks select other regions. The chain ends behind the
/// instruction as long as there is none.
#[test]
fn a_load_of_other_exception_masks_selects_other_regions() {
    for mode in [Mode::Long, Mode::Protected32] {
        let mut machine = mxcsr_calls(mode, 1000, RELOAD);
        let cpu = &mut machine.cpu;
        install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
        run_chain(cpu, 128, 100 * PASS);
        while cpu.regs.rip != CODE {
            cpu.step().unwrap();
        }
        cpu.materialize_flags();
        let memory = machine.memory.clone();
        let unmasked = 0x1F00u32;
        memory
            .write_obj(unmasked, GuestAddress(MXCSR_OPERAND))
            .unwrap();
        assert_eq!(run_chain(cpu, 128, u64::MAX), 2, "{mode:?}");
        assert_eq!(cpu.regs.rip, FUNCTIONS[0] + 3, "{mode:?}");
        assert_eq!(cpu.mxcsr, unmasked, "{mode:?}");

        while cpu.regs.rip != CODE {
            cpu.step().unwrap();
        }
        cpu.materialize_flags();
        let behind = FUNCTIONS[0] + 3;
        // The first pass is that of an MXCSR with other masks.
        install(
            cpu,
            &[CODE, FUNCTIONS[0], behind, FUNCTIONS[1], FUNCTIONS[2]],
        );
        cpu.mxcsr = 0x1F80;
        let retired = run_chain(cpu, 128, 100 * PASS);
        assert!(retired >= 100 * PASS, "{mode:?}: {retired}");
        assert_eq!(cpu.mxcsr & 0x1F80, unmasked, "{mode:?}");
        // The run loop finds or compiles the other ones.
        run(&mut machine);
        assert_eq!(machine.cpu.regs.rdi as u32, 0, "{mode:?}");
        assert_eq!(machine.cpu.mxcsr & 0x1F80, unmasked, "{mode:?}");
    }
}

/// A callee with vector registers follows a caller without them.
#[test]
fn vector_regions_are_part_of_the_chain() {
    /// Instructions of a pass with two more ones in the first function.
    const VECTOR_PASS: u64 = PASS + 2;

    // PADDQ XMM1, XMM1; ADDSD XMM2, XMM3; ADDSD XMM2, XMM3; RET
    let code = [
        0x66, 0x0F, 0xD4, 0xC9, 0xF2, 0x0F, 0x58, 0xD3, 0xF2, 0x0F, 0x58, 0xD3, 0xC3,
    ];
    let mut machine = calls_with(1000, &code);
    let cpu = &mut machine.cpu;
    let ones = f64::to_bits(1.0);
    cpu.regs.xmm[1] = [1, 1 << 40];
    (cpu.regs.xmm[2], cpu.regs.xmm[3]) = ([0, 5], [ones, 7]);
    let untouched = (cpu.regs.xmm[9], cpu.regs.ymm_high[1], cpu.regs.zmm_high[2]);
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    let region = cpu.jit_cache.get(&cpu.jit_cache_key(FUNCTIONS[0]));
    let region = region.and_then(Option::as_ref).expect("the callee");
    // The callee loads and stores the registers that it names, also on a host with
    // ZMM registers.
    assert!(region.uses_vector);
    assert_eq!(region.has_vector_frame, cfg!(not(windows)));
    let first = run_chain(cpu, 128, 2 * VECTOR_PASS);
    assert_eq!(cpu.jit_chain.len(), 7);
    let second = run_chain(cpu, 1, 10 * VECTOR_PASS);
    assert!(second >= 10 * VECTOR_PASS, "{second}");
    // Finish the pass.
    while cpu.regs.rip != CODE {
        cpu.step().unwrap();
    }
    let passes = 1000 - cpu.regs.rdi;
    assert!(passes * VECTOR_PASS >= first + second);
    assert_eq!(cpu.regs.xmm[1], [1 << passes, 1 << (40 + passes)]);
    assert_eq!(cpu.regs.xmm[2], [f64::to_bits((2 * passes) as f64), 5]);
    let after = (cpu.regs.xmm[9], cpu.regs.ymm_high[1], cpu.regs.zmm_high[2]);
    assert_eq!(after, untouched);
}
