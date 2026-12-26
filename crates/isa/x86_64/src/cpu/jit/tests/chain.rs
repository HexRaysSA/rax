//! Regions that follow one another without the run loop.

use std::sync::Arc;

use rax_contracts::{VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

use super::census::machine::{Machine, Mode};
use super::*;

/// The loop and, behind it, the operand of its memory-indirect CALL.
const CODE: u64 = 0x10_0000;
const TARGET: u64 = 0x20_0000;
const FUNCTIONS: [u64; 3] = [CODE + 0x1000, CODE + 0x2000, CODE + 0x3000];
const HLT: u8 = 0xF4;
/// Guest PCs behind the three CALLs of [`calls`].
const RETURNS: [u64; 3] = [CODE + 5, CODE + 7, CODE + 9];
/// Instructions of one pass through [`calls`].
const PASS: u64 = 11;

/// A loop that calls one function directly, one through a register and one
/// through memory, `passes` times.
fn calls(mode: Mode, passes: u64) -> Machine {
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
    // Regions of a CPU with APX return to the run loop.
    machine.cpu.set_apx_enabled(false);
    machine.cpu.set_jit_chained_calls(true);
    let regs = &mut machine.cpu.regs;
    (regs.rip, regs.rbx, regs.rcx) = (CODE, TARGET, FUNCTIONS[1]);
    (regs.rdx, regs.rdi) = (0, passes);
    machine
}

/// Compile the regions at `entries` and continue at the old RIP.
fn install(cpu: &mut X86_64Vcpu, entries: &[u64]) {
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
fn run_chain(cpu: &mut X86_64Vcpu, max_hops: usize, stride: u64) -> u64 {
    let (rip, before) = (cpu.regs.rip, cpu.insn_count);
    let key = cpu.jit_cache_key(rip);
    let region = cpu.jit_cache.get(&key).cloned().flatten();
    let region = region.unwrap_or_else(|| panic!("no region at {rip:#x}"));
    assert!(cpu.jit_source_pages_accessible(&region));
    let mut batch = 0;
    cpu.jit_run_fast_chain(&region, rip, key.1, &mut batch, max_hops, stride)
        .expect("nothing records this CPU");
    let retired = cpu.insn_count - before;
    assert_eq!(batch, retired);
    retired
}

/// Run until the guest halts.
fn run(machine: &mut Machine) {
    while !machine.cpu.halted {
        // The run loop also returns `Hlt` at the end of a time slice.
        let exit = machine.cpu.run().unwrap();
        assert!(matches!(exit, VcpuExit::Hlt), "{exit:?}");
    }
}

fn state(cpu: &X86_64Vcpu) -> [u64; 6] {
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
    assert!(machine.cpu.jit_select_chain(tag));
    assert_eq!(machine.cpu.jit_chain.len(), filled);

    // The code is not in the other page.
    map_alias(&machine, 0x20_0000);
    machine.cpu.mmu.flush_tlb();
    assert!(machine.cpu.jit_select_chain(tag));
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
        assert!(cpu.jit_select_chain(tag));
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

/// Instructions of the user program of [`system_calls`] in one pass.
const USER_PASS: u64 = 4;
/// Its instruction behind SYSCALL.
const SYSTEM_RETURN: u64 = CODE + 4;

/// A program at CPL 3 that makes `passes` system calls. `handler` is the code of
/// the kernel.
fn system_calls(passes: u64, handler: &[u8]) -> Machine {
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
fn privileged_state(cpu: &X86_64Vcpu) -> [u64; 13] {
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
        sregs.gs.base,
        cpu.kernel_gs_base,
        cpu.insn_count,
    ]
}

/// SWAPGS; ADD EDX, 1; STI; CLI; SWAPGS; SYSRETQ
const SYSTEM_RETURN_HANDLER: [u8; 14] = [
    0x0F, 0x01, 0xF8, 0x83, 0xC2, 0x01, 0xFB, 0xFA, 0x0F, 0x01, 0xF8, 0x48, 0x0F, 0x07,
];
/// SWAPGS; MOV RAX, RSP; PUSH 2Bh; PUSH RAX; PUSH R11; PUSH 33h; PUSH RCX;
/// ADD EDX, 1; SWAPGS; IRETQ
const INTERRUPT_RETURN_HANDLER: [u8; 22] = [
    0x0F, 0x01, 0xF8, 0x48, 0x89, 0xE0, 0x6A, 0x2B, 0x50, 0x41, 0x53, 0x6A, 0x33, 0x51, 0x83, 0xC2,
    0x01, 0x0F, 0x01, 0xF8, 0x48, 0xCF,
];

/// The CPU changes its privilege level twice in each pass, without the run loop
/// and the interpreter.
#[test]
fn system_calls_and_their_returns_are_part_of_the_chain() {
    let handlers = [
        (&SYSTEM_RETURN_HANDLER[..], 6),
        (&INTERRUPT_RETURN_HANDLER[..], 10),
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

/// The table has an entry for the function that a store changes. Native code
/// executes the store, because its address is in another mapping of the page.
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
    // MOVDQU and RET
    assert_eq!((retired, cpu.regs.rip), (2, RETURNS[0]));
    assert!(cpu.mmu.has_smc_dirty());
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

/// A callee with vector registers follows a caller without them.
#[test]
fn vector_regions_are_part_of_the_chain() {
    /// Instructions of a pass with two more ones in the first function.
    const VECTOR_PASS: u64 = PASS + 2;

    let mut machine = calls(Mode::Long, 1000);
    // PADDQ XMM1, XMM1; ADDSD XMM2, XMM3; ADDSD XMM2, XMM3; RET
    let code = [
        0x66, 0x0F, 0xD4, 0xC9, 0xF2, 0x0F, 0x58, 0xD3, 0xF2, 0x0F, 0x58, 0xD3, 0xC3,
    ];
    machine
        .memory
        .write_slice(&code, GuestAddress(FUNCTIONS[0]))
        .unwrap();
    let cpu = &mut machine.cpu;
    let ones = f64::to_bits(1.0);
    cpu.regs.xmm[1] = [1, 1 << 40];
    (cpu.regs.xmm[2], cpu.regs.xmm[3]) = ([0, 5], [ones, 7]);
    let untouched = (cpu.regs.xmm[9], cpu.regs.ymm_high[1], cpu.regs.zmm_high[2]);
    install(cpu, &[CODE, FUNCTIONS[0], FUNCTIONS[1], FUNCTIONS[2]]);
    // Without an entry for ZMM registers, Rust enters the callee.
    let is_known = !std::is_x86_feature_detected!("avx512f");
    let region = cpu.jit_cache.get(&cpu.jit_cache_key(FUNCTIONS[0]));
    let region = region.and_then(Option::as_ref).expect("the callee");
    // The callee loads and stores the registers that it names.
    assert!(region.uses_vector);
    assert_eq!(region.has_vector_frame, is_known && cfg!(not(windows)));
    let first = run_chain(cpu, 128, 2 * VECTOR_PASS);
    assert_eq!(cpu.jit_chain.len(), 6 + usize::from(is_known));
    if !is_known {
        return;
    }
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
