//! Changes of the address space between two runs of an x86-64 CPU, which keeps
//! its translations and its compiled code while nothing has changed.

use std::sync::Arc;

use rax_user_core::mm::{
    AddressSpace, Backing, Mapping, PAGE_SIZE, Perms, SharedObject, SpaceConfig,
};

use super::{AccessFaultKind, CODE, MemoryAccessKind, RESERVED_PHYS, X86Exit, X86UserCpu};

const STACK: u64 = 0x2_0000;
const STORAGE: u64 = 0x10_0000;
const STORED: u64 = STORAGE + 64;
const RW: Perms = Perms::READ.union(Perms::WRITE);
const RX: Perms = Perms::READ.union(Perms::EXEC);

/// Enough to compile the loop and to run the compiled code.
const PASSES: u64 = 4000;

/// The program at [`CODE`], a stack, and two pages at [`STORAGE`]. The first
/// starts with the word 1 and the second with the word 2.
fn space(program: &[u8]) -> AddressSpace {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 47,
        // A shared object takes 2 MiB.
        arena_bytes: 16 << 20,
        reserved_phys: RESERVED_PHYS.to_vec(),
    })
    .unwrap();
    for (address, length, perms) in [
        (CODE, PAGE_SIZE, RX),
        (STACK, PAGE_SIZE, RW),
        (STORAGE, 2 * PAGE_SIZE, RW),
    ] {
        space
            .map(address, length, Mapping::anonymous(perms))
            .unwrap();
    }
    space.write_raw(CODE, program).unwrap();
    for (page, value) in [(STORAGE, 1u32), (STORAGE + PAGE_SIZE, 2)] {
        space.write(page, &value.to_le_bytes()).unwrap();
    }
    space
}

fn word(space: &AddressSpace, address: u64) -> u32 {
    let mut bytes = [0; 4];
    space.read(address, &mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

/// Run the program from its start to its system call or fault.
fn run(cpu: &mut X86UserCpu, passes: u64) -> X86Exit {
    let regs = cpu.vcpu_mut().user_regs_mut();
    regs.rip = CODE;
    regs.rcx = passes;
    regs.rsp = STACK + PAGE_SIZE;
    loop {
        match cpu.run() {
            X86Exit::Yield => {}
            exit => return exit,
        }
    }
}

/// `mov eax, [rdi]; mov [rsi], edx; dec ecx; jnz .-6; syscall`
const LOAD_AND_STORE: [u8; 10] = [0x8B, 0x07, 0x89, 0x16, 0xFF, 0xC9, 0x75, 0xF8, 0x0F, 0x05];

/// Load the first word of [`STORAGE`] and store `value` at [`STORED`].
fn load_and_store(cpu: &mut X86UserCpu, passes: u64, value: u32) -> (X86Exit, u32) {
    let regs = cpu.vcpu_mut().user_regs_mut();
    (regs.rax, regs.rdx) = (0, u64::from(value));
    (regs.rdi, regs.rsi) = (STORAGE, STORED);
    let exit = run(cpu, passes);
    (exit, cpu.vcpu().user_regs().rax as u32)
}

type Change = fn(&AddressSpace);

/// Changes of the page at [`STORAGE`], and the first word of the new page.
const REPLACEMENTS: [(&str, Change, u32); 4] = [
    (
        "discard",
        |space| space.discard(STORAGE, PAGE_SIZE).unwrap(),
        0,
    ),
    (
        "map",
        |space| {
            space
                .map(STORAGE, PAGE_SIZE, Mapping::anonymous(RW))
                .unwrap();
        },
        0,
    ),
    (
        "move",
        |space| {
            let source = STORAGE + PAGE_SIZE;
            space.remap(source, PAGE_SIZE, STORAGE).unwrap();
        },
        2,
    ),
    (
        "write",
        |space| space.write(STORAGE, &3u32.to_le_bytes()).unwrap(),
        3,
    ),
];

/// The next run uses the new page, whether it is native from its first
/// instruction or too short to become native.
#[test]
fn the_next_run_uses_pages_that_were_replaced() {
    for (name, replace, first_word) in REPLACEMENTS {
        for passes in [1, PASSES] {
            let label = format!("{name}, {passes} passes");
            let space = space(&LOAD_AND_STORE);
            let mut cpu = X86UserCpu::new(&space);
            for value in [10, 11] {
                let (exit, loaded) = load_and_store(&mut cpu, PASSES, value);
                assert!(matches!(exit, X86Exit::Syscall { .. }), "{label}: {exit:?}");
                assert_eq!((loaded, word(&space, STORED)), (1, value), "{label}");
            }
            replace(&space);
            let (exit, loaded) = load_and_store(&mut cpu, passes, 12);
            assert!(matches!(exit, X86Exit::Syscall { .. }), "{label}: {exit:?}");
            assert_eq!((loaded, word(&space, STORED)), (first_word, 12), "{label}");
        }
    }
}

/// An access that the page no longer permits faults at its instruction, and the
/// page keeps its contents.
#[test]
fn the_next_run_respects_lost_permissions() {
    let changes: [(&str, Change, u64, MemoryAccessKind, AccessFaultKind); 3] = [
        (
            "no write access",
            |space| space.protect(STORAGE, PAGE_SIZE, Perms::READ).unwrap(),
            STORED,
            MemoryAccessKind::Write,
            AccessFaultKind::Permission,
        ),
        (
            "no access",
            |space| space.protect(STORAGE, PAGE_SIZE, Perms::empty()).unwrap(),
            STORAGE,
            MemoryAccessKind::Read,
            AccessFaultKind::Permission,
        ),
        (
            "unmap",
            |space| space.unmap(STORAGE, PAGE_SIZE).unwrap(),
            STORAGE,
            MemoryAccessKind::Read,
            AccessFaultKind::Unmapped,
        ),
    ];
    for (name, change, address, access, kind) in changes {
        let space = space(&LOAD_AND_STORE);
        let mut cpu = X86UserCpu::new(&space);
        let (exit, _) = load_and_store(&mut cpu, PASSES, 10);
        assert!(matches!(exit, X86Exit::Syscall { .. }), "{name}: {exit:?}");
        change(&space);
        let (exit, _) = load_and_store(&mut cpu, PASSES, 11);
        let X86Exit::Fault(fault) = exit else {
            panic!("{name}: {exit:?}");
        };
        let pc = match access {
            MemoryAccessKind::Write => CODE + 2,
            _ => CODE,
        };
        assert_eq!(
            (fault.addr, fault.access, fault.kind, fault.pc),
            (address, access, kind, pc),
            "{name}"
        );
        assert_eq!(cpu.vcpu().user_regs().rcx, PASSES, "{name}");
        if access == MemoryAccessKind::Write {
            assert_eq!(word(&space, STORED), 10, "{name}");
        }
    }
}

/// `call rbx; dec ecx; jnz .-4; syscall`
const CALL_LOOP: [u8; 8] = [0xFF, 0xD3, 0xFF, 0xC9, 0x75, 0xFA, 0x0F, 0x05];

/// `add eax, step; ret`
const fn function(step: u8) -> [u8; 4] {
    [0x83, 0xC0, step, 0xC3]
}

/// Call the function at [`STORAGE`] in a loop.
fn call_function(cpu: &mut X86UserCpu) -> (X86Exit, u64) {
    let regs = cpu.vcpu_mut().user_regs_mut();
    (regs.rax, regs.rbx) = (0, STORAGE);
    let exit = run(cpu, PASSES);
    (exit, cpu.vcpu().user_regs().rax / PASSES)
}

fn assert_step(cpu: &mut X86UserCpu, step: u64, label: &str) {
    let (exit, result) = call_function(cpu);
    assert!(matches!(exit, X86Exit::Syscall { .. }), "{label}: {exit:?}");
    assert_eq!(result, step, "{label}");
}

/// A debugger, a loader or a system call of another thread changes the code.
#[test]
fn the_next_run_executes_the_current_instructions() {
    let space = space(&CALL_LOOP);
    space.write_raw(STORAGE, &function(1)).unwrap();
    space.write_raw(STORAGE + PAGE_SIZE, &function(4)).unwrap();
    space.protect(STORAGE, 2 * PAGE_SIZE, RX).unwrap();
    let mut cpu = X86UserCpu::new(&space);
    assert_step(&mut cpu, 1, "first");
    assert_step(&mut cpu, 1, "again");
    space.write_raw(STORAGE, &function(2)).unwrap();
    assert_step(&mut cpu, 2, "written by the host");
    space.protect(STORAGE, PAGE_SIZE, RW).unwrap();
    space.write(STORAGE, &function(3)).unwrap();
    space.protect(STORAGE, PAGE_SIZE, RX).unwrap();
    assert_step(&mut cpu, 3, "written without execution permission");
    space
        .remap(STORAGE + PAGE_SIZE, PAGE_SIZE, STORAGE)
        .unwrap();
    assert_step(&mut cpu, 4, "moved");

    let changes: [(Change, AccessFaultKind); 2] = [
        (
            |space| space.protect(STORAGE, PAGE_SIZE, RW).unwrap(),
            AccessFaultKind::Permission,
        ),
        (
            |space| space.unmap(STORAGE, PAGE_SIZE).unwrap(),
            AccessFaultKind::Unmapped,
        ),
    ];
    for (change, kind) in changes {
        change(&space);
        let (exit, _) = call_function(&mut cpu);
        let X86Exit::Fault(fault) = exit else {
            panic!("{kind:?}: {exit:?}");
        };
        assert_eq!(
            (fault.addr, fault.access, fault.kind),
            (STORAGE, MemoryAccessKind::Fetch, kind)
        );
    }
}

/// Nothing reports a change of the shared object through another mapping.
#[test]
fn the_next_run_executes_instructions_that_changed_in_a_shared_object() {
    const WRITABLE: u64 = STORAGE + 0x10_0000;
    let space = space(&CALL_LOOP);
    let object = Arc::new(SharedObject::anonymous(PAGE_SIZE).unwrap());
    let map = |address: u64, perms: Perms| {
        let mapping = Mapping {
            backing: Backing::Shared {
                object: object.clone(),
                offset: 0,
            },
            shared: true,
            ..Mapping::anonymous(perms)
        };
        space.map(address, PAGE_SIZE, mapping).unwrap();
    };
    map(WRITABLE, RW);
    space.write(WRITABLE, &function(1)).unwrap();
    map(STORAGE, RX);
    let mut cpu = X86UserCpu::new(&space);
    assert_step(&mut cpu, 1, "first");
    let mappings = space.mapping_epoch();
    for step in [2, 3] {
        space.write(WRITABLE, &function(step)).unwrap();
        assert_step(&mut cpu, u64::from(step), "written elsewhere");
    }
    assert_eq!(space.mapping_epoch(), mappings);
}
