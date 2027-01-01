//! AArch64 threads of one process that run at the same time, and changes of
//! memory that a thread has used.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use rax_model_arm::common::cpu::ArmCpu;
use rax_user_core::mm::{
    AddressSpace, Backing, Mapping, PAGE_SIZE, Perms, SharedObject, SpaceConfig,
};

use super::{A64_SVC_0, A64Exit, A64UserCpu, CODE, words};

const STORAGE: u64 = 0x10_0000;
const RW: Perms = Perms::READ.union(Perms::WRITE);
const RX: Perms = Perms::READ.union(Perms::EXEC);

const LDR_W5_X13: u32 = 0xb940_01a5;
const LDR_W7_X16: u32 = 0xb940_0207;
const STR_W7_X16: u32 = 0xb900_0207;
const STR_WZR_X14: u32 = 0xb900_01df;
const DMB_ISH: u32 = 0xd503_3bbf;
const ADD_X0_1: u32 = 0x9100_0400;
const ADD_X0_2: u32 = 0x9100_0800;
const RET: u32 = 0xd65f_03c0;
const BLR_X9: u32 = 0xd63f_0120;

fn space(program: &[u32], pages: u64) -> AddressSpace {
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: 16 << 20,
        reserved_phys: Vec::new(),
    })
    .unwrap();
    space.map(CODE, PAGE_SIZE, Mapping::anonymous(RX)).unwrap();
    space.write_raw(CODE, &words(program)).unwrap();
    space
        .map(STORAGE, pages * PAGE_SIZE, Mapping::anonymous(RW))
        .unwrap();
    space
}

fn thread(space: &AddressSpace) -> A64UserCpu {
    let mut cpu = A64UserCpu::new(space);
    cpu.core_mut().set_pc(CODE);
    cpu
}

fn word(space: &AddressSpace, address: u64) -> u32 {
    let mut bytes = [0; 4];
    space.read(address, &mut bytes).unwrap();
    u32::from_le_bytes(bytes)
}

/// Threads take a lock with an exclusive pair and release it with an ordinary
/// store. A reserved word shares the page of the lock-protected counter.
#[test]
fn ordinary_stores_of_parallel_threads_are_not_lost() {
    const THREADS: u64 = 3;
    const ROUNDS: u64 = 3000;
    const PRIVATE: u64 = 2;
    let (lock, protected) = (STORAGE, STORAGE + PAGE_SIZE);
    let reserved = protected + 128;
    let program = [
        0x885f_fda5, // ldaxr w5, [x13]
        0x35ff_ffe5, // cbnz w5, .-4
        0x8806_7dae, // stxr w6, w14, [x13]
        0x35ff_ffa6, // cbnz w6, .-12
        LDR_W7_X16,
        0x1100_04e7, // add w7, w7, #1
        STR_W7_X16,
        DMB_ISH,
        0xb900_01bf, // str wzr, [x13]
        0x885f_7e68, // ldxr w8, [x19]
        0x1100_0508, // add w8, w8, #1
        0x8809_fe68, // stlxr w9, w8, [x19]
        0x35ff_ffa9, // cbnz w9, .-12
        0xb940_0228, // ldr w8, [x17]
        0x1100_0508, // add w8, w8, #1
        0xb900_0228, // str w8, [x17]
        0xf100_058c, // subs x12, x12, #1
        0x54ff_fde1, // b.ne .-68
        A64_SVC_0,
    ];
    let space = space(&program, PRIVATE + THREADS);
    let private_page = |id: u64| STORAGE + (PRIVATE + id) * PAGE_SIZE;
    std::thread::scope(|scope| {
        for id in 0..THREADS {
            let space = &space;
            let mut cpu = thread(space);
            for (register, value) in [
                (12, ROUNDS),
                (13, lock),
                (14, 1),
                (16, protected),
                (17, private_page(id)),
                (19, reserved),
            ] {
                cpu.core_mut().set_x(register, value);
            }
            let participant = space.ebr_domain().register();
            scope.spawn(move || {
                loop {
                    let _pin = participant.pin();
                    match cpu.run(10_000) {
                        A64Exit::Yield => {}
                        exit => {
                            let pc = CODE + 4 * (program.len() as u64 - 1);
                            assert_eq!(exit, A64Exit::Svc { imm: 0, pc });
                            break;
                        }
                    }
                }
            });
        }
    });
    let total = (THREADS * ROUNDS) as u32;
    assert_eq!(
        (word(&space, protected), word(&space, reserved)),
        (total, total)
    );
    for id in 0..THREADS {
        assert_eq!(word(&space, private_page(id)), ROUNDS as u32, "thread {id}");
    }
}

/// Threads take the first element of a list and put it back. The next element is read
/// between the load-exclusive and the store-exclusive, so a store-exclusive that ignores a
/// store of the same address gives an element to two threads.
#[test]
fn an_element_of_a_list_has_one_owner() {
    const THREADS: u64 = 3;
    const ELEMENTS: u64 = 4;
    const ROUNDS: u64 = if cfg!(feature = "smir-jit") {
        30_000
    } else {
        3000
    };
    let program = [
        0xc85f_fda5, // ldaxr x5, [x13]
        0xb4ff_ffe5, // cbz x5, .-4
        0xf940_00a6, // ldr x6, [x5]
        0xc807_7da6, // stxr w7, x6, [x13]
        0x35ff_ff87, // cbnz w7, .-16
        0xb940_08a8, // ldr w8, [x5, #8]
        0x1100_0508, // add w8, w8, #1
        0xb900_08a8, // str w8, [x5, #8]
        0xc85f_7da6, // ldxr x6, [x13]
        0xf900_00a6, // str x6, [x5]
        0xc807_fda5, // stlxr w7, x5, [x13]
        0x35ff_ffa7, // cbnz w7, .-12
        0xf100_058c, // subs x12, x12, #1
        0x54ff_fe61, // b.ne .-52
        A64_SVC_0,
    ];
    let space = space(&program, 2);
    let pointer = |address: u64| {
        let mut bytes = [0; 8];
        space.read(address, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    };
    let element = |index: u64| match index {
        ELEMENTS => 0,
        _ => STORAGE + PAGE_SIZE + 192 * index,
    };
    space.write(STORAGE, &element(0).to_le_bytes()).unwrap();
    for index in 0..ELEMENTS {
        let next = element(index + 1).to_le_bytes();
        space.write(element(index), &next).unwrap();
    }
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            let mut cpu = thread(&space);
            cpu.core_mut().set_x(12, ROUNDS);
            cpu.core_mut().set_x(13, STORAGE);
            let participant = space.ebr_domain().register();
            scope.spawn(move || {
                // A list with a loop can make the threads run forever.
                let exit = (0..ROUNDS).find_map(|_| {
                    let _pin = participant.pin();
                    let exit = cpu.run(10_000);
                    (exit != A64Exit::Yield).then_some(exit)
                });
                let pc = CODE + 4 * (program.len() as u64 - 1);
                assert_eq!(exit, Some(A64Exit::Svc { imm: 0, pc }));
            });
        }
    });
    let mut elements = Vec::new();
    let mut next = pointer(STORAGE);
    while next != 0 && elements.len() <= ELEMENTS as usize {
        elements.push(next);
        next = pointer(next);
    }
    elements.sort_unstable();
    let expected: Vec<_> = (0..ELEMENTS).map(element).collect();
    assert_eq!(elements, expected, "elements of the list");
    let uses = elements.iter().map(|&element| word(&space, element + 8));
    assert_eq!(u64::from(uses.sum::<u32>()), THREADS * ROUNDS, "uses");
}

/// Changes of the page at [`STORAGE`], which starts with the word 1. The page
/// that replaces it starts with 0.
fn replacements() -> [(&'static str, fn(&AddressSpace)); 5] {
    [
        ("discard", |space| {
            space.discard(STORAGE, PAGE_SIZE).unwrap()
        }),
        ("map", |space| {
            let mapping = Mapping::anonymous(RW);
            space.map(STORAGE, PAGE_SIZE, mapping).unwrap();
        }),
        ("move", |space| {
            let source = STORAGE + PAGE_SIZE;
            space.remap(source, PAGE_SIZE, STORAGE).unwrap();
        }),
        ("remove write access", |space| {
            space.protect(STORAGE, PAGE_SIZE, Perms::READ).unwrap();
        }),
        ("unmap", |space| space.unmap(STORAGE, PAGE_SIZE).unwrap()),
    ]
}

/// A thread that stays in one run uses the new page, and so does the next run
/// of a thread that keeps its host pointers. The thread that replaces the page
/// has a CPU as well: `RAX_JIT_VERIFY` compares a run only while no other CPU
/// can change the memory.
#[test]
fn threads_notice_replaced_pages() {
    // Loads and stores until the first word is zero.
    let program = [LDR_W5_X13, STR_WZR_X14, 0x35ff_ffc5, A64_SVC_0]; // cbnz w5, .-8
    let stored = STORAGE + 64;
    let finished = A64Exit::Svc {
        imm: 0,
        pc: CODE + 12,
    };
    for (name, replace) in replacements() {
        for while_running in [false, true] {
            let space = space(&program, 2);
            space.write(STORAGE, &1u32.to_le_bytes()).unwrap();
            space
                .write(STORAGE + PAGE_SIZE, &0u32.to_le_bytes())
                .unwrap();
            let mut cpu = thread(&space);
            let _caller = thread(&space);
            cpu.core_mut().set_x(13, STORAGE);
            cpu.core_mut().set_x(14, stored);
            let participant = space.ebr_domain().register();
            let is_running = AtomicBool::new(false);
            let exit = std::thread::scope(|scope| {
                let runner = scope.spawn(|| {
                    for _ in 0..10 {
                        let _pin = participant.pin();
                        assert_eq!(cpu.run(10_000), A64Exit::Yield);
                    }
                    if !while_running {
                        replace(&space);
                    }
                    is_running.store(true, Ordering::Release);
                    let _pin = participant.pin();
                    // Native code needs some seconds for this budget.
                    cpu.run(1 << 34)
                });
                while !is_running.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                if while_running {
                    std::thread::sleep(Duration::from_millis(20));
                    replace(&space);
                }
                runner.join().unwrap()
            });
            match (name, exit) {
                ("remove write access", A64Exit::Fault(fault)) => {
                    assert_eq!(fault.addr, stored, "{name}, {while_running}");
                }
                ("unmap", A64Exit::Fault(fault)) => {
                    let page = fault.addr & !(PAGE_SIZE - 1);
                    assert_eq!(page, STORAGE, "{name}, {while_running}");
                }
                (_, exit) => assert_eq!(exit, finished, "{name}, {while_running}"),
            }
        }
    }
}

/// Calls a function in another page often enough to compile it.
fn call_function(cpu: &mut A64UserCpu, function: u64) -> u64 {
    const CALLS: u64 = 4000;
    cpu.core_mut().set_pc(CODE);
    cpu.core_mut().set_x(0, 0);
    cpu.core_mut().set_x(9, function);
    cpu.core_mut().set_x(12, CALLS);
    while cpu.run(1000) == A64Exit::Yield {}
    assert_eq!(cpu.pc(), CODE + 16);
    assert_eq!(cpu.core().get_x(12), 0);
    cpu.core().get_x(0) / CALLS
}

const CALL_LOOP: [u32; 4] = [
    BLR_X9,
    0xf100_058c, // subs x12, x12, #1
    0x54ff_ffc1, // b.ne .-8
    A64_SVC_0,
];

/// The host writes the new instruction, as a debugger, a loader or a system
/// call of another thread does.
#[test]
fn a_thread_that_keeps_its_code_runs_changed_instructions() {
    let space = space(&CALL_LOOP, 1);
    space.write_raw(STORAGE, &words(&[ADD_X0_1, RET])).unwrap();
    space.protect(STORAGE, PAGE_SIZE, RX).unwrap();
    let mut cpu = thread(&space);
    assert_eq!(call_function(&mut cpu, STORAGE), 1);
    space.write_raw(STORAGE, &words(&[ADD_X0_2])).unwrap();
    assert_eq!(call_function(&mut cpu, STORAGE), 2);
    // A mapping without execution permission in between.
    space.protect(STORAGE, PAGE_SIZE, RW).unwrap();
    space.write(STORAGE, &words(&[ADD_X0_1])).unwrap();
    space.protect(STORAGE, PAGE_SIZE, RX).unwrap();
    assert_eq!(call_function(&mut cpu, STORAGE), 1);
}

/// The threads of a process share native code, but each notices for itself that
/// the instructions have changed.
#[test]
fn a_cloned_thread_runs_the_current_instructions() {
    let space = space(&CALL_LOOP, 1);
    space.write_raw(STORAGE, &words(&[ADD_X0_1, RET])).unwrap();
    space.protect(STORAGE, PAGE_SIZE, RX).unwrap();
    let mut first = thread(&space);
    assert_eq!(call_function(&mut first, STORAGE), 1);
    let mut second = first.clone_thread();
    assert_eq!(call_function(&mut second, STORAGE), 1);
    space.write_raw(STORAGE, &words(&[ADD_X0_2])).unwrap();
    assert_eq!(call_function(&mut first, STORAGE), 2);
    let mut third = second.clone_thread();
    for cpu in [&mut second, &mut third] {
        assert_eq!(call_function(cpu, STORAGE), 2);
    }
    // The CPU of a fork child gives the code up.
    second.discard_native_code();
    space.write_raw(STORAGE, &words(&[ADD_X0_1])).unwrap();
    for cpu in [&mut first, &mut second, &mut third] {
        assert_eq!(call_function(cpu, STORAGE), 1);
    }
}

/// Nothing reports a change of the shared object through another mapping.
#[test]
fn a_thread_runs_instructions_that_changed_in_a_shared_object() {
    const WRITABLE: u64 = STORAGE + 0x10_0000;
    let space = space(&CALL_LOOP, 1);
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
    assert!(!space.has_shared_code());
    space.write(WRITABLE, &words(&[ADD_X0_1, RET])).unwrap();
    map(STORAGE, RX);
    assert!(space.has_shared_code());
    let mut cpu = thread(&space);
    assert_eq!(call_function(&mut cpu, STORAGE), 1);
    space.write(WRITABLE, &words(&[ADD_X0_2])).unwrap();
    assert_eq!(call_function(&mut cpu, STORAGE), 2);
}
