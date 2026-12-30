//! What a recording tells about the CPUs of a machine apart from their
//! instructions.
//!
//! The encodings are those of LLVM 23. Each program tells where in it something
//! happens, so the tests do not depend on what RAX says about it.

use rax::config::{ArchKind, ThreadingMode};
use rax::vm::timing::ClockMode;
use rax_record::system::{Cause, Change, Exception, SystemEvent, Tables};

use super::guests::{self, Guest, image, words};
use super::recorded::Recorded;
use super::{Run, lock};

/// Makes the local interrupt controller accessible, whose addresses the first
/// tables do not map.
const MAP_CONTROLLER: [u8; 20] = [
    0x0f, 0x20, 0xd8, // 00: mov %cr3, %rax
    0x48, 0x8b, 0x00, // 03: mov (%rax), %rax
    0x25, 0x00, 0xf0, 0xff, 0xff, // 06: and $0xfffff000, %eax
    0xb9, 0x83, 0x00, 0x00, 0xc0, // 0b: mov $0xc0000083, %ecx
    0x48, 0x89, 0x48, 0x18, // 10: mov %rcx, 0x18(%rax)
];

/// Starts the second CPU, which halts, and sends it another INIT.
fn x86_64() -> Guest {
    #[rustfmt::skip]
    let code = &[
        0xbf, 0x00, 0x00, 0x07, 0x00,       // 14: mov $0x70000, %edi
        0xc7, 0x07, 0xf4, 0xeb, 0xfd, 0x00, // 19: movl $0xfdebf4, (%rdi): hlt; jmp 70000
        0xb8, 0x00, 0x03, 0xe0, 0xfe,       // 1f: mov $0xfee00300, %eax
        0xc7, 0x00, 0x00, 0x45, 0x0c, 0x00, // 24: movl $0xc4500, (%rax): INIT
        0xc7, 0x00, 0x70, 0x06, 0x0c, 0x00, // 2a: movl $0xc0670, (%rax): start at 70000
        0xb9, 0x00, 0x00, 0x01, 0x00,       // 30: mov $0x10000, %ecx
        0xff, 0xc9,                         // 35: dec %ecx
        0x75, 0xfc,                         // 37: jnz 35
        0xc7, 0x00, 0x00, 0x45, 0x0c, 0x00, // 39: movl $0xc4500, (%rax): INIT
        0xb9, 0x00, 0x00, 0x01, 0x00,       // 3f: mov $0x10000, %ecx
        0xff, 0xc9,                         // 44: dec %ecx
        0x75, 0xfc,                         // 46: jnz 44
        0x66, 0xba, 0x04, 0x06,             // 48: mov $0x604, %dx
        0x66, 0xb8, 0x00, 0x20,             // 4c: mov $0x2000, %ax
        0x66, 0xef,                         // 50: out %ax, %dx
        0xf4,                               // 52: hlt
    ];
    let image = image(&[(0, &MAP_CONTROLLER), (0x14, code)]);
    let mut guest = Guest::new("x86-64 CPUs", ArchKind::X86_64, 0x100_0000, image);
    guest.options.vcpus = Some(2);
    guest
}

/// Starts the second CPU, which stops itself.
fn aarch64() -> Guest {
    let start = words(&[
        0xd280_0060, // 00: mov x0, #3
        0xf2b8_8000, // 04: movk x0, #0xc400, lsl #16
        0xd280_0021, // 08: mov x1, #1
        0x1000_01a2, // 0c: adr x2, 40
        0xd280_0003, // 10: mov x3, #0
        0xd400_0002, // 14: hvc #0
        0xd288_0004, // 18: mov x4, #0x4000
        0xf100_0484, // 1c: subs x4, x4, #1
        0x54ff_ffe1, // 20: b.ne 1c
        0x52b0_8000, // 24: mov w0, #0x84000000
        0x7280_0100, // 28: movk w0, #8
        0xd400_0002, // 2c: hvc #0
        0x1400_0000, // 30: b 30
    ]);
    let second = words(&[
        0x52b0_8000, // 40: mov w0, #0x84000000
        0x7280_0040, // 44: movk w0, #2
        0xd400_0002, // 48: hvc #0
        0x1400_0000, // 4c: b 4c
    ]);
    let image = image(&[(0, &start), (0x40, &second)]);
    let mut guest = Guest::new("aarch64 CPUs", ArchKind::Aarch64, 0x4000_0000, image);
    guest.options.vcpus = Some(2);
    guest
}

/// The second hart stops, and the first one starts it again. Both use the
/// firmware that RAX provides, from supervisor mode.
fn riscv() -> Guest {
    let image = words(&[
        0x0000_0297, // 00: auipc t0, 0
        0x0202_8293, // 04: addi t0, t0, 0x20
        0x3412_9073, // 08: csrw mepc, t0
        0x0000_12b7, // 0c: lui t0, 1
        0x8002_829b, // 10: addiw t0, t0, -0x800
        0x3002_9073, // 14: csrw mstatus, t0
        0xf140_2473, // 18: csrr s0, mhartid
        0x3020_0073, // 1c: mret
        0x0048_58b7, // 20: lui a7, 0x485
        0x34d8_8893, // 24: addi a7, a7, 0x34d
        0x0404_1c63, // 28: bnez s0, 80
        0x0020_0813, // 2c: li a6, 2
        0x0010_0513, // 30: li a0, 1
        0x0000_0073, // 34: ecall
        0x0010_0293, // 38: li t0, 1
        0xfe55_98e3, // 3c: bne a1, t0, 2c
        0x0000_0813, // 40: li a6, 0
        0x0010_0513, // 44: li a0, 1
        0x0000_0597, // 48: auipc a1, 0
        0x0385_8593, // 4c: addi a1, a1, 0x38
        0x0000_0073, // 50: ecall
        0x0020_0813, // 54: li a6, 2
        0x0010_0513, // 58: li a0, 1
        0x0000_0073, // 5c: ecall
        0x0010_0293, // 60: li t0, 1
        0xfe55_98e3, // 64: bne a1, t0, 54
        0x5352_58b7, // 68: lui a7, 0x53525
        0x3548_8893, // 6c: addi a7, a7, 0x354
        0x0000_0813, // 70: li a6, 0
        0x0000_0513, // 74: li a0, 0
        0x0000_0593, // 78: li a1, 0
        0x0000_0073, // 7c: ecall
        0x0010_0813, // 80: li a6, 1
        0x0048_58b7, // 84: lui a7, 0x485
        0x34d8_8893, // 88: addi a7, a7, 0x34d
        0x0000_0073, // 8c: ecall
    ]);
    let mut guest = Guest::new("riscv64 harts", ArchKind::Riscv64, 0x1000, image);
    guest.file = guests::elf(&guest);
    guest.options.vcpus = Some(2);
    guest
}

/// Copies the first table of its address space and uses the copy, then sends an
/// interrupt to itself.
fn interrupt() -> Guest {
    #[rustfmt::skip]
    let code = &[
        0x0f, 0x20, 0xde,                         // 14: mov %cr3, %rsi
        0xbf, 0x00, 0x30, 0x00, 0x01,             // 17: mov $0x1003000, %edi
        0xb9, 0x00, 0x02, 0x00, 0x00,             // 1c: mov $512, %ecx
        0xf3, 0x48, 0xa5,                         // 21: rep movsq
        0xb8, 0x00, 0x30, 0x00, 0x01,             // 24: mov $0x1003000, %eax
        0x0f, 0x22, 0xd8,                         // 29: mov %rax, %cr3
        0xbc, 0x00, 0x20, 0x00, 0x01,             // 2c: mov $0x1002000, %esp
        0x0f, 0x01, 0x1d, 0x58, 0x00, 0x00, 0x00, // 31: lidt 90
        0xb8, 0xf0, 0x00, 0xe0, 0xfe,             // 38: mov $0xfee000f0, %eax
        0xc7, 0x00, 0xff, 0x01, 0x00, 0x00,       // 3d: movl $0x1ff, (%rax)
        0xfb,                                     // 43: sti
        0xb8, 0x00, 0x03, 0xe0, 0xfe,             // 44: mov $0xfee00300, %eax
        0xc7, 0x00, 0x30, 0x40, 0x04, 0x00,       // 49: movl $0x44030, (%rax)
        0xb9, 0x00, 0x00, 0x01, 0x00,             // 4f: mov $0x10000, %ecx
        0xff, 0xc9,                               // 54: dec %ecx
        0x75, 0xfc,                               // 56: jnz 54
        0x66, 0xba, 0x04, 0x06,                   // 58: mov $0x604, %dx
        0x66, 0xb8, 0x00, 0x20,                   // 5c: mov $0x2000, %ax
        0x66, 0xef,                               // 60: out %ax, %dx
        0xf4,                                     // 62: hlt
    ];
    let handler = &[0x48, 0xcf]; // 80: iretq
    // Limit and address of the table of interrupts, whose gate 0x30 leads to
    // the handler.
    let table = &[0x0f, 0x03, 0x00, 0x00, 0, 0x01, 0, 0, 0, 0];
    let gate = &[0x80, 0, 0x10, 0, 0, 0x8e, 0, 0x01, 0, 0, 0, 0, 0, 0, 0, 0];
    let image = image(&[
        (0, &MAP_CONTROLLER),
        (0x14, code),
        (0x80, handler),
        (0x90, table),
        (0x300, gate),
    ]);
    Guest::new("interrupt", ArchKind::X86_64, 0x100_0000, image)
}

/// Firmware that resets the machine twice. The first time, it leaves a number
/// in the memory of the clock, which keeps the machine from switching off.
fn reset() -> Guest {
    #[rustfmt::skip]
    let code = &[
        0xb0, 0x0f,       // 00: mov $0xf, %al
        0xe6, 0x70,       // 02: out %al, $0x70
        0xe4, 0x71,       // 04: in $0x71, %al
        0x34, 0x05,       // 06: xor $5, %al
        0xe6, 0x71,       // 08: out %al, $0x71
        0xba, 0xf9, 0x0c, // 0a: mov $0xcf9, %dx
        0xb0, 0x06,       // 0d: mov $6, %al
        0xee,             // 0f: out %al, %dx
        0xeb, 0xfe,       // 10: jmp 10
    ];
    let start = &[0xe9, 0x0d, 0x00]; // fff0: jmp 0
    let end = &[0]; // ffff
    let image = image(&[(0, code), (0xfff0, start), (0xffff, end)]);
    let mut guest = Guest::new("reset", ArchKind::X86_64, 0xffff_0000, image);
    guest.options.no_reboot = true;
    guest
}

/// The changes of CPUs in a lane, with the number of the instruction that
/// follows.
fn changes(run: &Run, lane: usize) -> Vec<(usize, u64, Change)> {
    let events = run.events(lane).into_iter();
    let changes = events.filter_map(|(at, event)| match event {
        SystemEvent::Cpu { number, change } => Some((at as usize, number, change)),
        _ => None,
    });
    changes.collect()
}

fn offsets(lane: &[Recorded], base: u64) -> Vec<u64> {
    let offset = |recorded: &Recorded| recorded.instruction.0.wrapping_sub(base);
    lane.iter().map(offset).collect()
}

#[test]
fn cpus_start_and_stop_where_the_guest_says_so() {
    use Change::{Started, Stopped};
    let _lock = lock();
    // The changes of the second CPU, each with the CPU and the offset of the
    // instruction that causes it.
    let guests = [
        (x86_64(), vec![(Started, 0, 0x2a), (Stopped, 0, 0x39)]),
        (aarch64(), vec![(Started, 0, 0x14), (Stopped, 1, 0x48)]),
        (
            riscv(),
            vec![(Stopped, 1, 0x8c), (Started, 0, 0x50), (Stopped, 1, 0x8c)],
        ),
    ];
    for (guest, expected) in guests {
        let name = guest.name;
        let run = Run::new(&guest);
        let mut config = run.config(&guest);
        config.threading_mode = ThreadingMode::Deterministic;
        run.execute(&guest, config, Some(run.settings()));
        let (_, lane) = run.lane();
        let offsets = offsets(&lane, guest.base);
        let changes = changes(&run, 0);
        assert_eq!(changes.len(), expected.len(), "{name}: {changes:?}");
        let mut last = 0;
        for ((at, number, change), (kind, cause, offset)) in changes.into_iter().zip(expected) {
            assert_eq!((number, change), (1, kind), "{name}");
            // The cause is recorded since the last change.
            let is_cause = |at: &usize| (lane[*at].context, offsets[*at]) == (cause, offset);
            assert!((last..at).any(|at| is_cause(&at)), "{name}: {change:?}");
            // The CPU runs until it stops, and not again before it starts.
            let runs = |range: &[Recorded]| range.iter().any(|recorded| recorded.context == 1);
            assert_eq!(runs(&lane[last..at]), change == Stopped, "{name}: {at}");
            last = at;
        }
        assert!(!lane[last..].iter().any(|recorded| recorded.context == 1));
    }
}

#[test]
fn parallel_cpus_tell_in_their_own_lanes_when_they_start_and_stop() {
    use Change::{Started, Stopped};
    let _lock = lock();
    // The number of instructions of the second CPU before each change.
    let guests = [
        (x86_64(), vec![(0, Started), (1, Stopped)]),
        (aarch64(), vec![(0, Started), (3, Stopped)]),
        (riscv(), vec![(15, Stopped), (15, Started), (19, Stopped)]),
    ];
    for (guest, expected) in guests {
        let name = guest.name;
        let run = Run::new(&guest);
        let mut config = run.config(&guest);
        config.clock_mode = Some(ClockMode::Wall);
        config.threading_mode = ThreadingMode::Parallel;
        run.execute(&guest, config, Some(run.settings()));
        let lanes = run.lanes();
        assert_eq!(lanes.len(), 2, "{name}");
        for (index, (lane, ..)) in lanes.iter().enumerate() {
            let changes = changes(&run, index);
            if lane == "CPU 0" {
                assert_eq!(changes, [], "{name}");
                continue;
            }
            let expected = expected.iter().map(|(at, change)| (*at, 1, *change));
            assert_eq!(changes, expected.collect::<Vec<_>>(), "{name}");
        }
    }
}

#[test]
fn an_interrupt_comes_between_two_instructions() {
    let _lock = lock();
    let guest = interrupt();
    let run = Run::new(&guest);
    run.execute(&guest, run.config(&guest), Some(run.settings()));
    let (_, lane) = run.lane();
    let mut events = run.events(0).into_iter();
    let Some((0, SystemEvent::Space(Some(first)))) = events.next() else {
        panic!("the first address space is missing");
    };
    assert_ne!(first.root, 0x100_3000);
    assert_eq!((first.root % 4096, first.upper, first.tag), (0, 0, 0));
    let level = SystemEvent::Privilege { level: 0 };
    assert_eq!(events.next(), Some((0, level)));
    let copy = Tables {
        root: 0x100_3000,
        ..Tables::default()
    };
    // The instruction that changes the tables still uses the old ones.
    let after = offsets(&lane, guest.base).iter().position(|at| *at == 0x2c);
    let space = SystemEvent::Space(Some(copy));
    assert_eq!(events.next(), Some((after.unwrap() as u64, space)));
    let event = events.next();
    let Some((at, SystemEvent::Exception(exception))) = event else {
        panic!("{event:?} instead of the interrupt");
    };
    let handler = &lane[at as usize].instruction;
    assert_eq!(*handler, (guest.base + 0x80, vec![0x48, 0xcf]));
    let expected = Exception {
        cause: Cause::Interrupt,
        number: 0x30,
        // The handler returns to it.
        source: lane[at as usize + 1].instruction.0,
        ..Exception::default()
    };
    assert_eq!(exception, expected);
    let resumed = SystemEvent::Resumed { context: 0 };
    assert_eq!(events.next(), Some((at + 1, resumed)));
    assert_eq!(events.next(), None);
}

#[test]
fn a_reset_is_not_a_jump() {
    let _lock = lock();
    let guest = reset();
    let run = Run::new(&guest);
    let mut config = run.config(&guest);
    config.bios = Some(std::mem::take(&mut config.kernel));
    run.execute(&guest, config, Some(run.settings()));
    let (_, lane) = run.lane();
    assert!(lane.iter().all(|recorded| recorded.mode == 16));
    let path = [0xfff0, 0, 2, 4, 6, 8, 0xa, 0xd, 0xf];
    let mut offsets = offsets(&lane, guest.base);
    offsets.retain(|offset| *offset != 0x10);
    assert_eq!(offsets, [path, path].concat());
    let start = lane[1..]
        .iter()
        .position(|at| at.instruction.0 == 0xffff_fff0);
    let changes = changes(&run, 0);
    assert_eq!(changes, [(start.unwrap() + 1, 0, Change::Reset)]);
}
