//! Small programs for machines, with the instructions that they execute.
//!
//! The encodings are those of LLVM 23, except for the displacements of the
//! branches. The paths are written by hand from the programs, so they do not
//! depend on RAX.

use rax::config::{Address, ArchKind, Arm32BoardKind, CliConfig};
use rax_record::flow::{AARCH32, THUMB};
use rax_record::system::{Cause, Exception, SystemEvent, Tables};

#[path = "../../../../crates/vm/src/machine/riscv/virt/programs/startup.rs"]
mod startup;

/// What becomes of an instruction.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum End {
    Retires,
    Faults,
}
use End::{Faults, Retires};

/// An instruction or a packet: offset in the image, length, mode and end.
type Entry = (u64, usize, u8, End);

pub struct Guest {
    pub name: &'static str,
    pub options: CliConfig,
    /// The kernel file.
    pub file: Vec<u8>,
    /// Address and contents of the program in memory.
    pub base: u64,
    image: Vec<u8>,
    /// Address and contents of an instruction that the program writes.
    written: Option<(u64, Vec<u8>)>,
    path: Vec<Entry>,
    /// What happens around the instructions, with the number of the instruction
    /// that follows. The tables of an address space have no addresses here.
    pub events: Vec<(u64, SystemEvent)>,
    /// Offset of the instruction that runs until the machine has stopped, if
    /// there is one.
    pub idle: Option<u64>,
    /// Whether the machine stops with an error.
    pub fails: bool,
}

/// An executed instruction: address, bytes, mode and end.
pub type Executed = (u64, Vec<u8>, u8, End);

/// The ELF file of a program for RISC-V, which begins at its entry.
pub fn elf(guest: &Guest) -> Vec<u8> {
    startup::elf(&guest.image, guest.base, guest.base)
}

impl Guest {
    pub fn new(name: &'static str, arch: ArchKind, base: u64, image: Vec<u8>) -> Self {
        Self {
            name,
            options: CliConfig {
                arch: Some(arch),
                ..Default::default()
            },
            file: image.clone(),
            base,
            image,
            written: None,
            path: Vec::new(),
            events: Vec::new(),
            idle: None,
            fails: false,
        }
    }

    /// What the program executes before it stops the machine.
    pub fn executed(&self) -> Vec<Executed> {
        let executed = |&(offset, length, mode, end): &Entry| {
            let at = offset as usize;
            let bytes = self.image[at..at + length].to_vec();
            (self.base + offset, bytes, mode, end)
        };
        let mut path: Vec<_> = self.path.iter().map(executed).collect();
        if let Some((address, bytes)) = &self.written {
            // It is the handler of the only instruction that faults.
            let fault = path.iter().position(|(.., end)| *end == Faults).unwrap();
            path.insert(fault + 1, (*address, bytes.clone(), 0, Retires));
        }
        path
    }
}

/// An image with `parts` at their offsets.
pub fn image(parts: &[(usize, &[u8])]) -> Vec<u8> {
    let mut image = Vec::new();
    for (offset, bytes) in parts {
        assert!(*offset >= image.len(), "parts overlap at {offset:#x}");
        image.resize(*offset, 0);
        image.extend_from_slice(bytes);
    }
    image
}

pub fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn halves(halves: &[u16]) -> Vec<u8> {
    halves.iter().flat_map(|half| half.to_le_bytes()).collect()
}

/// Instructions of `length` bytes at `offsets`.
fn run(length: usize, mode: u8, offsets: &[u64]) -> Vec<Entry> {
    let entry = |&offset| (offset, length, mode, Retires);
    offsets.iter().map(entry).collect()
}

/// The first CPU starts with this privilege and does not translate addresses.
fn initial(level: u64) -> Vec<(u64, SystemEvent)> {
    vec![(0, SystemEvent::Space(None)), privilege(0, level)]
}

fn privilege(at: u64, level: u64) -> (u64, SystemEvent) {
    (at, SystemEvent::Privilege { level })
}

/// An exception that an instruction causes. The CPU was going to continue at
/// `source`.
fn exception(at: u64, number: u64, detail: u64, source: u64) -> (u64, SystemEvent) {
    let exception = Exception {
        cause: Cause::Instruction,
        number,
        detail,
        source,
        ..Exception::default()
    };
    (at, SystemEvent::Exception(exception))
}

fn resumed(at: u64) -> (u64, SystemEvent) {
    (at, SystemEvent::Resumed { context: 0 })
}

/// Long mode, a string instruction, a port that a device answers, and a UD2
/// whose handler switches the machine off.
fn x86_64() -> Guest {
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xbc, 0x00, 0x20, 0x00, 0x01,             // 00: mov $0x1002000, %esp
        0x0f, 0x01, 0x1d, 0x44, 0x00, 0x00, 0x00, // 05: lidt 0x50(image)
        0xbf, 0x00, 0x10, 0x00, 0x01,             // 0c: mov $0x1001000, %edi
        0xb9, 0x03, 0x00, 0x00, 0x00,             // 11: mov $3, %ecx
        0xf3, 0xaa,                               // 16: rep stosb
        0x66, 0xba, 0xfd, 0x03,                   // 18: mov $0x3fd, %dx
        0xec,                                     // 1c: in %dx, %al
        0xb9, 0x03, 0x00, 0x00, 0x00,             // 1d: mov $3, %ecx
        0xff, 0xc9,                               // 22: dec %ecx
        0x75, 0xfc,                               // 24: jnz 22
        0x0f, 0x0b,                               // 26: ud2
    ];
    #[rustfmt::skip]
    let handler: &[u8] = &[
        0x66, 0xba, 0x04, 0x06, // 40: mov $0x604, %dx
        0x66, 0xb8, 0x00, 0x20, // 44: mov $0x2000, %ax
        0x66, 0xef,             // 48: out %ax, %dx
        0xf4,                   // 4a: hlt
    ];
    // Limit and address of the table of interrupts, whose sixth gate leads to
    // the handler.
    let table = &[0x6f, 0, 0x00, 0x01, 0, 0x01, 0, 0, 0, 0];
    let gate = &[0x40, 0, 0x10, 0, 0, 0x8e, 0, 0x01, 0, 0, 0, 0, 0, 0, 0, 0];
    let image = image(&[(0, code), (0x40, handler), (0x50, table), (0x160, gate)]);
    let mut guest = Guest::new("x86-64", ArchKind::X86_64, 0x100_0000, image);
    #[rustfmt::skip]
    let path = [
        (0x00, 5), (0x05, 7), (0x0c, 5), (0x11, 5), (0x16, 2), (0x18, 4), (0x1c, 1), (0x1d, 5),
        (0x22, 2), (0x24, 2), (0x22, 2), (0x24, 2), (0x22, 2), (0x24, 2), (0x26, 2),
        (0x40, 4), (0x44, 4), (0x48, 2),
    ];
    let entry = |(offset, length)| {
        let end = if offset == 0x26 { Faults } else { Retires };
        (offset, length, 64, end)
    };
    guest.path = path.map(entry).into();
    guest.events = vec![
        (0, SystemEvent::Space(Some(Tables::default()))),
        privilege(0, 0),
        exception(15, 6, 0, 0x100_0026),
    ];
    guest
}

/// A64 at EL1, then A32 and T32 at EL0, with a device access and two
/// exceptions.
fn aarch64() -> Guest {
    let start = words(&[
        0x1000_4009, // 000: adr x9, 800
        0xd518_c009, // 004: msr vbar_el1, x9
        0xd280_0060, // 008: mov x0, #3
        0xf100_0400, // 00c: subs x0, x0, #1
        0x54ff_ffe1, // 010: b.ne 00c
        0xd2a1_2002, // 014: mov x2, #0x9000000
        0xb940_1841, // 018: ldr w1, [x2, #0x18]
        0x0000_0000, // 01c: udf #0
    ]);
    let user = words(&[
        0xe3a0_0003, // 100: mov r0, #3
        0xe28f_1001, // 104: add r1, pc, #1
        0xe12f_ff11, // 108: bx r1
    ]);
    let thumb = halves(&[
        0x3801, // 10c: subs r0, #1
        0xd1fd, // 10e: bne 10c
        0xdf00, // 110: svc #0
    ]);
    let undefined = words(&[
        0x10ff_b809, // a00: adr x9, 100
        0xd518_4029, // a04: msr elr_el1, x9
        0xd280_0209, // a08: mov x9, #0x10
        0xd518_4009, // a0c: msr spsr_el1, x9
        0xd69f_03e0, // a10: eret
    ]);
    let service = words(&[
        0x52b0_8000, // e00: mov w0, #0x84000000
        0x7280_0100, // e04: movk w0, #8
        0xd400_0002, // e08: hvc #0
        0x1400_0000, // e0c: b e0c
    ]);
    let image = image(&[
        (0, &start),
        (0x100, &user),
        (0x10c, &thumb),
        (0xa00, &undefined),
        (0xe00, &service),
    ]);
    let mut guest = Guest::new("aarch64", ArchKind::Aarch64, 0x4000_0000, image);
    guest.path = [
        run(
            4,
            0,
            &[0, 4, 8, 0xc, 0x10, 0xc, 0x10, 0xc, 0x10, 0x14, 0x18],
        ),
        vec![(0x1c, 4, 0, Faults)],
        run(4, 0, &[0xa00, 0xa04, 0xa08, 0xa0c, 0xa10]),
        run(4, AARCH32, &[0x100, 0x104, 0x108]),
        run(
            2,
            AARCH32 | THUMB,
            &[0x10c, 0x10e, 0x10c, 0x10e, 0x10c, 0x10e, 0x110],
        ),
        run(4, 0, &[0xe00, 0xe04, 0xe08]),
    ]
    .concat();
    guest.events = [
        initial(1),
        vec![
            // The syndrome of an unknown reason has only the bit for the length
            // of four bytes.
            exception(12, 0, 1 << 25, 0x4000_001c),
            resumed(17),
            privilege(17, 0),
            // SVC in AArch32 state, two bytes long.
            exception(27, 0, 0x11 << 26, 0x4000_0112),
            privilege(27, 1),
        ],
    ]
    .concat();
    guest
}

/// Thumb code that counts down and then writes to the power switch of a board.
fn switch_off(register: u32) -> Vec<u8> {
    let mut code = halves(&[
        0x3801, // 00: subs r0, #1
        0xd1fd, // 02: bne 00
        0x4a02, // 04: ldr r2, 10
        0x4b03, // 06: ldr r3, 14
        0x6013, // 08: str r3, [r2]
        0xe7fe, // 0a: b 0a
        0, 0, // 0c
    ]);
    code.extend(words(&[register, 0xdead_0ff0]));
    code
}
const SWITCH_OFF: [u64; 9] = [0, 2, 0, 2, 0, 2, 4, 6, 8];

/// A32 and T32 on an ARM1176.
fn armv6() -> Guest {
    let start = words(&[
        0xe3a0_0003, // 00: mov r0, #3
        0xe28f_1009, // 04: add r1, pc, #9
        0xe12f_ff11, // 08: bx r1
    ]);
    let image = image(&[(0, &start), (0x14, &switch_off(0x7e00_e000))]);
    let mut guest = Guest::new("armv6", ArchKind::Armv7a, 0x5000_8000, image);
    let tree = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/guests/microkernel/dtb/s3c6410-smdk6410.dtb"
    );
    guest.options.arm_dtb = Some(tree.into());
    guest.path = run(4, 0, &[0, 4, 8]);
    guest
        .path
        .extend(run(2, THUMB, &SWITCH_OFF.map(|offset| offset + 0x14)));
    guest.events = initial(0x13);
    guest.idle = Some(0x1e);
    guest
}

/// A32 and T32 on an ARM926, with an exception whose vector the program writes.
fn armv5() -> Guest {
    let start = words(&[
        0xe3a0_0003, // 00: mov r0, #3
        0xe59f_4008, // 04: ldr r4, 14
        0xe3a0_5004, // 08: mov r5, #4
        0xe585_4000, // 0c: str r4, [r5]
        0xe7f0_00f0, // 10: udf #0
        0xea00_200d, // 14: b 40, from address 4
    ]);
    let handler = words(&[
        0xe28f_1001, // 40: add r1, pc, #1
        0xe12f_ff11, // 44: bx r1
    ]);
    let image = image(&[
        (0, &start),
        (0x40, &handler),
        (0x48, &switch_off(0x1000_e000)),
    ]);
    let mut guest = Guest::new("armv5", ArchKind::Armv5tej, 0x8000, image);
    guest.options.arm_board = Some(Arm32BoardKind::VersatilePb);
    guest.path = [
        run(4, 0, &[0, 4, 8, 0xc]),
        vec![(0x10, 4, 0, Faults)],
        run(4, 0, &[0x40, 0x44]),
        run(2, THUMB, &SWITCH_OFF.map(|offset| offset + 0x48)),
    ]
    .concat();
    guest.events = [
        initial(0x13),
        vec![exception(5, 1, 0, 0x8010), privilege(5, 0x1b)],
    ]
    .concat();
    guest.written = Some((4, words(&[0xea00_200d])));
    guest.idle = Some(0x52);
    guest
}

/// Instructions of two lengths, up to an ECALL that stops the machine.
fn riscv() -> Guest {
    let mut guest = riscv_traps();
    guest.path.truncate(11);
    guest.events = initial(3);
    guest.idle = None;
    guest
}

/// The same program on a machine that lets the guest handle its traps. It
/// continues after the ECALL with an instruction that does not exist.
pub fn riscv_traps() -> Guest {
    #[rustfmt::skip]
    let start: &[u8] = &[
        0x97, 0x02, 0x00, 0x00, // 00: auipc t0, 0
        0x93, 0x82, 0x02, 0x04, // 04: addi t0, t0, 64
        0x73, 0x90, 0x52, 0x30, // 08: csrw mtvec, t0
        0x0d, 0x45,             // 0c: li a0, 3
        0x7d, 0x15,             // 0e: addi a0, a0, -1
        0x7d, 0xfd,             // 10: bnez a0, 0e
        0x73, 0x00, 0x00, 0x00, // 12: ecall
        0x00, 0x00,             // 16: unimp
        0x00, 0x00,             // 18: the handler skips this
        0x37, 0x05, 0x10, 0x00, // 1a: lui a0, 0x100
        0x95, 0x65,             // 1e: lui a1, 5
        0x93, 0x85, 0x55, 0x55, // 20: addi a1, a1, 0x555
        0x0c, 0xc1,             // 24: sw a1, 0(a0)
        0x01, 0xa0,             // 26: j 26
    ];
    #[rustfmt::skip]
    let handler: &[u8] = &[
        0x73, 0x23, 0x10, 0x34, // 40: csrr t1, mepc
        0x11, 0x03,             // 44: addi t1, t1, 4
        0x73, 0x10, 0x13, 0x34, // 46: csrw mepc, t1
        0x73, 0x00, 0x20, 0x30, // 4a: mret
    ];
    let image = image(&[(0, start), (0x40, handler)]);
    let mut guest = Guest::new("riscv64", ArchKind::Riscv64, 0x1000, image);
    guest.file = elf(&guest);
    #[rustfmt::skip]
    let path = [
        (0x00, 4), (0x04, 4), (0x08, 4), (0x0c, 2),
        (0x0e, 2), (0x10, 2), (0x0e, 2), (0x10, 2), (0x0e, 2), (0x10, 2), (0x12, 4),
        (0x40, 4), (0x44, 2), (0x46, 4), (0x4a, 4), (0x16, 2),
        (0x40, 4), (0x44, 2), (0x46, 4), (0x4a, 4),
        (0x1a, 4), (0x1e, 2), (0x20, 4), (0x24, 2),
    ];
    let entry = |(offset, length)| {
        let end = if offset == 0x16 { Faults } else { Retires };
        (offset, length, 0, end)
    };
    guest.path = path.map(entry).into();
    guest.events = [
        initial(3),
        vec![
            exception(11, 11, 0, 0x1012),
            resumed(15),
            exception(16, 2, 0, 0x1016),
            resumed(20),
        ],
    ]
    .concat();
    guest.idle = Some(0x26);
    guest
}

/// Several harts that wait for each other. The path depends on their turns.
pub fn harts(count: u8) -> Guest {
    let image = startup::program(count, false);
    let mut guest = Guest::new("harts", ArchKind::Riscv64, 0x1000, image);
    guest.file = elf(&guest);
    guest.options.vcpus = Some(count);
    guest
}

/// Writes `!` to the console of an AArch64 machine and never stops.
pub fn endless() -> Guest {
    let image = words(&[
        0xd2a1_2002, // 00: mov x2, #0x9000000
        0xd280_0420, // 04: mov x0, #0x21
        0xb900_0040, // 08: str w0, [x2]
        0x1400_0000, // 0c: b 0c
    ]);
    Guest::new("endless", ArchKind::Aarch64, 0x4000_0000, image)
}

/// Packets of up to two words, one of which waits for a device.
fn hexagon() -> Guest {
    let image = words(&[
        0x7800_c000, // 00: { r0 = #0 }
        0xb000_4020, // 04: { r0 = add(r0,#1)
        0xf161_c001, //       r1 = xor(r1,r0) }
        0x1070_c3fc, // 0c: { p0 = cmp.eq(r0,#3); if (!p0.new) jump:nt 04 }
        0x0f00_4000, // 10: { r2 = ##0xf0000000 }
        0x7800_c002, //
        0x9182_c001, // 18: { r1 = memw(r2+#0) }
        0x5400_c000, // 1c: { trap0(#0) }
    ]);
    let mut guest = Guest::new("hexagon", ArchKind::Hexagon, 0x1000, image);
    guest.options.hexagon_load_addr = Some(Address(0x1000));
    let entry = |(offset, length)| (offset, length, 0, Retires);
    #[rustfmt::skip]
    let path = [
        (0x00, 4), (0x04, 8), (0x0c, 4), (0x04, 8), (0x0c, 4), (0x04, 8), (0x0c, 4),
        (0x10, 8), (0x18, 4), (0x1c, 4),
    ];
    guest.path = path.map(entry).into();
    guest.events = initial(0);
    guest
}

/// Two exceptions, and an undefined instruction, which stops this machine with
/// an error.
fn cortex_m() -> Guest {
    let mut vectors = [0; 16];
    (vectors[0], vectors[1]) = (0x2000_1000, 0x41);
    (vectors[3], vectors[11]) = (0x71, 0x61);
    let start = halves(&[
        0x2003, // 40: movs r0, #3
        0x3801, // 42: subs r0, #1
        0xd1fd, // 44: bne 42
        0xdf00, // 46: svc #0
        0x3001, // 48: adds r0, #1
        0xe9d0, 0x2300, // 4a: ldrd r2, r3, [r0], which is not aligned
    ]);
    let service = halves(&[
        0x3001, // 60: adds r0, #1
        0x4770, // 62: bx lr
    ]);
    let fault = halves(&[
        0x2101, // 70: movs r1, #1
        0xde00, // 72: udf #0
    ]);
    let image = image(&[
        (0, &words(&vectors)),
        (0x40, &start),
        (0x60, &service),
        (0x70, &fault),
    ]);
    let mut guest = Guest::new("cortex-m", ArchKind::CortexM, 0, image);
    guest.path = [
        run(2, 0, &[0x40, 0x42, 0x44, 0x42, 0x44, 0x42, 0x44, 0x46]),
        // The return from the exception restores R0.
        run(2, 0, &[0x60, 0x62, 0x48]),
        vec![(0x4a, 4, 0, Faults), (0x70, 2, 0, Retires)],
        vec![(0x72, 2, 0, Faults)],
    ]
    .concat();
    guest.events = [
        initial(1),
        vec![
            exception(8, 11, 0, 0x48),
            privilege(8, 2),
            resumed(10),
            privilege(10, 1),
            // The usage fault, whose status says so, becomes a hard fault.
            exception(12, 3, 1 << 24, 0x4a),
            privilege(12, 2),
        ],
    ]
    .concat();
    guest.fails = true;
    guest
}

/// One program for each kind of CPU.
pub fn all() -> Vec<Guest> {
    let guests = [x86_64, aarch64, armv6, armv5, riscv, hexagon, cortex_m];
    guests.map(|guest| guest()).into()
}

/// The programs of [`all`]. Where the CPU has native code, the loops are long
/// enough for it, so [`Guest::executed`] does not apply.
pub fn long() -> Vec<Guest> {
    let mov = words(&[0xe3a0_0a05]); // mov r0, #0x5000
    let movz = words(&[0xd28a_0000]); // mov x0, #0x5000
    let mut guests = all();
    for guest in &mut guests {
        let counts: &[(usize, &[u8])] = match guest.name {
            "x86-64" => &[(0x1d, &[0xb9, 0x00, 0x50, 0x00, 0x00])], // mov $0x5000, %ecx
            "aarch64" => &[(0x08, &movz), (0x100, &mov)],
            "armv6" | "armv5" => &[(0, &mov)],
            "riscv64" => &[(0x0c, &[0x15, 0x65])], // lui a0, 5
            _ => &[],
        };
        for (offset, bytes) in counts {
            guest.image[*offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        guest.file = match guest.name {
            "riscv64" => elf(guest),
            _ => guest.image.clone(),
        };
    }
    guests
}
