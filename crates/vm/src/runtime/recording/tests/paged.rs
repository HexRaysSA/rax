//! Programs that move their pages, store to a page through two addresses, change
//! the address space, and let devices store to the memory. The encodings are
//! those of LLVM 23.

use rax_core::guest::ArchKind;

pub struct Guest {
    pub arch: ArchKind,
    /// The kernel file.
    pub image: Vec<u8>,
    /// Start and length of all physical memory that it uses.
    pub memory: &'static [(u64, usize)],
    /// Physical addresses of bytes that a recording must know at the end.
    pub known: &'static [u64],
    /// Virtual addresses whose pages it must know then, and their frames.
    pub pages: &'static [(u64, u64)],
    /// Whether the guest uses the disk of a PC.
    pub has_disk: bool,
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

/// Long mode with two address spaces, a string that comes from a port, a disk
/// that describes itself, and a timer that interrupts a loop.
pub fn x86_64() -> Guest {
    #[rustfmt::skip]
    let code: &[u8] = &[
        0xbc, 0x00, 0x20, 0x00, 0x01,             // 000: mov $0x1002000, %esp
        0x0f, 0x01, 0x1d, 0x04, 0x02, 0x00, 0x00, // 005: lidt 0x210(image)
        0xbb, 0x00, 0x00, 0x01, 0x01,             // 00c: mov $0x1010000, %ebx
        // Both address spaces keep the addresses that the loader has mapped.
        0x48, 0xc7, 0x03, 0x03, 0xa0, 0x00, 0x00, // 011: movq $0xa003, (%rbx)
        0x48, 0xc7, 0x43, 0x08, 0x03, 0x10, 0x01, 0x01, // 018: movq $0x1011003, 8(%rbx)
        0x48, 0xc7, 0x83, 0x00, 0x10, 0x00, 0x00, // 020: movq $0x1012003, 0x1000(%rbx)
        0x03, 0x20, 0x01, 0x01,
        0x48, 0xc7, 0x83, 0x00, 0x20, 0x00, 0x00, // 02b: movq $0x1013003, 0x2000(%rbx)
        0x03, 0x30, 0x01, 0x01,
        0x48, 0xc7, 0x83, 0x00, 0x30, 0x00, 0x00, // 036: movq $0x1020003, 0x3000(%rbx)
        0x03, 0x00, 0x02, 0x01,
        0x48, 0xc7, 0x83, 0x08, 0x30, 0x00, 0x00, // 041: movq $0x1021003, 0x3008(%rbx)
        0x03, 0x10, 0x02, 0x01,
        0x48, 0xc7, 0x83, 0x00, 0x40, 0x00, 0x00, // 04c: movq $0xa003, 0x4000(%rbx)
        0x03, 0xa0, 0x00, 0x00,
        0x48, 0xc7, 0x83, 0x08, 0x40, 0x00, 0x00, // 057: movq $0x1015003, 0x4008(%rbx)
        0x03, 0x50, 0x01, 0x01,
        0x48, 0xc7, 0x83, 0x00, 0x50, 0x00, 0x00, // 062: movq $0x1016003, 0x5000(%rbx)
        0x03, 0x60, 0x01, 0x01,
        0x48, 0xc7, 0x83, 0x00, 0x60, 0x00, 0x00, // 06d: movq $0x1017003, 0x6000(%rbx)
        0x03, 0x70, 0x01, 0x01,
        0x48, 0xc7, 0x83, 0x00, 0x70, 0x00, 0x00, // 078: movq $0x1021003, 0x7000(%rbx)
        0x03, 0x10, 0x02, 0x01,
        0x0f, 0x22, 0xdb,                         // 083: mov %rbx, %cr3
        0x0f, 0x20, 0xe0,                         // 086: mov %cr4, %rax
        0x0d, 0x00, 0x02, 0x00, 0x00,             // 089: or $0x200, %eax
        0x0f, 0x22, 0xe0,                         // 08e: mov %rax, %cr4
        0x48, 0xbe, 0x00, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, // 091: mov $0x8000000000, %rsi
        // One store to two pages, which both have another address too.
        0x48, 0xb8, 0x88, 0x77, 0x66, 0x55, 0x44, 0x33, 0x22, 0x11, // 09b: mov ..., %rax
        0x48, 0x89, 0x86, 0xfc, 0x0f, 0x00, 0x00, // 0a5: mov %rax, 0xffc(%rsi)
        0x8b, 0x8b, 0xfc, 0x0f, 0x01, 0x00,       // 0ac: mov 0x10ffc(%rbx), %ecx
        0xc7, 0x83, 0x00, 0x10, 0x01, 0x00,       // 0b2: movl $0x55, 0x11000(%rbx)
        0x55, 0x00, 0x00, 0x00,
        0x8b, 0x96, 0x00, 0x10, 0x00, 0x00,       // 0bc: mov 0x1000(%rsi), %edx
        // The first page moves.
        0x48, 0xc7, 0x83, 0x00, 0x30, 0x00, 0x00, // 0c2: movq $0x1022003, 0x3000(%rbx)
        0x03, 0x20, 0x02, 0x01,
        0x0f, 0x01, 0x3e,                         // 0cd: invlpg (%rsi)
        0xc6, 0x06, 0x07,                         // 0d0: movb $7, (%rsi)
        0x8a, 0x83, 0x00, 0x20, 0x01, 0x00,       // 0d3: mov 0x12000(%rbx), %al
        // The other address space.
        0x48, 0x8d, 0x83, 0x00, 0x40, 0x00, 0x00, // 0d9: lea 0x4000(%rbx), %rax
        0x0f, 0x22, 0xd8,                         // 0e0: mov %rax, %cr3
        0x8b, 0x16,                               // 0e3: mov (%rsi), %edx
        0xff, 0x06,                               // 0e5: incl (%rsi)
        0x0f, 0x22, 0xdb,                         // 0e7: mov %rbx, %cr3
        0x8a, 0x0e,                               // 0ea: mov (%rsi), %cl
        0x8b, 0x96, 0x00, 0x10, 0x00, 0x00,       // 0ec: mov 0x1000(%rsi), %edx
        // The second string comes from a port.
        0xbf, 0x00, 0x00, 0x03, 0x01,             // 0f2: mov $0x1030000, %edi
        0xb9, 0x64, 0x00, 0x00, 0x00,             // 0f7: mov $100, %ecx
        0xb0, 0xab,                               // 0fc: mov $0xab, %al
        0xf3, 0xaa,                               // 0fe: rep stosb
        0xba, 0xfd, 0x03, 0x00, 0x00,             // 100: mov $0x3fd, %edx
        0xb9, 0x03, 0x00, 0x00, 0x00,             // 105: mov $3, %ecx
        0xf3, 0x6c,                               // 10a: rep insb
        0xf3, 0x0f, 0x6f, 0x5f, 0xf0,             // 10c: movdqu -0x10(%rdi), %xmm3
        0xcd, 0x20,                               // 111: int $0x20
        // The disk writes what it is to 0x1043000.
        0xbd, 0x00, 0x00, 0x20, 0xfc,             // 113: mov $0xfc200000, %ebp
        0xc7, 0x45, 0x04, 0x02, 0x00, 0x00, 0x80, // 118: movl $0x80000002, 4(%rbp)
        0xc7, 0x85, 0x00, 0x01, 0x00, 0x00,       // 11f: movl $0x1040000, 0x100(%rbp)
        0x00, 0x00, 0x04, 0x01,
        0xc7, 0x85, 0x08, 0x01, 0x00, 0x00,       // 129: movl $0x1041000, 0x108(%rbp)
        0x00, 0x10, 0x04, 0x01,
        0xc7, 0x85, 0x18, 0x01, 0x00, 0x00,       // 133: movl $0x11, 0x118(%rbp)
        0x11, 0x00, 0x00, 0x00,
        0xc7, 0x83, 0x00, 0x00, 0x03, 0x00,       // 13d: movl $0x10005, 0x30000(%rbx)
        0x05, 0x00, 0x01, 0x00,
        0x48, 0xc7, 0x83, 0x08, 0x00, 0x03, 0x00, // 147: movq $0x1042000, 0x30008(%rbx)
        0x00, 0x20, 0x04, 0x01,
        0xc7, 0x83, 0x00, 0x20, 0x03, 0x00,       // 152: movl $0xec8027, 0x32000(%rbx)
        0x27, 0x80, 0xec, 0x00,
        0xc7, 0x83, 0x04, 0x20, 0x03, 0x00,       // 15c: movl $0x40000000, 0x32004(%rbx)
        0x00, 0x00, 0x00, 0x40,
        0x48, 0xc7, 0x83, 0x80, 0x20, 0x03, 0x00, // 166: movq $0x1043000, 0x32080(%rbx)
        0x00, 0x30, 0x04, 0x01,
        0xc7, 0x83, 0x8c, 0x20, 0x03, 0x00,       // 171: movl $511, 0x3208c(%rbx)
        0xff, 0x01, 0x00, 0x00,
        0x4c, 0x8b, 0x83, 0x00, 0x30, 0x03, 0x00, // 17b: mov 0x33000(%rbx), %r8
        0xc7, 0x85, 0x38, 0x01, 0x00, 0x00,       // 182: movl $1, 0x138(%rbp)
        0x01, 0x00, 0x00, 0x00,
        0x4c, 0x8b, 0x8b, 0x00, 0x30, 0x03, 0x00, // 18c: mov 0x33000(%rbx), %r9
        0x44, 0x8b, 0x93, 0x04, 0x00, 0x03, 0x00, // 193: mov 0x30004(%rbx), %r10d
        // The interrupt controller, whose first vector is 0x20, and the timer.
        0xb0, 0x11, 0xe6, 0x20,                   // 19a: mov $0x11, %al; out %al, $0x20
        0xb0, 0x20, 0xe6, 0x21,                   // 19e: mov $0x20, %al; out %al, $0x21
        0xb0, 0x04, 0xe6, 0x21,                   // 1a2: mov $4, %al; out %al, $0x21
        0xb0, 0x01, 0xe6, 0x21,                   // 1a6: mov $1, %al; out %al, $0x21
        0xb0, 0xfe, 0xe6, 0x21,                   // 1aa: mov $0xfe, %al; out %al, $0x21
        0xb0, 0x34, 0xe6, 0x43,                   // 1ae: mov $0x34, %al; out %al, $0x43
        0xb0, 0x02, 0xe6, 0x40,                   // 1b2: mov $2, %al; out %al, $0x40
        0x31, 0xc0, 0xe6, 0x40,                   // 1b6: xor %eax, %eax; out %al, $0x40
        0xfb,                                     // 1ba: sti
        0xff, 0x46, 0x40,                         // 1bb: incl 0x40(%rsi)
        0x44, 0x8b, 0x5e, 0x40,                   // 1be: mov 0x40(%rsi), %r11d
        0x41, 0x81, 0xe3, 0xff, 0x00, 0x00, 0x00, // 1c2: and $0xff, %r11d
        0x46, 0x89, 0x9c, 0x9e, 0x80, 0x10, 0x00, 0x00, // 1c9: mov %r11d, 0x1080(%rsi,%r11,4)
        0x83, 0xbb, 0x00, 0x10, 0x02, 0x00, 0x04, // 1d1: cmpl $4, 0x21000(%rbx)
        0x72, 0xe1,                               // 1d8: jb 1bb
        0xfa,                                     // 1da: cli
        0xba, 0x04, 0x06, 0x00, 0x00,             // 1db: mov $0x604, %edx
        0xb8, 0x00, 0x20, 0x00, 0x00,             // 1e0: mov $0x2000, %eax
        0x66, 0xef,                               // 1e5: out %ax, %dx
        0xf4,                                     // 1e7: hlt
    ];
    #[rustfmt::skip]
    let handler: &[u8] = &[
        0x50,                                     // 200: push %rax
        0xff, 0x04, 0x25, 0x00, 0x10, 0x03, 0x01, // 201: incl 0x1031000
        0xb0, 0x20,                               // 208: mov $0x20, %al
        0xe6, 0x20,                               // 20a: out %al, $0x20
        0x58,                                     // 20c: pop %rax
        0x48, 0xcf,                               // 20d: iretq
    ];
    // Limit and address of the table of interrupts, whose gate 0x20 leads to
    // the handler.
    let table = &[0x0f, 0x02, 0x00, 0x04, 0, 0x01, 0, 0, 0, 0];
    let gate = &[0, 0x02, 0x10, 0, 0, 0x8e, 0, 0x01, 0, 0, 0, 0, 0, 0, 0, 0];
    Guest {
        arch: ArchKind::X86_64,
        image: image(&[(0, code), (0x200, handler), (0x210, table), (0x600, gate)]),
        // The tables of the loader, and the program with everything it stores.
        memory: &[(0, 0x1000), (0x9000, 0x6000), (0x100_0000, 0x4_4000)],
        known: &[
            // The accessed bit of the first entry of the tables.
            0x101_0000,
            // Both parts of the first store, and the page that replaced one.
            0x102_0ffc, 0x102_1003, 0x102_2000,
            // Both strings, and the number of the interrupts.
            0x103_0000, 0x103_0066, 0x103_1000,
            // The count of the disk, and the last byte that it wrote.
            0x104_0004, 0x104_31ff,
        ],
        pages: &[(0x80_0000_0000, 0x1022), (0x80_0000_1000, 0x1021)],
        has_disk: true,
    }
}

/// EL1 with both halves of the address space, two address spaces in the lower
/// one, and exceptions.
pub fn aarch64() -> Guest {
    let start = words(&[
        0x1000_4009, // 000: adr x9, 800
        0xd518_c009, // 004: msr vbar_el1, x9
        0xd2a8_0020, // 008: mov x0, #0x40010000
        0x9100_001f, // 00c: mov sp, x0
        // The lower half has the devices and the memory at their addresses.
        0xd2a8_0041, // 010: mov x1, #0x40020000
        0xd280_80a2, // 014: mov x2, #0x405
        0xf900_0022, // 018: str x2, [x1]
        0xd280_e024, // 01c: mov x4, #0x701
        0xf2a8_0004, // 020: movk x4, #0x4000, lsl #16
        0xf900_0424, // 024: str x4, [x1, #8]
        // The upper half has two pages.
        0xd286_0005, // 028: mov x5, #0x3000
        0xf2a8_0045, // 02c: movk x5, #0x4002, lsl #16
        0xb240_04a2, // 030: orr x2, x5, #3
        0xd140_0442, // 034: sub x2, x2, #0x1000
        0xf908_0022, // 038: str x2, [x1, #0x1000]
        0x9140_0442, // 03c: add x2, x2, #0x1000
        0xf910_0022, // 040: str x2, [x1, #0x2000]
        0xd280_e066, // 044: mov x6, #0x703
        0xf2a8_0066, // 048: movk x6, #0x4003, lsl #16
        0xf900_00a6, // 04c: str x6, [x5]
        0x9140_04c7, // 050: add x7, x6, #0x1000
        0xf900_04a7, // 054: str x7, [x5, #8]
        // Another lower half has a page of its own.
        0xf920_0424, // 058: str x4, [x1, #0x4008]
        0xd28a_0062, // 05c: mov x2, #0x5003
        0xf2a8_0042, // 060: movk x2, #0x4002, lsl #16
        0xf920_0822, // 064: str x2, [x1, #0x4010]
        0x9140_0442, // 068: add x2, x2, #0x1000
        0xf928_0022, // 06c: str x2, [x1, #0x5000]
        0x9140_08c8, // 070: add x8, x6, #0x2000
        0xb275_0108, // 074: orr x8, x8, #0x800
        0xf930_0028, // 078: str x8, [x1, #0x6000]
        0xd2a0_0602, // 07c: mov x2, #0x300000
        0xd518_1042, // 080: msr cpacr_el1, x2
        0xd280_1fe2, // 084: mov x2, #0xff
        0xd518_a202, // 088: msr mair_el1, x2
        0xd280_0322, // 08c: mov x2, #0x19
        0xf2b0_0322, // 090: movk x2, #0x8019, lsl #16
        0xd518_2042, // 094: msr tcr_el1, x2
        0xd518_2001, // 098: msr ttbr0_el1, x1
        0x9140_0422, // 09c: add x2, x1, #0x1000
        0xd518_2022, // 0a0: msr ttbr1_el1, x2
        0xd503_3fdf, // 0a4: isb
        0xd538_1002, // 0a8: mrs x2, sctlr_el1
        0xb240_0042, // 0ac: orr x2, x2, #1
        0xd518_1002, // 0b0: msr sctlr_el1, x2
        0xd503_3fdf, // 0b4: isb
        0xb259_63ea, // 0b8: mov x10, #0xffffff8000000000
        // One store to two pages, which both have another address too.
        0xd28e_f10b, // 0bc: mov x11, #0x7788
        0xf2e2_244b, // 0c0: movk x11, #0x1122, lsl #48
        0x913f_f14c, // 0c4: add x12, x10, #0xffc
        0xf900_018b, // 0c8: str x11, [x12]
        0x9140_402c, // 0cc: add x12, x1, #0x10000
        0xb84f_018d, // 0d0: ldur w13, [x12, #0xf0]
        0xb94f_fd8d, // 0d4: ldr w13, [x12, #0xffc]
        0xb910_0189, // 0d8: str w9, [x12, #0x1000]
        0xb950_014e, // 0dc: ldr w14, [x10, #0x1000]
        // The first page moves.
        0x9140_0cc7, // 0e0: add x7, x6, #0x3000
        0xf900_00a7, // 0e4: str x7, [x5]
        0xd503_3b9f, // 0e8: dsb ish
        0xd34c_fd4f, // 0ec: lsr x15, x10, #12
        0x9240_adef, // 0f0: and x15, x15, #0xfffffffffff
        0xd508_832f, // 0f4: tlbi vae1is, x15
        0xd503_3b9f, // 0f8: dsb ish
        0xd503_3fdf, // 0fc: isb
        0xb900_014b, // 100: str w11, [x10]
        0xb970_0190, // 104: ldr w16, [x12, #0x3000]
        // The other lower half.
        0x9140_1031, // 108: add x17, x1, #0x4000
        0xf2e0_0031, // 10c: movk x17, #1, lsl #48
        0xd518_2011, // 110: msr ttbr0_el1, x17
        0xd503_3fdf, // 114: isb
        0xd2b0_0012, // 118: mov x18, #0x80000000
        0xa900_2a49, // 11c: stp x9, x10, [x18]
        0xf950_0593, // 120: ldr x19, [x12, #0x2008]
        0x9e67_0261, // 124: fmov d1, x19
        0x4e08_0d62, // 128: dup v2.2d, x11
        0xad01_0a41, // 12c: stp q1, q2, [x18, #0x20]
        0xd50b_7432, // 130: dc zva, x18
        0xd518_2001, // 134: msr ttbr0_el1, x1
        0xd503_3fdf, // 138: isb
        0xf950_0194, // 13c: ldr x20, [x12, #0x2000]
        0xd2e0_002f, // 140: mov x15, #0x1000000000000
        0xd508_874f, // 144: tlbi aside1, x15
        0xd508_871f, // 148: tlbi vmalle1
        0xd503_3b9f, // 14c: dsb ish
        0xd503_3fdf, // 150: isb
        0xd400_0021, // 154: svc #1
        0xd280_2595, // 158: mov x21, #300
        0xc85f_7d56, // 15c: ldxr x22, [x10]
        0x8b15_02d6, // 160: add x22, x22, x21
        0xc817_7d56, // 164: stxr w23, x22, [x10]
        0x35ff_ffb7, // 168: cbnz w23, 15c
        0xf835_0198, // 16c: ldadd x21, x24, [x12]
        0xf835_7956, // 170: str x22, [x10, x21, lsl #3]
        0xf100_06b5, // 174: subs x21, x21, #1
        0x54ff_ff21, // 178: b.ne 15c
        0xd51b_d056, // 17c: msr tpidr_el0, x22
        0x0000_0000, // 180: udf #0
        0x52b0_8000, // 184: mov w0, #0x84000000
        0x7280_0100, // 188: movk w0, #8
        0xd400_0002, // 18c: hvc #0
        0x1400_0000, // 190: b 190
    ]);
    // Continues behind an instruction that does not exist, and after an SVC.
    let handler = words(&[
        0xa9be_07e0, // a00: stp x0, x1, [sp, #-0x20]!
        0xd538_4020, // a04: mrs x0, elr_el1
        0xd538_5201, // a08: mrs x1, esr_el1
        0xf900_0be1, // a0c: str x1, [sp, #0x10]
        0xd35a_fc21, // a10: lsr x1, x1, #26
        0xb500_0061, // a14: cbnz x1, a20
        0x9100_1000, // a18: add x0, x0, #4
        0xd518_4020, // a1c: msr elr_el1, x0
        0xa8c2_07e0, // a20: ldp x0, x1, [sp], #0x20
        0xd69f_03e0, // a24: eret
    ]);
    Guest {
        arch: ArchKind::Aarch64,
        image: image(&[(0, &start), (0xa00, &handler)]),
        memory: &[(0x4000_0000, 0x3_4000)],
        known: &[
            // What the handler has stored.
            0x4000_fff0,
            // Both parts of the first store, and the page that replaced one.
            0x4003_0ffc,
            0x4003_1003,
            0x4003_3000,
            // A block of zeros over registers that were stored before.
            0x4003_2000,
            0x4003_2030,
            // The last element that the loop has stored.
            0x4003_3008,
        ],
        pages: &[
            (0xffff_ff80_0000_0000, 0x4_0033),
            (0xffff_ff80_0000_1000, 0x4_0031),
            (0x4003_0000, 0x4_0030),
        ],
        has_disk: false,
    }
}

/// Supervisor mode with two address spaces, a page that moves without a fence,
/// and a handler in machine mode that reads with the tables of the guest.
pub fn riscv64() -> Guest {
    let start = words(&[
        0x0000_8137, // 000: lui sp, 0x8
        0x3401_1073, // 004: csrw mscratch, sp
        0x1d00_0293, // 008: li t0, 0x1d0
        0x3052_9073, // 00c: csrw mtvec, t0
        // The lower half has the devices and the memory at their addresses.
        0x0001_04b7, // 010: lui s1, 0x10
        0x02f0_0293, // 014: li t0, 0x2f
        0x0054_b023, // 018: sd t0, 0x0(s1)
        // Behind it are two pages.
        0x0000_4337, // 01c: lui t1, 0x4
        0x4013_0293, // 020: addi t0, t1, 0x401
        0x0054_b423, // 024: sd t0, 0x8(s1)
        0x0001_2937, // 028: lui s2, 0x12
        0x0000_5337, // 02c: lui t1, 0x5
        0x8013_0293, // 030: addi t0, t1, -0x7ff
        0x0001_13b7, // 034: lui t2, 0x11
        0x0053_b023, // 038: sd t0, 0x0(t2)
        0x0000_8337, // 03c: lui t1, 0x8
        0x0073_0293, // 040: addi t0, t1, 0x7
        0x0059_3023, // 044: sd t0, 0x0(s2)
        0x4073_0293, // 048: addi t0, t1, 0x407
        0x0059_3423, // 04c: sd t0, 0x8(s2)
        // Another address space has a page of its own.
        0x0001_49b7, // 050: lui s3, 0x14
        0x02f0_0293, // 054: li t0, 0x2f
        0x0059_b023, // 058: sd t0, 0x0(s3)
        0x0000_5337, // 05c: lui t1, 0x5
        0x4013_0293, // 060: addi t0, t1, 0x401
        0x0059_b423, // 064: sd t0, 0x8(s3)
        0x0000_6337, // 068: lui t1, 0x6
        0x8013_0293, // 06c: addi t0, t1, -0x7ff
        0x0001_53b7, // 070: lui t2, 0x15
        0x0053_b023, // 074: sd t0, 0x0(t2)
        0x0000_9337, // 078: lui t1, 0x9
        0xc073_0293, // 07c: addi t0, t1, -0x3f9
        0x0001_63b7, // 080: lui t2, 0x16
        0x0053_b023, // 084: sd t0, 0x0(t2)
        0x0010_0293, // 088: li t0, 0x1
        0x03f2_9293, // 08c: slli t0, t0, 0x3f
        0x0102_8a13, // 090: addi s4, t0, 0x10
        0x180a_1073, // 094: csrw satp, s4
        0x0010_0a93, // 098: li s5, 0x1
        0x02ca_9a93, // 09c: slli s5, s5, 0x2c
        0x014a_8ab3, // 0a0: add s5, s5, s4
        0x004a_8a93, // 0a4: addi s5, s5, 0x4
        // A timer, and supervisor mode with all registers.
        0x0200_c2b7, // 0a8: lui t0, 0x200c
        0xff82_b283, // 0ac: ld t0, -0x8(t0)
        0x0012_8293, // 0b0: addi t0, t0, 0x1
        0x0200_4337, // 0b4: lui t1, 0x2004
        0x0053_3023, // 0b8: sd t0, 0x0(t1)
        0x0800_0293, // 0bc: li t0, 0x80
        0x3042_9073, // 0c0: csrw mie, t0
        0x0000_32b7, // 0c4: lui t0, 0x3
        0xa002_8293, // 0c8: addi t0, t0, -0x600
        0x3002_9073, // 0cc: csrw mstatus, t0
        0x0dc0_0293, // 0d0: li t0, 0xdc
        0x3412_9073, // 0d4: csrw mepc, t0
        0x3020_0073, // 0d8: mret
        // One store to two pages, which both have another address too.
        0x4000_0437, // 0dc: lui s0, 0x40000
        0x1122_35b7, // 0e0: lui a1, 0x11223
        0x3445_8593, // 0e4: addi a1, a1, 0x344
        0x0215_9613, // 0e8: slli a2, a1, 0x21
        0x00c5_c5b3, // 0ec: xor a1, a1, a2
        0x4000_1537, // 0f0: lui a0, 0x40001
        0xfeb5_3e23, // 0f4: sd a1, -0x4(a0)
        0x0002_1b37, // 0f8: lui s6, 0x21
        0xffcb_2603, // 0fc: lw a2, -0x4(s6)
        0x008b_2023, // 100: sw s0, 0x0(s6)
        0x0005_2683, // 104: lw a3, 0x0(a0)
        // The first page moves. No fence tells it.
        0x0000_92b7, // 108: lui t0, 0x9
        0x8072_8293, // 10c: addi t0, t0, -0x7f9
        0x0059_3023, // 110: sd t0, 0x0(s2)
        0x00b4_0023, // 114: sb a1, 0x0(s0)
        0x0002_2bb7, // 118: lui s7, 0x22
        0x000b_c703, // 11c: lbu a4, 0x0(s7)
        // The other address space.
        0x180a_9073, // 120: csrw satp, s5
        0x0094_3023, // 124: sd s1, 0x0(s0)
        0x00b4_27af, // 128: amoadd.w a5, a1, (s0)
        0x0004_3803, // 12c: ld a6, 0x0(s0)
        0x180a_1073, // 130: csrw satp, s4
        0x0004_4883, // 134: lbu a7, 0x0(s0)
        0x1204_0073, // 138: sfence.vma s0
        0x1290_0073, // 13c: sfence.vma zero, s1
        0x1200_0073, // 140: sfence.vma
        0x000b_c703, // 144: lbu a4, 0x0(s7)
        // Registers of all kinds, partly over a block of zeros.
        0xf205_85d3, // 148: fmv.d.x fa1, a1
        0x02b4_3c27, // 14c: fsd fa1, 0x38(s0)
        0x06b4_2a27, // 150: fsw fa1, 0x74(s0)
        0x0404_0513, // 154: addi a0, s0, 0x40
        0x0045_200f, // 158: cbo.zero (a0)
        0xcd02_72d7, // 15c: vsetivli t0, 0x4, e32, m1, ta, ma
        0x5e05_c0d7, // 160: vmv.v.x v1, a1
        0x0644_0513, // 164: addi a0, s0, 0x64
        0x0205_60a7, // 168: vse32.v v1, (a0)
        0x0a05_6107, // 16c: vlse32.v v2, (a0), zero
        0x4220_2657, // 170: vmv.x.s a2, v2
        0x0644_3607, // 174: fld fa2, 0x64(s0)
        0x0000_0073, // 178: ecall
        0xc000_1073, // 17c: unimp
        // An atomic loop until the timer has interrupted four times.
        0x1004_32af, // 180: lr.d t0, (s0)
        0x0032_8293, // 184: addi t0, t0, 0x3
        0x1854_332f, // 188: sc.d t1, t0, (s0)
        0xfe03_1ae3, // 18c: bnez t1, 0x180
        0x07f2_f313, // 190: andi t1, t0, 0x7f
        0x0033_1313, // 194: slli t1, t1, 0x3
        0x0083_0333, // 198: add t1, t1, s0
        0x1053_3023, // 19c: sd t0, 0x100(t1)
        0xe054_33af, // 1a0: amomaxu.d t2, t0, (s0)
        0x0244_2303, // 1a4: lw t1, 0x24(s0)
        0x0002_4337, // 1a8: lui t1, 0x24
        0x0003_6303, // 1ac: lwu t1, 0x0(t1)
        0x0043_3313, // 1b0: sltiu t1, t1, 0x4
        0xfc03_16e3, // 1b4: bnez t1, 0x180
        0x0010_0537, // 1b8: lui a0, 0x100
        0x0000_55b7, // 1bc: lui a1, 0x5
        0x5555_8593, // 1c0: addi a1, a1, 0x555
        0x00b5_2023, // 1c4: sw a1, 0x0(a0)
        0x0000_006f, // 1c8: j 0x1c8
    ]);
    let handler = words(&[
        0x3401_1173, // 1d0: csrrw sp, mscratch, sp
        0xfe51_3c23, // 1d4: sd t0, -0x8(sp)
        0xfe61_3823, // 1d8: sd t1, -0x10(sp)
        0x3420_22f3, // 1dc: csrr t0, mcause
        0x0202_c663, // 1e0: bltz t0, 0x20c
        // Continues behind the instruction. Reads with the tables of the guest.
        0x3410_22f3, // 1e4: csrr t0, mepc
        0x0042_8293, // 1e8: addi t0, t0, 0x4
        0x3412_9073, // 1ec: csrw mepc, t0
        0x0002_02b7, // 1f0: lui t0, 0x20
        0x3002_a073, // 1f4: csrs mstatus, t0
        0x4000_0337, // 1f8: lui t1, 0x40000
        0x0003_3303, // 1fc: ld t1, 0x0(t1)
        0x3002_b073, // 200: csrc mstatus, t0
        0xfe61_3423, // 204: sd t1, -0x18(sp)
        0x0280_006f, // 208: j 0x230
        // Counts, and starts the timer again.
        0x0200_c2b7, // 20c: lui t0, 0x200c
        0xff82_b283, // 210: ld t0, -0x8(t0)
        0x0012_8293, // 214: addi t0, t0, 0x1
        0x0200_4337, // 218: lui t1, 0x2004
        0x0053_3023, // 21c: sd t0, 0x0(t1)
        0x0002_42b7, // 220: lui t0, 0x24
        0x0002_a303, // 224: lw t1, 0x0(t0)
        0x0013_0313, // 228: addi t1, t1, 0x1
        0x0062_a023, // 22c: sw t1, 0x0(t0)
        0xff01_3303, // 230: ld t1, -0x10(sp)
        0xff81_3283, // 234: ld t0, -0x8(sp)
        0x3401_1173, // 238: csrrw sp, mscratch, sp
        0x3020_0073, // 23c: mret
    ]);
    Guest {
        arch: ArchKind::Riscv64,
        image: image(&[(0, &start), (0x1d0, &handler)]),
        memory: &[(0, 0x2_5000)],
        known: &[
            // What the handler has read with the tables of the guest.
            0x7fe8, // Entries that the CPU has marked, one of them after a change.
            0x1_0000, 0x1_2000,
            // Both parts of the first store, and the page that replaced one.
            0x2_0ffc, 0x2_1003, 0x2_2000,
            // A block of zeros, and vector elements over it.
            0x2_2040, 0x2_2073,
            // The page of the other address space, and the interrupts.
            0x2_3000, 0x2_4000,
        ],
        pages: &[(0x4000_0000, 0x22), (0x4000_1000, 0x21), (0x2_4000, 0x24)],
        has_disk: false,
    }
}
