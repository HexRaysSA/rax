//! Programs for the boards with a 32-bit ARM CPU. The encodings are those of
//! LLVM 23.

use super::paged::{Guest, image, words};
use rax_core::guest::ArchKind;

/// Two values, and what a program stores to switch the board off.
const DATA: [u32; 4] = [0x1122_3344, 0x4055_6677, 0xdead_0ff0, 0];

/// Eight times `ldr pc, [pc, #0x18]`, and the addresses of the handlers for
/// undefined instructions, for SVC, for data aborts and for interrupts.
fn vectors([undefined, service, abort, interrupt]: [u32; 4]) -> Vec<u8> {
    let handlers = [0, undefined, service, 0, abort, 0, interrupt, 0];
    [words(&[0xe59f_f018; 8]), words(&handlers)].concat()
}

/// ARMv6 with two address spaces in the lower half, data in both orders of the
/// bytes, and exclusive accesses.
pub fn armv6() -> Guest {
    let start = words(&[
        0xe3a0_a205, // 000: mov r10, #0x50000000
        0xe28a_9909, // 004: add r9, r10, #0x24000
        // Every mode of an exception has a stack.
        0xf102_0012, // 008: cps #0x12
        0xe28a_da11, // 00c: add sp, r10, #0x11000
        0xf102_0017, // 010: cps #0x17
        0xe28a_db42, // 014: add sp, r10, #0x10800
        0xf102_001b, // 018: cps #0x1b
        0xe28a_db43, // 01c: add sp, r10, #0x10c00
        0xf102_0013, // 020: cps #0x13
        0xe28a_da12, // 024: add sp, r10, #0x12000
        0xe28f_0fc6, // 028: add r0, pc, #0x318
        0xe1a0_b009, // 02c: mov r11, r9
        0xe8b0_01fe, // 030: ldm r0!, {r1-r8}
        0xe8ab_01fe, // 034: stm r11!, {r1-r8}
        0xe8b0_01fe, // 038: ldm r0!, {r1-r8}
        0xe8ab_01fe, // 03c: stm r11!, {r1-r8}
        // Both address spaces have the memory and the devices at their addresses.
        0xe28a_0905, // 040: add r0, r10, #0x14000
        0xe28a_1a12, // 044: add r1, r10, #0x12000
        0xe280_4a01, // 048: add r4, r0, #0x1000
        0xe284_5a02, // 04c: add r5, r4, #0x2000
        0xe3a0_2b03, // 050: mov r2, #0xc00
        0xe382_2002, // 054: orr r2, r2, #2
        0xe182_300a, // 058: orr r3, r2, r10
        0xe584_3400, // 05c: str r3, [r4, #0x400]
        0xe585_3400, // 060: str r3, [r5, #0x400]
        0xe382_3471, // 064: orr r3, r2, #0x71000000
        0xe383_3602, // 068: orr r3, r3, #0x200000
        0xe584_3c48, // 06c: str r3, [r4, #0xc48]
        0xe382_347e, // 070: orr r3, r2, #0x7e000000
        0xe584_3f80, // 074: str r3, [r4, #0xf80]
        0xe382_347f, // 078: orr r3, r2, #0x7f000000
        0xe584_3fc0, // 07c: str r3, [r4, #0xfc0]
        // The first MiB has the vectors and a page of each address space.
        0xe281_3b01, // 080: add r3, r1, #0x400
        0xe383_3001, // 084: orr r3, r3, #1
        0xe580_3000, // 088: str r3, [r0]
        0xe283_3b01, // 08c: add r3, r3, #0x400
        0xe280_6a02, // 090: add r6, r0, #0x2000
        0xe586_3000, // 094: str r3, [r6]
        0xe389_3032, // 098: orr r3, r9, #0x32
        0xe581_3400, // 09c: str r3, [r1, #0x400]
        0xe581_3800, // 0a0: str r3, [r1, #0x800]
        0xe28a_7e83, // 0a4: add r7, r10, #0x830
        0xe387_7002, // 0a8: orr r7, r7, #2
        0xe287_3a22, // 0ac: add r3, r7, #0x22000
        0xe581_3404, // 0b0: str r3, [r1, #0x404]
        0xe287_3a23, // 0b4: add r3, r7, #0x23000
        0xe581_3804, // 0b8: str r3, [r1, #0x804]
        // The upper half has two small pages and a large one.
        0xe28a_6a1a, // 0bc: add r6, r10, #0x1a000
        0xe381_3001, // 0c0: orr r3, r1, #1
        0xe586_3000, // 0c4: str r3, [r6]
        0xe287_3802, // 0c8: add r3, r7, #0x20000
        0xe581_3000, // 0cc: str r3, [r1]
        0xe287_3a21, // 0d0: add r3, r7, #0x21000
        0xe3c3_3b02, // 0d4: bic r3, r3, #0x800
        0xe581_3004, // 0d8: str r3, [r1, #4]
        0xe28a_3803, // 0dc: add r3, r10, #0x30000
        0xe383_3031, // 0e0: orr r3, r3, #0x31
        0xe281_6040, // 0e4: add r6, r1, #0x40
        0xe3a0_8010, // 0e8: mov r8, #0x10
        0xe486_3004, // 0ec: str r3, [r6], #4
        0xe258_8001, // 0f0: subs r8, r8, #1
        0x1aff_fffc, // 0f4: bne 0ec
        0xee02_0f10, // 0f8: mcr p15, 0, r0, c2, c0, 0
        0xe28a_3906, // 0fc: add r3, r10, #0x18000
        0xee02_3f30, // 100: mcr p15, 0, r3, c2, c0, 1
        0xe3a0_3001, // 104: mov r3, #1
        0xee02_3f50, // 108: mcr p15, 0, r3, c2, c0, 2
        0xee03_3f10, // 10c: mcr p15, 0, r3, c3, c0, 0
        0xee0d_3f30, // 110: mcr p15, 0, r3, c13, c0, 1
        0xee08_3f17, // 114: mcr p15, 0, r3, c8, c7, 0
        0xe3a0_360f, // 118: mov r3, #0xf00000
        0xee01_3f50, // 11c: mcr p15, 0, r3, c1, c0, 2
        0xee11_3f10, // 120: mrc p15, 0, r3, c1, c0, 0
        0xe383_3503, // 124: orr r3, r3, #0xc00000
        0xe383_3001, // 128: orr r3, r3, #1
        0xe3c3_3a02, // 12c: bic r3, r3, #0x2000
        0xee01_3f10, // 130: mcr p15, 0, r3, c1, c0, 0
        0xee07_3f95, // 134: mcr p15, 0, r3, c7, c5, 4
        0xe3a0_3101, // 138: mov r3, #0x40000000
        0xeee8_3a10, // 13c: vmsr fpexc, r3
        // One store to two pages, which both have another address too.
        0xe3a0_b102, // 140: mov r11, #0x80000000
        0xe28f_4f7b, // 144: add r4, pc, #0x1ec
        0xe1c4_40d0, // 148: ldrd r4, r5, [r4]
        0xe28b_6a01, // 14c: add r6, r11, #0x1000
        0xe506_4002, // 150: str r4, [r6, #-2]
        0xe28a_8a21, // 154: add r8, r10, #0x21000
        0xe1d8_70b0, // 158: ldrh r7, [r8]
        0xe588_8004, // 15c: str r8, [r8, #4]
        0xe596_7004, // 160: ldr r7, [r6, #4]
        // The first page moves. Nothing tells it.
        0xe28a_3a25, // 164: add r3, r10, #0x25000
        0xe383_3032, // 168: orr r3, r3, #0x32
        0xe581_3000, // 16c: str r3, [r1]
        0xe5cb_4000, // 170: strb r4, [r11]
        0xe28a_8a25, // 174: add r8, r10, #0x25000
        0xe5d8_7000, // 178: ldrb r7, [r8]
        0xee08_bf37, // 17c: mcr p15, 0, r11, c8, c7, 1
        0xe5db_7001, // 180: ldrb r7, [r11, #1]
        // The other address space, which has a page of its own.
        0xe3a0_ca01, // 184: mov r12, #0x1000
        0xe58c_4000, // 188: str r4, [r12]
        0xe280_3a02, // 18c: add r3, r0, #0x2000
        0xee02_3f10, // 190: mcr p15, 0, r3, c2, c0, 0
        0xe3a0_3002, // 194: mov r3, #2
        0xee0d_3f30, // 198: mcr p15, 0, r3, c13, c0, 1
        0xe1cc_60d0, // 19c: ldrd r6, r7, [r12]
        0xe1cc_40f8, // 1a0: strd r4, r5, [r12, #8]
        0xe10c_7094, // 1a4: swp r7, r4, [r12]
        0xe28c_3009, // 1a8: add r3, r12, #9
        0xe143_7095, // 1ac: swpb r7, r5, [r3]
        0xf101_0200, // 1b0: setend be
        0xe58c_4010, // 1b4: str r4, [r12, #0x10]
        0xe1dc_71b0, // 1b8: ldrh r7, [r12, #0x10]
        0xe98c_00f0, // 1bc: stmib r12, {r4-r7}
        0xe1cc_42f0, // 1c0: strd r4, r5, [r12, #0x20]
        0xe89c_000c, // 1c4: ldm r12, {r2, r3}
        0xf101_0000, // 1c8: setend le
        0xe4ac_5004, // 1cc: strt r5, [r12], #4
        0xe3a0_3002, // 1d0: mov r3, #2
        0xee08_3f57, // 1d4: mcr p15, 0, r3, c8, c7, 2
        0xee02_0f10, // 1d8: mcr p15, 0, r0, c2, c0, 0
        0xe3a0_3001, // 1dc: mov r3, #1
        0xee0d_3f30, // 1e0: mcr p15, 0, r3, c13, c0, 1
        0xe3a0_ca01, // 1e4: mov r12, #0x1000
        0xe59c_6000, // 1e8: ldr r6, [r12]
        // Floating-point registers, partly over two pages.
        0xe28f_3f51, // 1ec: add r3, pc, #0x144
        0xed93_0b00, // 1f0: vldr d0, [r3]
        0xeeb0_1b40, // 1f4: vmov.f64 d1, d0
        0xeef7_2bc1, // 1f8: vcvt.f32.f64 s5, d1
        0xe28b_3a01, // 1fc: add r3, r11, #0x1000
        0xe243_300c, // 200: sub r3, r3, #0xc
        0xeca3_0b06, // 204: vstmia r3!, {d0, d1, d2}
        0xedc3_2a00, // 208: vstr s5, [r3]
        0xed13_3b02, // 20c: vldr d3, [r3, #-8]
        // A large page.
        0xe28b_3906, // 210: add r3, r11, #0x18000
        0xe1c3_58b0, // 214: strh r5, [r3, #0x80]
        0xe1d3_78d1, // 218: ldrsb r7, [r3, #0x81]
        // Three exceptions, and Thumb.
        0xe3a0_3209, // 21c: mov r3, #0x90000000
        0xe593_3000, // 220: ldr r3, [r3]
        0xef00_0007, // 224: svc #7
        0xe7f0_00f0, // 228: udf #0
        0xe1a0_600b, // 22c: mov r6, r11
        0xfa00_0025, // 230: blx 2cc
        // A timer that expires after 200 instructions.
        0xe3a0_8471, // 234: mov r8, #0x71000000
        0xe288_8602, // 238: add r8, r8, #0x200000
        0xe3a0_3201, // 23c: mov r3, #0x10000000
        0xe588_3010, // 240: str r3, [r8, #0x10]
        0xe3a0_847f, // 244: mov r8, #0x7f000000
        0xe288_8a06, // 248: add r8, r8, #0x6000
        0xe3a0_30c8, // 24c: mov r3, #200
        0xe588_303c, // 250: str r3, [r8, #0x3c]
        0xe3a0_3010, // 254: mov r3, #0x10
        0xe588_3044, // 258: str r3, [r8, #0x44]
        0xe3a0_3602, // 25c: mov r3, #0x200000
        0xe588_3008, // 260: str r3, [r8, #8]
        0xe3a0_3605, // 264: mov r3, #0x500000
        0xe588_3008, // 268: str r3, [r8, #8]
        0xf108_0080, // 26c: cpsie i
        // Atomic loops until it has interrupted four times.
        0xe3a0_8b02, // 270: mov r8, #0x800
        0xe19b_1f9f, // 274: ldrex r1, [r11]
        0xe281_1003, // 278: add r1, r1, #3
        0xe18b_2f91, // 27c: strex r2, r1, [r11]
        0xe352_0000, // 280: cmp r2, #0
        0x1aff_fffa, // 284: bne 274
        0xe201_207f, // 288: and r2, r1, #0x7f
        0xe08b_2182, // 28c: add r2, r11, r2, lsl #3
        0xe1b2_6f9f, // 290: ldrexd r6, r7, [r2]
        0xe096_6001, // 294: adds r6, r6, r1
        0xe1a2_3f96, // 298: strexd r3, r6, r7, [r2]
        0xe1c2_3f96, // 29c: strexb r3, r6, [r2]
        0xe582_3400, // 2a0: str r3, [r2, #0x400]
        0xe598_1000, // 2a4: ldr r1, [r8]
        0xe351_0004, // 2a8: cmp r1, #4
        0x3aff_fff0, // 2ac: blo 274
        0xf10c_0080, // 2b0: cpsid i
        0xe3a0_347e, // 2b4: mov r3, #0x7e000000
        0xe283_3a0e, // 2b8: add r3, r3, #0xe000
        0xe28f_2074, // 2bc: add r2, pc, #0x74
        0xe592_2008, // 2c0: ldr r2, [r2, #8]
        0xe583_2000, // 2c4: str r2, [r3]
        0xeaff_fffe, // 2c8: b 2c8
        0x2433_b510, // 2cc: push {r4, lr}; movs r4, #0x33
        0xbd10_5534, // 2d0: strb r4, [r6, r4]; pop {r4, pc}
        // An interrupt.
        0xe24e_e004, // 2d4: sub lr, lr, #4
        0xf96d_0512, // 2d8: srsdb sp!, #0x12
        0xe92d_0003, // 2dc: push {r0, r1}
        0xe3a0_0b02, // 2e0: mov r0, #0x800
        0xe590_1000, // 2e4: ldr r1, [r0]
        0xe281_1001, // 2e8: add r1, r1, #1
        0xe580_1000, // 2ec: str r1, [r0]
        0xe3a0_047f, // 2f0: mov r0, #0x7f000000
        0xe280_0a06, // 2f4: add r0, r0, #0x6000
        0xe3a0_1e21, // 2f8: mov r1, #0x210
        0xe580_1044, // 2fc: str r1, [r0, #0x44]
        0xe8bd_0003, // 300: pop {r0, r1}
        0xf8bd_0a00, // 304: rfeia sp!
        // Continues behind an instruction that cannot read.
        0xe24e_e004, // 308: sub lr, lr, #4
        0xe92d_4001, // 30c: push {r0, lr}
        0xee16_0f10, // 310: mrc p15, 0, r0, c6, c0, 0
        0xe50d_0004, // 314: str r0, [sp, #-4]
        0xe8fd_8001, // 318: ldm sp!, {r0, pc}^
        // Reads the number of the SVC.
        0xe92d_4001, // 31c: push {r0, lr}
        0xe51e_0004, // 320: ldr r0, [lr, #-4]
        0xe50d_0004, // 324: str r0, [sp, #-4]
        0xe8fd_8001, // 328: ldm sp!, {r0, pc}^
        // Continues behind an instruction that does not exist.
        0xe50d_e004, // 32c: str lr, [sp, #-4]
        0xe1b0_f00e, // 330: movs pc, lr
    ]);
    let vectors = vectors([0x5000_832c, 0x5000_831c, 0x5000_8308, 0x5000_82d4]);
    Guest {
        arch: ArchKind::Armv7a,
        image: image(&[(0, &start), (0x338, &words(&DATA)), (0x348, &vectors)]),
        memory: &[(0x5000_0000, 0x4_0000)],
        known: &[
            // Both parts of the first store, and the page that replaced one.
            0x5002_0ffe,
            0x5002_1001,
            0x5002_5000,
            // The page of each address space, one of them with the lowest byte at
            // the highest address.
            0x5002_2000,
            0x5002_3013,
            // A floating-point register in the second page, and the large page.
            0x5002_100b,
            0x5003_8081,
            // What Thumb code has stored, and the number of interrupts.
            0x5002_5033,
            0x5002_4800,
        ],
        pages: &[
            (0x8000_0000, 0x5_0025),
            (0x8000_1000, 0x5_0021),
            (0x8001_8000, 0x5_0038),
            (0, 0x5_0024),
            (0x5000_8000, 0x5_0008),
        ],
        has_disk: false,
    }
}

/// ARMv5 with processes that find other pages at the same addresses, tiny pages,
/// and memory at the processor that covers a page.
pub fn armv5() -> Guest {
    let start = words(&[
        // Every mode of an exception has a stack.
        0xe321_f0d2, // 000: msr cpsr_c, #0xd2
        0xe3a0_da11, // 004: mov sp, #0x11000
        0xe321_f0d7, // 008: msr cpsr_c, #0xd7
        0xe3a0_db42, // 00c: mov sp, #0x10800
        0xe321_f0db, // 010: msr cpsr_c, #0xdb
        0xe3a0_db43, // 014: mov sp, #0x10c00
        0xe321_f0d3, // 018: msr cpsr_c, #0xd3
        0xe3a0_da12, // 01c: mov sp, #0x12000
        0xe28f_0d0b, // 020: add r0, pc, #0x2c0
        0xe3a0_b000, // 024: mov r11, #0
        0xe8b0_01fe, // 028: ldm r0!, {r1-r8}
        0xe8ab_01fe, // 02c: stm r11!, {r1-r8}
        0xe8b0_01fe, // 030: ldm r0!, {r1-r8}
        0xe8ab_01fe, // 034: stm r11!, {r1-r8}
        // The memory and the devices have their addresses, and process 1 finds the
        // first MiB there too.
        0xe3a0_0905, // 038: mov r0, #0x14000
        0xe3a0_1a12, // 03c: mov r1, #0x12000
        0xe3a0_2b03, // 040: mov r2, #0xc00
        0xe382_2012, // 044: orr r2, r2, #0x12
        0xe580_2000, // 048: str r2, [r0]
        0xe580_2080, // 04c: str r2, [r0, #0x80]
        0xe382_3201, // 050: orr r3, r2, #0x10000000
        0xe580_3400, // 054: str r3, [r0, #0x400]
        0xe283_3601, // 058: add r3, r3, #0x100000
        0xe580_3404, // 05c: str r3, [r0, #0x404]
        // The second MiB has a page of each process.
        0xe381_3011, // 060: orr r3, r1, #0x11
        0xe283_3b01, // 064: add r3, r3, #0x400
        0xe580_3004, // 068: str r3, [r0, #4]
        0xe283_3b01, // 06c: add r3, r3, #0x400
        0xe580_3084, // 070: str r3, [r0, #0x84]
        0xe3a0_7eff, // 074: mov r7, #0xff0
        0xe387_7002, // 078: orr r7, r7, #2
        0xe287_3a22, // 07c: add r3, r7, #0x22000
        0xe581_3400, // 080: str r3, [r1, #0x400]
        0xe287_3a23, // 084: add r3, r7, #0x23000
        0xe581_3800, // 088: str r3, [r1, #0x800]
        // The fourth one is for the memory at the processor.
        0xe580_200c, // 08c: str r2, [r0, #0xc]
        // Two small pages, one with parts that have different rights, and four tiny
        // ones.
        0xe280_4a02, // 090: add r4, r0, #0x2000
        0xe381_3011, // 094: orr r3, r1, #0x11
        0xe584_3000, // 098: str r3, [r4]
        0xe287_3802, // 09c: add r3, r7, #0x20000
        0xe581_3000, // 0a0: str r3, [r1]
        0xe243_3b01, // 0a4: sub r3, r3, #0x400
        0xe283_3a01, // 0a8: add r3, r3, #0x1000
        0xe581_3004, // 0ac: str r3, [r1, #4]
        0xe281_5a01, // 0b0: add r5, r1, #0x1000
        0xe385_3013, // 0b4: orr r3, r5, #0x13
        0xe584_3004, // 0b8: str r3, [r4, #4]
        0xe3a0_3a26, // 0bc: mov r3, #0x26000
        0xe383_3033, // 0c0: orr r3, r3, #0x33
        0xe3a0_8004, // 0c4: mov r8, #4
        0xe485_3004, // 0c8: str r3, [r5], #4
        0xe283_3b01, // 0cc: add r3, r3, #0x400
        0xe258_8001, // 0d0: subs r8, r8, #1
        0x1aff_fffb, // 0d4: bne 0c8
        0xee02_0f10, // 0d8: mcr p15, 0, r0, c2, c0, 0
        0xe3a0_3001, // 0dc: mov r3, #1
        0xee03_3f10, // 0e0: mcr p15, 0, r3, c3, c0, 0
        0xee08_3f17, // 0e4: mcr p15, 0, r3, c8, c7, 0
        0xee11_3f10, // 0e8: mrc p15, 0, r3, c1, c0, 0
        0xe383_3001, // 0ec: orr r3, r3, #1
        0xe3c3_3a02, // 0f0: bic r3, r3, #0x2000
        0xee01_3f10, // 0f4: mcr p15, 0, r3, c1, c0, 0
        0xe3a0_3101, // 0f8: mov r3, #0x40000000
        0xeee8_3a10, // 0fc: vmsr fpexc, r3
        // One instruction that stores to two pages, which have another address too.
        0xe3a0_b102, // 100: mov r11, #0x80000000
        0xe28f_4f73, // 104: add r4, pc, #0x1cc
        0xe1c4_40d0, // 108: ldrd r4, r5, [r4]
        0xe28b_6a01, // 10c: add r6, r11, #0x1000
        0xe246_3008, // 110: sub r3, r6, #8
        0xe883_00f0, // 114: stm r3, {r4-r7}
        0xe3a0_8a21, // 118: mov r8, #0x21000
        0xe1d8_70b0, // 11c: ldrh r7, [r8]
        0xe588_8004, // 120: str r8, [r8, #4]
        0xe596_7004, // 124: ldr r7, [r6, #4]
        // The first page moves. Nothing tells it.
        0xe3a0_3a25, // 128: mov r3, #0x25000
        0xe383_3eff, // 12c: orr r3, r3, #0xff0
        0xe383_3002, // 130: orr r3, r3, #2
        0xe581_3000, // 134: str r3, [r1]
        0xe5cb_4000, // 138: strb r4, [r11]
        0xe3a0_8a25, // 13c: mov r8, #0x25000
        0xe5d8_7000, // 140: ldrb r7, [r8]
        0xee08_bf37, // 144: mcr p15, 0, r11, c8, c7, 1
        0xe5db_7001, // 148: ldrb r7, [r11, #1]
        // Tiny pages.
        0xe28b_3601, // 14c: add r3, r11, #0x100000
        0xe583_47fc, // 150: str r4, [r3, #0x7fc]
        0xe583_5c00, // 154: str r5, [r3, #0xc00]
        0xe283_3b03, // 158: add r3, r3, #0xc00
        0xe1d3_70b2, // 15c: ldrh r7, [r3, #2]
        // The other process, which has a page of its own.
        0xe3a0_c601, // 160: mov r12, #0x100000
        0xe58c_4000, // 164: str r4, [r12]
        0xe3a0_3402, // 168: mov r3, #0x2000000
        0xee0d_3f10, // 16c: mcr p15, 0, r3, c13, c0, 0
        0xe1cc_60d0, // 170: ldrd r6, r7, [r12]
        0xe1cc_40f8, // 174: strd r4, r5, [r12, #8]
        0xe10c_7094, // 178: swp r7, r4, [r12]
        0xe28c_3009, // 17c: add r3, r12, #9
        0xe143_7095, // 180: swpb r7, r5, [r3]
        0xe4ac_5004, // 184: strt r5, [r12], #4
        0xe3a0_3000, // 188: mov r3, #0
        0xee0d_3f10, // 18c: mcr p15, 0, r3, c13, c0, 0
        0xe3a0_c601, // 190: mov r12, #0x100000
        0xe59c_6000, // 194: ldr r6, [r12]
        // Floating-point registers over two pages.
        0xe28f_3f4e, // 198: add r3, pc, #0x138
        0xed93_0b00, // 19c: vldr d0, [r3]
        0xeeb0_1b40, // 1a0: vmov.f64 d1, d0
        0xeef7_2bc1, // 1a4: vcvt.f32.f64 s5, d1
        0xe28b_3a01, // 1a8: add r3, r11, #0x1000
        0xe243_300c, // 1ac: sub r3, r3, #0xc
        0xeca3_0b06, // 1b0: vstmia r3!, {d0, d1, d2}
        0xedc3_2a00, // 1b4: vstr s5, [r3]
        0xed13_3b02, // 1b8: vldr d3, [r3, #-8]
        // The memory at the processor covers that of the machine for a while.
        0xe3a0_3603, // 1bc: mov r3, #0x300000
        0xe283_390a, // 1c0: add r3, r3, #0x28000
        0xe583_4000, // 1c4: str r4, [r3]
        0xe383_2001, // 1c8: orr r2, r3, #1
        0xee09_2f11, // 1cc: mcr p15, 0, r2, c9, c1, 0
        0xe583_5000, // 1d0: str r5, [r3]
        0xe593_7000, // 1d4: ldr r7, [r3]
        0xee09_3f11, // 1d8: mcr p15, 0, r3, c9, c1, 0
        0xe593_7000, // 1dc: ldr r7, [r3]
        0xe583_b004, // 1e0: str r11, [r3, #4]
        // Three exceptions, and Thumb.
        0xe3a0_3209, // 1e4: mov r3, #0x90000000
        0xe593_3000, // 1e8: ldr r3, [r3]
        0xef00_0007, // 1ec: svc #7
        0xe7f0_00f0, // 1f0: udf #0
        0xe1a0_600b, // 1f4: mov r6, r11
        0xfa00_001d, // 1f8: blx 274
        // A timer that expires after 200 instructions.
        0xe3a0_8201, // 1fc: mov r8, #0x10000000
        0xe288_8705, // 200: add r8, r8, #0x140000
        0xe3a0_3010, // 204: mov r3, #0x10
        0xe588_3010, // 208: str r3, [r8, #0x10]
        0xe288_8aa2, // 20c: add r8, r8, #0xa2000
        0xe3a0_30c8, // 210: mov r3, #200
        0xe588_3000, // 214: str r3, [r8]
        0xe3a0_30e2, // 218: mov r3, #0xe2
        0xe588_3008, // 21c: str r3, [r8, #8]
        0xe321_f053, // 220: msr cpsr_c, #0x53
        // A loop until it has interrupted four times.
        0xe3a0_8b02, // 224: mov r8, #0x800
        0xe10b_109b, // 228: swp r1, r11, [r11]
        0xe281_1003, // 22c: add r1, r1, #3
        0xe58b_1000, // 230: str r1, [r11]
        0xe201_207f, // 234: and r2, r1, #0x7f
        0xe08b_2182, // 238: add r2, r11, r2, lsl #3
        0xe1c2_60d0, // 23c: ldrd r6, r7, [r2]
        0xe096_6001, // 240: adds r6, r6, r1
        0xe1c2_60f0, // 244: strd r6, r7, [r2]
        0xe5c2_6400, // 248: strb r6, [r2, #0x400]
        0xe598_1000, // 24c: ldr r1, [r8]
        0xe351_0004, // 250: cmp r1, #4
        0x3aff_fff3, // 254: blo 228
        0xe321_f0d3, // 258: msr cpsr_c, #0xd3
        0xe3a0_3201, // 25c: mov r3, #0x10000000
        0xe283_3a0e, // 260: add r3, r3, #0xe000
        0xe28f_206c, // 264: add r2, pc, #0x6c
        0xe592_2008, // 268: ldr r2, [r2, #8]
        0xe583_2000, // 26c: str r2, [r3]
        0xeaff_fffe, // 270: b 270
        0x2433_b510, // 274: push {r4, lr}; movs r4, #0x33
        0xbd10_5534, // 278: strb r4, [r6, r4]; pop {r4, pc}
        // An interrupt.
        0xe24e_e004, // 27c: sub lr, lr, #4
        0xe92d_4003, // 280: push {r0, r1, lr}
        0xe3a0_0b02, // 284: mov r0, #0x800
        0xe590_1000, // 288: ldr r1, [r0]
        0xe281_1001, // 28c: add r1, r1, #1
        0xe580_1000, // 290: str r1, [r0]
        0xe3a0_0201, // 294: mov r0, #0x10000000
        0xe280_081e, // 298: add r0, r0, #0x1e0000
        0xe280_0a02, // 29c: add r0, r0, #0x2000
        0xe580_100c, // 2a0: str r1, [r0, #0xc]
        0xe8fd_8003, // 2a4: ldm sp!, {r0, r1, pc}^
        // Continues behind an instruction that cannot read.
        0xe24e_e004, // 2a8: sub lr, lr, #4
        0xe92d_4001, // 2ac: push {r0, lr}
        0xee16_0f10, // 2b0: mrc p15, 0, r0, c6, c0, 0
        0xe50d_0004, // 2b4: str r0, [sp, #-4]
        0xe8fd_8001, // 2b8: ldm sp!, {r0, pc}^
        // Reads the number of the SVC.
        0xe92d_4001, // 2bc: push {r0, lr}
        0xe51e_0004, // 2c0: ldr r0, [lr, #-4]
        0xe50d_0004, // 2c4: str r0, [sp, #-4]
        0xe8fd_8001, // 2c8: ldm sp!, {r0, pc}^
        // Continues behind an instruction that does not exist.
        0xe50d_e004, // 2cc: str lr, [sp, #-4]
        0xe1b0_f00e, // 2d0: movs pc, lr
    ]);
    let vectors = vectors([0x82cc, 0x82bc, 0x82a8, 0x827c]);
    Guest {
        arch: ArchKind::Armv5tej,
        image: image(&[(0, &start), (0x2d8, &words(&DATA)), (0x2e8, &vectors)]),
        memory: &[(0, 0x2_9000)],
        known: &[
            // Both parts of the first store, and the page that replaced one.
            0x2_0ffc, 0x2_1007, 0x2_5000, // Two of the tiny pages.
            0x2_67ff, 0x2_6c00, // The page of each process.
            0x2_2000, 0x2_3009, // What the memory at the processor has covered.
            0x2_8000, 0x2_8004, // What Thumb code has stored, and the interrupts.
            0x2_5033, 0x800,
        ],
        pages: &[
            (0x8000_0000, 0x25),
            (0x8000_1000, 0x21),
            (0x8010_0000, 0x26),
            (0x10_0000, 0x22),
            (0x32_8000, 0x28),
            (0x8000, 8),
        ],
        has_disk: false,
    }
}
