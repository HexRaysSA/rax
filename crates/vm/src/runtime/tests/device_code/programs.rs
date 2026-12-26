//! The guest side of the exchange with a device, for every instruction set.
//!
//! Each program is loaded at [`PROGRAM`](super::PROGRAM) and handles requests
//! in the same way. `page` stands for [`PAGE`](super::PAGE). `mailbox` is in a
//! register from the start, because each processor has its own:
//!
//! ```text
//! for request in 1.. {
//!     while mailbox[0] != request {}
//!     sum = 0
//!     if request is odd {
//!         // The page holds code.
//!         synchronize the instruction stream
//!         200 times { sum += (page - 4)(); sum += page() }
//!     } else {
//!         // The page holds data.
//!         for word in the first 16 words of the page { sum += word }
//!         write the request to another word of the page
//!     }
//!     mailbox[2] = sum
//!     mailbox[3] = request
//! }
//! ```
//!
//! The word before the page is a no-operation, so one of the two calls starts
//! in a page that no device replaces.

/// The program of one instruction set.
pub(super) struct Program {
    pub code: Vec<u8>,
    /// The no-operation before the page.
    pub nop: [u8; 4],
    /// The instruction that writes the page.
    store: [u8; 4],
    /// A function that returns the value.
    pub function: fn(u8) -> Vec<u8>,
}

impl Program {
    /// The same program without its store to the page.
    pub fn read_only(mut self) -> Self {
        let mut words = self.code.windows(4);
        let store = words.position(|word| word == self.store).unwrap();
        self.code[store..store + 4].copy_from_slice(&self.nop);
        self
    }

    /// The same x86 program, which executes `instruction` after each look at the
    /// mailbox that finds no new request.
    pub fn waiting_with(mut self, instruction: &[u8]) -> Self {
        /// The end of the branch in the loop.
        const BRANCH_END: usize = X86_WAIT + 7;
        assert_eq!(self.code[BRANCH_END - 2..BRANCH_END], [0x75, 0xF9]);
        self.code[BRANCH_END - 1] = (self.code.len() - BRANCH_END) as u8;
        self.code.extend(instruction);
        let distance = self.code.len() + 2 - X86_WAIT;
        self.code.extend([0xEB, (distance as u8).wrapping_neg()]); // jmp wait
        self
    }
}

/// The place of the loop that waits for a request in the program of [`x86`].
pub(super) const X86_WAIT: usize = 11;

fn words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn halves(halves: &[u16]) -> Vec<u8> {
    halves.iter().flat_map(|half| half.to_le_bytes()).collect()
}

/// How an x86 program makes the processor use code that a device wrote.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum X86Sync {
    Cpuid,
    /// Reload CR3 with the same value.
    ReloadCr3,
    /// Change bit 13 of CR3, which selects another page table.
    SwitchCr3,
}

/// 64-bit mode, with the mailbox in RSI.
pub(super) fn x86(sync: X86Sync) -> Program {
    let sync: [u8; 10] = match sync {
        // xor eax, eax; cpuid; nop
        X86Sync::Cpuid => [0x31, 0xC0, 0x0F, 0xA2, 0x66, 0x0F, 0x1F, 0x44, 0, 0],
        // mov rax, cr3; nop; mov cr3, rax
        X86Sync::ReloadCr3 => [0x0F, 0x20, 0xD8, 0x0F, 0x1F, 0x40, 0, 0x0F, 0x22, 0xD8],
        // mov rax, cr3; btc eax, 13; mov cr3, rax
        X86Sync::SwitchCr3 => [0x0F, 0x20, 0xD8, 0x0F, 0xBA, 0xF8, 13, 0x0F, 0x22, 0xD8],
    };
    let mut code = vec![
        0xBD, 0, 0x40, 0, 0, // mov ebp, 0x4000
        0x41, 0xBC, 1, 0, 0, 0, // mov r12d, 1
        0x8B, 0x06, // wait: mov eax, [rsi]
        0x44, 0x39, 0xE0, // cmp eax, r12d
        0x75, 0xF9, // jne wait
        0x31, 0xFF, // xor edi, edi
        0xA8, 0x01, // test al, 1
        0x74, 0x22, // jz data
    ];
    code.extend(sync);
    code.extend([
        0x41, 0xBD, 200, 0, 0, 0, // mov r13d, 200
        0xE8, 0xCF, 0x2F, 0, 0, // call: call 0x3ffc
        0x01, 0xC7, // add edi, eax
        0xFF, 0xD5, // call rbp
        0x01, 0xC7, // add edi, eax
        0x41, 0xFF, 0xCD, // dec r13d
        0x75, 0xF0, // jnz call
        0xEB, 0x13, // jmp done
        0x48, 0x8D, 0x4D, 0x40, // data: lea rcx, [rbp + 64]
        0x48, 0x83, 0xE9, 0x04, // sum: sub rcx, 4
        0x03, 0x39, // add edi, [rcx]
        0x48, 0x39, 0xE9, // cmp rcx, rbp
        0x75, 0xF5, // jne sum
        0x44, 0x89, 0x65, 0x7C, // mov [rbp + 0x7c], r12d
        0x89, 0x7E, 0x08, // done: mov [rsi + 8], edi
        0x44, 0x89, 0x66, 0x0C, // mov [rsi + 12], r12d
        0x41, 0xFF, 0xC4, // inc r12d
        0xEB, 0xB2, // jmp wait
    ]);
    Program {
        code,
        nop: [0x0F, 0x1F, 0x40, 0],
        store: [0x44, 0x89, 0x65, 0x7C],
        // mov eax, value; ret
        function: |value| vec![0xB8, value, 0, 0, 0, 0xC3],
    }
}

/// The mailbox is in X19.
pub(super) fn aarch64() -> Program {
    Program {
        code: words(&[
            0xD288_0014, // mov x20, #0x4000
            0x5280_0035, // mov w21, #1
            0x88DF_FE60, // wait: ldar w0, [x19]
            0x6B15_001F, // cmp w0, w21
            0x54FF_FFC1, // b.ne wait
            0x5280_0017, // mov w23, #0
            0x3600_0180, // tbz w0, #0, data
            0xD50B_7534, // ic ivau, x20
            0xD503_3B9F, // dsb ish
            0xD503_3FDF, // isb
            0x5280_1916, // mov w22, #200
            0x9400_0BF4, // call: bl 0x3ffc
            0x0B00_02F7, // add w23, w23, w0
            0xD63F_0280, // blr x20
            0x0B00_02F7, // add w23, w23, w0
            0x7100_06D6, // subs w22, w22, #1
            0x54FF_FF61, // b.ne call
            0x1400_0007, // b done
            0x9101_0282, // data: add x2, x20, #64
            0xB85F_CC41, // word: ldr w1, [x2, #-4]!
            0x0B01_02F7, // add w23, w23, w1
            0xEB14_005F, // cmp x2, x20
            0x54FF_FFA1, // b.ne word
            0xB908_0295, // str w21, [x20, #0x800]
            0xB900_0A77, // done: str w23, [x19, #8]
            0x9100_3261, // add x1, x19, #12
            0x889F_FC35, // stlr w21, [x1]
            0x1100_06B5, // add w21, w21, #1
            0x17FF_FFE6, // b wait
        ]),
        nop: 0xD503_201Fu32.to_le_bytes(),
        store: 0xB908_0295u32.to_le_bytes(),
        // mov w0, #value; ret
        function: |value| words(&[0x5280_0000 | u32::from(value) << 5, 0xD65F_03C0]),
    }
}

/// The mailbox is in S0.
pub(super) fn riscv() -> Program {
    Program {
        code: words(&[
            0x0000_44B7, // lui s1, 0x4
            0x0010_0913, // li s2, 1
            0x0004_2503, // wait: lw a0, 0(s0)
            0x0230_000F, // fence r, rw
            0xFF25_1CE3, // bne a0, s2, wait
            0x0000_0A13, // li s4, 0
            0x0015_7313, // andi t1, a0, 1
            0x0203_0463, // beqz t1, data
            0x0000_100F, // fence.i
            0x0C80_0993, // li s3, 200
            0x7D50_20EF, // call: jal 0x3ffc
            0x00AA_0A33, // add s4, s4, a0
            0x0004_80E7, // jalr s1
            0x00AA_0A33, // add s4, s4, a0
            0xFFF9_8993, // addi s3, s3, -1
            0xFE09_96E3, // bnez s3, call
            0x0200_006F, // j done
            0x0404_8393, // data: addi t2, s1, 64
            0xFFC3_A303, // word: lw t1, -4(t2)
            0x006A_0A33, // add s4, s4, t1
            0xFFC3_8393, // addi t2, t2, -4
            0xFE93_9AE3, // bne t2, s1, word
            0x7FC4_8393, // addi t2, s1, 0x7fc
            0x0123_A223, // sw s2, 4(t2)
            0x0144_2423, // done: sw s4, 8(s0)
            0x0310_000F, // fence rw, w
            0x0124_2623, // sw s2, 12(s0)
            0x0019_0913, // addi s2, s2, 1
            0xF99F_F06F, // j wait
        ]),
        nop: 0x0000_0013u32.to_le_bytes(),
        store: 0x0123_A223u32.to_le_bytes(),
        // li a0, value; ret
        function: |value| words(&[0x0000_0513 | u32::from(value) << 20, 0x0000_8067]),
    }
}

/// A32 with the CP15 operations of ARMv6, which ARMv7 keeps. The mailbox is in
/// R4.
pub(super) fn arm() -> Program {
    Program {
        code: words(&[
            0xE3A0_5901, // mov r5, #0x4000
            0xE3A0_6001, // mov r6, #1
            0xE594_0000, // wait: ldr r0, [r4]
            0xE3A0_1000, // mov r1, #0
            0xEE07_1FBA, // mcr p15, 0, r1, c7, c10, 5 (DMB)
            0xE150_0006, // cmp r0, r6
            0x1AFF_FFFA, // bne wait
            0xE3A0_8000, // mov r8, #0
            0xE310_0001, // tst r0, #1
            0x0A00_000A, // beq data
            0xEE07_1F15, // mcr p15, 0, r1, c7, c5, 0 (ICIALLU)
            0xEE07_1F9A, // mcr p15, 0, r1, c7, c10, 4 (DSB)
            0xEE07_1F95, // mcr p15, 0, r1, c7, c5, 4 (ISB)
            0xE3A0_70C8, // mov r7, #200
            0xEB00_0BEF, // call: bl 0x3ffc
            0xE088_8000, // add r8, r8, r0
            0xE12F_FF35, // blx r5
            0xE088_8000, // add r8, r8, r0
            0xE257_7001, // subs r7, r7, #1
            0x1AFF_FFF9, // bne call
            0xEA00_0005, // b done
            0xE285_2040, // data: add r2, r5, #64
            0xE532_3004, // word: ldr r3, [r2, #-4]!
            0xE088_8003, // add r8, r8, r3
            0xE152_0005, // cmp r2, r5
            0x1AFF_FFFB, // bne word
            0xE585_6800, // str r6, [r5, #0x800]
            0xE584_8008, // done: str r8, [r4, #8]
            0xEE07_1FBA, // mcr p15, 0, r1, c7, c10, 5 (DMB)
            0xE584_600C, // str r6, [r4, #12]
            0xE286_6001, // add r6, r6, #1
            0xEAFF_FFE1, // b wait
        ]),
        nop: 0xE1A0_0000u32.to_le_bytes(),
        store: 0xE585_6800u32.to_le_bytes(),
        // mov r0, #value; bx lr
        function: |value| words(&[0xE3A0_0000 | u32::from(value), 0xE12F_FF1E]),
    }
}

/// T32 with the barrier instructions of ARMv7. The mailbox is in R4.
pub(super) fn thumb() -> Program {
    Program {
        code: halves(&[
            0xF44F, 0x4580, // mov.w r5, #0x4000
            0xF045, 0x0501, // orr r5, r5, #1
            0x2601, // movs r6, #1
            0x6820, // wait: ldr r0, [r4]
            0xF3BF, 0x8F5F, // dmb sy
            0x42B0, // cmp r0, r6
            0xD1FA, // bne wait
            0x2700, // movs r7, #0
            0x2100, // movs r1, #0
            0x07C2, // lsls r2, r0, #31
            0xD00E, // beq data
            0xEE07, 0x1F15, // mcr p15, 0, r1, c7, c5, 0 (ICIALLU)
            0xF3BF, 0x8F4F, // dsb sy
            0xF3BF, 0x8F6F, // isb sy
            0x23C8, // movs r3, #200
            0xF002, 0xFFE7, // call: bl 0x3ffc
            0x183F, // adds r7, r7, r0
            0x47A8, // blx r5
            0x183F, // adds r7, r7, r0
            0x1E5B, // subs r3, r3, #1
            0xD1F8, // bne call
            0xE009, // b done
            0xF1A5, 0x0201, // data: sub.w r2, r5, #1
            0x3240, // adds r2, #64
            0xF852, 0x1D04, // word: ldr r1, [r2, #-4]!
            0x187F, // adds r7, r7, r1
            0x0511, // lsls r1, r2, #20
            0xD1FA, // bne word
            0xF8C2, 0x6800, // str.w r6, [r2, #0x800]
            0x60A7, // done: str r7, [r4, #8]
            0xF3BF, 0x8F5F, // dmb sy
            0x60E6, // str r6, [r4, #12]
            0x3601, // adds r6, #1
            0xE7D7, // b wait
        ]),
        nop: [0xAF, 0xF3, 0x00, 0x80], // nop.w
        store: [0xC2, 0xF8, 0x00, 0x68],
        // movs r0, #value; bx lr
        function: |value| halves(&[0x2000 | u16::from(value), 0x4770]),
    }
}

/// The mailbox is in R16.
pub(super) fn hexagon() -> Program {
    Program {
        code: words(&[
            0x0000_4100,
            0x7800_C011, // { r17 = ##0x4000 }
            0x7800_C032, // { r18 = #1 }
            0x9190_C000, // wait: { r0 = memw(r16+#0) }
            0xF200_D200, // { p0 = cmp.eq(r0,r18) }
            0x5CFF_E0FC, // { if (!p0) jump wait }
            0x8500_4000,
            0x7800_C014, // { p0 = tstbit(r0,#0); r20 = #0 }
            0x5C20_C016, // { if (!p0) jump data }
            0x56D1_C000, // { icinva(r17) }
            0x57C0_C002, // { isync }
            0x7800_D913, // { r19 = #200 }
            0x5A00_D7E6, // call: { call 0x3ffc }
            0xF314_C014, // { r20 = add(r20,r0) }
            0x50B1_C000, // { callr r17 }
            0x33BB_380C, // { r19 = add(r19,#-1); r20 = add(r20,r0) }
            0x7513_C000, // { p0 = cmp.eq(r19,#0) }
            0x5CFF_E0F6, // { if (!p0) jump call }
            0x5800_C00E, // { jump done }
            0xB011_C802, // data: { r2 = add(r17,#64) }
            0x9782_FFE1, // word: { r1 = memw(r2+#-4) }
            0x27C2_381C, // { r2 = add(r2,#-4); r20 = add(r20,r1) }
            0xF202_D100, // { p0 = cmp.eq(r2,r17) }
            0x5CFF_E0FA, // { if (!p0) jump word }
            0xA391_D200, // { memw(r17+#0x800) = r18 }
            0xA190_D402, // done: { memw(r16+#8) = r20 }
            0xA800_C000, // { barrier }
            0xA190_D203, // { memw(r16+#12) = r18 }
            0xB012_C032, // { r18 = add(r18,#1) }
            0x59FF_FFCC, // { jump wait }
        ]),
        nop: 0x7F00_C000u32.to_le_bytes(),
        store: 0xA391_D200u32.to_le_bytes(),
        // { r0 = #value } { jumpr r31 }
        function: |value| words(&[0x7800_C000 | u32::from(value) << 5, 0x529F_C000]),
    }
}
