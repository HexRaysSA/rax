//! Exclusive accesses of one vCPU to a word whose bytes others store to.
//!
//! An exclusive store has to fail if another vCPU has stored to a byte of the
//! word since the exclusive load. Otherwise it brings back the old byte, which
//! the owner of the byte notices. Native code can store to memory without
//! telling anybody, so the stores of the owners only fail the exclusive store
//! if the vCPUs agree about the memory with reservations.
use super::*;

/// Added to the word by each exclusive store. The owners of the lower bytes
/// never carry into it.
const INCREMENT: u64 = 0x1_0000;

struct Program {
    guests: &'static [Guest],
    /// Adds [`INCREMENT`] to the word `rounds` times and waits after each one.
    /// The second instruction, between the exclusive accesses, loads a word.
    writer: [u32; 10],
    /// The end of `writer` for guests that need another instruction.
    writer_end: &'static [u32],
    /// Replaces the second instruction, and accesses only a register.
    register_move: u32,
    /// Stores the remaining rounds to a byte, loads it again, and counts the
    /// loads of other values.
    owner: &'static [u32],
    /// The registers with the remaining rounds, the address of the word or
    /// byte, that of a private word, the length of the wait, the increment
    /// and the errors.
    rounds: i32,
    address: i32,
    private: i32,
    wait: i32,
    increment: Option<i32>,
    errors: i32,
}

/// The registers of the Arm and Hexagon programs start at `r0`.
const R0: i32 = 0x0100;

const PROGRAMS: &[Program] = &[
    Program {
        guests: arm::GUESTS,
        // loop: ldrex r3, [r1]; ldr r12, [r2]; add r3, r3, #0x10000;
        // strex r5, r3, [r1]; cmp r5, #0; bne loop; mov r7, r8;
        // wait: subs r7, r7, #1; bne wait; subs r0, r0, #1; bne loop
        writer: [
            0xe191_3f9f,
            0xe592_c000,
            0xe283_3801,
            0xe181_5f93,
            0xe355_0000,
            0x1aff_fff9,
            0xe1a0_7008,
            0xe257_7001,
            0x1aff_fffd,
            0xe250_0001,
        ],
        writer_end: &[0x1aff_fff4],
        // mov r12, r12
        register_move: 0xe1a0_c00c,
        // loop: strb r0, [r1]; ldrb r4, [r1]; uxtb r3, r0; cmp r4, r3;
        // addne r6, r6, #1; subs r0, r0, #1; bne loop
        owner: &[
            0xe5c1_0000,
            0xe5d1_4000,
            0xe6ef_3070,
            0xe154_0003,
            0x1286_6001,
            0xe250_0001,
            0x1aff_fff8,
        ],
        rounds: R0,
        address: R0 + 1,
        private: R0 + 2,
        wait: R0 + 8,
        increment: None,
        errors: R0 + 6,
    },
    Program {
        guests: cortex_m::GUESTS,
        // loop: ldrex r3, [r1]; ldr.w r12, [r2]; add.w r3, r3, #0x10000;
        // strex r5, r3, [r1]; cmp.w r5, #0; bne.w loop; mov.w r7, r8;
        // wait: subs.w r7, r7, #1; bne.w wait; subs.w r0, r0, #1; bne.w loop
        writer: [
            0x3f00_e851,
            0xc000_f8d2,
            0x3380_f503,
            0x3500_e841,
            0x0f00_f1b5,
            0xaff4_f47f,
            0x0708_ea4f,
            0x0701_f1b7,
            0xaffc_f47f,
            0x0001_f1b0,
        ],
        writer_end: &[0xafea_f47f],
        // mov.w r12, r12
        register_move: 0x0c0c_ea4f,
        // loop: strb.w r0, [r1]; ldrb.w r4, [r1]; uxtb.w r3, r0;
        // cmp.w r4, r3; it ne; addne r6, #1; subs.w r0, r0, #1; bne.w loop
        owner: &[
            0x0000_f881,
            0x4000_f891,
            0xf380_fa5f,
            0x0f03_ebb4,
            0x3601_bf18,
            0x0001_f1b0,
            0xaff2_f47f,
        ],
        rounds: R0,
        address: R0 + 1,
        private: R0 + 2,
        wait: R0 + 8,
        increment: None,
        errors: R0 + 6,
    },
    Program {
        guests: arm64::GUESTS,
        // loop: ldxr w3, [x1]; ldr w12, [x2]; add w3, w3, #0x10000;
        // stxr w5, w3, [x1]; cbnz w5, loop; mov x7, x8;
        // wait: subs x7, x7, #1; b.ne wait; subs x0, x0, #1; b.ne loop
        writer: [
            0x885f_7c23,
            0xb940_004c,
            0x1140_4063,
            0x8805_7c23,
            0x35ff_ff85,
            0xaa08_03e7,
            0xf100_04e7,
            0x54ff_ffe1,
            0xf100_0400,
            0x54ff_fee1,
        ],
        writer_end: &[],
        // mov w12, w12
        register_move: 0x2a0c_03ec,
        // loop: strb w0, [x1]; ldrb w4, [x1]; uxtb w3, w0; cmp w4, w3;
        // cinc x6, x6, ne; subs x0, x0, #1; b.ne loop
        owner: &[
            0x3900_0020,
            0x3940_0024,
            0x5300_1c03,
            0x6b03_009f,
            0x9a86_04c6,
            0xf100_0400,
            0x54ff_ff41,
        ],
        rounds: R0,
        address: R0 + 1,
        private: R0 + 2,
        wait: R0 + 8,
        increment: None,
        errors: R0 + 6,
    },
    Program {
        guests: riscv::GUESTS,
        // loop: lr.w t0, (a1); lw t3, 0(a2); add t0, t0, a3;
        // sc.w t1, t0, (a1); bnez t1, loop; mv t2, a4;
        // wait: addi t2, t2, -1; bnez t2, wait; addi a0, a0, -1;
        // bnez a0, loop
        writer: [
            0x1005_a2af,
            0x0006_2e03,
            0x00d2_82b3,
            0x1855_a32f,
            0xfe03_18e3,
            0x0007_0393,
            0xfff3_8393,
            0xfe03_9ee3,
            0xfff5_0513,
            0xfc05_1ee3,
        ],
        writer_end: &[],
        // mv t3, t3
        register_move: 0x000e_0e13,
        // loop: sb a0, 0(a1); lbu t0, 0(a1); andi t1, a0, 255;
        // beq t0, t1, same; addi s1, s1, 1;
        // same: addi a0, a0, -1; bnez a0, loop
        owner: &[
            0x00a5_8023,
            0x0005_c283,
            0x0ff5_7313,
            0x0062_8463,
            0x0014_8493,
            0xfff5_0513,
            0xfe05_14e3,
        ],
        rounds: R0 + 10,
        address: R0 + 11,
        private: R0 + 12,
        wait: R0 + 14,
        increment: Some(R0 + 13),
        errors: R0 + 9,
    },
    Program {
        guests: hexagon::GUESTS,
        // loop: { r3 = memw_locked(r1) }; { r12 = memw(r2+#0) };
        // { r3 = add(r3,r9) }; { memw_locked(r1,p0) = r3 };
        // { if (!p0) jump loop }; { r7 = r8 };
        // wait: { r7 = add(r7,#-1) };
        // { p0 = cmp.eq(r7,#0); if (!p0.new) jump wait };
        // { r0 = add(r0,#-1) }; { p0 = cmp.eq(r0,#0); if (!p0.new) jump loop }
        writer: [
            0x9201_c003,
            0x9182_c00c,
            0xf303_c903,
            0xa0a1_c300,
            0x5cff_e0f8,
            0x7068_c007,
            0xbfe7_ffe7,
            0x1077_e0fe,
            0xbfe0_ffe0,
            0x1070_e0ee,
        ],
        writer_end: &[],
        // { r12 = r12 }
        register_move: 0x706c_c00c,
        // loop: { memb(r1+#0) = r0 }; { r4 = memub(r1+#0) };
        // { r3 = zxtb(r0) }; { p0 = cmp.eq(r4,r3) };
        // { if (!p0) r6 = add(r6,#1) }; { r0 = add(r0,#-1) };
        // { p0 = cmp.eq(r0,#0); if (!p0.new) jump loop }
        owner: &[
            0xa101_c000,
            0x9121_c004,
            0x7600_dfe3,
            0xf204_c300,
            0x7486_c026,
            0xbfe0_ffe0,
            0x1070_e0f4,
        ],
        rounds: R0,
        address: R0 + 1,
        private: R0 + 2,
        wait: R0 + 8,
        increment: Some(R0 + 9),
        errors: R0 + 6,
    },
];

impl Program {
    /// Runs the writer on the first vCPU and an owner of a byte on each of the
    /// others.
    fn check(&self, setup: Setup, has_load: bool, wait: u64) {
        const OWNER_CODE: u64 = CODE + 0x100;
        let owner_rounds = match (setup.threading_mode, setup.guest.arch) {
            (RAX_THREADING_DETERMINISTIC, _) => 20_000,
            // Every exclusive access uses the monitor, which is slower.
            (_, RaxArch::Arm64 | RaxArch::Hexagon) => 100_000,
            _ => 1_000_000,
        };
        let writer_rounds = owner_rounds / (wait + 20);
        let vm = Vm::open(setup);
        let mut writer = self.writer;
        if !has_load {
            writer[1] = self.register_move;
        }
        vm.load(CODE, &[&writer, self.writer_end].concat());
        vm.load(OWNER_CODE, self.owner);
        for id in 0..VCPUS {
            let registers = [
                (self.private, PRIVATE),
                (self.wait, wait),
                (self.errors, 0),
                (self.address, COUNTER + u64::from(id.saturating_sub(1))),
                (
                    self.rounds,
                    if id == 0 { writer_rounds } else { owner_rounds },
                ),
                (setup.guest.pc(), if id == 0 { CODE } else { OWNER_CODE }),
            ];
            vm.set(id, &registers);
            if let Some(increment) = self.increment {
                vm.set(id, &[(increment, INCREMENT)]);
            }
        }
        vm.finish();
        let context = format!("{setup:?} load {has_load} wait {wait}");
        for id in 1..VCPUS {
            assert_eq!(vm.register(id, self.errors), 0, "{context} vCPU {id}");
        }
        // The last round of an owner stores 1.
        let expected = (writer_rounds * INCREMENT) as u32 + 0x0101;
        assert_eq!(vm.word(COUNTER), expected, "{context}");
    }
}

#[test]
fn an_exclusive_store_does_not_undo_stores_to_other_bytes() {
    for program in PROGRAMS {
        for setup in Setup::all(program.guests) {
            for has_load in [false, true] {
                // After enough stores without a reservation the owners store
                // directly again, so the wait makes the memory change its mode
                // often.
                for wait in [1, 100, 3_000] {
                    program.check(setup, has_load, wait);
                }
            }
        }
    }
}
