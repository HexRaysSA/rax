//! Cortex-M processors. A word of a program holds two halfwords, the first
//! one in its low half.
use super::*;

const R0: i32 = 0x0100;

pub(super) const GUESTS: &[Guest] = &[Guest {
    arch: RaxArch::CortexM,
    mode: 0,
    // wfi.w
    end: 0x8003_f3af,
    reason: RAX_STOP_HLT,
}];

#[test]
fn processors_share_a_counter_and_stop_after_exact_counts() {
    // loop: ldrex r3, [r1]; add.w r3, r3, #1; strex r5, r3, [r1];
    // cmp.w r5, #0; bne.w loop; ldr.w r4, [r2]; add.w r6, r6, r4;
    // str.w r6, [r2, #4]; subs.w r0, r0, #1; bne.w loop
    let counting = Counting {
        program: &[
            0x3f00_e851,
            0x0301_f103,
            0x3500_e841,
            0x0f00_f1b5,
            0xaff6_f47f,
            0x4000_f8d2,
            0x0604_eb06,
            0x6004_f8c2,
            0x0001_f1b0,
            0xafec_f47f,
        ],
        round: 10,
        retry: 5,
    };
    for setup in Setup::all(GUESTS) {
        counting.check(setup, |vm, id, private, rounds| {
            let registers = [
                (R0, u64::from(rounds)),
                (R0 + 1, COUNTER),
                (R0 + 2, private),
            ];
            vm.set(id, &registers);
        });
    }
}

#[test]
fn an_instruction_barrier_shows_code_of_another_processor() {
    let patching = Patching {
        // wait: ldr.w r0, [r1]; cmp.w r0, r7; bne.w wait; isb;
        // mov.w r5, #64;
        // call: blx r8; cmp r0, r7; it ne; addne.w r9, r9, #1;
        // subs r5, #1; bne call; str.w r7, [r1, #4]; add.w r7, r7, #1;
        // cmp.w r7, r10; bne.w wait; nop
        reader: &[
            0x0000_f8d1,
            0x0f07_ebb0,
            0xaffa_f47f,
            0x8f6f_f3bf,
            0x0540_f04f,
            0x42b8_47c0,
            0xf109_bf18,
            0x3d01_0901,
            0xf8c1_d1f8,
            0xf107_7004,
            0xebb7_0701,
            0xf47f_0f0a,
            0xbf00_afe7,
        ],
        // patch: orr.w r2, r11, r7, lsl #16; str.w r2, [r12]; dsb; isb;
        // str.w r7, [r1];
        // acknowledge: ldr.w r0, [r1, #4]; cmp.w r0, r7; bne.w acknowledge;
        // add.w r7, r7, #1; cmp.w r7, r10; bne.w patch
        writer: &[
            0x4207_ea4b,
            0x2000_f8cc,
            0x8f4f_f3bf,
            0x8f6f_f3bf,
            0x7000_f8c1,
            0x0004_f8d1,
            0x0f07_ebb0,
            0xaffa_f47f,
            0x0701_f107,
            0x0f0a_ebb7,
            0xafea_f47f,
        ],
        // mov.w r0, #0; bx lr; nop
        function: [0x0000_f04f, 0xbf00_4770],
    };
    for setup in Setup::all(GUESTS) {
        patching.check(setup, R0 + 9, |vm, id| {
            let registers = [
                (R0 + 1, COUNTER),
                (R0 + 7, 1),
                (R0 + 8, Patching::FUNCTION_CODE | 1),
                (R0 + 9, 0),
                (R0 + 10, u64::from(Patching::VERSIONS)),
                (R0 + 11, u64::from(patching.function[0])),
                (R0 + 12, Patching::FUNCTION_CODE),
            ];
            vm.set(id, &registers);
        });
    }
}
