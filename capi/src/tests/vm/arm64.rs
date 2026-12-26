//! AArch64 PEs.
use super::*;
use crate::arch::RAX_MODE_USER;
use crate::run::RAX_STOP_SYSCALL;

const X0: i32 = 0x0100;

pub(super) const GUESTS: &[Guest] = &[
    Guest {
        arch: RaxArch::Arm64,
        mode: 0,
        // wfi
        end: 0xd503_207f,
        reason: RAX_STOP_HLT,
    },
    Guest {
        arch: RaxArch::Arm64,
        mode: RAX_MODE_USER,
        // svc #0
        end: 0xd400_0001,
        reason: RAX_STOP_SYSCALL,
    },
];

#[test]
fn pes_share_a_counter_and_stop_after_exact_counts() {
    // loop: ldxr w3, [x1]; add w3, w3, #1; stxr w4, w3, [x1]; cbnz w4, loop;
    // ldr w5, [x2]; add w6, w6, w5; str w6, [x2, #4]; subs x0, x0, #1;
    // b.ne loop
    let counting = Counting {
        program: &[
            0x885f_7c23,
            0x1100_0463,
            0x8804_7c23,
            0x35ff_ffa4,
            0xb940_0045,
            0x0b05_00c6,
            0xb900_0446,
            0xf100_0400,
            0x54ff_ff01,
        ],
        round: 9,
        retry: 4,
    };
    for setup in Setup::all(GUESTS) {
        counting.check(setup, |vm, id, private, rounds| {
            let registers = [
                (X0, u64::from(rounds)),
                (X0 + 1, COUNTER),
                (X0 + 2, private),
                (X0 + 6, 0),
            ];
            vm.set(id, &registers);
        });
    }
}

#[test]
fn an_atomic_counter_of_all_pes_loses_no_increment() {
    const ROUNDS: u64 = 20_000;
    // loop: ldadd w3, w4, [x1]; subs x0, x0, #1; b.ne loop
    let program = [0xb823_0024, 0xf100_0400, 0x54ff_ffc1];
    for setup in Setup::all(GUESTS) {
        let vm = Vm::open(setup);
        vm.load(CODE, &program);
        for id in 0..VCPUS {
            vm.set(id, &[(X0, ROUNDS), (X0 + 1, COUNTER), (X0 + 3, 1)]);
            vm.set(id, &[(PC, CODE)]);
        }
        vm.finish();
        assert_eq!(u64::from(vm.word(COUNTER)), 3 * ROUNDS, "{setup:?}");
        for id in 0..VCPUS {
            assert_eq!(vm.exit(id).value, 3 * ROUNDS + 1, "{setup:?}");
        }
    }
}

#[test]
fn an_instruction_barrier_shows_code_of_another_pe() {
    let patching = Patching {
        // wait: ldr w0, [x1]; cmp w0, w14; b.ne wait; isb; mov w8, #64;
        // call: blr x16; cmp w0, w14; b.eq same; add x9, x9, #1;
        // same: subs w8, w8, #1; b.ne call; str w14, [x1, #4];
        // add w14, w14, #1; cmp w14, w17; b.ne wait
        reader: &[
            0xb940_0020,
            0x6b0e_001f,
            0x54ff_ffc1,
            0xd503_3fdf,
            0x5280_0808,
            0xd63f_0200,
            0x6b0e_001f,
            0x5400_0040,
            0x9100_0529,
            0x7100_0508,
            0x54ff_ff61,
            0xb900_042e,
            0x1100_05ce,
            0x6b11_01df,
            0x54ff_fe41,
        ],
        // patch: orr w10, w15, w14, lsl #5; str w10, [x16]; dc cvau, x16;
        // dsb ish; ic ivau, x16; dsb ish; str w14, [x1];
        // acknowledge: ldr w0, [x1, #4]; cmp w0, w14; b.ne acknowledge;
        // add w14, w14, #1; cmp w14, w17; b.ne patch
        writer: &[
            0x2a0e_15ea,
            0xb900_020a,
            0xd50b_7b30,
            0xd503_3b9f,
            0xd50b_7530,
            0xd503_3b9f,
            0xb900_002e,
            0xb940_0420,
            0x6b0e_001f,
            0x54ff_ffc1,
            0x1100_05ce,
            0x6b11_01df,
            0x54ff_fe81,
        ],
        // mov w0, #0; ret
        function: [0x5280_0000, 0xd65f_03c0],
    };
    for setup in Setup::all(GUESTS) {
        patching.check(setup, X0 + 9, |vm, id| {
            let registers = [
                (X0 + 1, COUNTER),
                (X0 + 9, 0),
                (X0 + 14, 1),
                (X0 + 15, u64::from(patching.function[0])),
                (X0 + 16, Patching::FUNCTION_CODE),
                (X0 + 17, u64::from(Patching::VERSIONS)),
            ];
            vm.set(id, &registers);
        });
    }
}
