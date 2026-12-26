//! RV64 harts.
use super::*;
use crate::arch::RAX_MODE_USER;
use crate::run::{RAX_STOP_DEBUG, RAX_STOP_SYSCALL};

const X0: i32 = 0x0100;
const S1: i32 = X0 + 9;
const A0: i32 = X0 + 10;

pub(super) const GUESTS: &[Guest] = &[
    Guest {
        arch: RaxArch::Riscv64,
        mode: RAX_MODE_64,
        // ebreak
        end: 0x0010_0073,
        reason: RAX_STOP_DEBUG,
    },
    Guest {
        arch: RaxArch::Riscv64,
        mode: RAX_MODE_64 | RAX_MODE_USER,
        // ecall
        end: 0x0000_0073,
        reason: RAX_STOP_SYSCALL,
    },
];

#[test]
fn harts_share_a_counter_and_stop_after_exact_counts() {
    // loop: lr.w t0, (a1); addi t0, t0, 1; sc.w t1, t0, (a1); bnez t1, loop;
    // lw t2, 0(a2); add s2, s2, t2; sw s2, 4(a2); addi a0, a0, -1;
    // bnez a0, loop
    let counting = Counting {
        program: &[
            0x1005_a2af,
            0x0012_8293,
            0x1855_a32f,
            0xfe03_1ae3,
            0x0006_2383,
            0x0079_0933,
            0x0126_2223,
            0xfff5_0513,
            0xfe05_10e3,
        ],
        round: 9,
        retry: 4,
    };
    for setup in Setup::all(GUESTS) {
        counting.check(setup, |vm, id, private, rounds| {
            let registers = [
                (A0, u64::from(rounds)),
                (A0 + 1, COUNTER),
                (A0 + 2, private),
            ];
            vm.set(id, &registers);
        });
    }
}

#[test]
fn fence_i_shows_code_of_another_hart() {
    let patching = Patching {
        // wait: lw a0, 0(a1); bne a0, a4, wait; fence.i; li s0, 64;
        // call: jalr a6; beq a0, a4, same; addi s1, s1, 1;
        // same: addi s0, s0, -1; bnez s0, call; sw a4, 4(a1);
        // addi a4, a4, 1; bne a4, a7, wait
        reader: &[
            0x0005_a503,
            0xfee5_1ee3,
            0x0000_100f,
            0x0400_0413,
            0x0008_00e7,
            0x00e5_0463,
            0x0014_8493,
            0xfff4_0413,
            0xfe04_18e3,
            0x00e5_a223,
            0x0017_0713,
            0xfd17_1ae3,
        ],
        // patch: slli t3, a4, 20; or t3, t3, a5; sw t3, 0(a6);
        // fence rw, rw; sw a4, 0(a1); acknowledge: lw a0, 4(a1);
        // bne a0, a4, acknowledge; addi a4, a4, 1; bne a4, a7, patch
        writer: &[
            0x0147_1e13,
            0x00fe_6e33,
            0x01c8_2023,
            0x0330_000f,
            0x00e5_a023,
            0x0045_a503,
            0xfee5_1ee3,
            0x0017_0713,
            0xff17_10e3,
        ],
        // li a0, 0; ret
        function: [0x0000_0513, 0x0000_8067],
    };
    for setup in Setup::all(GUESTS) {
        patching.check(setup, S1, |vm, id| {
            let registers = [
                (A0 + 1, COUNTER),
                (A0 + 4, 1),
                (A0 + 5, u64::from(patching.function[0])),
                (A0 + 6, Patching::FUNCTION_CODE),
                (A0 + 7, u64::from(Patching::VERSIONS)),
            ];
            vm.set(id, &registers);
        });
    }
}
