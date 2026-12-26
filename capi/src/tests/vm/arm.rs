//! A32 vCPUs.
use super::*;
use crate::arch::{RAX_MODE_ARM, RAX_MODE_USER};
use crate::run::{RAX_STOP_ERROR, RAX_STOP_SYSCALL};

const R0: i32 = 0x0100;

const SYSTEM: Guest = Guest {
    arch: RaxArch::Arm,
    mode: RAX_MODE_ARM,
    // wfi
    end: 0xe320_f003,
    reason: RAX_STOP_HLT,
};
const USER: Guest = Guest {
    arch: RaxArch::Arm,
    mode: RAX_MODE_ARM | RAX_MODE_USER,
    // svc #7
    end: 0xef00_0007,
    reason: RAX_STOP_SYSCALL,
};
pub(super) const GUESTS: &[Guest] = &[SYSTEM, USER];

/// loop: ldrex r3, [r1]; add r3, r3, #1; strex r5, r3, [r1]; cmp r5, #0;
/// bne loop; ldr r4, [r2]; add r6, r6, r4; str r6, [r2, #4];
/// subs r0, r0, #1; bne loop
const COUNTING: Counting = Counting {
    program: &[
        0xe191_3f9f,
        0xe283_3001,
        0xe181_5f93,
        0xe355_0000,
        0x1aff_fffa,
        0xe592_4000,
        0xe086_6004,
        0xe582_6004,
        0xe250_0001,
        0x1aff_fff5,
    ],
    round: 10,
    retry: 5,
};

fn prepare_counting(vm: &Vm, id: u32, private: u64, rounds: u32) {
    let registers = [
        (R0, u64::from(rounds)),
        (R0 + 1, COUNTER),
        (R0 + 2, private),
    ];
    vm.set(id, &registers);
}

#[test]
fn vcpus_share_a_counter_and_stop_after_exact_counts() {
    for setup in Setup::all(GUESTS) {
        COUNTING.check(setup, prepare_counting);
    }
}

#[test]
fn the_deterministic_schedule_repeats() {
    for guest in GUESTS {
        let run = || {
            let vm = Vm::open(Setup {
                guest,
                threading_mode: RAX_THREADING_DETERMINISTIC,
            });
            vm.load(CODE, COUNTING.program);
            for id in 0..VCPUS {
                prepare_counting(&vm, id, PRIVATE + 8 * u64::from(id), 500);
                vm.set(id, &[(PC, CODE)]);
            }
            vm.finish();
            (0..VCPUS)
                .map(|id| (vm.exit(id).value, vm.register(id, R0 + 3)))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(), run(), "{guest:?}");
    }
}

#[test]
fn an_instruction_barrier_shows_code_of_another_vcpu() {
    let mut patching = Patching {
        // wait: ldr r0, [r1]; cmp r0, r4; bne wait; isb; mov r8, #64;
        // call: blx r6; cmp r0, r4; addne r9, r9, #1; subs r8, r8, #1;
        // bne call; str r4, [r1, #4]; add r4, r4, #1; cmp r4, r7; bne wait
        reader: &[
            0xe591_0000,
            0xe150_0004,
            0x1aff_fffc,
            0xf57f_f06f,
            0xe3a0_8040,
            0xe12f_ff36,
            0xe150_0004,
            0x1289_9001,
            0xe258_8001,
            0x1aff_fffa,
            0xe581_4004,
            0xe284_4001,
            0xe154_0007,
            0x1aff_fff1,
        ],
        // patch: add r3, r5, r4; str r3, [r6]; dsb sy; str r4, [r1];
        // acknowledge: ldr r0, [r1, #4]; cmp r0, r4; bne acknowledge;
        // add r4, r4, #1; cmp r4, r7; bne patch
        writer: &[
            0xe085_3004,
            0xe586_3000,
            0xf57f_f04f,
            0xe581_4000,
            0xe591_0004,
            0xe150_0004,
            0x1aff_fffc,
            0xe284_4001,
            0xe154_0007,
            0x1aff_fff5,
        ],
        // movw r0, #0; bx lr
        function: [0xe300_0000, 0xe12f_ff1e],
    };
    let first = patching.function[0];
    let prepare = |vm: &Vm, id| {
        let registers = [
            (R0 + 1, COUNTER),
            (R0 + 4, 1),
            (R0 + 5, u64::from(first)),
            (R0 + 6, Patching::FUNCTION_CODE),
            (R0 + 7, u64::from(Patching::VERSIONS)),
        ];
        vm.set(id, &registers);
    };
    for setup in Setup::all(GUESTS) {
        patching.check(setup, R0 + 9, prepare);
    }
    // Before ARMv7 it is mcr p15, 0, r0, c7, c5, 4, which user mode traps.
    let mut reader = patching.reader.to_vec();
    reader[3] = 0xee07_0f95;
    patching.reader = reader.leak();
    for setup in Setup::all(&[SYSTEM]) {
        patching.check(setup, R0 + 9, prepare);
    }
}

#[test]
fn the_compare_and_exchange_helper_is_atomic_between_vcpus() {
    const ROUNDS: u32 = 1_000;
    /// loop: ldr r0, [r2]; add r1, r0, #1; mov lr, pc; bx r10; cmp r0, #0;
    /// subseq r9, r9, #1; bne loop
    const HELPER_LOOP: [u32; 7] = [
        0xe592_0000,
        0xe280_1001,
        0xe1a0_e00f,
        0xe12f_ff1a,
        0xe350_0000,
        0x0259_9001,
        0x1aff_fff8,
    ];
    const HELPER: u64 = 0xffff_0fc0;
    for setup in Setup::all(&[USER]) {
        let vm = Vm::open(setup);
        vm.load(CODE, &HELPER_LOOP);
        for id in 0..VCPUS {
            let registers = [
                (R0 + 2, COUNTER),
                (R0 + 9, u64::from(ROUNDS)),
                (R0 + 10, HELPER),
                (PC, CODE),
            ];
            vm.set(id, &registers);
        }
        vm.finish();
        assert_eq!(vm.word(COUNTER), VCPUS * ROUNDS, "{setup:?}");
    }
}

#[test]
fn a_fault_names_its_instruction_and_retires_what_came_before() {
    const ROUNDS: u32 = 300;
    // str r6, [r7]
    const STORE: u32 = 0xe587_6000;
    let store = CODE + 4 * COUNTING.program.len() as u64;
    for setup in Setup::all(&[USER]) {
        let vm = Vm::open(setup);
        vm.write(CODE, COUNTING.program);
        vm.write(store, &[STORE]);
        for id in 0..VCPUS {
            prepare_counting(&vm, id, PRIVATE + 8 * u64::from(id), ROUNDS);
            // No memory is there.
            vm.set(id, &[(R0 + 7, MEMORY), (PC, CODE)]);
        }
        assert_eq!(rax_vm_run(vm.handle, 0, TIMEOUT), RaxStatus::Fault);
        for id in 0..VCPUS {
            let exit = vm.exit(id);
            assert_eq!(exit.reason, RAX_STOP_ERROR, "{setup:?} vCPU {id}");
            assert_eq!((exit.address, vm.register(id, PC)), (store, store));
            assert_eq!(vm.register(id, R0), 0);
        }
        assert_eq!(vm.word(COUNTER), VCPUS * ROUNDS, "{setup:?}");
    }
}
