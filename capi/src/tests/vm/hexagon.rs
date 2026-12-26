//! Hexagon hardware threads.
use super::*;
use crate::run::RAX_STOP_SHUTDOWN;

const R0: i32 = 0x0100;

pub(super) const GUESTS: &[Guest] = &[Guest {
    arch: RaxArch::Hexagon,
    mode: 0,
    // { trap0(#1) }
    end: 0x5400_c004,
    reason: RAX_STOP_SHUTDOWN,
}];

#[test]
fn threads_share_a_counter_and_stop_after_exact_counts() {
    // loop: { r3 = memw_locked(r1) }; { r3 = add(r3,#1) };
    // { memw_locked(r1,p0) = r3 }; { if (!p0) jump loop };
    // { r4 = memw(r2+#0) }; { r6 = add(r6,r4) }; { memw(r2+#4) = r6 };
    // { r0 = add(r0,#-1) }; { p0 = cmp.eq(r0,#0); if (!p0.new) jump loop }
    let counting = Counting {
        program: &[
            0x9201_c003,
            0xb003_c023,
            0xa0a1_c300,
            0x5cff_e0fa,
            0x9182_c004,
            0xf306_c406,
            0xa182_c601,
            0xbfe0_ffe0,
            0x1070_e0f0,
        ],
        round: 9,
        retry: 4,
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
fn invalidation_and_isync_show_code_of_another_thread() {
    let patching = Patching {
        // wait: { r0 = memw(r1+#0) }; { p0 = cmp.eq(r0,r14) };
        // { if (!p0) jump wait }; { isync }; { r5 = #64 };
        // call: { callr r8 }; { p0 = cmp.eq(r0,r14) };
        // { if (!p0) r9 = add(r9,#1) }; { r5 = add(r5,#-1) };
        // { p0 = cmp.eq(r5,#0); if (!p0.new) jump call };
        // { memw(r1+#4) = r14 }; { r14 = add(r14,#1) };
        // { p0 = cmp.eq(r14,r15) }; { if (!p0) jump wait }
        reader: &[
            0x9181_c000,
            0xf200_ce00,
            0x5cff_e0fc,
            0x57c0_c002,
            0x7800_c805,
            0x50a8_c000,
            0xf200_ce00,
            0x7489_c029,
            0xbfe5_ffe5,
            0x1075_e0f8,
            0xa181_ce01,
            0xb00e_c02e,
            0xf20e_cf00,
            0x5cff_f0e6,
        ],
        // patch: { r2 = asl(r14,#5) }; { r2 = or(r2,r7) };
        // { memw(r8+#0) = r2 }; { dccleana(r8) }; { icinva(r8) }; { syncht };
        // { memw(r1+#0) = r14 };
        // acknowledge: { r0 = memw(r1+#4) }; { p0 = cmp.eq(r0,r14) };
        // { if (!p0) jump acknowledge }; { r14 = add(r14,#1) };
        // { p0 = cmp.eq(r14,r15) }; { if (!p0) jump patch }
        writer: &[
            0x8c0e_c542,
            0xf122_c702,
            0xa188_c200,
            0xa008_c000,
            0x56c8_c000,
            0xa840_c000,
            0xa181_ce00,
            0x9181_c020,
            0xf200_ce00,
            0x5cff_e0fc,
            0xb00e_c02e,
            0xf20e_cf00,
            0x5cff_f0e8,
        ],
        // { r0 = #0 }; { jumpr r31 }
        function: [0x7800_c000, 0x529f_c000],
    };
    for setup in Setup::all(GUESTS) {
        patching.check(setup, R0 + 9, |vm, id| {
            let registers = [
                (R0 + 1, COUNTER),
                (R0 + 7, u64::from(patching.function[0])),
                (R0 + 8, Patching::FUNCTION_CODE),
                (R0 + 9, 0),
                (R0 + 14, 1),
                (R0 + 15, u64::from(Patching::VERSIONS)),
            ];
            vm.set(id, &registers);
        });
    }
}
