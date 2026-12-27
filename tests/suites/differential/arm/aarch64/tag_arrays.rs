//! LDGM and STGM, which transfer the tags of a block and are undefined at EL0.
//!
//! The oracle runs at EL0, so these cases state what the Arm architecture
//! requires instead of comparing with it.

use super::{ArmState, RD, RN, SCRATCH_BASE, run_rax, run_rax_el0};

/// Encodes LDGM or STGM.
fn tag_array(load: bool, rn: u32, rt: u32) -> u32 {
    (0xD9 << 24)
        | ((if load { 0b11 } else { 0b10 }) << 22)
        | (1 << 21)
        | ((rn & 0x1f) << 5)
        | (rt & 0x1f)
}

#[test]
fn diff_mem_mte_tag_array_flat_memory_edges() {
    let mut set = ArmState::zeroed();
    set.x[RN as usize] = SCRATCH_BASE + 16;
    set.x[RD as usize] = 0xfedc_ba98_7654_3210;
    set.scratch.fill(0xaaaa_5555_dead_beef);
    let out = run_rax(tag_array(false, RN, RD), &set).expect("STGM executes");
    assert_eq!(
        out.x[RN as usize],
        SCRATCH_BASE + 16,
        "STGM leaves its base register unchanged"
    );
    assert_eq!(
        out.x[RD as usize], set.x[RD as usize],
        "STGM leaves the source data register unchanged"
    );
    assert_eq!(
        out.scratch, set.scratch,
        "STGM has no data-memory side effect without tag storage"
    );
    assert!(
        run_rax_el0(tag_array(false, RN, RD), &set).is_none(),
        "STGM is undefined at EL0"
    );

    let mut get = ArmState::zeroed();
    get.x[RN as usize] = SCRATCH_BASE + 32;
    get.x[RD as usize] = 0x1234_5678_9abc_def0;
    let out = run_rax(tag_array(true, RN, RD), &get).expect("LDGM executes");
    assert_eq!(
        out.x[RD as usize], 0,
        "LDGM reads zero tag data from flat memory"
    );
    assert_eq!(
        out.x[RN as usize],
        SCRATCH_BASE + 32,
        "LDGM leaves its base register unchanged"
    );
    assert!(
        run_rax_el0(tag_array(true, RN, RD), &get).is_none(),
        "LDGM is undefined at EL0"
    );

    let mut overlap = ArmState::zeroed();
    overlap.x[RN as usize] = SCRATCH_BASE + 48;
    let out = run_rax(tag_array(true, RN, RN), &overlap).expect("overlapping LDGM executes");
    assert_eq!(
        out.x[RN as usize], 0,
        "overlapping LDGM replaces its base register"
    );
}
