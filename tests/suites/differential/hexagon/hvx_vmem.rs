//! Execute every vector-memory packet against an independent memory image.
//! Use the oracle's actual arena address so offset and writeback comparisons
//! also exercise the unmodified guest addresses.
use super::*;
use rax::smir::ir::context::ArchRegState;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};

#[path = "../../../support/hexagon_memory.rs"]
mod packet_memory;

pub(super) fn check(c: &Case, reference: &Out, base: u32, isa: HexagonIsa, label: &str) {
    let before = initial(c);
    let mut after = before.clone();
    after.v = reference.v;
    let ArchRegState::Hexagon(expected) = packet_memory::context(&after).arch_regs else {
        unreachable!()
    };
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let f = packet_memory::function_for_isa(&c.words, level, isa);
        let mut state = packet_memory::context(&before);
        let mut mem = FlatMemory::with_base(u64::from(base), ARENA);
        mem.load(0, &c.arena);
        let result =
            SmirInterpreter::new().execute_block(&mut state, &mut mem, f.entry_block().unwrap());
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{label} {level:?} {:x?}: {result:?}",
            c.words
        );
        let ArchRegState::Hexagon(actual) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(&actual.r, &reference.st[..NREG], "{label} {level:?} GPRs");
        assert_eq!(actual.m, expected.m, "{label} {level:?} modifiers");
        assert_eq!(actual.p, expected.p, "{label} {level:?} P");
        assert_eq!(actual.q, expected.q, "{label} {level:?} Q");
        assert_eq!(actual.usr, expected.usr, "{label} {level:?} USR");
        for (reg, expected) in expected.v.iter().enumerate() {
            assert_eq!(actual.v[reg], *expected, "{label} {level:?} V{reg}");
        }
        let mut arena = [0; ARENA];
        mem.read(u64::from(base), &mut arena).unwrap();
        assert_eq!(arena, reference.arena, "{label} {level:?} arena");
    }
}

#[test]
fn forwarding_and_writeback_in_complete_packets() {
    run_family_ext(
        "hvx_vmem_inputs",
        &[
            ("old", "{ v0 = vmem(r4+#0); v2.w = vadd(v0.w,v1.w) }"),
            ("cur", "{ v0.cur = vmem(r4+#0); v2.w = vadd(v0.w,v1.w) }"),
            ("tmp", "{ v0.tmp = vmem(r4+#0); v2.w = vadd(v0.w,v1.w) }"),
            (
                "tmp_nt",
                "{ v31.tmp = vmem(r4++#1):nt; v2.w = vadd(v31.w,v1.w) }",
            ),
            (
                "cur_ppu",
                "{ v0.cur = vmem(r4++m1); v2.w = vadd(v0.w,v1.w) }",
            ),
            (
                "tmp_pred",
                "{ v2.w = vadd(v0.w,v1.w); if (p0) v0.tmp = vmem(r4++#1) }",
            ),
            (
                "cur_pred",
                "{ v2.w = vadd(v0.w,v1.w); if (p0) v0.cur = vmem(r4++#1) }",
            ),
            (
                "tmp_multi",
                "{ v0.tmp=vmem(r4+#1); v2=vor(v0,v1); v3=vxor(v0,v7) }",
            ),
            (
                "old_base",
                "{ r4=add(r4,#128); v2.w=vadd(v0.w,v1.w); v0.cur=vmem(r4+#0) }",
            ),
            ("negative", "{ v3.cur=vmem(r5+#-1); v2.w=vadd(v0.w,v3.w) }"),
            (
                "write_alias",
                "{ v0.tmp=vmem(r4+#0); v0.w=vadd(v0.w,v1.w) }",
            ),
            ("hist_pi", "{ v31.tmp=vmem(r4++#1); vhist }"),
            ("hist_ppu", "{ v31.tmp=vmem(r4++m0); vwhist256:sat }"),
        ],
        16,
        0x69_0071,
        false,
    );
}

#[test]
fn new_value_store_uses_hvx_issue_distance_and_pair_member() {
    run_family_ext(
        "hvx_vmem_new",
        &[
            (
                "first",
                "{ v2.w=vadd(v0.w,v1.w); v3=vxor(v4,v5); vmem(r4)=v2.new }",
            ),
            (
                "second",
                "{ v2.w=vadd(v0.w,v1.w); v3=vxor(v4,v5); vmem(r4)=v3.new }",
            ),
            ("low", "{ v3:2.b=vadd(v1:0.b,v5:4.b); vmem(r4)=v2.new }"),
            ("high", "{ v3:2.b=vadd(v1:0.b,v5:4.b); vmem(r4)=v3.new }"),
            (
                "skip_scalar",
                "{ v2.w=vadd(v0.w,v1.w); r7=add(r3,#1); vmem(r4)=v2.new }",
            ),
            (
                "count_load",
                "{ v3:2.b=vadd(v1:0.b,v5:4.b); vmem(r4)=v3.new; v4=vmem(r5+#0) }",
            ),
            (
                "count_tmp",
                "{ v0.tmp=vmem(r5+#0); v2.w=vadd(v0.w,v1.w); vmem(r4)=v2.new }",
            ),
            ("cur_store", "{ v0.cur=vmem(r5+#0); vmem(r4++m1)=v0.new }"),
            (
                "guarded_load",
                "{ if (p0) v0=vmem(r5+#0); if (p0) vmem(r4+#0)=v0.new }",
            ),
            (
                "guarded_current",
                "{ if (!p1) v0.cur=vmem(r5+#0); if (!p1) vmem(r4+#0)=v0.new }",
            ),
            (
                "guarded_move",
                "{ if (p0) v0=v1; if (p0) vmem(r4+#0)=v0.new }",
            ),
            (
                "guarded_pair",
                "{ if (!p1) v1:0=vcombine(v2,v3); if (!p1) vmem(r4+#0)=v1.new }",
            ),
            ("odd_single", "{ v31.w=vadd(v0.w,v1.w); vmem(r4)=v31.new }"),
        ],
        16,
        0x69_0072,
        false,
    );
}
