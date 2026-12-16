//! V69 HVX §1.2.2 names contexts with XA 4..7. Both V68 simulator
//! profiles also accept XA 0..3, including in the vendor context tests.
use super::*;

fn attach(xa: u32) -> String {
    let ssr = (1 << 31) | (xa << 27);
    format!("r6=##{ssr:#x}\n ssr=r6\n isync\n")
}

#[test]
fn config_and_vector_predicates_follow_the_selected_register_file() {
    let mut cases = vec![];
    let mut expected = vec![];
    for (offset, value) in [(0x30, 1), (0x34, 4), (0x6c, 7)] {
        cases.push((
            format!("config {offset:#x}"),
            format!("r0=#{offset}\n r1=cfgbase\n r1=asl(r1,#5)\n r2=memw_phys(r0,r1)"),
        ));
        expected.push(value);
    }
    for xa in 4..8u32 {
        // V0 = splat(R4), V31 = splat(R5), Q0 = cmp.eq(V0.w,V31.w).
        // Overwrite V31 with zero, leaving only Q0 to carry the comparison.
        let tag = xa * 0x0101_0101;
        let other = if xa & 1 == 0 { 0 } else { tag };
        cases.push((
            format!("init XA {xa}"),
            format!(
                "{}r0=#0\n r4=##{tag}\n r5=##{other}\n .word 0x19a4c020
                .word 0x19a5c03f\n .word 0x1f9fc008\n r5=#0\n .word 0x19a5c03f
                .word 0x9200c022",
                attach(xa)
            ),
        ));
        expected.push(tag);
    }
    for xa in [6, 0, 7, 5, 2, 1, 4, 3] {
        let tag = (xa | 4) * 0x0101_0101;
        cases.push((
            format!("V0 XA {xa}"),
            format!("{}.word 0x9200c022", attach(xa)),
        ));
        expected.push(tag);
        // V1 = vmux(Q0,V0,V31) then R2 = vextract(V1,R0).
        cases.push((
            format!("Q0 XA {xa}"),
            ".word 0x1effe001\n .word 0x9200c122".into(),
        ));
        expected.push(if xa & 1 == 0 { 0 } else { tag });
    }
    let source = firmware(&cases);
    let bytes: Vec<_> = expected.into_iter().flat_map(u32::to_le_bytes).collect();
    for system in [System::Upstream, System::Qualcomm] {
        let Some((image, data)) = system_oracle(&source, cases.len(), system) else {
            return;
        };
        compare(&cases, "V68 simulator", &bytes, &data);
        check(&cases, &image, &data);
    }
    eprintln!(
        "Hexagon V68 HVX: {} context observations on two simulators",
        cases.len()
    );
}

#[test]
fn transfer_live_vector_file_between_monitor_threads() {
    let mut source = format!(
        ".text\n.global _start\n_start:\n jump body
         .org 0x20\n rte\n .org {START}\nbody:
         r0=#0\n r8=##{DATA}\n r9=#2\n r10=htid\n r10=and(r10,#15)
         p0=cmp.eq(r10,#0)\n if (!p0) jump worker
         {}r4=##0x11112222\n .word 0x19a4c020\n .word 0x9200c022\n r6=r2
         ssr=r0\n isync\n start(r9)
        finish:\n r7=modectl\n p0=tstbit(r7,#1)\n if (p0) jump finish
         r5=memw(r8)\n r3=##0xb0000000\n ssr=r3\n isync\n .word 0x9200c022
         r7=r2\n jump report\n .org 0x200\nreport:\n",
        attach(6)
    );
    for reg in [6, 5, 7] {
        source.push_str(&format!(" r1=##{DATA}\n memw(r1)=r{reg}\n"));
        for _ in 0..4 {
            source.push_str(" r0=#3\n trap0(#0)\n r1=add(r1,#1)\n");
        }
    }
    source.push_str(&format!(
        " r0=#24\n r1=#0\n r2=#0\n trap0(#0)\n jump .
         .org 0x300\nworker:\n {}.word 0x9200c022\n memw(r8)=r2
         r4=##0x33334444\n .word 0x19a4c020\n ssr=r0\n isync\n jump leave
         .org 0x350\nleave:\n stop(r9)\n jump .\n",
        attach(6)
    ));
    let Some((image, data)) = system_oracle(&source, 3, System::UpstreamCoordinator) else {
        return;
    };
    let expected = [0x1111_2222u32, 0x1111_2222, 0x3333_4444].map(u32::to_le_bytes);
    assert_eq!(data, expected.as_flattened());
    check_coordinator(&image, &data, 0x354);
    eprintln!("Hexagon upstream: 3 live HVX context handoff observations checked");
}
