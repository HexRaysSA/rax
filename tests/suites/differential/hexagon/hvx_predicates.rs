//! Exercise ordinary Q operands across a same-packet write and retirement.
use super::*;

#[test]
fn diff_hvx_predicate_read_before_write() {
    // The wire format captures V, so seed the mask in a separate packet
    // and make the result of each Q operation visible through a final vmux.
    // In the vector cases this also checks that the replacement Q0 survives.
    let consumers = [
        ("vmux", "v0 = vmux(q0,v1,v2)"),
        ("vand", "v0 = vand(q0,v3)"),
        ("vandn", "v0 = vand(!q0,v3)"),
        ("vandqrt", "v0 = vand(q0,r3)"),
        ("vandnqrt", "v0 = vand(!q0,r3)"),
        ("vand_acc", "v0.ub |= vand(q0.ub,r5.ub)"),
        ("vandn_acc", "v0.ub |= vand(!q0.ub,r5.ub)"),
        ("prefix_b", "v0.b = prefixsum(q0)"),
        ("prefix_h", "v0.h = prefixsum(q0)"),
        ("prefix_w", "v0.w = prefixsum(q0)"),
        ("swap", "v1:0 = vswap(q0,v3,v4)"),
        ("sat_carry", "v3.w = vadd(v1.w,v2.w,q0):carry:sat"),
        ("not", "q1 = not(q0)"),
        ("and", "q1 = and(q0,q0)"),
        ("or", "q1 = or(q0,q0)"),
        ("shuffe_b", "q1.b = vshuffe(q0.h,q0.h)"),
        ("shuffe_h", "q1.h = vshuffe(q0.w,q0.w)"),
    ];
    let packets = consumers.map(|(_, op)| {
        let q = if op.starts_with("q1") { "q1" } else { "q0" };
        format!(
            "{{ q0 = vcmp.gt(v5.b,v6.b) }}\n\
             {{ q0 = vcmp.eq(v7.b,v7.b); {op} }}\n\
             {{ v8 = vmux({q},v9,v10) }}"
        )
    });
    let cases: Vec<_> = consumers
        .iter()
        .zip(&packets)
        .map(|((name, _), packet)| (*name, packet.as_str()))
        .collect();
    run_family("hvx_predicate_reads", &cases, 16, 0x69_0202);
}
