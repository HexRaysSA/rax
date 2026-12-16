//! Explicit LLVM operands for the extended scalar forms executed by
//! semantic opcode dispatch. A narrow second immediate must stay narrow.
use super::*;
use rax::isa::hexagon::decode::{DecodedInsn, decode};

const VALUES: [u32; 8] = [
    0x8000_0000,
    0x7fff_ffff,
    0x1234_5678,
    0xc0ff_ee31,
    0xffff_fdc1,
    0x40,
    u32::MAX,
    0,
];

const FORMS: [&str; 47] = [
    "p0=!cmp.gtu(r5,##X)",
    "p0=!cmp.gt(r5,##X)",
    "p0=!cmp.eq(r5,##X)",
    "r1:0=combine(##X,r5)",
    "r1:0=combine(r5,##X)",
    "r0=cmp.eq(r5,##X)",
    "r0=!cmp.eq(r5,##X)",
    "if (!p0) r0=##X",
    "if (p0) r0=##X",
    "p0=cmp.eq(r1,r2); if (!p0.new) r0=##X",
    "p0=cmp.eq(r1,r2); if (p0.new) r0=##X",
    "r0=or(r5,##X)",
    "if (!p0) r0=add(r5,##X)",
    "p0=cmp.eq(r1,r2); if (!p0.new) r0=add(r5,##X)",
    "if (p0) r0=add(r5,##X)",
    "p0=cmp.eq(r1,r2); if (p0.new) r0=add(r5,##X)",
    "r0=sub(##X,r5)",
    "r0=mux(p0,r5,##X)",
    "r0=mux(p0,##X,r5)",
    "r1:0=combine(##X,#13)",
    "r1:0=combine(#13,##X)",
    "r0=mux(p0,##X,#13)",
    "p0=cmpb.gtu(r5,##X)",
    "p0=cmph.gtu(r5,##X)",
    "p0=cmph.eq(r5,##X)",
    "p0=cmph.gt(r5,##X)",
    "r6=add(##X,asl(r6,#13))",
    "r6=add(##X,lsr(r6,#13))",
    "r6=and(##X,asl(r6,#13))",
    "r6=and(##X,lsr(r6,#13))",
    "r6=or(##X,asl(r6,#13))",
    "r6=or(##X,lsr(r6,#13))",
    "r6=sub(##X,asl(r6,#13))",
    "r6=sub(##X,lsr(r6,#13))",
    "r6|=and(r5,##X)",
    "r6=or(r3,and(r6,##X))",
    "r6|=or(r5,##X)",
    "r0=add(r3,mpyi(r5,##X))",
    "r0=add(##X,mpyi(r5,r4))",
    "r0=add(r5,add(r3,##X))",
    "r0=add(r5,sub(##X,r3))",
    "r0=add(##X,mpyi(r5,#13))",
    "r6+=add(r5,##X)",
    "r6-=mpyi(r5,##X)",
    "r6+=mpyi(r5,##X)",
    "r0=+mpyi(r5,##X)",
    "r6-=add(r5,##X)",
];

#[test]
fn arithmetic_operands_and_old_or_forwarded_guards() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon immediate oracle unavailable");
    };
    let mut packets = Vec::new();
    for form in FORMS {
        for value in VALUES {
            let code = form.replace("##X", &format!("##{value:#010x}"));
            packets.push(format!("{{ {code} }}"));
        }
    }
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon assembler unavailable");
    };
    let mut opcodes = std::collections::BTreeSet::new();
    let mut cases = Vec::new();
    for (index, encoding) in words.iter().enumerate() {
        let value = VALUES[index % VALUES.len()];
        let op = decode(*encoding.last().unwrap(), Some(value >> 6), HexagonIsa::V68);
        assert!(op.used_ext, "{}", packets[index]);
        assert!(
            matches!(op.insn, DecodedInsn::Generated(decoded)
                if Some(decoded.opcode) == op.opcode && decoded.word == *encoding.last().unwrap()),
            "{}",
            packets[index]
        );
        opcodes.insert(format!("{:?}", op.opcode.unwrap()));
        for i in 0..8 {
            let mut state = HexState::zeroed();
            state.w[..8].copy_from_slice(&[
                0xa5a5_a5a5,
                0x7fff_ffff,
                0x8000_0000,
                0x42ff_031a,
                0xaedf_002f,
                0x8555_deaf,
                0x1234_5678,
                0xcafe_beef,
            ]);
            if i & 1 == 0 {
                state.w[1] = state.w[2];
            }
            if i & 2 != 0 {
                state.w[5] = value;
            }
            state.w[I_PRED] = 0x44ab_5500 | if i & 4 != 0 { 0xff } else { 0 };
            state.w[I_USR] = 0x0080_0003;
            cases.push((encoding.clone(), state));
        }
    }
    assert_eq!(opcodes.len(), FORMS.len());
    assert_eq!(cases.len(), 3008);
    check_packets(&oracle, &packets, &words, &cases, 8);
}

#[test]
fn addipc_uses_the_linked_packet_pc_including_the_extender() {
    let Some((oracle, pc)) = oracle_wire::fixture_symbol("", "testslot") else {
        return oracle_wire::unavailable("Hexagon testslot symbol unavailable");
    };
    let mut packets = Vec::new();
    let mut sums = Vec::new();
    for (prefix, values) in [("#", &[0u32, 63][..]), ("##", &VALUES[..])] {
        for &value in values {
            packets.push(format!("{{ r0=add(pc,{prefix}{value:#010x}) }}"));
            sums.push(pc.wrapping_add(value));
        }
    }
    let Some(words) = assemble_packets(&packets) else {
        return oracle_wire::unavailable("Hexagon assembler unavailable");
    };
    let cases: Vec<_> = words
        .iter()
        .cloned()
        .map(|w| (w, HexState::zeroed()))
        .collect();
    let reference = run_oracle(&oracle, &cases);
    assert_eq!(reference.len(), sums.len());
    for (i, result) in reference.iter().enumerate() {
        assert_eq!(words[i].len(), if i < 2 { 1 } else { 2 }, "{}", packets[i]);
        assert_eq!(result.w[0], sums[i], "{}", packets[i]);
    }
    check_results(&packets, &words, &cases, 1, &reference, pc);
}
