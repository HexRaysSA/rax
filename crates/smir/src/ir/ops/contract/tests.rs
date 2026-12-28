//! The compiler checks the exhaustive router. Each family only sees its
//! subset of OpKind, so also check both sides of that boundary.

use super::*;
use std::collections::{BTreeMap, BTreeSet};

/// Extract names from match patterns only. Nested payload checks in the
/// bodies can refer to the same operation again.
fn patterns(source: &str) -> impl Iterator<Item = &str> {
    source.split(['\n', '|']).filter_map(|pattern| {
        let pattern = pattern.trim_start();
        let name = pattern.strip_prefix("Self::")?;
        name.split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .next()
    })
}

#[test]
fn every_operation_routes_to_exactly_one_rule() {
    let dispatch = include_str!("mod.rs").split_once("fn describe(").unwrap().1;
    let mut routes = BTreeMap::new();
    let mut remaining = dispatch;
    while let Some((patterns_text, call)) = remaining.split_once("=> self.") {
        let (family, tail) = call.split_once("_contract(query)").unwrap();
        for name in patterns(patterns_text) {
            assert_eq!(
                routes.insert(name, family),
                None,
                "duplicate route for {name}"
            );
        }
        remaining = tail;
    }
    let mut rules = BTreeSet::new();
    for (family, source) in [
        ("alu", include_str!("alu.rs")),
        ("floating", include_str!("floating.rs")),
        ("guest", include_str!("guest.rs")),
        ("memory", include_str!("memory.rs")),
        ("packed", include_str!("packed.rs")),
        ("system", include_str!("system.rs")),
        ("vector", include_str!("vector.rs")),
    ] {
        for name in patterns(source) {
            assert!(rules.insert(name), "duplicate rule for {name}");
            assert_eq!(routes.remove(name), Some(family), "misrouted {name}");
        }
    }
    assert!(routes.is_empty(), "missing rules for {routes:?}");
    assert_eq!(rules.len(), 397, "review coverage when changing OpKind");
}

fn check(kind: OpKind, reads: &[VReg], writes: &[VReg], valid: bool) {
    let mut events = Vec::new();
    let effects = kind.inspect(Inspection::Analyze, |reg, write| events.push((reg, write)));
    let expected: Vec<_> = reads
        .iter()
        .map(|&r| (r, false))
        .chain(writes.iter().map(|&r| (r, true)))
        .collect();
    assert_eq!(events, expected, "{kind:?}");
    let mut appended = vec![VReg::virt(999)];
    kind.append_source_vregs(&mut appended);
    kind.append_dests(&mut appended);
    assert_eq!(appended[0], VReg::virt(999));
    assert_eq!(&appended[1..], [reads, writes].concat());
    assert_eq!(kind.source_vregs(), reads);
    assert_eq!(kind.dests(), writes);
    assert!(effects.written.contains(effects.must_write));
    assert_eq!(kind.flags_read(), effects.read);
    assert_eq!(kind.flags_written(), effects.written);
    assert_eq!(kind.flags_must_write(), effects.must_write);
    assert_eq!(kind.has_side_effects(), effects.has_side_effects());
    events.clear();
    let checked = kind.inspect(Inspection::Validate, |reg, write| events.push((reg, write)));
    assert_eq!(checked.valid, valid, "{kind:?}");
    if valid {
        assert_eq!(events, expected);
    } else {
        assert!(events.is_empty(), "invalid payload evaluated for {kind:?}");
    }
    let candidate = kind.is_jit_safe();
    let op = SmirOp::new(OpId(0), 0, kind);
    assert_eq!(op.is_jit_safe(), candidate && valid, "{op:?}");
}

#[test]
fn family_rules_agree_across_inspection_modes() {
    let [a, b, c] = [1, 2, 3].map(VReg::virt);
    let gpr = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let xmm = VReg::Arch(ArchReg::X86(X86Reg::Xmm(0)));
    let sp = VReg::Arch(ArchReg::X86(X86Reg::Rsp));
    for valid in [true, false] {
        let scalar = if valid { gpr } else { xmm };
        let vector = if valid { xmm } else { gpr };
        let width = if valid { OpWidth::W32 } else { OpWidth::W128 };
        check(
            OpKind::Adc {
                dst: a,
                src1: scalar,
                src2: SrcOperand::Reg(scalar),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            &[scalar, scalar],
            &[a],
            valid,
        );
        check(
            OpKind::ArmRegShift {
                dst: a,
                src: b,
                amount: SrcOperand::Reg(c),
                shift: ShiftOp::Lsl,
                width,
                flags: FlagUpdate::All,
            },
            &[b, c],
            &[a],
            valid,
        );
        check(
            OpKind::Store {
                src: a,
                addr: Address::Direct(b),
                width: if valid { MemWidth::B8 } else { MemWidth::B16 },
            },
            &[a, b],
            &[],
            valid,
        );
        check(
            OpKind::FAdd {
                dst: a,
                src1: b,
                src2: vector,
                precision: FpPrecision::F32,
            },
            &[b, vector],
            &[a],
            valid,
        );
        check(
            OpKind::VAdd {
                dst: xmm,
                src1: b,
                src2: c,
                elem: VecElementType::I32,
                lanes: if valid { 4 } else { 5 },
            },
            &[b, c],
            &[xmm],
            valid,
        );
        check(
            OpKind::X86Sha512Msg2 {
                dst: a,
                src: vector,
            },
            &[a, vector],
            &[a],
            valid,
        );
        check(
            OpKind::X86StackFlags(X86StackFlagsOp {
                kind: X86StackFlagsKind::Pop,
                width,
                requires_apx: false,
                next_pc: 0x1001,
            }),
            &[sp],
            &[sp],
            valid,
        );
    }
}

#[test]
fn implicit_state_and_conditional_exits_are_not_lost() {
    let [a, b, c] = [1, 2, 3].map(VReg::virt);
    let usr = VReg::Arch(ArchReg::Hexagon(HexagonReg::Usr));
    let hex = |op| OpKind::HexFpDf {
        dst: a,
        src1: b,
        src2: c,
        src3: a,
        op,
    };
    check(hex(HexDfOp::DfMpyFix), &[b, c, usr], &[a], true);
    check(hex(HexDfOp::DfMpyHh), &[b, c, a, usr], &[a, usr], true);
    let load = OpKind::Load {
        dst: a,
        addr: Address::Direct(b),
        width: MemWidth::B2,
        sign: SignExtend::Zero,
    };
    let rule = load.effects();
    assert!(rule.has_side_effects());
    assert!(rule.exit_observes_state(true));
    assert!(!rule.exit_observes_state(false));
    let mut shift = OpKind::Shl {
        dst: a,
        src: b,
        amount: SrcOperand::Reg(c),
        width: OpWidth::W16,
        flags: FlagUpdate::All,
    };
    assert_eq!(shift.effects().output_width, Some(OpWidth::W16));
    assert!(shift.flags_must_write().is_empty());
    assert!(!shift.flags_written().is_empty());
    *shift.flags_written_mut().unwrap() = FlagUpdate::None;
    assert!(shift.flags_written().is_empty());
    assert!(shift.is_jit_safe());
    assert!(!SmirOp::with_hint(OpId(0), 0, shift, X86OpHint::ShiftGroup6).is_jit_safe());
}
