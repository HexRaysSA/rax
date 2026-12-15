//! VMEM and VMEMU must only expose a single checked input or output
//! span. Exercise both emitters, then execute the current host mapping.
use super::*;
use crate::smir::ir::ops::{HvxAccess, HvxMemoryOp};
use crate::smir::ir::types::{Address, MemWidth::B4, SignExtend};

fn line(base: VReg, aligned: bool, access: HvxAccess) -> HvxMemoryOp {
    HvxMemoryOp {
        base,
        aligned,
        offset: -128,
        pred: None,
        access,
    }
}

#[test]
fn vector_memory_requires_typed_spans_and_independent_requests() {
    let v = arch(HexagonReg::V(5));
    let q = arch(HexagonReg::Q(3));
    let p = arch(HexagonReg::P(2));
    let tmp = VReg::Virtual(VirtualId(0));
    let load = |dst, merge| HvxAccess::Load {
        dst,
        merge,
        histogram: false,
    };
    let store = |src, pred| HvxAccess::Store {
        src,
        mask: Some((pred, false)),
    };
    let first = line(r(1), true, load(v, v));
    let last = line(r(2), true, store(v, q));
    let accepted = |ops| lower_both(&packet(ops), Profile::CycleAndTimer).is_some();
    for invalid in [
        line(v, true, load(v, v)),
        line(q, true, load(v, v)),
        line(p, false, store(v, q)),
        line(r(1), true, load(r(2), v)),
        line(r(1), true, load(q, v)),
        line(r(1), true, store(q, v)),
        line(r(1), true, store(v, p)),
        line(r(1), true, store(tmp, q)),
        HvxMemoryOp {
            pred: Some((q, false)),
            ..first
        },
        HvxMemoryOp {
            pred: Some((p, true)),
            access: load(v, tmp),
            ..first
        },
    ] {
        assert!(!accepted(vec![K::HvxMemory(invalid)]), "{invalid:?}");
    }
    let pair = |a, b| vec![K::HvxMemory(a), K::HvxMemory(b)];
    assert!(accepted(pair(first, last)));
    assert!(!accepted(pair(last, first)));
    assert!(!accepted(pair(first, first)));
    assert!(!accepted(pair(
        HvxMemoryOp {
            aligned: false,
            ..first
        },
        last
    )));
    assert!(!accepted(pair(
        first,
        HvxMemoryOp {
            aligned: false,
            ..last
        }
    )));
    for (base, pred, ok) in [
        (r(2), None, true),
        (tmp, None, false),
        (r(2), Some((tmp, true)), false),
    ] {
        let addr = Address::Direct(r(1));
        assert_eq!(
            accepted(vec![
                K::CheckMemoryAlignment {
                    addr: addr.clone(),
                    width: B4,
                    access: crate::error::MemoryAccessKind::Read,
                    cond: None
                },
                K::Load {
                    dst: tmp,
                    addr,
                    width: B4,
                    sign: SignExtend::Zero
                },
                K::HvxMemory(HvxMemoryOp { base, pred, ..last }),
            ]),
            ok
        );
    }
}

#[test]
fn line_payload_preserves_merge_and_exposes_only_enabled_bytes() {
    let v = arch(HexagonReg::V(5));
    let q = arch(HexagonReg::Q(1));
    let p = arch(HexagonReg::P(2));
    let tmp = VReg::Virtual(VirtualId(0));
    let load = HvxMemoryOp {
        pred: Some((p, false)),
        ..line(
            r(1),
            true,
            HvxAccess::Load {
                dst: tmp,
                merge: v,
                histogram: false,
            },
        )
    };
    let store = line(
        r(2),
        true,
        HvxAccess::Store {
            src: tmp,
            mask: Some((q, false)),
        },
    );
    let leaf = lower_leaf(&packet([K::HvxMemory(load), K::HvxMemory(store)]));
    let mut regs = HexagonRegisters::default();
    regs.r[1] = 0x47;
    regs.r[2] = 0x181;
    regs.v[5] = [0x1111_1111; 32];
    regs.q[1] = [0x8000_0001, 0x4, 0x8, 0x8000_0000];
    let mut frame = Vec::new();
    for guard in [0xfe, 1, 0, 0xff] {
        regs.p[2] = guard;
        let active = guard & 1 == 0;
        let mut calls = 0;
        let result = leaf
            .compute(&regs, &mut frame, &PacketState::default(), |request| {
                calls += 1;
                match request.vector.unwrap() {
                    VectorIo::Indexed(_) => panic!("unexpected indexed transfer"),
                    VectorIo::Load(cells) => {
                        assert!(active && calls == 1);
                        assert_eq!(request.address, 0xffff_ff80);
                        assert_eq!(request.following.unwrap().address, 0x100);
                        cells.fill(0xface);
                    }
                    VectorIo::Store(cells, mask) => {
                        assert!(request.following.is_none());
                        assert_eq!(request.address, 0x100);
                        assert_eq!(mask, Some(!0x8000_0000_0000_0008_0000_0004_8000_0001u128));
                        assert_eq!(
                            *cells,
                            [if active {
                                0xface
                            } else {
                                0x1111_1111_1111_1111
                            }; 16]
                        );
                    }
                }
                Ok(Some(0))
            })
            .unwrap();
        assert_eq!(result, Some(Outcome::Ready));
        assert_eq!(calls, 1 + usize::from(active));
    }
}
