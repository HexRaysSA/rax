//! Indexed plans must be complete before either leaf can execute.
use super::*;
use crate::smir::ir::ops::{HvxAccess, HvxIndexedAccess, HvxIndexedOp, HvxMemoryOp, HvxOffsets};

fn indexed(access: HvxIndexedAccess) -> HvxIndexedOp {
    HvxIndexedOp {
        base: r(4),
        modifier: arch(HexagonReg::M(0)),
        offsets: HvxOffsets::Words(arch(HexagonReg::V(1))),
        mask: None,
        access,
    }
}

fn gather() -> (HvxIndexedOp, HvxMemoryOp) {
    let dst = VReg::Virtual(VirtualId(0));
    let valid = VReg::Virtual(VirtualId(1));
    let load = indexed(HvxIndexedAccess::Gather { dst, valid });
    let store = HvxMemoryOp {
        base: r(6),
        offset: 0,
        aligned: true,
        pred: None,
        access: HvxAccess::Store {
            src: dst,
            mask: Some((valid, true)),
        },
    };
    (load, store)
}

#[test]
fn gather_requires_its_exact_byte_mask_and_aligned_new_value_consumer() {
    let (load, store) = gather();
    let accepted = |body| lower_both(&packet(body), Profile::CycleAndTimer).is_some();
    let pair = |g, s| vec![K::HvxIndexed(g), K::HvxMemory(s)];
    assert!(accepted(pair(load, store)));
    assert!(accepted(pair(
        load,
        HvxMemoryOp {
            pred: Some((arch(HexagonReg::P(0)), true)),
            ..store
        }
    )));
    assert!(!accepted(vec![K::HvxIndexed(load)]));
    let HvxIndexedAccess::Gather { dst, valid } = load.access else {
        unreachable!()
    };
    let q = arch(HexagonReg::Q(1));
    for tail in [
        HvxMemoryOp {
            aligned: false,
            ..store
        },
        HvxMemoryOp {
            access: HvxAccess::Store {
                src: dst,
                mask: None,
            },
            ..store
        },
        HvxMemoryOp {
            access: HvxAccess::Store {
                src: dst,
                mask: Some((q, true)),
            },
            ..store
        },
        HvxMemoryOp {
            access: HvxAccess::Store {
                src: dst,
                mask: Some((valid, false)),
            },
            ..store
        },
        HvxMemoryOp {
            access: HvxAccess::Store {
                src: arch(HexagonReg::V(1)),
                mask: Some((valid, true)),
            },
            ..store
        },
    ] {
        assert!(!accepted(pair(load, tail)), "{tail:?}");
    }
    for head in [
        HvxIndexedOp {
            modifier: r(0),
            ..load
        },
        HvxIndexedOp {
            mask: Some(r(0)),
            ..load
        },
        indexed(HvxIndexedAccess::Gather { dst, valid: dst }),
        indexed(HvxIndexedAccess::Gather { dst, valid: q }),
        HvxIndexedOp {
            offsets: HvxOffsets::WideHalfwords { even: q, odd: r(2) },
            ..load
        },
    ] {
        assert!(!accepted(pair(head, store)), "{head:?}");
    }
    let add = indexed(HvxIndexedAccess::Scatter {
        data: arch(HexagonReg::V(2)),
        accumulate: true,
    });
    assert!(accepted(vec![K::HvxIndexed(add)]));
    assert!(!accepted(vec![K::HvxIndexed(HvxIndexedOp {
        mask: Some(q),
        ..add
    })]));
    assert!(!accepted(pair(add, store)));
}

#[test]
fn gather_carries_valid_bytes_to_the_actual_store_and_never_issues_invalid_regions() {
    let (mut load, store) = gather();
    load.mask = Some(arch(HexagonReg::Q(1)));
    let leaf = lower_leaf(&packet([K::HvxIndexed(load), K::HvxMemory(store)]));
    let mut regs = HexagonRegisters::default();
    regs.r[6] = 0x303f;
    regs.v[1].fill(u32::MAX);
    regs.v[1][0] = 1;
    regs.v[1][1] = 5; // crosses the end
    regs.v[1][31] = 4;
    regs.q[1] = [0xfb, 0, 0, 0xc000_0000];
    let mut frame = Vec::new();
    for (base, modifier, valid) in [
        (0x2003, 5, true),
        (0x2003, 0x8000_0000, false),
        (0xffff_fffc, 7, false),
        (0xffff_fff8, 7, true),
    ] {
        regs.r[4] = base;
        regs.c[6] = modifier;
        let mut calls = 0;
        let outcome = leaf
            .compute(&regs, &mut frame, &PacketState::default(), |request| {
                assert!(valid);
                calls += 1;
                match request.vector.unwrap() {
                    VectorIo::Indexed(io) => {
                        assert_eq!(calls, 1);
                        assert_eq!(request.following.unwrap().address, 0x3000);
                        assert_eq!((io.base, io.limit), (base & !3, modifier | 3));
                        let mut spans = Vec::new();
                        io.lanes
                            .visit(|address, range| {
                                spans.push((address, range));
                                Ok::<_, ()>(())
                            })
                            .unwrap();
                        let b = base & !3;
                        assert_eq!(spans, [(b + 1, 0..2), (b + 4, 3..4), (b + 6, 126..128)]);
                        let IndexOp::Gather(reply) = io.operation else {
                            unreachable!()
                        };
                        reply.fill(0xface);
                    }
                    VectorIo::Store(data, mask) => {
                        assert_eq!(calls, 2);
                        assert_eq!(request.address, 0x3000);
                        assert_eq!(*data, [0xface; 16]);
                        assert_eq!(mask, Some((3u128 << 126) | 11));
                    }
                    _ => panic!("unexpected line read"),
                }
                Ok(Some(0))
            })
            .unwrap();
        assert_eq!(calls, if valid { 2 } else { 0 });
        assert_eq!(
            outcome,
            Some(if valid {
                Outcome::Ready
            } else {
                Outcome::Exception(0x26)
            })
        );
    }
}
