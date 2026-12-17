//! Validate native packet boundaries on both lowerers.
use super::*;

#[test]
fn scalar_memory_requires_one_matching_guard_and_a_bounded_width() {
    use crate::error::MemoryAccessKind::{Fetch, Read, Write};
    use crate::smir::ir::types::{Address, MemWidth::*, SignExtend};
    let address = Address::Direct(r(1));
    let guard = |width, access, cond| K::CheckMemoryAlignment {
        addr: address.clone(),
        width,
        access,
        cond,
    };
    let load = |width| K::Load {
        dst: r(3),
        addr: address.clone(),
        width,
        sign: SignExtend::Zero,
    };
    let store = K::Store {
        src: r(0),
        addr: address.clone(),
        width: B4,
    };
    for width in [B1, B2, B4, B8, B16, B32, B64] {
        let zero = K::HexagonZeroLine {
            addr: address.clone(),
        };
        assert_eq!(zero.source_vregs(), vec![r(1)]);
        assert!(zero.writes_memory() && zero.has_side_effects() && !zero.reads_memory());
        assert!(!zero.is_jit_safe());
        for (access, cond) in [(Write, None), (Read, None), (Write, Some(r(2)))] {
            let ops = packet([guard(width, access, cond), zero.clone()]);
            assert!(!ops[2].is_jit_safe());
            assert_eq!(
                lower_both(&ops, Profile::CycleAndTimer).is_some(),
                width == B32 && access == Write && cond.is_none()
            );
        }
        let raw = K::HexagonLoadBytes {
            dst: VReg::Virtual(VirtualId(0)),
            addr: address.clone(),
            width,
        };
        assert_eq!(raw.source_vregs(), vec![r(1)]);
        assert!(raw.reads_memory() && raw.has_side_effects() && !raw.writes_memory());
        assert!(!raw.is_jit_safe());
        let ops = packet([guard(width, Read, None), raw]);
        assert!(!ops[1].is_jit_safe());
        assert_eq!(
            lower_both(&ops, Profile::CycleAndTimer).is_some(),
            matches!(width, B2 | B4)
        );
        let ops = packet([guard(width, Read, None), load(width)]);
        assert_eq!(
            lower_both(&ops, Profile::CycleAndTimer).is_some(),
            width.bytes() <= 8
        );
    }
    for body in [
        vec![load(B4)],
        vec![store.clone()],
        vec![guard(B4, Read, None)],
        vec![guard(B2, Read, None), load(B4)],
        vec![guard(B4, Write, None), load(B4)],
        vec![guard(B4, Fetch, None), load(B4)],
        vec![guard(B4, Read, None), store.clone()],
        vec![guard(B4, Read, Some(r(2))), load(B4)],
        vec![guard(B4, Read, None), guard(B4, Read, None), load(B4)],
        vec![guard(B4, Read, None), load(B4), store],
        vec![
            guard(B4, Write, None),
            K::AtomicStore {
                src: r(0),
                addr: address.clone(),
                width: B4,
                order: crate::smir::ir::types::MemoryOrder::Relaxed,
            },
        ],
        vec![
            guard(B2, Write, None),
            K::AtomicStore {
                src: r(0),
                addr: address.clone(),
                width: B2,
                order: crate::smir::ir::types::MemoryOrder::Release,
            },
        ],
        vec![
            guard(B4, Read, None),
            K::Load {
                dst: arch(HexagonReg::P(0)),
                addr: address.clone(),
                width: B4,
                sign: SignExtend::Zero,
            },
        ],
    ] {
        let ops = packet(body);
        assert!(
            lower_both(&ops, Profile::CycleAndTimer).is_none(),
            "{ops:?}"
        );
    }
}

#[test]
fn no_service_or_publication_if_computed_guard_disagrees_with_request() {
    use crate::error::MemoryAccessKind::Read;
    use crate::smir::ir::types::{Address, MemWidth::B4, SignExtend};
    let leaf = lower_leaf(&packet([
        K::CheckMemoryAlignment {
            addr: Address::Direct(r(1)),
            width: B4,
            access: Read,
            cond: Some(r(2)),
        },
        add(),
        K::PredLoad {
            dst: r(6),
            addr: Address::Direct(r(3)),
            width: B4,
            signed: SignExtend::Zero,
            cond: r(4),
        },
    ]));
    let mut regs = HexagonRegisters::default();
    regs.r[0] = 0x1234;
    let mut frame = Vec::new();
    for (a, b, cond, allowed) in [(12, 16, 1, false), (12, 12, 0, false), (12, 12, 1, true)] {
        regs.r[1] = a;
        regs.r[2] = 1;
        regs.r[3] = b;
        regs.r[4] = cond;
        let mut called = false;
        let completed = leaf
            .compute(&regs, &mut frame, &PacketState::default(), |request| {
                called = true;
                assert_eq!(request.address, 12);
                assert!(matches!(
                    request.kind,
                    TransferKind::Scalar(Action::Load, _)
                ));
                Ok(Some(0xface_cafe))
            })
            .unwrap();
        assert_eq!(completed, allowed.then_some(Outcome::Ready));
        assert_eq!(called, allowed);
        assert_eq!((regs.r[0], regs.r[6]), (0x1234, 0));
    }
}

#[test]
fn memop_admission_requires_a_complete_unsigned_update() {
    use crate::error::MemoryAccessKind::Write;
    use crate::smir::ir::types::{Address, MemWidth::*, SignExtend};
    let temp = VReg::Virtual(VirtualId(0));
    let guard = |width| K::CheckMemoryAlignment {
        addr: Address::Direct(r(1)),
        width,
        access: Write,
        cond: None,
    };
    let read = |dst, width, sign| K::Load {
        dst,
        addr: Address::Direct(r(1)),
        width,
        sign,
    };
    let store = |width| K::Store {
        src: temp,
        addr: Address::Direct(r(1)),
        width,
    };
    for width in [B1, B2, B4, B8, B16] {
        let ops = packet([
            guard(width),
            read(temp, width, SignExtend::Zero),
            store(width),
        ]);
        assert_eq!(
            lower_both(&ops, Profile::CycleAndTimer).is_some(),
            matches!(width, B1 | B2 | B4)
        );
    }
    let load = read(temp, B4, SignExtend::Zero);
    for body in [
        vec![guard(B4), load.clone()],
        vec![guard(B4), load.clone(), store(B2)],
        vec![guard(B4), load.clone(), store(B4), store(B4)],
        vec![guard(B4), read(temp, B4, SignExtend::Sign), store(B4)],
        vec![
            guard(B4),
            read(r(2), B4, SignExtend::Zero),
            K::Store {
                src: r(2),
                addr: Address::Direct(r(1)),
                width: B4,
            },
        ],
        vec![
            guard(B4),
            load,
            K::PredStore {
                src: SrcOperand::Reg(temp),
                cond: r(3),
                addr: Address::Direct(r(1)),
                width: B4,
            },
        ],
    ] {
        assert!(lower_both(&packet(body), Profile::CycleAndTimer).is_none());
    }
}

#[test]
fn memop_writeback_cannot_redirect_or_retry_the_original_read() {
    use crate::error::MemoryAccessKind::Write;
    use crate::smir::ir::types::{Address, MemWidth::B4, SignExtend::Zero};
    let tmp = VReg::Virtual(VirtualId(0));
    let leaf = lower_leaf(&packet([
        K::CheckMemoryAlignment {
            addr: Address::Direct(r(1)),
            width: B4,
            access: Write,
            cond: None,
        },
        K::Load {
            dst: tmp,
            addr: Address::Direct(r(1)),
            width: B4,
            sign: Zero,
        },
        K::Add {
            dst: tmp,
            src1: tmp,
            src2: SrcOperand::Imm(7),
            width: W32,
            flags: FlagUpdate::None,
        },
        K::Store {
            src: tmp,
            addr: Address::Direct(r(2)),
            width: B4,
        },
    ]));
    let mut regs = HexagonRegisters::default();
    let mut frame = Vec::new();
    regs.r[1] = 0x2000;
    for target in [0x2000, 0x2004, 0x2000] {
        regs.r[2] = target;
        let mut requests = Vec::new();
        let result = leaf.compute(&regs, &mut frame, &PacketState::default(), |request| {
            assert_eq!(request.address, 0x2000);
            assert!(request.vector.is_none());
            requests.push((request.kind, request.value));
            Ok(Some(0xffff_fffd))
        });
        assert!(matches!(
            requests[0].0,
            TransferKind::Scalar(Action::ModifyRead, _)
        ));
        if target == 0x2000 {
            assert_eq!(result.unwrap(), Some(Outcome::Ready));
            assert_eq!(requests.len(), 2);
            assert!(matches!(
                requests[1].0,
                TransferKind::Scalar(Action::ModifyWrite, _)
            ));
            assert_eq!(requests[1].1, 4);
        } else {
            assert!(result.is_err());
            assert_eq!(requests.len(), 1);
        }
    }
}

#[test]
fn locked_access_requires_a_final_conflict_free_boundary() {
    use crate::error::MemoryAccessKind::{Read, Write};
    use crate::smir::ir::types::{Address, MemWidth::*};
    let address = Address::Direct(r(1));
    let tmp = VReg::Virtual(VirtualId(0));
    let guard = |width, access| K::CheckMemoryAlignment {
        addr: address.clone(),
        width,
        access,
        cond: None,
    };
    let ll = |width, dst| K::LoadExclusive {
        dst,
        addr: address.clone(),
        width,
        order: crate::smir::ir::types::MemoryOrder::Acquire,
    };
    let sc = |width, status| K::StoreExclusive {
        status,
        src: r(2),
        addr: address.clone(),
        width,
        order: crate::smir::ir::types::MemoryOrder::Release,
    };
    let admit = |body| lower_both(&packet(body), Profile::CycleAndTimer).is_some();
    for width in [B1, B2, B4, B8, B16, B32, B64] {
        let valid = matches!(width, B4 | B8);
        assert_eq!(admit(vec![guard(width, Read), ll(width, tmp)]), valid);
        assert_eq!(admit(vec![sc(width, tmp)]), valid);
        assert!(!admit(vec![ll(width, tmp)]));
        assert!(!admit(vec![guard(width, Write), sc(width, tmp)]));
    }
    let claim = K::HexagonCheckGprWrites {
        mask: 4,
        cond: None,
        sense: true,
    };
    for body in [
        vec![guard(B4, Read), ll(B8, tmp)],
        vec![guard(B4, Write), ll(B4, tmp)],
        vec![guard(B8, Read), ll(B8, r(2))],
        vec![sc(B4, r(2))],
        vec![guard(B4, Read), ll(B4, tmp), sc(B4, tmp)],
        vec![sc(B4, tmp), sc(B4, tmp)],
        vec![claim.clone(), guard(B4, Read), ll(B4, r(2)), claim.clone()],
        vec![claim.clone(), sc(B8, tmp), claim.clone()],
    ] {
        assert!(!admit(body));
    }
    // A real duplicate detected before the reservation service is safe.
    assert!(admit(vec![claim.clone(), claim, sc(B4, tmp)]));
}

#[test]
fn frame_check_requires_an_unconditional_saved_pair_and_a_modern_profile() {
    use crate::error::MemoryAccessKind::Write;
    use crate::smir::ir::types::{Address, MemWidth::*};
    let temp = VReg::Virtual(VirtualId(0));
    let sp = K::Sub {
        dst: temp,
        src1: r(29),
        src2: SrcOperand::Imm(24),
        width: W32,
        flags: FlagUpdate::None,
    };
    let check = K::HexagonCheckFrame {
        sp: temp,
        limit: arch(HexagonReg::FrameLimit),
    };
    let addr = Address::Direct(r(1));
    let guard = |width, cond| K::CheckMemoryAlignment {
        addr: addr.clone(),
        width,
        access: Write,
        cond,
    };
    let store = |width| K::Store {
        src: r(0),
        addr: addr.clone(),
        width,
    };
    let accept = |body| lower_both(&packet(body), Profile::CycleAndTimer).is_some();
    let mut valid = packet([guard(B8, None), store(B8), sp.clone(), check.clone()]);
    assert!(lower_both(&valid, Profile::CycleAndTimer).is_some());
    for (profile, kind) in [
        (Profile::None, K::HexagonLegacyPacketCommit),
        (Profile::Cycle, K::HexagonCyclePacketCommit),
    ] {
        valid.last_mut().unwrap().kind = kind;
        assert!(lower_both(&valid, profile).is_none());
    }
    for body in [
        vec![sp.clone(), check.clone()],
        vec![guard(B4, None), store(B4), sp.clone(), check.clone()],
        vec![guard(B8, None), store(B8), check.clone()],
        vec![
            guard(B8, None),
            store(B8),
            sp.clone(),
            check.clone(),
            check.clone(),
        ],
        vec![
            guard(B8, None),
            store(B8),
            sp.clone(),
            K::HexagonCheckFrame {
                sp: temp,
                limit: r(16),
            },
        ],
        vec![
            guard(B8, Some(r(0))),
            K::PredStore {
                src: SrcOperand::Reg(r(3)),
                addr: addr.clone(),
                width: B8,
                cond: r(0),
            },
            sp,
            check,
        ],
    ] {
        assert!(!accept(body));
    }
}

#[path = "indexed.rs"]
mod indexed;
#[path = "pairs.rs"]
mod pairs;
#[path = "vmem.rs"]
mod vmem;
