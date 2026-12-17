//! Two data slots can share a packet. Only the data operand of a
//! new-value store can depend on the result of the slot 1 load.
use super::*;
use crate::error::MemoryAccessKind::{self, Read, Write};
use crate::smir::ir::types::{Address, MemWidth::B4, SignExtend};

fn guard(access: MemoryAccessKind, base: VReg) -> K {
    K::CheckMemoryAlignment {
        addr: Address::Direct(base),
        width: B4,
        access,
        cond: None,
    }
}
fn load(dst: VReg, base: VReg) -> K {
    K::Load {
        dst,
        addr: Address::Direct(base),
        width: B4,
        sign: SignExtend::Zero,
    }
}
fn store(src: VReg, base: VReg) -> K {
    K::Store {
        src,
        addr: Address::Direct(base),
        width: B4,
    }
}

#[test]
fn forwarding_is_limited_to_store_data_and_two_ordinary_transfers() {
    let checked = |ops| lower_both(&packet(ops), Profile::CycleAndTimer).is_some();
    let mut first = vec![guard(Read, r(1)), load(r(2), r(1))];
    for tail in [
        vec![guard(Read, r(2)), load(r(0), r(2))],
        vec![guard(Read, r(3)), load(r(0), r(2))],
        vec![guard(Write, r(2)), store(r(0), r(3))],
        vec![guard(Write, r(3)), store(r(0), r(2))],
        vec![add(), guard(Read, r(0)), load(r(3), r(0))],
        vec![
            guard(Read, r(3)),
            K::LoadExclusive {
                dst: r(5),
                addr: Address::Direct(r(3)),
                width: B4,
                order: crate::smir::ir::types::MemoryOrder::Acquire,
            },
        ],
        vec![
            guard(Write, r(3)),
            K::AtomicStore {
                src: r(5),
                addr: Address::Direct(r(3)),
                width: B4,
                order: crate::smir::ir::types::MemoryOrder::Release,
            },
        ],
        vec![
            guard(Read, r(3)),
            load(r(4), r(3)),
            guard(Write, r(5)),
            store(r(2), r(5)),
        ],
    ] {
        let ops = [first.clone(), tail].concat();
        assert!(!checked(ops.clone()), "{ops:?}");
    }
    let tmp = VReg::Virtual(VirtualId(0));
    let cmp = K::Cmp {
        src1: r(2),
        src2: SrcOperand::Imm(0),
        width: W32,
    };
    let cc = K::SetCC {
        dst: tmp,
        cond: Condition::Eq,
        width: W32,
    };
    let test = K::CheckMemoryAlignment {
        access: Write,
        addr: Address::Direct(r(3)),
        width: B4,
        cond: Some(tmp),
    };
    let pred_store = K::PredStore {
        src: SrcOperand::Reg(r(2)),
        addr: Address::Direct(r(3)),
        width: B4,
        cond: tmp,
    };
    assert!(!checked(
        [first.clone(), vec![cmp, cc, test, pred_store]].concat()
    ));
    first.extend([guard(Write, r(3)), store(r(2), r(3))]);
    assert!(checked(first));
}

#[test]
fn second_guard_must_match_before_the_first_request_and_never_redirect_the_store() {
    let leaf = lower_leaf(&packet([
        guard(Read, r(1)),
        load(r(2), r(1)),
        guard(Write, r(3)),
        store(r(2), r(4)),
    ]));
    let mut regs = HexagonRegisters::default();
    regs.r[1] = 0x100;
    regs.r[2] = 0xdead_beef;
    regs.r[3] = 0x200;
    let mut frame = Vec::new();
    for (base, decline, calls) in [(0x204, false, 0), (0x200, true, 1), (0x200, false, 2)] {
        regs.r[4] = base;
        let mut count = 0;
        let outcome = leaf
            .compute(&regs, &mut frame, &PacketState::default(), |request| {
                count += 1;
                if count == 1 {
                    assert_eq!(request.address, 0x100);
                    assert_eq!(request.following.unwrap().address, 0x200);
                    return Ok((!decline).then_some(0x1234_5678));
                }
                assert_eq!(request.address, 0x200);
                assert!(request.following.is_none());
                assert_eq!(request.value, 0x1234_5678);
                Ok(Some(0))
            })
            .unwrap();
        assert_eq!(count, calls);
        assert_eq!(outcome, (calls == 2).then_some(Outcome::Ready));
        assert_eq!(regs.r[2], 0xdead_beef);
    }
    // A runtime error after a real read must never replay it.
    let mut count = 0;
    let outcome = leaf.compute(&regs, &mut frame, &PacketState::default(), |_| {
        count += 1;
        Ok((count == 1).then_some(7))
    });
    assert!(matches!(outcome, Err(crate::error::Error::Emulator(_))));
    assert_eq!(count, 2);
}
