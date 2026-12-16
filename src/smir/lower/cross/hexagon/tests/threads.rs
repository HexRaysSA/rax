//! Thread commands are solo operations. Only START, RESUME and NMI
//! consume a mask, and the mask is a real architectural GPR.
use super::*;
use crate::isa::hexagon::decode::{SystemOperation, ThreadCommand::*};

#[test]
fn thread_command_admission_checks_every_operand_before_mapping() {
    for command in [Wait, Stop, Start, Resume, Nmi] {
        for mask in [
            None,
            Some(r(0)),
            Some(r(31)),
            Some(r(32)),
            Some(VReg::imm(1)),
            Some(arch(HexagonReg::P(0))),
        ] {
            let op = K::HexagonSystem(SystemOperation::Thread { command, mask });
            let expected = if matches!(command, Stop | Wait) {
                mask.is_none()
            } else {
                mask == Some(r(0)) || mask == Some(r(31))
            };
            assert!(op.has_side_effects());
            assert!(!op.is_jit_safe());
            let ops = packet([op.clone()]);
            assert!(!ops[1].is_jit_safe());
            assert_eq!(
                lower_both(&ops, Profile::CycleAndTimer).is_some(),
                expected,
                "{op:?}"
            );
            assert!(lower_both(&packet([op, add()]), Profile::CycleAndTimer).is_none());
        }
    }
}

#[test]
fn thread_mask_is_evaluated_on_each_invocation_and_admission_must_agree() {
    let code = lower_leaf(&packet([K::HexagonSystem(SystemOperation::Thread {
        command: Nmi,
        mask: Some(r(31)),
    })]));
    let mut regs = HexagonRegisters::default();
    let mut frame = Vec::new();
    for thread in [
        None,
        Some((Nmi, Some(30))),
        Some((Start, Some(31))),
        Some((Nmi, None)),
    ] {
        let state = PacketState {
            thread,
            ..Default::default()
        };
        assert!(
            code.compute(&regs, &mut frame, &state, |_| panic!(
                "unexpected memory request"
            ))
            .unwrap()
            .is_none()
        );
    }
    let mut state = PacketState {
        thread: Some((Nmi, Some(31))),
        ..Default::default()
    };
    for mask in [1, 0, 0xffff_ffff, 0xffff_fffe, 0x8000_0001, 2] {
        regs.r[31] = mask;
        assert!(matches!(
            code.compute(&regs, &mut frame, &state, |_| panic!(
                "unexpected memory request"
            ))
            .unwrap(),
            Some(Outcome::Ready)
        ));
        code.publish(&mut regs, &frame, &mut state);
        assert_eq!(state.selected_thread, Some((Nmi, Some(mask))));
        assert_eq!(regs.r[31], mask);
    }
}

#[test]
fn peer_cells_reject_duplicate_mixed_or_unimplemented_registers() {
    use crate::smir::ir::ops::HexagonSupervisorOp::*;
    let read = |index, thread| {
        K::HexagonSupervisor(ReadThread {
            index,
            thread,
            dst: r(0),
        })
    };
    let write = |index, thread| {
        K::HexagonSupervisor(WriteThread {
            index,
            thread,
            src: r(1),
        })
    };
    for body in [
        vec![read(2, 6)],
        vec![write(10, u8::MAX)],
        vec![read(6, 0)],
        vec![write(1, 0)],
        vec![read(2, 1), write(10, 0)],
        vec![read(10, 4), read(10, 4)],
        vec![write(2, 1), write(2, 1)],
        vec![
            read(10, 1),
            K::HexagonSupervisor(Write {
                index: 10,
                src: r(3),
            }),
        ],
        vec![
            K::HexagonSupervisor(Read {
                index: 2,
                dst: r(3),
            }),
            write(2, 1),
        ],
    ] {
        assert!(lower_both(&packet(body), Profile::CycleAndTimer).is_none());
    }
    // A partial bank has no valid admission record, even on a one-thread board.
    use crate::isa::hexagon::decode::{
        InterruptOperation, SupervisorOperation, SupervisorTransfer,
    };
    let regs = HexagonRegisters::default();
    let access = SupervisorTransfer {
        operation: SupervisorOperation::Interrupt(InterruptOperation::ReadMask { thread: 1 }),
        system: 10,
        gpr: 0,
        pair: false,
    };
    let hardware = crate::isa::hexagon::HexagonHardware::new(HexagonIsa::V68);
    let transfer = crate::isa::hexagon::hardware::Transfer::new(access, &hardware, &regs);
    let state = PacketState {
        supervisor: Some(transfer),
        ..Default::default()
    };
    let mut frame = Vec::new();
    let code = lower_leaf(&packet([read(10, 0)]));
    assert!(
        code.compute(&regs, &mut frame, &state, |_| panic!(
            "unexpected memory request"
        ))
        .unwrap()
        .is_none()
    );
}
