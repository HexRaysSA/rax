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
        assert_eq!(state.selected_thread, (mask & 1 != 0).then_some(Nmi));
        assert_eq!(regs.r[31], mask);
    }
}
