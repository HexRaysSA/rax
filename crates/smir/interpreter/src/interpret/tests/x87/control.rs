//! Precise x87 no-wait control fault-frontier tests.

use rax_smir::ir::ops::X86X87ControlKind;

use super::*;

fn seed(ctx: &mut SmirContext) -> (crate::context::X86X87State, u64) {
    let rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    ctx.write_vreg(rax, 0xA5A5_5A5A_DEAD_BEEF);
    let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
        unreachable!()
    };
    x86.x87.control_word = 0x027F;
    x86.x87.status_word = (5 << 11) | 0xC7FF;
    x86.x87.tag_word = 0x6996;
    x86.x87.data_ptr = 0x1122_3344_5566_7788;
    x86.x87.instr_ptr = 0x8877_6655_4433_2211;
    x86.x87.last_opcode = 0x05A5;
    x86.x87.regs = std::array::from_fn(|index| {
        let mut raw = [index as u8; 10];
        raw[9] = 0x40 | index as u8;
        raw
    });
    (x86.x87.clone(), ctx.read_vreg(rax))
}

#[test]
fn x87_no_wait_controls_request_exact_direct_replay_before_any_commit() {
    for cr0_fault_bits in [1 << 2, 1 << 3, (1 << 2) | (1 << 3)] {
        for (name, bytes) in [
            ("FNCLEX", &[0xDB, 0xE2][..]),
            ("FNINIT", &[0xDB, 0xE3][..]),
            ("FNSTSW AX", &[0xDF, 0xE0][..]),
        ] {
            let mut ctx = SmirContext::new_x86_64();
            let (x87_before, rax_before) = seed(&mut ctx);
            let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
                unreachable!()
            };
            x86.cr0 = cr0_fault_bits;

            let result = execute_lifted_x86(bytes, &mut ctx, &mut FlatMemory::new(1));

            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Undefined {
                        addr: 0x1000,
                        opcode: 0
                    })
                ),
                "{name}, CR0={cr0_fault_bits:#x}: {result:?}"
            );
            let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(x86.x87, x87_before, "{name}, CR0={cr0_fault_bits:#x}");
            assert_eq!(
                ctx.read_vreg(VReg::Arch(ArchReg::X86(X86Reg::Rax))),
                rax_before,
                "{name}, CR0={cr0_fault_bits:#x}"
            );
        }
    }
}

/// FWAIT, FNOP and the obsolete instructions that do not wait, for every value
/// of CR0.MP, EM, TS and NE and with and without a pending exception.
#[test]
fn x87_instructions_without_effect_only_check_for_exceptions() {
    const MP: u64 = 1 << 1;
    const EM: u64 = 1 << 2;
    const TS: u64 = 1 << 3;
    const NE: u64 = 1 << 5;
    let kinds = [
        X86X87ControlKind::Wait,
        X86X87ControlKind::NoOperation { waits: true },
        X86X87ControlKind::NoOperation { waits: false },
    ];
    for kind in kinds {
        for case in 0..32u64 {
            let cr0 = (case & 7) << 1 | (case >> 3 & 1) << 5;
            let pending = case >> 4 != 0;
            let mut ctx = SmirContext::new_x86_64();
            seed(&mut ctx);
            let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
                unreachable!()
            };
            x86.cr0 = cr0;
            x86.x87.status_word &= !0x8080;
            if pending {
                x86.x87.status_word |= 0x8080;
            }
            let before = x86.x87.clone();

            let op = SmirOp::new(OpId(0), 0x1000, OpKind::X86X87Control { kind, addr: None });
            SmirInterpreter::new()
                .execute_op(&mut ctx, &mut FlatMemory::new(1), &op)
                .unwrap();

            let raises_mf = pending && cr0 & NE != 0;
            let raises = match kind {
                X86X87ControlKind::Wait => (cr0 & MP != 0 && cr0 & TS != 0) || raises_mf,
                X86X87ControlKind::NoOperation { waits } => {
                    cr0 & EM != 0 || cr0 & TS != 0 || (waits && raises_mf)
                }
                _ => unreachable!(),
            };
            let context = format!("{kind:?} CR0={cr0:#x} pending {pending}");
            match ctx.exit_reason {
                Some(ExitReason::Undefined {
                    addr: 0x1000,
                    opcode: 0,
                }) => assert!(raises, "{context}"),
                None => assert!(!raises, "{context}"),
                ref other => panic!("{context}: {other:?}"),
            }
            let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(x86.x87, before, "{context}");
        }
    }
}

#[test]
fn x87_payload_operations_request_replay_before_payload_or_environment_commit() {
    let forms = [[0xD9, 0xE0], [0xD9, 0xE1]]
        .into_iter()
        .chain(
            [0xD0u8, 0xD8]
                .into_iter()
                .flat_map(|base| (0..8).map(move |st| [0xDD, base + st])),
        )
        .chain((0..8).map(|st| [0xDF, 0xD0 + st]));
    for bytes in forms {
        for (cr0, pending) in [(4, false), (8, false), (0x2C, true), (0x20, true)] {
            let mut ctx = SmirContext::new_x86_64();
            seed(&mut ctx);
            let ArchRegState::X86_64(x86) = &mut ctx.arch_regs else {
                unreachable!()
            };
            x86.cr0 = cr0;
            x86.x87.status_word &= !0x8080;
            if pending {
                x86.x87.status_word |= 0x8080;
            }
            let before = x86.x87.clone();
            let result = execute_lifted_x86(&bytes, &mut ctx, &mut FlatMemory::new(1));
            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Undefined { addr: 0x1000, .. })
                ),
                "{bytes:02X?}, CR0={cr0:#x}: {result:?}"
            );
            let ArchRegState::X86_64(x86) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(x86.x87, before, "{bytes:02X?}, CR0={cr0:#x}");
        }
    }
}
