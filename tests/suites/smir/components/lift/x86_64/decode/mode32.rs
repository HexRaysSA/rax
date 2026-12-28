//! Unit tests: 64-bit direct-vs-lifter parity (`SYSRET`, `66h` near
//! control flow, centralized `LOCK` legality, EVEX `B4`/`X4` register rejection)
//! and 32-bit compatibility/flat-protected mode (`X86LiftMode::Mode32`).

use super::*;
use crate::smir::interpret::{BlockResult, SmirInterpreter};
use crate::smir::ir::context::{ArchRegState, ExitReason, SmirContext};
use crate::smir::ir::memory::FlatMemory;
use crate::smir::ir::types::BlockId;
use crate::smir::ir::{SmirBlock, Terminator};

fn lift_mode32(pc: u64, bytes: &[u8]) -> Result<LiftResult, LiftError> {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(X86LiftMode::Mode32);
    let mut ctx = LiftContext::new(SourceArch::X86_64);
    lifter.lift_insn(pc, bytes, &mut ctx)
}

#[test]
fn sysret_lifts_to_typed_trap_and_interprets_to_sysret_exit() {
    // 32-bit compatibility SYSRET (0F 07)
    let r32 = lift_single(&[0x0F, 0x07]).unwrap();
    assert_eq!(r32.bytes_consumed, 2);
    assert!(r32.ops.is_empty());
    assert!(matches!(
        r32.control_flow,
        ControlFlow::Trap {
            kind: TrapKind::X86Sysret {
                width: OpWidth::W32,
                fault_pc: 0x1000,
                requires_apx: false,
            }
        }
    ));

    // 64-bit SYSRETQ (48 0F 07)
    let r64 = lift_single(&[0x48, 0x0F, 0x07]).unwrap();
    assert_eq!(r64.bytes_consumed, 3);
    assert!(matches!(
        r64.control_flow,
        ControlFlow::Trap {
            kind: TrapKind::X86Sysret {
                width: OpWidth::W64,
                fault_pc: 0x1000,
                requires_apx: false,
            }
        }
    ));

    // REX2.M=1, W=1 SYSRET retains dynamic APX requirement.
    let rex2 = lift_single(&[0xD5, 0x88, 0x07]).unwrap();
    assert_eq!(rex2.bytes_consumed, 3);
    assert!(matches!(
        rex2.control_flow,
        ControlFlow::Trap {
            kind: TrapKind::X86Sysret {
                width: OpWidth::W64,
                fault_pc: 0x1000,
                requires_apx: true,
            }
        }
    ));

    // LOCK SYSRET is illegal (#UD / InvalidEncoding).
    assert!(matches!(
        lift_single(&[0xF0, 0x0F, 0x07]),
        Err(LiftError::InvalidEncoding { .. })
    ));

    // Standalone SMIR interpreter must report ExitReason::X86Sysret (not Return),
    // and Undefined if REX2 APX is disabled.
    let mut mem = FlatMemory::new(0x1000);
    let interp = SmirInterpreter::new();
    let block_ok = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![],
        terminator: Terminator::Trap {
            kind: TrapKind::X86Sysret {
                width: OpWidth::W64,
                fault_pc: 0x1000,
                requires_apx: false,
            },
        },
        extent: None,
        exec_count: 0,
    };
    let mut ctx = SmirContext::new_x86_64();
    assert!(matches!(
        interp.execute_block(&mut ctx, &mut mem, &block_ok),
        BlockResult::Exit(ExitReason::X86Sysret {
            width: OpWidth::W64,
            fault_pc: 0x1000,
        })
    ));

    let block_apx = SmirBlock {
        id: BlockId(0),
        guest_pc: 0x1000,
        phis: vec![],
        ops: vec![],
        terminator: Terminator::Trap {
            kind: TrapKind::X86Sysret {
                width: OpWidth::W64,
                fault_pc: 0x1000,
                requires_apx: true,
            },
        },
        extent: None,
        exec_count: 0,
    };
    if let ArchRegState::X86_64(ref mut x86) = ctx.arch_regs {
        x86.apx_enabled = false;
    }
    assert!(matches!(
        interp.execute_block(&mut ctx, &mut mem, &block_apx),
        BlockResult::Exit(ExitReason::Undefined {
            addr: 0x1000,
            opcode: 0,
        })
    ));

    // In Mode32, SYSRET is architecturally #UD.
    let m32 = lift_mode32(0x1000, &[0x0F, 0x07]).unwrap();
    assert!(matches!(
        m32.control_flow,
        ControlFlow::Trap {
            kind: TrapKind::InvalidOpcode,
        }
    ));
}

/// 64-bit mode forces the operand size of near branches to 64 bits (Intel SDM
/// Vol. 1, 6.4.7).
#[test]
fn operand_size_override_has_no_effect_on_64bit_near_control_flow() {
    for bytes in [
        &[0xE9, 0x10, 0x00, 0x00, 0x00][..],   // JMP rel32
        &[0xEB, 0x05],                         // JMP rel8
        &[0x75, 0x08],                         // JNZ rel8
        &[0x0F, 0x85, 0x20, 0x00, 0x00, 0x00], // JNZ rel32
        &[0xE2, 0x08],                         // LOOP rel8
        &[0xE8, 0x10, 0x00, 0x00, 0x00],       // CALL rel32
        &[0xC3],                               // RET
        &[0xC2, 0x04, 0x00],                   // RET imm16
        &[0xFF, 0xD0],                         // CALL rax
        &[0xFF, 0xE0],                         // JMP rax
    ] {
        let mut prefixed = vec![0x66];
        prefixed.extend_from_slice(bytes);
        assert_prefix_is_ignored(&prefixed, bytes);
    }
}

#[test]
fn operand_size_override_on_near_control_flow_uses_16bit_disp_stack_and_ip_mask() {
    let high_pc = 0x0001_0000u64;
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(X86LiftMode::Mode32);
    let mut ctx = LiftContext::new(SourceArch::X86_64);

    // 66 E9 10 00 -> JMP rel16 (4 bytes, target masked to 16 bits)
    let jmp16 = lifter
        .lift_insn(high_pc, &[0x66, 0xE9, 0x10, 0x00, 0x90, 0x90], &mut ctx)
        .unwrap();
    assert_eq!(jmp16.bytes_consumed, 4);
    assert!(matches!(
        jmp16.control_flow,
        ControlFlow::Branch { target: 0x0014 }
    ));

    // 66 EB 05 -> JMP rel8 with 66h (3 bytes, wraps target to 16 bits)
    let jmp8 = lifter
        .lift_insn(high_pc, &[0x66, 0xEB, 0x05], &mut ctx)
        .unwrap();
    assert_eq!(jmp8.bytes_consumed, 3);
    assert!(matches!(
        jmp8.control_flow,
        ControlFlow::Branch { target: 0x0008 }
    ));

    // 66 75 08 -> JNZ rel8 with 66h (3 bytes, masks only the target to 16 bits)
    let jcc8 = lifter
        .lift_insn(high_pc, &[0x66, 0x75, 0x08], &mut ctx)
        .unwrap();
    assert_eq!(jcc8.bytes_consumed, 3);
    assert!(matches!(
        jcc8.control_flow,
        ControlFlow::CondBranch {
            target: 0x000B,
            fallthrough: 0x0001_0003,
            ..
        }
    ));

    // 66 0F 85 20 00 -> JNZ rel16 (5 bytes, target masked to 16 bits)
    let jcc16 = lifter
        .lift_insn(
            high_pc,
            &[0x66, 0x0F, 0x85, 0x20, 0x00, 0x90, 0x90],
            &mut ctx,
        )
        .unwrap();
    assert_eq!(jcc16.bytes_consumed, 5);
    assert!(matches!(
        jcc16.control_flow,
        ControlFlow::CondBranch {
            target: 0x0025,
            fallthrough: 0x0001_0005,
            ..
        }
    ));

    // 66 E8 10 00 -> CALL rel16 (4 bytes, fault-precise 2-byte push + 16-bit IP wrap)
    let call16 = lifter
        .lift_insn(high_pc, &[0x66, 0xE8, 0x10, 0x00, 0x90, 0x90], &mut ctx)
        .unwrap();
    assert_eq!(call16.bytes_consumed, 4);
    assert!(matches!(
        call16.control_flow,
        ControlFlow::Branch { target: 0x0014 }
    ));
    assert!(call16.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Store {
            width: MemWidth::B2,
            ..
        }
    )));

    // 66 C3 -> RET16 pops 2 bytes and adds 2 to RSP
    let ret16 = lifter.lift_insn(high_pc, &[0x66, 0xC3], &mut ctx).unwrap();
    assert_eq!(ret16.bytes_consumed, 2);
    assert!(matches!(ret16.control_flow, ControlFlow::ReturnTo(_)));
    assert!(matches!(
        ret16.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::Load {
                    width: MemWidth::B2,
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::Add {
                    src2: SrcOperand::Imm(2),
                    ..
                },
                ..
            }
        ]
    ));

    // 66 C2 04 00 -> RET16 imm16 pops 2 bytes and adds 6 to RSP
    let ret16_imm = lifter
        .lift_insn(high_pc, &[0x66, 0xC2, 0x04, 0x00], &mut ctx)
        .unwrap();
    assert_eq!(ret16_imm.bytes_consumed, 4);
    assert!(matches!(
        ret16_imm.ops[1].kind,
        OpKind::Add {
            src2: SrcOperand::Imm(6),
            ..
        }
    ));

    // 66 FF D0 -> CALL ax (2-byte push + ZeroExtend W16->W64 indirect target)
    let call_ax = lifter
        .lift_insn(high_pc, &[0x66, 0xFF, 0xD0], &mut ctx)
        .unwrap();
    assert_eq!(call_ax.bytes_consumed, 3);
    assert!(matches!(
        call_ax.control_flow,
        ControlFlow::IndirectBranch { .. }
    ));
    assert!(call_ax.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::Store {
            width: MemWidth::B2,
            ..
        }
    )));

    // 66 FF E0 -> JMP ax (ZeroExtend W16->W64)
    let jmp_ax = lifter
        .lift_insn(high_pc, &[0x66, 0xFF, 0xE0], &mut ctx)
        .unwrap();
    assert_eq!(jmp_ax.bytes_consumed, 3);
    assert!(matches!(
        jmp_ax.control_flow,
        ControlFlow::IndirectBranch { .. }
    ));
    assert!(matches!(
        jmp_ax.ops.first().map(|o| &o.kind),
        Some(OpKind::ZeroExtend {
            from_width: OpWidth::W16,
            to_width: OpWidth::W64,
            ..
        })
    ));
}

#[test]
fn centralized_lock_validation_rejects_illegal_scalar_forms_and_preserves_legal_ones() {
    let illegal_lock: &[&[u8]] = &[
        &[0xF0, 0x89, 0x00],                         // LOCK MOV [rax], eax
        &[0xF0, 0x8D, 0x00],                         // LOCK LEA eax, [rax]
        &[0xF0, 0x50],                               // LOCK PUSH rax
        &[0xF0, 0x58],                               // LOCK POP rax
        &[0xF0, 0xE8, 0x00, 0x00, 0x00, 0x00],       // LOCK CALL rel32
        &[0xF0, 0xEB, 0x00],                         // LOCK JMP rel8
        &[0xF0, 0xE9, 0x00, 0x00, 0x00, 0x00],       // LOCK JMP rel32
        &[0xF0, 0x75, 0x00],                         // LOCK JNZ rel8
        &[0xF0, 0x0F, 0x85, 0x00, 0x00, 0x00, 0x00], // LOCK JNZ rel32
        &[0xF0, 0xC3],                               // LOCK RET
        &[0xF0, 0xC2, 0x08, 0x00],                   // LOCK RET imm16
        &[0xF0, 0x0F, 0xAF, 0x00],                   // LOCK IMUL eax, [rax]
        &[0xF0, 0x0F, 0x44, 0x00],                   // LOCK CMOVE eax, [rax]
        &[0xF0, 0x0F, 0x94, 0x00],                   // LOCK SETE [rax]
        &[0xF0, 0x0F, 0xB6, 0x00],                   // LOCK MOVZX eax, byte [rax]
        &[0xF0, 0x0F, 0xC8],                         // LOCK BSWAP eax
        &[0xF0, 0xF4],                               // LOCK HLT
        &[0xF0, 0x85, 0x00],                         // LOCK TEST [rax], eax
        &[0xF0, 0x98],                               // LOCK CWDE
        &[0xF0, 0x99],                               // LOCK CDQ
        &[0xF0, 0x90],                               // LOCK NOP
    ];
    for bytes in illegal_lock {
        let res = lift_single(bytes);
        assert!(
            matches!(
                res,
                Err(LiftError::InvalidEncoding { .. })
                    | Ok(LiftResult {
                        control_flow: ControlFlow::Trap {
                            kind: TrapKind::InvalidOpcode
                        },
                        ..
                    })
            ),
            "expected illegal LOCK rejection for {bytes:02X?}, got {res:?}"
        );
    }

    let legal_lock: &[&[u8]] = &[
        &[0xF0, 0x01, 0x00],                         // LOCK ADD [rax], eax
        &[0xF0, 0x81, 0x00, 0x01, 0x00, 0x00, 0x00], // LOCK ADD dword [rax], 1
        &[0xF0, 0xF7, 0x10],                         // LOCK NOT dword [rax]
        &[0xF0, 0xFF, 0x00],                         // LOCK INC dword [rax]
        &[0xF0, 0x0F, 0xB1, 0x08],                   // LOCK CMPXCHG [rax], ecx
        &[0xF0, 0x0F, 0xC1, 0x08],                   // LOCK XADD [rax], ecx
        &[0xF0, 0x0F, 0xAB, 0x08],                   // LOCK BTS [rax], ecx
        &[0xF0, 0x0F, 0xBA, 0x28, 0x03],             // LOCK BTS [rax], 3
        &[0xF0, 0x0F, 0xC7, 0x08],                   // LOCK CMPXCHG8B [rax]
    ];
    for bytes in legal_lock {
        assert!(
            lift_single(bytes).is_ok(),
            "legal LOCK encoding {bytes:02X?} failed to lift"
        );
    }
}

#[test]
fn evex_register_operand_rejects_reserved_b4_and_u_bits() {
    // VADDPS zmm0, zmm1, zmm2 with P0[3]=B4=1 (0xF9) and mod=3 (0xC2)
    assert!(matches!(
        lift_single(&[0x62, 0xF9, 0x74, 0x48, 0x58, 0xC2]),
        Err(LiftError::InvalidEncoding { .. })
    ));
    // VADDPS zmm0, zmm1, zmm2 with P1[2]=U=0 (0x70) and mod=3 (0xC2)
    assert!(matches!(
        lift_single(&[0x62, 0xF1, 0x70, 0x48, 0x58, 0xC2]),
        Err(LiftError::InvalidEncoding { .. })
    ));
    // Canonical VADDPS zmm0, zmm1, zmm2 still lifts cleanly.
    assert!(lift_single(&[0x62, 0xF1, 0x74, 0x48, 0x58, 0xC2]).is_ok());
}

#[test]
fn mode32_lifts_inc_dec_group1_82_disp32_stack_lea_and_frontiers() {
    // 0x40..=0x47 -> INC r32 (1 byte, NOT REX prefix)
    let inc_eax = lift_mode32(0x1000, &[0x40]).unwrap();
    assert_eq!(inc_eax.bytes_consumed, 1);
    assert!(matches!(
        inc_eax.ops.as_slice(),
        [SmirOp {
            kind: OpKind::Inc {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                src: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                width: OpWidth::W32,
                flags: FlagUpdate::All,
            },
            ..
        }]
    ));

    // 66 49 -> DEC cx (2 bytes, W16)
    let dec_cx = lift_mode32(0x1000, &[0x66, 0x49]).unwrap();
    assert_eq!(dec_cx.bytes_consumed, 2);
    assert!(matches!(
        dec_cx.ops.as_slice(),
        [SmirOp {
            kind: OpKind::Dec {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Rcx)),
                width: OpWidth::W16,
                ..
            },
            ..
        }]
    ));

    // 0x82 C0 05 -> ADD al, 5 (Mode32 Group-1 alias)
    let add_al = lift_mode32(0x1000, &[0x82, 0xC0, 0x05]).unwrap();
    assert_eq!(add_al.bytes_consumed, 3);
    assert!(matches!(
        add_al.ops.as_slice(),
        [SmirOp {
            kind: OpKind::Add {
                width: OpWidth::W8,
                src2: SrcOperand::Imm(5),
                ..
            },
            ..
        }]
    ));

    // ModR/M mod=0, rm=5 -> absolute [disp32], NOT RIP-relative
    let mov_disp32 = lift_mode32(0x1000, &[0x8B, 0x05, 0x78, 0x56, 0x34, 0x12]).unwrap();
    assert_eq!(mov_disp32.bytes_consumed, 6);
    assert!(matches!(
        mov_disp32.ops.as_slice(),
        [SmirOp {
            kind: OpKind::Load {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                addr: Address::X86Addr32(inner),
                width: MemWidth::B4,
                ..
            },
            ..
        }] if matches!(inner.as_ref(), Address::Absolute(0x1234_5678))
    ));

    // PUSH eax (50) & POP ebx (5B) use 4-byte slot, W32 ESP, and X86Addr32(Direct(Rsp))
    let push_eax = lift_mode32(0x1000, &[0x50]).unwrap();
    assert!(matches!(
        push_eax.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::Sub {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Rsp)),
                    src2: SrcOperand::Imm(4),
                    width: OpWidth::W32,
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::Store {
                    width: MemWidth::B4,
                    addr: Address::X86Addr32(_),
                    ..
                },
                ..
            }
        ]
    ));
    let pop_ebx = lift_mode32(0x1000, &[0x5B]).unwrap();
    assert!(matches!(
        pop_ebx.ops.as_slice(),
        [
            SmirOp {
                kind: OpKind::Load {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Rbx)),
                    width: MemWidth::B4,
                    addr: Address::X86Addr32(_),
                    ..
                },
                ..
            },
            SmirOp {
                kind: OpKind::Add {
                    dst: VReg::Arch(ArchReg::X86(X86Reg::Rsp)),
                    src2: SrcOperand::Imm(4),
                    width: OpWidth::W32,
                    ..
                },
                ..
            }
        ]
    ));

    // LEA eax, [ebp - 4] -> direct state-backed X86Lea W32 (zero virtuals!)
    let lea_ebp = lift_mode32(0x1000, &[0x8D, 0x45, 0xFC]).unwrap();
    assert_eq!(lea_ebp.bytes_consumed, 3);
    assert!(matches!(
        lea_ebp.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86Lea {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                addr: Address::BaseOffset {
                    base: VReg::Arch(ArchReg::X86(X86Reg::Rbp)),
                    offset: -4,
                    ..
                },
                width: OpWidth::W32,
            },
            ..
        }]
    ));

    // LEA eax, [0xF0001234] -> Mov eax, Imm(0xF0001234) W32
    let lea_abs = lift_mode32(0x1000, &[0x8D, 0x05, 0x34, 0x12, 0x00, 0xF0]).unwrap();
    assert!(matches!(
        lea_abs.ops.as_slice(),
        [SmirOp {
            kind: OpKind::Mov {
                dst: VReg::Arch(ArchReg::X86(X86Reg::Rax)),
                src: SrcOperand::Imm(0xF000_1234),
                width: OpWidth::W32,
            },
            ..
        }]
    ));

    // Legacy 32-bit opcodes and 67h 16-bit addressing now lift cleanly in Mode32
    // (never silently decoding as 64-bit MOVSXD/REX2/InvalidOpcode).
    for (bytes, expected_len) in [
        (&[0x67, 0x8B, 0x00][..], 3usize), // MOV eax, [bx+si] (16-bit addressing)
        (&[0x67, 0x8B, 0x06, 0x34, 0x12][..], 5), // MOV eax, [0x1234] (disp16)
        (&[0x67, 0x8D, 0x47, 0xFE][..], 4), // LEA eax, [bx-2]
        (&[0x63, 0xC0][..], 2),            // ARPL ax, ax (not MOVSXD)
        (&[0x60][..], 1),                  // PUSHAD
        (&[0x61][..], 1),                  // POPAD
        (&[0xC8, 0x10, 0x00, 0x00][..], 4), // ENTER 16, 0
        (&[0xC9][..], 1),                  // LEAVE (W32)
        (&[0x9C][..], 1),                  // PUSHFD
        (&[0x9D][..], 1),                  // POPFD
        (&[0x06][..], 1),                  // PUSH ES
        (&[0x07][..], 1),                  // POP ES
        (&[0x0E][..], 1),                  // PUSH CS
        (&[0x16][..], 1),                  // PUSH SS
        (&[0x17][..], 1),                  // POP SS
        (&[0x1E][..], 1),                  // PUSH DS
        (&[0x1F][..], 1),                  // POP DS
        (&[0x27][..], 1),                  // DAA
        (&[0x2F][..], 1),                  // DAS
        (&[0x37][..], 1),                  // AAA
        (&[0x3F][..], 1),                  // AAS
        (&[0xD4, 0x0A][..], 2),            // AAM 10
        (&[0xD5, 0x0A][..], 2),            // AAD 10 (not REX2)
        (&[0x62, 0x00][..], 2),            // BOUND eax, [eax] (mod != 3)
        (&[0xC4, 0x00][..], 2),            // LES eax, [eax] (mod != 3)
        (&[0xC5, 0x00][..], 2),            // LDS eax, [eax] (mod != 3)
        (&[0xCE][..], 1),                  // INTO
    ] {
        let lifted = lift_mode32(0x1000, bytes)
            .unwrap_or_else(|e| panic!("expected Mode32 lift success for {bytes:02X?}: {e:?}"));
        assert_eq!(
            lifted.bytes_consumed, expected_len,
            "byte length mismatch for {bytes:02X?}"
        );
        assert!(
            !lifted.ops.is_empty(),
            "expected non-empty SMIR ops for {bytes:02X?}"
        );
    }

    // PUSH FS / POP FS in Mode32 must use 4-byte stack width (2-byte with 66h), not 8-byte.
    let push_fs = lift_mode32(0x1000, &[0x0F, 0xA0]).unwrap();
    assert!(matches!(
        push_fs.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86SystemSelectorStore(crate::smir::ir::ops::X86SystemSelectorStoreOp {
                target: crate::smir::ir::ops::X86SystemSelectorTarget::Stack {
                    width: MemWidth::B4,
                    ..
                },
                ..
            }),
            ..
        }]
    ));
    let push_fs16 = lift_mode32(0x1000, &[0x66, 0x0F, 0xA0]).unwrap();
    assert!(matches!(
        push_fs16.ops.as_slice(),
        [SmirOp {
            kind: OpKind::X86SystemSelectorStore(crate::smir::ir::ops::X86SystemSelectorStoreOp {
                target: crate::smir::ir::ops::X86SystemSelectorTarget::Stack {
                    width: MemWidth::B2,
                    ..
                },
                ..
            }),
            ..
        }]
    ));

    // Mode32 XOP: p0 with R=0 or X=0 or vvvv>=8 traps as InvalidOpcode, and W is ignored.
    let xop_bad_r = lift_mode32(0x1000, &[0x8F, 0x69, 0x78, 0x01, 0xC8]).unwrap(); // R=0 (p0 bit 7 = 0)
    assert!(matches!(
        xop_bad_r.control_flow,
        ControlFlow::Trap {
            kind: TrapKind::InvalidOpcode
        }
    ));
    let xop_tbm_w1 = lift_mode32(0x1000, &[0x8F, 0xE9, 0xF8, 0x01, 0xC8]).unwrap(); // W=1 ignored -> W32
    assert!(xop_tbm_w1.ops.iter().any(|op| matches!(
        op.kind,
        OpKind::X86Tbm {
            width: OpWidth::W32,
            ..
        }
    )));

    // Direct far transfer immediate (`9A`/`EA`) remains an explicit serializing frontier.
    for bytes in [
        &[0x9A, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00][..],
        &[0xEA, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00][..],
    ] {
        assert!(matches!(
            lift_mode32(0x1000, bytes),
            Err(LiftError::Unsupported { .. })
        ));
    }

    // AAM 0 traps as DivideByZero.
    let aam0 = lift_mode32(0x1000, &[0xD4, 0x00]).unwrap();
    assert!(matches!(
        aam0.control_flow,
        ControlFlow::Trap {
            kind: TrapKind::DivideByZero
        }
    ));

    // 64-bit-only system ops and unassigned 0xD6 trap as InvalidOpcode in Mode32.
    for bytes in [
        &[0x0F, 0x01, 0xF8][..],       // SWAPGS
        &[0xF3, 0x0F, 0xAE, 0xC0][..], // RDFSBASE
        &[0xD6][..],                   // unassigned in direct decoder
    ] {
        let res = lift_mode32(0x1000, bytes).unwrap();
        assert!(
            matches!(
                res.control_flow,
                ControlFlow::Trap {
                    kind: TrapKind::InvalidOpcode
                }
            ),
            "expected InvalidOpcode in Mode32 for {bytes:02X?}"
        );
    }

    // Valid 32-bit VEX (C5 F8 58 C1 = VADDPS xmm0, xmm0, xmm1) lifts cleanly.
    let vex32 = lift_mode32(0x1000, &[0xC5, 0xF8, 0x58, 0xC1]).unwrap();
    assert_eq!(vex32.bytes_consumed, 4);
    assert!(!vex32.ops.is_empty());
}

fn mode32_test_segment(selector: u16, code: bool) -> crate::vm::vcpu::Segment {
    crate::vm::vcpu::Segment {
        base: 0,
        limit: 0xFFFF_FFFF,
        selector,
        type_: if code { 0xB } else { 0x3 },
        present: true,
        dpl: 0,
        db: true,
        s: true,
        l: false,
        g: true,
        avl: false,
        unusable: false,
    }
}

/// Execute one Mode32 instruction on direct `X86_64Vcpu` (no JIT) and on lifted
/// `SmirInterpreter` (from the exact same memory image & initial GPR/RFLAGS),
/// returning `(direct_gprs, direct_rflags, direct_rip, smir_gprs, smir_rflags, smir_result)`.
fn run_mode32_direct_vs_smir(
    code: &[u8],
    init_mem: &[(u64, &[u8])],
    init_gprs: [u64; 8],
    init_rflags: u64,
) -> (
    [u64; 8],
    u64,
    u64,
    [u64; 8],
    u64,
    BlockResult,
    FlatMemory,
    std::sync::Arc<vm_memory::GuestMemoryMmap>,
) {
    use crate::isa::x86_64::X86_64Vcpu;
    use crate::smir::ir::flags::MaterializedFlags;
    use crate::vm::vcpu::{Registers, SystemRegisters, VCpu};
    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap, GuestRegionMmap, MmapRegion};

    const ENTRY: u64 = 0x1000;
    const MEM_SIZE: usize = 0x20000;

    let region = MmapRegion::new(MEM_SIZE).unwrap();
    let guest_region = GuestRegionMmap::new(region, GuestAddress(0)).unwrap();
    let direct_mem =
        std::sync::Arc::new(GuestMemoryMmap::from_regions(vec![guest_region]).unwrap());
    let mut smir_mem = FlatMemory::new(MEM_SIZE);

    direct_mem.write_slice(code, GuestAddress(ENTRY)).unwrap();
    smir_mem.load(ENTRY as usize, code);
    for &(addr, data) in init_mem {
        direct_mem.write_slice(data, GuestAddress(addr)).unwrap();
        smir_mem.load(addr as usize, data);
    }

    let mut regs = Registers::default();
    regs.rip = ENTRY;
    regs.rax = init_gprs[0];
    regs.rcx = init_gprs[1];
    regs.rdx = init_gprs[2];
    regs.rbx = init_gprs[3];
    regs.rsp = init_gprs[4];
    regs.rbp = init_gprs[5];
    regs.rsi = init_gprs[6];
    regs.rdi = init_gprs[7];
    regs.rflags = init_rflags | 0x2;

    let mut sregs = SystemRegisters::default();
    sregs.cr0 = 0x21; // PE | NE
    sregs.cr4 = 0x620;
    sregs.efer = 0x500; // LME | LMA (compatibility mode)
    sregs.cs = mode32_test_segment(0x23, true);
    sregs.ds = mode32_test_segment(0x2B, false);
    sregs.es = mode32_test_segment(0x2B, false);
    sregs.ss = mode32_test_segment(0x2B, false);
    sregs.fs = mode32_test_segment(0x2B, false);
    sregs.gs = mode32_test_segment(0x2B, false);

    let mut vcpu = X86_64Vcpu::new(0, direct_mem.clone());
    vcpu.set_regs(&regs).unwrap();
    vcpu.set_sregs(&sregs).unwrap();
    let _direct_step_res = vcpu.step();
    let out_regs = vcpu.get_regs().unwrap();
    let direct_gprs = [
        out_regs.rax,
        out_regs.rcx,
        out_regs.rdx,
        out_regs.rbx,
        out_regs.rsp,
        out_regs.rbp,
        out_regs.rsi,
        out_regs.rdi,
    ];

    let lifted = lift_mode32(ENTRY, code).unwrap();
    let mut smir_ctx = SmirContext::new_x86_64();
    smir_ctx.pc = ENTRY;
    if let ArchRegState::X86_64(ref mut x86) = smir_ctx.arch_regs {
        x86.cs_l = false;
        x86.cr0 = 0x21;
        x86.efer = 0x500;
        for i in 0..8 {
            x86.gpr[i] = init_gprs[i];
        }
    }
    smir_ctx.flags.materialized = MaterializedFlags::from_rflags(init_rflags | 0x2);
    smir_ctx.flags.lazy = None;

    let mut block = SmirBlock::new(BlockId(0), ENTRY);
    block.ops = lifted.ops;
    let terminator = match lifted.control_flow {
        ControlFlow::Fallthrough | ControlFlow::NextInsn => Terminator::Return { values: vec![] },
        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => Terminator::Branch {
            target: BlockId(target as u32),
        },
        ControlFlow::CondBranchReg {
            cond,
            taken,
            not_taken,
        } => Terminator::CondBranch {
            cond,
            true_target: BlockId(taken as u32),
            false_target: BlockId(not_taken as u32),
        },
        ControlFlow::Trap { kind } => Terminator::Trap { kind },
        ControlFlow::CondTrap {
            cond,
            kind,
            fallthrough,
        } => {
            // Execute block + synthetic trap block via two-step loop.
            block.terminator = Terminator::CondBranch {
                cond,
                true_target: BlockId(1),
                false_target: BlockId(2),
            };
            let interp = SmirInterpreter::new();
            let step1 = interp.execute_block(&mut smir_ctx, &mut smir_mem, &block);
            let final_res = match step1 {
                BlockResult::Continue(1) => {
                    let mut trap_blk = SmirBlock::new(BlockId(1), ENTRY);
                    trap_blk.terminator = Terminator::Trap { kind };
                    interp.execute_block(&mut smir_ctx, &mut smir_mem, &trap_blk)
                }
                BlockResult::Continue(2) => {
                    smir_ctx.pc = fallthrough;
                    BlockResult::Exit(ExitReason::Return { to: fallthrough })
                }
                other => other,
            };
            let ArchRegState::X86_64(ref x86) = smir_ctx.arch_regs else {
                unreachable!()
            };
            let mut smir_gprs = [0u64; 8];
            smir_gprs.copy_from_slice(&x86.gpr[..8]);
            smir_ctx.flags.materialize_all();
            return (
                direct_gprs,
                out_regs.rflags,
                out_regs.rip,
                smir_gprs,
                smir_ctx.flags.materialized.to_rflags(),
                final_res,
                smir_mem,
                direct_mem,
            );
        }
        other => panic!("unexpected Mode32 control flow in helper: {other:?}"),
    };
    block.terminator = terminator;
    let res = SmirInterpreter::new().execute_block(&mut smir_ctx, &mut smir_mem, &block);
    let ArchRegState::X86_64(ref x86) = smir_ctx.arch_regs else {
        unreachable!()
    };
    let mut smir_gprs = [0u64; 8];
    smir_gprs.copy_from_slice(&x86.gpr[..8]);
    smir_ctx.flags.materialize_all();
    (
        direct_gprs,
        out_regs.rflags,
        out_regs.rip,
        smir_gprs,
        smir_ctx.flags.materialized.to_rflags(),
        res,
        smir_mem,
        direct_mem,
    )
}

#[test]
fn mode32_addr16_modrm_lea_moffs_xlat_matches_direct_vcpu() {
    // 67h MOV eax, [bx+si] with wraparound: BX=0xFFFF, SI=0x0003 -> EA = 0x0002!
    let mem_data = [
        (0x0002u64, &0x1122_3344u32.to_le_bytes()[..]),
        (0x3456u64, &0x5566_7788u32.to_le_bytes()[..]),
        (0x4100u64, &0xAABB_CCDDu32.to_le_bytes()[..]),
        (0x0010u64, &[0x7Eu8][..]),
    ];
    let mut init_gprs = [0u64; 8];
    init_gprs[3] = 0xDEAD_FFFF; // EBX (BX = 0xFFFF)
    init_gprs[5] = 0xBEEF_40F0; // EBP (BP = 0x40F0)
    init_gprs[6] = 0xCAFE_0003; // ESI (SI = 0x0003)
    init_gprs[7] = 0x1234_000C; // EDI (DI = 0x000C)

    // 67 8B 00 -> MOV eax, [bx+si] => [0x0002] = 0x11223344
    let (dg, df, _, sg, sf, res, _, _) =
        run_mode32_direct_vs_smir(&[0x67, 0x8B, 0x00], &mem_data, init_gprs, 0x202);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0x1122_3344);
    assert_eq!(sg, dg);
    assert_eq!(sf & 0xCD5, df & 0xCD5);

    // 67 8B 06 56 34 -> MOV eax, [0x3456] (16-bit disp16)
    let (dg, _, _, sg, _, res, _, _) =
        run_mode32_direct_vs_smir(&[0x67, 0x8B, 0x06, 0x56, 0x34], &mem_data, init_gprs, 0x2);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0x5566_7788);
    assert_eq!(sg, dg);

    // 67 8B 43 04 -> MOV eax, [bp+di+4] => [0x40F0 + 0x000C + 4 = 0x4100] = 0xAABBCCDD
    let (dg, _, _, sg, _, res, _, _) =
        run_mode32_direct_vs_smir(&[0x67, 0x8B, 0x43, 0x04], &mem_data, init_gprs, 0x2);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0xAABB_CCDD);
    assert_eq!(sg, dg);

    // 67 8D 40 05 -> LEA eax, [bx+si+5] => (0xFFFF + 3 + 5) & 0xFFFF = 7 (zero-ext to EAX)
    let mut lea_gprs = init_gprs;
    lea_gprs[0] = 0x9988_7766;
    let (dg, df, _, sg, sf, res, _, _) =
        run_mode32_direct_vs_smir(&[0x67, 0x8D, 0x40, 0x05], &[], lea_gprs, 0x8C5);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 7);
    assert_eq!(sg, dg);
    assert_eq!(sf & 0xCD5, df & 0xCD5);

    // 66 67 8D 43 04 -> LEA ax, [bp+di+4] => AX = 0x4100, upper 16 bits of EAX preserved!
    let (dg, df, _, sg, sf, res, _, _) =
        run_mode32_direct_vs_smir(&[0x66, 0x67, 0x8D, 0x43, 0x04], &[], lea_gprs, 0x8C5);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0x9988_4100);
    assert_eq!(sg, dg);
    assert_eq!(sf & 0xCD5, df & 0xCD5);

    // 67 A1 56 34 -> MOV eax, [moffs16=0x3456]
    let (dg, _, _, sg, _, res, _, _) =
        run_mode32_direct_vs_smir(&[0x67, 0xA1, 0x56, 0x34], &mem_data, init_gprs, 0x2);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0x5566_7788);
    assert_eq!(sg, dg);

    // 67 D7 -> XLAT with BX=0xFFF0, AL=0x20 => (0xFFF0 + 0x20) & 0xFFFF = 0x0010 -> AL=0x7E
    let mut xlat_gprs = [0u64; 8];
    xlat_gprs[0] = 0x1234_5620;
    xlat_gprs[3] = 0xABCD_FFF0;
    let (dg, _, _, sg, _, res, _, _) =
        run_mode32_direct_vs_smir(&[0x67, 0xD7], &mem_data, xlat_gprs, 0x2);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0x1234_567E);
    assert_eq!(sg, dg);
}

#[test]
fn mode32_pusha_popa_and_fault_precision_match_direct_vcpu() {
    use crate::smir::ir::memory::SmirMemory;
    use vm_memory::{Bytes, GuestAddress};

    let init_gprs = [
        0x1111_2222, // EAX
        0x3333_4444, // ECX
        0x5555_6666, // EDX
        0x7777_8888, // EBX
        0x0000_8000, // ESP
        0x9999_AAAA, // EBP
        0xBBBB_CCCC, // ESI
        0xDDDD_EEEE, // EDI
    ];

    // PUSHAD (60)
    let (dg, df, _, sg, sf, res, mut smem, dmem) =
        run_mode32_direct_vs_smir(&[0x60], &[], init_gprs, 0x246);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg, dg);
    assert_eq!(sf & 0xCD5, df & 0xCD5);
    assert_eq!(sg[4], 0x7FE0);
    let mut direct_stack = [0u8; 32];
    dmem.read_slice(&mut direct_stack, GuestAddress(0x7FE0))
        .unwrap();
    let mut smir_stack = [0u8; 32];
    smem.read(0x7FE0, &mut smir_stack).unwrap();
    assert_eq!(smir_stack, direct_stack);
    // 5th pushed slot (at ESP+12 = 0x7FEC) must hold original pre-push ESP (0x8000).
    assert_eq!(
        u32::from_le_bytes(smir_stack[12..16].try_into().unwrap()),
        0x8000
    );

    // POPAD (61) using the pushed stack, with a sentinel in ESP's stack slot that must be skipped!
    let mut pop_stack = direct_stack;
    pop_stack[12..16].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    let mut pop_init = [0xFFFF_FFFFu64; 8];
    pop_init[4] = 0x7FE0;
    let (dg, df, _, sg, sf, res, _, _) =
        run_mode32_direct_vs_smir(&[0x61], &[(0x7FE0, &pop_stack)], pop_init, 0x246);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg, dg);
    assert_eq!(sf & 0xCD5, df & 0xCD5);
    assert_eq!(sg, init_gprs); // All 7 restored + ESP == 0x8000 (0xDEAD_BEEF skipped!)

    // 66 60 (PUSHA 16-bit) & 66 61 (POPA 16-bit preserving upper 16 bits of ALL 7 regs incl. EBP & EAX!)
    let (dg, _, _, sg, _, res, mut smem16, dmem16) =
        run_mode32_direct_vs_smir(&[0x66, 0x60], &[], init_gprs, 0x2);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg, dg);
    assert_eq!(sg[4], 0x7FF0);
    let mut direct_stack16 = [0u8; 16];
    dmem16
        .read_slice(&mut direct_stack16, GuestAddress(0x7FF0))
        .unwrap();
    let mut smir_stack16 = [0u8; 16];
    smem16.read(0x7FF0, &mut smir_stack16).unwrap();
    assert_eq!(smir_stack16, direct_stack16);

    let mut pop16_init = [
        0xAAAA_0000,
        0xBBBB_0000,
        0xCCCC_0000,
        0xDDDD_0000,
        0x0000_7FF0,
        0xEEEE_0000, // EBP upper 16 bits MUST be preserved!
        0x1234_0000,
        0x5678_0000,
    ];
    let (dg, _, _, sg, _, res, _, _) =
        run_mode32_direct_vs_smir(&[0x66, 0x61], &[(0x7FF0, &direct_stack16)], pop16_init, 0x2);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg, dg);
    assert_eq!(sg[0], 0xAAAA_2222);
    assert_eq!(sg[5], 0xEEEE_AAAA);
    assert_eq!(sg[4], 0x8000);

    // Fault-precision: POPAD crossing unmapped memory end leaves EVERY GPR and ESP untouched!
    let lifted = lift_mode32(0x1000, &[0x61]).unwrap();
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(ref mut x86) = ctx.arch_regs {
        x86.cs_l = false;
        x86.gpr[..8].copy_from_slice(&pop16_init);
        x86.gpr[4] = 0x1FF0; // Only 16 bytes mapped in 0x2000-byte FlatMemory -> 5th load faults!
    }
    pop16_init[4] = 0x1FF0;
    let mut tiny_mem = FlatMemory::new(0x2000);
    let mut blk = SmirBlock::new(BlockId(0), 0x1000);
    blk.ops = lifted.ops;
    blk.terminator = Terminator::Return { values: vec![] };
    let fault_res = SmirInterpreter::new().execute_block(&mut ctx, &mut tiny_mem, &blk);
    assert!(matches!(
        fault_res,
        BlockResult::Exit(ExitReason::MemoryFault { .. })
    ));
    let ArchRegState::X86_64(ref x86) = ctx.arch_regs else {
        unreachable!()
    };
    assert_eq!(&x86.gpr[..8], &pop16_init);
}

#[test]
fn mode32_bcd_daa_das_aaa_aas_aam_aad_match_direct_vcpu_exhaustively() {
    // 1. Verify AAM reciprocal multiply-shift magic across ALL 256 * 255 = 65,280 pairs.
    for d in 1u32..=255 {
        let magic = (65535 / d) + 1;
        for al in 0u32..=255 {
            let q = (al * magic) >> 16;
            assert_eq!(q, al / d, "AAM magic mismatch for al={al}, d={d}");
            assert_eq!(al - q * d, al % d);
        }
    }

    // 2. DAA (27) and DAS (2F): sweep representative & corner AL values x all 4 (AF, CF) states.
    const FLAG_MASK: u64 = 0xCD5; // OF|SF|ZF|AF|PF|CF
    for &opcode in &[0x27u8, 0x2Fu8] {
        for &al in &[
            0x00u8, 0x01, 0x02, 0x05, 0x06, 0x09, 0x0A, 0x0F, 0x10, 0x19, 0x1A, 0x59, 0x5A, 0x90,
            0x95, 0x99, 0x9A, 0x9F, 0xA0, 0xA9, 0xAA, 0xF0, 0xF9, 0xFA, 0xFF,
        ] {
            for &af in &[0u64, 0x10] {
                for &cf in &[0u64, 0x01] {
                    let init_flags = 0x802 | af | cf; // OF=1 to verify OF preservation too
                    let mut gprs = [0u64; 8];
                    gprs[0] = 0x1234_5600 | u64::from(al);
                    let (dg, df, _, sg, sf, res, _, _) =
                        run_mode32_direct_vs_smir(&[opcode], &[], gprs, init_flags);
                    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
                    assert_eq!(
                        sg[0], dg[0],
                        "opcode={opcode:#x} al={al:#x} af={af:#x} cf={cf:#x} RAX mismatch"
                    );
                    assert_eq!(
                        sf & FLAG_MASK,
                        df & FLAG_MASK,
                        "opcode={opcode:#x} al={al:#x} af={af:#x} cf={cf:#x} RFLAGS mismatch"
                    );
                }
            }
        }
    }

    // 3. AAA (37) and AAS (3F)
    for &opcode in &[0x37u8, 0x3Fu8] {
        for &ax in &[
            0x0000u16, 0x0005, 0x0009, 0x000A, 0x000F, 0x00FF, 0x0100, 0x010A, 0xFF00, 0xFF9F,
            0xFFFF,
        ] {
            for &af in &[0u64, 0x10] {
                let init_flags = 0x8C6 | af; // OF|SF|ZF|PF set -> verify preserved
                let mut gprs = [0u64; 8];
                gprs[0] = 0xBEEF_0000 | u64::from(ax);
                let (dg, df, _, sg, sf, res, _, _) =
                    run_mode32_direct_vs_smir(&[opcode], &[], gprs, init_flags);
                assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
                assert_eq!(sg[0], dg[0], "opcode={opcode:#x} ax={ax:#x} af={af:#x}");
                assert_eq!(
                    sf & FLAG_MASK,
                    df & FLAG_MASK,
                    "opcode={opcode:#x} ax={ax:#x} af={af:#x} flags"
                );
            }
        }
    }

    // 4. AAM imm8 (D4 ib) and AAD imm8 (D5 ib)
    for &imm in &[1u8, 2, 7, 10, 16, 255] {
        for &al in &[0u8, 1, 9, 10, 99, 128, 255] {
            let mut gprs = [0u64; 8];
            gprs[0] = 0xCAFE_AA00 | u64::from(al);
            let (dg, df, _, sg, sf, res, _, _) =
                run_mode32_direct_vs_smir(&[0xD4, imm], &[], gprs, 0x813);
            assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
            assert_eq!(sg[0], dg[0], "AAM {imm} al={al}");
            assert_eq!(sf & FLAG_MASK, df & FLAG_MASK, "AAM {imm} al={al} flags");
        }
    }
    for &imm in &[0u8, 1, 10, 16, 255] {
        for &ax in &[0x0000u16, 0x0307, 0x0909, 0x1234, 0xFFFF] {
            let mut gprs = [0u64; 8];
            gprs[0] = 0xDEAD_0000 | u64::from(ax);
            let (dg, df, _, sg, sf, res, _, _) =
                run_mode32_direct_vs_smir(&[0xD5, imm], &[], gprs, 0x813);
            assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
            assert_eq!(sg[0], dg[0], "AAD {imm} ax={ax:#x}");
            assert_eq!(sf & FLAG_MASK, df & FLAG_MASK, "AAD {imm} ax={ax:#x} flags");
        }
    }
}

#[test]
fn mode32_arpl_bound_into_match_direct_vcpu_and_cond_trap_blocks() {
    use crate::smir::ir::memory::{MemoryError, SmirMemory};
    use crate::smir::lift::MemoryReader;
    use vm_memory::{Bytes, GuestAddress};

    const FLAG_MASK: u64 = 0xCD5;

    // ARPL ax, cx (63 C8): adjusted = true (dest RPL=1 < src RPL=3 -> dest becomes 0x1237, ZF=1)
    let mut gprs = [0u64; 8];
    gprs[0] = 0xAABB_1235; // dest RPL=1
    gprs[1] = 0xCCDD_0003; // src RPL=3
    let (dg, df, _, sg, sf, res, _, _) = run_mode32_direct_vs_smir(&[0x63, 0xC8], &[], gprs, 0x883);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0xAABB_1237);
    assert_eq!(sg, dg);
    assert_eq!(sf & FLAG_MASK, df & FLAG_MASK);
    assert_ne!(sf & 0x40, 0); // ZF=1

    // ARPL ax, cx (63 C8): adjusted = false (dest RPL=3 >= src RPL=1 -> dest unchanged, ZF=0)
    gprs[0] = 0xAABB_1237;
    gprs[1] = 0xCCDD_0001;
    let (dg, df, _, sg, sf, res, _, _) = run_mode32_direct_vs_smir(&[0x63, 0xC8], &[], gprs, 0x8C3);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sg[0], 0xAABB_1237);
    assert_eq!(sg, dg);
    assert_eq!(sf & FLAG_MASK, df & FLAG_MASK);
    assert_eq!(sf & 0x40, 0); // ZF=0

    // ARPL [edx], cx (63 0A): memory operand adjusted = true
    gprs[2] = 0x4000;
    gprs[1] = 0x0002;
    let (_, df, _, _, sf, res, mut smem, dmem) = run_mode32_direct_vs_smir(
        &[0x63, 0x0A],
        &[(0x4000, &0x0010u16.to_le_bytes())],
        gprs,
        0x202,
    );
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    let mut d_val = [0u8; 2];
    dmem.read_slice(&mut d_val, GuestAddress(0x4000)).unwrap();
    let mut s_val = [0u8; 2];
    smem.read(0x4000, &mut s_val).unwrap();
    assert_eq!(s_val, d_val);
    assert_eq!(u16::from_le_bytes(d_val), 0x0012);
    assert_eq!(sf & FLAG_MASK, df & FLAG_MASK);

    // BOUND eax, [ebx] (62 03): signed bounds [-10, 20]
    let mut bounds32 = [0u8; 8];
    bounds32[0..4].copy_from_slice(&(-10i32).to_le_bytes());
    bounds32[4..8].copy_from_slice(&20i32.to_le_bytes());
    for &(idx, expect_trap) in &[
        (-10i32, false),
        (0, false),
        (20, false),
        (-11, true),
        (21, true),
    ] {
        let mut bg = [0u64; 8];
        bg[0] = (idx as u32) as u64;
        bg[3] = 0x4000;
        let init_flags = 0x8C5; // verify BOUND preserves ALL flags!
        let (_, df, _, _, sf, res, _, _) =
            run_mode32_direct_vs_smir(&[0x62, 0x03], &[(0x4000, &bounds32)], bg, init_flags);
        if expect_trap {
            assert!(
                matches!(
                    res,
                    BlockResult::Exit(ExitReason::Undefined { addr: 0x1000, .. })
                ),
                "expected #BR trap for idx={idx}, got {res:?}"
            );
        } else {
            assert!(
                matches!(res, BlockResult::Exit(ExitReason::Return { .. })),
                "unexpected trap for idx={idx}"
            );
            assert_eq!(sf & FLAG_MASK, df & FLAG_MASK);
            assert_eq!(sf & FLAG_MASK, init_flags & FLAG_MASK);
        }
    }

    // 66 62 03 (16-bit BOUND ax, [ebx]): signed 16-bit bounds [-5, 5], high 16 bits of EAX ignored!
    let mut bounds16 = [0u8; 4];
    bounds16[0..2].copy_from_slice(&(-5i16).to_le_bytes());
    bounds16[2..4].copy_from_slice(&5i16.to_le_bytes());
    let mut bg16 = [0u64; 8];
    bg16[0] = 0xDEAD_FFFB; // AX = -5 (in bounds despite high bits!)
    bg16[3] = 0x4000;
    let (_, _, _, _, sf, res, _, _) =
        run_mode32_direct_vs_smir(&[0x66, 0x62, 0x03], &[(0x4000, &bounds16)], bg16, 0x845);
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sf & FLAG_MASK, 0x845 & FLAG_MASK);
    bg16[0] = 0x0000_0006; // AX = 6 (out of bounds!)
    let (_, _, _, _, _, res, _, _) =
        run_mode32_direct_vs_smir(&[0x66, 0x62, 0x03], &[(0x4000, &bounds16)], bg16, 0x845);
    assert!(matches!(
        res,
        BlockResult::Exit(ExitReason::Undefined { addr: 0x1000, .. })
    ));

    // INTO (CE): OF=0 falls through preserving flags; OF=1 traps Overflow at 0x1000.
    let (_, df, _, _, sf, res, _, _) = run_mode32_direct_vs_smir(&[0xCE], &[], [0; 8], 0x0C5); // OF=0
    assert!(matches!(res, BlockResult::Exit(ExitReason::Return { .. })));
    assert_eq!(sf & FLAG_MASK, df & FLAG_MASK);

    let (_, _, _, _, _, res, _, _) = run_mode32_direct_vs_smir(&[0xCE], &[], [0; 8], 0x802); // OF=1
    assert!(matches!(
        res,
        BlockResult::Exit(ExitReason::Undefined { addr: 0x1000, .. })
    ));

    // Verify `lift_function` splices synthetic Trap blocks for BOUND/INTO cleanly!
    struct SliceMem<'a>(u64, &'a [u8]);
    impl MemoryReader for SliceMem<'_> {
        fn read(&self, addr: GuestAddr, size: usize) -> Result<Vec<u8>, MemoryError> {
            let off = addr
                .checked_sub(self.0)
                .ok_or(MemoryError::OutOfBounds { addr })? as usize;
            if off >= self.1.len() {
                return Err(MemoryError::OutOfBounds { addr });
            }
            let end = (off + size).min(self.1.len());
            Ok(self.1[off..end].to_vec())
        }
    }
    let mut lifter = X86_64Lifter::strict();
    lifter.set_mode(X86LiftMode::Mode32);
    let mut lift_ctx = LiftContext::new(SourceArch::X86_64);
    // 0x1000: INTO (CE); 0x1001: NOP (90); 0x1002: RET (C3)
    let code = [0xCEu8, 0x90, 0xC3];
    let reader = SliceMem(0x1000, &code);
    let func = lifter
        .lift_function(0x1000, &reader, &mut lift_ctx)
        .unwrap();
    assert!(
        func.blocks.iter().any(|b| b.guest_pc == 0x1000
            && matches!(
                b.terminator,
                Terminator::Trap {
                    kind: TrapKind::Overflow
                }
            )),
        "lift_function must include synthetic Trap block at guest_pc 0x1000"
    );
}

#[test]
fn mode32_enter_leave_stack_flags_and_legacy_segments_execute_in_smir_interpreter() {
    let interp = SmirInterpreter::new();

    // Helper to execute a lifted Mode32 single-instruction block on SmirInterpreter.
    let run_smir = |bytes: &[u8], ctx: &mut SmirContext, mem: &mut FlatMemory| -> BlockResult {
        let lifted = lift_mode32(0x1000, bytes).unwrap();
        let mut blk = SmirBlock::new(BlockId(0), 0x1000);
        blk.ops = lifted.ops;
        blk.terminator = Terminator::Return { values: vec![] };
        interp.execute_block(ctx, mem, &blk)
    };

    let mut mem = FlatMemory::new(0x10000);
    let mut ctx = SmirContext::new_x86_64();
    if let ArchRegState::X86_64(ref mut x86) = ctx.arch_regs {
        x86.cs_l = false;
        x86.cr0 = 0x21;
        x86.efer = 0x500;
        x86.gpr[4] = 0x8000; // ESP
        x86.gpr[5] = 0x9999_7000; // EBP
        x86.ds_selector = 0x0010;
        x86.es_selector = 0x0000;
        // Write a valid flat writable data GDT entry at selector 0x0010 (GDT base 0x2000).
        x86.gdtr_base = 0x2000;
        x86.gdtr_limit = 0x00FF;
    }
    // GDT entry 2 (selector 0x10): flat ring-0 RW data segment (base=0, limit=4GB, D/B=1, P=1, S=1, type=3)
    let data_desc: u64 = 0x00CF_9300_0000_FFFF;
    mem.load(0x2010, &data_desc.to_le_bytes());

    // 1. ENTER 16, 0 (C8 10 00 00) -> pushes old EBP (4 bytes), EBP = 0x7FFC, ESP = 0x7FEC
    assert!(matches!(
        run_smir(&[0xC8, 0x10, 0x00, 0x00], &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Return { .. })
    ));
    if let ArchRegState::X86_64(ref x86) = ctx.arch_regs {
        assert_eq!(x86.gpr[5], 0x7FFC);
        assert_eq!(x86.gpr[4], 0x7FEC);
    }

    // 2. LEAVE (C9) -> ESP = EBP (0x7FFC), pops 4-byte EBP = 0x9999_7000, ESP = 0x8000
    assert!(matches!(
        run_smir(&[0xC9], &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Return { .. })
    ));
    if let ArchRegState::X86_64(ref x86) = ctx.arch_regs {
        assert_eq!(x86.gpr[5], 0x9999_7000);
        assert_eq!(x86.gpr[4], 0x8000);
    }

    // 3. PUSHFD (9C) & POPFD (9D) roundtrip (4-byte stack slot)
    use crate::smir::ir::flags::MaterializedFlags;
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x0000_08D7);
    ctx.flags.lazy = None;
    assert!(matches!(
        run_smir(&[0x9C], &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Return { .. })
    ));
    if let ArchRegState::X86_64(ref x86) = ctx.arch_regs {
        assert_eq!(x86.gpr[4], 0x7FFC);
    }
    ctx.flags.materialized = MaterializedFlags::from_rflags(0x0000_0002);
    ctx.flags.lazy = None;
    assert!(matches!(
        run_smir(&[0x9D], &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Return { .. })
    ));
    if let ArchRegState::X86_64(ref x86) = ctx.arch_regs {
        assert_eq!(x86.gpr[4], 0x8000);
    }
    ctx.flags.materialize_all();
    assert_eq!(ctx.flags.materialized.to_rflags() & 0xCD5, 0x08D7 & 0xCD5);

    // 4. PUSH DS (1E) & POP ES (07) (4-byte stack slot)
    assert!(matches!(
        run_smir(&[0x1E], &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Return { .. })
    ));
    if let ArchRegState::X86_64(ref x86) = ctx.arch_regs {
        assert_eq!(x86.gpr[4], 0x7FFC);
    }
    assert!(matches!(
        run_smir(&[0x07], &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Return { .. })
    ));
    if let ArchRegState::X86_64(ref x86) = ctx.arch_regs {
        assert_eq!(x86.gpr[4], 0x8000);
        assert_eq!(x86.es_selector, 0x0010);
    }

    // 5. LES eax, [ebx] (C4 03) loading offset=0x1234_5678, selector=0x0010
    let mut far_ptr = [0u8; 6];
    far_ptr[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    far_ptr[4..6].copy_from_slice(&0x0010u16.to_le_bytes());
    mem.load(0x4000, &far_ptr);
    if let ArchRegState::X86_64(ref mut x86) = ctx.arch_regs {
        x86.gpr[3] = 0x4000;
        x86.es_selector = 0x0000;
    }
    assert!(matches!(
        run_smir(&[0xC4, 0x03], &mut ctx, &mut mem),
        BlockResult::Exit(ExitReason::Return { .. })
    ));
    if let ArchRegState::X86_64(ref x86) = ctx.arch_regs {
        assert_eq!(x86.gpr[0], 0x1234_5678);
        assert_eq!(x86.es_selector, 0x0010);
    }
}
