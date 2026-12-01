//! Track E unit tests: 64-bit direct-vs-lifter parity (`SYSRET`, `66h` near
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

#[test]
fn operand_size_override_on_near_control_flow_uses_16bit_disp_stack_and_ip_mask() {
    let high_pc = 0x0000_0001_0001_0000u64;
    let mut lifter = X86_64Lifter::strict();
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

    // 66 75 08 -> JNZ rel8 with 66h (3 bytes, masks target and fallthrough to 16 bits)
    let jcc8 = lifter
        .lift_insn(high_pc, &[0x66, 0x75, 0x08], &mut ctx)
        .unwrap();
    assert_eq!(jcc8.bytes_consumed, 3);
    assert!(matches!(
        jcc8.control_flow,
        ControlFlow::CondBranch {
            target: 0x000B,
            fallthrough: 0x0003,
            ..
        }
    ));

    // 66 0F 85 20 00 -> JNZ rel16 (5 bytes, masked to 16 bits)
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
            fallthrough: 0x0005,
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
    assert!(matches!(ret16.control_flow, ControlFlow::Return));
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

    // Legacy 32-bit-only opcodes and 67h fail cleanly as Unsupported (frontiers),
    // never silently decoding as 64-bit MOVSXD/REX2/InvalidOpcode.
    for bytes in [
        &[0x67, 0x8B, 0x00][..], // 16-bit addressing
        &[0x63, 0xC0][..],       // ARPL (not MOVSXD)
        &[0x60][..],             // PUSHA
        &[0x61][..],             // POPA
        &[0xC9][..],             // LEAVE
        &[0x9C][..],             // PUSHFD
        &[0x9D][..],             // POPFD
        &[0x27][..],             // DAA
        &[0xD5, 0x0A][..],       // AAD (not REX2)
        &[0x62, 0x00][..],       // BOUND (mod != 3)
        &[0xC4, 0x00][..],       // LES (mod != 3)
        &[0xC5, 0x00][..],       // LDS (mod != 3)
    ] {
        assert!(
            matches!(
                lift_mode32(0x1000, bytes),
                Err(LiftError::Unsupported { .. })
            ),
            "expected Unsupported frontier in Mode32 for {bytes:02X?}"
        );
    }

    // 64-bit-only system ops trap as InvalidOpcode in Mode32.
    for bytes in [
        &[0x0F, 0x01, 0xF8][..],       // SWAPGS
        &[0xF3, 0x0F, 0xAE, 0xC0][..], // RDFSBASE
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
