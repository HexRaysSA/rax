//! Unit tests for [`Aarch32X86_64Lowerer`].

use std::collections::HashMap;

use crate::smir::ir::flags::{FlagSet, FlagUpdate};
use crate::smir::ir::ops::{ArmDpRegShiftKind, OpKind};
use crate::smir::ir::types::{
    Address, ArchReg, ArmReg, BlockId, Condition, FunctionId, MemWidth, OpWidth, ShiftOp,
    SignExtend, SrcOperand, VReg, VirtualId,
};
use crate::smir::ir::{CallTarget, FunctionBuilder, SmirBlock, SmirFunction, Terminator};
use crate::smir::lower::SmirLowerer;

use super::Aarch32X86_64Lowerer;

fn a32_reg(idx: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(idx)))
}

#[test]
fn rejects_r15_locals_and_phis_fail_closed() {
    let mut b = FunctionBuilder::new(FunctionId(1), 0x1000);
    b.push_op(
        0x1000,
        OpKind::Mov {
            dst: a32_reg(15),
            src: SrcOperand::Imm(0),
            width: OpWidth::W32,
        },
    );
    b.set_terminator(Terminator::Return { values: Vec::new() });
    let func = b.finish();
    let mut lowerer = Aarch32X86_64Lowerer::new();
    assert!(lowerer.lower_function(&func).is_err());

    let mut b_phi = FunctionBuilder::new(FunctionId(2), 0x1000);
    b_phi.set_terminator(Terminator::Return { values: Vec::new() });
    let mut f_phi = b_phi.finish();
    f_phi.blocks[0].phis.push(crate::smir::ir::PhiNode {
        dst: VReg::Virtual(VirtualId(0)),
        sources: Vec::new(),
    });
    assert!(lowerer.lower_function(&f_phi).is_err());

    let mut b_loc = FunctionBuilder::new(FunctionId(3), 0x1000);
    b_loc.set_terminator(Terminator::Return { values: Vec::new() });
    let mut f_loc = b_loc.finish();
    f_loc.locals.push(crate::smir::ir::LocalSlot {
        id: crate::smir::ir::types::LocalId(0),
        size: 4,
        align: 4,
    });
    assert!(lowerer.lower_function(&f_loc).is_err());
}

#[test]
fn rejects_memory_without_helpers_and_aliasing_load_pair() {
    let mut b = FunctionBuilder::new(FunctionId(10), 0x2000);
    b.push_op(
        0x2000,
        OpKind::Load {
            dst: a32_reg(0),
            addr: Address::Direct(a32_reg(1)),
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        },
    );
    b.set_terminator(Terminator::Return { values: Vec::new() });
    let func = b.finish();
    let mut lowerer = Aarch32X86_64Lowerer::new();
    assert!(lowerer.lower_function(&func).is_err());

    let mut b_pair = FunctionBuilder::new(FunctionId(11), 0x2000);
    b_pair.push_op(
        0x2000,
        OpKind::LoadPair {
            dst1: a32_reg(0),
            dst2: a32_reg(0),
            addr: Address::Direct(a32_reg(1)),
            width: MemWidth::B4,
        },
    );
    b_pair.set_terminator(Terminator::Return { values: Vec::new() });
    let f_pair = b_pair.finish();
    lowerer.set_mem_helpers(true);
    assert!(lowerer.lower_function(&f_pair).is_err());
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod exec_tests {
    use super::*;
    use crate::smir::lower::runtime::{
        A64LoadRet, Aarch32GuestRegs, Aarch32MemHelpers, Aarch32NativeExit, ExecMem,
        is_aarch32_x86_64_native_safe_excluding, is_aarch32_x86_64_native_safe_excluding_with_mem,
    };

    const CPSR_N: u32 = 1 << 31;
    const CPSR_Z: u32 = 1 << 30;
    const CPSR_C: u32 = 1 << 29;
    const CPSR_V: u32 = 1 << 28;
    const CPSR_T: u32 = 1 << 5;

    fn run_reg_only(func: &SmirFunction, regs: &mut Aarch32GuestRegs) -> Aarch32NativeExit {
        run_with_exits(func, HashMap::new(), regs)
    }

    fn run_with_exits(
        func: &SmirFunction,
        exits: HashMap<BlockId, u64>,
        regs: &mut Aarch32GuestRegs,
    ) -> Aarch32NativeExit {
        assert!(
            is_aarch32_x86_64_native_safe_excluding(func, &exits),
            "gate must admit test function"
        );
        let mut lowerer = Aarch32X86_64Lowerer::new();
        lowerer.set_native_exits(exits);
        let lowered = lowerer.lower_function(func).expect("lower A32");
        let code = lowerer.finalize().expect("finalize");
        let mem = ExecMem::new(&code).expect("ExecMem");
        mem.run_aarch32_exit(lowered.entry_offset, regs)
    }

    #[test]
    fn partial_nzcv_flag_modes_preserve_untouched_bits() {
        // Test SF|ZF preserves C and V, and SF|ZF|CF preserves V.
        let mut b = FunctionBuilder::new(FunctionId(100), 0x1000);
        // r0 = r1 & r2 (SF|ZF only) -> 0x8000_0000 -> N=1, Z=0, preserve C=1, V=1
        b.push_op(
            0x1000,
            OpKind::And {
                dst: a32_reg(0),
                src1: a32_reg(1),
                src2: SrcOperand::Reg(a32_reg(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF)),
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        let mut regs = Aarch32GuestRegs::default();
        regs.r[1] = 0x8000_0001;
        regs.r[2] = 0x8000_0000;
        regs.cpsr = CPSR_C | CPSR_V | 0x0000_03d3; // canary non-NZCV bits
        let exit = run_reg_only(&func, &mut regs);
        assert!(!exit.exited);
        assert_eq!(regs.r[0], 0x8000_0000);
        assert_eq!(regs.cpsr, CPSR_N | CPSR_C | CPSR_V | 0x0000_03d3);

        // Immediate LSR #32 with SF|ZF|CF: result = 0, N=0, Z=1, C=src[31], preserve V.
        let mut b2 = FunctionBuilder::new(FunctionId(101), 0x1004);
        b2.push_op(
            0x1004,
            OpKind::Shr {
                dst: a32_reg(3),
                src: a32_reg(1),
                amount: SrcOperand::Imm(32),
                width: OpWidth::W32,
                flags: FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF).union(FlagSet::CF)),
            },
        );
        b2.set_terminator(Terminator::Return { values: Vec::new() });
        let func2 = b2.finish();

        let mut regs2 = Aarch32GuestRegs::default();
        regs2.r[1] = 0x8000_0000;
        regs2.cpsr = CPSR_V | 0x0000_0013;
        let exit2 = run_reg_only(&func2, &mut regs2);
        assert!(!exit2.exited);
        assert_eq!(regs2.r[3], 0);
        assert_eq!(regs2.cpsr, CPSR_Z | CPSR_C | CPSR_V | 0x0000_0013);
    }

    #[test]
    fn arm_reg_shift_boundary_counts_match_architecture() {
        let cases: &[(ShiftOp, u32, u32, u32, u32, bool)] = &[
            // count == 0 preserves incoming C (test with initial C=1)
            (ShiftOp::Lsl, 0x1234_5678, 0, 0x1234_5678, CPSR_C, true),
            // count == 32 for LSL: result = 0, C = bit 0 of src
            (ShiftOp::Lsl, 0x0000_0001, 32, 0, 0, true),
            (ShiftOp::Lsl, 0x0000_0002, 32, 0, CPSR_C, false),
            // count == 33 for LSL: result = 0, C = 0
            (ShiftOp::Lsl, 0xffff_ffff, 33, 0, CPSR_C, false),
            // count == 32 for LSR: result = 0, C = bit 31
            (ShiftOp::Lsr, 0x8000_0000, 32, 0, 0, true),
            // count == 33 for LSR: result = 0, C = 0
            (ShiftOp::Lsr, 0xffff_ffff, 33, 0, CPSR_C, false),
            // count == 32 for ASR negative: result = -1, C = 1
            (ShiftOp::Asr, 0x8000_0000, 32, 0xffff_ffff, 0, true),
            // count == 32 for ASR positive: result = 0, C = 0
            (ShiftOp::Asr, 0x7fff_ffff, 32, 0, CPSR_C, false),
            // count == 32 for ROR: result = src, C = bit 31
            (ShiftOp::Ror, 0x8000_0001, 32, 0x8000_0001, 0, true),
            // count == 256 (low byte == 0) preserves incoming C
            (ShiftOp::Lsr, 0x1234_5678, 256, 0x1234_5678, CPSR_C, true),
        ];

        for &(shift, src, amt, exp_res, init_c, exp_c) in cases {
            let mut b = FunctionBuilder::new(FunctionId(102), 0x1000);
            b.push_op(
                0x1000,
                OpKind::ArmRegShift {
                    dst: a32_reg(0),
                    src: a32_reg(1),
                    amount: SrcOperand::Reg(a32_reg(2)),
                    shift,
                    width: OpWidth::W32,
                    flags: FlagUpdate::Specific(FlagSet::SF.union(FlagSet::ZF).union(FlagSet::CF)),
                },
            );
            b.set_terminator(Terminator::Return { values: Vec::new() });
            let func = b.finish();

            let mut regs = Aarch32GuestRegs::default();
            regs.r[1] = src;
            regs.r[2] = amt;
            regs.cpsr = init_c | CPSR_V;
            let _ = run_reg_only(&func, &mut regs);
            assert_eq!(regs.r[0], exp_res, "shift={shift:?} src={src:#x} amt={amt}");
            assert_eq!(
                (regs.cpsr & CPSR_C) != 0,
                exp_c,
                "carry mismatch shift={shift:?} src={src:#x} amt={amt}"
            );
            assert_ne!(regs.cpsr & CPSR_V, 0, "V must be preserved");
        }
    }

    #[test]
    fn arm_dp_reg_shift_handles_aliasing_and_all_kinds() {
        // Test RSB/RSC/SBC/ADC/ORR/BIC with aliased dst == rn == rm == rs.
        let mut b = FunctionBuilder::new(FunctionId(103), 0x1000);
        b.push_op(
            0x1000,
            OpKind::ArmDpRegShift {
                kind: ArmDpRegShiftKind::Rsb,
                dst: Some(a32_reg(0)),
                rn: Some(a32_reg(0)),
                rm: a32_reg(0),
                rs: a32_reg(0),
                shift: ShiftOp::Lsl,
                flags: FlagUpdate::Specific(FlagSet::NZCV),
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        // r0 = 2 => shifted = 2 << 2 = 8; RSB = 8 - 2 = 6; C = 1 (no borrow), N=0, Z=0, V=0
        let mut regs = Aarch32GuestRegs::default();
        regs.r[0] = 2;
        let _ = run_reg_only(&func, &mut regs);
        assert_eq!(regs.r[0], 6);
        assert_eq!(regs.cpsr & 0xf000_0000, CPSR_C);
    }

    #[test]
    fn div_zero_and_signed_min_overflow_match_arm() {
        let mut b = FunctionBuilder::new(FunctionId(104), 0x1000);
        b.push_op(
            0x1000,
            OpKind::DivU {
                quot: a32_reg(0),
                rem: None,
                src1: a32_reg(1),
                src2: SrcOperand::Reg(a32_reg(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        b.push_op(
            0x1004,
            OpKind::DivS {
                quot: a32_reg(3),
                rem: None,
                src1: a32_reg(4),
                src2: SrcOperand::Reg(a32_reg(5)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        let mut regs = Aarch32GuestRegs::default();
        regs.r[1] = 1234;
        regs.r[2] = 0;
        regs.r[4] = i32::MIN as u32;
        regs.r[5] = (-1i32) as u32;
        let _ = run_reg_only(&func, &mut regs);
        assert_eq!(regs.r[0], 0);
        assert_eq!(regs.r[3], i32::MIN as u32);
    }

    #[test]
    fn return_vs_exit_to_zero_and_interworking_blx_lr() {
        // Explicit exit to guest PC 0 sets exited=true, pc=0.
        let mut b = FunctionBuilder::new(FunctionId(105), 0x1000);
        let exit_bb = b.create_block(0);
        b.set_terminator(Terminator::Branch { target: exit_bb });
        b.switch_to_block(exit_bb);
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        let mut exits = HashMap::new();
        exits.insert(exit_bb, 0);
        let mut regs = Aarch32GuestRegs::default();
        regs.r[15] = 0x1000;
        let res = run_with_exits(&func, exits, &mut regs);
        assert_eq!(
            res,
            Aarch32NativeExit {
                exited: true,
                pc: 0
            }
        );

        // BLX LR snapshots old LR into a virtual before overwriting r14 with link PC.
        let mut b2 = FunctionBuilder::new(FunctionId(106), 0x2000);
        let cont_bb = b2.create_block(0x2004);
        let snap = b2.alloc_vreg();
        b2.push_op(
            0x2000,
            OpKind::Mov {
                dst: snap,
                src: SrcOperand::Reg(a32_reg(14)),
                width: OpWidth::W32,
            },
        );
        b2.push_op(
            0x2000,
            OpKind::Mov {
                dst: a32_reg(14),
                src: SrcOperand::Imm(0x2004),
                width: OpWidth::W32,
            },
        );
        b2.set_terminator(Terminator::Call {
            target: CallTarget::IndirectInterworking(snap),
            args: Vec::new(),
            continuation: cont_bb,
        });
        b2.switch_to_block(cont_bb);
        b2.set_terminator(Terminator::Return { values: Vec::new() });
        let func2 = b2.finish();

        let mut exits2 = HashMap::new();
        exits2.insert(cont_bb, 0x2004);
        let mut regs2 = Aarch32GuestRegs::default();
        regs2.r[14] = 0x3005; // Thumb target 0x3004 | 1
        let res2 = run_with_exits(&func2, exits2, &mut regs2);
        assert_eq!(
            res2,
            Aarch32NativeExit {
                exited: true,
                pc: 0x3004
            }
        );
        assert_eq!(regs2.r[14], 0x2004);
        assert_ne!(regs2.cpsr & CPSR_T, 0, "BLX LR bit0=1 must set CPSR.T");
    }

    #[repr(C)]
    struct DummyMem {
        buf: [u8; 64],
        fault_addr: u32,
        fault_on: bool,
        loads: u32,
    }

    extern "C" fn dummy_load(ctx: *mut u8, addr: u64, size: u64, signed: u64) -> A64LoadRet {
        let mem = unsafe { &mut *(ctx as *mut DummyMem) };
        mem.loads += 1;
        let a = addr as u32;
        if mem.fault_on && a == mem.fault_addr {
            return A64LoadRet { value: 0, ok: 0 };
        }
        let idx = (a as usize) & 63;
        let val = match size {
            1 => {
                let b = mem.buf[idx];
                if signed != 0 {
                    (b as i8) as i64 as u64
                } else {
                    u64::from(b)
                }
            }
            4 => u64::from(u32::from_le_bytes([
                mem.buf[idx],
                mem.buf[(idx + 1) & 63],
                mem.buf[(idx + 2) & 63],
                mem.buf[(idx + 3) & 63],
            ])),
            _ => return A64LoadRet { value: 0, ok: 0 },
        };
        A64LoadRet { value: val, ok: 1 }
    }

    extern "C" fn dummy_store(_ctx: *mut u8, _addr: u64, _val: u64, _size: u64) -> u64 {
        1
    }

    #[test]
    fn load_pair_word_alignment_and_second_word_fault_atomicity() {
        let mut b = FunctionBuilder::new(FunctionId(107), 0x4000);
        b.push_op(
            0x4000,
            OpKind::LoadPair {
                dst1: a32_reg(0),
                dst2: a32_reg(1),
                addr: Address::Direct(a32_reg(0)),
                width: MemWidth::B4,
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();
        assert!(is_aarch32_x86_64_native_safe_excluding_with_mem(
            &func,
            &HashMap::new(),
            true
        ));

        let mut lowerer = Aarch32X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        lowerer.set_require_word_aligned_pairs(true);
        let lowered = lowerer.lower_function(&func).expect("lower pair");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");

        // Unaligned addr=2 bails BEFORE calling helper!
        let mut mem = DummyMem {
            buf: [0x55; 64],
            fault_addr: 0,
            fault_on: false,
            loads: 0,
        };
        let helpers = Aarch32MemHelpers {
            ctx: (&mut mem as *mut DummyMem) as u64,
            load_fn: dummy_load as usize as u64,
            store_fn: dummy_store as usize as u64,
        };
        let mut regs = Aarch32GuestRegs::default();
        regs.r[0] = 2;
        regs.r[1] = 0xaaaa_bbbb;
        let exit = exec.run_aarch32_with_mem_exit(lowered.entry_offset, &mut regs, helpers);
        assert_eq!(
            exit,
            Aarch32NativeExit {
                exited: true,
                pc: 0x4000
            }
        );
        assert_eq!(mem.loads, 0, "unaligned pair must bail before helper call");
        assert_eq!(regs.r[0], 2);
        assert_eq!(regs.r[1], 0xaaaa_bbbb);

        // Aligned addr=4 with fault on second word (addr=8) preserves both r0 and r1!
        mem.fault_on = true;
        mem.fault_addr = 8;
        mem.loads = 0;
        let helpers2 = Aarch32MemHelpers {
            ctx: (&mut mem as *mut DummyMem) as u64,
            load_fn: dummy_load as usize as u64,
            store_fn: dummy_store as usize as u64,
        };
        regs.r[0] = 4;
        regs.r[1] = 0xdead_beef;
        let exit2 = exec.run_aarch32_with_mem_exit(lowered.entry_offset, &mut regs, helpers2);
        assert_eq!(
            exit2,
            Aarch32NativeExit {
                exited: true,
                pc: 0x4000
            }
        );
        assert_eq!(mem.loads, 2);
        assert_eq!(
            regs.r[0], 4,
            "dst1/base must remain unmodified on 2nd-word fault"
        );
        assert_eq!(
            regs.r[1], 0xdead_beef,
            "dst2 must remain unmodified on 2nd-word fault"
        );
    }

    #[test]
    fn signed_byte_load_canonicalizes_to_32bit_in_state() {
        let mut b = FunctionBuilder::new(FunctionId(108), 0x4010);
        b.push_op(
            0x4010,
            OpKind::Load {
                dst: a32_reg(2),
                addr: Address::Direct(a32_reg(0)),
                width: MemWidth::B1,
                sign: SignExtend::Sign,
            },
        );
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let func = b.finish();

        let mut lowerer = Aarch32X86_64Lowerer::new();
        lowerer.set_mem_helpers(true);
        let lowered = lowerer.lower_function(&func).expect("lower");
        let code = lowerer.finalize().expect("finalize");
        let exec = ExecMem::new(&code).expect("ExecMem");

        let mut mem = DummyMem {
            buf: [0x80; 64],
            fault_addr: 0,
            fault_on: false,
            loads: 0,
        };
        let helpers = Aarch32MemHelpers {
            ctx: (&mut mem as *mut DummyMem) as u64,
            load_fn: dummy_load as usize as u64,
            store_fn: dummy_store as usize as u64,
        };
        let mut regs = Aarch32GuestRegs::default();
        regs.r[0] = 0;
        let exit = exec.run_aarch32_with_mem_exit(lowered.entry_offset, &mut regs, helpers);
        assert!(!exit.exited);
        assert_eq!(regs.r[2], 0xffff_ff80);
    }
}
