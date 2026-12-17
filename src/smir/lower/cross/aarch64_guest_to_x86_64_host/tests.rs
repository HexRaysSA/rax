//! Unit and native-execution tests for `Aarch64X86_64Lowerer`.

use super::*;
use crate::smir::ir::types::{AtomicOp, FunctionId, MemWidth, MemoryOrder};
use crate::smir::ir::{FunctionBuilder, Terminator};

fn x(n: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::X(n)))
}

fn v(n: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V(n)))
}

fn lower_single_op_unsupported(kind: OpKind) -> String {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x2fa0);
    b.push_op(0x2fa0, kind);
    b.set_terminator(Terminator::Return { values: vec![] });

    let mut lowerer = Aarch64X86_64Lowerer::new();
    match lowerer.lower_function(&b.finish()) {
        Err(LowerError::UnsupportedOp { op }) => op,
        Err(err) => panic!("unexpected lower error: {err:?}"),
        Ok(_) => panic!("operation lowered but should require atomic helper support"),
    }
}

#[test]
fn atomic_rmw_requires_atomic_memory_helper() {
    let op = lower_single_op_unsupported(OpKind::AtomicRmw {
        dst: x(0),
        addr: Address::Direct(x(1)),
        src: x(2),
        op: AtomicOp::Swap,
        width: MemWidth::B8,
        order: MemoryOrder::AcqRel,
    });

    assert!(
        op.contains("AtomicRmw") && op.contains("atomic memory helper"),
        "unexpected unsupported op: {op}"
    );
}

#[test]
fn cas_requires_atomic_compare_exchange_helper() {
    let op = lower_single_op_unsupported(OpKind::Cas {
        dst: x(2),
        success: x(3),
        addr: Address::Direct(x(1)),
        expected: x(2),
        new_val: x(0),
        width: MemWidth::B8,
        order: MemoryOrder::AcqRel,
    });

    assert!(
        op.contains("CAS") && op.contains("atomic compare-and-swap helper"),
        "unexpected unsupported op: {op}"
    );
}

#[test]
fn store_exclusive_translates_helper_ok_to_status() {
    let mut b = FunctionBuilder::new(FunctionId(0), 0x2fa0);
    b.push_op(
        0x2fa0,
        OpKind::StoreExclusive {
            status: x(2),
            src: x(0),
            addr: Address::Direct(x(1)),
            width: MemWidth::B4,
            order: MemoryOrder::Relaxed,
        },
    );
    b.set_terminator(Terminator::Return { values: vec![] });

    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer
        .lower_function(&b.finish())
        .expect("lower store-exclusive");
    let code = lowerer.finalize().expect("finalize");

    // test rax, rax; sete al; movzx rax, al
    let helper_ok_to_status = [0x48, 0x85, 0xc0, 0x0f, 0x94, 0xc0, 0x48, 0x0f, 0xb6, 0xc0];
    assert!(
        code.windows(helper_ok_to_status.len())
            .any(|window| window == helper_ok_to_status),
        "missing helper-ok to STXR-status conversion in generated code: {code:02x?}"
    );
}

#[test]
fn rejects_phi_nodes_and_locals() {
    use crate::smir::ir::types::LocalId;
    use crate::smir::ir::{LocalSlot, PhiNode};

    let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
    b.push_op(0x1000, OpKind::Nop);
    b.set_terminator(Terminator::Return { values: vec![] });
    let mut func = b.finish();
    func.locals.push(LocalSlot {
        id: LocalId(0),
        size: 8,
        align: 8,
    });
    assert!(Aarch64X86_64Lowerer::new().lower_function(&func).is_err());

    func.locals.clear();
    func.blocks[0].phis.push(PhiNode {
        dst: VReg::Virtual(VirtualId(0)),
        sources: vec![(BlockId(0), x(0))],
    });
    assert!(Aarch64X86_64Lowerer::new().lower_function(&func).is_err());
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
mod exec_tests {
    use super::*;
    use crate::smir::ir::flags::FlagUpdate;
    use crate::smir::ir::ops::{
        ARM_FPSR_QC, ArmSimdLongKind, ArmSimdLongOp, ArmSimdNarrowKind, ArmSimdNarrowMode,
        ArmSimdNarrowOp, ArmSimdPart, ArmSimdSaturatingForm, ArmSimdSaturatingKind,
        ArmSimdSaturatingOp,
    };
    use crate::smir::ir::types::{
        Condition, DispSize, FenceKind, FpPrecision, FpRoundMode, SignExtend, VecCmpCond,
        VecElementType, VecPermuteKind, VecReduceOp, VecUnaryOp, VecWidth,
    };
    use crate::smir::ir::{FunctionBuilder, Terminator, TrapKind};
    use crate::smir::lower::cross::aarch64_x86_abi::decode_atomic_op;
    use crate::smir::lower::runtime::{
        A64CasPairArgs, A64LoadRet, Aarch64GuestRegs, ExecMem, aarch64_x86_fp_helper,
        aarch64_x86_simd_helper,
    };

    fn run_func_cfg(
        func: &SmirFunction,
        regs: &mut Aarch64GuestRegs,
        configure: impl FnOnce(&mut Aarch64X86_64Lowerer),
    ) {
        let mut lowerer = Aarch64X86_64Lowerer::new();
        configure(&mut lowerer);
        let result = lowerer.lower_function(func).expect("lower AArch64 SMIR");
        let code = lowerer.finalize().expect("finalize");
        let mem = ExecMem::new(&code).expect("executable memory");
        mem.run_aarch64(result.entry_offset, regs);
    }

    fn run_func(func: &SmirFunction, regs: &mut Aarch64GuestRegs) {
        run_func_cfg(func, regs, |_| {});
    }

    #[repr(C)]
    struct TestMem {
        bytes: [u8; 64],
        fail_addr: u64,
    }

    impl Default for TestMem {
        fn default() -> Self {
            Self {
                bytes: [0; 64],
                fail_addr: u64::MAX,
            }
        }
    }

    #[repr(C)]
    struct RejectingStoreMem {
        bytes: [u8; 64],
        calls: u64,
    }

    unsafe extern "C" fn test_load(ctx: u64, addr: u64, size: u64, signed: u64) -> A64LoadRet {
        let mem = unsafe { &*(ctx as *const TestMem) };
        let size = size as usize;
        if addr == mem.fail_addr || (addr as usize) + size > mem.bytes.len() {
            return A64LoadRet { value: 0, ok: 0 };
        }
        let off = addr as usize;
        let mut value = 0u64;
        for i in 0..size {
            value |= u64::from(mem.bytes[off + i]) << (i * 8);
        }
        if signed != 0 && size < 8 {
            let bits = size * 8;
            let sign = 1u64 << (bits - 1);
            if (value & sign) != 0 {
                value |= u64::MAX << bits;
            }
        }
        A64LoadRet { value, ok: 1 }
    }

    unsafe extern "C" fn test_store(ctx: u64, addr: u64, value: u64, size: u64) -> u64 {
        let mem = unsafe { &mut *(ctx as *mut TestMem) };
        let size = size as usize;
        if addr == mem.fail_addr || (addr as usize) + size > mem.bytes.len() {
            return 0;
        }
        let off = addr as usize;
        for i in 0..size {
            mem.bytes[off + i] = (value >> (i * 8)) as u8;
        }
        1
    }

    unsafe extern "C" fn test_vec_load(
        state: *mut Aarch64GuestRegs,
        addr: u64,
        dst_idx: u32,
        size: u32,
    ) -> u64 {
        let st = unsafe { &mut *state };
        let mem = unsafe { &*(st.ctx as *const TestMem) };
        let size = (size as usize).min(16);
        if addr == mem.fail_addr || (addr as usize) + size > mem.bytes.len() {
            return 0;
        }
        let mut buf = [0u8; 16];
        buf[..size].copy_from_slice(&mem.bytes[addr as usize..addr as usize + size]);
        let idx = dst_idx as usize * 2;
        st.v[idx] = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        st.v[idx + 1] = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        1
    }

    unsafe extern "C" fn test_vec_store(
        state: *mut Aarch64GuestRegs,
        addr: u64,
        src_idx: u32,
        size: u32,
    ) -> u64 {
        let st = unsafe { &*state };
        let mem = unsafe { &mut *(st.ctx as *mut TestMem) };
        let size = (size as usize).min(16);
        if addr == mem.fail_addr || (addr as usize) + size > mem.bytes.len() {
            return 0;
        }
        let idx = src_idx as usize * 2;
        let mut buf = [0u8; 16];
        buf[0..8].copy_from_slice(&st.v[idx].to_le_bytes());
        buf[8..16].copy_from_slice(&st.v[idx + 1].to_le_bytes());
        mem.bytes[addr as usize..addr as usize + size].copy_from_slice(&buf[..size]);
        1
    }

    unsafe extern "C" fn test_atomic_rmw(
        ctx: u64,
        addr: u64,
        src: u64,
        op_code: u64,
        size: u64,
        _order: u64,
    ) -> A64LoadRet {
        let load = unsafe { test_load(ctx, addr, size, 0) };
        if load.ok == 0 {
            return load;
        }
        let Some(op) = decode_atomic_op(op_code) else {
            return A64LoadRet { value: 0, ok: 0 };
        };
        let bits = (size * 8) as u32;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let sext = |v: u64| -> i64 {
            let s = 64 - bits;
            ((v << s) as i64) >> s
        };
        let old = load.value & mask;
        let operand = src & mask;
        let new = match op {
            AtomicOp::Add => old.wrapping_add(operand),
            AtomicOp::Sub => old.wrapping_sub(operand),
            AtomicOp::Neg => 0u64.wrapping_sub(old),
            AtomicOp::And => old & operand,
            AtomicOp::Or => old | operand,
            AtomicOp::Xor => old ^ operand,
            AtomicOp::Nand => !(old & operand),
            AtomicOp::Max => sext(old).max(sext(operand)) as u64,
            AtomicOp::Min => sext(old).min(sext(operand)) as u64,
            AtomicOp::Umax => old.max(operand),
            AtomicOp::Umin => old.min(operand),
            AtomicOp::Swap => operand,
        } & mask;
        let ok = unsafe { test_store(ctx, addr, new, size) };
        A64LoadRet { value: old, ok }
    }

    unsafe extern "C" fn test_cas(
        ctx: u64,
        addr: u64,
        expected: u64,
        new_val: u64,
        size: u64,
        _order: u64,
    ) -> A64LoadRet {
        let load = unsafe { test_load(ctx, addr, size, 0) };
        if load.ok == 0 {
            return load;
        }
        let bits = (size * 8) as u32;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let old = load.value & mask;
        if old == (expected & mask) {
            let ok = unsafe { test_store(ctx, addr, new_val & mask, size) };
            return A64LoadRet { value: old, ok };
        }
        A64LoadRet { value: old, ok: 1 }
    }

    unsafe extern "C" fn test_cas_pair(
        ctx: u64,
        addr: u64,
        args: *mut A64CasPairArgs,
        _order: u64,
    ) -> u64 {
        let args = unsafe { &mut *args };
        let sz = args.size;
        let lo = unsafe { test_load(ctx, addr, sz, 0) };
        if lo.ok == 0 {
            return 0;
        }
        let hi = unsafe { test_load(ctx, addr + sz, sz, 0) };
        if hi.ok == 0 {
            return 0;
        }
        args.old_lo = lo.value;
        args.old_hi = hi.value;
        if lo.value == args.expected_lo && hi.value == args.expected_hi {
            if unsafe { test_store(ctx, addr, args.new_lo, sz) } == 0
                || unsafe { test_store(ctx, addr + sz, args.new_hi, sz) } == 0
            {
                return 0;
            }
            args.success = 1;
        } else {
            args.success = 0;
        }
        1
    }

    unsafe extern "C" fn rejecting_store(ctx: u64, _addr: u64, _value: u64, _size: u64) -> u64 {
        let mem = unsafe { &mut *(ctx as *mut RejectingStoreMem) };
        mem.calls += 1;
        0
    }

    fn install_test_mem(regs: &mut Aarch64GuestRegs, mem: &mut TestMem) {
        regs.ctx = mem as *mut TestMem as usize as u64;
        regs.load_fn = test_load as *const () as usize as u64;
        regs.store_fn = test_store as *const () as usize as u64;
        regs.vec_load_fn = test_vec_load as *const () as usize as u64;
        regs.vec_store_fn = test_vec_store as *const () as usize as u64;
        regs.atomic_rmw_fn = test_atomic_rmw as *const () as usize as u64;
        regs.cas_fn = test_cas as *const () as usize as u64;
        regs.cas_pair_fn = test_cas_pair as *const () as usize as u64;
    }

    fn install_fp_simd_helpers(regs: &mut Aarch64GuestRegs) {
        regs.fp_op_fn = aarch64_x86_fp_helper as *const () as usize as u64;
        regs.simd_op_fn = aarch64_x86_simd_helper as *const () as usize as u64;
    }

    // ---- Preserved baseline tests ----

    #[test]
    fn add_sets_aarch64_nzcv_and_writes_x() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        b.push_op(
            0x1000,
            OpKind::Add {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = u64::MAX;
        regs.x[2] = 1;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0);
        assert_eq!(regs.nzcv & 0xF000_0000, 0x6000_0000, "Z and C set");
        assert_eq!(regs.pc, 0x1004);
    }

    #[test]
    fn w32_write_zero_extends_x_register_storage() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2000);
        b.push_op(
            0x2000,
            OpKind::Mov {
                dst: x(0),
                src: SrcOperand::Imm(-1),
                width: OpWidth::W32,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0xffff_ffff);
        assert_eq!(regs.pc, 0x2004);
    }

    #[test]
    fn select_uses_condition_temp_and_zero_extends_w32_result() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2400);
        let cond = b.alloc_vreg();
        b.push_op(
            0x2400,
            OpKind::TestCondition {
                dst: cond,
                cond: Condition::Eq,
            },
        );
        b.push_op(
            0x2400,
            OpKind::Select {
                dst: x(0),
                cond,
                src_true: x(1),
                src_false: x(2),
                width: OpWidth::W32,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 0xffff_ffff_1234_5678;
        regs.x[2] = 0xffff_ffff_8765_4321;
        regs.nzcv = 0;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 0x8765_4321);

        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.nzcv = 0x4000_0000;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 0x1234_5678);
    }

    #[test]
    fn mulu_w32_writes_low_product_and_zero_extends() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2800);
        b.push_op(
            0x2800,
            OpKind::MulU {
                dst_lo: x(0),
                dst_hi: None,
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.x[1] = 0xffff_ffff_ffff_fffe;
        regs.x[2] = 0xffff_ffff_0000_0003;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0xffff_fffa);
    }

    #[test]
    fn divu_zero_divisor_writes_zero_without_trap() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2c00);
        b.push_op(
            0x2c00,
            OpKind::DivU {
                quot: x(0),
                rem: None,
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.x[1] = 0x1234_5678_9abc_def0;
        regs.x[2] = 0;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0);
        assert_eq!(regs.pc, 0x2c04);
    }

    #[test]
    fn divs_w32_min_overflow_wraps_and_zero_extends() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2e00);
        b.push_op(
            0x2e00,
            OpKind::DivS {
                quot: x(0),
                rem: None,
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.x[1] = 0xffff_ffff_8000_0000;
        regs.x[2] = 0xffff_ffff_ffff_ffff;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0x8000_0000);
        assert_eq!(regs.pc, 0x2e04);
    }

    #[test]
    fn signed_w_load_zero_extends_after_helper_result() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2f00);
        let tmp = b.alloc_vreg();
        b.push_op(
            0x2f00,
            OpKind::Load {
                dst: tmp,
                addr: Address::BaseOffset {
                    base: x(1),
                    offset: 4,
                    disp_size: DispSize::Auto,
                },
                width: MemWidth::B1,
                sign: SignExtend::Sign,
            },
        );
        b.push_op(
            0x2f00,
            OpKind::ZeroExtend {
                dst: x(0),
                src: tmp,
                from_width: OpWidth::W32,
                to_width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut mem = TestMem::default();
        mem.bytes[12] = 0x80;
        let mut regs = Aarch64GuestRegs::default();
        install_test_mem(&mut regs, &mut mem);
        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.x[1] = 8;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0xffff_ff80);
        assert_eq!(regs.pc, 0x2f04);
    }

    #[test]
    fn store_w32_truncates_value_through_helper() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2f80);
        b.push_op(
            0x2f80,
            OpKind::Store {
                src: x(0),
                addr: Address::Direct(x(1)),
                width: MemWidth::B4,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut mem = TestMem::default();
        let mut regs = Aarch64GuestRegs::default();
        install_test_mem(&mut regs, &mut mem);
        regs.x[0] = 0x1122_3344_5566_7788;
        regs.x[1] = 16;
        run_func(&b.finish(), &mut regs);

        assert_eq!(&mem.bytes[16..20], &[0x88, 0x77, 0x66, 0x55]);
        assert_eq!(regs.x[0], 0x1122_3344_5566_7788);
        assert_eq!(regs.pc, 0x2f84);
    }

    #[test]
    fn store_exclusive_reports_helper_failure() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2fa0);
        b.push_op(
            0x2fa0,
            OpKind::StoreExclusive {
                status: x(2),
                src: x(0),
                addr: Address::Direct(x(1)),
                width: MemWidth::B4,
                order: MemoryOrder::Relaxed,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut mem = RejectingStoreMem {
            bytes: [0xaa; 64],
            calls: 0,
        };
        let mut regs = Aarch64GuestRegs::default();
        regs.ctx = &mut mem as *mut RejectingStoreMem as usize as u64;
        regs.store_fn = rejecting_store as *const () as usize as u64;
        regs.x[0] = 0x1122_3344_5566_7788;
        regs.x[1] = 16;
        regs.x[2] = 0;
        regs.exclusive_addr = 16;
        regs.exclusive_size = 4;
        regs.exclusive_valid = 1;

        run_func(&b.finish(), &mut regs);

        assert_eq!(mem.calls, 1);
        assert_eq!(&mem.bytes[16..20], &[0xaa; 4]);
        assert_eq!(regs.x[2], 1);
        assert_eq!(regs.exclusive_valid, 0);
        assert_eq!(regs.pc, 0x2fa4);
    }

    #[test]
    fn store_exclusive_reports_helper_success() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2fb0);
        b.push_op(
            0x2fb0,
            OpKind::StoreExclusive {
                status: x(2),
                src: x(0),
                addr: Address::Direct(x(1)),
                width: MemWidth::B4,
                order: MemoryOrder::Relaxed,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut mem = TestMem::default();
        let mut regs = Aarch64GuestRegs::default();
        install_test_mem(&mut regs, &mut mem);
        regs.x[0] = 0x1122_3344_5566_7788;
        regs.x[1] = 16;
        regs.x[2] = 1;
        regs.exclusive_addr = 16;
        regs.exclusive_size = 4;
        regs.exclusive_valid = 1;

        run_func(&b.finish(), &mut regs);

        assert_eq!(&mem.bytes[16..20], &[0x88, 0x77, 0x66, 0x55]);
        assert_eq!(regs.x[2], 0);
        assert_eq!(regs.exclusive_valid, 0);
        assert_eq!(regs.pc, 0x2fb4);
    }

    #[test]
    fn fence_full_lowers_without_clobbering_state() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2fc0);
        b.push_op(
            0x2fc0,
            OpKind::Fence {
                kind: FenceKind::Full,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0x1122_3344_5566_7788;
        regs.x[1] = 0x99aa_bbcc_ddee_ff00;
        regs.nzcv = 0x9000_0000;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0x1122_3344_5566_7788);
        assert_eq!(regs.x[1], 0x99aa_bbcc_ddee_ff00);
        assert_eq!(regs.nzcv & 0xF000_0000, 0x9000_0000);
        assert_eq!(regs.pc, 0x2fc4);
    }

    #[test]
    fn clz_w32_counts_zero_and_ignores_high_bits() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2fd0);
        b.push_op(
            0x2fd0,
            OpKind::Clz {
                dst: x(0),
                src: x(1),
                width: OpWidth::W32,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.x[1] = 0xffff_ffff_0000_0000;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 32);

        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.x[1] = 0xffff_ffff_0000_0001;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 31);
    }

    #[test]
    fn bswap_x64_reverses_bytes() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2fe0);
        b.push_op(
            0x2fe0,
            OpKind::Bswap {
                dst: x(0),
                src: x(1),
                width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 0x1122_3344_5566_7788;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0x8877_6655_4433_2211);
    }

    #[test]
    fn muls_x64_writes_signed_high_half() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2fe8);
        b.push_op(
            0x2fe8,
            OpKind::MulS {
                dst_lo: x(3),
                dst_hi: Some(x(0)),
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = i64::MIN as u64;
        regs.x[2] = 2;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], u64::MAX);
        assert_eq!(regs.x[3], 0);
    }

    #[test]
    fn rbit_w32_reverses_bits_and_zero_extends() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x2ff0);
        b.push_op(
            0x2ff0,
            OpKind::Rbit {
                dst: x(0),
                src: x(1),
                width: OpWidth::W32,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 0xaaaa_bbbb_cccc_dddd;
        regs.x[1] = 0xffff_ffff_0000_0001;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0x8000_0000);
    }

    #[test]
    fn sub_sets_no_borrow_carry_and_signed_overflow() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x3000);
        b.push_op(
            0x3000,
            OpKind::Sub {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 0x8000_0000_0000_0000;
        regs.x[2] = 1;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0x7fff_ffff_ffff_ffff);
        assert_eq!(regs.nzcv & 0xF000_0000, 0x3000_0000, "C and V set");
    }

    #[test]
    fn adc_reads_aarch64_carry_and_sets_flags() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x3400);
        b.push_op(
            0x3400,
            OpKind::Adc {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = u64::MAX;
        regs.x[2] = 0;
        regs.nzcv = 0x2000_0000;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0);
        assert_eq!(regs.nzcv & 0xF000_0000, 0x6000_0000, "Z and C set");
    }

    #[test]
    fn sbc_inverts_aarch64_carry_for_borrow_and_sets_flags() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x3800);
        b.push_op(
            0x3800,
            OpKind::Sbb {
                dst: x(0),
                src1: x(1),
                src2: SrcOperand::Reg(x(2)),
                width: OpWidth::W64,
                flags: FlagUpdate::All,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 0;
        regs.x[2] = 1;
        regs.nzcv = 0;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], u64::MAX - 1);
        assert_eq!(regs.nzcv & 0xF000_0000, 0x8000_0000, "N set and C clear");
    }

    #[test]
    fn test_condition_reads_stored_nzcv() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x4000);
        b.push_op(
            0x4000,
            OpKind::TestCondition {
                dst: x(0),
                cond: Condition::Uge,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut regs = Aarch64GuestRegs::default();
        regs.nzcv = 0x2000_0000;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 1);

        regs.x[0] = 99;
        regs.nzcv = 0;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 0);
    }

    #[test]
    fn cond_branch_through_virtual_temp_selects_target() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x5000);
        let taken = b.create_block(0x5010);
        let not_taken = b.create_block(0x5020);
        let cond = b.alloc_vreg();

        b.push_op(
            0x5000,
            OpKind::TestCondition {
                dst: cond,
                cond: Condition::Eq,
            },
        );
        b.set_terminator(Terminator::CondBranch {
            cond,
            true_target: taken,
            false_target: not_taken,
        });

        b.switch_to_block(taken);
        b.push_op(
            0x5010,
            OpKind::Mov {
                dst: x(0),
                src: SrcOperand::Imm(1),
                width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        b.switch_to_block(not_taken);
        b.push_op(
            0x5020,
            OpKind::Mov {
                dst: x(0),
                src: SrcOperand::Imm(2),
                width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let func = b.finish();
        let mut regs = Aarch64GuestRegs::default();
        regs.nzcv = 0x4000_0000;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 1);
        assert_eq!(regs.pc, 0x5014);

        regs.x[0] = 0;
        regs.nzcv = 0;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[0], 2);
        assert_eq!(regs.pc, 0x5024);
    }

    // ---- New Track 1 tests ----

    #[test]
    fn load_and_load_pair_fault_bail_preserve_destinations() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x6000);
        b.push_op(
            0x6000,
            OpKind::LoadPair {
                dst1: x(0),
                dst2: x(2),
                addr: Address::Direct(x(1)),
                width: MemWidth::B8,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });
        let func = b.finish();

        let mut mem = TestMem::default();
        mem.bytes[8..16].copy_from_slice(&0x1111_2222_3333_4444u64.to_le_bytes());
        mem.fail_addr = 16; // fail second word of LDP
        let mut regs = Aarch64GuestRegs::default();
        install_test_mem(&mut regs, &mut mem);
        regs.x[0] = 0xaaaa;
        regs.x[1] = 8;
        regs.x[2] = 0xbbbb;
        run_func(&func, &mut regs);

        assert_eq!(
            regs.x[0], 0xaaaa,
            "dst1 must not commit on second-word fault"
        );
        assert_eq!(
            regs.x[2], 0xbbbb,
            "dst2 must not commit on second-word fault"
        );
        assert_eq!(regs.pc, 0x6000, "must exit at faulting PC");
        assert_ne!(regs.exit_flags & Aarch64GuestRegs::EXIT_VALID, 0);
    }

    #[test]
    fn pc_rel_literal_load_uses_op_guest_pc() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x10);
        b.push_op(
            0x10,
            OpKind::Load {
                dst: x(0),
                addr: Address::PcRel {
                    offset: 8,
                    disp_size: DispSize::Auto,
                    base: None,
                },
                width: MemWidth::B8,
                sign: SignExtend::Zero,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut mem = TestMem::default();
        mem.bytes[0x18..0x20].copy_from_slice(&0xdead_beef_cafe_babe_u64.to_le_bytes());
        let mut regs = Aarch64GuestRegs::default();
        install_test_mem(&mut regs, &mut mem);
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], 0xdead_beef_cafe_babe);
    }

    #[test]
    fn atomic_rmw_cas_and_casp_execute_via_helpers() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x7000);
        b.push_op(
            0x7000,
            OpKind::AtomicRmw {
                dst: x(0),
                addr: Address::Direct(x(1)),
                src: x(2),
                op: AtomicOp::Add,
                width: MemWidth::B8,
                order: MemoryOrder::AcqRel,
            },
        );
        b.push_op(
            0x7004,
            OpKind::Cas {
                dst: x(3),
                success: x(4),
                addr: Address::Direct(x(1)),
                expected: x(5),
                new_val: x(6),
                width: MemWidth::B8,
                order: MemoryOrder::AcqRel,
            },
        );
        b.push_op(
            0x7008,
            OpKind::CasPair {
                dst_lo: x(7),
                dst_hi: x(8),
                success: x(9),
                addr: Address::Direct(x(10)),
                expected_lo: x(11),
                expected_hi: x(12),
                new_lo: x(13),
                new_hi: x(14),
                order: MemoryOrder::AcqRel,
                failure_order: MemoryOrder::Acquire,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut mem = TestMem::default();
        mem.bytes[8..16].copy_from_slice(&100u64.to_le_bytes());
        mem.bytes[16..24].copy_from_slice(&0x11u64.to_le_bytes());
        mem.bytes[24..32].copy_from_slice(&0x22u64.to_le_bytes());
        let mut regs = Aarch64GuestRegs::default();
        install_test_mem(&mut regs, &mut mem);
        regs.x[1] = 8;
        regs.x[2] = 25;
        regs.x[5] = 125;
        regs.x[6] = 999;
        regs.x[10] = 16;
        regs.x[11] = 0x11;
        regs.x[12] = 0x22;
        regs.x[13] = 0x33;
        regs.x[14] = 0x44;
        run_func_cfg(&b.finish(), &mut regs, |l| l.set_atomic_helpers(true));

        assert_eq!(regs.x[0], 100);
        assert_eq!(regs.x[3], 125);
        assert_eq!(regs.x[4], 1);
        assert_eq!(
            u64::from_le_bytes(mem.bytes[8..16].try_into().unwrap()),
            999
        );
        assert_eq!(regs.x[7], 0x11);
        assert_eq!(regs.x[8], 0x22);
        assert_eq!(regs.x[9], 1);
        assert_eq!(
            u64::from_le_bytes(mem.bytes[16..24].try_into().unwrap()),
            0x33
        );
        assert_eq!(
            u64::from_le_bytes(mem.bytes[24..32].try_into().unwrap()),
            0x44
        );
    }

    #[test]
    fn scalar_alu_extensions_cmove_popcnt_ctz_rol_crc32c_sysreg() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x8000);
        b.push_op(
            0x8000,
            OpKind::Popcnt {
                dst: x(0),
                src: x(1),
                width: OpWidth::W64,
            },
        );
        b.push_op(
            0x8004,
            OpKind::Ctz {
                dst: x(2),
                src: x(1),
                width: OpWidth::W64,
            },
        );
        b.push_op(
            0x8008,
            OpKind::Rol {
                dst: x(3),
                src: x(1),
                amount: SrcOperand::Imm(4),
                width: OpWidth::W32,
                flags: FlagUpdate::None,
            },
        );
        b.push_op(
            0x800c,
            OpKind::Crc32C {
                dst: x(4),
                crc: x(5),
                data: x(6),
                data_width: OpWidth::W32,
            },
        );
        b.push_op(
            0x8010,
            OpKind::CMove {
                dst: x(7),
                src: x(8),
                cond: Condition::Eq,
                width: OpWidth::W64,
            },
        );
        b.push_op(
            0x8014,
            OpKind::ReadSysReg {
                dst: x(9),
                reg: (3 << 14) | (3 << 11) | (4 << 7) | (2 << 3), // NZCV
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 0x1020_3040_5060_7080;
        regs.x[5] = 0xffff_ffff;
        regs.x[6] = 0x0102_0304;
        regs.x[7] = 0x1111;
        regs.x[8] = 0x2222;
        regs.nzcv = 0x4000_0000; // Z=1 -> Eq true
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.x[0], u64::from(0x1020_3040_5060_7080_u64.count_ones()));
        assert_eq!(regs.x[2], 7);
        assert_eq!(regs.x[3], u64::from(0x5060_7080_u32.rotate_left(4)));
        let mut expected_crc = 0xffff_ffffu32;
        let mut d = 0x0102_0304u32;
        for _ in 0..32 {
            let bit = (expected_crc ^ d) & 1;
            expected_crc >>= 1;
            d >>= 1;
            if bit != 0 {
                expected_crc ^= 0x82f6_3b78;
            }
        }
        assert_eq!(regs.x[4], u64::from(expected_crc));
        assert_eq!(regs.x[7], 0x2222);
        assert_eq!(regs.x[9], 0x4000_0000);
    }

    #[test]
    fn scalar_fp_honors_fpcr_rounding_and_fpsr_flags() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0x9000);
        b.push_op(
            0x9000,
            OpKind::FDiv {
                dst: v(0),
                src1: v(1),
                src2: v(2),
                precision: FpPrecision::F64,
            },
        );
        b.push_op(
            0x9004,
            OpKind::FFma {
                dst: v(3),
                src1: v(1),
                src2: v(4),
                src3: v(5),
                precision: FpPrecision::F64,
            },
        );
        b.push_op(
            0x9008,
            OpKind::FCmp {
                src1: v(1),
                src2: v(2),
                precision: FpPrecision::F64,
            },
        );
        b.push_op(
            0x900c,
            OpKind::FpToInt {
                dst: x(0),
                src: v(6),
                fp_precision: FpPrecision::F64,
                int_width: OpWidth::W32,
                signed: true,
                round: FpRoundMode::RoundTowardZero,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        install_fp_simd_helpers(&mut regs);
        regs.fpcr = 2 << 22; // RM (round toward -inf)
        regs.v[0] = u64::MAX;
        regs.v[1] = u64::MAX; // verify upper 64 bits cleared!
        regs.v[2] = (1.0f64).to_bits(); // v1
        regs.v[4] = (3.0f64).to_bits(); // v2
        regs.v[8] = (2.0f64).to_bits(); // v4
        regs.v[10] = (5.0f64).to_bits(); // v5
        regs.v[12] = f64::INFINITY.to_bits(); // v6 -> saturates to i32::MAX
        run_func(&b.finish(), &mut regs);

        // 1.0 / 3.0 rounded toward -inf is strictly smaller than nearest-even 1.0/3.0
        assert_eq!(regs.v[0], 0x3fd5_5555_5555_5555);
        assert_eq!(regs.v[1], 0, "scalar FP write must zero upper 64 bits");
        assert_eq!(f64::from_bits(regs.v[6]), 7.0);
        assert_eq!(regs.nzcv & 0xF000_0000, 0x8000_0000, "1.0 < 3.0 -> N=1");
        assert_eq!(regs.x[0], i32::MAX as u64);
        assert_ne!(regs.fpsr & (1 << 4), 0, "IXC set by 1/3");
        assert_ne!(regs.fpsr & 1, 0, "IOC set by inf->i32 saturation");
    }

    #[test]
    fn neon_sse2_and_helper_ops_match_aarch64_semantics() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0xa000);
        // Inline SSE2 VAdd I32x4
        b.push_op(
            0xa000,
            OpKind::VAdd {
                dst: v(0),
                src1: v(1),
                src2: v(2),
                elem: VecElementType::I32,
                lanes: 4,
            },
        );
        // Inline VBitSelect V64 (clears upper 64 bits)
        b.push_op(
            0xa004,
            OpKind::VBitSelect {
                dst: v(3),
                mask: v(4),
                src_true: v(1),
                src_false: v(2),
                width: VecWidth::V64,
            },
        );
        // Helper-backed ArmSimdSaturating SQADD I8x16 setting FPSR.QC
        b.push_op(
            0xa008,
            OpKind::ArmSimdSaturating(ArmSimdSaturatingOp {
                dst: v(5),
                src1: v(6),
                src2: Some(v(7)),
                elem: VecElementType::I8,
                kind: ArmSimdSaturatingKind::Add,
                signed: true,
                form: ArmSimdSaturatingForm::Vector128,
            }),
        );
        // Helper-backed ArmSimdLong SADDL I8->I16 + ArmSimdNarrow SQXTN
        b.push_op(
            0xa00c,
            OpKind::ArmSimdLong(ArmSimdLongOp {
                dst: v(8),
                src1: v(6),
                src2: Some(v(7)),
                elem: VecElementType::I8,
                kind: ArmSimdLongKind::Add,
                signed: true,
                part: ArmSimdPart::LowerHalf,
            }),
        );
        b.push_op(
            0xa010,
            OpKind::ArmSimdNarrow(ArmSimdNarrowOp {
                dst: v(9),
                src1: v(8),
                src2: None,
                elem: VecElementType::I8,
                kind: ArmSimdNarrowKind::Extract {
                    mode: ArmSimdNarrowMode::SignedSaturate,
                },
                part: ArmSimdPart::LowerHalf,
            }),
        );
        // Helper-backed VPermute2 Zip1 + VReduce Add + VCmp
        b.push_op(
            0xa014,
            OpKind::VPermute2 {
                dst: v(10),
                src1: v(1),
                src2: v(2),
                elem: VecElementType::I32,
                lanes: 4,
                kind: VecPermuteKind::Zip1,
            },
        );
        b.push_op(
            0xa018,
            OpKind::VReduce {
                dst: v(11),
                src: v(0),
                elem: VecElementType::I32,
                lanes: 4,
                op: VecReduceOp::Add,
            },
        );
        b.push_op(
            0xa01c,
            OpKind::VCmp {
                dst: v(12),
                src1: v(1),
                src2: v(2),
                cond: VecCmpCond::Lt,
                elem: VecElementType::I32,
                lanes: 4,
            },
        );
        b.push_op(
            0xa020,
            OpKind::VUnary {
                dst: v(13),
                src: v(1),
                elem: VecElementType::I8,
                lanes: 16,
                op: VecUnaryOp::Cnt,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let mut regs = Aarch64GuestRegs::default();
        install_fp_simd_helpers(&mut regs);
        // V1 = [1, 2, 3, 4], V2 = [10, 20, 30, 40]
        regs.v[2] = 1 | (2u64 << 32);
        regs.v[3] = 3 | (4u64 << 32);
        regs.v[4] = 10 | (20u64 << 32);
        regs.v[5] = 30 | (40u64 << 32);
        regs.v[7] = u64::MAX; // V3 upper should be cleared by VBitSelect V64
        regs.v[8] = 0x0000_0000_ffff_ffff; // V4 mask: low 32 bits from V1, next 32 from V2
        regs.v[12] = 0x7f7f_7f7f_7f7f_7f7f; // V6 = 127s
        regs.v[13] = 0x7f7f_7f7f_7f7f_7f7f;
        regs.v[14] = 0x0101_0101_0101_0101; // V7 = 1s -> 127+1 saturates to 127 & sets QC!
        regs.v[15] = 0x0101_0101_0101_0101;
        run_func(&b.finish(), &mut regs);

        assert_eq!(regs.v[0], 11 | (22u64 << 32));
        assert_eq!(regs.v[1], 33 | (44u64 << 32));
        assert_eq!(regs.v[6], 1 | (20u64 << 32));
        assert_eq!(regs.v[7], 0);
        assert_eq!(regs.v[10], 0x7f7f_7f7f_7f7f_7f7f);
        assert_eq!(regs.v[11], 0x7f7f_7f7f_7f7f_7f7f);
        assert_ne!(regs.fpsr & u64::from(ARM_FPSR_QC), 0, "QC must be set");
        // V8 = [128i16; 8] = 0x0080 repeated
        assert_eq!(regs.v[16], 0x0080_0080_0080_0080);
        assert_eq!(regs.v[17], 0x0080_0080_0080_0080);
        // V9 = SQXTN(128i16) = 0x7f repeated in low 64 bits, upper 64 zero
        assert_eq!(regs.v[18], 0x7f7f_7f7f_7f7f_7f7f);
        assert_eq!(regs.v[19], 0);
        // V10 = ZIP1([1,2,3,4], [10,20,30,40]) = [1, 10, 2, 20]
        assert_eq!(regs.v[20], 1 | (10u64 << 32));
        assert_eq!(regs.v[21], 2 | (20u64 << 32));
        // V11 = ADDV([11, 22, 33, 44]) = 110
        assert_eq!(regs.v[22], 110);
        assert_eq!(regs.v[23], 0);
        // V12 = (1<10, 2<20, 3<30, 4<40) = all 1s
        assert_eq!(regs.v[24], u64::MAX);
        assert_eq!(regs.v[25], u64::MAX);
        // V13 = CNT([1,0,0,0, 2,0,0,0, 3,0,0,0, 4,0,0,0]) = [1,0,0,0, 1,0,0,0, 2,0,0,0, 1,0,0,0]
        assert_eq!(regs.v[26], 1 | (1u64 << 32));
        assert_eq!(regs.v[27], 2 | (1u64 << 32));
    }

    #[test]
    fn switch_and_clean_trap_exit_without_ud2() {
        let mut b = FunctionBuilder::new(FunctionId(0), 0xb000);
        let c0 = b.create_block(0xb010);
        let c1 = b.create_block(0xb020);
        let def = b.create_block(0xb030);

        b.set_terminator(Terminator::Switch {
            index: x(0),
            targets: vec![c0, c1],
            default: def,
        });
        b.switch_to_block(c0);
        b.push_op(
            0xb010,
            OpKind::Mov {
                dst: x(1),
                src: SrcOperand::Imm(100),
                width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        b.switch_to_block(c1);
        b.push_op(
            0xb020,
            OpKind::Mov {
                dst: x(1),
                src: SrcOperand::Imm(200),
                width: OpWidth::W64,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        b.switch_to_block(def);
        b.set_terminator(Terminator::Trap {
            kind: TrapKind::Breakpoint,
        });

        let func = b.finish();
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 1;
        run_func(&func, &mut regs);
        assert_eq!(regs.x[1], 200);
        assert_eq!(regs.pc, 0xb024);

        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 99;
        run_func(&func, &mut regs);
        assert_eq!(regs.pc, 0xb030, "Trap must exit cleanly without SIGILL");
        assert_ne!(regs.exit_flags & Aarch64GuestRegs::EXIT_VALID, 0);
    }

    #[test]
    fn fast_tlb_hits_and_misses_with_deferred_slow_paths() {
        use crate::smir::lower::{A64_FAST_TLB_MASK, A64_FAST_TLB_SIZE, A64FastTlbEntry};
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[repr(C)]
        struct MemCtx {
            ram: Vec<u8>,
            slow_loads: AtomicUsize,
            slow_stores: AtomicUsize,
            read_tlb: Box<[A64FastTlbEntry; A64_FAST_TLB_SIZE]>,
            write_tlb: Box<[A64FastTlbEntry; A64_FAST_TLB_SIZE]>,
        }

        unsafe extern "C" fn load_fn(
            ctx: *mut core::ffi::c_void,
            addr: u64,
            size: u64,
            signed: u64,
        ) -> crate::smir::lower::A64LoadRet {
            let m = unsafe { &mut *(ctx as *mut MemCtx) };
            m.slow_loads.fetch_add(1, Ordering::Relaxed);
            let off = addr as usize;
            let sz = size as usize;
            if off + sz > m.ram.len() {
                return crate::smir::lower::A64LoadRet { value: 0, ok: 0 };
            }
            let mut val = 0u64;
            for i in 0..sz {
                val |= u64::from(m.ram[off + i]) << (i * 8);
            }
            if signed != 0 && sz < 8 {
                let shift = (8 - sz) * 8;
                val = ((val << shift) as i64 >> shift) as u64;
            }
            // Populate read TLB for the page on miss.
            let vpage = addr & !0xfff;
            let slot = ((addr >> 12) & A64_FAST_TLB_MASK) as usize;
            let host_page = unsafe { m.ram.as_mut_ptr().add(vpage as usize) } as u64;
            m.read_tlb[slot] = A64FastTlbEntry {
                vpage_tag: vpage,
                host_addend: host_page.wrapping_sub(vpage),
            };
            crate::smir::lower::A64LoadRet { value: val, ok: 1 }
        }

        unsafe extern "C" fn store_fn(
            ctx: *mut core::ffi::c_void,
            addr: u64,
            val: u64,
            size: u64,
        ) -> u64 {
            let m = unsafe { &mut *(ctx as *mut MemCtx) };
            m.slow_stores.fetch_add(1, Ordering::Relaxed);
            let off = addr as usize;
            let sz = size as usize;
            if off + sz > m.ram.len() {
                return 0;
            }
            for i in 0..sz {
                m.ram[off + i] = (val >> (i * 8)) as u8;
            }
            let vpage = addr & !0xfff;
            let slot = ((addr >> 12) & A64_FAST_TLB_MASK) as usize;
            let host_page = unsafe { m.ram.as_mut_ptr().add(vpage as usize) } as u64;
            m.write_tlb[slot] = A64FastTlbEntry {
                vpage_tag: vpage,
                host_addend: host_page.wrapping_sub(vpage),
            };
            1
        }

        // Loop: sum 16 u64s from [x1 + x2*8] into x0, store running sum to [x3 + x2*8].
        let mut b = FunctionBuilder::new(FunctionId(0), 0x1000);
        let loop_bb = b.current_block();
        let exit_bb = b.create_block(0x1040);

        b.push_op(
            0x1000,
            OpKind::Load {
                dst: x(4),
                addr: Address::BaseIndexScale {
                    base: Some(x(1)),
                    index: x(2),
                    scale: 8,
                    disp: 0,
                    disp_size: crate::smir::ir::types::DispSize::Auto,
                },
                width: MemWidth::B8,
                sign: SignExtend::Zero,
            },
        );
        b.push_op(
            0x1004,
            OpKind::Add {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Reg(x(4)),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.push_op(
            0x1008,
            OpKind::Store {
                src: x(0),
                addr: Address::BaseIndexScale {
                    base: Some(x(3)),
                    index: x(2),
                    scale: 8,
                    disp: 0,
                    disp_size: crate::smir::ir::types::DispSize::Auto,
                },
                width: MemWidth::B8,
            },
        );
        b.push_op(
            0x100c,
            OpKind::Add {
                dst: x(2),
                src1: x(2),
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.push_op(
            0x1010,
            OpKind::Cmp {
                src1: x(2),
                src2: SrcOperand::Imm(16),
                width: OpWidth::W64,
            },
        );
        b.push_op(
            0x1014,
            OpKind::TestCondition {
                dst: VReg::virt(0),
                cond: Condition::Ult,
            },
        );
        b.set_terminator(Terminator::CondBranch {
            cond: VReg::virt(0),
            true_target: loop_bb,
            false_target: exit_bb,
        });

        b.switch_to_block(exit_bb);
        b.set_terminator(Terminator::Return { values: vec![] });

        let func = b.finish();
        let mut lowerer = Aarch64X86_64Lowerer::new();
        lowerer.set_fast_tlb(true);
        lowerer.set_hot_gpr_cache(true);
        lowerer.set_native_exits(HashMap::from([(exit_bb, 0x1040)]));
        lowerer.set_native_exit_edges(HashMap::from([((loop_bb, loop_bb), 0x1000)]));
        lowerer.set_budgeted_native_exit_edges(true);
        lowerer.set_block_insn_counts(HashMap::from([(loop_bb, 7)]));
        lowerer.set_retirement_budget_checks(true);
        let res = lowerer.lower_function(&func).expect("lower fast tlb loop");
        let code = lowerer.finalize().expect("finalize");
        let exec = crate::smir::lower::runtime::ExecMem::new(&code).expect("execmem");

        let mut ctx = MemCtx {
            ram: vec![0u8; 0x4000],
            slow_loads: AtomicUsize::new(0),
            slow_stores: AtomicUsize::new(0),
            read_tlb: Box::new([A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE]),
            write_tlb: Box::new([A64FastTlbEntry::INVALID; A64_FAST_TLB_SIZE]),
        };
        for i in 0u64..16 {
            let off = 0x1000 + (i as usize) * 8;
            ctx.ram[off..off + 8].copy_from_slice(&((i + 1) * 3).to_le_bytes());
        }

        let mut regs = Aarch64GuestRegs::default();
        regs.x[1] = 0x1000;
        regs.x[3] = 0x2000;
        regs.ctx = (&mut ctx as *mut MemCtx) as u64;
        regs.load_fn = load_fn as usize as u64;
        regs.store_fn = store_fn as usize as u64;
        regs.read_tlb_ptr = ctx.read_tlb.as_mut_ptr() as u64;
        regs.write_tlb_ptr = ctx.write_tlb.as_mut_ptr() as u64;
        regs.loop_budget = 64;
        regs.retirement_budget = 1000;

        exec.run_aarch64(res.entry_offset, &mut regs);

        assert_eq!(regs.x[0], (1u64..=16).map(|i| i * 3).sum::<u64>());
        assert_eq!(regs.x[2], 16);
        assert_eq!(regs.pc, 0x1040);
        assert_eq!(regs.retired_count, 16 * 7);
        assert_eq!(regs.exit_reason, Aarch64GuestRegs::EXIT_REASON_FRONTIER);
        // Only the very first load & store missed the fast TLB; the remaining 15 hit inline!
        assert_eq!(ctx.slow_loads.load(Ordering::Relaxed), 1);
        assert_eq!(ctx.slow_stores.load(Ordering::Relaxed), 1);
        let last_written = u64::from_le_bytes(
            ctx.ram[0x2000 + 15 * 8..0x2000 + 16 * 8]
                .try_into()
                .unwrap(),
        );
        assert_eq!(last_written, regs.x[0]);

        // Also test budget expiry mid-loop (retirement_budget = 21 -> stops after 3 iterations).
        let mut regs2 = Aarch64GuestRegs::default();
        regs2.x[1] = 0x1000;
        regs2.x[3] = 0x2000;
        regs2.ctx = (&mut ctx as *mut MemCtx) as u64;
        regs2.load_fn = load_fn as usize as u64;
        regs2.store_fn = store_fn as usize as u64;
        regs2.read_tlb_ptr = ctx.read_tlb.as_mut_ptr() as u64;
        regs2.write_tlb_ptr = ctx.write_tlb.as_mut_ptr() as u64;
        regs2.loop_budget = 64;
        regs2.retirement_budget = 21;
        exec.run_aarch64(res.entry_offset, &mut regs2);
        assert_eq!(regs2.x[2], 3);
        assert_eq!(regs2.retired_count, 21);
        assert_eq!(regs2.pc, 0x1000);
        assert_eq!(regs2.exit_reason, Aarch64GuestRegs::EXIT_REASON_BUDGET);
    }

    #[test]
    fn insn_fallback_flushes_and_reloads_cached_gprs_and_routes_outcomes() {
        use crate::smir::lower::A64FallbackBlock;

        unsafe extern "C" fn fallback_fn(
            state: *mut Aarch64GuestRegs,
            guest_pc: u64,
            next_pc: u64,
            alt_pc: u64,
            has_alt: u64,
        ) -> u64 {
            let s = unsafe { &mut *state };
            s.retired_count += 1;
            match s.x[0] {
                10 => {
                    // Mutate cached X0 and take next_target (return 1).
                    s.x[0] = s.x[0].wrapping_add(100);
                    s.pc = next_pc;
                    1
                }
                20 if has_alt != 0 => {
                    // Mutate cached X0 and take alt_target (return 2).
                    s.x[0] = s.x[0].wrapping_add(200);
                    s.pc = alt_pc;
                    2
                }
                _ => {
                    // Bail out at custom PC (return 0).
                    s.pc = guest_pc + 0x100;
                    0
                }
            }
        }

        let mut b = FunctionBuilder::new(FunctionId(0), 0x2000);
        let entry = b.current_block();
        let fb_bb = b.create_block(0x2004);
        let next_bb = b.create_block(0x2008);
        let alt_bb = b.create_block(0x200c);
        let exit_bb = b.create_block(0x2020);

        // Touch X0 multiple times so it is guaranteed pinned in the hot GPR cache!
        b.push_op(
            0x2000,
            OpKind::Add {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Imm(1),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Branch { target: fb_bb });

        b.switch_to_block(fb_bb);
        b.set_terminator(Terminator::Branch { target: next_bb });

        b.switch_to_block(next_bb);
        b.push_op(
            0x2008,
            OpKind::Add {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Imm(5),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Branch { target: exit_bb });

        b.switch_to_block(alt_bb);
        b.push_op(
            0x200c,
            OpKind::Add {
                dst: x(0),
                src1: x(0),
                src2: SrcOperand::Imm(7),
                width: OpWidth::W64,
                flags: FlagUpdate::None,
            },
        );
        b.set_terminator(Terminator::Branch { target: exit_bb });

        b.switch_to_block(exit_bb);
        b.set_terminator(Terminator::Return { values: vec![] });

        let func = b.finish();
        let mut lowerer = Aarch64X86_64Lowerer::new();
        lowerer.set_hot_gpr_cache(true);
        lowerer.set_native_exits(HashMap::from([(exit_bb, 0x2020)]));
        lowerer.set_fallback_blocks(HashMap::from([(
            fb_bb,
            A64FallbackBlock {
                guest_pc: 0x2004,
                next_pc: 0x2008,
                next_target: next_bb,
                alt_target: Some((0x200c, alt_bb)),
            },
        )]));
        lowerer.set_block_insn_counts(HashMap::from([(entry, 1), (next_bb, 1), (alt_bb, 1)]));
        let res = lowerer.lower_function(&func).expect("lower fallback");
        let code = lowerer.finalize().expect("finalize");
        let exec = crate::smir::lower::runtime::ExecMem::new(&code).expect("execmem");
        // Case 1: entry X0=9 -> +1 = 10 -> fallback returns 1 (+100=110) -> next_bb (+5=115)
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 9;
        regs.insn_fallback_fn = fallback_fn as usize as u64;
        exec.run_aarch64(res.entry_offset, &mut regs);
        assert_eq!(regs.x[0], 115);
        assert_eq!(regs.pc, 0x2020);
        assert_eq!(regs.retired_count, 3);
        assert_eq!(regs.exit_reason, Aarch64GuestRegs::EXIT_REASON_FRONTIER);

        // Case 2: entry X0=19 -> +1 = 20 -> fallback returns 2 (+200=220) -> alt_bb (+7=227)
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 19;
        regs.insn_fallback_fn = fallback_fn as usize as u64;
        exec.run_aarch64(res.entry_offset, &mut regs);
        assert_eq!(regs.x[0], 227);
        assert_eq!(regs.pc, 0x2020);
        assert_eq!(regs.retired_count, 3);

        // Case 3: entry X0=29 -> +1 = 30 -> fallback returns 0 (bail to 0x2104)
        let mut regs = Aarch64GuestRegs::default();
        regs.x[0] = 29;
        regs.insn_fallback_fn = fallback_fn as usize as u64;
        exec.run_aarch64(res.entry_offset, &mut regs);
        assert_eq!(regs.x[0], 30);
        assert_eq!(regs.pc, 0x2104);
        assert_eq!(regs.retired_count, 2);
        assert_eq!(
            regs.exit_reason,
            Aarch64GuestRegs::EXIT_REASON_FALLBACK_BAIL
        );
    }

    #[test]
    fn inline_sse2_vmul_vmin_vmax_vcmp_vshift_match_semantics() {
        use crate::smir::ir::types::{VecCmpCond, VecElementType};

        let mut b = FunctionBuilder::new(FunctionId(0), 0x3000);
        // V2 = VMul i16x8(V0, V1)
        b.push_op(
            0x3000,
            OpKind::VMul {
                dst: v(2),
                src1: v(0),
                src2: v(1),
                elem: VecElementType::I16,
                lanes: 8,
            },
        );
        // V3 = VMax i16x4(V0, V1) (64-bit -> clears upper 64 bits!)
        b.push_op(
            0x3004,
            OpKind::VMax {
                dst: v(3),
                src1: v(0),
                src2: v(1),
                elem: VecElementType::I16,
                lanes: 4,
            },
        );
        // V4 = VMin u8x16(V0, V1)
        b.push_op(
            0x3008,
            OpKind::VMin {
                dst: v(4),
                src1: v(0),
                src2: v(1),
                elem: VecElementType::I8,
                lanes: 16,
                signed: false,
            },
        );
        // V5 = VCmp Eq i32x4(V0, V1)
        b.push_op(
            0x300c,
            OpKind::VCmp {
                dst: v(5),
                src1: v(0),
                src2: v(1),
                cond: VecCmpCond::Eq,
                elem: VecElementType::I32,
                lanes: 4,
            },
        );
        // V6 = VCmp Lt i16x8(V0, V1) (signed)
        b.push_op(
            0x3010,
            OpKind::VCmp {
                dst: v(6),
                src1: v(0),
                src2: v(1),
                cond: VecCmpCond::Lt,
                elem: VecElementType::I16,
                lanes: 8,
            },
        );
        // V7 = VShift Asr i32x4(V0, 4)
        b.push_op(
            0x3014,
            OpKind::VShift {
                dst: v(7),
                src: v(0),
                amount: SrcOperand::Imm(4),
                shift: ShiftOp::Asr,
                elem: VecElementType::I32,
                lanes: 4,
            },
        );
        // V8 = VShift Lsl i64x2(V1, 8)
        b.push_op(
            0x3018,
            OpKind::VShift {
                dst: v(8),
                src: v(1),
                amount: SrcOperand::Imm(8),
                shift: ShiftOp::Lsl,
                elem: VecElementType::I64,
                lanes: 2,
            },
        );
        b.set_terminator(Terminator::Return { values: vec![] });

        let func = b.finish();
        // Notice: NO simd_op_fn set — proves every single op executes inline SSE2!
        let mut regs = Aarch64GuestRegs::default();
        // V0 = i16 lanes [-2, 3, 5, -10, 100, 200, 300, 400]
        let a: [i16; 8] = [-2, 3, 5, -10, 100, 200, 300, 400];
        let c: [i16; 8] = [4, -5, 5, -10, 50, 250, 300, -1];
        let a_bytes: [u8; 16] = unsafe { core::mem::transmute(a) };
        let c_bytes: [u8; 16] = unsafe { core::mem::transmute(c) };
        regs.v[0] = u64::from_le_bytes(a_bytes[0..8].try_into().unwrap());
        regs.v[1] = u64::from_le_bytes(a_bytes[8..16].try_into().unwrap());
        regs.v[2] = u64::from_le_bytes(c_bytes[0..8].try_into().unwrap());
        regs.v[3] = u64::from_le_bytes(c_bytes[8..16].try_into().unwrap());
        regs.v[7] = u64::MAX; // pre-fill V3 high half to verify zero-clear on 64-bit VMax

        run_func(&func, &mut regs);

        let got_v = |idx: usize| -> [u8; 16] {
            let mut out = [0u8; 16];
            out[0..8].copy_from_slice(&regs.v[idx * 2].to_le_bytes());
            out[8..16].copy_from_slice(&regs.v[idx * 2 + 1].to_le_bytes());
            out
        };
        let v2: [i16; 8] = unsafe { core::mem::transmute(got_v(2)) };
        for i in 0..8 {
            assert_eq!(v2[i], a[i].wrapping_mul(c[i]), "VMul lane {i}");
        }
        let v3: [i16; 8] = unsafe { core::mem::transmute(got_v(3)) };
        for i in 0..4 {
            assert_eq!(v3[i], a[i].max(c[i]), "VMax lane {i}");
        }
        assert_eq!(regs.v[7], 0, "64-bit VMax must zero upper 64 bits");

        let v4 = got_v(4);
        for i in 0..16 {
            assert_eq!(v4[i], a_bytes[i].min(c_bytes[i]), "VMin u8 lane {i}");
        }
        let a32: [i32; 4] = unsafe { core::mem::transmute(a_bytes) };
        let c32: [i32; 4] = unsafe { core::mem::transmute(c_bytes) };
        let v5: [u32; 4] = unsafe { core::mem::transmute(got_v(5)) };
        for i in 0..4 {
            assert_eq!(v5[i], if a32[i] == c32[i] { u32::MAX } else { 0 });
        }
        let v6: [u16; 8] = unsafe { core::mem::transmute(got_v(6)) };
        for i in 0..8 {
            assert_eq!(v6[i], if a[i] < c[i] { u16::MAX } else { 0 });
        }
        let v7: [i32; 4] = unsafe { core::mem::transmute(got_v(7)) };
        for i in 0..4 {
            assert_eq!(v7[i], a32[i] >> 4);
        }
        assert_eq!(regs.v[16], regs.v[2] << 8);
        assert_eq!(regs.v[17], regs.v[3] << 8);
    }
}
