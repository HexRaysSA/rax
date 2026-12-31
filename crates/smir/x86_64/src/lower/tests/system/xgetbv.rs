//! XGETBV lowering: operands, exits, and the helper for ECX = 1.

use super::*;

const CR4_OSXSAVE: u64 = 1 << 18;

fn x86(register: X86Reg) -> VReg {
    VReg::Arch(ArchReg::X86(register))
}

fn xgetbv() -> OpKind {
    OpKind::X86XGetBv {
        dst_low: x86(X86Reg::Rax),
        dst_high: x86(X86Reg::Rdx),
        selector: x86(X86Reg::Rcx),
    }
}

#[test]
fn lower_xgetbv_requires_architectural_implicit_registers() {
    let code = lower_single_op(xgetbv());
    let xcr0_offset = (X86_GUEST_XCR0_OFFSET as u32).to_le_bytes();
    let helper_offset = (crate::X86_GUEST_XSAVE_FN_OFFSET as u32).to_le_bytes();
    assert!(
        code.windows(4).any(|bytes| bytes == xcr0_offset),
        "XGETBV must read the state-backed XCR0 slot"
    );
    assert!(
        code.windows(4).any(|bytes| bytes == helper_offset),
        "XGETBV(1) must call the helper that finds the components in use"
    );

    for malformed in [
        OpKind::X86XGetBv {
            dst_low: x86(X86Reg::R8),
            dst_high: x86(X86Reg::Rdx),
            selector: x86(X86Reg::Rcx),
        },
        OpKind::X86XGetBv {
            dst_low: x86(X86Reg::Rax),
            dst_high: x86(X86Reg::R9),
            selector: x86(X86Reg::Rcx),
        },
        OpKind::X86XGetBv {
            dst_low: x86(X86Reg::Rax),
            dst_high: x86(X86Reg::Rdx),
            selector: x86(X86Reg::R10),
        },
    ] {
        assert!(matches!(
            lower_single_op_err(malformed),
            LowerError::InvalidOperand { .. }
        ));
    }
}

#[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
#[test]
fn native_xgetbv_selects_guest_state_and_deopts_faults_precisely() {
    use crate::admission::{ExecMem, GuestRegs};
    use crate::lower::X86_XSAVE_TAG_XGETBV;

    unsafe extern "C" fn components_in_use(state: *mut GuestRegs, addr: u64, op_tag: u64) -> u64 {
        // SAFETY: native code passes the register file of the test, which
        // outlives the call.
        let regs = unsafe { &mut *state };
        if (addr, op_tag, regs.gpr[1]) != (0, X86_XSAVE_TAG_XGETBV, 1) {
            return 0;
        }
        let in_use = regs.xgetbv1 & regs.xcr0;
        regs.gpr[0] = u64::from(in_use as u32);
        regs.gpr[2] = in_use >> 32;
        1
    }

    let mut builder = FunctionBuilder::new(FunctionId(0), 0x1234_5678);
    builder.push_op(0x1234_5678, xgetbv());
    builder.set_terminator(Terminator::Return { values: vec![] });
    let mut lowerer = X86_64Lowerer::new();
    let lowered = lowerer
        .lower_function(&builder.finish())
        .expect("lower state-backed XGETBV");
    let exec = ExecMem::new(&lowerer.finalize().expect("finalize state-backed XGETBV"))
        .expect("map state-backed XGETBV");

    let flags = 0x2 | 0x8D5;
    let xcr0 = 0xFEDC_BA98_7654_3217;
    let xgetbv1 = 0x00F0_00F0_FFFF_00F5;
    let mut regs = GuestRegs {
        cr4: CR4_OSXSAVE,
        xcr0,
        xgetbv1,
        xsave_fn: components_in_use as *const () as u64,
        ..GuestRegs::default()
    };
    for (selector, expected) in [(0, xcr0), (1, xcr0 & xgetbv1)] {
        regs.gpr[0] = u64::MAX;
        regs.gpr[1] = selector;
        regs.gpr[2] = u64::MAX;
        regs.rflags = flags;
        regs.exit_pc = 0xAAAA_BBBB_CCCC_DDDD;
        exec.run(lowered.entry_offset, &mut regs);
        assert_eq!(regs.gpr[0], expected & 0xFFFF_FFFF, "ECX={selector}");
        assert_eq!(regs.gpr[2], expected >> 32, "ECX={selector}");
        assert_eq!(regs.gpr[1], selector, "XGETBV preserves RCX");
        assert_eq!(regs.rflags & 0x8D5, flags & 0x8D5, "ECX={selector}");
        assert_eq!(regs.exit_pc, 0xAAAA_BBBB_CCCC_DDDD, "ECX={selector}");
    }

    for (name, cr4, selector) in [
        ("OSXSAVE clear", 0, 0),
        ("invalid selector", CR4_OSXSAVE, 2),
        ("large low-32 selector", CR4_OSXSAVE, 0xFFFF_FFFF),
        ("no helper", CR4_OSXSAVE, 1),
    ] {
        let mut fault = GuestRegs {
            cr4,
            xcr0,
            xgetbv1,
            rflags: flags,
            ..GuestRegs::default()
        };
        fault.gpr[0] = 0x1111_2222_3333_4444;
        fault.gpr[1] = selector;
        fault.gpr[2] = 0x5555_6666_7777_8888;
        exec.run(lowered.entry_offset, &mut fault);
        assert_eq!(fault.exit_pc, 0x1234_5678, "{name}: precise restart PC");
        assert_eq!(fault.gpr[0], 0x1111_2222_3333_4444, "{name}: RAX");
        assert_eq!(fault.gpr[1], selector, "{name}: RCX");
        assert_eq!(fault.gpr[2], 0x5555_6666_7777_8888, "{name}: RDX");
        assert_eq!(fault.rflags & 0x8D5, flags & 0x8D5, "{name}: flags");
    }
}
