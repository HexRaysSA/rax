//! AArch64 guest blocks on AArch64 hosts.

use super::*;
use rax_smir::ir::LocalSlot;
use rax_smir::ir::types::LocalId;

fn arm_v(n: u8) -> VReg {
    VReg::Arch(ArchReg::Arm(ArmReg::V(n)))
}

#[test]
fn aarch64_clobber_gate_admits_fp_mixed_with_mem_helpers_and_rejects_hazards() {
    let fp_add = OpKind::FAdd {
        dst: arm_v(0),
        src1: arm_v(1),
        src2: arm_v(2),
        precision: FpPrecision::F64,
    };
    let load = OpKind::Load {
        dst: arm_x(0),
        addr: Address::Direct(arm_x(1)),
        width: MemWidth::B8,
        sign: SignExtend::Zero,
    };
    let vload = OpKind::VLoad {
        dst: arm_v(3),
        addr: Address::Direct(arm_x(2)),
        width: VecWidth::V128,
    };

    assert!(
        aarch64_gate(vec![fp_add.clone()], true),
        "pure FP blocks may use the FP trampoline"
    );
    assert!(
        aarch64_gate(vec![load.clone()], true),
        "integer memory-helper blocks stay eligible when memory JIT is enabled"
    );
    assert!(
        !aarch64_gate(vec![load.clone()], false),
        "memory ops still require the memory-helper gate"
    );
    assert!(
        aarch64_gate(vec![fp_add.clone(), load.clone()], true),
        "mixed FP + scalar mem-helper blocks spill V0-V31 and FPCR/FPSR safely"
    );
    assert!(
        aarch64_gate(vec![vload.clone()], true),
        "vector loads are admitted when memory helpers are enabled"
    );
    assert!(
        !aarch64_gate(vec![vload], false),
        "vector loads still require allow_mem"
    );
    assert!(
        !aarch64_gate(
            vec![OpKind::X86Cpuid {
                dst_eax: arm_x(0),
                dst_ebx: arm_x(2),
                dst_ecx: arm_x(1),
                dst_edx: arm_x(3),
                leaf: arm_x(0),
                subleaf: arm_x(1),
            }],
            false
        ),
        "x86-only is_jit_safe ops must be rejected by the AArch64 gate"
    );

    // Non-empty locals and phis must fail closed.
    let mut with_local = FunctionBuilder::new(FunctionId(0), 0x1000);
    with_local.push_op(0x1000, OpKind::Nop);
    with_local.set_terminator(Terminator::Return { values: Vec::new() });
    let mut func = with_local.finish();
    func.locals.push(LocalSlot {
        id: LocalId(0),
        size: 8,
        align: 8,
    });
    assert!(!is_aarch64_native_clobber_safe_excluding(
        &func,
        &std::collections::HashMap::new(),
        false,
    ));
    func.locals.clear();
    func.blocks[0].phis.push(PhiNode {
        dst: VReg::Virtual(VirtualId(0)),
        sources: vec![(BlockId(0), arm_x(0))],
    });
    assert!(!is_aarch64_native_clobber_safe_excluding(
        &func,
        &std::collections::HashMap::new(),
        false,
    ));

    let mut with_reserved_switch = FunctionBuilder::new(FunctionId(0), 0x1000);
    let target = with_reserved_switch.create_block(0x1004);
    with_reserved_switch.set_terminator(Terminator::Switch {
        index: arm_x(28),
        targets: vec![target],
        default: target,
    });
    with_reserved_switch.switch_to_block(target);
    with_reserved_switch.set_terminator(Terminator::Return { values: Vec::new() });
    assert!(!is_aarch64_native_clobber_safe_excluding(
        &with_reserved_switch.finish(),
        &std::collections::HashMap::new(),
        false,
    ));
}
