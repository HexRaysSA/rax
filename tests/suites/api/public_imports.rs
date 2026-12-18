//! Exercise public imports from a downstream crate.

use std::any::TypeId;

fn same_type<Legacy: ?Sized + 'static, Canonical: ?Sized + 'static>() {
    assert_eq!(TypeId::of::<Legacy>(), TypeId::of::<Canonical>());
}

#[test]
fn legacy_paths_refer_to_the_canonical_types() {
    same_type::<rax::arm::AArch64Cpu, rax::isa::arm::AArch64Cpu>();
    same_type::<rax::riscv::Xlen, rax::isa::riscv::Xlen>();
    same_type::<rax::arch::BootInfo, rax::machine::BootInfo>();
    same_type::<dyn rax::arch::Arch, dyn rax::machine::Machine>();
    same_type::<rax::cpu::CpuState, rax::vm::vcpu::CpuState>();
    same_type::<dyn rax::cpu::VCpu, dyn rax::vm::vcpu::VCpu>();
    same_type::<rax::vmm::Vmm, rax::vm::Vmm>();
    same_type::<rax::snapshot::Snapshot, rax::vm::snapshot::Snapshot>();
    same_type::<rax::timing::ClockMode, rax::vm::timing::ClockMode>();
    same_type::<rax::isa_oracle::OracleIsa, rax::oracle::OracleIsa>();
    same_type::<rax::smir::interp::SmirInterpreter, rax::smir::SmirInterpreter>();
}
