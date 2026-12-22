//! Exercise public imports from a downstream crate.

use std::any::TypeId;

#[cfg(feature = "smir-jit")]
#[test]
fn executable_memory_retains_its_public_drop_bound() {
    use rax::smir::lower::runtime::ExecMem;

    #[allow(drop_bounds)]
    fn require_drop<T: Drop>() {
        assert!(std::mem::needs_drop::<T>());
    }

    require_drop::<ExecMem>();
}

fn same_type<Legacy: ?Sized + 'static, Canonical: ?Sized + 'static>() {
    assert_eq!(TypeId::of::<Legacy>(), TypeId::of::<Canonical>());
}

#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn kvm_exports_keep_their_public_types() {
    use rax::backend::kvm::{self, x86_64};

    same_type::<kvm::KvmBackend, x86_64::KvmBackend>();
    same_type::<kvm::KvmVm, x86_64::KvmVm>();
    same_type::<kvm::KvmVcpu, x86_64::KvmVcpu>();
    same_type::<kvm::OwnedVcpuFd, x86_64::OwnedVcpuFd>();
}

#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "x86_64"))]
#[test]
fn intel_hvf_exports_keep_their_public_types() {
    use rax::backend::hvf::{self, x86_64};

    same_type::<hvf::HvfBackend, x86_64::HvfBackend>();
    same_type::<hvf::HvfVm, x86_64::HvfVm>();
    same_type::<hvf::HvfVcpu, x86_64::HvfVcpu>();
}

#[cfg(all(feature = "hvf", target_os = "macos", target_arch = "aarch64"))]
#[test]
fn apple_silicon_backend_preserves_arm64_imports() {
    use rax::backend::hvf::{aarch64, arm64};

    same_type::<arm64::HvfArm64Backend, aarch64::HvfArm64Backend>();
    same_type::<arm64::HvfArm64Vm, aarch64::HvfArm64Vm>();
    same_type::<arm64::HvfArm64Vcpu, aarch64::HvfArm64Vcpu>();
}

#[test]
fn aarch64_user_traps_keep_their_exception_classes() {
    use rax::backend::emulator::aarch64;
    use rax_backend_emulator::arm::aarch64 as adapter;

    same_type::<aarch64::A64UserTrap, adapter::A64UserTrap>();
    same_type::<aarch64::Aarch64Vcpu, adapter::Aarch64Vcpu>();
    assert_eq!(aarch64::A64_EC_UNKNOWN, 0x00);
    assert_eq!(aarch64::A64_EC_BKPT32, 0x38);
    assert_eq!(aarch64::A64_EC_BRK, 0x3C);
}

#[test]
fn vm_and_vcpu_imports_expose_the_shared_traits() {
    use rax::vm::{snapshot, vcpu};

    same_type::<dyn rax::backend::Vm, dyn rax_contracts::Vm>();
    same_type::<dyn vcpu::VCpu, dyn rax_contracts::VCpu>();
    same_type::<rax::host::board::Command, rax_contracts::board::Command>();
    same_type::<snapshot::BackendContexts, rax_contracts::backend_context::BackendContexts>();
    same_type::<rax::isa::x86_64::X86_64Config, rax_state::x86_64::X86_64Config>();
}

#[test]
fn arm_region_compilers_can_translate_explicit_predicates() {
    use rax::isa::arm::decoder::Condition as ArmCondition;
    use rax::smir::ir::types::Condition;
    use rax::smir::lift::aarch32::Aarch32Lifter;

    let predicate = Aarch32Lifter::branch_condition(ArmCondition::HI, 0x1000).unwrap();
    assert_eq!(predicate, Condition::Ugt);
    for condition in [ArmCondition::AL, ArmCondition::NV] {
        assert!(Aarch32Lifter::branch_condition(condition, 0x1000).is_err());
    }
}

#[test]
fn machine_configuration_keeps_the_public_imports() {
    use rax::config;

    same_type::<config::CheckpointConfig, rax_config::CheckpointConfig>();
    same_type::<config::BackendKind, rax_config::kinds::BackendKind>();
    same_type::<config::StorageConfig, rax_config::storage::StorageConfig>();
    same_type::<config::ImageAccess, rax_config::storage::ImageAccess>();
}

#[test]
fn cpu_capture_records_keep_their_vm_imports() {
    use rax::vm::{snapshot, vcpu};
    use rax_checkpoint::capture;

    same_type::<snapshot::CpuSnapshot, rax_state::snapshot::CpuSnapshot>();
    same_type::<vcpu::PreparedCheckpointCapture, capture::PreparedCheckpointCapture>();
}

#[test]
fn arm_coprocessors_share_the_checkpoint_register_types() {
    use rax::isa::arm::aarch32;
    use rax_model_arm::aarch32 as model;

    same_type::<aarch32::jazelle::JazelleState, model::jazelle::JazelleState>();
    same_type::<aarch32::xscale::XscaleState, model::xscale::XscaleState>();
}

#[test]
fn arm_profiles_share_the_floating_point_register_types() {
    use rax::isa::arm::aarch32::vfp;
    use rax_model_arm::common::vfp as model;

    same_type::<vfp::VfpState, model::VfpState>();
    same_type::<vfp::Fpscr, model::Fpscr>();
    same_type::<vfp::RoundingMode, model::RoundingMode>();
}

#[test]
fn arm_vcpus_keep_their_backend_import_paths() {
    use rax::backend::emulator::{aarch32, cortex_m};
    use rax_backend_emulator::arm;
    use rax_isa_arm::aarch32::adapter as a32;
    use rax_isa_arm::cortex_m::adapter as m_profile;

    same_type::<aarch32::Aarch32Vcpu, a32::Aarch32Vcpu>();
    same_type::<arm::aarch32::Aarch32Vcpu, a32::Aarch32Vcpu>();
    same_type::<cortex_m::CortexMVcpu, m_profile::CortexMVcpu>();
    same_type::<arm::cortex_m::CortexMVcpu, m_profile::CortexMVcpu>();
}

#[test]
fn resource_bindings_keep_the_snapshot_import_path() {
    use rax::vm::snapshot;
    use rax_checkpoint::resources;

    same_type::<snapshot::ResourceKey, resources::ResourceKey>();
    same_type::<snapshot::CheckpointResource, resources::CheckpointResource>();
    same_type::<snapshot::PreparedResources, resources::PreparedResources>();
    same_type::<snapshot::ResourcesSnapshot, resources::ResourcesSnapshot>();
}

#[test]
fn checkpoint_publication_keeps_the_vm_import_path() {
    use rax::vm::memory::checkpoint;

    same_type::<
        checkpoint::CheckpointPublication<'static>,
        rax_checkpoint::CheckpointPublication<'static>,
    >();
    same_type::<
        checkpoint::CpuPublication<'static, 'static>,
        rax_checkpoint::CpuPublication<'static, 'static>,
    >();
}

#[test]
fn arm_cpu_and_device_imports_share_the_interrupt_controller() {
    use rax::isa::arm::aarch64;
    use rax_devices::interrupt::gic;

    same_type::<aarch64::Gic, gic::Gic>();
    same_type::<aarch64::GicConfig, gic::GicConfig>();
    same_type::<aarch64::gic::checkpoint::GicCheckpoint, gic::checkpoint::GicCheckpoint>();
}

#[test]
fn process_mappings_share_page_sources_across_personalities() {
    use rax::user::mm;
    use rax_user_core::mm as shared;

    same_type::<mm::AddressSpace, shared::AddressSpace>();
    same_type::<mm::Mapping, shared::Mapping>();
    same_type::<mm::FrameArena, shared::FrameArena>();
    same_type::<mm::SharedObject, shared::SharedObject>();
    same_type::<mm::HostFileSource, shared::HostFileSource>();
    same_type::<mm::BytesSource, shared::BytesSource>();
    same_type::<mm::SourceIdentity, shared::SourceIdentity>();
    same_type::<dyn mm::PageSource, dyn shared::PageSource>();
}

#[test]
fn process_abis_preserve_public_types_and_guest_error_numbers() {
    use rax::user::{cpu, darwin, linux, supplied_fs, windows};

    same_type::<cpu::arm::A32UserCpu, rax_user_cpu::aarch32::A32UserCpu>();
    same_type::<cpu::aarch64::A64UserCpu, rax_user_cpu::aarch64::A64UserCpu>();
    same_type::<cpu::riscv64::RvUserCpu, rax_user_cpu::riscv64::RvUserCpu>();
    same_type::<cpu::x86_64::X86UserCpu, rax_user_cpu::x86_64::X86UserCpu>();
    same_type::<rax::user::debug::UserDebugRunResult, rax_user_cpu::debug::UserDebugRunResult>();
    same_type::<dyn rax::user::debug::UserDebugTarget, dyn rax_user_cpu::debug::UserDebugTarget>();
    same_type::<cpu::Isa, rax_user_core::isa::Isa>();
    same_type::<supplied_fs::Files, rax_user_core::supplied_fs::Files>();
    same_type::<supplied_fs::Entry, rax_user_core::supplied_fs::Entry>();
    same_type::<supplied_fs::Error, rax_user_core::supplied_fs::Error>();
    same_type::<linux::LinuxProcess, rax_user_linux::LinuxProcess>();
    same_type::<linux::abi::LinuxAbi, rax_user_linux::abi::LinuxAbi>();
    same_type::<darwin::DarwinProcess, rax_user_darwin::DarwinProcess>();
    same_type::<darwin::abi::DarwinAbi, rax_user_darwin::abi::DarwinAbi>();
    same_type::<windows::WindowsProcess, rax_user_windows::WindowsProcess>();
    same_type::<windows::WinArch, rax_user_windows::abi::arch::WinArch>();

    let error = supplied_fs::Error::TooLong;
    assert_eq!(linux::abi::errno::Errno::from(error).0, 36);
    assert_eq!(darwin::abi::errno::Errno::from(error).0, 63);
}

#[test]
fn personality_modules_keep_their_public_paths() {
    use rax::user::{darwin, debug, linux, windows};
    use rax_user_linux::time;

    same_type::<linux::fs::fd::FileObject, rax_user_linux::filesystem::fd::FileObject>();
    same_type::<linux::sched::RunStatus, rax_user_linux::scheduling::RunStatus>();
    same_type::<linux::timers::Itimers, time::interval_timers::Itimers>();
    same_type::<linux::posix_timers::Base, time::posix_timers::Base>();
    same_type::<darwin::vfs::Vfs, rax_user_darwin::filesystem::Vfs>();
    same_type::<darwin::vm::VmLayout, rax_user_darwin::memory::VmLayout>();
    same_type::<windows::fs::DriveMap, rax_user_windows::filesystem::DriveMap>();
    same_type::<debug::UserGdbServer, rax_user_cpu::debug::UserGdbServer>();
    same_type::<debug::gdb::UserGdbServer, rax_user_cpu::debug::UserGdbServer>();
}

#[test]
fn executable_images_preserve_their_public_types() {
    use rax::user::image::{elf, macho, pe};
    use rax_user_core::image;

    same_type::<elf::ElfImage<'static>, image::elf::ElfImage<'static>>();
    same_type::<macho::MachOImage, image::macho::MachOImage>();
    same_type::<pe::PeImage, image::pe::PeImage>();
}

#[test]
fn process_services_keep_their_public_types_and_worker_count() {
    use rax::user::linux::syscall::child::fork_server;
    use rax::user::{clock, console, sched};

    same_type::<clock::HostClock, rax_user_core::clock::HostClock>();
    same_type::<console::Console, rax_user_core::console::Console>();
    same_type::<sched::CpuSlotAllocator, rax_user_core::sched::CpuSlotAllocator>();
    same_type::<sched::UserThreadingMode, rax::config::ThreadingMode>();

    let _pool = fork_server::ParallelForkGuard::enter();
    assert!(rax_user_core::fork::is_parallel_active());
}

#[test]
fn smir_memory_and_lifting_preserve_type_identity() {
    use rax::smir::ir::{context, memory};
    use rax::smir::lift;

    same_type::<memory::FlatMemory, rax_smir::ir::memory::FlatMemory>();
    same_type::<dyn memory::SmirMemory, dyn rax_smir::ir::memory::SmirMemory>();
    same_type::<
        rax::smir::interpret::SmirInterpreter,
        rax_smir_interpreter::interpret::SmirInterpreter,
    >();
    same_type::<context::SmirContext, rax_smir_interpreter::context::SmirContext>();
    same_type::<context::ArchRegState, rax_smir_interpreter::context::ArchRegState>();
    same_type::<context::HexagonRegState, rax_smir_interpreter::context::HexagonRegState>();
    same_type::<context::Aarch64RegState, rax_smir::ir::context::Aarch64RegState>();

    same_type::<lift::aarch32::Aarch32Lifter, rax_smir::lift::arm::aarch32::Aarch32Lifter>();
    same_type::<lift::aarch64::Aarch64Lifter, rax_smir::lift::arm::aarch64::Aarch64Lifter>();
    same_type::<lift::thumb::ThumbLifter, rax_smir::lift::arm::thumb::ThumbLifter>();
    same_type::<lift::ebpf::EbpfLifter, rax_smir::lift::ebpf::EbpfLifter>();
    same_type::<lift::hexagon::HexagonLifter, rax_smir::lift::hexagon::HexagonLifter>();
    same_type::<lift::riscv::RiscVLifter, rax_smir::lift::riscv::RiscVLifter>();
    same_type::<lift::x86_64::X86_64Lifter, rax_smir::lift::x86_64::X86_64Lifter>();
    same_type::<lift::avx10::Avx10Lifter, rax_smir::lift::x86_64::avx10::Avx10Lifter>();
    same_type::<lift::LiftContext, rax_smir::lift::LiftContext>();

    fn accepts_guest_memory<T: rax_isa_ebpf::EbpfMemory>() {}
    accepts_guest_memory::<memory::FlatMemory>();
    accepts_guest_memory::<rax::isa::ebpf::SbpfMemoryMapping>();
}

#[test]
fn optimizer_aliases_accept_the_shared_function_type() {
    use rax_smir::ir::SmirFunction;
    use rax_smir::optimize::{OptLevel, OptStats};

    let _: fn(&mut SmirFunction, OptLevel) -> OptStats = rax::smir::opt::optimize_function;
    same_type::<rax::smir::optimize::OptLevel, OptLevel>();
    same_type::<rax::smir::opt::OptStats, OptStats>();
}

#[cfg(feature = "smir-jit")]
#[test]
fn x86_runtime_exports_keep_their_public_types() {
    use rax::smir::lower::runtime;
    use rax_smir::abi::x86_64;
    use rax_smir::runtime::cache;

    same_type::<runtime::GuestRegs, x86_64::GuestRegs>();
    same_type::<runtime::X86AtomicRmwRet, x86_64::X86AtomicRmwRet>();
    same_type::<runtime::X86AtomicCasRet, x86_64::X86AtomicCasRet>();
    same_type::<runtime::code_cache::PageEpoch, cache::PageEpoch>();
    same_type::<runtime::SharedCodeCache<u64, u64>, cache::SharedCodeCache<u64, u64>>();
}

#[cfg(feature = "smir-jit")]
#[test]
fn arm_runtime_exports_keep_their_public_types() {
    use rax::smir::lower::runtime;
    use rax_smir::abi::aarch32;
    use rax_smir_interpreter::runtime::Aarch64PauthRuntime;

    same_type::<runtime::Aarch32GuestRegs, aarch32::Aarch32GuestRegs>();
    same_type::<runtime::Aarch32NativeExit, aarch32::Aarch32NativeExit>();
    same_type::<runtime::Aarch32MemHelpers, aarch32::Aarch32MemHelpers>();

    same_type::<runtime::Aarch64PauthRuntime<'static>, Aarch64PauthRuntime<'static>>();
}

#[test]
fn lowerers_and_guest_layouts_keep_their_public_types() {
    use lower::x86_64::{X86Cond, X86Emitter};
    use rax::smir::lower;
    use rax_smir::abi;
    use rax_smir::lower::x86_64;

    same_type::<lower::aarch64::Aarch64Lowerer, rax_smir::lower::aarch64::Aarch64Lowerer>();
    same_type::<lower::aarch64::ResolvedTsoStrategy, rax_smir::lower::aarch64::ResolvedTsoStrategy>(
    );
    same_type::<X86Cond, x86_64::X86Cond>();
    same_type::<X86Emitter<'static>, x86_64::X86Emitter<'static>>();
    same_type::<lower::CodeBuffer, rax_smir::lower::CodeBuffer>();
    same_type::<lower::regalloc::PhysReg, rax_smir::lower::regalloc::PhysReg>();
    same_type::<lower::Aarch64GuestRegs, abi::aarch64::Aarch64GuestRegs>();
    same_type::<lower::RvFastTlbEntry, abi::riscv::RvFastTlbEntry>();
    same_type::<lower::X86JitBitOffsetTerm, abi::x86_64::X86JitBitOffsetTerm>();
}

#[test]
fn arm_cross_lowerers_preserve_their_public_types() {
    use rax::smir::lower::cross::{
        aarch32_guest_to_x86_64_host::Aarch32X86_64Lowerer,
        aarch64_guest_to_x86_64_host::Aarch64X86_64Lowerer,
    };
    use rax_smir::lower::cross::arm::{aarch32, aarch64};

    same_type::<Aarch32X86_64Lowerer, aarch32::x86_64::Aarch32X86_64Lowerer>();
    same_type::<Aarch64X86_64Lowerer, aarch64::x86_64::Aarch64X86_64Lowerer>();
}

#[test]
fn riscv_cross_lowerers_preserve_their_public_types() {
    use rax::smir::lower::cross::{
        riscv_guest_to_aarch64_host::RiscVAarch64Lowerer,
        riscv_guest_to_x86_64_host::RiscVX86_64Lowerer, riscv_x86_64_abi::RiscVFpOpCode,
    };
    use rax_smir::abi::riscv::helpers;
    use rax_smir::lower::cross::riscv::{aarch64, x86_64};

    same_type::<RiscVAarch64Lowerer, aarch64::RiscVAarch64Lowerer>();
    same_type::<RiscVX86_64Lowerer, x86_64::RiscVX86_64Lowerer>();
    same_type::<RiscVFpOpCode, helpers::RiscVFpOpCode>();

    #[cfg(feature = "smir-jit")]
    same_type::<
        rax::smir::lower::runtime::RiscVGuestRegs,
        rax_smir::abi::riscv::registers::RiscVGuestRegs,
    >();
}

#[test]
fn smir_builders_and_replay_keep_their_public_types() {
    use rax::smir::ir::{
        FunctionBuilder, SmirBlock, SmirFunction, Terminator, X86InstructionBytes,
    };

    same_type::<FunctionBuilder, rax_smir::ir::FunctionBuilder>();
    same_type::<SmirFunction, rax_smir::ir::SmirFunction>();
    same_type::<SmirBlock, rax_smir::ir::SmirBlock>();
    same_type::<Terminator, rax_smir::ir::Terminator>();
    same_type::<X86InstructionBytes, rax_smir::ir::X86InstructionBytes>();
}

#[test]
fn smir_operations_keep_their_public_types() {
    same_type::<rax::smir::OpKind, rax_smir::ir::ops::OpKind>();
    same_type::<rax::smir::ir::ops::SmirOp, rax_smir::ir::ops::SmirOp>();
    same_type::<rax::smir::flags::FlagUpdate, rax_smir::ir::flags::FlagUpdate>();
    same_type::<rax::smir::types::VReg, rax_smir::ir::types::VReg>();
    same_type::<rax::smir::ir::CallTarget, rax_smir::ir::CallTarget>();
    same_type::<rax::smir::ir::TrapKind, rax_smir::ir::TrapKind>();
}

#[test]
fn x86_execution_exports_keep_their_public_types() {
    use rax::isa::x86_64;

    same_type::<x86_64::X86_64Vcpu, rax_isa_x86_64::X86_64Vcpu>();
    same_type::<x86_64::Mmu, rax_isa_x86_64::Mmu>();
    same_type::<x86_64::X86UserEvent, rax_isa_x86_64::X86UserEvent>();
    same_type::<x86_64::XsaveImage, rax_isa_x86_64::XsaveImage>();
}

#[test]
fn smir_and_x86_share_widths_and_flags() {
    use rax::smir::ir::types::{MemWidth, OpWidth};

    same_type::<
        rax::isa::x86_64::instruction_metadata::Instruction,
        rax_isa_x86_64::decode::metadata::Instruction,
    >();
    same_type::<OpWidth, rax_core::width::OpWidth>();
    same_type::<MemWidth, rax_core::width::MemWidth>();
    assert_eq!(
        rax::isa::x86_64::flags::bits::ZF,
        rax_model_x86_64::flags::bits::ZF
    );
}

#[test]
fn arm_decoders_and_profiles_keep_their_public_paths() {
    use rax::isa::arm::{self, decoder};
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    same_type::<rax::config::Aarch32Isa, rax_core::guest::Aarch32Isa>();
    same_type::<rax::config::ArchKind, rax_core::guest::ArchKind>();
    same_type::<arm::Armv7Cpu, rax_isa_arm::aarch32::cpu::Armv7Cpu>();
    same_type::<arm::aarch32::cpu::Armv7Cpu, arm::Armv7Cpu>();
    same_type::<arm::AArch64Cpu, rax_isa_arm::aarch64::AArch64Cpu>();
    same_type::<arm::aarch64::cpu::AArch64Cpu, arm::AArch64Cpu>();
    same_type::<arm::AArch64Config, rax_isa_arm::aarch64::AArch64Config>();
    same_type::<arm::CortexMCpu, rax_isa_arm::cortex_m::CortexMCpu>();
    same_type::<arm::profile::Aarch32CoreProfile, Aarch32CoreProfile>();
    same_type::<arm::aarch32::profile::Aarch32CoreProfile, Aarch32CoreProfile>();
    same_type::<decoder::Decoder, rax_model_arm::decoder::Decoder>();
    same_type::<arm::ExecutionState, rax_model_arm::ExecutionState>();
}

#[test]
fn arm_cpu_modules_keep_their_public_paths() {
    use rax::isa::arm::{self, aarch32, aarch64, cortex_m};
    use rax_isa_arm::aarch32::{execute, memory, system};
    use rax_isa_arm::{aarch64 as a64, cortex_m as m_profile};

    same_type::<aarch64::Mmu, a64::memory::mmu::Mmu>();
    same_type::<aarch64::mmu::Mmu, a64::memory::mmu::Mmu>();
    same_type::<aarch64::ExceptionClass, a64::system::exceptions::ExceptionClass>();
    same_type::<aarch64::exceptions::ExceptionClass, a64::system::exceptions::ExceptionClass>();
    same_type::<arm::vfp::VfpState, execute::vfp::VfpState>();
    same_type::<arm::vfp::NeonSize, execute::vfp::NeonSize>();
    same_type::<arm::vfp::VfpDataType, execute::vfp::VfpDataType>();
    same_type::<aarch32::vfp::VfpState, execute::vfp::VfpState>();
    same_type::<arm::ExecResult, execute::instructions::ExecResult>();
    same_type::<arm::instructions::ExecResult, execute::instructions::ExecResult>();
    same_type::<aarch32::jazelle::JazelleState, execute::jazelle::JazelleState>();
    same_type::<aarch32::xscale::XscaleState, execute::xscale::XscaleState>();
    same_type::<arm::mmu_v5::V5MmuConfig, memory::mmu_v5::V5MmuConfig>();
    same_type::<arm::mmu_v6::V6MmuConfig, memory::mmu_v6::V6MmuConfig>();
    same_type::<arm::tcm::TcmState, memory::tcm::TcmState>();
    same_type::<arm::cp15::Cp15State, system::cp15::Cp15State>();
    same_type::<aarch32::dcc::Dcc, system::dcc::Dcc>();
    same_type::<cortex_m::exec::Snapshot, m_profile::execute::Snapshot>();
    same_type::<cortex_m::nvic::Nvic, m_profile::exception::nvic::Nvic>();
    same_type::<cortex_m::scb::Scb, m_profile::system::scb::Scb>();
    same_type::<cortex_m::systick::SysTick, m_profile::system::systick::SysTick>();
}

#[test]
fn vcpu_imports_preserve_shared_execution_types() {
    use rax::vm::vcpu;

    same_type::<vcpu::exit::VcpuExit, rax_contracts::VcpuExit>();
    same_type::<vcpu::MemRecord, rax_contracts::MemRecord>();
    same_type::<vcpu::MemAccess, rax_contracts::MemAccess>();
    same_type::<vcpu::CpuPowerRequest, rax_contracts::CpuPowerRequest>();
    same_type::<vcpu::RetirementRun, rax_contracts::RetirementRun>();
    same_type::<vcpu::RetirementStop, rax_contracts::RetirementStop>();
}

#[test]
fn checkpoint_records_preserve_backend_identifiers_and_reset_state() {
    use rax::vm::snapshot;
    use rax_contracts::backend_context::BackendContext;
    use rax_state::x86_64::emulator;

    same_type::<snapshot::BackendContext, BackendContext>();
    same_type::<snapshot::EmulatorState, emulator::EmulatorState>();
    same_type::<snapshot::FpuSnapshot, emulator::FpuSnapshot>();
    same_type::<snapshot::LazyFlagsSnapshot, emulator::LazyFlagsSnapshot>();

    let kinds = [
        snapshot::AARCH32_CONTEXT,
        snapshot::S3C64XX_CONTEXT,
        snapshot::RISCV_CONTEXT,
        snapshot::X86_64_CONTEXT,
        snapshot::AARCH64_CONTEXT,
        snapshot::HVF_AARCH64_CONTEXT,
        snapshot::HVF_INTEL_CONTEXT,
        snapshot::CORTEX_M_CONTEXT,
        snapshot::HEXAGON_CONTEXT,
        snapshot::GSC_CONTEXT,
        snapshot::S5L8900_CONTEXT,
        snapshot::KVM_X86_64_CONTEXT,
        snapshot::VERSATILEPB_CONTEXT,
        snapshot::INTEGRATORCP_CONTEXT,
        snapshot::ARM926_PLATFORM_CONTEXT,
    ];
    assert_eq!(kinds, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]);

    let state = snapshot::EmulatorState::default();
    assert_eq!(state.fpu.control_word, 0x037f);
    assert_eq!(state.fpu.tag_word, 0xffff);
    assert_eq!(state.mxcsr, 0x1f80);
    assert_eq!(state.misc_enable, 0x0004_1801);
    assert_eq!(state.pat, 0x0007_0406_0007_0406);
}

#[test]
fn snapshot_tags_preserve_the_legacy_wire_order() {
    use rax::vm::vcpu::CpuState;

    same_type::<CpuState, rax_state::snapshot::CpuState>();
    let snapshots = [
        CpuState::X86_64(Default::default()),
        CpuState::Hexagon(Default::default()),
        CpuState::Aarch64(Default::default()),
        CpuState::Aarch32(Default::default()),
        CpuState::CortexM(Default::default()),
        CpuState::RiscV(Default::default()),
        CpuState::Ebpf(Default::default()),
    ];

    for (tag, snapshot) in snapshots.iter().enumerate() {
        let encoded = rax::codec::serialize(snapshot).unwrap();
        assert_eq!(&encoded[..4], &(tag as u32).to_le_bytes());

        let decoded: CpuState = rax::codec::deserialize_strict(&encoded).unwrap();
        assert_eq!(rax::codec::serialize(&decoded).unwrap(), encoded);
    }
}

#[test]
fn register_imports_share_the_engine_types() {
    use rax::vm::vcpu;
    use rax_state::arm::{aarch32, aarch64, cortex_m};

    same_type::<vcpu::Registers, rax_state::x86_64::Registers>();
    same_type::<vcpu::Aarch32Registers, aarch32::Aarch32Registers>();
    same_type::<vcpu::Aarch64Registers, aarch64::Aarch64Registers>();
    same_type::<vcpu::CortexMRegisters, cortex_m::CortexMRegisters>();
    same_type::<vcpu::RiscVRegisters, rax_state::riscv::RiscVRegisters>();
    same_type::<vcpu::HexagonRegisters, rax_state::hexagon::HexagonRegisters>();
    same_type::<rax::isa::ebpf::EbpfRegisters, rax_state::ebpf::EbpfRegisters>();
}

#[test]
fn riscv_cpu_and_lifter_use_the_same_instruction_model() {
    use rax::isa::riscv::{self, cpu};

    same_type::<riscv::RiscVCpu, rax_isa_riscv::RiscVCpu>();
    same_type::<cpu::RiscVCpu, rax_isa_riscv::cpu::RiscVCpu>();
    same_type::<riscv::Insn, rax_model_riscv::Insn>();
    same_type::<riscv::decode::Op, rax_model_riscv::Op>();
    same_type::<cpu::Priv, rax_model_riscv::Priv>();
    same_type::<cpu::Trap, rax_model_riscv::Trap>();
    same_type::<riscv::RiscVConfig, rax_model_riscv::RiscVConfig>();
    same_type::<dyn riscv::Memory, dyn rax_model_riscv::Memory>();

    let nop = riscv::rvc::decode_rvc(0x0001, riscv::Xlen::Rv64, &riscv::Isa::rv64gc());
    assert_eq!(nop.len, 2);
    assert!(!nop.is_illegal());
}

#[test]
fn hexagon_execution_uses_the_shared_packet_and_processor_types() {
    use rax::config::{Endianness, HexagonIsa};
    use rax::isa::hexagon::{HexagonCore, HexagonHardware, HexagonVcpu, decode};

    same_type::<HexagonCore, rax_isa_hexagon::HexagonCore>();
    same_type::<HexagonVcpu, rax_isa_hexagon::HexagonVcpu>();

    same_type::<Endianness, rax_core::guest::Endianness>();
    same_type::<HexagonIsa, rax_core::guest::HexagonIsa>();
    same_type::<decode::DecodedInsn, rax_model_hexagon::decode::DecodedInsn>();
    same_type::<HexagonHardware, rax_model_hexagon::HexagonHardware>();

    let core = HexagonCore::new(HexagonIsa::V68, 2).unwrap();
    assert_eq!(HexagonCore::thread_count(&core), 2);
    assert!(core.hardware(1).is_ok());
    assert!(core.hardware(2).is_err());

    let mut context = rax::smir::ir::context::SmirContext::new_hexagon();
    let rax::smir::ir::context::ArchRegState::Hexagon(thread) = &mut context.arch_regs else {
        panic!("Hexagon context must expose a Hexagon register file");
    };

    // The SMIR context holds the shared model, so SMIR does not link the CPU.
    thread.core = Some(core.into());
    assert_eq!(thread.core.as_ref().unwrap().thread_count(), 2);
}

#[test]
fn ebpf_paths_share_the_direct_cpu_and_instruction_model() {
    use rax::backend::emulator::ebpf as emulator;
    use rax::isa::ebpf;

    same_type::<emulator::EbpfVcpu, ebpf::cpu::EbpfVcpu>();
    same_type::<ebpf::cpu::EbpfCpu, rax_isa_ebpf::EbpfCpu>();
    same_type::<ebpf::decode::EbpfInsn, rax_model_ebpf::decode::EbpfInsn>();
    same_type::<ebpf::cpu::EbpfTrap, rax_model_ebpf::EbpfTrap>();
    same_type::<ebpf::memory::EbpfMemFault, rax_model_ebpf::EbpfMemFault>();
    same_type::<rax::smir::ir::types::Endian, rax_state::Endian>();
}

#[test]
fn machine_aliases_keep_their_board_types() {
    use rax::machine::{self, arm, hexagon, riscv, x86_64};

    same_type::<machine::arm_virt::Aarch64VirtMachine, arm::virt::Aarch64VirtMachine>();
    same_type::<arm::Aarch64VirtMachine, arm::virt::Aarch64VirtMachine>();
    same_type::<machine::gsc::GscVcpu, riscv::gsc::GscVcpu>();
    same_type::<machine::riscv_virt::RiscvVirtMachine, riscv::virt::RiscvVirtMachine>();
    same_type::<riscv::Riscv64Arch, riscv::virt::RiscvVirtMachine>();
    same_type::<machine::hexagon_comet::CometMachine, hexagon::comet::CometMachine>();
    same_type::<hexagon::HexagonArch, hexagon::baremetal::HexagonBaremetalMachine>();
    same_type::<machine::pc::PcMachine, x86_64::pc::PcMachine>();
    same_type::<x86_64::X86_64Arch, x86_64::pc::PcMachine>();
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
