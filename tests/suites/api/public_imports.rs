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

/// Each function has its own zero-sized type, so two different functions do not compile here.
fn same_function<Function>(_legacy: Function, _canonical: Function) {
    assert_eq!(size_of::<Function>(), 0);
}

#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn kvm_exports_keep_their_public_types() {
    use rax::backend::kvm::{self, x86_64};

    same_type::<kvm::KvmBackend, x86_64::KvmBackend>();
    same_type::<kvm::KvmVm, x86_64::KvmVm>();
    same_type::<kvm::KvmVcpu, x86_64::KvmVcpu>();
    same_type::<kvm::OwnedVcpuFd, x86_64::OwnedVcpuFd>();
    same_type::<kvm::NativeVcpuFd<'static>, x86_64::NativeVcpuFd<'static>>();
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
    use rax::backend::hvf::{self, aarch64, arm64};

    same_type::<arm64::HvfArm64Backend, aarch64::HvfArm64Backend>();
    same_type::<arm64::HvfArm64Vm, aarch64::HvfArm64Vm>();
    same_type::<arm64::HvfArm64Vcpu, aarch64::HvfArm64Vcpu>();
    same_type::<hvf::HvfArm64Vcpu, aarch64::HvfArm64Vcpu>();
}

#[test]
fn software_boards_keep_their_backend_import_paths() {
    use rax::backend::emulator;
    use rax_backend_emulator::{arm, riscv};

    same_type::<emulator::armv6::Armv6Vcpu, arm::boards::s3c64xx::Armv6Vcpu>();
    same_type::<emulator::s5l8900::S5L8900Vcpu, arm::boards::s5l8900::S5L8900Vcpu>();
    same_type::<emulator::gsc::GscVcpu, riscv::boards::gsc::GscVcpu>();
    same_type::<emulator::riscv::RvUserTrap, riscv::RvUserTrap>();
    same_type::<emulator::hexagon::HexagonVcpu, rax_isa_hexagon::HexagonVcpu>();
    same_type::<emulator::x86_64::X86_64Vcpu, rax_isa_x86_64::X86_64Vcpu>();
}

#[test]
fn device_models_keep_their_flat_import_paths() {
    use rax::devices;
    use rax_devices::{display, dma, firmware, input, interrupt, serial, soc, storage, timer};

    same_type::<devices::vga::Vga, display::vga::Vga>();
    same_type::<devices::dma::Dma, dma::Dma>();
    same_type::<devices::fw_cfg::FwCfg, firmware::fw_cfg::FwCfg>();
    same_type::<devices::i8042::I8042, input::i8042::I8042>();
    same_type::<devices::pl190_vic::Pl190Vic, interrupt::vic::Pl190Vic>();
    same_type::<devices::debug::DebugPort, serial::debug::DebugPort>();
    same_type::<devices::pl011::Pl011, serial::pl011::Pl011>();

    same_type::<devices::crypto::AesKey, soc::crypto::AesKey>();
    same_type::<devices::integrator::IntegratorPic, soc::integrator::IntegratorPic>();
    same_type::<devices::s3c64xx::S3cUart, soc::s3c64xx::S3cUart>();
    same_type::<devices::s5l8900::S5lUart, soc::s5l8900::S5lUart>();
    same_type::<devices::sysctl::SystemControl, soc::sysctl::SystemControl>();
    same_type::<devices::versatile::VersatileSic, soc::versatile::VersatileSic>();

    same_type::<devices::fdc::Fdc, storage::fdc::Fdc>();
    same_type::<devices::ide::IdeController, storage::ide::IdeController>();

    same_type::<devices::hpet::Hpet, timer::hpet::Hpet>();
    same_type::<devices::pl031_rtc::Pl031Rtc, timer::pl031_rtc::Pl031Rtc>();
    same_type::<devices::rtc::RtcStub, timer::rtc::RtcStub>();
    same_type::<devices::sp804_timer::Sp804DualTimer, timer::sp804_timer::Sp804DualTimer>();
}

#[test]
fn debug_consoles_keep_their_guest_addresses() {
    use rax::devices::map;
    use rax_devices::serial;

    assert_eq!(map::X86_DEBUG_PORT_BASE, serial::debug::PORT_BASE);
    assert_eq!(map::X86_DEBUG_PORT_LEN, serial::debug::PORT_LEN);
    assert_eq!(map::HEXAGON_DEBUG_MMIO_LEN, serial::HEXAGON_DEBUG_MMIO_LEN);
    assert_eq!(map::HEXAGON_UART_MMIO_BASE, serial::HEXAGON_UART_MMIO_BASE);
    assert_eq!(map::HEXAGON_UART_MMIO_LEN, serial::HEXAGON_UART_MMIO_LEN);
}

#[test]
fn host_console_and_terminal_keep_their_import_paths() {
    use rax::{console, host, terminal};

    same_type::<console::Console, rax_host::console::Console>();
    same_type::<host::console::Console, rax_host::console::Console>();
    same_type::<terminal::RawTty, rax_host::terminal::RawTty>();
    same_type::<host::terminal::RawTty, rax_host::terminal::RawTty>();
}

#[cfg(feature = "debug")]
#[test]
fn gdb_server_keeps_its_root_import_path() {
    use rax_vm::debug::gdb;

    same_type::<rax::gdb::Watchpoint, gdb::Watchpoint>();
    same_type::<rax::debug::gdb::Watchpoint, gdb::Watchpoint>();
}

#[cfg(feature = "profiling")]
#[test]
fn profiling_keeps_its_root_import_path() {
    use rax_observability::profiling;

    same_type::<rax::profiling::OpcodeStats, profiling::OpcodeStats>();
    same_type::<rax::observability::profiling::OpcodeStats, profiling::OpcodeStats>();
}

#[cfg(feature = "trace")]
#[test]
fn trace_keeps_its_root_import_path() {
    use rax_observability::trace;

    same_type::<rax::trace::VcpuTraceGuard, trace::VcpuTraceGuard>();
    same_type::<rax::observability::trace::VcpuTraceGuard, trace::VcpuTraceGuard>();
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
fn pci_records_keep_the_runtime_import_path() {
    use rax::vm::{runtime::pci_state, snapshot};

    same_type::<pci_state::PciDeviceCheckpoint, snapshot::PciDeviceCheckpoint>();
    same_type::<pci_state::PciEndpointCheckpoint, snapshot::PciEndpointCheckpoint>();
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
fn process_memory_exports_keep_their_shared_definitions() {
    use rax::user::mm;
    use rax_user_core::mm as shared;

    same_type::<mm::Backing, shared::Backing>();
    same_type::<mm::CodeChanges, shared::CodeChanges>();
    same_type::<mm::FaultClass, shared::FaultClass>();
    same_type::<mm::Keep, shared::Keep>();
    same_type::<mm::MmError, shared::MmError>();
    same_type::<mm::SharedWords, shared::SharedWords>();
    same_type::<mm::Vma, shared::Vma>();
    same_type::<mm::VmaMap, shared::VmaMap>();
    same_type::<mm::pagetable::PageTable, shared::pagetable::PageTable>();
    same_type::<dyn mm::HostMemory, dyn shared::HostMemory>();

    same_function(mm::anonymous_file, shared::anonymous_file);
    same_function(mm::set_retire, shared::set_retire);
    assert_eq!(mm::PAGE_SIZE, shared::PAGE_SIZE);
    assert_eq!(mm::EXTENT, shared::EXTENT);
}

#[test]
fn process_cpus_share_the_address_space_interface() {
    use rax::user::{cpu, mm};
    use rax_user_cpu::memory;

    same_type::<cpu::AccessFault, rax_user_cpu::AccessFault>();

    // The traits have no trait objects to compare. Each public bound has to satisfy the shared one.
    fn requires_address_space<T: memory::CpuAddressSpace>() {}
    fn accepts_address_space<T: cpu::CpuAddressSpace>() {
        requires_address_space::<T>();
    }
    accepts_address_space::<mm::AddressSpace>();

    fn requires_a32_memory<T: memory::A32AddressSpace>() {}
    fn accepts_a32_memory<T: cpu::memory::A32AddressSpace>() {
        requires_a32_memory::<T>();
    }
    accepts_a32_memory::<mm::AddressSpace>();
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
fn supplied_filesystems_keep_their_entry_types_and_limits() {
    use rax::user::supplied_fs;
    use rax_user_core::supplied_fs as shared;

    same_type::<supplied_fs::Kind, shared::Kind>();
    same_type::<supplied_fs::WorkspaceDirectory, shared::WorkspaceDirectory>();
    same_type::<supplied_fs::WorkspaceFile, shared::WorkspaceFile>();
    same_type::<supplied_fs::WorkspaceSocket, shared::WorkspaceSocket>();
    assert_eq!(supplied_fs::NAME_MAX, shared::NAME_MAX);
    assert_eq!(supplied_fs::PATH_MAX, shared::PATH_MAX);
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
    same_type::<rax::smir::OptStats, OptStats>();
}

#[test]
fn smir_root_exports_keep_their_context_and_flag_types() {
    use rax::smir;
    use rax_smir::ir::{context, flags, memory, ops};

    same_type::<smir::context::SmirContext, rax_smir_interpreter::context::SmirContext>();
    same_type::<smir::HexagonRegState, rax_smir_interpreter::context::HexagonRegState>();
    same_type::<smir::Aarch64RegState, context::Aarch64RegState>();
    same_type::<smir::DebugState, context::DebugState>();
    same_type::<smir::EbpfRegState, context::EbpfRegState>();
    same_type::<smir::RiscVRegState, context::RiscVRegState>();
    same_type::<smir::VRegFile, context::VRegFile>();
    same_type::<smir::X86RegState, context::X86RegState>();
    same_type::<smir::X86X87State, context::X86X87State>();

    same_type::<smir::FlagSet, flags::FlagSet>();
    same_type::<smir::FlagState, flags::FlagState>();
    same_type::<smir::FlagUpdate, flags::FlagUpdate>();
    same_type::<smir::LazyFlagOp, flags::LazyFlagOp>();
    same_type::<smir::LazyFlags, flags::LazyFlags>();
    same_type::<smir::MaterializedFlags, flags::MaterializedFlags>();

    same_type::<smir::memory::FlatMemory, memory::FlatMemory>();
    same_type::<smir::ExclusiveMonitor, memory::ExclusiveMonitor>();
    same_type::<smir::MemoryError, memory::MemoryError>();
    same_function(smir::bytes_to_u64, memory::bytes_to_u64);
    same_function(smir::check_alignment, memory::check_alignment);
    same_function(smir::u64_to_bytes, memory::u64_to_bytes);

    same_type::<smir::ops::OpKind, ops::OpKind>();
    same_type::<smir::X86SatFpFormat, ops::X86SatFpFormat>();
}

#[test]
fn smir_root_exports_keep_their_operand_types() {
    use rax::smir;
    use rax_smir::ir::types;

    same_type::<smir::Address, types::Address>();
    same_type::<smir::ArchReg, types::ArchReg>();
    same_type::<smir::ArmReg, types::ArmReg>();
    same_type::<smir::EbpfReg, types::EbpfReg>();
    same_type::<smir::HexagonReg, types::HexagonReg>();
    same_type::<smir::RiscVReg, types::RiscVReg>();
    same_type::<smir::X86Reg, types::X86Reg>();
    same_type::<smir::VReg, types::VReg>();
    same_type::<smir::SrcOperand, types::SrcOperand>();

    same_type::<smir::BlockIdAllocator, types::BlockIdAllocator>();
    same_type::<smir::GuestAddr, types::GuestAddr>();
    same_type::<smir::LocalId, types::LocalId>();
    same_type::<smir::ModuleId, types::ModuleId>();
    same_type::<smir::OpId, types::OpId>();
    same_type::<smir::VirtualId, types::VirtualId>();
    same_type::<smir::VRegAllocator, types::VRegAllocator>();

    same_type::<smir::AtomicOp, types::AtomicOp>();
    same_type::<smir::Condition, types::Condition>();
    same_type::<smir::Endian, types::Endian>();
    same_type::<smir::ExtendOp, types::ExtendOp>();
    same_type::<smir::FenceKind, types::FenceKind>();
    same_type::<smir::FpPrecision, types::FpPrecision>();
    same_type::<smir::MemoryOrder, types::MemoryOrder>();
    same_type::<smir::OpWidth, types::OpWidth>();
    same_type::<smir::ShiftOp, types::ShiftOp>();
    same_type::<smir::SignExtend, types::SignExtend>();

    same_type::<smir::VLaneOp, types::VLaneOp>();
    same_type::<smir::VShiftVKind, types::VShiftVKind>();
    same_type::<smir::VecCmpCond, types::VecCmpCond>();
    same_type::<smir::VecPermuteKind, types::VecPermuteKind>();
    same_type::<smir::VecReduceOp, types::VecReduceOp>();
    same_type::<smir::VecUnaryOp, types::VecUnaryOp>();

    same_type::<smir::Avx10DotProductKind, types::Avx10DotProductKind>();
    same_type::<smir::Avx10Encoding, types::Avx10Encoding>();
    same_type::<smir::Avx10FP16Op, types::Avx10FP16Op>();
    same_type::<smir::X86FmaKind, types::X86FmaKind>();
    same_type::<smir::X86FmaOrder, types::X86FmaOrder>();
    same_type::<smir::X86FpBinaryOp, types::X86FpBinaryOp>();
    same_type::<smir::X86NarrowMode, types::X86NarrowMode>();
}

#[test]
fn smir_root_exports_keep_their_evex_replay_functions() {
    use rax::smir;
    use rax_smir::ir;

    same_type::<smir::X86NativeReplaySpan, ir::X86NativeReplaySpan>();
    same_type::<smir::X86EvexFpReplaySpan, ir::X86EvexFpReplaySpan>();

    same_function(smir::x86_evex_fp_replay_spans, ir::x86_evex_fp_replay_spans);
    same_function(
        smir::x86_evex_fp_shuffle_replay_spans,
        ir::x86_evex_fp_shuffle_replay_spans,
    );
    same_function(
        smir::x86_evex_avx512f_permute_replay_spans,
        ir::x86_evex_avx512f_permute_replay_spans,
    );
    same_function(
        smir::x86_evex_immediate_count_shift_replay_spans,
        ir::x86_evex_immediate_count_shift_replay_spans,
    );
    same_function(
        smir::x86_evex_shared_count_shift_replay_spans,
        ir::x86_evex_shared_count_shift_replay_spans,
    );
    same_function(
        smir::x86_evex_integer_arithmetic_replay_spans,
        ir::x86_evex_integer_arithmetic_replay_spans,
    );
    same_function(
        smir::x86_evex_integer_interleave_replay_spans,
        ir::x86_evex_integer_interleave_replay_spans,
    );
    same_function(
        smir::x86_evex_integer_minmax_replay_spans,
        ir::x86_evex_integer_minmax_replay_spans,
    );
    same_function(
        smir::x86_evex_integer_multiply_replay_spans,
        ir::x86_evex_integer_multiply_replay_spans,
    );
    same_function(
        smir::x86_evex_integer_pack_replay_spans,
        ir::x86_evex_integer_pack_replay_spans,
    );
    same_function(
        smir::x86_evex_logic_replay_spans,
        ir::x86_evex_logic_replay_spans,
    );
    same_function(
        smir::x86_evex_native_replay_spans,
        ir::x86_evex_native_replay_spans,
    );
    same_function(
        smir::x86_evex_packed_abs_replay_spans,
        ir::x86_evex_packed_abs_replay_spans,
    );
    same_function(
        smir::x86_evex_packed_average_replay_spans,
        ir::x86_evex_packed_average_replay_spans,
    );
    same_function(
        smir::x86_evex_packed_compare_replay_spans,
        ir::x86_evex_packed_compare_replay_spans,
    );
    same_function(
        smir::x86_evex_packed_test_replay_spans,
        ir::x86_evex_packed_test_replay_spans,
    );
    same_function(
        smir::x86_evex_packed_fma_replay_spans,
        ir::x86_evex_packed_fma_replay_spans,
    );
    same_function(
        smir::x86_evex_scalar_fma_replay_spans,
        ir::x86_evex_scalar_fma_replay_spans,
    );
    same_function(
        smir::x86_evex_packed_fp16_arithmetic_replay_spans,
        ir::x86_evex_packed_fp16_arithmetic_replay_spans,
    );
    same_function(
        smir::x86_evex_packed_fp16_fma_replay_spans,
        ir::x86_evex_packed_fp16_fma_replay_spans,
    );
    same_function(
        smir::x86_evex_scalar_fp16_arithmetic_replay_spans,
        ir::x86_evex_scalar_fp16_arithmetic_replay_spans,
    );
    same_function(
        smir::x86_evex_scalar_fp16_fma_replay_spans,
        ir::x86_evex_scalar_fp16_fma_replay_spans,
    );
}

#[test]
fn smir_root_exports_keep_their_lifters_and_lowerers() {
    use rax::smir;
    use rax_smir::{lift, lower};
    use rax_smir_x86_64::lower::avx10;

    same_type::<smir::Aarch64Lifter, lift::arm::aarch64::Aarch64Lifter>();
    same_type::<smir::Avx10Lifter, lift::x86_64::avx10::Avx10Lifter>();
    same_type::<smir::EvexPrefix, lift::x86_64::avx10::EvexPrefix>();

    same_type::<smir::Avx10Lowerer, avx10::Avx10Lowerer>();
    same_type::<smir::EvexEncoder<'static>, avx10::EvexEncoder<'static>>();
    same_type::<smir::PhysReg, lower::regalloc::PhysReg>();
    same_type::<smir::RegAlloc, lower::regalloc::RegAlloc>();
    same_type::<smir::RegLocation, lower::regalloc::RegLocation>();
    same_type::<smir::X86Cond, lower::x86_64::X86Cond>();
    same_type::<smir::X86Emitter<'static>, lower::x86_64::X86Emitter<'static>>();

    same_type::<smir::CodeBuffer, lower::CodeBuffer>();
    same_type::<smir::LowerError, lower::LowerError>();
    same_type::<smir::LowerResult, lower::LowerResult>();
    same_type::<smir::RelocKind, lower::RelocKind>();
    same_type::<smir::RelocTarget, lower::RelocTarget>();
    same_type::<smir::Relocation, lower::Relocation>();
    same_type::<smir::RuntimeHelper, lower::RuntimeHelper>();
}

#[test]
fn host_memory_ordering_keeps_its_lowering_import_path() {
    use rax::smir::lower::aarch64;
    use rax_vm::tso;

    same_type::<aarch64::TsoPolicy, rax_config::kinds::TsoPolicy>();
    same_function(aarch64::tso::host_supports_lrcpc, tso::host_supports_lrcpc);
    same_function(
        aarch64::tso::try_enable_thread_hardware_tso,
        tso::try_enable_thread_hardware_tso,
    );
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
    same_type::<runtime::X86AtomicCasFn, x86_64::X86AtomicCasFn>();
    same_type::<runtime::X86AtomicRmwFn, x86_64::X86AtomicRmwFn>();
    same_type::<runtime::X86AtomicRmwOp, x86_64::X86AtomicRmwOp>();
    same_type::<runtime::code_cache::PageEpoch, cache::PageEpoch>();
    same_type::<runtime::PageEpoch, cache::PageEpoch>();
    same_type::<runtime::L1CodeCache<u64, u64>, cache::L1CodeCache<u64, u64>>();
    same_type::<runtime::SharedCodeCache<u64, u64>, cache::SharedCodeCache<u64, u64>>();
    same_type::<runtime::ExecMemError, rax_smir::runtime::executable_memory::ExecMemError>();
}

#[cfg(feature = "smir-jit")]
#[test]
fn x86_runtime_exports_keep_the_native_register_layout() {
    use rax::smir::lower::runtime;
    use rax_smir::abi::x86_64 as abi;

    assert_eq!(
        runtime::X86_VECTOR_STATE_INACTIVE,
        abi::X86_VECTOR_STATE_INACTIVE
    );
    assert_eq!(runtime::X86_VECTOR_STATE_K16, abi::X86_VECTOR_STATE_K16);
    assert_eq!(runtime::X86_VECTOR_STATE_K64, abi::X86_VECTOR_STATE_K64);
    assert_eq!(runtime::X86_VECTOR_STATE_XMM16, abi::X86_VECTOR_STATE_XMM16);
    assert_eq!(runtime::X86_VECTOR_STATE_YMM16, abi::X86_VECTOR_STATE_YMM16);

    assert_eq!(runtime::STATE_PTR_AT_RBP, abi::X86_STATE_PTR_AT_RBP);
    assert_eq!(runtime::EXIT_PC_OFFSET, abi::X86_GUEST_EXIT_PC_OFFSET);
    assert_eq!(runtime::CTX_OFFSET, abi::X86_GUEST_CTX_OFFSET);
    assert_eq!(runtime::LOAD_FN_OFFSET, abi::X86_GUEST_LOAD_FN_OFFSET);
    assert_eq!(runtime::STORE_FN_OFFSET, abi::X86_GUEST_STORE_FN_OFFSET);
    assert_eq!(runtime::CALL_FN_OFFSET, abi::X86_GUEST_CALL_FN_OFFSET);
    assert_eq!(runtime::FS_BASE_OFFSET, abi::X86_GUEST_FS_BASE_OFFSET);
    assert_eq!(runtime::GS_BASE_OFFSET, abi::X86_GUEST_GS_BASE_OFFSET);
}

#[cfg(feature = "smir-jit")]
#[test]
fn arm_runtime_exports_keep_their_public_types() {
    use rax::smir::lower::runtime;
    use rax_smir::abi::{aarch32, aarch64};
    use rax_smir_interpreter::runtime::Aarch64PauthRuntime;

    same_type::<runtime::Aarch32GuestRegs, aarch32::Aarch32GuestRegs>();
    same_type::<runtime::Aarch32NativeExit, aarch32::Aarch32NativeExit>();
    same_type::<runtime::Aarch32MemHelpers, aarch32::Aarch32MemHelpers>();

    same_type::<runtime::A64CasPairArgs, aarch64::A64CasPairArgs>();
    same_type::<runtime::A64FastTlbEntry, aarch64::A64FastTlbEntry>();
    same_type::<runtime::A64SimdOpArgs, aarch64::A64SimdOpArgs>();
    assert_eq!(runtime::A64_FAST_TLB_BITS, aarch64::A64_FAST_TLB_BITS);
    assert_eq!(runtime::A64_FAST_TLB_MASK, aarch64::A64_FAST_TLB_MASK);
    assert_eq!(runtime::A64_FAST_TLB_SIZE, aarch64::A64_FAST_TLB_SIZE);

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

    assert_eq!(lower::RV_FAST_TLB_BITS, abi::riscv::RV_FAST_TLB_BITS);
    assert_eq!(lower::RV_FAST_TLB_MASK, abi::riscv::RV_FAST_TLB_MASK);
    assert_eq!(lower::RV_FAST_TLB_SIZE, abi::riscv::RV_FAST_TLB_SIZE);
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
fn smir_root_exports_keep_their_function_types() {
    use rax::smir;
    use rax_smir::ir;

    same_type::<smir::CallTarget, ir::CallTarget>();
    same_type::<smir::CallingConv, ir::CallingConv>();
    same_type::<smir::FunctionBuilder, ir::FunctionBuilder>();
    same_type::<smir::PhiNode, ir::PhiNode>();
    same_type::<smir::RuntimeFunc, ir::RuntimeFunc>();
    same_type::<smir::SmirModule, ir::SmirModule>();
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
    same_type::<x86_64::XrstorError, rax_isa_x86_64::XrstorError>();
    same_type::<x86_64::X86EventSource, rax_isa_x86_64::X86EventSource>();
    same_type::<x86_64::X86SegmentFault, rax_isa_x86_64::X86SegmentFault>();
    same_type::<x86_64::X86SyscallInsn, rax_isa_x86_64::X86SyscallInsn>();
    same_type::<x86_64::X86UserSegment, rax_isa_x86_64::X86UserSegment>();
    same_type::<x86_64::X86UserTrap, rax_isa_x86_64::X86UserTrap>();
}

#[test]
fn x86_process_exports_keep_their_segment_and_xsave_layout() {
    use rax::isa::x86_64;
    use rax_isa_x86_64 as cpu;

    same_function(x86_64::gdt_entry, cpu::gdt_entry);
    assert_eq!(x86_64::USER_GDT_BASE, cpu::USER_GDT_BASE);
    assert_eq!(x86_64::GDT_ENTRY_CPUNODE, cpu::GDT_ENTRY_CPUNODE);
    assert_eq!(x86_64::GDT_ENTRY_TLS_MIN, cpu::GDT_ENTRY_TLS_MIN);
    assert_eq!(x86_64::GDT_ENTRY_TLS_MAX, cpu::GDT_ENTRY_TLS_MAX);
    assert_eq!(x86_64::LINUX_USER_CS, cpu::LINUX_USER_CS);
    assert_eq!(x86_64::LINUX_USER_DS, cpu::LINUX_USER_DS);
    assert_eq!(x86_64::LINUX_USER32_CS, cpu::LINUX_USER32_CS);

    assert_eq!(x86_64::XSAVE_LEGACY_SIZE, cpu::XSAVE_LEGACY_SIZE);
    assert_eq!(x86_64::XSAVE_HEADER_OFFSET, cpu::XSAVE_HEADER_OFFSET);
    assert_eq!(x86_64::XSAVE_EXTENDED_OFFSET, cpu::XSAVE_EXTENDED_OFFSET);
}

#[test]
fn x86_execution_counters_share_the_cpu_storage() {
    use std::ptr;

    use rax::isa::x86_64;
    use rax_isa_x86_64 as cpu;

    assert!(ptr::eq(&x86_64::CURRENT_RIP, &cpu::CURRENT_RIP));
    assert!(ptr::eq(&x86_64::RIP_HISTORY, &cpu::RIP_HISTORY));
    assert!(ptr::eq(&x86_64::RIP_IDX, &cpu::RIP_IDX));
    same_function(
        x86_64::get_total_instruction_count,
        cpu::get_total_instruction_count,
    );
}

#[test]
fn x86_operation_modules_keep_their_public_paths() {
    use rax::isa::x86_64;
    use rax_model_x86_64::{crypto, integer, simd};

    same_function(x86_64::clmul::qword, crypto::clmul::qword);
    same_type::<x86_64::integer::bmi1::Operation, integer::bmi1::Operation>();
    same_type::<x86_64::f16c::F16Conversion, simd::f16c::F16Conversion>();
    same_type::<x86_64::pcmpxstrx::PackedStringResult, simd::pcmpxstrx::PackedStringResult>();
    same_type::<x86_64::timing::TimingContext, rax_core::timing::TimingContext>();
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
fn arm_root_exports_keep_their_model_types() {
    use rax::isa::arm;
    use rax_model_arm::common::{cpu, state};
    use rax_model_arm::decoder;
    use rax_state::arm::sysreg;

    same_type::<arm::DecodeError, decoder::DecodeError>();
    same_type::<arm::Aarch64SysRegEncoding, sysreg::Aarch64SysRegEncoding>();
    same_type::<arm::Cp15Encoding, sysreg::Cp15Encoding>();
    assert_eq!(arm::pstate::NZCV_MASK, state::pstate::NZCV_MASK);

    // `common::isa` has its own profile and version types. The root exports those of the CPU trait.
    same_type::<arm::ArmProfile, cpu::ArmProfile>();
    same_type::<arm::ArmVersion, cpu::ArmVersion>();
    same_type::<arm::AccessType, cpu::AccessType>();
    same_type::<arm::ArmException, cpu::ArmException>();
    same_type::<arm::DebugEvent, cpu::DebugEvent>();
    same_type::<arm::MemoryFaultInfo, cpu::MemoryFaultInfo>();
    same_type::<arm::MemoryFaultType, cpu::MemoryFaultType>();
    same_type::<arm::ProcessorState, cpu::ProcessorState>();
    same_type::<arm::WatchpointKind, cpu::WatchpointKind>();
}

#[test]
fn arm_root_exports_keep_their_memory_types() {
    use rax::isa::arm;
    use rax_model_arm::common::memory;

    same_type::<dyn arm::ArmMemory, dyn memory::ArmMemory>();
    same_type::<dyn arm::MmioHandler, dyn memory::MmioHandler>();
    same_type::<arm::MemResult<u64>, memory::MemResult<u64>>();
    same_type::<arm::AccessPermission, memory::AccessPermission>();
    same_type::<arm::BarrierKind, memory::BarrierKind>();
    same_type::<arm::ExclusiveMonitor, memory::ExclusiveMonitor>();
    same_type::<arm::MemoryAttributes, memory::MemoryAttributes>();
    same_type::<arm::MemoryError, memory::MemoryError>();
    same_type::<arm::MemoryRegion, memory::MemoryRegion>();
    same_type::<arm::MemoryRegionType, memory::MemoryRegionType>();
    same_type::<arm::Mpu, memory::Mpu>();
    same_type::<arm::MpuRegion, memory::MpuRegion>();
    same_type::<arm::MpuRegionAttr, memory::MpuRegionAttr>();
    same_type::<arm::MpuType, memory::MpuType>();
    same_type::<arm::StandardMemory, memory::StandardMemory>();
}

#[test]
fn arm_root_exports_keep_their_cpu_types() {
    use rax::isa::arm;
    use rax_isa_arm::{aarch32, aarch64, cortex_m};
    use rax_state::arm::aarch64::sysregs;

    same_type::<arm::Psr, aarch32::cpu::Psr>();

    same_type::<arm::CortexMVariant, cortex_m::CortexMVariant>();
    same_type::<arm::Nvic, cortex_m::Nvic>();
    same_type::<arm::Scb, cortex_m::Scb>();
    same_type::<arm::SysTick, cortex_m::SysTick>();

    same_type::<arm::ExceptionClass, aarch64::ExceptionClass>();
    same_type::<arm::Aarch64ExceptionType, aarch64::ExceptionType>();
    same_type::<arm::SyndromeRegister, aarch64::SyndromeRegister>();
    same_type::<arm::Gic, aarch64::Gic>();
    same_type::<arm::GicConfig, aarch64::GicConfig>();
    same_type::<arm::GicVersion, aarch64::GicVersion>();
    same_type::<arm::Mmu, aarch64::Mmu>();
    same_type::<arm::MmuConfig, aarch64::MmuConfig>();
    same_type::<arm::TranslationFault, aarch64::TranslationFault>();
    same_type::<arm::TranslationGranule, aarch64::TranslationGranule>();
    same_type::<arm::TranslationRegime, aarch64::TranslationRegime>();
    same_type::<arm::SystemRegisterBank, sysregs::SystemRegisterBank>();
    same_type::<arm::SystemRegisters, sysregs::SystemRegisters>();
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
    use rax::isa::hexagon::{self, HexagonCore, HexagonHardware, HexagonVcpu, decode};

    same_type::<HexagonCore, rax_isa_hexagon::HexagonCore>();
    same_type::<HexagonVcpu, rax_isa_hexagon::HexagonVcpu>();

    same_type::<Endianness, rax_core::guest::Endianness>();
    same_type::<HexagonIsa, rax_core::guest::HexagonIsa>();
    same_type::<decode::DecodedInsn, rax_model_hexagon::decode::DecodedInsn>();
    same_type::<HexagonHardware, rax_model_hexagon::HexagonHardware>();
    same_type::<hexagon::HexagonClockControls, rax_model_hexagon::HexagonClockControls>();
    same_type::<hexagon::HexagonDma, rax_model_hexagon::HexagonDma>();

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

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn hexagon_jit_statistics_keep_their_public_type() {
    same_type::<rax::isa::hexagon::HexagonJitStats, rax_isa_hexagon::HexagonJitStats>();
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
fn ebpf_root_exports_keep_their_instruction_types() {
    use rax::isa::ebpf;
    use rax_model_ebpf::{decode, platform, verifier};
    use rax_state::ebpf as state;

    // The module only adds methods to the instruction type.
    use rax::isa::ebpf::disasm as _;

    same_type::<ebpf::AluWidth, decode::AluWidth>();
    same_type::<ebpf::AtomicKind, decode::AtomicKind>();
    same_type::<ebpf::BinAluOp, decode::BinAluOp>();
    same_type::<ebpf::EbpfSrc, decode::EbpfSrc>();
    same_type::<ebpf::EndianOp, decode::EndianOp>();
    same_type::<ebpf::JmpCond, decode::JmpCond>();
    same_type::<ebpf::SbpfVerifierError, verifier::SbpfVerifierError>();

    assert_eq!(ebpf::INSN_SIZE, decode::INSN_SIZE);
    assert_eq!(ebpf::WIDE_INSN_SIZE, decode::WIDE_INSN_SIZE);
    assert_eq!(ebpf::FRAME_PTR_REG, state::FRAME_PTR_REG);
    assert_eq!(ebpf::MM_REGION_SIZE, state::MM_REGION_SIZE);
    assert_eq!(ebpf::MM_RODATA_START, state::MM_RODATA_START);
    assert_eq!(ebpf::VIRTUAL_ADDRESS_BITS, state::VIRTUAL_ADDRESS_BITS);
    assert_eq!(
        ebpf::BTF_HELPER_SYSCALL_KEY,
        platform::BTF_HELPER_SYSCALL_KEY
    );
}

#[test]
fn ebpf_cpu_modules_share_the_direct_cpu_types() {
    use rax::backend::emulator::ebpf as emulator;
    use rax::isa::ebpf::{self, cpu};

    same_type::<emulator::EbpfCpu, rax_isa_ebpf::EbpfCpu>();
    same_type::<cpu::EbpfConfig, rax_model_ebpf::EbpfConfig>();
    same_type::<cpu::EbpfExit, rax_isa_ebpf::EbpfExit>();
    same_type::<cpu::EbpfRegisters, rax_state::ebpf::EbpfRegisters>();
    same_type::<cpu::EbpfCallFrame, rax_model_ebpf::EbpfCallFrame>();
    same_type::<ebpf::EbpfCallFrame, rax_model_ebpf::EbpfCallFrame>();
}

#[test]
fn machine_aliases_keep_their_board_types() {
    use rax::machine::{self, arm, hexagon, riscv, x86_64};

    same_type::<machine::arm_virt::Aarch64VirtMachine, arm::virt::Aarch64VirtMachine>();
    same_type::<arm::Aarch64VirtMachine, arm::virt::Aarch64VirtMachine>();
    same_type::<arm::Armv7aVirtMachine, arm::s3c64xx::S3c64xxMachine>();
    same_type::<machine::arm_virt::Armv7aArch, arm::s3c64xx::S3c64xxMachine>();
    assert_eq!(arm::ARMV7A_RAM_BASE, arm::s3c64xx::boot::RAM_BASE);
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
    same_type::<rax::memory::GuestMemoryWrapper, rax::vm::memory::GuestMemoryWrapper>();
    same_type::<rax::snapshot::Snapshot, rax::vm::snapshot::Snapshot>();
    same_type::<rax::timing::ClockMode, rax::vm::timing::ClockMode>();
    same_type::<rax::isa_oracle::OracleIsa, rax::oracle::OracleIsa>();
    same_type::<rax::smir::interp::SmirInterpreter, rax::smir::SmirInterpreter>();
}
