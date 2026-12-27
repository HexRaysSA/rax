//! Native regions on the ARM926 boards under the turns of the VM.

use rax_core::timing::ClockMode;
use rax_isa_arm::aarch32::system::dcc::Dcc;
use vm_memory::{Bytes, GuestAddress};

use super::*;
use crate::config::{Arm32BoardKind, CliConfig, MemorySize};
use crate::machine::arm::arm926::platform::{
    Arm926Platform, DmaMemory, Handoff, Lines, PlatformFactory,
};

/// Clock mode and whether the VM profiles its guest.
const MODES: [(ClockMode, bool); 4] = [
    (ClockMode::Wall, false),
    (ClockMode::Retired, false),
    (ClockMode::RetiredWithIdle, false),
    (ClockMode::Retired, true),
];

fn config(board: Arm32BoardKind, clock_mode: ClockMode, profile: bool) -> VmConfig {
    let mut config = VmConfig::from_sources(
        CliConfig {
            arch: Some(ArchKind::Armv5tej),
            arm_board: Some(board),
            backend: Some(BackendKind::Emulator),
            // The image is not loaded, but the configuration needs a file.
            kernel: Some(std::env::current_exe().unwrap()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    config.memory = MemorySize(0x10000);
    config.clock_mode = Some(clock_mode);
    config.profile = profile;
    config
}

/// Checks that native code retired most of `retired` instructions, unless the
/// environment or the profile rules it out.
fn assert_native(vm: &Vmm, retired: u64, profile: bool) {
    assert_eq!(vm.coordinator.retired, retired);
    assert_eq!(vm.vcpus[0].instruction_count(), retired);
    let native = vm.vcpus[0].bounded_native_test_count();
    if profile || std::env::var_os("RAX_NO_JIT").is_some() {
        assert_eq!(native, 0);
    } else {
        assert!(native * 2 > retired, "{native} of {retired} ran natively");
    }
}

#[test]
fn turns_retire_a_native_loop_in_every_clock_mode() {
    for board in [Arm32BoardKind::VersatilePb, Arm32BoardKind::IntegratorCp] {
        for (clock_mode, profile) in MODES {
            let mut vm = Vmm::new_resume(config(board, clock_mode, profile)).unwrap();
            vm.guest_mem
                .memory()
                .write_slice(&0xeaff_fffeu32.to_le_bytes(), GuestAddress(0x100))
                .unwrap();
            let CpuState::Aarch32(mut state) = vm.vcpus[0].get_state().unwrap() else {
                panic!("expected the ARM926 vCPU");
            };
            state.regs.pc = 0x100;
            vm.vcpus[0].set_state(&CpuState::Aarch32(state)).unwrap();
            vm.run_arm926_turn().unwrap();
            let turn = if clock_mode == ClockMode::Wall {
                coordinator::LONE_CPU_TURN
            } else {
                crate::vcpu::DEFAULT_RETIREMENT_QUANTUM
            };
            assert_native(&vm, turn, profile);
        }
    }
}

/// A platform with one interrupt after 1000 ns.
struct Timer;

const DEADLINE: u64 = 1000;

impl PlatformFactory for Timer {
    fn identity(&self) -> &str {
        "one-shot-1"
    }

    fn create(
        &self,
        _ram: DmaMemory,
        _bus: &mut MmioBus,
        _saved: Option<&[u8]>,
    ) -> Result<Box<dyn Arm926Platform>> {
        Ok(Box::new(Timer))
    }
}

impl Arm926Platform for Timer {
    fn tick(&mut self, now_ns: u64, _dcc: &mut Dcc) -> Result<Lines> {
        Ok(Lines {
            irq: now_ns >= DEADLINE,
            ..Lines::default()
        })
    }

    fn deadline_ns(&self) -> Option<u64> {
        Some(DEADLINE)
    }

    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
}

#[test]
fn an_external_platform_interrupts_at_its_deadline() {
    let image: Vec<u8> = [
        0xe321_f053u32, // msr cpsr_c, #0x53 (enable IRQ)
        0xe280_0001,    // loop: add r0, r0, #1
        0xeaff_fffd,    // b loop
    ]
    .iter()
    .flat_map(|word| word.to_le_bytes())
    .collect();
    for (clock_mode, profile) in [(ClockMode::Retired, false), (ClockMode::Retired, true)] {
        let machine = Handoff {
            name: "native",
            load: 0x100,
            entry: 0x100,
            image: image.clone().into(),
        };
        let config = config(Arm32BoardKind::VersatilePb, clock_mode, profile);
        let mut vm = Vmm::new_arm926(config, Box::new(machine), Arc::new(Timer)).unwrap();
        for _ in 0..3 {
            vm.run_arm926_turn().unwrap();
        }
        // The step at 1000 ns, or 3000 retired instructions, takes the IRQ.
        vm.run_arm926_turn().unwrap();
        assert_native(&vm, 3 * DEADLINE, profile);
        let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
            panic!("expected the ARM926 vCPU");
        };
        assert_eq!(state.regs.pc, 0x18);
        // The program starts with its entry address in R0.
        assert_eq!(state.regs.r[0], 0x100 + 1500);
    }
}
