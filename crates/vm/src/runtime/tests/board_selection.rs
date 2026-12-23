//! The board and the vCPU that each configuration and `RAX_MACHINE` value start.
use super::*;
use crate::config::{Arm32BoardKind, CliConfig, MemorySize};
use rax_contracts::backend_context::{
    GSC_CONTEXT as GSC, INTEGRATORCP_CONTEXT as INTEGRATOR, RISCV_CONTEXT as RISCV,
    S3C64XX_CONTEXT as S3C, S5L8900_CONTEXT as S5L, VERSATILEPB_CONTEXT as VERSATILE,
};
use std::path::PathBuf;
use vm_memory::{Bytes, GuestAddress};

const PROBE: &str = "RAX_BOARD_SELECTION_PROBE";

/// Run `label` again in a process whose `RAX_MACHINE` is `selector`. Other
/// tests of this process read the same variable. Returns true in the child.
fn child(label: &str, selector: Option<&str>) -> bool {
    if std::env::var(PROBE).as_deref() == Ok(label) {
        return true;
    }
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    for (name, _) in std::env::vars_os() {
        let name = name.to_string_lossy();
        if ["RAX_GSC_", "RAX_S5L_"].iter().any(|p| name.starts_with(p)) {
            command.env_remove(&*name);
        }
    }
    command
        .args([
            &format!("runtime::tests::board_selection::{label}"),
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env_remove("RAX_MACHINE")
        .env(PROBE, label);
    if let Some(selector) = selector {
        command.env("RAX_MACHINE", selector);
    }
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("1 passed; 0 failed"),
        "RAX_MACHINE={selector:?}: {:?}\n{stdout}\n{stderr}",
        output.status,
    );
    false
}

fn config(arch: ArchKind, arm_board: Option<Arm32BoardKind>, kernel: PathBuf) -> VmConfig {
    VmConfig::from_sources(
        CliConfig {
            arch: Some(arch),
            backend: Some(BackendKind::Emulator),
            kernel: Some(kernel),
            memory: Some(MemorySize(128 << 20)),
            vcpus: Some(1),
            arm_board,
            ..Default::default()
        },
        None,
    )
    .unwrap()
}

/// Configure a board whose image is not loaded. Configuration still requires an
/// existing file.
fn unloaded(arch: ArchKind, arm_board: Option<Arm32BoardKind>) -> VmConfig {
    config(arch, arm_board, std::env::current_exe().unwrap())
}

/// Architecture, `arm_board`, machine name and kind of the vCPU state.
type Case = (ArchKind, Option<Arm32BoardKind>, &'static str, u32);

/// Boards that start under the `RAX_MACHINE` value of this process.
fn cases() -> &'static [Case] {
    use ArchKind::{Armv5tej, Armv7a, Riscv64};
    use Arm32BoardKind::{IntegratorCp, S3c64xx, S5l8900, VersatilePb};

    match std::env::var("RAX_MACHINE").as_deref() {
        Err(_) => &[
            (Armv5tej, None, "versatilepb", VERSATILE),
            (Armv5tej, Some(VersatilePb), "versatilepb", VERSATILE),
            (Armv5tej, Some(IntegratorCp), "integratorcp", INTEGRATOR),
            (Armv7a, None, "armv7a", S3C),
            (Armv7a, Some(S3c64xx), "armv7a", S3C),
            (Armv7a, Some(S5l8900), "s5l8900", S5L),
            (Riscv64, None, "riscv64", RISCV),
        ],
        Ok("integratorcp") => &[
            (Armv5tej, None, "integratorcp", INTEGRATOR),
            (Armv5tej, Some(VersatilePb), "versatilepb", VERSATILE),
        ],
        Ok("s5l8900") => &[
            (Armv7a, None, "s5l8900", S5L),
            (Armv7a, Some(S3c64xx), "armv7a", S3C),
            (Riscv64, None, "riscv64", RISCV),
        ],
        Ok("gsc") => &[
            (Riscv64, None, "gsc", GSC),
            (Armv7a, None, "armv7a", S3C),
            (Armv7a, Some(S5l8900), "s5l8900", S5L),
        ],
        Ok(selector) => panic!("unexpected selector {selector}"),
    }
}

#[test]
fn machine_and_vcpu_follow_the_same_board_selector() {
    let label = "machine_and_vcpu_follow_the_same_board_selector";
    for selector in [None, Some("integratorcp"), Some("s5l8900"), Some("gsc")] {
        if !child(label, selector) {
            continue;
        }
        for &(arch, board, name, kind) in cases() {
            let config = unloaded(arch, board);
            let machine = crate::machine::from_config(&config);
            assert_eq!(machine.name(), name, "{arch:?} {board:?}");
            let vm = Vmm::new_resume(config).unwrap();
            let context = vm.vcpus[0].capture_backend_context().unwrap().unwrap();
            assert_eq!(context.kind, kind, "{arch:?} {board:?}");
        }
        return;
    }
}

/// The board comes from the configuration alone. The S3C64xx machine rejects
/// this image because it has no device tree.
#[test]
fn configured_s5l8900_board_boots_iboot() {
    if !child("configured_s5l8900_board_boots_iboot", None) {
        return;
    }
    let directory =
        std::env::temp_dir().join(format!("rax-board-selection-{}", std::process::id()));
    std::fs::create_dir(&directory).unwrap();
    let kernel = directory.join("iboot");
    let image: Vec<u8> = (0..64).collect();
    std::fs::write(&kernel, &image).unwrap();

    let vm = |board| Vmm::new(config(ArchKind::Armv7a, Some(board), kernel.clone()));
    let s3c64xx = vm(Arm32BoardKind::S3c64xx).err().map(|e| e.to_string());
    let s5l8900 = vm(Arm32BoardKind::S5l8900);
    std::fs::remove_dir_all(&directory).unwrap();

    assert!(s3c64xx.unwrap().contains("requires --dtb"));
    let mut vm = s5l8900.unwrap();
    let mut loaded = [0; 64];
    vm.guest_mem
        .memory()
        .read_slice(&mut loaded, GuestAddress(0x1800_0000))
        .unwrap();
    assert_eq!(loaded[..], image);
    let CpuState::Aarch32(state) = vm.vcpus[0].get_state().unwrap() else {
        panic!("expected AArch32 state");
    };
    assert_eq!(state.regs.pc, 0x1800_0000);
    assert_eq!(state.regs.r[..3], [0, 0xffff_ffff, 0]);
    assert_eq!(state.regs.cpsr, 0xd3);
}

/// Base checkpoints contain the 16550 of every board with its address, even
/// where another device is the console.
#[test]
fn samsung_boards_record_the_same_unused_uart() {
    let mut expected = Serial16550::new(0x3f8);
    expected.set_mmio_base(0x7f00_5000);
    let expected = rax_core::codec::serialize(&expected).unwrap();
    for board in [Arm32BoardKind::S3c64xx, Arm32BoardKind::S5l8900] {
        let vm = Vmm::new_resume(unloaded(ArchKind::Armv7a, Some(board))).unwrap();
        let recorded = rax_core::codec::serialize(&*vm.serial.lock().unwrap()).unwrap();
        assert_eq!(recorded, expected, "{board:?}");
    }
}
