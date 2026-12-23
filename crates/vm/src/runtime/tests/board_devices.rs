//! Port ranges, MMIO windows and host consoles that each board connects.
use super::*;
use crate::config::{CliConfig, MemorySize};
use rax_devices::bus::IoRange;

#[derive(Debug, PartialEq, Eq)]
enum HostConsole {
    Uart16550,
    Pl011,
    S3c,
    Arm926,
}

struct Unused;

impl IoDevice for Unused {
    fn read(&mut self, _: u16) -> u8 {
        0
    }

    fn write(&mut self, _: u16, _: u8) {}
}

fn build(arch: ArchKind) -> Vmm {
    let mut config = VmConfig::from_sources(
        CliConfig {
            arch: Some(arch),
            backend: Some(BackendKind::Emulator),
            // Resume skips loading; configuration still requires an existing file.
            kernel: Some(std::env::current_exe().unwrap()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    config.memory = MemorySize(65536);
    Vmm::new_resume(config).unwrap()
}

/// Ranges of ports below 0x1000 that already have a device. Adjacent devices
/// form one range.
fn occupied_ports(vm: &mut Vmm) -> Vec<(u16, u16)> {
    let mut ranges: Vec<(u16, u16)> = Vec::new();
    for port in 0..0x1000 {
        let range = IoRange { base: port, len: 1 };
        if vm.io_bus.register(range, Box::new(Unused)).is_ok() {
            continue;
        }
        match ranges.last_mut() {
            Some((_, end)) if *end + 1 == port => *end = port,
            _ => ranges.push((port, port)),
        }
    }
    ranges
}

fn console(vm: &Vmm) -> HostConsole {
    match (&vm.pl011, &vm.s3c_uart, &vm.arm926_rx) {
        (Some(_), None, None) => HostConsole::Pl011,
        (None, Some(_), None) => HostConsole::S3c,
        (None, None, Some(_)) => HostConsole::Arm926,
        (None, None, None) => HostConsole::Uart16550,
        _ => panic!("a board selects at most one other console"),
    }
}

#[test]
fn boards_connect_their_devices_at_fixed_addresses() {
    // Every VM owns a PIT, both PICs and a local APIC, because base checkpoints
    // store them for all guests. The software backend has no CPU for the
    // Armv8a32 and CortexR boards.
    const LEGACY_PORTS: &[(u16, u16)] = &[(0x20, 0x21), (0x40, 0x43), (0xa0, 0xa1)];
    const PC_PORTS: &[(u16, u16)] = &[
        (0x00, 0x0f),
        (0x20, 0x21),
        (0x40, 0x43),
        (0x60, 0x61),
        (0x64, 0x64),
        (0x70, 0x71),
        (0x80, 0x8f),
        (0x92, 0x92),
        (0xa0, 0xa1),
        (0xc0, 0xdf),
        (0xe9, 0xe9),
        (0x170, 0x177),
        (0x1f0, 0x1f7),
        (0x376, 0x376),
        (0x3f0, 0x3f7),
        (0x510, 0x511),
        (0xcf8, 0xcff),
    ];
    const LAPIC: (u64, u64) = (0xfee0_0000, 0x1000);

    for (arch, ports, windows, expected) in [
        (
            ArchKind::X86_64,
            PC_PORTS,
            vec![(0xfec0_0000, 0x44), (0xfed0_0000, 0x400), LAPIC],
            HostConsole::Uart16550,
        ),
        (
            ArchKind::Aarch64,
            LEGACY_PORTS,
            vec![(0x0900_0000, 0x1000), LAPIC],
            HostConsole::Pl011,
        ),
        (
            ArchKind::Armv5tej,
            LEGACY_PORTS,
            vec![LAPIC],
            HostConsole::Arm926,
        ),
        (
            ArchKind::Armv7a,
            LEGACY_PORTS,
            vec![LAPIC],
            HostConsole::S3c,
        ),
        (
            ArchKind::CortexM,
            LEGACY_PORTS,
            vec![(0x4000_4000, 8), LAPIC],
            HostConsole::Uart16550,
        ),
        (
            ArchKind::Riscv64,
            LEGACY_PORTS,
            vec![(0x1000_0000, 8), LAPIC],
            HostConsole::Uart16550,
        ),
        (
            ArchKind::Hexagon,
            LEGACY_PORTS,
            vec![(0xf000_0000, 8), LAPIC],
            HostConsole::Uart16550,
        ),
    ] {
        let mut vm = build(arch);
        let connected: Vec<_> = vm
            .mmio_bus
            .ranges()
            .unwrap()
            .iter()
            .map(|range| (range.base, range.len))
            .collect();
        assert_eq!(connected, windows, "{arch:?} MMIO windows");
        assert_eq!(console(&vm), expected, "{arch:?} console");
        assert_eq!(occupied_ports(&mut vm), ports, "{arch:?} ports");
    }
}
