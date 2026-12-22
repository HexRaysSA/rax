//! Checkpoints store the configuration space of every PCI function, so the
//! endpoints of the PC keep their slots, windows, ports and interrupt lines.
use super::*;
use crate::machine::x86_64::pc::PCI_MMIO_AP_BASE;
use crate::memory::vm::GuestAddress;
use rax_digest::{Sha256, hex};

fn devices(enabled: bool) -> PciDevices {
    let memory = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 4096)]).unwrap());
    PciDevices::new(memory, &StorageConfig::default(), enabled).unwrap()
}

#[test]
fn endpoint_topology_matches_saved_checkpoints() {
    const BRIDGE_ONLY: &str = "2223240feac5824720a7f4a3d747faedcb52a79a05790243b629a8132cfabeaf";
    const ALL_ENDPOINTS: &str = "5ec914ca7fc16937c16b7c763e14d41b473b5cc90642e2f5a17e3f21b1c7a67a";
    for (enabled, expected) in [(false, BRIDGE_ONLY), (true, ALL_ENDPOINTS)] {
        let saved = devices(enabled).checkpoint().unwrap();
        assert_eq!(saved.endpoints.is_some(), enabled);
        let digest = hex(Sha256::digest(&saved.bridge.state));
        assert_eq!(digest, expected, "optional endpoints: {enabled}");
    }
}

#[test]
fn memory_windows_start_at_the_pci_aperture() {
    let devices = devices(true);
    let bridge = devices.bridge();
    let mut windows: Vec<_> = bridge
        .lock()
        .unwrap()
        .mmio_ranges()
        .iter()
        .map(|range| (range.base - PCI_MMIO_AP_BASE, range.len))
        .collect();
    windows.sort_unstable();
    // e1000, NVMe and AHCI.
    assert_eq!(
        windows,
        [(0, 0x2_0000), (0x10_0000, 0x2000), (0x20_0000, 0x2000)]
    );
}
