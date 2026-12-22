//! PC platform: chipset devices, firmware tables and kernel or CD boot.
//!
//! The device set is part of the machine interface and the checkpoint format,
//! so every build contains it. The bootable machine needs `guest-x86_64`.

/// El-Torito (BIOS CD) boot support for legacy/real-mode boot (e.g. TempleOS).
#[cfg(feature = "guest-x86_64")]
pub mod bios_boot;
// On non-x86 hosts, use our local bootparam module
#[cfg(all(
    feature = "guest-x86_64",
    not(any(target_arch = "x86", target_arch = "x86_64"))
))]
mod bootparam;
mod devices;
#[cfg(feature = "guest-x86_64")]
mod machine;

pub(crate) use devices::PcCheckpoint;
pub use devices::PcDevices;
#[cfg(feature = "guest-x86_64")]
pub use machine::{PcMachine, X86_64Arch};
pub(crate) use rax_memory::pc as ram;
pub use rax_platform::pc::acpi;

use crate::memory::{KVM_TSS_IDENTITY_GAP_START, PAGE_SIZE};

pub(crate) const COM1_IRQ: u8 = 4;

/// Physical aperture diverted from RAM to PCI BAR-mapped MMIO when the optional
/// PCI devices are attached. Chosen high (just below the IOAPIC/HPET/LAPIC fixed
/// MMIO at 0xFEC00000+) so it sits above the guest's RAM and per-CPU overflow
/// window, and inside the 32-bit PCI memory window the kernel advertises.
pub(crate) const PCI_MMIO_AP_BASE: u64 = 0xFC00_0000;
pub(crate) const PCI_MMIO_AP_END: u64 = 0xFE00_0000;

/// Guest addresses reserved for KVM's task state segment and identity map.
pub(crate) fn kvm_setup_addresses() -> (u64, u64) {
    let identity_map_addr = KVM_TSS_IDENTITY_GAP_START;
    let tss_addr = KVM_TSS_IDENTITY_GAP_START + PAGE_SIZE;
    (tss_addr, identity_map_addr)
}
