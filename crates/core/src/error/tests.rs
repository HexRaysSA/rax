use std::error::Error as _;
use std::io;

use vm_memory::GuestAddress;
use vm_memory::mmap::FromRangesError;

use super::{Error, GuestMemoryFault, MemoryAccessKind};

/// Each variant's message, and its source's message if it has one.
#[test]
fn messages_and_sources() {
    let fault = GuestMemoryFault::unmapped(0x1000, 4, MemoryAccessKind::Read);
    let cases: Vec<(Error, &str, Option<&str>)> = vec![
        (
            io::Error::other("disk").into(),
            "I/O error: disk",
            Some("disk"),
        ),
        (
            vm_memory::GuestMemoryError::InvalidGuestAddress(GuestAddress(16)).into(),
            "Guest memory error: Guest memory error: invalid guest address 16",
            Some("Guest memory error: invalid guest address 16"),
        ),
        (
            FromRangesError::InvalidGuestRegion.into(),
            "Guest memory creation error: Combination of guest address and region length invalid (would overflow)",
            Some("Combination of guest address and region length invalid (would overflow)"),
        ),
        (
            Error::InvalidConfig("cpus".into()),
            "Invalid configuration: cpus",
            None,
        ),
        (
            Error::DeviceOverlap {
                base: 0x3f8,
                len: 16,
            },
            "Device port range overlaps existing device: base=0x3f8, len=0x10",
            None,
        ),
        (
            Error::MmioOverlap {
                base: 0xfec0_0000,
                len: 0x1000,
            },
            "Device MMIO range overlaps existing device: base=0xfec00000, len=0x1000",
            None,
        ),
        (
            Error::DeviceNotFound {
                port: 0x80,
                size: 4,
            },
            "No device mapped for port=0x80, size=4",
            None,
        ),
        (
            Error::KernelLoad("too large".into()),
            "Kernel load error: too large",
            None,
        ),
        (
            fault.into(),
            "Emulator error: failed to read at 0x1000: physical range is unmapped",
            Some("failed to read at 0x1000: physical range is unmapped"),
        ),
        (
            Error::InvalidInstruction {
                pc: 0x40,
                diagnosis: "ud2".into(),
            },
            "invalid instruction at 0x40: ud2",
            None,
        ),
        (
            Error::FaultDelivery {
                fault: Box::new(fault.into()),
                diagnosis: "double fault".into(),
            },
            "Emulator error: double fault",
            None,
        ),
        (
            Error::Emulator("halted".into()),
            "Emulator error: halted",
            None,
        ),
        (
            Error::HexagonMachineCheck {
                cause: 0x44,
                address: 0x80,
            },
            "Hexagon virtual machine check 0x44 at logical address 0x80",
            None,
        ),
        (
            Error::PageFault {
                vaddr: 0xdead_0000,
                error_code: 6,
            },
            "Page fault at vaddr 0xdead0000 (error_code=0x6)",
            None,
        ),
        (
            Error::AlignmentFault {
                pc: 0x100,
                address: 0x203,
                alignment: 8,
                access: MemoryAccessKind::Write,
            },
            "unaligned write at 0x203 (requires 8-byte alignment; pc=0x100)",
            None,
        ),
        (
            Error::GeneralProtection { error_code: 0x18 },
            "General protection fault (error_code=0x18)",
            None,
        ),
        (
            Error::GuestEvent { vector: 14 },
            "guest event vector 14 reported to the user-mode embedder",
            None,
        ),
    ];
    for (error, message, source) in cases {
        assert_eq!(error.to_string(), message);
        assert_eq!(
            error.source().map(ToString::to_string).as_deref(),
            source,
            "{message}"
        );
    }
}

#[cfg(all(feature = "kvm", target_os = "linux", target_arch = "x86_64"))]
#[test]
fn kvm_errors_keep_their_source() {
    let inner = kvm_ioctls::Error::new(22); // EINVAL
    let message = inner.to_string();
    let error = Error::from(inner);
    assert_eq!(error.to_string(), format!("KVM error: {message}"));
    assert_eq!(error.source().unwrap().to_string(), message);
}
