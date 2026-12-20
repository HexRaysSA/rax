//! PE machine identifiers, pointer widths and processor architecture codes.

use rax_user_core::image::pe::{
    IMAGE_FILE_MACHINE_AMD64, IMAGE_FILE_MACHINE_ARM64, IMAGE_FILE_MACHINE_I386,
};

/// A Windows guest architecture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WinArch {
    /// 32-bit x86 (a WoW64 process).
    X86,
    /// x64 (AMD64).
    X64,
    /// ARM64.
    Arm64,
}

/// `PROCESSOR_ARCHITECTURE_INTEL`.
pub const PROCESSOR_ARCHITECTURE_INTEL: u16 = 0;
/// `PROCESSOR_ARCHITECTURE_AMD64`.
pub const PROCESSOR_ARCHITECTURE_AMD64: u16 = 9;
/// `PROCESSOR_ARCHITECTURE_ARM64`.
pub const PROCESSOR_ARCHITECTURE_ARM64: u16 = 12;

/// The WoW64 FS selector (GDT entry 10, RPL 3) that maps the 32-bit TEB.
pub const WOW64_FS_SELECTOR: u16 = 0x53;
/// GDT index of [`WOW64_FS_SELECTOR`].
pub const WOW64_FS_GDT_INDEX: usize = 10;

impl WinArch {
    /// All architectures.
    pub const ALL: [WinArch; 3] = [WinArch::X86, WinArch::X64, WinArch::Arm64];

    /// The architecture of `IMAGE_FILE_HEADER.Machine`, if supported.
    pub fn from_machine(machine: u16) -> Option<Self> {
        match machine {
            IMAGE_FILE_MACHINE_I386 => Some(WinArch::X86),
            IMAGE_FILE_MACHINE_AMD64 => Some(WinArch::X64),
            IMAGE_FILE_MACHINE_ARM64 => Some(WinArch::Arm64),
            _ => None,
        }
    }

    /// `IMAGE_FILE_MACHINE_*`.
    pub fn machine(self) -> u16 {
        match self {
            WinArch::X86 => IMAGE_FILE_MACHINE_I386,
            WinArch::X64 => IMAGE_FILE_MACHINE_AMD64,
            WinArch::Arm64 => IMAGE_FILE_MACHINE_ARM64,
        }
    }

    /// Pointer size in bytes.
    pub fn ptr_size(self) -> u64 {
        match self {
            WinArch::X86 => 4,
            WinArch::X64 | WinArch::Arm64 => 8,
        }
    }

    /// Whether pointers are 64 bits wide.
    pub fn is64(self) -> bool {
        self != WinArch::X86
    }

    /// Truncates `v` to the pointer width.
    pub fn ptr(self, v: u64) -> u64 {
        match self {
            WinArch::X86 => v & 0xFFFF_FFFF,
            _ => v,
        }
    }

    /// Canonical short name.
    pub fn name(self) -> &'static str {
        match self {
            WinArch::X86 => "x86",
            WinArch::X64 => "x64",
            WinArch::Arm64 => "arm64",
        }
    }

    /// `SYSTEM_INFO.wProcessorArchitecture` a process of this architecture
    /// observes (`GetNativeSystemInfo` of a WoW64 process reports the host).
    pub fn processor_architecture(self) -> u16 {
        match self {
            WinArch::X86 => PROCESSOR_ARCHITECTURE_INTEL,
            WinArch::X64 => PROCESSOR_ARCHITECTURE_AMD64,
            WinArch::Arm64 => PROCESSOR_ARCHITECTURE_ARM64,
        }
    }

    /// The `PROCESSOR_ARCHITECTURE` environment variable's value.
    pub fn env_name(self) -> &'static str {
        match self {
            WinArch::X86 => "x86",
            WinArch::X64 => "AMD64",
            WinArch::Arm64 => "ARM64",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::WinArch;

    #[test]
    fn pe_machine_selects_the_guest_pointer_width() {
        let cases = [
            (WinArch::X86, 0x014c, 4, 0x7654_3210),
            (WinArch::X64, 0x8664, 8, 0xfedc_ba98_7654_3210),
            (WinArch::Arm64, 0xaa64, 8, 0xfedc_ba98_7654_3210),
        ];

        assert_eq!(WinArch::ALL, cases.map(|(arch, ..)| arch));
        for (arch, machine, width, pointer) in cases {
            assert_eq!(WinArch::from_machine(machine), Some(arch));
            assert_eq!(arch.machine(), machine);
            assert_eq!(arch.ptr_size(), width);
            assert_eq!(arch.ptr(0xfedc_ba98_7654_3210), pointer);
        }

        assert_eq!(WinArch::from_machine(0), None);
    }
}

impl std::fmt::Display for WinArch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}
