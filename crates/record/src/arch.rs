//! Register files of the recorded architectures.
//!
//! A recording stores registers as 64-bit cells. The description of the cells
//! is part of the file, so a reader does not need this table.

use crate::rule::FlagLayout;
use crate::wire::{Cursor, FormatError, Result, put_varint};
use rax_core::guest::ArchKind;

/// Instruction set of a recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Isa {
    X86_64 = 1,
    Aarch64 = 2,
    Aarch32 = 3,
    Riscv64 = 4,
    CortexM = 5,
    Hexagon = 6,
    Ebpf = 7,
}

impl Isa {
    /// The instruction set of the code of `guest`. An AArch64 CPU that runs
    /// 32-bit code tells that with the mode of each instruction.
    pub fn of(guest: ArchKind) -> Self {
        match guest {
            ArchKind::X86_64 => Self::X86_64,
            ArchKind::Aarch64 => Self::Aarch64,
            ArchKind::Riscv64 => Self::Riscv64,
            ArchKind::Armv7a | ArchKind::Armv8a32 | ArchKind::Armv5tej | ArchKind::CortexR => {
                Self::Aarch32
            }
            ArchKind::CortexM => Self::CortexM,
            ArchKind::Hexagon => Self::Hexagon,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Aarch32 => "arm",
            Self::Riscv64 => "riscv64",
            Self::CortexM => "cortex-m",
            Self::Hexagon => "hexagon",
            Self::Ebpf => "ebpf",
        }
    }

    fn from_code(code: u8) -> Result<Self> {
        Ok(match code {
            1 => Self::X86_64,
            2 => Self::Aarch64,
            3 => Self::Aarch32,
            4 => Self::Riscv64,
            5 => Self::CortexM,
            6 => Self::Hexagon,
            7 => Self::Ebpf,
            _ => return Err(FormatError::Unsupported("architecture".into())),
        })
    }
}

/// Which values share a stream in a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Class {
    Scalar = 0,
    Flags = 1,
    Vector = 2,
}

/// A register and the cells that hold it, least significant cell first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Register {
    pub name: String,
    pub class: Class,
    /// Index of the first cell.
    pub cell: u16,
    pub bits: u16,
}

impl Register {
    pub fn cells(&self) -> u16 {
        self.bits.div_ceil(64)
    }
}

/// The cells of an architecture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Architecture {
    pub isa: Isa,
    pub registers: Vec<Register>,
    /// Number of cells.
    pub cells: usize,
    /// Cell of the status flags.
    pub flags: Option<u16>,
}

/// Cells of [`Architecture::x86_64`].
pub mod x86_64 {
    pub const RAX: u16 = 0;
    pub const RCX: u16 = 1;
    pub const RDX: u16 = 2;
    pub const RBX: u16 = 3;
    pub const RSP: u16 = 4;
    pub const RBP: u16 = 5;
    pub const RSI: u16 = 6;
    pub const RDI: u16 = 7;
    pub const R11: u16 = 11;
    pub const RFLAGS: u16 = 16;
    pub const FS_BASE: u16 = 17;
    pub const GS_BASE: u16 = 18;
    /// Four cells for each of YMM0 to YMM15.
    pub const YMM: u16 = 19;
    pub const CELLS: usize = YMM as usize + 64;
}

/// Cells of [`Architecture::aarch64`].
pub mod aarch64 {
    pub const X0: u16 = 0;
    pub const SP: u16 = 31;
    pub const PSTATE: u16 = 32;
    pub const TPIDR_EL0: u16 = 33;
    /// Two cells for each of V0 to V31.
    pub const V: u16 = 34;
    pub const CELLS: usize = V as usize + 64;
}

/// Cells of [`Architecture::riscv64`].
pub mod riscv64 {
    /// X1 to X31. X0 has no cell.
    pub const X1: u16 = 0;
    /// F0 to F31.
    pub const F0: u16 = 31;
    pub const FCSR: u16 = 63;
    pub const CELLS: usize = 64;
}

/// Cells of [`Architecture::aarch32`].
pub mod aarch32 {
    /// R0 to R14.
    pub const R0: u16 = 0;
    pub const SP: u16 = 13;
    pub const LR: u16 = 14;
    pub const CPSR: u16 = 15;
    /// D0 to D31.
    pub const D0: u16 = 16;
    pub const CELLS: usize = 48;
}

fn register(name: impl Into<String>, class: Class, cell: u16, bits: u16) -> Register {
    Register {
        name: name.into(),
        class,
        cell,
        bits,
    }
}

impl Architecture {
    /// The architecture of a guest. It has no cells if its registers are not
    /// described here.
    pub fn of(guest: ArchKind) -> Self {
        match Isa::of(guest) {
            Isa::X86_64 => Self::x86_64(),
            Isa::Aarch64 => Self::aarch64(),
            Isa::Riscv64 => Self::riscv64(),
            Isa::Aarch32 => Self::aarch32(),
            isa => Self::new(isa, Vec::new(), None),
        }
    }

    pub fn x86_64() -> Self {
        let names = [
            "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11",
            "r12", "r13", "r14", "r15",
        ];
        let mut registers: Vec<Register> = (0..).zip(names).map(scalar).collect();
        registers.push(register("rflags", Class::Flags, x86_64::RFLAGS, 64));
        registers.push(register("fs_base", Class::Scalar, x86_64::FS_BASE, 64));
        registers.push(register("gs_base", Class::Scalar, x86_64::GS_BASE, 64));
        registers.extend((0..16).map(|index| {
            let cell = x86_64::YMM + 4 * index;
            register(format!("ymm{index}"), Class::Vector, cell, 256)
        }));
        Self::new(Isa::X86_64, registers, Some(x86_64::RFLAGS))
    }

    pub fn aarch64() -> Self {
        let mut registers: Vec<Register> = (0..31)
            .map(|index| register(format!("x{index}"), Class::Scalar, index, 64))
            .collect();
        registers.push(register("sp", Class::Scalar, aarch64::SP, 64));
        registers.push(register("pstate", Class::Flags, aarch64::PSTATE, 64));
        registers.push(register("tpidr_el0", Class::Scalar, aarch64::TPIDR_EL0, 64));
        registers.extend((0..32).map(|index| {
            let cell = aarch64::V + 2 * index;
            register(format!("v{index}"), Class::Vector, cell, 128)
        }));
        Self::new(Isa::Aarch64, registers, Some(aarch64::PSTATE))
    }

    pub fn riscv64() -> Self {
        let mut registers: Vec<Register> = (1..32)
            .map(|index| register(format!("x{index}"), Class::Scalar, index - 1, 64))
            .collect();
        registers.extend((0..32).map(|index| {
            let cell = riscv64::F0 + index;
            register(format!("f{index}"), Class::Vector, cell, 64)
        }));
        registers.push(register("fcsr", Class::Scalar, riscv64::FCSR, 32));
        Self::new(Isa::Riscv64, registers, None)
    }

    pub fn aarch32() -> Self {
        let mut registers: Vec<Register> = (0..15)
            .map(|index| register(format!("r{index}"), Class::Scalar, index, 32))
            .collect();
        registers.push(register("cpsr", Class::Flags, aarch32::CPSR, 32));
        registers.extend((0..32).map(|index| {
            let cell = aarch32::D0 + index;
            register(format!("d{index}"), Class::Vector, cell, 64)
        }));
        Self::new(Isa::Aarch32, registers, Some(aarch32::CPSR))
    }

    fn new(isa: Isa, registers: Vec<Register>, flags: Option<u16>) -> Self {
        let cells = registers
            .iter()
            .map(|register| usize::from(register.cells()))
            .sum();
        Self {
            isa,
            registers,
            cells,
            flags,
        }
    }

    pub fn flag_layout(&self) -> FlagLayout {
        match (self.flags, self.isa) {
            (None, _) => FlagLayout::None,
            (Some(_), Isa::X86_64) => FlagLayout::X86,
            (Some(_), _) => FlagLayout::Arm,
        }
    }

    /// The class of every cell.
    pub fn classes(&self) -> Vec<Class> {
        let mut classes = vec![Class::Scalar; self.cells];
        for register in &self.registers {
            let first = usize::from(register.cell);
            classes[first..first + usize::from(register.cells())].fill(register.class);
        }
        classes
    }

    /// The register that holds `cell`.
    pub fn register_of(&self, cell: u16) -> Option<&Register> {
        self.registers
            .iter()
            .find(|register| (register.cell..register.cell + register.cells()).contains(&cell))
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = vec![self.isa as u8];
        put_varint(&mut out, self.flags.map_or(0, |cell| u64::from(cell) + 1));
        put_varint(&mut out, self.registers.len() as u64);
        for register in &self.registers {
            put_varint(&mut out, register.name.len() as u64);
            out.extend_from_slice(register.name.as_bytes());
            out.push(register.class as u8);
            put_varint(&mut out, u64::from(register.bits));
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(bytes);
        let isa = Isa::from_code(cursor.u8()?)?;
        let flags = cursor.below(1 << 15, "cell of the flags")?;
        let count = cursor.count(3)?;
        let mut registers = Vec::with_capacity(count);
        let mut cell = 0u16;
        for _ in 0..count {
            let length = cursor.count(1)?;
            let name = std::str::from_utf8(cursor.take(length)?)
                .map_err(|_| FormatError::Invalid("register name"))?
                .to_owned();
            let class = match cursor.u8()? {
                0 => Class::Scalar,
                1 => Class::Flags,
                2 => Class::Vector,
                _ => return Err(FormatError::Invalid("register class")),
            };
            let bits = cursor.below(4097, "register width")? as u16;
            if bits == 0 {
                return Err(FormatError::Invalid("register width"));
            }
            let register = register(name, class, cell, bits);
            cell = cell
                .checked_add(register.cells())
                .filter(|cell| *cell < 1 << 14)
                .ok_or(FormatError::Invalid("too many registers"))?;
            registers.push(register);
        }
        cursor.finish()?;
        let flags = flags.checked_sub(1).map(|flags| flags as u16);
        if flags.is_some_and(|flags| flags >= cell) {
            return Err(FormatError::Invalid("cell of the flags"));
        }
        Ok(Self::new(isa, registers, flags))
    }
}

fn scalar((cell, name): (u16, &str)) -> Register {
    register(name, Class::Scalar, cell, 64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_constants_match_the_tables() {
        let cell = |architecture: &Architecture, name: &str| {
            let register = architecture.registers.iter().find(|r| r.name == name);
            register.unwrap().cell
        };
        let x86 = Architecture::x86_64();
        assert_eq!(x86.cells, x86_64::CELLS);
        assert_eq!(cell(&x86, "rflags"), x86_64::RFLAGS);
        assert_eq!(cell(&x86, "gs_base"), x86_64::GS_BASE);
        assert_eq!(cell(&x86, "ymm1"), x86_64::YMM + 4);
        let arm = Architecture::aarch64();
        assert_eq!(arm.cells, aarch64::CELLS);
        assert_eq!(cell(&arm, "sp"), aarch64::SP);
        assert_eq!(cell(&arm, "v3"), aarch64::V + 6);
        let riscv = Architecture::riscv64();
        assert_eq!(riscv.cells, riscv64::CELLS);
        assert_eq!(cell(&riscv, "x2"), riscv64::X1 + 1);
        assert_eq!(cell(&riscv, "fcsr"), riscv64::FCSR);
        let arm = Architecture::aarch32();
        assert_eq!(arm.cells, aarch32::CELLS);
        assert_eq!(cell(&arm, "cpsr"), aarch32::CPSR);
    }

    #[test]
    fn descriptions_round_trip() {
        for architecture in [
            Architecture::x86_64(),
            Architecture::aarch64(),
            Architecture::riscv64(),
            Architecture::aarch32(),
        ] {
            let bytes = architecture.encode();
            assert_eq!(Architecture::decode(&bytes).as_ref(), Ok(&architecture));
            for length in 0..bytes.len() {
                assert!(Architecture::decode(&bytes[..length]).is_err());
            }
        }
    }
}
