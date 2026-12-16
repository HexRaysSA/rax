//! DMA version 1. V69 PRM p.364 and the Hexagon system opcode table.
//! The low opcode bit at bit 8 distinguishes the two synchronizers.
use super::{HexagonIsa, isa_version, packet::OpcodeRestriction};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaCommand {
    ReadConfig,
    WriteConfig,
    Sync,
    TlbSync,
}

impl DmaCommand {
    pub(crate) fn opcode(self) -> &'static str {
        match self {
            Self::ReadConfig => "Y6_dmcfgrd",
            Self::WriteConfig => "Y6_dmcfgwr",
            Self::Sync => "Y6_dmsyncht",
            Self::TlbSync => "Y6_dmtlbsynch",
        }
    }

    pub(crate) fn synchronizes(self) -> bool {
        matches!(self, Self::Sync | Self::TlbSync)
    }

    pub(crate) fn registers(self) -> (bool, bool, bool) {
        match self {
            Self::ReadConfig => (true, false, true),
            Self::WriteConfig => (true, true, false),
            Self::Sync | Self::TlbSync => (false, false, true),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaOperation<R> {
    pub command: DmaCommand,
    pub first: Option<R>,
    pub second: Option<R>,
    pub dst: Option<R>,
}

impl DmaOperation<u8> {
    pub(super) fn decode(word: u32, isa: HexagonIsa) -> Result<Option<Self>, OpcodeRestriction> {
        use DmaCommand::*;
        let command = match word & 0xffe0_00e0 {
            0xa800_00a0 => ReadConfig,
            0xa800_00c0 => WriteConfig,
            0xa800_00e0 if word & 0x100 == 0 => Sync,
            0xa800_00e0 => TlbSync,
            _ => return Ok(None),
        };
        if isa_version(isa) < 68 {
            return Err(OpcodeRestriction::Dma);
        }
        let (s, t, d) = command.registers();
        Ok(Some(Self {
            command,
            first: s.then_some(((word >> 16) & 31) as u8),
            second: t.then_some(((word >> 8) & 31) as u8),
            dst: d.then_some((word & 31) as u8),
        }))
    }

    pub(crate) fn map<T>(self, mut reg: impl FnMut(u8) -> T) -> DmaOperation<T> {
        DmaOperation {
            command: self.command,
            first: self.first.map(&mut reg),
            second: self.second.map(&mut reg),
            dst: self.dst.map(reg),
        }
    }
}
