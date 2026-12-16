//! Slot 2, solo. V69 PRM pp.324–326 and the LLVM Hexagon ICDATAW
//! HasV66 predicate. Parse and dash bits never select a command.
use super::{HexagonIsa, isa_version, packet::OpcodeRestriction};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IcacheCommand {
    ReadTag,
    ReadData,
    WriteTag,
    WriteData,
    InvalidateIndex,
}

impl IcacheCommand {
    pub(crate) fn opcode(self) -> &'static str {
        match self {
            Self::ReadTag => "Y2_ictagr",
            Self::ReadData => "Y2_icdatar",
            Self::WriteTag => "Y2_ictagw",
            Self::WriteData => "Y2_icdataw",
            Self::InvalidateIndex => "Y2_icinvidx",
        }
    }

    pub(crate) fn reads_array(self) -> bool {
        matches!(self, Self::ReadTag | Self::ReadData)
    }

    pub(crate) fn has_input(self) -> bool {
        matches!(self, Self::WriteTag | Self::WriteData)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IcacheOperation<R> {
    pub command: IcacheCommand,
    pub index: R,
    pub value: Option<R>,
    pub dst: Option<R>,
}

impl IcacheOperation<u8> {
    pub(super) fn decode(word: u32, isa: HexagonIsa) -> Result<Option<Self>, OpcodeRestriction> {
        use IcacheCommand::*;
        let command = match word & 0xffe0_0000 {
            0x55e0_0000 => ReadTag,
            0x55a0_0000 => ReadData,
            0x55c0_0000 if word & 0x2000 == 0 => WriteTag,
            0x55c0_0000 if isa_version(isa) >= 66 => WriteData,
            0x55c0_0000 => return Err(OpcodeRestriction::InstructionCacheData),
            0x56c0_0000 if word & 0x3800 == 0x0800 => InvalidateIndex,
            _ => return Ok(None),
        };
        Ok(Some(Self {
            command,
            index: ((word >> 16) & 31) as u8,
            value: command.has_input().then_some(((word >> 8) & 31) as u8),
            dst: command.reads_array().then_some((word & 31) as u8),
        }))
    }

    pub(crate) fn map<T>(self, mut reg: impl FnMut(u8) -> T) -> IcacheOperation<T> {
        IcacheOperation {
            command: self.command,
            index: reg(self.index),
            value: self.value.map(&mut reg),
            dst: self.dst.map(reg),
        }
    }
}
