//! Slot-3 solo system instructions. V69 PRM pp.318–319,344–345.
//! The selected command determines which encoded fields are operands.
use super::packet::OpcodeRestriction;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlbCommand {
    Read,
    Write,
    ConditionalWrite,
    Probe,
    Overlap,
    InvalidateAsid,
    AcquireTlb,
    ReleaseTlb,
    AcquireK0,
    ReleaseK0,
}

impl TlbCommand {
    pub(crate) fn opcode(self) -> &'static str {
        use TlbCommand::*;
        match self {
            Read => "Y2_tlbr",
            Write => "Y2_tlbw",
            Probe => "Y2_tlbp",
            ConditionalWrite => "Y5_ctlbw",
            Overlap => "Y5_tlboc",
            InvalidateAsid => "Y5_tlbasidi",
            AcquireTlb => "Y2_tlblock",
            ReleaseTlb => "Y2_tlbunlock",
            AcquireK0 => "Y2_k0lock",
            ReleaseK0 => "Y2_k0unlock",
        }
    }

    fn from_word(word: u32) -> Option<Self> {
        use TlbCommand::*;
        Some(match word & 0xffe0_0000 {
            0x6c00_0000 if word & 0x2000 == 0 => Write,
            0x6c20_0000 => match word & 0xe0 {
                0x20 => AcquireTlb,
                0x40 => ReleaseTlb,
                0x60 => AcquireK0,
                0x80 => ReleaseK0,
                // 0 is BRKPT. Other selectors are reserved.
                _ => return None,
            },
            0x6c40_0000 => Read,
            0x6c80_0000 => Probe,
            0x6ca0_0000 => InvalidateAsid,
            0x6cc0_0000 if word & 0x2000 == 0 => ConditionalWrite,
            0x6ce0_0000 => Overlap,
            _ => return None,
        })
    }

    pub(crate) fn has_pair(self) -> bool {
        matches!(self, Self::Write | Self::ConditionalWrite | Self::Overlap)
    }

    pub(crate) fn has_argument(self) -> bool {
        matches!(
            self,
            Self::Read | Self::Write | Self::ConditionalWrite | Self::Probe | Self::InvalidateAsid
        )
    }

    pub(crate) fn has_result(self) -> bool {
        matches!(
            self,
            Self::Read | Self::ConditionalWrite | Self::Probe | Self::Overlap
        )
    }
}

/// A TLB operation with both halves of each pair in low-to-high order.
/// The argument is a table index or the packed ASID/VPN probe key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbOperation<R> {
    pub command: TlbCommand,
    pub argument: Option<R>,
    pub entry: Option<[R; 2]>,
    pub result: Option<R>,
    pub upper: Option<R>,
}

impl TlbOperation<u8> {
    pub(super) fn decode(word: u32) -> Result<Option<Self>, OpcodeRestriction> {
        let Some(command) = TlbCommand::from_word(word) else {
            return Ok(None);
        };
        let s = ((word >> 16) & 31) as u8;
        let t = ((word >> 8) & 31) as u8;
        let d = (word & 31) as u8;
        if (command.has_pair() && s & 1 != 0) || (command == TlbCommand::Read && d & 1 != 0) {
            return Err(OpcodeRestriction::ReservedSupervisor);
        }
        Ok(Some(Self {
            command,
            argument: command
                .has_argument()
                .then_some(if command.has_pair() { t } else { s }),
            entry: command.has_pair().then_some([s, s + 1]),
            result: command.has_result().then_some(d),
            upper: (command == TlbCommand::Read).then_some(d + 1),
        }))
    }

    pub(crate) fn map<T>(self, mut reg: impl FnMut(u8) -> T) -> TlbOperation<T> {
        TlbOperation {
            command: self.command,
            argument: self.argument.map(&mut reg),
            entry: self.entry.map(|pair| pair.map(&mut reg)),
            result: self.result.map(&mut reg),
            upper: self.upper.map(reg),
        }
    }
}

impl<R: Copy> TlbOperation<R> {
    pub(crate) fn inputs(self, mut read: impl FnMut(R) -> u32) -> (u32, u64) {
        let arg = self.argument.map(&mut read).unwrap_or_default();
        let value = self.entry.map_or(0, |[lo, hi]| {
            u64::from(read(lo)) | (u64::from(read(hi)) << 32)
        });
        (arg, value)
    }

    pub(crate) fn publish(self, value: u64, mut write: impl FnMut(R, u32)) {
        if let Some(dst) = self.result {
            write(dst, value as u32);
        }
        if let Some(dst) = self.upper {
            write(dst, (value >> 32) as u32);
        }
    }
}
