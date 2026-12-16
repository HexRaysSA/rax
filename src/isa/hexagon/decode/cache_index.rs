//! Register-only maintenance ports. The opcode fixes both the direction
//! of the transfer and whether an additional register is present.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheIndex<R, C> {
    pub command: C,
    pub index: R,
    pub value: Option<R>,
    pub dst: Option<R>,
}

impl<C> CacheIndex<u8, C> {
    pub(crate) fn map<T>(self, mut reg: impl FnMut(u8) -> T) -> CacheIndex<T, C> {
        CacheIndex {
            command: self.command,
            index: reg(self.index),
            value: self.value.map(&mut reg),
            dst: self.dst.map(reg),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagArray {
    Data,
    L2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagAction {
    Read,
    Write,
    Clean,
    Invalidate,
    CleanInvalidate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TagCommand {
    pub array: TagArray,
    pub action: TagAction,
}

pub type TagOperation<R> = CacheIndex<R, TagCommand>;

impl TagCommand {
    pub(crate) fn opcode(self) -> &'static str {
        use TagAction::*;
        use TagArray::*;
        match (self.array, self.action) {
            (Data, Read) => "Y2_dctagr",
            (Data, Write) => "Y2_dctagw",
            (Data, Clean) => "Y2_dccleanidx",
            (Data, Invalidate) => "Y2_dcinvidx",
            (Data, CleanInvalidate) => "Y2_dccleaninvidx",
            (L2, Read) => "Y4_l2tagr",
            (L2, Write) => "Y4_l2tagw",
            (L2, Clean) => "Y5_l2cleanidx",
            (L2, Invalidate) => "Y5_l2invidx",
            (L2, CleanInvalidate) => "Y2_l2cleaninvidx",
        }
    }
    pub(crate) fn has_input(self) -> bool {
        self.action == TagAction::Write
    }
    pub(crate) fn reads_array(self) -> bool {
        self.action == TagAction::Read
    }
}

impl TagOperation<u8> {
    /// V69 PRM pp.315, 328 and 332. Only L2TAGW fixes bit 13.
    pub(super) fn decode(word: u32) -> Option<Self> {
        use TagAction::*;
        use TagArray::*;
        let (array, action) = match word & 0xffe0_0000 {
            0xa220_0000 => (Data, Clean),
            0xa240_0000 => (Data, Invalidate),
            0xa260_0000 => (Data, CleanInvalidate),
            0xa400_0000 => (Data, Write),
            0xa420_0000 => (Data, Read),
            0xa440_0000 if word & 0x2000 == 0 => (L2, Write),
            0xa460_0000 => (L2, Read),
            0xa620_0000 => (L2, Clean),
            0xa640_0000 => (L2, Invalidate),
            0xa860_0000 => (L2, CleanInvalidate),
            _ => return None,
        };
        let command = TagCommand { array, action };
        Some(Self {
            command,
            index: ((word >> 16) & 31) as u8,
            value: command.has_input().then_some(((word >> 8) & 31) as u8),
            dst: command.reads_array().then_some((word & 31) as u8),
        })
    }
}
