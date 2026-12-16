//! System operations. ICINVA uses the generated User decoder and
//! shares the checked system operand representation after lifting.
//! V69 PRM pp.314,326,329,334. Ignore dash bits, keep parse bits for
//! the packet decoder and do not inherit an immediate extender.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    Instruction,
    Data,
    Unified,
}

/// V69 SYSTEM slot 3. STOP and WAIT retain Rs in the encoding for
/// compatibility, but neither instruction reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadCommand {
    Stop,
    Start,
    Nmi,
    Wait,
    Resume,
}

impl ThreadCommand {
    pub(crate) fn uses_mask(self) -> bool {
        matches!(self, Self::Start | Self::Nmi | Self::Resume)
    }

    pub(crate) fn opcode(self) -> &'static str {
        match self {
            Self::Stop => "Y2_stop",
            Self::Start => "Y2_start",
            Self::Nmi => "Y4_nmi",
            Self::Wait => "Y2_wait",
            Self::Resume => "Y2_resume",
        }
    }

    fn decode(word: u32) -> Option<Self> {
        Some(match word & 0xffe0_00e0 {
            0x6460_0000 => Self::Stop,
            0x6460_0020 => Self::Start,
            0x6460_0040 => Self::Nmi,
            0x6440_0000 => Self::Wait,
            0x6440_0020 => Self::Resume,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2GlobalCommand {
    Unlock,
    Clean,
    CleanInvalidate,
}

impl L2GlobalCommand {
    pub(crate) fn opcode(self, ranged: bool) -> &'static str {
        match (self, ranged) {
            (Self::Unlock, _) => "Y5_l2gunlock",
            (Self::Clean, false) => "Y5_l2gclean",
            (Self::Clean, true) => "Y6_l2gcleanpa",
            (Self::CleanInvalidate, false) => "Y5_l2gcleaninv",
            (Self::CleanInvalidate, true) => "Y6_l2gcleaninvpa",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemOperation<R> {
    Dma(super::DmaOperation<R>),
    /// L6_memcpy. Both addresses and the length-minus-one modifier are
    /// read at packet entry. The destination is memory, never a GPR.
    MemoryCopy {
        destination: R,
        source: R,
        modifier: R,
    },
    /// L2LOCKA has a late predicate result. L2UNLOCKA has no result.
    L2Address {
        base: R,
        predicate: Option<R>,
    },
    /// Rtt holds the low-word physical page mask and high-word match.
    L2Global {
        command: L2GlobalCommand,
        pages: Option<[R; 2]>,
    },
    Thread {
        command: ThreadCommand,
        mask: Option<R>,
    },
    Invalidate(Cache),
    InstructionCache(super::IcacheOperation<R>),
    CacheTag(super::TagOperation<R>),
    InvalidateAddress {
        base: R,
    },
    Tlb(super::TlbOperation<R>),
    PhysicalLoad {
        dst: R,
        low: R,
        high: R,
    },
}

impl SystemOperation<u8> {
    pub(super) fn decode_global(
        word: u32,
    ) -> Result<Option<Self>, super::packet::OpcodeRestriction> {
        use L2GlobalCommand::*;
        let (command, ranged) = match word & 0xffe0_1c00 {
            0xa820_0800 => (Unlock, false),
            0xa820_1000 => (Clean, false),
            0xa820_1800 => (CleanInvalidate, false),
            _ if word & 0xffe0_0000 == 0xa6a0_0000 => (Clean, true),
            _ if word & 0xffe0_0000 == 0xa6c0_0000 => (CleanInvalidate, true),
            _ => return Ok(None),
        };
        let t = ((word >> 8) & 31) as u8;
        if ranged && t & 1 != 0 {
            return Err(super::packet::OpcodeRestriction::ReservedSupervisor);
        }
        Ok(Some(Self::L2Global {
            command,
            pages: ranged.then_some([t, t + 1]),
        }))
    }

    pub(super) fn decode(word: u32) -> Option<Self> {
        Some(match word {
            _ if word & 0xffe0_2000 == 0xa0e0_2000 => Self::L2Address {
                base: ((word >> 16) & 31) as u8,
                predicate: Some((word & 3) as u8),
            },
            _ if word & 0xffe0_0000 == 0xa660_0000 => Self::L2Address {
                base: ((word >> 16) & 31) as u8,
                predicate: None,
            },
            // LLVM 22 HexagonDepInstrInfo.td L6_memcpy, TypeLD solo.
            _ if word & 0xffe0_00ff == 0x9200_0040 => Self::MemoryCopy {
                destination: ((word >> 16) & 31) as u8,
                source: ((word >> 8) & 31) as u8,
                modifier: ((word >> 13) & 1) as u8,
            },
            _ if word & 0xffe0_2060 == 0x9200_2000 => Self::PhysicalLoad {
                dst: (word & 31) as u8,
                low: ((word >> 16) & 31) as u8,
                high: ((word >> 8) & 31) as u8,
            },
            _ if word & 0xffe0_3800 == 0x56c0_1000 => Self::Invalidate(Cache::Instruction),
            _ if word & 0xffe0_0000 == 0xa200_0000 => Self::Invalidate(Cache::Data),
            _ if word & 0xffe0_1c00 == 0xa820_0000 => Self::Invalidate(Cache::Unified),
            _ => {
                let command = ThreadCommand::decode(word)?;
                Self::Thread {
                    command,
                    mask: command.uses_mask().then_some(((word >> 16) & 31) as u8),
                }
            }
        })
    }

    pub(crate) fn slots(self) -> u8 {
        match self {
            Self::Tlb(_) | Self::Thread { .. } => 0b1000,
            Self::InstructionCache(_)
            | Self::Invalidate(Cache::Instruction)
            | Self::InvalidateAddress { .. } => 0b0100,
            _ => 0b0001,
        }
    }

    pub(crate) fn map<T>(
        self,
        mut reg: impl FnMut(u8) -> T,
        pred: impl FnOnce(u8) -> T,
        modreg: impl FnOnce(u8) -> T,
    ) -> SystemOperation<T> {
        match self {
            Self::L2Address { base, predicate } => SystemOperation::L2Address {
                base: reg(base),
                predicate: predicate.map(pred),
            },
            Self::Thread { command, mask } => SystemOperation::Thread {
                command,
                mask: mask.map(reg),
            },
            Self::L2Global { command, pages } => SystemOperation::L2Global {
                command,
                pages: pages.map(|regs| regs.map(reg)),
            },
            Self::MemoryCopy {
                destination,
                source,
                modifier,
            } => SystemOperation::MemoryCopy {
                destination: reg(destination),
                source: reg(source),
                modifier: modreg(modifier),
            },
            Self::Dma(op) => SystemOperation::Dma(op.map(reg)),
            Self::Tlb(op) => SystemOperation::Tlb(op.map(reg)),
            Self::InstructionCache(op) => SystemOperation::InstructionCache(op.map(reg)),
            Self::CacheTag(op) => SystemOperation::CacheTag(op.map(reg)),
            Self::Invalidate(cache) => SystemOperation::Invalidate(cache),
            Self::InvalidateAddress { base } => {
                SystemOperation::InvalidateAddress { base: reg(base) }
            }
            Self::PhysicalLoad { dst, low, high } => SystemOperation::PhysicalLoad {
                dst: reg(dst),
                low: reg(low),
                high: reg(high),
            },
        }
    }
}

impl<R: Copy> SystemOperation<R> {
    /// Tag writes are solo. Reads and indexed maintenance can follow
    /// ALU32 and non-FP XTYPE operations.
    pub(crate) fn permits_alu(self) -> bool {
        matches!(self, Self::L2Address { .. })
            || matches!(self, Self::CacheTag(op) if !op.command.has_input())
    }

    pub(crate) fn opcode(self) -> &'static str {
        match self {
            Self::L2Address {
                predicate: Some(_), ..
            } => "Y5_l2locka",
            Self::L2Address {
                predicate: None, ..
            } => "Y5_l2unlocka",
            Self::Thread { command, .. } => command.opcode(),
            Self::L2Global { command, pages } => command.opcode(pages.is_some()),
            Self::MemoryCopy { .. } => "L6_memcpy",
            Self::Dma(op) => op.command.opcode(),
            Self::Tlb(op) => op.command.opcode(),
            Self::InstructionCache(op) => op.command.opcode(),
            Self::CacheTag(op) => op.command.opcode(),
            Self::InvalidateAddress { .. } => "Y2_icinva",
            Self::Invalidate(Cache::Instruction) => "Y2_ickill",
            Self::Invalidate(Cache::Data) => "Y2_dckill",
            Self::Invalidate(Cache::Unified) => "Y2_l2kill",
            Self::PhysicalLoad { .. } => "L4_loadw_phys",
        }
    }

    pub(crate) fn sources(self) -> impl Iterator<Item = R> {
        match self {
            Self::MemoryCopy {
                destination,
                source,
                modifier,
            } => [Some(destination), Some(source), Some(modifier)],
            Self::Dma(op) => [op.first, op.second, None],
            Self::Thread { mask, .. } => [mask, None, None],
            Self::L2Global { pages, .. } => [pages.map(|p| p[0]), pages.map(|p| p[1]), None],
            Self::Invalidate(_) => [None; 3],
            Self::L2Address { base, .. } | Self::InvalidateAddress { base } => {
                [Some(base), None, None]
            }
            Self::InstructionCache(op) => [Some(op.index), op.value, None],
            Self::CacheTag(op) => [Some(op.index), op.value, None],
            Self::PhysicalLoad { low, high, .. } => [Some(low), Some(high), None],
            Self::Tlb(op) => [op.entry.map(|v| v[0]), op.entry.map(|v| v[1]), op.argument],
        }
        .into_iter()
        .flatten()
    }

    pub(crate) fn destinations(self) -> impl Iterator<Item = R> {
        let predicate = match self {
            Self::L2Address { predicate, .. } => predicate,
            _ => None,
        };
        self.gpr_destinations().chain(predicate)
    }

    pub(crate) fn gpr_destinations(self) -> impl Iterator<Item = R> {
        let (low, high) = match self {
            Self::MemoryCopy { .. } | Self::L2Address { .. } => (None, None),
            Self::L2Global { .. }
            | Self::Thread { .. }
            | Self::Invalidate(_)
            | Self::InvalidateAddress { .. } => (None, None),
            Self::InstructionCache(op) => (op.dst, None),
            Self::CacheTag(op) => (op.dst, None),
            Self::PhysicalLoad { dst, .. } => (Some(dst), None),
            Self::Dma(op) => (op.dst, None),
            Self::Tlb(op) => (op.result, op.upper),
        };
        low.into_iter().chain(high)
    }
}

/// Rt[24:0] supplies PA[35:11]. Hardware clears PA[1:0] even when the
/// supplied Rs[10:0] is not word aligned.
pub(crate) fn physical_word_address(low: u32, high: u32) -> u64 {
    (u64::from(high & 0x01ff_ffff) << 11) | u64::from(low & 0x7fc)
}
