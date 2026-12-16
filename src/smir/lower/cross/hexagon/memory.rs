//! Guest accesses are serviced between native leaves. Only
//! the compiler knows the entry offsets and the private frame layout.
//! The CPU receives a guest address and a typed request. A line zero
//! carries no data and has no scalar width.
use super::*;
mod indexed;
mod lines;
use crate::error::MemoryAccessKind;
use crate::isa::hexagon::decode::MemWidth;
use crate::smir::ir::types::MemWidth as Width;
pub(super) use indexed::{Direction as IndexDirection, Indexed};
pub(crate) use indexed::{IndexedIo, Operation as IndexOp};
pub(super) use lines::Line;
pub(crate) enum VectorIo<'a> {
    Load(&'a mut [u64; 16]),
    Store(&'a [u64; 16], Option<u128>),
    Indexed(IndexedIo<'a>),
}

pub(super) const GUARD_ADDRESS: usize = SCRATCH + 12;
pub(super) const GUARD_ENABLED: usize = GUARD_ADDRESS + 1;
pub(super) const ADDRESS: usize = GUARD_ENABLED + 1;
pub(super) const ENABLED: usize = ADDRESS + 1;
pub(super) const VALUE: usize = ENABLED + 1;

pub(super) fn width(width: Width) -> Option<MemWidth> {
    Some(match width {
        Width::B1 => MemWidth::Byte,
        Width::B2 => MemWidth::Half,
        Width::B4 => MemWidth::Word,
        Width::B8 => MemWidth::Double,
        _ => return None,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Action {
    Load,
    LoadBytes,
    Store,
    Release,
    ModifyRead,
    ModifyWrite,
}

impl Action {
    pub(crate) fn access(self) -> MemoryAccessKind {
        match self {
            Self::Load | Self::LoadBytes => MemoryAccessKind::Read,
            // A MEMOP reports a write alignment fault, even on its read phase.
            Self::Store | Self::Release | Self::ModifyRead | Self::ModifyWrite => {
                MemoryAccessKind::Write
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TransferKind {
    Scalar(Action, MemWidth),
    Physical,
    MemoryCopy,
    InstructionInvalidate,
    Dma(crate::isa::hexagon::decode::DmaCommand),
    InstructionIndex(crate::isa::hexagon::decode::IcacheCommand),
    CacheTag(crate::isa::hexagon::decode::TagCommand),
    GlobalRange(crate::isa::hexagon::decode::L2GlobalCommand),
    L2Address { lock: bool },
    Tlb(crate::isa::hexagon::decode::TlbCommand),
    LoadLocked(MemWidth),
    StoreConditional(MemWidth),
    ZeroLine,
    Vector(Line),
    Indexed(Indexed),
}

pub(super) struct Boundary {
    pub(super) resume: usize,
    pub(super) kind: TransferKind,
}

pub(crate) struct Transfer<'a> {
    pub(crate) vector: Option<VectorIo<'a>>,
    pub(crate) address: u32,
    pub(crate) kind: TransferKind,
    pub(crate) value: u64,
    pub(crate) following: Option<Access>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Access {
    pub(crate) address: u32,
    pub(crate) kind: TransferKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Selection {
    InvalidRegion,
    Cancelled,
    Enabled(Access),
}

impl Boundary {
    /// A disagreement between the alignment guard and the actual operation
    /// rules out native execution. A cancelled operation has no address.
    fn select(&self, frame: &[u64]) -> Option<Selection> {
        if matches!(
            self.kind,
            TransferKind::Tlb(_)
                | TransferKind::InstructionInvalidate
                | TransferKind::MemoryCopy
                | TransferKind::InstructionIndex(_)
                | TransferKind::Dma(_)
                | TransferKind::CacheTag(_)
                | TransferKind::L2Address { .. }
                | TransferKind::GlobalRange(_)
        ) {
            // The full 32-bit address or TLB key is a register input. No alignment guard.
            return Some(Selection::Enabled(Access {
                address: u32::try_from(frame[ADDRESS]).ok()?,
                kind: self.kind,
            }));
        }
        if self.kind == TransferKind::Physical {
            // No virtual address, predicate, peer or alignment guard.
            return Some(Selection::Enabled(Access {
                address: 0,
                kind: self.kind,
            }));
        }
        if let TransferKind::Indexed(_) = self.kind {
            // Validate the region even when every lane is disabled.
            match frame[ENABLED] {
                0 => return Some(Selection::InvalidRegion),
                1 => {}
                _ => return None,
            }
        } else if let TransferKind::Vector(line) = self.kind {
            // VMEM aligns down, VMEMU preserves the low address bits.
            // Neither instruction consumes a scalar alignment guard.
            match frame[ENABLED] {
                0 if line.may_cancel() => return Some(Selection::Cancelled),
                1 => {}
                _ => return None,
            }
        } else if matches!(self.kind, TransferKind::StoreConditional(_)) {
            // SC has no separate alignment probe. It cannot consume the
            // guard cells from a prior packet.
            if frame[ENABLED] != 1 {
                return None;
            }
        } else {
            if frame[GUARD_ENABLED] != frame[ENABLED] {
                return None;
            }
            if frame[ENABLED] == 0 {
                return Some(Selection::Cancelled);
            }
            if frame[ADDRESS] != frame[GUARD_ADDRESS] {
                return None;
            }
        }
        Some(Selection::Enabled(Access {
            address: u32::try_from(frame[ADDRESS]).ok()?,
            kind: self.kind,
        }))
    }

    /// The last leaf has finished the arithmetic. A malformed write
    /// address must never redirect the checked access or retry the read.
    pub(super) fn write_back(
        &self,
        frame: &[u64],
        issue: impl FnOnce(Transfer<'_>) -> crate::error::Result<Option<u64>>,
    ) -> crate::error::Result<()> {
        let TransferKind::Scalar(Action::ModifyRead, width) = self.kind else {
            return Ok(());
        };
        if frame[ADDRESS] != frame[GUARD_ADDRESS] {
            return Err(crate::error::Error::Emulator(
                "native Hexagon MEMOP address changed".into(),
            ));
        }
        let request = Transfer {
            vector: None,
            address: frame[ADDRESS] as u32,
            kind: TransferKind::Scalar(Action::ModifyWrite, width),
            value: frame[VALUE],
            following: None,
        };
        if issue(request)?.is_none() {
            return Err(crate::error::Error::Emulator(
                "native Hexagon MEMOP write declined after read".into(),
            ));
        }
        Ok(())
    }
}

fn exception(frame: &[u64]) -> Option<Outcome> {
    use crate::isa::hexagon::decode::{MULTIPLE_REGISTER_WRITES, frames::FRAME_OVERFLOW};
    if frame[CONFLICT] != 0 {
        Some(Outcome::Exception(MULTIPLE_REGISTER_WRITES))
    } else if frame[FRAME_FAULT] != 0 {
        Some(Outcome::Exception(FRAME_OVERFLOW))
    } else {
        None
    }
}

impl NativePacket {
    pub(super) fn complete_transfers(
        &self,
        frame: &mut [u64],
        scratch: &mut [u64],
        mut issue: impl FnMut(Transfer<'_>) -> crate::error::Result<Option<u64>>,
    ) -> crate::error::Result<Option<Outcome>> {
        use crate::error::Error;
        let mut anticipated = None;
        for (index, (step, tail)) in self.continuations.iter().enumerate() {
            if let Some(fault) = exception(frame) {
                return Ok(Some(fault));
            }
            let selected = step.select(frame);
            if anticipated.is_some() && selected != anticipated {
                return Err(Error::Emulator(
                    "native Hexagon second memory request changed".into(),
                ));
            }
            let Some(selected) = selected else {
                return Ok(None);
            };
            frame[VALUE] = match selected {
                Selection::InvalidRegion => {
                    return Ok(Some(Outcome::Exception(
                        crate::isa::hexagon::indexed::VMEM_ADDRESS_ERROR,
                    )));
                }
                Selection::Cancelled => 0,
                Selection::Enabled(access) => {
                    let mut following = None;
                    if index == 0 && self.continuations.len() == 2 {
                        // The second address and enable were proved independent
                        // of the reply. Its store data may depend on the reply,
                        // so only use the address and enable from this copy.
                        let copy = &mut scratch[..frame.len()];
                        copy.copy_from_slice(frame);
                        copy[VALUE] = 0;
                        if let TransferKind::Vector(line) = access.kind
                            && line.is_load()
                        {
                            let Some(VectorIo::Load(reply)) = line.payload(copy) else {
                                return Ok(None);
                            };
                            reply.fill(0);
                        } else if let TransferKind::Indexed(plan) = access.kind {
                            let Some(IndexedIo {
                                operation: IndexOp::Gather(reply),
                                ..
                            }) = plan.payload(copy)
                            else {
                                return Ok(None);
                            };
                            // The generated validity mask is independent of
                            // the read. Only the gathered bytes are unknown.
                            reply.fill(0);
                        }
                        // SAFETY: the middle leaf only touches the same checked
                        // private layout as the entry. No guest access is issued.
                        unsafe { tail.run_hexagon(copy) };
                        let Some(next) = self.continuations[1].0.select(copy) else {
                            return Ok(None);
                        };
                        anticipated = Some(next);
                        if let Selection::Enabled(key) = next {
                            following = Some(key);
                        }
                    }
                    let data = matches!(
                        access.kind,
                        TransferKind::Scalar(Action::Store | Action::Release, _)
                            | TransferKind::StoreConditional(_)
                            | TransferKind::Physical
                            | TransferKind::MemoryCopy
                            | TransferKind::Tlb(_)
                            | TransferKind::GlobalRange(_)
                    ) || matches!(access.kind, TransferKind::Dma(command) if command.registers().1)
                        || matches!(access.kind, TransferKind::InstructionIndex(command) if command.has_input())
                        || matches!(access.kind, TransferKind::CacheTag(command) if command.has_input());
                    let transfer = Transfer {
                        address: access.address,
                        kind: access.kind,
                        value: if data { frame[VALUE] } else { 0 },
                        following,
                        vector: match access.kind {
                            TransferKind::Indexed(plan) => {
                                Some(VectorIo::Indexed(plan.payload(frame).ok_or_else(|| {
                                    Error::Emulator("invalid native Hexagon index layout".into())
                                })?))
                            }
                            TransferKind::Vector(line) => {
                                Some(line.payload(frame).ok_or_else(|| {
                                    Error::Emulator("invalid native Hexagon line layout".into())
                                })?)
                            }
                            _ => None,
                        },
                    };
                    let Some(reply) = issue(transfer)? else {
                        if index != 0 && anticipated.is_some() {
                            return Err(Error::Emulator(
                                "native Hexagon second transfer declined after issue".into(),
                            ));
                        }
                        return Ok(None);
                    };
                    reply
                }
            };
            // SAFETY: all leaves use the compiler-checked layout of the
            // entry mapping. Each consumes a reply defined on both paths.
            unsafe { tail.run_hexagon(frame) };
            if exception(frame).is_none() {
                step.write_back(frame, &mut issue)?;
            }
        }
        Ok(Some(exception(frame).unwrap_or(Outcome::Ready)))
    }
}
