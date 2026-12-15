//! A scalar guest access is serviced between two native leaves. Only
//! the compiler knows the entry offsets and the private frame layout.
//! The CPU receives a guest address and a typed request. A line zero
//! carries no data and has no scalar width.
use super::*;
use crate::error::MemoryAccessKind;
use crate::isa::hexagon::decode::MemWidth;
use crate::smir::ir::types::MemWidth as Width;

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

#[derive(Clone, Copy)]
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

#[derive(Clone, Copy)]
pub(crate) enum TransferKind {
    Scalar(Action, MemWidth),
    LoadLocked(MemWidth),
    StoreConditional(MemWidth),
    ZeroLine,
}

pub(super) struct Boundary {
    pub(super) resume: usize,
    pub(super) kind: TransferKind,
}

pub(crate) struct Transfer {
    pub(crate) address: u32,
    pub(crate) kind: TransferKind,
    pub(crate) value: u64,
}

impl Boundary {
    /// Check the independently computed SMIR guard and operation agree
    /// before touching any guest state. A cancelled slot never translates.
    pub(super) fn service(
        &self,
        frame: &mut [u64],
        issue: impl FnOnce(Transfer) -> crate::error::Result<Option<u64>>,
    ) -> crate::error::Result<bool> {
        if matches!(self.kind, TransferKind::StoreConditional(_)) {
            // SC has no separate alignment probe. It is unconditional
            // and cannot consume the guard cells from a prior packet.
            if frame[ENABLED] != 1 {
                return Ok(false);
            }
        } else {
            if frame[GUARD_ENABLED] != frame[ENABLED] {
                return Ok(false);
            }
            if frame[ENABLED] == 0 {
                frame[VALUE] = 0;
                return Ok(true);
            }
            if frame[ADDRESS] != frame[GUARD_ADDRESS] {
                return Ok(false);
            }
        }
        let Ok(address) = u32::try_from(frame[ADDRESS]) else {
            return Ok(false);
        };
        let request = Transfer {
            address,
            kind: self.kind,
            value: if matches!(
                self.kind,
                TransferKind::Scalar(Action::Store | Action::Release, _)
                    | TransferKind::StoreConditional(_)
            ) {
                frame[VALUE]
            } else {
                0
            },
        };
        let Some(reply) = issue(request)? else {
            return Ok(false);
        };
        frame[VALUE] = reply;
        Ok(true)
    }

    /// The second leaf has finished the arithmetic. A malformed write
    /// address must never redirect the checked access or retry the read.
    pub(super) fn write_back(
        &self,
        frame: &[u64],
        issue: impl FnOnce(Transfer) -> crate::error::Result<Option<u64>>,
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
            address: frame[ADDRESS] as u32,
            kind: TransferKind::Scalar(Action::ModifyWrite, width),
            value: frame[VALUE],
        };
        if issue(request)?.is_none() {
            return Err(crate::error::Error::Emulator(
                "native Hexagon MEMOP write declined after read".into(),
            ));
        }
        Ok(())
    }
}
