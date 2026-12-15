//! A scalar guest access is serviced between two native leaves. Only
//! the compiler knows the entry offsets and the private frame layout.
//! The CPU receives a guest address, a size and at most eight data bytes.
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
}

impl Action {
    pub(crate) fn access(self) -> MemoryAccessKind {
        match self {
            Self::Load | Self::LoadBytes => MemoryAccessKind::Read,
            Self::Store | Self::Release => MemoryAccessKind::Write,
        }
    }
}

pub(super) struct Boundary {
    pub(super) resume: usize,
    pub(super) width: MemWidth,
    pub(super) action: Action,
}

pub(crate) struct Transfer {
    pub(crate) address: u32,
    pub(crate) width: MemWidth,
    pub(crate) action: Action,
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
        if frame[GUARD_ENABLED] != frame[ENABLED] {
            return Ok(false);
        }
        if frame[ENABLED] == 0 {
            frame[VALUE] = 0;
            return Ok(true);
        }
        let Ok(address) = u32::try_from(frame[ADDRESS]) else {
            return Ok(false);
        };
        if frame[ADDRESS] != frame[GUARD_ADDRESS] {
            return Ok(false);
        }
        let request = Transfer {
            address,
            width: self.width,
            action: self.action,
            value: if self.action.access() == MemoryAccessKind::Write {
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
}
