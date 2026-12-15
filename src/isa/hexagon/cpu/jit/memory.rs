//! Reuse normal scalar translation and the packet's buffered store log.
//! Resolve both active slots before either can require external MMIO.
use super::*;
use crate::isa::hexagon::memory_access::width_bytes;
use crate::smir::lower::cross::hexagon::{Access, Action, Transfer, TransferKind};

/// A checked MEMOP mapping lives for this one call to NativePacket::compute.
/// It never enters the executable cache or the guest register image.
struct Update {
    address: u32,
    width: MemWidth,
    logical: u32,
}

#[derive(Default)]
pub(super) struct Service {
    update: Option<Update>,
    following: Option<(Access, Result<u32>)>,
}

fn check_alignment(
    pc: u32,
    address: u32,
    width: MemWidth,
    access: crate::error::MemoryAccessKind,
) -> Result<u32> {
    let alignment = width_bytes(width);
    if address % alignment != 0 {
        return Err(Error::AlignmentFault {
            pc: u64::from(pc),
            address: u64::from(address),
            alignment,
            access,
        });
    }
    Ok(alignment)
}

impl HexagonVcpu {
    fn map_transfer(&self, pc: u32, key: Access) -> Result<u32> {
        let TransferKind::Scalar(action, width) = key.kind else {
            return Err(Error::Emulator("unexpected paired Hexagon transfer".into()));
        };
        let access = action.access();
        check_alignment(pc, key.address, width, access)?;
        match action {
            Action::ModifyRead => self.memop_address(key.address, width),
            Action::ModifyWrite => Err(Error::Emulator(
                "unexpected native Hexagon writeback".into(),
            )),
            Action::Release | Action::LoadBytes => self.logical_address(key.address, access),
            Action::Store | Action::Load => self.scalar_address(key.address, access, width),
        }
    }

    pub(super) fn native_transfer(
        &self,
        pc: u32,
        request: Transfer,
        service: &mut Service,
    ) -> Result<Option<u64>> {
        let Transfer {
            address,
            kind,
            value,
            following,
        } = request;
        let (action, width) = match kind {
            TransferKind::ZeroLine => {
                self.zero_cache_line(pc, address)?;
                return Ok(Some(0));
            }
            TransferKind::LoadLocked(width) => {
                check_alignment(pc, address, width, crate::error::MemoryAccessKind::Read)?;
                return self.load_locked_value(address, width).map(Some);
            }
            TransferKind::StoreConditional(width) => {
                // SMIR exclusive status is zero on success. The second
                // leaf turns it into a full Hexagon predicate byte.
                let success = self.store_conditional_value(address, width, value)?;
                return Ok(Some(u64::from(!success)));
            }
            TransferKind::Scalar(action, width) => (action, width),
        };
        let key = Access { address, kind };
        let logical = if matches!(action, Action::ModifyWrite) {
            let Some(target) = service
                .update
                .take()
                .filter(|u| u.address == address && u.width == width)
            else {
                return Err(Error::Emulator(
                    "unmatched native Hexagon MEMOP write".into(),
                ));
            };
            target.logical
        } else if let Some((expected, mapped)) = service.following.take() {
            if key != expected {
                return Err(Error::Emulator(
                    "native Hexagon transfer differs from mapping".into(),
                ));
            }
            mapped?
        } else {
            self.map_transfer(pc, key)?
        };
        if Self::is_mmio(logical) {
            return Ok(None);
        }
        if let Some(next) = following {
            // A map walk reads ordinary page-table RAM, never the target.
            // Device handoff is possible only before the first data access.
            // Defer a slot 0 error until slot 1 has finished (V69 §8.10).
            let mapped = self.map_transfer(pc, next);
            if mapped.as_ref().is_ok_and(|&logical| Self::is_mmio(logical)) {
                return Ok(None);
            }
            service.following = Some((next, mapped));
        }
        if matches!(action, Action::ModifyRead) {
            service.update = Some(Update {
                address,
                width,
                logical,
            });
        }
        let reply = match action {
            Action::LoadBytes => u64::from(self.read_unpack_bytes(logical, width_bytes(width))?),
            Action::Load if width == MemWidth::Double => self.read_u64(logical)?,
            Action::Load | Action::ModifyRead => {
                u64::from(self.load_mem(logical, width, MemSign::Unsigned)?)
            }
            Action::Store | Action::Release | Action::ModifyWrite => {
                if width == MemWidth::Double {
                    self.write_u64(logical, value)?;
                } else {
                    self.store_mem(logical, width, value as u32)?;
                }
                0
            }
        };
        Ok(Some(reply))
    }
}
