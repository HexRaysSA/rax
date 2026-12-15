//! Reuse normal scalar translation and the packet's buffered store log.
//! The single transfer can decline before issuing any external MMIO.
use super::*;
use crate::isa::hexagon::memory_access::width_bytes;
use crate::smir::lower::cross::hexagon::{Action, Transfer, TransferKind};

/// A checked MEMOP mapping lives for this one call to NativePacket::compute.
/// It never enters the executable cache or the guest register image.
pub(super) struct Update {
    address: u32,
    width: MemWidth,
    logical: u32,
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
    pub(super) fn native_transfer(
        &self,
        pc: u32,
        request: Transfer,
        update: &mut Option<Update>,
    ) -> Result<Option<u64>> {
        let Transfer {
            address,
            kind,
            value,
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
        let access = action.access();
        let alignment = check_alignment(pc, address, width, access)?;
        let logical = match action {
            Action::ModifyRead => {
                let logical = self.memop_address(address, width)?;
                *update = Some(Update {
                    address,
                    width,
                    logical,
                });
                logical
            }
            Action::ModifyWrite => {
                let Some(target) = update
                    .take()
                    .filter(|u| u.address == address && u.width == width)
                else {
                    return Err(Error::Emulator(
                        "unmatched native Hexagon MEMOP write".into(),
                    ));
                };
                target.logical
            }
            Action::Release | Action::LoadBytes => self.logical_address(address, access)?,
            Action::Store | Action::Load => self.scalar_address(address, access, width)?,
        };
        if Self::is_mmio(logical) {
            // The direct engine owns the resumable cursor. No input has
            // been requested and no output is queued at this point.
            return Ok(None);
        }
        let reply = match action {
            Action::LoadBytes => u64::from(self.read_unpack_bytes(logical, alignment)?),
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
