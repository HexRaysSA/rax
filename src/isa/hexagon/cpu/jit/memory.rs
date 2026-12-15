//! Reuse normal scalar translation and the packet's buffered store log.
//! The single transfer can decline before issuing any external MMIO.
use super::*;
use crate::isa::hexagon::memory_access::width_bytes;
use crate::smir::lower::cross::hexagon::{Action, Transfer};

impl HexagonVcpu {
    pub(super) fn native_transfer(&self, pc: u32, request: Transfer) -> Result<Option<u64>> {
        let Transfer {
            address,
            width,
            action,
            value,
        } = request;
        let access = action.access();
        let alignment = width_bytes(width);
        if address % alignment != 0 {
            return Err(Error::AlignmentFault {
                pc: u64::from(pc),
                address: u64::from(address),
                alignment,
                access,
            });
        }
        let logical = if matches!(action, Action::Release | Action::LoadBytes) {
            self.logical_address(address, access)?
        } else {
            self.scalar_address(address, access, width)?
        };
        if Self::is_mmio(logical) {
            // The direct engine owns the resumable cursor. No input has
            // been requested and no output is queued at this point.
            return Ok(None);
        }
        let reply = match action {
            Action::LoadBytes => u64::from(self.read_unpack_bytes(logical, alignment)?),
            Action::Load if width == MemWidth::Double => self.read_u64(logical)?,
            Action::Load => u64::from(self.load_mem(logical, width, MemSign::Unsigned)?),
            Action::Store | Action::Release => {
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
