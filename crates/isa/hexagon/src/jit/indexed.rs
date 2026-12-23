//! Issue only the enabled runs of native gather/scatter requests.
//! A scatter-add records its operand for the atomic commit path. No
//! speculative read of the value being incremented is needed.
use crate::cpu::HexagonVcpu;
use rax_core::error::Result;
use rax_smir::lower::cross::hexagon::{IndexOp, IndexedIo};

impl HexagonVcpu {
    pub(super) fn transfer_indexed(&self, io: IndexedIo<'_>, increments: &mut u8) -> Result<()> {
        self.check_indexed_region(
            io.base,
            io.limit,
            matches!(io.operation, IndexOp::Scatter { .. }),
        )?;
        let mut bytes = [0; 128];
        match io.operation {
            IndexOp::Gather(reply) => {
                io.lanes
                    .visit(|address, range| self.read_virtual(address, &mut bytes[range], false))?;
                for (cell, chunk) in reply.iter_mut().zip(bytes.chunks_exact(8)) {
                    *cell = u64::from_le_bytes(chunk.try_into().unwrap());
                }
                Ok(())
            }
            IndexOp::Scatter { source, add } => {
                for (chunk, cell) in bytes.chunks_exact_mut(8).zip(source) {
                    chunk.copy_from_slice(&cell.to_le_bytes());
                }
                io.lanes.visit(|address, range| {
                    if add {
                        self.buffer_increment(self.rmw_address(address)?, &bytes[range])?;
                        // One terminal scatter, at most 64 halfword lanes.
                        *increments += 1;
                        Ok(())
                    } else {
                        self.write_virtual(address, &bytes[range])
                    }
                })
            }
        }
    }
}
