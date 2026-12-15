//! Resolve packet-entry HVX sources once and stage the enabled memory spans.
use crate::isa::hexagon::indexed::{Indexed, Line, Region, VMEM_ADDRESS_ERROR};
use crate::smir::interpret::SmirInterpreter;
use crate::smir::ir::context::{ExitReason, SmirContext};
use crate::smir::ir::memory::{MemoryError, SmirMemory};
use crate::smir::ir::ops::{HvxIndexedAccess, HvxIndexedOp, HvxOffsets};
use crate::smir::ir::types::VReg;

fn line(ctx: &SmirContext, reg: VReg) -> Line {
    let words = SmirInterpreter::read_vec(ctx, reg);
    let mut bytes = [0; 128];
    for (chunk, word) in bytes.chunks_exact_mut(8).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

impl SmirInterpreter {
    pub(super) fn hvx_indexed(
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &HvxIndexedOp,
    ) -> Result<(), MemoryError> {
        let (width, first, second) = match op.offsets {
            HvxOffsets::Halfwords(reg) => (2, reg, None),
            HvxOffsets::Words(reg) => (4, reg, None),
            HvxOffsets::WideHalfwords { even, odd } => (2, even, Some(odd)),
        };
        let base = ctx.read_vreg(op.base) as u32;
        let modifier = ctx.read_vreg(op.modifier) as u32;
        let Some(region) = Region::new(base, modifier, width) else {
            ctx.exit_reason = Some(ExitReason::Interrupt {
                vector: VMEM_ADDRESS_ERROR,
            });
            return Ok(());
        };
        let write = matches!(op.access, HvxIndexedAccess::Scatter { .. });
        let remaining = memory.hexagon_indexed_extent(u64::from(region.base), write)?;
        if region.limit as usize >= remaining {
            ctx.exit_reason = Some(ExitReason::Interrupt {
                vector: VMEM_ADDRESS_ERROR,
            });
            return Ok(());
        }
        let indexed = Indexed {
            region,
            first: line(ctx, first),
            second: second.map(|v| line(ctx, v)),
            mask: op.mask.map_or(u128::MAX, |q| {
                let v = Self::read_vec(ctx, q);
                u128::from(v[0]) | (u128::from(v[1]) << 64)
            }),
        };
        match op.access {
            HvxIndexedAccess::Gather { dst, valid } => {
                let (bytes, bits) =
                    indexed.gather(|addr, data| memory.read(u64::from(addr), data))?;
                let mut words = [0; 16];
                for (word, chunk) in words.iter_mut().zip(bytes.chunks_exact(8)) {
                    *word = u64::from_le_bytes(chunk.try_into().unwrap());
                }
                Self::write_vec(ctx, dst, words);
                let mut mask = [0; 16];
                mask[0] = bits as u64;
                mask[1] = (bits >> 64) as u64;
                Self::write_vec(ctx, valid, mask);
            }
            HvxIndexedAccess::Scatter { data, accumulate } => {
                // The packet reservation contract guarantees an exclusive
                // borrow of RAM through publication. Other backends must
                // decline before reading a speculative value for an add.
                if accumulate && (op.mask.is_some() || memory.packet_reservations().is_none()) {
                    ctx.exit_reason = Some(ExitReason::Unsupported {
                        addr: ctx.pc,
                        operation: "HVX scatter-add requires exclusive packet memory",
                    });
                    return Ok(());
                }
                let bytes = line(ctx, data);
                indexed.visit(accumulate, |addr, range| {
                    let address = u64::from(addr);
                    let source = &bytes[range];
                    if !accumulate {
                        return memory.write(address, source);
                    }
                    // Earlier contributions to the same element are visible
                    // through the packet log. Discard carry out of the lane.
                    // A scatter increment checks write permission first,
                    // before the read used to compute its contribution.
                    memory.probe_write(address, source.len())?;
                    let mut sum = [0u8; 4];
                    let result = &mut sum[..source.len()];
                    memory.read(address, result)?;
                    let mut carry = 0u16;
                    for (dst, src) in result.iter_mut().zip(source) {
                        let total = u16::from(*dst) + u16::from(*src) + carry;
                        *dst = total as u8;
                        carry = total >> 8;
                    }
                    memory.write(address, result)
                })?;
            }
        }
        Ok(())
    }
}
