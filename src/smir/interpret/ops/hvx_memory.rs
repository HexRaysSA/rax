//! Byte-transparent HVX memory transactions. All writes still go through
//! the packet log, including fragments selected by an old Q predicate.
use crate::isa::hexagon::memory_access::vector_store_runs;
use crate::smir::interpret::SmirInterpreter;
use crate::smir::ir::context::SmirContext;
use crate::smir::ir::memory::{MemoryError, SmirMemory};
use crate::smir::ir::ops::{HvxAccess, HvxMemoryOp};

impl SmirInterpreter {
    pub(super) fn hvx_memory(
        ctx: &mut SmirContext,
        memory: &mut dyn SmirMemory,
        op: &HvxMemoryOp,
    ) -> Result<(), MemoryError> {
        if let Some((pred, sense)) = op.pred
            && (ctx.read_vreg(pred) & 1 != 0) != sense
        {
            if let HvxAccess::Load {
                dst,
                merge,
                histogram,
            } = op.access
            {
                if histogram {
                    ctx.exit_reason = Some(crate::smir::ir::context::ExitReason::Unsupported {
                        addr: ctx.pc,
                        operation: "Hexagon histogram without enabled packet input",
                    });
                    return Ok(());
                }
                Self::write_vec(ctx, dst, Self::read_vec(ctx, merge));
            }
            return Ok(());
        }
        let mut ea = (ctx.read_vreg(op.base) as u32).wrapping_add_signed(op.offset);
        if op.aligned {
            ea &= !127;
        }
        let mut bytes = [0; 128];
        match op.access {
            HvxAccess::Load { dst, .. } => {
                memory.read(u64::from(ea), &mut bytes)?;
                let mut value = [0; 16];
                for (word, chunk) in value.iter_mut().zip(bytes.chunks_exact(8)) {
                    *word = u64::from_le_bytes(chunk.try_into().unwrap());
                }
                Self::write_vec(ctx, dst, value);
            }
            HvxAccess::Store { src, mask } => {
                // V69 HVX §3.6. Check the entire line without reading it
                // or issuing writes for disabled bytes.
                if mask.is_some() {
                    memory.probe_write(u64::from(ea), 128)?;
                }
                let enabled = mask.map_or(u128::MAX, |(q, sense)| {
                    let value = Self::read_vec(ctx, q);
                    let bits = u128::from(value[0]) | (u128::from(value[1]) << 64);
                    if sense { bits } else { !bits }
                });
                for (chunk, word) in bytes.chunks_exact_mut(8).zip(Self::read_vec(ctx, src)) {
                    chunk.copy_from_slice(&word.to_le_bytes());
                }
                for range in vector_store_runs(enabled) {
                    let start = ea.wrapping_add(range.start as u32);
                    memory.write(u64::from(start), &bytes[range])?;
                }
            }
        }
        Ok(())
    }
}
