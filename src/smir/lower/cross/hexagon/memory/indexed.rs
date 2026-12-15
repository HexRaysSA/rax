//! Native code materializes two or four unsigned addresses for every
//! eight data bytes. The vCPU only visits lanes selected by the emitted
//! bounds and byte-mask calculation. It cannot change the addresses.
use super::lines::{cells, enables};
use super::vectors::Span;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Direction {
    Gather(Span),
    Scatter { source: Span, add: bool },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Indexed {
    pub(crate) first: Span,
    // Halfword data needs a second pair of addresses per chunk.
    pub(crate) second: Option<Span>,
    pub(crate) mask: Span,
    pub(crate) direction: Direction,
}

pub(crate) enum Operation<'a> {
    Gather(&'a mut [u64; 16]),
    Scatter { source: &'a [u64; 16], add: bool },
}

pub(crate) struct Lanes<'a> {
    first: &'a [u64; 16],
    second: Option<&'a [u64; 16]>,
    enabled: u128,
}

pub(crate) struct IndexedIo<'a> {
    // The aligned base and inclusive last-byte offset are independent
    // of which addresses survived the per-lane mask.
    pub(crate) base: u32,
    pub(crate) limit: u32,
    pub(crate) lanes: Lanes<'a>,
    pub(crate) operation: Operation<'a>,
}

impl Indexed {
    pub(crate) fn gather(self) -> Option<(Span, Span)> {
        if let Direction::Gather(result) = self.direction {
            Some((result, self.mask))
        } else {
            None
        }
    }

    pub(super) fn payload(self, frame: &mut [u64]) -> Option<IndexedIo<'_>> {
        let base = u32::try_from(*frame.get(super::ADDRESS)?).ok()?;
        let limit = u32::try_from(*frame.get(super::VALUE)?).ok()?;
        let (inputs, operation): (&[u64], _) = match self.direction {
            Direction::Gather(result) => {
                // Allocation grows downward. Reserve the load result before
                // the addresses and mask, so they are all below this split.
                let (inputs, reply) = frame.split_at_mut_checked(result.base(16)?)?;
                (
                    inputs,
                    Operation::Gather(reply.get_mut(..16)?.try_into().ok()?),
                )
            }
            Direction::Scatter { source, add } => (
                &*frame,
                Operation::Scatter {
                    source: cells(source, frame)?,
                    add,
                },
            ),
        };
        let lanes = Lanes {
            first: cells(self.first, inputs)?,
            second: if let Some(span) = self.second {
                Some(cells(span, inputs)?)
            } else {
                None
            },
            enabled: enables(self.mask, inputs)?,
        };
        Some(IndexedIo {
            base,
            limit,
            lanes,
            operation,
        })
    }
}

impl Lanes<'_> {
    /// Preserve lane order across chunks. A partial Q lane can split a
    /// transfer into two runs. Atomic adds always use the complete lane.
    pub(crate) fn visit<E>(
        &self,
        mut issue: impl FnMut(u32, std::ops::Range<usize>) -> Result<(), E>,
    ) -> Result<(), E> {
        use crate::isa::hexagon::memory_access::vector_store_runs;
        let size = if self.second.is_some() { 2 } else { 4 };
        for start in (0..128).step_by(size) {
            let enabled = (self.enabled >> start) & ((1u128 << size) - 1);
            if enabled == 0 {
                continue;
            }
            let addresses = if start % 8 >= 4 {
                self.second.unwrap_or(self.first)
            } else {
                self.first
            };
            let address = (addresses[start / 8] >> (32 * ((start / size) & 1))) as u32;
            for run in vector_store_runs(enabled) {
                issue(
                    address.wrapping_add(run.start as u32),
                    start + run.start..start + run.end,
                )?;
            }
        }
        Ok(())
    }
}
