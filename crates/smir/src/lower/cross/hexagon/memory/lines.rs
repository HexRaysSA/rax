//! VMEM uses private 16-cell spans. Only the addressed line is lent to
//! the vCPU, which handles guest translation and the packet write log.
use super::VectorIo;
use super::vectors::Span;
use crate::abi::hexagon::vectors::pack_mask;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Load { result: Span, histogram: bool },
    Store { source: Span, mask: Option<Span> },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Line {
    aligned: bool,
    direction: Direction,
}

pub(super) fn cells(span: Span, frame: &[u64]) -> Option<&[u64; 16]> {
    let base = span.base(16)?;
    frame.get(base..base + 16)?.try_into().ok()
}

pub(super) fn enables(mask: Span, frame: &[u64]) -> Option<u128> {
    let bytes = cells(mask, frame)?;
    Some(u128::from_le_bytes(std::array::from_fn(|i| {
        pack_mask(bytes[i])
    })))
}

impl Line {
    pub(in super::super) fn consumes(self, result: Span, valid: Span) -> bool {
        self.aligned
            && self.direction
                == Direction::Store {
                    source: result,
                    mask: Some(valid),
                }
    }

    pub(in super::super) fn load(aligned: bool, result: Span, histogram: bool) -> Self {
        Self {
            aligned,
            direction: Direction::Load { result, histogram },
        }
    }

    pub(in super::super) fn store(aligned: bool, source: Span, mask: Option<Span>) -> Self {
        Self {
            aligned,
            direction: Direction::Store { source, mask },
        }
    }

    pub(in super::super) fn aligned(self) -> bool {
        self.aligned
    }

    pub(in super::super) fn is_load(self) -> bool {
        matches!(self.direction, Direction::Load { .. })
    }

    /// First cells of the data and of the byte mask of a store.
    pub(in super::super) fn spans(self) -> (usize, Option<usize>) {
        let first = |span: Span| span.base(span.cells()).unwrap_or_default();
        match self.direction {
            Direction::Load { result, .. } => (first(result), None),
            Direction::Store { source, mask } => (first(source), mask.map(first)),
        }
    }

    pub(super) fn may_cancel(self) -> bool {
        !matches!(
            self.direction,
            Direction::Load {
                histogram: true,
                ..
            }
        )
    }

    pub(super) fn payload(self, frame: &mut [u64]) -> Option<VectorIo<'_>> {
        Some(match self.direction {
            Direction::Load { result, .. } => {
                let base = result.base(16)?;
                VectorIo::Load(frame.get_mut(base..base + 16)?.try_into().ok()?)
            }
            Direction::Store { source, mask } => {
                let enables = if let Some(predicate) = mask {
                    Some(enables(predicate, frame)?)
                } else {
                    None
                };
                VectorIo::Store(cells(source, frame)?, enables)
            }
        })
    }
}
