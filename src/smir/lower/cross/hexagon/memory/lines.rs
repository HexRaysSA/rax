//! VMEM uses private 16-cell spans. Only the addressed line is lent to
//! the vCPU, which handles guest translation and the packet write log.
use super::vectors::{Span, pack_mask};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Load { result: Span, histogram: bool },
    Store { source: Span, mask: Option<Span> },
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Line {
    aligned: bool,
    direction: Direction,
}

pub(crate) enum LineIo<'a> {
    Load(&'a mut [u64; 16]),
    Store(&'a [u64; 16], Option<u128>),
}

fn cells(span: Span, frame: &[u64]) -> Option<&[u64; 16]> {
    let base = span.base(16)?;
    frame.get(base..base + 16)?.try_into().ok()
}

impl Line {
    pub(crate) fn load(aligned: bool, result: Span, histogram: bool) -> Self {
        Self {
            aligned,
            direction: Direction::Load { result, histogram },
        }
    }

    pub(crate) fn store(aligned: bool, source: Span, mask: Option<Span>) -> Self {
        Self {
            aligned,
            direction: Direction::Store { source, mask },
        }
    }

    pub(crate) fn aligned(self) -> bool {
        self.aligned
    }

    pub(crate) fn is_load(self) -> bool {
        matches!(self.direction, Direction::Load { .. })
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

    pub(super) fn payload(self, frame: &mut [u64]) -> Option<LineIo<'_>> {
        Some(match self.direction {
            Direction::Load { result, .. } => {
                let base = result.base(16)?;
                LineIo::Load(frame.get_mut(base..base + 16)?.try_into().ok()?)
            }
            Direction::Store { source, mask } => {
                let enables = if let Some(predicate) = mask {
                    let bytes = cells(predicate, frame)?;
                    Some(u128::from_le_bytes(std::array::from_fn(|i| {
                        pack_mask(bytes[i])
                    })))
                } else {
                    None
                };
                LineIo::Store(cells(source, frame)?, enables)
            }
        })
    }
}
