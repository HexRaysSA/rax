//! HVX V69 §§3.3 and 4.3. A region has an inclusive byte limit. Normal
//! scatter/gather permits unaligned elements. Scatter-add rounds the offset
//! down first. Reject an element crossing the end before testing its Q bits.
use super::memory_access::vector_store_runs;

pub(crate) const VMEM_ADDRESS_ERROR: u8 = 0x26;
pub(crate) type Line = [u8; 128];

/// Captured vector operands. A wide offset pair interleaves its two sets
/// of 32 word offsets to address 64 halfword elements.
pub(crate) struct Indexed {
    pub(crate) first: Line,
    pub(crate) second: Option<Line>,
    pub(crate) mask: u128,
    pub(crate) region: Region,
}

#[derive(Clone, Copy)]
pub(crate) struct Region {
    pub(crate) base: u32,
    pub(crate) limit: u32,
    width: u32,
}

impl Region {
    pub(crate) fn new(base: u32, modifier: u32, width: u8) -> Option<Self> {
        if !matches!(width, 2 | 4) || (modifier as i32) < 0 {
            return None;
        }
        let width = u32::from(width);
        let base = base & !(width - 1);
        let limit = modifier | (width - 1);
        base.checked_add(limit)?;
        Some(Self { base, limit, width })
    }
}

impl Indexed {
    fn offset(&self, lane: usize) -> u32 {
        if let Some(second) = &self.second {
            let input = if lane & 1 == 0 { &self.first } else { second };
            let start = (lane / 2) * 4;
            u32::from_le_bytes(input[start..start + 4].try_into().unwrap())
        } else if self.region.width == 2 {
            let start = lane * 2;
            u32::from(u16::from_le_bytes(
                self.first[start..start + 2].try_into().unwrap(),
            ))
        } else {
            let start = lane * 4;
            u32::from_le_bytes(self.first[start..start + 4].try_into().unwrap())
        }
    }

    /// The callback receives only bytes enabled by both bounds and Q.
    /// The traversal is linear in the vector length, with no lane allocation.
    pub(crate) fn visit<E>(
        &self,
        accumulate: bool,
        mut transfer: impl FnMut(u32, std::ops::Range<usize>) -> Result<(), E>,
    ) -> Result<(), E> {
        let Region { base, limit, width } = self.region;
        let size = width as usize;
        let byte_bits = (1u128 << size) - 1;
        for lane in 0..128 / size {
            let mut offset = self.offset(lane);
            if accumulate {
                offset &= !(width - 1);
            }
            // Avoid wrapping a large unsigned offset into the region.
            if offset > limit - (width - 1) {
                continue;
            }
            let start = lane * size;
            let address = base + offset;
            let bits = (self.mask >> start) & byte_bits;
            for run in vector_store_runs(bits) {
                transfer(
                    address + run.start as u32,
                    start + run.start..start + run.end,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn gather<E>(
        &self,
        mut read: impl FnMut(u32, &mut [u8]) -> Result<(), E>,
    ) -> Result<(Line, u128), E> {
        let mut line = [0; 128];
        let mut valid = 0u128;
        self.visit(false, |address, range| {
            read(address, &mut line[range.clone()])?;
            valid |= ((1u128 << range.len()) - 1) << range.start;
            Ok::<_, E>(())
        })?;
        Ok((line, valid))
    }
}
