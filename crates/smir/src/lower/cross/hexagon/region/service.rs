//! Accesses that the vCPU does for a packet.
//!
//! The translation table has no entry for an access that crosses a page, or for
//! stores that somebody has to learn of. The packet then runs alone in a region
//! with the option `single`. It stops at each of its accesses, so that the vCPU
//! learns of them in their order. The last run works on copies of the memory,
//! or on a host address that is valid for this run only.
//!
//! The elements of a gather or a scatter are one access. The code takes the
//! data of a gather from a line of the frame and leaves the data of a scatter
//! there.
use super::*;
use crate::abi::hexagon::vectors::pack_mask;
use rax_model_hexagon::memory_access::vector_store_runs;

/// Value of `SERVED` while the vCPU transfers the elements.
const TRANSFERRED: u64 = EXPECTED + 1;

/// What a packet does with its elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementAccess {
    Load,
    Store,
    /// Add to whole elements, whose addresses are aligned.
    Add,
}

/// Elements of a gather or a scatter in the order of their lanes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElementRequest {
    pub access: ElementAccess,
    /// Guest address and place in the vector of each run of enabled bytes. A
    /// run does not leave its element.
    pub runs: Vec<(u32, Range<usize>)>,
}

impl Region {
    /// The elements of the packet with this index. Its code has just stopped
    /// at one of them, so the frame has their addresses.
    pub fn elements(&self, frame: &RegionFrame, index: usize) -> Option<ElementRequest> {
        let elements = self.entries[index].elements?;
        let access = match (elements.scatter, elements.add) {
            (false, _) => ElementAccess::Load,
            (true, false) => ElementAccess::Store,
            (true, true) => ElementAccess::Add,
        };
        let cell = |line: usize, start: usize| frame.cell(line + start / 8);
        let size = elements.bytes as usize;
        let enabled = frame.mask(elements.mask);
        let mut runs = Vec::with_capacity(128 / size);
        for start in (0..128).step_by(size) {
            let bytes = enabled >> start & ((1 << size) - 1);
            // The first line has the first two elements of each chunk.
            let element = start % 8 / size;
            let pair = cell(elements.addresses[element / 2], start);
            let address = (pair >> (32 * (element % 2))) as u32;
            runs.extend(vector_store_runs(bytes).map(|run| {
                let place = start + run.start..start + run.end;
                (address.wrapping_add(run.start as u32), place)
            }));
        }
        Some(ElementRequest { access, runs })
    }
}

/// The next packet has to be the only one of its run, in a region with the
/// option `single`.
impl RegionFrame {
    /// Let the next packet stop at every access that it has not been given.
    pub fn expect_accesses(&mut self) {
        self.cells_mut()[SERVED] = EXPECTED;
        self.cells_mut()[LENT..LENT + ACCESSES].fill(EXPECTED);
    }

    /// Let the table decide about the accesses again.
    pub fn end_service(&mut self) {
        self.cells_mut()[SERVED] = 0;
        self.cells_mut()[LENT..LENT + ACCESSES].fill(0);
    }

    /// Let the access with this number use the copy at byte `start` of all
    /// copies, which gets `data`. There is one line for each access. A store
    /// leaves its bytes in the copy. Only a scalar can start inside of a cell,
    /// and it ends there too.
    pub fn lend_copy(&mut self, slot: u8, start: usize, data: &[u8]) {
        let (cell, offset) = (start / 8, start % 8);
        let copies = COPIES..COPIES + ACCESSES * VECTOR_CELLS;
        let cells = &mut self.cells_mut()[copies][cell..];
        if data.len() < 8 {
            let mut bytes = cells[0].to_le_bytes();
            bytes[offset..offset + data.len()].copy_from_slice(data);
            cells[0] = u64::from_le_bytes(bytes);
        }
        let (chunks, _) = data.as_chunks::<8>();
        for (cell, chunk) in cells.iter_mut().zip(chunks) {
            *cell = u64::from_le_bytes(*chunk);
        }
        let copy = cells.as_mut_ptr() as u64 + offset as u64;
        self.cells_mut()[LENT + usize::from(slot)] = copy;
        self.cells_mut()[LENT_MASK..LENT_MASK + VECTOR_CELLS].fill(u64::MAX);
    }

    /// Let the access with this number use guest memory at `host`.
    ///
    /// # Safety
    /// `RegionFrame::insert_page` has the requirements, which here only have to
    /// hold for the bytes of the access and for its next run.
    pub unsafe fn lend_memory(&mut self, slot: u8, host: *mut u8) {
        self.cells_mut()[LENT + usize::from(slot)] = host as u64;
    }

    /// The copy at byte `start` of all copies, up to the end of its line.
    pub fn copy(&self, start: usize) -> [u8; 128] {
        let mut data = self.bytes(COPIES + start / 128 * VECTOR_CELLS);
        data.copy_within(start % 128.., 0);
        data
    }

    /// Bytes of a copy that the vector store of the packet has written.
    pub fn stored_bytes(&self) -> u128 {
        self.mask(LENT_MASK)
    }

    /// Let the next packet take the data of its gather from here.
    pub fn supply_elements(&mut self, data: &[u8; 128]) {
        let (chunks, _) = data.as_chunks::<8>();
        for (cell, chunk) in self.cells_mut()[SERVED_LINE..].iter_mut().zip(chunks) {
            *cell = u64::from_le_bytes(*chunk);
        }
        self.cells_mut()[SERVED] = TRANSFERRED;
    }

    /// Let the next packet leave the data of its scatter for
    /// `deferred_elements`.
    pub fn defer_elements(&mut self) {
        self.cells_mut()[SERVED] = TRANSFERRED;
    }

    /// The data that a scatter has left.
    pub fn deferred_elements(&self) -> [u8; 128] {
        self.bytes(SERVED_LINE)
    }

    fn bytes(&self, line: usize) -> [u8; 128] {
        let mut data = [0; 128];
        let (chunks, _) = data.as_chunks_mut::<8>();
        for (index, chunk) in chunks.iter_mut().enumerate() {
            *chunk = self.cell(line + index).to_le_bytes();
        }
        data
    }

    /// One bit for each byte of a line of byte enables.
    fn mask(&self, line: usize) -> u128 {
        u128::from_le_bytes(std::array::from_fn(|index| {
            pack_mask(self.cell(line + index))
        }))
    }
}
