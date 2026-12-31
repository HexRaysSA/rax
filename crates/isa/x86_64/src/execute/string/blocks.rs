//! REP MOVS and REP STOS in blocks of elements that are in one page.
//!
//! A block leaves what its elements would leave one after the other. If a move
//! reads what an earlier element of it has written, the block repeats the bytes
//! between the two operands. The pages of a block are translated for its first
//! element, whose fault is then the one of the block.

use rax_core::error::{MemoryAccessKind, Result};

use super::{StringAddressSize, advance_index, index, reduce_count, rep_count};
use crate::cpu::X86_64Vcpu;
use crate::memory::AccessType;

const PAGE_SIZE: usize = 0x1000;
const PAGE_MASK: u64 = PAGE_SIZE as u64 - 1;

/// What a repeated string writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StringSource {
    /// Memory in a segment with this base, for MOVS.
    Segment(u64),
    /// The low bytes of the accumulator, for STOS.
    Accumulator(u64),
}

/// A REP MOVS or a REP STOS without its registers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RepeatedString {
    /// Bytes of an element: 1, 2, 4 or 8.
    pub size: u8,
    pub addresses: StringAddressSize,
    /// Whether DF is set.
    pub is_down: bool,
    pub source: StringSource,
    pub destination_base: u64,
}

/// The registers that a repeated string changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StringRegisters {
    /// RSI, which STOS does not use.
    pub source: u64,
    /// RDI.
    pub destination: u64,
    /// RCX.
    pub count: u64,
}

/// Addresses of the lowest byte of an operand.
#[derive(Clone, Copy)]
struct Operand {
    linear: u64,
    physical: u64,
}

/// Elements that are in one page of each operand.
struct Block {
    /// Only for MOVS.
    source: Option<Operand>,
    destination: Operand,
    bytes: usize,
}

impl RepeatedString {
    fn source_base(&self) -> Option<u64> {
        match self.source {
            StringSource::Segment(base) => Some(base),
            StringSource::Accumulator(_) => None,
        }
    }

    /// Number of elements from the one at the index `register` on, in the
    /// direction of the string, that are completely in the page of `linear` and
    /// in front of the wrap of the index.
    fn elements_in_page(&self, register: u64, linear: u64) -> u64 {
        let size = u64::from(self.size);
        let offset = index(register, self.addresses);
        let last_offset = index(u64::MAX, self.addresses);
        let above = (last_offset - offset).min(PAGE_MASK - (linear & PAGE_MASK)) + 1;
        if !self.is_down {
            above / size
        } else if above < size {
            0
        } else {
            offset.min(linear & PAGE_MASK) / size + 1
        }
    }

    pub(crate) fn elements_left(&self, registers: &StringRegisters) -> u64 {
        rep_count(registers.count, self.addresses)
    }

    /// Number of elements in the block that starts at `registers`, whose operands
    /// are at the linear addresses `source` and `destination`. Zero stands for an
    /// element that reaches into the next page or beyond the last offset.
    fn elements_in_block(
        &self,
        registers: &StringRegisters,
        source: Option<u64>,
        destination: u64,
    ) -> u64 {
        let elements = self.elements_in_page(registers.destination, destination);
        let elements = source.map_or(elements, |source| {
            elements.min(self.elements_in_page(registers.source, source))
        });
        elements.min(self.elements_left(registers))
    }

    /// Distance of a block with `bytes` bytes to the elements of itself that it
    /// reads, if it reads any that it has written.
    fn repeated_distance(&self, from: u64, to: u64, bytes: usize) -> Option<usize> {
        let distance = if self.is_down {
            from.wrapping_sub(to)
        } else {
            to.wrapping_sub(from)
        };
        (1..bytes as u64)
            .contains(&distance)
            .then_some(distance as usize)
    }

    /// The registers of the last element of a string that has ended with
    /// `registers`.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn last_element(&self, registers: &StringRegisters) -> StringRegisters {
        let reverse = Self {
            is_down: !self.is_down,
            ..*self
        };
        let mut last = *registers;
        reverse.advance(&mut last, 1);
        last
    }

    fn advance(&self, registers: &mut StringRegisters, elements: u64) {
        let distance = elements * u64::from(self.size);
        let behind = |index| advance_index(index, distance, !self.is_down, self.addresses);
        if self.source_base().is_some() {
            registers.source = behind(registers.source);
        }
        registers.destination = behind(registers.destination);
        registers.count = reduce_count(registers.count, elements, self.addresses);
    }
}

/// Run `work` with a buffer of `length` bytes, at most a page. To clear a page
/// takes longer than to copy most strings.
#[inline(always)]
fn with_buffer<R>(length: usize, work: impl FnOnce(&mut [u8]) -> R) -> R {
    const SHORT: usize = 256;
    if length <= SHORT {
        work(&mut [0; SHORT][..length])
    } else {
        work(&mut [0; PAGE_SIZE][..length])
    }
}

/// Fill a buffer with copies of its first `period` bytes.
fn repeat_upwards(buffer: &mut [u8], period: usize) {
    let mut filled = period;
    while filled < buffer.len() {
        let next = filled.min(buffer.len() - filled);
        buffer.copy_within(..next, filled);
        filled += next;
    }
}

/// Fill a buffer with copies of its last `period` bytes.
fn repeat_downwards(buffer: &mut [u8], period: usize) {
    let length = buffer.len();
    let mut filled = period;
    while filled < length {
        let next = filled.min(length - filled);
        buffer.copy_within(length - next.., length - filled - next);
        filled += next;
    }
}

impl X86_64Vcpu {
    /// Complete elements until none is left. An earlier end without an error
    /// leaves the next element to the interpreter: it is in a device, or in a
    /// page with code of this CPU. After an error, the registers are those of
    /// the element with the fault.
    ///
    /// The caller has established that nothing needs the elements one by one.
    pub(crate) fn run_string_blocks(
        &mut self,
        string: &RepeatedString,
        registers: &mut StringRegisters,
    ) -> Result<()> {
        let count = string.elements_left(registers);
        if count == 0 {
            return Ok(());
        }
        let StringSource::Accumulator(value) = string.source else {
            return self.run_blocks_with(string, registers, |cpu, block| {
                cpu.move_block(string, block)
            });
        };
        let element = u64::MAX >> (64 - 8 * u32::from(string.size));
        let copies = ((value & element) * (u64::MAX / element)).to_le_bytes();
        if count <= 32 {
            self.store_blocks(string, registers, [copies; 32].as_flattened())
        } else if self.mmu.observes_accesses() {
            // A block is one entry of the log.
            self.store_blocks(string, registers, [copies; PAGE_SIZE / 8].as_flattened())
        } else {
            self.store_blocks(string, registers, [copies; 128].as_flattened())
        }
    }

    /// Store a string whose elements repeat in `pattern`.
    fn store_blocks(
        &mut self,
        string: &RepeatedString,
        registers: &mut StringRegisters,
        pattern: &[u8],
    ) -> Result<()> {
        self.run_blocks_with(string, registers, |cpu, block| {
            let Operand { linear, physical } = block.destination;
            for offset in (0..block.bytes).step_by(pattern.len()) {
                let bytes = &pattern[..pattern.len().min(block.bytes - offset)];
                cpu.mmu.write_phys(physical + offset as u64, bytes)?;
                cpu.mmu.log_block(true, linear + offset as u64, bytes);
            }
            Ok(true)
        })
    }

    /// [`Self::run_string_blocks`] on RSI, RDI and RCX.
    pub(super) fn run_string_in_registers(&mut self, string: &RepeatedString) -> Result<()> {
        let mut registers = StringRegisters {
            source: self.regs.rsi,
            destination: self.regs.rdi,
            count: self.regs.rcx,
        };
        let result = self.run_string_blocks(string, &mut registers);
        self.regs.rsi = registers.source;
        self.regs.rdi = registers.destination;
        self.regs.rcx = registers.count;
        result
    }

    /// Linear addresses of the operands of the next element. STOS has no source.
    #[inline(always)]
    pub(crate) fn string_operands(
        &self,
        string: &RepeatedString,
        registers: &StringRegisters,
    ) -> (Option<u64>, u64) {
        let linear = |base, register| self.segment_linear(base, index(register, string.addresses));
        let source = string
            .source_base()
            .map(|base| linear(base, registers.source));
        let destination = linear(string.destination_base, registers.destination);
        (source, destination)
    }

    /// Find the blocks of a string for `complete`. It returns false if it leaves
    /// the block to the interpreter.
    #[inline(always)]
    fn run_blocks_with(
        &mut self,
        string: &RepeatedString,
        registers: &mut StringRegisters,
        complete: impl Fn(&mut Self, &Block) -> Result<bool>,
    ) -> Result<()> {
        loop {
            if string.elements_left(registers) == 0 {
                return Ok(());
            }
            let (source, destination) = self.string_operands(string, registers);
            let mut elements = string.elements_in_block(registers, source, destination);
            let is_complete = if elements == 0 {
                elements = 1;
                self.run_split_element(string, source, destination)?
            } else if let Some(block) = self.find_block(string, source, destination, elements)? {
                complete(self, &block)?
            } else {
                false
            };
            if !is_complete {
                return Ok(());
            }
            #[cfg(test)]
            {
                self.string_blocks += 1;
            }
            string.advance(registers, elements);
        }
    }

    /// Translate the operands of a block whose first element is at the linear
    /// addresses `source` and `destination`, in the order of its accesses.
    fn find_block(
        &mut self,
        string: &RepeatedString,
        source: Option<u64>,
        destination: u64,
        elements: u64,
    ) -> Result<Option<Block>> {
        let size = string.size;
        let bytes = elements * u64::from(size);
        // The first element of a string downwards is the last one in memory.
        let below = if string.is_down {
            bytes - u64::from(size)
        } else {
            0
        };
        let operand = |linear: u64, physical: u64| Operand {
            linear: linear - below,
            physical: physical - below,
        };
        let source = match source {
            Some(linear) => {
                self.check_alignment(linear, size, MemoryAccessKind::Read)?;
                let physical = self.mmu.translate(linear, AccessType::Read, &self.sregs)?;
                if self.mmu.page_has_device(physical) {
                    return Ok(None);
                }
                Some(operand(linear, physical))
            }
            None => None,
        };
        self.check_alignment(destination, size, MemoryAccessKind::Write)?;
        let physical = self
            .mmu
            .translate(destination, AccessType::Write, &self.sregs)?;
        if self.mmu.page_has_code(destination, physical) || self.mmu.page_has_device(physical) {
            return Ok(None);
        }
        Ok(Some(Block {
            source,
            destination: operand(destination, physical),
            bytes: bytes as usize,
        }))
    }

    /// Whether [`Self::run_string_blocks`] completes the string, or changes nothing
    /// because the string has only one block. Otherwise the interpreter has to
    /// execute one of its elements, or an embedder watches the memory of one.
    ///
    /// Pages in front of such an element become accessed and dirty. The
    /// interpreter completes the elements in them.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    pub(crate) fn can_complete_string(
        &mut self,
        string: &RepeatedString,
        registers: &StringRegisters,
    ) -> bool {
        let mut next = *registers;
        loop {
            let left = string.elements_left(&next);
            if left == 0 {
                return true;
            }
            let (source, destination) = self.string_operands(string, &next);
            let elements = string.elements_in_block(&next, source, destination);
            if elements == 0 {
                if !self.is_split_in_plain_ram(string, source, destination) {
                    return false;
                }
                string.advance(&mut next, 1);
                continue;
            }
            let mut operands = source.into_iter().chain([destination]);
            if operands.any(|linear| self.watches_elements(string, linear, elements)) {
                return false;
            }
            if elements == left && next == *registers {
                return true;
            }
            let Ok(Some(block)) = self.find_block(string, source, destination, elements) else {
                return false;
            };
            let Block { source, bytes, .. } = block;
            let to = block.destination.physical;
            let is_repeated = source.is_some_and(|source| {
                let distance = string.repeated_distance(source.physical, to, bytes);
                distance.is_some()
            });
            if source.is_some_and(|source| !self.mmu.in_ram(source.physical, bytes))
                || !self.mmu.in_ram(to, bytes)
                || is_repeated && self.mmu.observes_accesses()
            {
                return false;
            }
            string.advance(&mut next, elements);
        }
    }

    /// Whether an embedder watches one of the `elements` in one page whose first
    /// one is at `linear`.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    fn watches_elements(&self, string: &RepeatedString, linear: u64, elements: u64) -> bool {
        let size = u64::from(string.size);
        let below = if string.is_down {
            (elements - 1) * size
        } else {
            0
        };
        self.mmu.is_watched(linear - below, elements * size)
    }

    /// Whether an element that reaches into the next page is in RAM that it may
    /// access, that nobody watches and that has no code of this CPU. Elements that
    /// reach beyond the last linear address are left to the interpreter.
    #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
    fn is_split_in_plain_ram(
        &mut self,
        string: &RepeatedString,
        source: Option<u64>,
        destination: u64,
    ) -> bool {
        let size = usize::from(string.size);
        let mut operands = source.into_iter().chain([destination]);
        if operands.any(|first| self.segment_linear(first, size as u64 - 1) < first) {
            return false;
        }
        let is_readable =
            source.is_none_or(|source| self.mmu.read_range_is_plain_ram(source, size, &self.sregs));
        is_readable
            && self
                .mmu
                .write_range_is_plain_ram(destination, size, &self.sregs)
    }

    /// Complete an element that reaches into the next page or beyond the last
    /// offset. Returns false if the interpreter has to do so.
    #[cold]
    fn run_split_element(
        &mut self,
        string: &RepeatedString,
        source: Option<u64>,
        destination: u64,
    ) -> Result<bool> {
        let size = string.size;
        let read = source.map(|linear| (linear, false));
        for (first, is_write) in read.into_iter().chain([(destination, true)]) {
            let last = self.segment_linear(first, u64::from(size) - 1);
            for linear in [first, last] {
                let access = if is_write {
                    AccessType::Write
                } else {
                    AccessType::Read
                };
                let Ok(physical) = self.mmu.translate(linear, access, &self.sregs) else {
                    return Ok(false);
                };
                if self.mmu.page_has_device(physical)
                    || is_write && self.mmu.page_has_code(linear, physical)
                {
                    return Ok(false);
                }
            }
        }
        let value = match (string.source, source) {
            (StringSource::Accumulator(value), _) => value,
            (StringSource::Segment(_), Some(linear)) => self.read_mem(linear, size)?,
            (StringSource::Segment(_), None) => return Ok(false),
        };
        self.write_mem(destination, value, size)?;
        Ok(true)
    }

    fn move_block(&mut self, string: &RepeatedString, block: &Block) -> Result<bool> {
        let &Block {
            source: Some(source),
            destination,
            bytes,
        } = block
        else {
            return Ok(false);
        };
        let (from, to) = (source.physical, destination.physical);
        let is_observed = self.mmu.observes_accesses();
        if let Some(distance) = string.repeated_distance(from, to, bytes) {
            if is_observed {
                return Ok(false);
            }
            self.repeat_block(string, from, to, bytes, distance)?;
            return Ok(true);
        }
        if !is_observed && self.mmu.copy_ram(from, to, bytes) {
            return Ok(true);
        }
        with_buffer(bytes, |buffer| {
            self.mmu.read_phys(from, buffer)?;
            self.mmu.write_phys(to, buffer)?;
            self.mmu.log_block(false, source.linear, buffer);
            self.mmu.log_block(true, destination.linear, buffer);
            Ok(true)
        })
    }

    /// Move a block whose elements read what others `distance` bytes away have
    /// written. Both operands are then in the same page.
    fn repeat_block(
        &mut self,
        string: &RepeatedString,
        from: u64,
        to: u64,
        bytes: usize,
        distance: usize,
    ) -> Result<()> {
        let size = usize::from(string.size);
        if distance >= size {
            return with_buffer(bytes, |buffer| {
                if string.is_down {
                    let first = bytes - distance;
                    self.mmu
                        .read_phys(from + first as u64, &mut buffer[first..])?;
                    repeat_downwards(buffer, distance);
                } else {
                    self.mmu.read_phys(from, &mut buffer[..distance])?;
                    repeat_upwards(buffer, distance);
                }
                self.mmu.write_phys(to, buffer)
            });
        }
        // An element reads a part of the one in front of it and a part of its
        // own destination.
        with_buffer(bytes + distance, |buffer| {
            self.mmu.read_phys(from.min(to), buffer)?;
            if string.is_down {
                for offset in (0..bytes).step_by(size).rev() {
                    let element = offset + distance;
                    buffer.copy_within(element..element + size, offset);
                }
                self.mmu.write_phys(to, &buffer[..bytes])
            } else {
                for offset in (0..bytes).step_by(size) {
                    buffer.copy_within(offset..offset + size, offset + distance);
                }
                self.mmu.write_phys(to, &buffer[distance..])
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

    use super::*;

    const MEMORY: usize = 0x8000;
    /// Lowest address of the operands.
    const DATA: u64 = 0x2000;

    fn contents(index: usize) -> u8 {
        (index as u32).wrapping_mul(0x9E37_79B1).to_be_bytes()[0]
    }

    fn machine(is_64_bit: bool) -> (Arc<GuestMemoryMmap>, X86_64Vcpu) {
        let ranges = [(GuestAddress(0), MEMORY)];
        let memory = Arc::new(GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap());
        let mut cpu = X86_64Vcpu::new(0, memory.clone());
        cpu.sregs.efer = u64::from(is_64_bit) << 10;
        cpu.sregs.cs.l = is_64_bit;
        (memory, cpu)
    }

    /// The elements one after the other, each with one load and one store.
    fn run_elements(memory: &mut [u8], string: &RepeatedString, registers: &mut StringRegisters) {
        let size = usize::from(string.size);
        let mask = match string.addresses {
            StringAddressSize::Addr16 => 0xFFFF,
            StringAddressSize::Addr32 => 0xFFFF_FFFF,
            StringAddressSize::Addr64 => u64::MAX,
        };
        // A narrow index keeps the upper 48 bits, or clears the upper 32 bits.
        let kept = |register: u64| match string.addresses {
            StringAddressSize::Addr16 => register & !mask,
            StringAddressSize::Addr32 | StringAddressSize::Addr64 => 0,
        };
        let step = if string.is_down {
            (size as u64).wrapping_neg()
        } else {
            size as u64
        };
        while registers.count & mask != 0 {
            let to = (string.destination_base + (registers.destination & mask)) as usize;
            let mut element = [0; 8];
            match string.source {
                StringSource::Segment(base) => {
                    let from = (base + (registers.source & mask)) as usize;
                    element[..size].copy_from_slice(&memory[from..from + size]);
                    registers.source =
                        kept(registers.source) | registers.source.wrapping_add(step) & mask;
                }
                StringSource::Accumulator(value) => element = value.to_le_bytes(),
            }
            memory[to..to + size].copy_from_slice(&element[..size]);
            registers.destination =
                kept(registers.destination) | registers.destination.wrapping_add(step) & mask;
            registers.count = kept(registers.count) | registers.count.wrapping_sub(1) & mask;
        }
    }

    /// Every distance of the operands up to twice the longest element and some
    /// longer ones, in both directions, and strings through the end of a page.
    #[test]
    fn blocks_leave_what_their_elements_do() {
        let distances = (0..=17).chain([31, 64, 100, 0x7FF, 0x1000]);
        let places: Vec<(u64, u64)> = distances
            .flat_map(|distance| [(0x100, 0x100 + distance), (0x100 + distance, 0x100)])
            .chain([(0xF81, 0x2100), (0x100, 0x1F83), (0xFC1, 0xFB3)])
            .collect();
        for size in [1, 2, 4, 8] {
            let addresses = [
                StringAddressSize::Addr16,
                StringAddressSize::Addr32,
                StringAddressSize::Addr64,
            ];
            for (addresses, base) in addresses.into_iter().zip([0x1230, 0x0F01, 0]) {
                let is_64_bit = addresses == StringAddressSize::Addr64;
                let (memory, mut cpu) = machine(is_64_bit);
                for &(from, to) in &places {
                    for count in [1, 2, 5, 16, 33, 300] {
                        for (is_down, moves) in
                            [(false, true), (false, false), (true, true), (true, false)]
                        {
                            let first = if is_down { (count - 1) * size } else { 0 };
                            let string = RepeatedString {
                                size: size as u8,
                                addresses,
                                is_down,
                                source: if moves {
                                    StringSource::Segment(base)
                                } else {
                                    StringSource::Accumulator(0x0102_0304_0506_0708)
                                },
                                destination_base: base,
                            };
                            let mut registers = StringRegisters {
                                source: DATA + from + first - base,
                                destination: DATA + to + first - base,
                                count,
                            };
                            let mut expected: Vec<u8> = (0..MEMORY).map(contents).collect();
                            memory.write_slice(&expected, GuestAddress(0)).unwrap();
                            let mut expected_registers = registers;
                            run_elements(&mut expected, &string, &mut expected_registers);

                            cpu.string_blocks = 0;
                            cpu.run_string_blocks(&string, &mut registers).unwrap();

                            let name = format!("{count} from {from:#x} to {to:#x}, {string:x?}");
                            assert_eq!(registers, expected_registers, "{name}");
                            let mut found = vec![0; MEMORY];
                            memory.read_slice(&mut found, GuestAddress(0)).unwrap();
                            assert!(found == expected, "{name}");
                            // Both operands reach at most three pages, with an
                            // element between them.
                            assert!(cpu.string_blocks <= 9, "{name}: {}", cpu.string_blocks);
                        }
                    }
                }
            }
        }
    }

    /// A narrow index goes on at the start of the segment.
    #[test]
    fn blocks_end_at_the_last_offset() {
        const BASE: u64 = 0x2340;
        const LAST: u64 = 0xFFFF;
        let ranges = [(GuestAddress(0), 0x2_0000)];
        for (is_down, first) in [(false, LAST - 0x7F), (true, 0x7E)] {
            let memory = Arc::new(GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap());
            let mut cpu = X86_64Vcpu::new(0, memory.clone());
            let string = RepeatedString {
                size: 2,
                addresses: StringAddressSize::Addr16,
                is_down,
                source: StringSource::Accumulator(0x5A5A),
                destination_base: BASE,
            };
            let mut registers = StringRegisters {
                source: 0,
                destination: 0xAB_0000 | first,
                count: 0xCD_0000 | 0x80,
            };
            cpu.run_string_blocks(&string, &mut registers).unwrap();
            assert_eq!(registers.count, 0xCD_0000);
            let end = if is_down { LAST - 0x81 } else { 0x80 };
            assert_eq!(registers.destination, 0xAB_0000 | end);
            assert_eq!(cpu.string_blocks, 2);
            let written = |offset: u64| {
                let byte: u8 = memory.read_obj(GuestAddress(BASE + offset)).unwrap();
                byte == 0x5A
            };
            for offset in [0, 0x7F, LAST - 0x7F, LAST] {
                assert!(written(offset), "{offset:#x}");
            }
            for offset in [0x80, LAST - 0x80] {
                assert!(!written(offset), "{offset:#x}");
            }
        }
    }
}
