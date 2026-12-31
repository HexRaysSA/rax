//! SMIR memory adapters and the segmented Solana SBPF address space.

mod atomics;
mod layout;
#[cfg(test)]
mod tests;

use crate::memory::{FixedText, HostRegion, MemoryView};
pub use crate::{EbpfMemFault, EbpfMemory};
use rax_model_ebpf::decode::{AtomicKind, EbpfMemWidth};
use rax_state::Endian;
pub use rax_state::ebpf::{
    MM_BYTECODE_START, MM_HEAP_START, MM_INPUT_START, MM_REGION_SIZE, MM_RODATA_START,
    MM_STACK_START, VIRTUAL_ADDRESS_BITS,
};

use rax_smir::ir::memory::{FlatMemory, MemoryError, SmirMemory};

impl EbpfMemory for FlatMemory {
    fn native_view(&mut self, view: &mut MemoryView) -> bool {
        view.clear();
        if let Some((base, bytes)) = self.unobserved_bytes_mut() {
            // SAFETY: the bytes belong to this memory, whose length is fixed,
            // and nothing observes writes to them.
            view.regions.push(unsafe { region_view(base, bytes, true) });
        }
        true
    }

    fn atomic(
        &mut self,
        addr: u64,
        width: EbpfMemWidth,
        endian: Endian,
        kind: AtomicKind,
        operand: u64,
        expected: u64,
    ) -> Result<u64, EbpfMemFault> {
        atomics::private_memory(self, addr, width, endian, kind, operand, expected)
    }

    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        SmirMemory::read(self, addr, buf).map_err(|_| EbpfMemFault {
            addr,
            size: buf.len(),
            write: false,
        })
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
        SmirMemory::write(self, addr, data).map_err(|_| EbpfMemFault {
            addr,
            size: data.len(),
            write: true,
        })
    }
}

/// Host view of `bytes` at guest address `guest`.
///
/// # Safety
///
/// As for [`HostRegion::new`]: the bytes stay in place and unobserved for as
/// long as the memory that owns them hands out the view.
unsafe fn region_view(guest: u64, bytes: &mut [u8], writable: bool) -> HostRegion {
    // SAFETY: forwarded to the caller.
    unsafe { HostRegion::new(guest, bytes.len() as u64, bytes.as_mut_ptr(), writable) }
}

/// A single region in a Solana SBPF segmented virtual address space.
#[derive(Debug, Clone)]
pub struct SbpfMemoryRegion {
    /// Guest virtual base address (e.g. `MM_STACK_START`).
    pub vm_addr: u64,
    /// Backing bytes for this region.
    pub data: Vec<u8>,
    /// Whether guest stores to this region are permitted.
    pub writable: bool,
}

impl SbpfMemoryRegion {
    /// Create a read-only virtual memory region.
    pub fn new_readonly(vm_addr: u64, data: Vec<u8>) -> Self {
        Self {
            vm_addr,
            data,
            writable: false,
        }
    }

    /// Create a read-write virtual memory region.
    pub fn new_writable(vm_addr: u64, data: Vec<u8>) -> Self {
        Self {
            vm_addr,
            data,
            writable: true,
        }
    }
}

/// Segmented virtual memory mapping for Solana SBPF programs.
#[derive(Debug, Clone, Default)]
pub struct SbpfMemoryMapping {
    regions: Vec<SbpfMemoryRegion>,
    /// Whether an earlier region overlaps the one of the same index. Lookups
    /// take the first match, so such a region is not reached at every address.
    hidden: Vec<bool>,
    text: Option<ExecutableText>,
    /// Set before the stack region is added.
    stack_gap_size: Option<u64>,
}

/// Instructions outside the data regions. They never change.
#[derive(Debug, Clone)]
struct ExecutableText {
    region: SbpfMemoryRegion,
    identity: FixedText,
}

impl ExecutableText {
    fn new(bytecode: &[u8]) -> Self {
        Self {
            region: SbpfMemoryRegion::new_readonly(MM_BYTECODE_START, bytecode.to_vec()),
            identity: FixedText::new(),
        }
    }
}

impl SbpfMemoryMapping {
    /// Create an empty segmented memory map.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a segmented memory map from a list of regions.
    pub fn with_regions(regions: Vec<SbpfMemoryRegion>) -> Self {
        let mut map = Self::new();
        for region in regions {
            map.push(region);
        }
        map
    }

    /// Create a V3/V4 convenience map with rodata at address zero.
    /// Use `new_solana_with_config` for versioned executable layouts.
    ///
    /// Creates a 5-region virtual address map (`MM_RODATA_START`,
    /// `MM_BYTECODE_START`, `MM_STACK_START`, `MM_HEAP_START`, `MM_INPUT_START`).
    pub fn new_solana_default(
        bytecode: &[u8],
        rodata: &[u8],
        stack_size: usize,
        heap_size: usize,
        input: &[u8],
    ) -> Self {
        let mut map = Self::new();
        map.add_region(MM_RODATA_START, rodata.to_vec(), false);
        map.text = Some(ExecutableText::new(bytecode));
        map.add_region(MM_STACK_START, vec![0u8; stack_size], true);
        map.add_region(MM_HEAP_START, vec![0u8; heap_size], true);
        map.add_region(MM_INPUT_START, input.to_vec(), true);
        map
    }

    /// Add a memory region at `vm_addr`. Raw mappings must not overlap.
    pub fn add_region(&mut self, vm_addr: u64, data: Vec<u8>, writable: bool) {
        self.push(SbpfMemoryRegion {
            vm_addr,
            data,
            writable,
        });
    }

    fn push(&mut self, region: SbpfMemoryRegion) {
        let start = u128::from(region.vm_addr);
        let end = self.region_end(&region);
        let hidden = self
            .regions
            .iter()
            .any(|earlier| u128::from(earlier.vm_addr) < end && start < self.region_end(earlier));
        self.hidden.push(hidden);
        self.regions.push(region);
    }

    fn has_gaps(&self, region: &SbpfMemoryRegion) -> bool {
        self.stack_gap_size.is_some() && region.vm_addr == MM_STACK_START
    }

    /// End of the guest addresses that `region` can cover. The gaps of a V0
    /// stack double its extent.
    fn region_end(&self, region: &SbpfMemoryRegion) -> u128 {
        let scale = if self.has_gaps(region) { 2 } else { 1 };
        u128::from(region.vm_addr) + scale * region.data.len() as u128
    }

    /// Borrow a region's data starting at `vm_addr`.
    pub fn region_slice(&self, vm_addr: u64) -> Option<&[u8]> {
        self.regions
            .iter()
            .find(|r| r.vm_addr == vm_addr)
            .map(|r| r.data.as_slice())
            .or_else(|| {
                self.text
                    .as_ref()
                    .map(|text| &text.region)
                    .filter(|region| region.vm_addr == vm_addr)
                    .map(|region| region.data.as_slice())
            })
    }

    fn executable_slice(&self, addr: u64, len: usize) -> Result<&[u8], EbpfMemFault> {
        let Some(ExecutableText { region: text, .. }) = &self.text else {
            return self.find_slice(addr, len);
        };
        let fault = || EbpfMemFault {
            addr,
            size: len,
            write: false,
        };
        let offset = addr.checked_sub(text.vm_addr).ok_or_else(fault)?;
        let end = offset.checked_add(len as u64).ok_or_else(fault)?;
        if end > text.data.len() as u64 {
            return Err(fault());
        }
        Ok(&text.data[offset as usize..end as usize])
    }

    fn region_offset(
        region: &SbpfMemoryRegion,
        gap: Option<u64>,
        addr: u64,
        len: usize,
    ) -> Option<usize> {
        addr.checked_add(len as u64)?;
        let relative = addr.checked_sub(region.vm_addr)?;
        let offset = if region.vm_addr == MM_STACK_START
            && let Some(frame_size) = gap
        {
            let frame = relative / frame_size;
            if frame & 1 != 0 {
                return None;
            }
            // Anza MemoryRegion::get removes the gap bit from the starting
            // address, then bounds the complete access in contiguous backing.
            // Consequently a mapped-frame start may span its virtual gap.
            (frame / 2)
                .checked_mul(frame_size)?
                .checked_add(relative % frame_size)?
        } else {
            relative
        };
        let end = offset.checked_add(len as u64)?;
        (end <= region.data.len() as u64).then_some(offset as usize)
    }

    fn find_slice(&self, addr: u64, len: usize) -> Result<&[u8], EbpfMemFault> {
        for region in &self.regions {
            if let Some(offset) = Self::region_offset(region, self.stack_gap_size, addr, len) {
                return Ok(&region.data[offset..offset + len]);
            }
        }
        Err(EbpfMemFault {
            addr,
            size: len,
            write: false,
        })
    }

    fn find_slice_mut(&mut self, addr: u64, len: usize) -> Result<&mut [u8], EbpfMemFault> {
        for region in &mut self.regions {
            if let Some(offset) = Self::region_offset(region, self.stack_gap_size, addr, len) {
                if !region.writable {
                    return Err(EbpfMemFault {
                        addr,
                        size: len,
                        write: true,
                    });
                }
                return Ok(&mut region.data[offset..offset + len]);
            }
        }
        Err(EbpfMemFault {
            addr,
            size: len,
            write: true,
        })
    }
}

impl EbpfMemory for SbpfMemoryMapping {
    fn native_view(&mut self, view: &mut MemoryView) -> bool {
        view.clear();
        // Two guest addresses name each byte of a gapped stack, so stores to
        // instructions in it would go unnoticed.
        if self.stack_gap_size.is_some() && self.text.is_none() {
            return false;
        }
        view.segmented = true;
        view.text = self.text.as_ref().map(|text| text.identity.clone());
        for (index, region) in self.regions.iter_mut().enumerate() {
            if self.hidden[index] {
                continue;
            }
            // SAFETY: the bytes belong to this mapping, which keeps its
            // regions in place and has no observers.
            let host = unsafe { region_view(region.vm_addr, &mut region.data, region.writable) };
            match self.stack_gap_size {
                Some(frame_size) if region.vm_addr == MM_STACK_START => {
                    view.gapped_stack = Some((host, frame_size));
                }
                _ => view.regions.push(host),
            }
        }
        true
    }

    fn fetch_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        buf.copy_from_slice(self.executable_slice(addr, buf.len())?);
        Ok(())
    }
    fn atomic(
        &mut self,
        addr: u64,
        width: EbpfMemWidth,
        endian: Endian,
        kind: AtomicKind,
        operand: u64,
        expected: u64,
    ) -> Result<u64, EbpfMemFault> {
        atomics::private_memory(self, addr, width, endian, kind, operand, expected)
    }

    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        let slice = self.find_slice(addr, buf.len())?;
        buf.copy_from_slice(slice);
        Ok(())
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
        let slice = self.find_slice_mut(addr, data.len())?;
        slice.copy_from_slice(data);
        Ok(())
    }
}

impl SmirMemory for SbpfMemoryMapping {
    fn read(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), MemoryError> {
        self.read_bytes(addr, buf)
            .map_err(|f| MemoryError::AccessViolation {
                addr: f.addr,
                write: false,
            })
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), MemoryError> {
        self.write_bytes(addr, data)
            .map_err(|f| MemoryError::AccessViolation {
                addr: f.addr,
                write: true,
            })
    }

    fn atomic_load(
        &mut self,
        addr: u64,
        size: rax_smir::ir::types::MemWidth,
        _order: rax_smir::ir::types::MemoryOrder,
    ) -> Result<u64, MemoryError> {
        let mut buf = [0u8; 8];
        let n = size.bytes() as usize;
        self.read(addr, &mut buf[..n])?;
        Ok(u64::from_le_bytes(buf))
    }

    fn atomic_store(
        &mut self,
        addr: u64,
        value: u64,
        size: rax_smir::ir::types::MemWidth,
        _order: rax_smir::ir::types::MemoryOrder,
    ) -> Result<(), MemoryError> {
        let bytes = value.to_le_bytes();
        self.write(addr, &bytes[..size.bytes() as usize])
    }

    fn atomic_rmw(
        &mut self,
        addr: u64,
        op: rax_smir::ir::types::AtomicOp,
        operand: u64,
        size: rax_smir::ir::types::MemWidth,
        order: rax_smir::ir::types::MemoryOrder,
    ) -> Result<u64, MemoryError> {
        let old = self.atomic_load(addr, size, order)?;
        let bits = size.bytes() * 8;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let o = operand & mask;
        let old_m = old & mask;
        let new = match op {
            rax_smir::ir::types::AtomicOp::Add => old_m.wrapping_add(o),
            rax_smir::ir::types::AtomicOp::Sub => old_m.wrapping_sub(o),
            rax_smir::ir::types::AtomicOp::And => old_m & o,
            rax_smir::ir::types::AtomicOp::Or => old_m | o,
            rax_smir::ir::types::AtomicOp::Xor => old_m ^ o,
            rax_smir::ir::types::AtomicOp::Swap => o,
            rax_smir::ir::types::AtomicOp::Neg => 0u64.wrapping_sub(old_m),
            rax_smir::ir::types::AtomicOp::Nand => !(old_m & o),
            rax_smir::ir::types::AtomicOp::Umin => old_m.min(o),
            rax_smir::ir::types::AtomicOp::Umax => old_m.max(o),
            rax_smir::ir::types::AtomicOp::Min | rax_smir::ir::types::AtomicOp::Max => {
                let signed = |v: u64| ((v << (64 - bits)) as i64) >> (64 - bits);
                if op == rax_smir::ir::types::AtomicOp::Min {
                    signed(old_m).min(signed(o)) as u64
                } else {
                    signed(old_m).max(signed(o)) as u64
                }
            }
        } & mask;
        self.atomic_store(addr, new, size, order)?;
        Ok(old_m)
    }

    fn compare_and_swap(
        &mut self,
        addr: u64,
        expected: u64,
        new: u64,
        size: rax_smir::ir::types::MemWidth,
        success_order: rax_smir::ir::types::MemoryOrder,
        _failure_order: rax_smir::ir::types::MemoryOrder,
    ) -> Result<(u64, bool), MemoryError> {
        let old = self.atomic_load(addr, size, success_order)?;
        let bits = size.bytes() * 8;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        let old_m = old & mask;
        let exp_m = expected & mask;
        if old_m == exp_m {
            self.atomic_store(addr, new & mask, size, success_order)?;
            Ok((old_m, true))
        } else {
            Ok((old_m, false))
        }
    }

    fn load_exclusive(
        &mut self,
        addr: u64,
        size: rax_smir::ir::types::MemWidth,
    ) -> Result<u64, MemoryError> {
        self.atomic_load(addr, size, rax_smir::ir::types::MemoryOrder::Acquire)
    }

    fn store_exclusive(
        &mut self,
        addr: u64,
        value: u64,
        size: rax_smir::ir::types::MemWidth,
    ) -> Result<bool, MemoryError> {
        self.atomic_store(addr, value, size, rax_smir::ir::types::MemoryOrder::Release)?;
        Ok(true)
    }

    fn clear_exclusive(&mut self) {}

    fn fence(&mut self, _kind: rax_smir::ir::types::FenceKind) {}

    fn probe(&self, addr: u64, size: usize, write: bool) -> Result<(), MemoryError> {
        for region in &self.regions {
            if Self::region_offset(region, self.stack_gap_size, addr, size).is_some() {
                if write && !region.writable {
                    return Err(MemoryError::AccessViolation { addr, write: true });
                }
                return Ok(());
            }
        }
        Err(MemoryError::OutOfBounds { addr })
    }
}

impl rax_smir::lift::MemoryReader for SbpfMemoryMapping {
    fn read(&self, addr: u64, size: usize) -> Result<Vec<u8>, MemoryError> {
        self.executable_slice(addr, size)
            .map(|s| s.to_vec())
            .map_err(|_| MemoryError::OutOfBounds { addr })
    }
}
