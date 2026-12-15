//! HVM addresses are virtual until issue. Pending writes, MMIO exits and
//! reservations are bound to their issued logical addresses until retirement.
use super::*;
use crate::error::MemoryAccessKind::{self, Fetch, Read, Write};
use crate::isa::hexagon::hvm::{Hvm, mmu::Fault};
use std::ops::Range;
use vm_memory::GuestMemory;

impl HexagonVcpu {
    /// Construct a guest-mode CPU with a bootstrap identity map. The
    /// existing bare-metal constructor retains its flat address space.
    pub fn new_hvm(
        id: u32,
        mem: Arc<GuestMemoryMmap>,
        isa: HexagonIsa,
        endian: Endianness,
    ) -> Self {
        let mut cpu = Self::new(id, mem, isa, endian);
        cpu.hvm = Some(Hvm::new(endian));
        cpu
    }

    fn translated(&self, address: u32, access: MemoryAccessKind) -> Result<(u32, usize)> {
        let Some(vm) = &self.hvm else {
            return Ok((address, usize::MAX));
        };
        let translation = vm
            .map
            .translate(address, access, vm.user, self.endian, |at, bytes| {
                self.require_ram_span(at, bytes.len()).is_ok()
                    && self
                        .monitor
                        .read_protected(&self.mem, u64::from(at), bytes)
                        .is_ok()
            })
            .map_err(|fault| match fault {
                Fault::Access { address, cause } => Error::PageFault {
                    vaddr: u64::from(address),
                    error_code: u64::from(cause),
                },
                Fault::InvalidMap { descriptor } => Error::HexagonMachineCheck {
                    cause: 0x03,
                    address: descriptor,
                },
            })?;
        let logical = translation.logical;
        if !self.mem.address_in_range(GuestAddress(u64::from(logical))) && !Self::is_mmio(logical) {
            // HVM §9.2: an otherwise valid page can refer to logical
            // memory outside the machine's assigned regions.
            return Err(Error::PageFault {
                vaddr: u64::from(address),
                error_code: match access {
                    Fetch => 0x11,
                    Read => 0x22,
                    Write => 0x23,
                },
            });
        }
        Ok((logical, translation.remaining()))
    }

    // Only naturally aligned scalars reach these paths. Every supported
    // scalar width divides the smallest (4096-byte) translation granule.
    pub(super) fn logical_address(&self, address: u32, access: MemoryAccessKind) -> Result<u32> {
        self.translated(address, access).map(|(logical, _)| logical)
    }

    pub(super) fn rmw_address(&self, address: u32) -> Result<u32> {
        let logical = self.logical_address(address, Write)?;
        if self.logical_address(address, Read)? != logical {
            return Err(Error::Emulator(
                "HVM mapping changed during read-modify-write".into(),
            ));
        }
        Ok(logical)
    }

    fn mapped_spans(
        &self,
        mut address: u32,
        size: usize,
        access: MemoryAccessKind,
        mut apply: impl FnMut(u32, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        let mut offset = 0;
        while offset < size {
            let (logical, remaining) = self.translated(address, access)?;
            let chunk = remaining.min(size - offset);
            apply(logical, offset..offset + chunk)?;
            offset += chunk;
            address = address.wrapping_add(chunk as u32);
        }
        Ok(())
    }

    pub(super) fn read_virtual(&self, address: u32, bytes: &mut [u8], forward: bool) -> Result<()> {
        self.mapped_spans(address, bytes.len(), Read, |logical, span| {
            if forward {
                self.read_packet_data(logical, &mut bytes[span])
            } else {
                self.read_packet_ram(logical, &mut bytes[span])
            }
        })
    }

    pub(super) fn write_virtual(&self, address: u32, bytes: &[u8]) -> Result<()> {
        self.mapped_spans(address, bytes.len(), Write, |logical, span| {
            self.write_packet_memory(logical, &bytes[span])
        })
    }

    pub(super) fn probe_virtual_write(&self, address: u32, size: usize) -> Result<()> {
        self.mapped_spans(address, size, Write, |logical, span| {
            self.require_ram_span(logical, span.len())?;
            reservations::preflight_write(&self.mem, u64::from(logical), span.len())?;
            Ok(())
        })
    }

    pub(super) fn virtual_instruction(
        &mut self,
        reg: u8,
        number: u8,
        results: &mut [Option<u32>; 32],
    ) -> Result<Option<VcpuExit>> {
        let Some(vm) = &mut self.hvm else {
            return Err(Error::Emulator(
                "Hexagon trap1 requires a supervisor or HVM".into(),
            ));
        };
        if vm.user {
            return Ok(Some(VcpuExit::Exception(0x1b)));
        }
        // HVM Table A-1 fixes the arguments of the two MMU operations
        // in R0 and R1. The register form is for register-mapped services.
        if reg == 0
            && let Some(status) = vm.memory_call(number, self.regs.r[0], self.regs.r[1])
        {
            results[0] = Some(status);
            return Ok(None);
        }
        Err(Error::Emulator(format!(
            "unsupported HVM trap1(r{reg},#{number})"
        )))
    }
}
