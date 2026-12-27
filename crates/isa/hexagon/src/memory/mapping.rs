//! Effective addresses are virtual until issue. Pending writes, MMIO exits
//! and reservations are bound to their translated addresses until retirement.
use crate::cpu::HexagonVcpu;
use crate::decode::MemWidth;
use crate::hardware::icache::Change as CacheAction;
use crate::hvm::{Hvm, mmu::Fault};
use crate::indexed::VMEM_ADDRESS_ERROR;
use crate::memory_access::Target;
use rax_core::error::MemoryAccessKind::{self, Fetch, Read, Write};
use rax_core::error::{Error, Result};
use rax_core::guest::{Endianness, HexagonIsa};
use rax_devices_hexagon::comet_timer::CometTimer;
use rax_memory::reservations;
use std::ops::Range;
use std::sync::Arc;
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap};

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

    pub(crate) fn hvm_fault(fault: Fault) -> Error {
        match fault {
            Fault::Access { address, cause } => Error::PageFault {
                vaddr: u64::from(address),
                error_code: u64::from(cause),
            },
            Fault::InvalidMap { descriptor } => Error::HexagonMachineCheck {
                cause: 0x03,
                address: descriptor,
            },
        }
    }

    fn translated(
        &self,
        address: u32,
        access: MemoryAccessKind,
        target: Target,
    ) -> Result<(u64, usize)> {
        self.translated_as(address, access, target, false)
    }

    pub(crate) fn translated_as(
        &self,
        address: u32,
        access: MemoryAccessKind,
        target: Target,
        force_user: bool,
    ) -> Result<(u64, usize)> {
        let device = || {
            Self::hvm_fault(Fault::Access {
                address,
                cause: VMEM_ADDRESS_ERROR,
            })
        };
        if let Some(hw) = self.issued_hardware().filter(|hw| hw.mmu_enabled()) {
            let hit = hw
                .translate_as(
                    address,
                    access,
                    self.old_regs().pc(),
                    target,
                    if force_user {
                        crate::HexagonPrivilege::User
                    } else {
                        hw.privilege()
                    },
                )
                .map_err(|cause| Error::PageFault {
                    vaddr: address.into(),
                    error_code: cause.into(),
                })?;
            if hit.multiple {
                self.effects
                    .multiple
                    .store(true, std::sync::atomic::Ordering::Relaxed);
            }
            return Ok((hit.physical, hit.remaining));
        }
        let Some(vm) = &self.hvm else {
            let remaining = target
                .extent(address, usize::MAX, None)
                .ok_or_else(device)?;
            let remaining = if let Some(hw) = self.issued_hardware() {
                hw.device_extent(address.into(), remaining, target, access)
                    .map_err(|cause| Error::PageFault {
                        vaddr: address.into(),
                        error_code: cause.into(),
                    })?
            } else {
                remaining
            };
            return Ok((address.into(), remaining));
        };
        let translation = vm
            .map
            .translate(
                address,
                access,
                force_user || vm.user,
                self.endian,
                |at, bytes| self.read_packet_ram(at.into(), bytes).is_ok(),
            )
            .map_err(Self::hvm_fault)?;
        let logical = translation.logical;
        let remaining = target
            .extent(logical, translation.remaining(), Some(translation.cache))
            .ok_or_else(device)?;
        let assigned = if CometTimer::contains(logical) {
            target == Target::ScalarWord && CometTimer::word(logical)
        } else {
            self.mem.address_in_range(GuestAddress(u64::from(logical)))
                || Self::is_mmio(logical.into())
        };
        if !assigned {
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
        Ok((logical.into(), remaining))
    }

    // Only naturally aligned scalars reach these paths. Every supported
    // scalar width divides the smallest (4096-byte) translation granule.
    pub(crate) fn logical_address(&self, address: u32, access: MemoryAccessKind) -> Result<u64> {
        self.translated(address, access, Target::Ordinary)
            .map(|(logical, _)| logical)
    }

    pub(crate) fn exclusive_address(&self, address: u32, access: MemoryAccessKind) -> Result<u64> {
        self.translated(address, access, Target::Exclusive)
            .map(|(physical, _)| physical)
    }

    /// ICINVA is a translation probe. It does not access the target PA,
    /// demand alignment, or consume an outstanding device response.
    pub(crate) fn instruction_invalidation(&self, address: u32) -> Result<Option<CacheAction>> {
        match self.translated(address, Fetch, Target::InstructionProbe) {
            Ok(_) => Ok(Some(CacheAction::InstructionSet(address))),
            Err(Error::PageFault { vaddr, error_code }) => {
                match crate::memory_access::icinva_fault(error_code as u8) {
                    None => Ok(None),
                    Some(cause) => Err(Error::PageFault {
                        vaddr,
                        error_code: cause.into(),
                    }),
                }
            }
            Err(error) => Err(error),
        }
    }

    pub(crate) fn scalar_address(
        &self,
        address: u32,
        access: MemoryAccessKind,
        width: MemWidth,
    ) -> Result<u64> {
        let target = if width == MemWidth::Word {
            Target::ScalarWord
        } else {
            Target::Ordinary
        };
        self.translated(address, access, target)
            .map(|(logical, _)| logical)
    }

    pub(crate) fn rmw_address(&self, address: u32) -> Result<u64> {
        self.modify_address(address, None)
    }

    pub(crate) fn modify_address(&self, address: u32, width: Option<MemWidth>) -> Result<u64> {
        // A scalar MEMOP reads then writes. A scatter increment probes
        // write permission first and cannot address a device.
        let target = match width {
            Some(MemWidth::Word) => Target::ScalarWord,
            Some(_) => Target::Ordinary,
            None => Target::Vector,
        };
        let (first, second) = if width.is_some() {
            (Read, Write)
        } else {
            (Write, Read)
        };
        let (logical, _) = self.translated(address, first, target)?;
        if self.translated(address, second, target)?.0 != logical {
            return Err(Error::Emulator(
                "HVM mapping changed during read-modify-write".into(),
            ));
        }
        Ok(logical)
    }

    /// Bytes from an address of a virtual processor on that one gather or
    /// scatter can use.
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    pub(crate) fn indexed_extent(&self, address: u32, access: MemoryAccessKind) -> Option<usize> {
        let (_, remaining) = self.translated(address, access, Target::Indexed).ok()?;
        Some(remaining)
    }

    /// V69 HVX §§3.3, 4.3. The entire inclusive region must fit in
    /// the first translation, even when no enabled lane reaches its end.
    /// The flat profile has no guest page table.
    pub(crate) fn check_indexed_region(&self, base: u32, limit: u32, write: bool) -> Result<()> {
        if self.hvm.is_some() || self.issued_hardware().is_some() {
            let access = if write { Write } else { Read };
            let (_, remaining) = self.translated(base, access, Target::Indexed)?;
            if limit as usize >= remaining {
                return Err(Self::hvm_fault(Fault::Access {
                    address: base,
                    cause: VMEM_ADDRESS_ERROR,
                }));
            }
        }
        Ok(())
    }

    /// Translate a range and pass each part of it in one mapping on.
    pub(crate) fn mapped_spans(
        &self,
        mut address: u32,
        size: usize,
        access: MemoryAccessKind,
        target: Target,
        mut apply: impl FnMut(u64, Range<usize>) -> Result<()>,
    ) -> Result<()> {
        let mut offset = 0;
        let mut first_bank = None;
        while offset < size {
            let (logical, remaining) = self.translated(address, access, target)?;
            let chunk = remaining.min(size - offset);
            // VMEMU can cross a page but cannot mix VTCM and ordinary
            // memory. Compare the physical mappings, not the VA bits.
            if (offset != 0 || chunk < size)
                && let Some(hw) = self.issued_hardware()
            {
                hw.check_vector_fragment(&mut first_bank, logical)
                    .map_err(|cause| Error::PageFault {
                        vaddr: address.into(),
                        error_code: cause.into(),
                    })?;
            }
            apply(logical, offset..offset + chunk)?;
            offset += chunk;
            address = address.wrapping_add(chunk as u32);
        }
        Ok(())
    }

    pub(crate) fn read_virtual(&self, address: u32, bytes: &mut [u8], forward: bool) -> Result<()> {
        self.mapped_spans(
            address,
            bytes.len(),
            Read,
            Target::Vector,
            |logical, span| {
                if forward {
                    self.read_packet_data(logical, &mut bytes[span])
                } else {
                    self.read_packet_ram(logical, &mut bytes[span])
                }
            },
        )
    }

    /// V69 §5.10.5. Check the original virtual address before translation.
    /// This is a write-only transaction, even for an uncached line.
    pub(crate) fn zero_cache_line(&self, pc: u32, address: u32) -> Result<()> {
        if address & 31 != 0 {
            return Err(Error::AlignmentFault {
                pc: u64::from(pc),
                address: u64::from(address),
                alignment: 32,
                access: Write,
            });
        }
        // The aligned line cannot span two 4 KiB translations.
        self.write_packet_memory(self.logical_address(address, Write)?, &[0; 32])
    }

    pub(crate) fn write_virtual(&self, address: u32, bytes: &[u8]) -> Result<()> {
        self.mapped_spans(
            address,
            bytes.len(),
            Write,
            Target::Vector,
            |logical, span| self.write_packet_memory(logical, &bytes[span]),
        )
    }

    /// V69 HVX §3.6. A byte mask never relaxes the permission check,
    /// even if all bytes are disabled. Do not read the unselected bytes.
    pub(crate) fn write_vector(
        &self,
        address: u32,
        bytes: &[u8; 128],
        mask: Option<u128>,
        gather: bool,
    ) -> Result<()> {
        if mask.is_none() && !gather {
            return self.write_virtual(address, bytes);
        }
        let target = if gather {
            Target::Indexed
        } else {
            Target::Vector
        };
        self.probe_virtual_write(address, bytes.len(), target)?;
        let mask = mask.unwrap_or(u128::MAX);
        for span in crate::memory_access::vector_store_runs(mask) {
            self.write_virtual(address.wrapping_add(span.start as u32), &bytes[span])?;
        }
        Ok(())
    }

    fn probe_virtual_write(&self, address: u32, size: usize, target: Target) -> Result<()> {
        self.mapped_spans(address, size, Write, target, |logical, span| {
            self.require_ram_span(logical, span.len())?;
            reservations::preflight_write(&self.mem, logical, span.len())?;
            Ok(())
        })
    }
}
