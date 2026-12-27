//! Memory facts needed by Linux ABI exception translation, in addition to
//! the storage and admission contract used by the architectural CPU adapters.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use vm_memory::{GuestAddress, GuestMemory};

use rax_core::error::{GuestMemoryFault, MemoryAccessKind};
use rax_memory::reservations::MemoryDomain;
use rax_user_core::mm::{AddressSpace, PAGE_SIZE};
use rax_user_cpu::aarch32::A32AddressSpace;
use rax_user_cpu::{AccessFault, AccessFaultKind, CpuAddressSpace};

/// Serializes rare 4-byte-aligned-but-not-8-byte-aligned or page-crossing
/// 64-bit pre-v6 `__kuser_cmpxchg64` operations when direct `AtomicU64` cannot
/// address a single naturally aligned 8-byte host word.
static KUSER_UNALIGNED_CAS64_LOCK: Mutex<()> = Mutex::new(());

/// Authoritative Linux exception-frame memory queries. A remote failure must
/// remain an emulator error; it must never fabricate an architectural #PF.
pub trait LinuxAddressSpace: CpuAddressSpace {
    /// Whether an address has a populated page in a VMA with at least one
    /// permission. Does not populate the page or change its permissions.
    fn resident_accessible(&self, address: u64) -> Result<bool, String>;

    /// Local execution is serialized with mapping and code changes.
    #[doc(hidden)]
    fn supports_aarch64_native_slices(&self) -> bool {
        false
    }

    /// Writes a 32-bit kernel-managed word inside `[vectors]` (such as the
    /// pre-v6 software TLS word at `0xffff_0ff0`), bypassing user `PROT_WRITE`
    /// while preserving COW isolation across forked address spaces.
    fn write_kuser_word(&self, address: u64, value: u32) {
        let _ = (address, value);
    }

    /// Host-atomic 32-bit compare-and-exchange for pre-v6 `__kuser_cmpxchg`
    /// (`0xffff_0fc0`).
    fn atomic_cmpxchg_u32(
        &self,
        address: u64,
        expected: u32,
        desired: u32,
        pc: u64,
    ) -> Result<bool, AccessFault> {
        if address & 3 != 0 {
            return Err(AccessFault {
                addr: address,
                access: MemoryAccessKind::Write,
                kind: AccessFaultKind::Alignment,
                pc,
            });
        }
        let _ = self
            .translate(address, MemoryAccessKind::Read)
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        let pa = self
            .translate(address, MemoryAccessKind::Write)
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        let host_ptr = self
            .physical_memory()
            .get_host_address(GuestAddress(pa))
            .map_err(|_| AccessFault {
                addr: address,
                access: MemoryAccessKind::Write,
                kind: AccessFaultKind::Unmapped,
                pc,
            })?;
        debug_assert_eq!((host_ptr as usize) & 3, 0);
        // SAFETY: `address` is 4-byte aligned, `translate(Write)` populated a
        // writable private/shared RAM frame in `physical_memory()`, and the
        // backing `GuestMemoryMmap` outlives `&self`.
        let atomic = unsafe { &*(host_ptr as *const AtomicU32) };
        let is_stored = MemoryDomain::for_memory(self.physical_memory()).with_coherent_host_write(
            host_ptr as usize,
            4,
            || {
                atomic
                    .compare_exchange(expected, desired, Ordering::SeqCst, Ordering::SeqCst)
                    .is_ok()
            },
        );
        if is_stored {
            self.a32_note_access(address, &desired.to_le_bytes(), MemoryAccessKind::Write);
        }
        Ok(is_stored)
    }

    /// Host-atomic 64-bit compare-and-exchange for pre-v6 `__kuser_cmpxchg64`
    /// (`0xffff_0f60`), reading `*old_ptr` and `*new_ptr` from user memory and
    /// atomically comparing/updating `*target_ptr`.
    fn atomic_cmpxchg_u64(
        &self,
        old_ptr: u64,
        new_ptr: u64,
        target_ptr: u64,
        pc: u64,
    ) -> Result<bool, AccessFault> {
        let mut old_bytes = [0u8; 8];
        let mut new_bytes = [0u8; 8];
        A32AddressSpace::read(self, old_ptr, &mut old_bytes)
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        A32AddressSpace::read(self, new_ptr, &mut new_bytes)
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        let expected = u64::from_le_bytes(old_bytes);
        let desired = u64::from_le_bytes(new_bytes);

        if target_ptr & 3 != 0 {
            return Err(AccessFault {
                addr: target_ptr,
                access: MemoryAccessKind::Write,
                kind: AccessFaultKind::Alignment,
                pc,
            });
        }

        if target_ptr & 7 == 0 && (target_ptr & (PAGE_SIZE - 1)) <= PAGE_SIZE - 8 {
            let _ = self
                .translate(target_ptr, MemoryAccessKind::Read)
                .map_err(|f| AccessFault::from_memory(f, pc))?;
            let pa = self
                .translate(target_ptr, MemoryAccessKind::Write)
                .map_err(|f| AccessFault::from_memory(f, pc))?;
            let host_ptr = self
                .physical_memory()
                .get_host_address(GuestAddress(pa))
                .map_err(|_| AccessFault {
                    addr: target_ptr,
                    access: MemoryAccessKind::Write,
                    kind: AccessFaultKind::Unmapped,
                    pc,
                })?;
            debug_assert_eq!((host_ptr as usize) & 7, 0);
            // SAFETY: `target_ptr` is 8-byte aligned within one 4 KiB page and
            // `translate(Write)` guaranteed a writable RAM frame.
            let atomic = unsafe { &*(host_ptr as *const AtomicU64) };
            let is_stored = MemoryDomain::for_memory(self.physical_memory())
                .with_coherent_host_write(host_ptr as usize, 8, || {
                    atomic
                        .compare_exchange(expected, desired, Ordering::SeqCst, Ordering::SeqCst)
                        .is_ok()
                });
            if is_stored {
                self.a32_note_access(target_ptr, &new_bytes, MemoryAccessKind::Write);
            }
            return Ok(is_stored);
        }

        // OABI / packed 4-byte-aligned (but `addr & 7 == 4`) 64-bit target:
        // pre-validate write permissions on both 32-bit halves before modifying.
        let _guard = KUSER_UNALIGNED_CAS64_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let hi_addr = target_ptr.checked_add(4).ok_or(AccessFault {
            addr: u64::MAX,
            access: MemoryAccessKind::Write,
            kind: AccessFaultKind::Unmapped,
            pc,
        })?;
        let _ = self
            .translate(target_ptr, MemoryAccessKind::Write)
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        let _ = self
            .translate(hi_addr, MemoryAccessKind::Write)
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        let mut cur_bytes = [0u8; 8];
        A32AddressSpace::read(self, target_ptr, &mut cur_bytes)
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        if u64::from_le_bytes(cur_bytes) != expected {
            return Ok(false);
        }
        A32AddressSpace::write(self, target_ptr, &desired.to_le_bytes())
            .map_err(|f| AccessFault::from_memory(f, pc))?;
        Ok(true)
    }
}

fn write_kuser_if_changed<R, W>(address: u64, value: u32, read: R, write_raw: W)
where
    R: FnOnce(u64, &mut [u8]) -> Result<(), GuestMemoryFault>,
    W: FnOnce(u64, &[u8]) -> Result<(), GuestMemoryFault>,
{
    let mut cur = [0u8; 4];
    if read(address, &mut cur).is_ok() && u32::from_le_bytes(cur) == value {
        return;
    }
    let _ = write_raw(address, &value.to_le_bytes());
}

impl LinuxAddressSpace for AddressSpace {
    fn supports_aarch64_native_slices(&self) -> bool {
        true
    }

    fn resident_accessible(&self, address: u64) -> Result<bool, String> {
        Ok(self.is_resident(address)
            && self
                .vma_at(address)
                .is_some_and(|vma| !vma.perms.is_empty()))
    }

    fn write_kuser_word(&self, address: u64, value: u32) {
        write_kuser_if_changed(
            address,
            value,
            |a, b| AddressSpace::read(self, a, b),
            |a, b| AddressSpace::write_raw(self, a, b),
        );
    }
}

#[cfg(unix)]
impl LinuxAddressSpace for crate::memory::owner::OwnerMemory {
    fn resident_accessible(&self, address: u64) -> Result<bool, String> {
        self.query_resident_accessible(address)
    }

    fn write_kuser_word(&self, address: u64, value: u32) {
        write_kuser_if_changed(
            address,
            value,
            |a, b| A32AddressSpace::read(self, a, b),
            |a, b| self.write_raw(a, b),
        );
    }
}

#[cfg(test)]
mod tests;
