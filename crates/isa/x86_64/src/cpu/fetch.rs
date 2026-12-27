//! Instruction-window acquisition. Speculative bytes do not fault until needed.
use super::{MAX_INSN_LEN, X86_64Vcpu};
use rax_core::error::{Error, MemoryAccessKind, Result};

use crate::decode::DeferredFetchFault;

/// Instruction bytes, how many of them are valid, whether the next one has a
/// non-canonical address, and the fault that reading it raises.
pub(super) type Window = ([u8; MAX_INSN_LEN], usize, bool, Option<DeferredFetchFault>);

/// Size of the linear address space outside 64-bit mode.
const LINEAR_SPACE: u64 = 1 << 32;

fn execution_fault(error: Error) -> Error {
    match error {
        Error::GuestAccess(mut fault) => {
            fault.access = MemoryAccessKind::Fetch;
            fault.into()
        }
        other => other,
    }
}

impl X86_64Vcpu {
    /// Last offset in the code segment. 64-bit mode has no limit, and neither has
    /// a CS that nothing has loaded yet.
    #[inline]
    pub(crate) fn code_limit(&self) -> u64 {
        if self.sregs.cs.l || !self.sregs.cs.present {
            u64::from(u32::MAX)
        } else {
            u64::from(self.sregs.cs.limit)
        }
    }

    /// Fetch up to 15 bytes. Retain the exact inaccessible-byte address if the
    /// window is truncated; a short instruction that fits must still execute.
    pub(crate) fn fetch(&mut self) -> Result<Window> {
        if !self.sregs.cs.l {
            return self.fetch_from_segment();
        }
        let rip = self.regs.rip;
        self.mmu.mark_code_page(rip);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if let Some(bytes) = self.mmu.plain_instruction_window(rip, &self.sregs) {
            return Ok((bytes, MAX_INSN_LEN, false, None));
        }
        self.fetch_bytes(rip, MAX_INSN_LEN)
    }

    /// Fetch at CS:EIP. A byte behind the segment limit raises #GP(0) when the
    /// instruction needs it (Intel SDM 086 Vol. 3A, 7.15, #GP). Behind the last
    /// offset of a segment of 4 GiB, EIP and the linear address continue at 0
    /// (Vol. 3B, 24.33.1).
    fn fetch_from_segment(&mut self) -> Result<Window> {
        let offset = self.regs.rip & u64::from(u32::MAX);
        let limit = self.code_limit();
        if offset > limit {
            return Err(Error::GeneralProtection { error_code: 0 });
        }
        let available = if limit == u64::from(u32::MAX) {
            MAX_INSN_LEN
        } else {
            (limit - offset + 1).min(MAX_INSN_LEN as u64) as usize
        };
        let address = self.segment_linear(self.sregs.cs.base, offset);
        self.mmu.mark_code_page(address);
        self.fetch_bytes(address, available)
    }

    /// Fetch at most `available` bytes at the linear address `address`.
    fn fetch_bytes(&mut self, address: u64, available: usize) -> Result<Window> {
        self.mmu.set_fetch_active(true);
        let result = self.fetch_window(address, available);
        self.mmu.set_fetch_active(false);
        if let Ok((_, len, _, _)) = &result {
            self.mmu.record_fetch(address, *len as u8);
        }
        result
    }

    fn fetch_window(&mut self, address: u64, available: usize) -> Result<Window> {
        let mut buf = [0u8; MAX_INSN_LEN];
        let mut last_error =
            (available < MAX_INSN_LEN).then_some(Error::GeneralProtection { error_code: 0 });
        // Fixed upper bound: at most 15 reads, no mapping changes or retries of
        // execution. The decoder receives the fault only if it needs a missing byte.
        for len in (1..=available).rev() {
            match self.read_code(address, &mut buf[..len]) {
                Ok(()) => {
                    let (gp, fault) = match last_error {
                        Some(Error::GeneralProtection { .. }) => (true, None),
                        Some(Error::GuestAccess(fault)) => {
                            (false, Some(DeferredFetchFault::Physical(fault)))
                        }
                        Some(Error::PageFault { vaddr, error_code }) => (
                            false,
                            Some(DeferredFetchFault::Page {
                                address: vaddr,
                                error_code,
                            }),
                        ),
                        _ => (false, None),
                    };
                    return Ok((buf, len, gp, fault));
                }
                Err(error) => last_error = Some(execution_fault(error)),
            }
        }
        Err(last_error.expect("nonempty instruction fetch attempted"))
    }

    /// Read code whose linear addresses wrap at 4 GiB outside 64-bit mode.
    fn read_code(&mut self, address: u64, bytes: &mut [u8]) -> Result<()> {
        let end = address.wrapping_add(bytes.len() as u64);
        if self.sregs.cs.l || end <= LINEAR_SPACE {
            return self.mmu.read(address, bytes, &self.sregs);
        }
        let (first, rest) = bytes.split_at_mut((LINEAR_SPACE - address) as usize);
        self.mmu.read(address, first, &self.sregs)?;
        self.mmu.read(0, rest, &self.sregs)
    }
}
