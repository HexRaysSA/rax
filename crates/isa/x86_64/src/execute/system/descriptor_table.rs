//! Descriptor-table register memory operands for SGDT, SIDT, LGDT and LIDT.

use crate::cpu::X86_64Vcpu;
use rax_core::error::{MemoryAccessKind, Result};

/// Alignment of the contents of GDTR and IDTR in memory, which SGDT and SIDT
/// check at CPL 3 (Intel SDM 086 Vol. 3A, Table 7-7).
const IMAGE_ALIGNMENT: u8 = 4;

impl X86_64Vcpu {
    /// Read a complete descriptor-table pseudo-descriptor before exposing
    /// either field. Long mode reads 10 bytes (16-bit limit + 64-bit base).
    /// Legacy and compatibility modes read 6 bytes; a 16-bit operand retains
    /// only the low 24 base bits, while a 32-bit operand retains all 32.
    #[inline]
    pub(crate) fn read_descriptor_table_mem(
        &mut self,
        addr: u64,
        operand_size: u8,
    ) -> Result<(u16, u64)> {
        let long_mode = self.sregs.cs.l;
        let len = if long_mode { 10 } else { 6 };
        let mut payload = [0u8; 10];
        self.mmu.read(addr, &mut payload[..len], &self.sregs)?;

        let limit = u16::from_le_bytes(payload[..2].try_into().unwrap());
        let (base, _traced_base, _traced_size) = if long_mode {
            let base = u64::from_le_bytes(payload[2..10].try_into().unwrap());
            (base, base, 8)
        } else {
            let raw = u32::from_le_bytes(payload[2..6].try_into().unwrap());
            let base = if operand_size == 2 {
                raw & 0x00FF_FFFF
            } else {
                raw
            };
            (u64::from(base), u64::from(raw), 4)
        };

        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        {
            self.push_jit_mem_trace((0, addr, 2, u64::from(limit)));
            self.push_jit_mem_trace((0, addr.wrapping_add(2), _traced_size, _traced_base));
        }
        Ok((limit, base))
    }

    /// Store a descriptor-table register as one MMU transaction. In 64-bit
    /// mode the payload is the fixed 10-byte limit:base form; legacy and
    /// compatibility modes use the 6-byte limit:base form. The logical trace
    /// remains split into scalar widths supported by JIT verification.
    #[inline]
    pub(crate) fn write_descriptor_table_mem(
        &mut self,
        addr: u64,
        limit: u16,
        base: u64,
    ) -> Result<()> {
        let mut payload = [0u8; 10];
        payload[..2].copy_from_slice(&limit.to_le_bytes());
        let (len, base_size, traced_base) = if self.sregs.cs.l {
            payload[2..].copy_from_slice(&base.to_le_bytes());
            (10, 8, base)
        } else {
            let base32 = base as u32;
            payload[2..6].copy_from_slice(&base32.to_le_bytes());
            (6, 4, u64::from(base32))
        };
        self.check_alignment(addr, IMAGE_ALIGNMENT, MemoryAccessKind::Write)?;
        let result = self.mmu.write(addr, &payload[..len], &self.sregs);
        #[cfg(all(feature = "smir-jit", target_arch = "x86_64"))]
        if result.is_ok() {
            self.push_jit_mem_trace((1, addr, 2, u64::from(limit)));
            self.push_jit_mem_trace((1, addr.wrapping_add(2), base_size, traced_base));
        }
        result
    }
}
