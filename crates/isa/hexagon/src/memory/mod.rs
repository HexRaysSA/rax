//! Guest memory access, addressing modes, translation, alignment and
//! exclusive and indexed operations.

mod addressing;
mod alignment;
mod atomic;
mod indexed;
mod mapping;

use crate::cpu::HexagonVcpu;
use crate::decode::{MemSign, MemWidth};
use crate::memory_access::external_limit;
use rax_core::error::{Error, Result};
use rax_core::guest::Endianness;
use rax_devices_hexagon::comet_timer::CometTimer;

/// An HVX vector's 32 little-endian words as a flat 128-byte array.
pub(crate) fn vec_to_bytes(v: &[u32; 32]) -> [u8; 128] {
    let mut b = [0u8; 128];
    for i in 0..32 {
        b[i * 4..i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
    }
    b
}

/// Inverse of [`vec_to_bytes`].
pub(crate) fn bytes_to_vec(b: &[u8; 128]) -> [u32; 32] {
    let mut v = [0u32; 32];
    for i in 0..32 {
        v[i] = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    }
    v
}

impl HexagonVcpu {
    // Scalar helpers take issued logical addresses. Effective-address
    // calculation, writeback and alignment checking use virtual addresses.
    pub(crate) fn read_u8(&self, addr: u64) -> Result<u8> {
        let mut buf = [0u8; 1];
        self.read_packet_data(addr, &mut buf)?;
        Ok(buf[0])
    }

    pub(crate) fn read_u16(&self, addr: u64) -> Result<u16> {
        let mut buf = [0u8; 2];
        self.read_packet_data(addr, &mut buf)?;
        Ok(match self.endian {
            Endianness::Little => u16::from_le_bytes(buf),
            Endianness::Big => u16::from_be_bytes(buf),
        })
    }

    fn read_u32(&self, addr: u64) -> Result<u32> {
        let mut buf = [0u8; 4];
        if let Some(vm) = &self.hvm
            && CometTimer::word(addr as u32)
        {
            buf = self.packet_timer(vm.time.timer).read(addr as u32);
        } else if let Some(hw) = self.issued_hardware().filter(|hw| hw.device_word(addr)) {
            buf = self.packet_device_read(hw, addr).to_le_bytes();
        } else {
            self.read_packet_data(addr, &mut buf)?;
        }
        Ok(match self.endian {
            Endianness::Little => u32::from_le_bytes(buf),
            Endianness::Big => u32::from_be_bytes(buf),
        })
    }

    pub(crate) fn read_u64(&self, addr: u64) -> Result<u64> {
        let mut buf = [0u8; 8];
        self.read_packet_data(addr, &mut buf)?;
        Ok(match self.endian {
            Endianness::Little => u64::from_le_bytes(buf),
            Endianness::Big => u64::from_be_bytes(buf),
        })
    }

    fn write_u8(&self, addr: u64, value: u8) -> Result<()> {
        self.write_packet_memory(addr, &[value])?;
        Ok(())
    }

    fn write_u16(&self, addr: u64, value: u16) -> Result<()> {
        let bytes = match self.endian {
            Endianness::Little => value.to_le_bytes(),
            Endianness::Big => value.to_be_bytes(),
        };
        self.write_packet_memory(addr, &bytes)?;
        Ok(())
    }

    fn write_u32(&self, addr: u64, value: u32) -> Result<()> {
        let bytes = match self.endian {
            Endianness::Little => value.to_le_bytes(),
            Endianness::Big => value.to_be_bytes(),
        };
        if (self.hvm.is_some() && CometTimer::word(addr as u32))
            || self
                .issued_hardware()
                .is_some_and(|hw| hw.device_word(addr))
        {
            self.stage_device(addr as u32, bytes);
        } else {
            self.write_packet_memory(addr, &bytes)?;
        }
        Ok(())
    }

    pub(crate) fn write_u64(&self, addr: u64, value: u64) -> Result<()> {
        let bytes = match self.endian {
            Endianness::Little => value.to_le_bytes(),
            Endianness::Big => value.to_be_bytes(),
        };
        self.write_packet_memory(addr, &bytes)?;
        Ok(())
    }

    /// Read a 128-byte HVX vector from memory as 32 little-endian words. HVX
    /// vmem is byte-transparent (the vector's byte order is memory order), so
    /// the words use the same LE packing as the `v[]` register storage.
    pub(crate) fn read_vec(&self, addr: u32) -> Result<[u32; 32]> {
        let mut buf = [0u8; 128];
        self.read_virtual(addr, &mut buf, true)?;
        let mut v = [0u32; 32];
        for i in 0..32 {
            v[i] = u32::from_le_bytes([buf[i * 4], buf[i * 4 + 1], buf[i * 4 + 2], buf[i * 4 + 3]]);
        }
        Ok(v)
    }

    pub(crate) fn fetch_word(&mut self, pc: u32) -> Result<u32> {
        if pc & 3 != 0 {
            return Err(Error::AlignmentFault {
                pc: pc as u64,
                address: pc as u64,
                alignment: 4,
                access: rax_core::error::MemoryAccessKind::Fetch,
            });
        }
        if self.hardware.is_some() {
            return self.fetch_hardware_word(pc);
        }
        // Instruction words belong to the packet-entry image even when a
        // pending store overlaps a later word of this same packet.
        let mut bytes = [0; 4];
        let logical = self.logical_address(pc, rax_core::error::MemoryAccessKind::Fetch)?;
        self.read_packet_ram(logical, &mut bytes)?;
        Ok(match self.endian {
            Endianness::Little => u32::from_le_bytes(bytes),
            Endianness::Big => u32::from_be_bytes(bytes),
        })
    }

    pub(crate) fn is_mmio(addr: u64) -> bool {
        external_limit(addr).is_none()
    }

    pub(crate) fn load_mem(&self, addr: u64, width: MemWidth, sign: MemSign) -> Result<u32> {
        match width {
            MemWidth::Byte => {
                let val = self.read_u8(addr)?;
                Ok(match sign {
                    MemSign::Signed => (val as i8 as i32) as u32,
                    MemSign::Unsigned => val as u32,
                })
            }
            MemWidth::Half => {
                let val = self.read_u16(addr)?;
                Ok(match sign {
                    MemSign::Signed => (val as i16 as i32) as u32,
                    MemSign::Unsigned => val as u32,
                })
            }
            MemWidth::Word => self.read_u32(addr),
            MemWidth::Double => Err(Error::Emulator(
                "doubleword load not supported yet".to_string(),
            )),
        }
    }

    pub(crate) fn store_mem(&self, addr: u64, width: MemWidth, value: u32) -> Result<()> {
        match width {
            MemWidth::Byte => self.write_u8(addr, value as u8),
            MemWidth::Half => self.write_u16(addr, value as u16),
            MemWidth::Word => self.write_u32(addr, value),
            MemWidth::Double => Err(Error::Emulator(
                "doubleword store not supported yet".to_string(),
            )),
        }
    }
}
