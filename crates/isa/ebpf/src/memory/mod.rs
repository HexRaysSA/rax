//! Memory contract and shared guest RAM implementations.

use rax_model_ebpf::EbpfMemFault;
use rax_model_ebpf::decode::{AtomicKind, EbpfMemWidth};
use rax_state::Endian;
use vm_memory::GuestMemoryMmap;

mod atomic;
mod view;

pub use view::{DirectWrites, FixedText, HostRegion, MemoryView, SEGMENTS, SharedRam};

#[cfg(feature = "smir")]
pub mod smir;

#[cfg(test)]
mod tests;

/// Abstract byte-addressable guest memory for the eBPF / Solana SBPF interpreter.
pub trait EbpfMemory {
    /// Read executable bytes. Unified code/data backends use ordinary reads;
    /// SBPF executable mappings keep bytecode fetch separate from data access.
    fn fetch_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        self.read_bytes(addr, buf)
    }

    /// Describe the memory to native code. `view` still holds what an earlier
    /// call left there, perhaps of another memory; every field has to be
    /// right afterwards. Returns `false` when the memory does not keep the
    /// guarantees of [`MemoryView`]; programs then run in the interpreter.
    ///
    /// This is called before every run, so it should not allocate or lock.
    fn native_view(&mut self, view: &mut MemoryView) -> bool {
        view.clear();
        false
    }

    /// One indivisible guest-order atomic transaction, returning the old value.
    /// Custom/shared backends must override this method. A byte-only backend
    /// rejects atomics rather than synthesizing an interruptible load/store.
    fn atomic(
        &mut self,
        addr: u64,
        width: EbpfMemWidth,
        endian: Endian,
        kind: AtomicKind,
        operand: u64,
        expected: u64,
    ) -> Result<u64, EbpfMemFault> {
        let _ = (endian, kind, operand, expected);
        Err(EbpfMemFault {
            addr,
            size: width.bytes(),
            write: true,
        })
    }

    /// Read `buf.len()` bytes starting at `addr`.
    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault>;

    /// Write `data.len()` bytes starting at `addr`.
    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault>;

    /// Load an unsigned value of `width` bytes in the given `endian`, optionally
    /// sign-extending to 64 bits.
    fn load(
        &mut self,
        addr: u64,
        width: EbpfMemWidth,
        sign_extend: bool,
        endian: Endian,
    ) -> Result<u64, EbpfMemFault> {
        let mut buf = [0u8; 8];
        let n = width.bytes();
        self.read_bytes(addr, &mut buf[..n])?;
        let val = match (width, endian) {
            (EbpfMemWidth::B1, _) => {
                if sign_extend {
                    buf[0] as i8 as i64 as u64
                } else {
                    u64::from(buf[0])
                }
            }
            (EbpfMemWidth::B2, Endian::Little) => {
                let v = u16::from_le_bytes([buf[0], buf[1]]);
                if sign_extend {
                    v as i16 as i64 as u64
                } else {
                    u64::from(v)
                }
            }
            (EbpfMemWidth::B2, Endian::Big) => {
                let v = u16::from_be_bytes([buf[0], buf[1]]);
                if sign_extend {
                    v as i16 as i64 as u64
                } else {
                    u64::from(v)
                }
            }
            (EbpfMemWidth::B4, Endian::Little) => {
                let v = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                if sign_extend {
                    v as i32 as i64 as u64
                } else {
                    u64::from(v)
                }
            }
            (EbpfMemWidth::B4, Endian::Big) => {
                let v = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
                if sign_extend {
                    v as i32 as i64 as u64
                } else {
                    u64::from(v)
                }
            }
            (EbpfMemWidth::B8, Endian::Little) => u64::from_le_bytes(buf),
            (EbpfMemWidth::B8, Endian::Big) => u64::from_be_bytes(buf),
        };
        Ok(val)
    }

    /// Store the low `width` bytes of `val` to `addr` in the given `endian`.
    fn store(
        &mut self,
        addr: u64,
        val: u64,
        width: EbpfMemWidth,
        endian: Endian,
    ) -> Result<(), EbpfMemFault> {
        match (width, endian) {
            (EbpfMemWidth::B1, _) => self.write_bytes(addr, &[val as u8]),
            (EbpfMemWidth::B2, Endian::Little) => {
                self.write_bytes(addr, &(val as u16).to_le_bytes())
            }
            (EbpfMemWidth::B2, Endian::Big) => self.write_bytes(addr, &(val as u16).to_be_bytes()),
            (EbpfMemWidth::B4, Endian::Little) => {
                self.write_bytes(addr, &(val as u32).to_le_bytes())
            }
            (EbpfMemWidth::B4, Endian::Big) => self.write_bytes(addr, &(val as u32).to_be_bytes()),
            (EbpfMemWidth::B8, Endian::Little) => self.write_bytes(addr, &val.to_le_bytes()),
            (EbpfMemWidth::B8, Endian::Big) => self.write_bytes(addr, &val.to_be_bytes()),
        }
    }
}

impl EbpfMemory for GuestMemoryMmap {
    fn native_view(&mut self, view: &mut MemoryView) -> bool {
        view::shared_ram(self, view);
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
        atomic::shared_memory(self, addr, width, endian, kind, operand, expected)
    }

    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        (&*self).read_bytes(addr, buf)
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
        (&*self).write_bytes(addr, data)
    }
}

impl EbpfMemory for &GuestMemoryMmap {
    fn native_view(&mut self, view: &mut MemoryView) -> bool {
        view::shared_ram(self, view);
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
        atomic::shared_memory(self, addr, width, endian, kind, operand, expected)
    }

    fn read_bytes(&mut self, addr: u64, buf: &mut [u8]) -> Result<(), EbpfMemFault> {
        rax_memory::atomic_ram::read_bytes_relaxed(self, addr, buf).map_err(|_| EbpfMemFault {
            addr,
            size: buf.len(),
            write: false,
        })
    }

    fn write_bytes(&mut self, addr: u64, data: &[u8]) -> Result<(), EbpfMemFault> {
        rax_memory::reservations::write(self, addr, data).map_err(|_| EbpfMemFault {
            addr,
            size: data.len(),
            write: true,
        })
    }
}
