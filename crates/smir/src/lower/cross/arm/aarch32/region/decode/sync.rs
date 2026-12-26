//! Exclusive, acquiring and releasing accesses, and swaps.

use super::super::op::{Exclusive, Op};
use super::{Decoder, core_register};
use rax_model_arm::decoder::Mnemonic;

/// The registers of an exclusive or ordered access.
struct Registers {
    /// The result of an exclusive store.
    d: u32,
    t: u32,
    /// The second register of a doubleword.
    t2: u32,
    n: u32,
    offset: u32,
}

impl Decoder<'_> {
    pub(super) fn synchronization(&self) -> Option<Op> {
        match self.insn.mnemonic {
            Mnemonic::LDXRB => self.load_exclusive(1, false),
            Mnemonic::LDXRH => self.load_exclusive(2, false),
            Mnemonic::LDXR => self.load_exclusive(4, false),
            Mnemonic::LDXP => self.load_exclusive(8, false),
            Mnemonic::LDAXRB => self.load_exclusive(1, true),
            Mnemonic::LDAXRH => self.load_exclusive(2, true),
            Mnemonic::LDAXR => self.load_exclusive(4, true),
            Mnemonic::LDAXP => self.load_exclusive(8, true),
            Mnemonic::STXRB => self.store_exclusive(1, false),
            Mnemonic::STXRH => self.store_exclusive(2, false),
            Mnemonic::STXR => self.store_exclusive(4, false),
            Mnemonic::STXP => self.store_exclusive(8, false),
            Mnemonic::STLXRB => self.store_exclusive(1, true),
            Mnemonic::STLXRH => self.store_exclusive(2, true),
            Mnemonic::STLXR => self.store_exclusive(4, true),
            Mnemonic::STLXP => self.store_exclusive(8, true),
            Mnemonic::CLREX => Some(Op::ClearExclusive),
            Mnemonic::LDARB => self.load_acquire(1),
            Mnemonic::LDARH => self.load_acquire(2),
            Mnemonic::LDAR => self.load_acquire(4),
            Mnemonic::STLRB => self.store_release(1),
            Mnemonic::STLRH => self.store_release(2),
            Mnemonic::STLR => self.store_release(4),
            Mnemonic::SWP => Some(Op::Swap {
                rt: core_register(self.field(12, 4))?,
                rm: core_register(self.field(0, 4))?,
                rn: core_register(self.field(16, 4))?,
                size: if self.bit(22) { 1 } else { 4 },
            }),
            _ => None,
        }
    }

    fn registers(&self) -> Registers {
        let n = self.field(16, 4);
        if !self.thumb {
            let is_load = self.bit(20);
            let t = self.field(if is_load { 12 } else { 0 }, 4);
            return Registers {
                d: self.field(12, 4),
                t,
                t2: t + 1,
                n,
                offset: 0,
            };
        }
        // LDREX and STREX of a word have an offset where the other forms
        // have registers.
        let has_offset = self.raw & 0xffe0_0000 == 0xe840_0000;
        let t = self.field(12, 4);
        Registers {
            d: self.field(if has_offset { 8 } else { 0 }, 4),
            t,
            t2: self.field(8, 4),
            n,
            offset: if has_offset { self.field(0, 8) << 2 } else { 0 },
        }
    }

    fn exclusive(&self, registers: &Registers, size: u8, ordered: bool) -> Option<Exclusive> {
        let rt2 = if size == 8 {
            // The core rejects a pair that is not consecutive from an even
            // register in A32, or that names one register twice in T32.
            let is_pair = if self.thumb {
                registers.t != registers.t2
            } else {
                registers.t & 1 == 0
            };
            if !is_pair {
                return None;
            }
            Some(core_register(registers.t2)?)
        } else {
            None
        };
        Some(Exclusive {
            rt: core_register(registers.t)?,
            rt2,
            size,
            rn: core_register(registers.n)?,
            offset: registers.offset,
            ordered,
        })
    }

    fn load_exclusive(&self, size: u8, ordered: bool) -> Option<Op> {
        self.exclusive(&self.registers(), size, ordered)
            .map(Op::LoadExclusive)
    }

    fn store_exclusive(&self, size: u8, ordered: bool) -> Option<Op> {
        let registers = self.registers();
        Some(Op::StoreExclusive {
            rd: core_register(registers.d)?,
            access: self.exclusive(&registers, size, ordered)?,
        })
    }

    fn load_acquire(&self, size: u8) -> Option<Op> {
        let registers = self.registers();
        Some(Op::LoadAcquire {
            rt: core_register(registers.t)?,
            rn: core_register(registers.n)?,
            size,
        })
    }

    fn store_release(&self, size: u8) -> Option<Op> {
        let registers = self.registers();
        Some(Op::StoreRelease {
            rt: core_register(registers.t)?,
            rn: core_register(registers.n)?,
            size,
        })
    }
}
