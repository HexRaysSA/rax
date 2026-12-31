//! The memory accesses of instructions that the runtime executes.
//!
//! A device has to see an access at its time, which the runtime does not keep.
//! It executes a load or store only if [`Transfer`] finds that all bytes are in
//! RAM, and otherwise leaves the instruction to the owner of the CPU. An access
//! whose pages have translations in native code uses them ([`HostPages`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU16, AtomicU32, Ordering};

use rax_model_arm::decoder::{DecodedInsn, Mnemonic};
use rax_smir::lower::cross::arm::aarch32::region::decode::{
    synchronizes_core_registers, transfers_core_registers,
};

use super::DataUse;
use super::cache::page_of;
use super::config::NoMemory;
use crate::aarch32::cpu::{ArmMemory, Armv7Cpu, MemoryError};
use crate::aarch32::execute::instructions::Executor;

/// The bytes that one instruction accesses. They are consecutive and at most
/// 128.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Transfer {
    first: u32,
    last: u32,
    pub(super) usage: DataUse,
}

impl Transfer {
    pub(super) fn new(address: u32, size: u32, usage: DataUse) -> Self {
        Transfer {
            first: address,
            last: address.wrapping_add(size.max(1) - 1),
            usage,
        }
    }

    /// The pages of the first and of the last byte.
    pub(super) fn pages(&self) -> [u32; 2] {
        [self.first, self.last].map(page_of)
    }

    pub(super) fn address(&self) -> u32 {
        self.first
    }

    /// The number of bytes.
    pub(super) fn size(&self) -> u32 {
        self.last.wrapping_sub(self.first).wrapping_add(1)
    }

    /// Whether the address is a multiple of the size.
    pub(super) fn is_aligned(&self) -> bool {
        self.first % self.size() == 0
    }

    /// The access of the instruction at the PC, whose decoding is `insn`.
    /// `unaligned_fixup` is [`RegionEnv::unaligned_fixup`].
    ///
    /// Returns `None` if the instruction accesses no memory, or if it faults
    /// before that.
    ///
    /// [`RegionEnv::unaligned_fixup`]: super::RegionEnv::unaligned_fixup
    pub(super) fn of(
        cpu: &mut Armv7Cpu,
        insn: &DecodedInsn,
        unaligned_fixup: bool,
    ) -> Option<Self> {
        let base = cpu.regs[(insn.raw >> 16 & 15) as usize];
        let (base, words) = match insn.mnemonic {
            Mnemonic::RFE => (base, 2),
            Mnemonic::SRS => {
                let mode = (insn.raw & 0x1f) as u8;
                (Executor::new(cpu, &mut NoMemory).banked_sp(mode), 2)
            }
            _ if has_s_bit(insn) => (base, (insn.raw & 0xffff).count_ones()),
            // Those of the Wireless MMX unit.
            Mnemonic::LDC | Mnemonic::STC => return Self::rehearse(cpu, insn, unaligned_fixup),
            mnemonic
                if transfers_core_registers(mnemonic) || synchronizes_core_registers(mnemonic) =>
            {
                return Self::rehearse(cpu, insn, unaligned_fixup);
            }
            _ => return None,
        };
        let bytes = words * 4;
        let (is_pre_indexed, goes_up, _) = Executor::<NoMemory>::return_transfer_indexing(insn);
        let first = match (is_pre_indexed, goes_up) {
            (false, true) => base,
            (true, true) => base.wrapping_add(4),
            (false, false) => base.wrapping_sub(bytes).wrapping_add(4),
            (true, false) => base.wrapping_sub(bytes),
        };
        let usage = DataUse::of(insn.raw >> 20 & 1 == 0);
        Some(Self::new(first, bytes, usage))
    }

    /// Finds the access of a transfer of core or XScale registers by executing
    /// it on memory that only notes the addresses.
    fn rehearse(cpu: &mut Armv7Cpu, insn: &DecodedInsn, unaligned_fixup: bool) -> Option<Self> {
        // Whether an exclusive store accesses the memory depends on the
        // monitor.
        if let Some(access) = Executor::new(cpu, &mut NoMemory).exclusive_access(insn) {
            let usage = DataUse::of(access.status.is_some());
            return Some(Self::new(access.address, access.size.into(), usage));
        }
        let registers = (cpu.regs, cpu.cpsr.clone(), cpu.xscale);
        let mut memory = Notes {
            transfer: Cell::new(None),
            as_user: false,
            unaligned_fixup,
        };
        Executor::new(cpu, &mut memory).execute(insn);
        (cpu.regs, cpu.cpsr, cpu.xscale) = registers;
        memory.transfer.get()
    }
}

/// Whether the instruction is LDM or STM with the S bit, which transfers the
/// registers of User mode or returns from an exception.
fn has_s_bit(insn: &DecodedInsn) -> bool {
    !insn.state.is_thumb() && insn.raw >> 25 & 7 == 0b100 && insn.raw >> 22 & 1 != 0
}

/// Whether the instruction moves nothing but registers of the current mode to
/// or from memory, or loads the PC.
pub(super) fn is_plain(insn: &DecodedInsn) -> bool {
    transfers_core_registers(insn.mnemonic) && !has_s_bit(insn)
}

/// Whether the instruction is a load or store of other than floating-point
/// registers.
pub(super) fn accesses_memory(insn: &DecodedInsn) -> bool {
    let mnemonic = insn.mnemonic;
    has_s_bit(insn)
        || transfers_core_registers(mnemonic)
        || synchronizes_core_registers(mnemonic)
        || matches!(
            mnemonic,
            Mnemonic::RFE | Mnemonic::SRS | Mnemonic::LDC | Mnemonic::STC
        )
}

/// Memory that is zero and notes the bytes that an instruction accesses in
/// ascending order.
struct Notes {
    transfer: Cell<Option<Transfer>>,
    /// Whether the accesses have the permissions of User mode.
    as_user: bool,
    unaligned_fixup: bool,
}

impl Notes {
    fn note(&self, address: u32, size: u32, is_store: bool) {
        let usage = DataUse {
            is_store,
            as_user: self.as_user,
        };
        let mut transfer = Transfer::new(address, size, usage);
        if let Some(before) = self.transfer.get() {
            transfer.first = before.first;
            transfer.usage.is_store |= before.usage.is_store;
        }
        self.transfer.set(Some(transfer));
    }
}

impl ArmMemory for Notes {
    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        self.note(addr, 4, false);
        Ok(0)
    }

    fn write_word(&mut self, addr: u32, _value: u32) -> Result<(), MemoryError> {
        self.note(addr, 4, true);
        Ok(())
    }

    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        self.note(addr, 2, false);
        Ok(0)
    }

    fn write_halfword(&mut self, addr: u32, _value: u16) -> Result<(), MemoryError> {
        self.note(addr, 2, true);
        Ok(())
    }

    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        self.note(addr, 1, false);
        Ok(0)
    }

    fn write_byte(&mut self, addr: u32, _value: u8) -> Result<(), MemoryError> {
        self.note(addr, 1, true);
        Ok(())
    }

    fn set_user_access(&mut self, user: bool) {
        self.as_user = user;
    }

    fn linux_user_unaligned_fixup(&self) -> bool {
        self.unaligned_fixup
    }
}

/// The two pages of an access at the host addresses of the inline
/// translations.
pub(super) struct HostPages {
    /// The addresses of the guest pages and those of their RAM in the host.
    pub(super) pages: [(u32, *mut u8); 2],
    pub(super) is_big_endian: bool,
    pub(super) unaligned_fixup: bool,
}

impl HostPages {
    /// The host address of the byte at `address`.
    fn host(&self, address: u32) -> Result<*mut u8, MemoryError> {
        let page = page_of(address);
        let offset = (address - page) as usize;
        let (_, host) = self
            .pages
            .into_iter()
            .find(|&(known, _)| known == page)
            .ok_or(MemoryError::BusError(address))?;
        // SAFETY: the translation is that of a whole page of guest RAM.
        Ok(unsafe { host.add(offset) })
    }

    fn order<const N: usize>(&self, mut bytes: [u8; N]) -> [u8; N] {
        if self.is_big_endian {
            bytes.reverse();
        }
        bytes
    }

    /// Reads an element as single bytes, as an unaligned access does.
    fn read<const N: usize>(&self, address: u32) -> Result<[u8; N], MemoryError> {
        let mut bytes = [0; N];
        for (index, byte) in (0..).zip(&mut bytes) {
            let host = self.host(address.wrapping_add(index))?;
            // SAFETY: `host` is a byte of guest RAM that stays mapped while
            // native code runs. Others access it with atomic instructions.
            *byte = unsafe { AtomicU8::from_ptr(host) }.load(Ordering::Relaxed);
        }
        Ok(self.order(bytes))
    }

    /// Writes an element as single bytes, or nothing if one is elsewhere.
    fn write<const N: usize>(&self, address: u32, bytes: [u8; N]) -> Result<(), MemoryError> {
        let last = address.wrapping_add(N as u32 - 1);
        self.host(address).and(self.host(last))?;
        for (index, byte) in (0..).zip(self.order(bytes)) {
            let host = self.host(address.wrapping_add(index))?;
            // SAFETY: as for `read`. The translation is one for stores.
            unsafe { AtomicU8::from_ptr(host) }.store(byte, Ordering::Relaxed);
        }
        Ok(())
    }

    /// The host address of a word that one access reads or writes.
    fn aligned_word(&self, address: u32) -> Result<Option<&AtomicU32>, MemoryError> {
        let host = self.host(address)?;
        let is_aligned = address % 4 == 0;
        // SAFETY: an aligned word is in one page of guest RAM, which stays
        // mapped while native code runs, and pages are aligned in the host.
        // Others access it with atomic instructions.
        Ok(is_aligned.then(|| unsafe { AtomicU32::from_ptr(host.cast()) }))
    }

    /// The host address of a halfword that one access reads or writes.
    fn aligned_halfword(&self, address: u32) -> Result<Option<&AtomicU16>, MemoryError> {
        let host = self.host(address)?;
        let is_aligned = address % 2 == 0;
        // SAFETY: as for `aligned_word`.
        Ok(is_aligned.then(|| unsafe { AtomicU16::from_ptr(host.cast()) }))
    }
}

impl ArmMemory for HostPages {
    fn read_word(&self, addr: u32) -> Result<u32, MemoryError> {
        let bytes = match self.aligned_word(addr)? {
            Some(word) => self.order(word.load(Ordering::Relaxed).to_ne_bytes()),
            None => self.read(addr)?,
        };
        Ok(u32::from_le_bytes(bytes))
    }

    fn write_word(&mut self, addr: u32, value: u32) -> Result<(), MemoryError> {
        let bytes = value.to_le_bytes();
        match self.aligned_word(addr)? {
            Some(word) => {
                let value = u32::from_ne_bytes(self.order(bytes));
                word.store(value, Ordering::Relaxed);
                Ok(())
            }
            None => self.write(addr, bytes),
        }
    }

    fn read_halfword(&self, addr: u32) -> Result<u16, MemoryError> {
        let bytes = match self.aligned_halfword(addr)? {
            Some(halfword) => self.order(halfword.load(Ordering::Relaxed).to_ne_bytes()),
            None => self.read(addr)?,
        };
        Ok(u16::from_le_bytes(bytes))
    }

    fn write_halfword(&mut self, addr: u32, value: u16) -> Result<(), MemoryError> {
        let bytes = value.to_le_bytes();
        match self.aligned_halfword(addr)? {
            Some(halfword) => {
                let value = u16::from_ne_bytes(self.order(bytes));
                halfword.store(value, Ordering::Relaxed);
                Ok(())
            }
            None => self.write(addr, bytes),
        }
    }

    fn read_byte(&self, addr: u32) -> Result<u8, MemoryError> {
        self.read(addr).map(|[byte]| byte)
    }

    fn write_byte(&mut self, addr: u32, value: u8) -> Result<(), MemoryError> {
        self.write(addr, [value])
    }

    fn linux_user_unaligned_fixup(&self) -> bool {
        self.unaligned_fixup
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;

    use super::*;
    use rax_core::guest::Aarch32Isa;
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;
    use rax_model_arm::decoder::Decoder;

    const BASE: u32 = 0x5000;
    const PC: u32 = 0x8000;

    fn transfer_of(isa: Aarch32Isa, word: u32) -> Option<Transfer> {
        let mut cpu = Armv7Cpu::new();
        cpu.configure_core_profile(Aarch32CoreProfile::for_isa(isa));
        cpu.cp15.sctlr.set_a(false);
        cpu.regs[..15].fill(BASE);
        cpu.regs[2] = 0x24;
        cpu.regs[15] = PC;
        cpu.xscale.cpar = 3;
        cpu.xscale.wr.fill(0x0123_4567_89ab_cdef);
        let insn = Decoder::new_arm().decode(&word.to_le_bytes()).unwrap();
        let before = (cpu.regs, cpu.cpsr.to_u32(), cpu.xscale);
        let transfer = Transfer::of(&mut cpu, &insn, false);
        let after = (cpu.regs, cpu.cpsr.to_u32(), cpu.xscale);
        assert_eq!(after, before, "{word:#010x}");
        transfer
    }

    #[test]
    fn transfers_of_unpredictable_encodings_are_found() {
        let load = |address, size| Some(Transfer::new(address, size, DataUse::LOAD));
        let store = |address, size| Some(Transfer::new(address, size, DataUse::STORE));
        let cases = [
            (0xe792_000f, load(PC + 8 + 0x24, 4)),  // ldr r0, [r2, pc]
            (0xe5f1_f003, load(BASE + 3, 1)),       // ldrb pc, [r1, #3]!
            (0xe1c1_f0d8, load(BASE + 8, 8)),       // ldrd pc, r0, [r1, #8]
            (0xe1c1_f0f8, store(BASE + 8, 8)),      // strd pc, r0, [r1, #8]
            (0xe781_300f, store(BASE + PC + 8, 4)), // str r3, [r1, pc]
            (0xe89f_000e, load(PC + 8, 12)),        // ldm pc, {r1-r3}
            (0xe921_0000, None),                    // stmdb r1!, {}
            (0xe101_009f, store(BASE, 4)),          // swp r0, pc, [r1]
            (0xe1d1_ff9f, load(BASE, 1)),           // ldrexb pc, [r1]
            (0xe181_ff90, store(BASE, 4)),          // strex pc, r0, [r1]
            (0xe8f1_0003, load(BASE, 8)),           // ldm r1!, {r0, r1}^
            (0xe921_0003, store(BASE - 8, 8)),      // stmdb r1!, {r0, r1}
            (0xe080_0001, None),                    // add r0, r0, r1
            (0xee11_0f10, None),                    // mrc p15, 0, r0, c1, c0, 0
        ];
        for (word, expected) in cases {
            assert_eq!(transfer_of(Aarch32Isa::V7A, word), expected, "{word:#010x}");
        }
        let of_wireless_mmx = [
            (0xedd0_1101, load(BASE + 4, 8)),  // wldrd wr1, [r0, #4]
            (0xed60_1101, store(BASE - 4, 8)), // wstrd wr1, [r0, #-4]!
            (0xed90_1001, load(BASE + 1, 1)),  // wldrb wr1, [r0, #1]
            (0xfd80_8101, store(BASE + 4, 4)), // wstrw wcgr0, [r0, #4]
            (0xfd80_3101, store(BASE + 4, 4)), // wstrw wcasf, [r0, #4]
            (0xfd90_2101, load(BASE + 4, 4)),  // wldrw wcssf, [r0, #4]
            (0xfd90_0101, None),               // wldrw wcid, which is read-only
            (0xed90_1200, None),               // ldc p2, c1, [r0]
        ];
        for (word, expected) in of_wireless_mmx {
            let transfer = transfer_of(Aarch32Isa::Iwmmxt, word);
            assert_eq!(transfer, expected, "{word:#010x}");
        }
    }

    /// VLD1.16 and VST1.16 can reach the next page with aligned elements. Other
    /// CPUs must not see a half of one.
    #[test]
    fn aligned_elements_are_accessed_at_once() {
        const ROUNDS: usize = 200_000;

        #[repr(align(4096))]
        struct Page([AtomicU32; 1024]);

        impl Page {
            fn memory(&self) -> HostPages {
                HostPages {
                    pages: [(BASE, self.0.as_ptr().cast_mut().cast()); 2],
                    is_big_endian: false,
                    unaligned_fixup: false,
                }
            }
        }

        let page = Page(std::array::from_fn(|_| AtomicU32::new(0)));
        let is_done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut memory = page.memory();
                let mut value = 0;
                while !is_done.load(Ordering::Relaxed) {
                    value = !value;
                    memory.write_word(BASE, value).unwrap();
                    memory.write_halfword(BASE + 6, value as u16).unwrap();
                }
            });
            let memory = page.memory();
            let torn = (0..ROUNDS).find_map(|_| {
                let word = memory.read_word(BASE).unwrap();
                let halfword = memory.read_halfword(BASE + 6).unwrap();
                let is_whole = matches!(word, 0 | u32::MAX) && matches!(halfword, 0 | u16::MAX);
                (!is_whole).then_some((word, halfword))
            });
            is_done.store(true, Ordering::Relaxed);
            assert_eq!(torn, None);
        });
    }

    #[test]
    fn an_address_that_the_core_aligns_is_in_one_page() {
        let word = 0xe591_0ffe; // ldr r0, [r1, #4094]
        let last = Transfer::new(BASE + 0xffc, 4, DataUse::LOAD);
        assert_eq!(transfer_of(Aarch32Isa::V5TE, word), Some(last));
        assert_eq!(last.pages(), [BASE; 2]);
        let crossing = transfer_of(Aarch32Isa::V7A, word).unwrap();
        assert_eq!(crossing.pages(), [BASE, BASE + 0x1000]);
    }
}
