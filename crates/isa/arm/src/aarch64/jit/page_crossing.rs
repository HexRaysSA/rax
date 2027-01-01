//! Accesses of native code that cross a page.
//!
//! An entry of the fast TLB covers one page. Native code looks for the entries of
//! both pages itself where `rax_smir` has a form for the access: on x86-64 hosts for
//! all accesses of 16 and 32 bytes, and on AArch64 hosts for whole Q registers and most
//! other pairs. Every other access to two pages calls back even if both have an entry.
//! The callbacks then use the two entries under the conditions under which native code
//! uses one.

use super::*;
use rax_memory::atomic_ram::{atomic_load_le_ptr, atomic_store_le_ptr};
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use std::sync::atomic::Ordering;

const PAGE_BYTES: u64 = 4096;
/// Most bytes of an access: LD4 and ST4 of Q registers.
const MOST_BYTES: usize = 64;
const WORD: usize = 8;

#[cfg(test)]
thread_local! {
    /// Accesses to two pages that both had an entry. Native code that looks at both
    /// entries itself makes none.
    pub(super) static ACCESSES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A part of an access within one page.
struct Part {
    host: u64,
    bytes: usize,
}

/// LD1 to LD4 and ST1 to ST4 of whole registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Structures {
    /// Bytes of an element.
    element: usize,
    /// Elements of a structure, each in its own register.
    members: usize,
    registers: usize,
    /// Bytes of a register, 8 or 16.
    size: usize,
}

impl Structures {
    fn of(word: u32) -> Option<Self> {
        if word & 0xbf20_0000 != 0x0c00_0000 {
            return None;
        }
        let (members, registers) = match word >> 12 & 0xf {
            0b0000 => (4, 4),
            0b0010 => (1, 4),
            0b0100 => (3, 3),
            0b0110 => (1, 3),
            0b0111 => (1, 1),
            0b1000 => (2, 2),
            0b1010 => (1, 2),
            _ => return None,
        };
        Some(Self {
            element: 1 << (word >> 10 & 3),
            members,
            registers,
            size: if word >> 30 & 1 != 0 { 16 } else { 8 },
        })
    }

    fn bytes(self) -> usize {
        self.registers * self.size
    }

    /// Copy the elements in `memory` to `values`, or the other way.
    fn copy(self, memory: &mut [u8], values: &mut [[u8; 16]; 4], loads: bool) {
        match self.element {
            1 => self.copy_elements::<1>(memory, values, loads),
            2 => self.copy_elements::<2>(memory, values, loads),
            4 => self.copy_elements::<4>(memory, values, loads),
            _ => self.copy_elements::<8>(memory, values, loads),
        }
    }

    fn copy_elements<const ELEMENT: usize>(
        self,
        memory: &mut [u8],
        values: &mut [[u8; 16]; 4],
        loads: bool,
    ) {
        let mut elements = memory.chunks_exact_mut(ELEMENT);
        for group in values[..self.registers].chunks_exact_mut(self.members) {
            for start in (0..self.size).step_by(ELEMENT) {
                for (value, element) in group.iter_mut().zip(&mut elements) {
                    let lane = &mut value[start..start + ELEMENT];
                    if loads {
                        lane.copy_from_slice(element);
                    } else {
                        element.copy_from_slice(lane);
                    }
                }
            }
        }
    }
}

impl AArch64Cpu {
    /// The parts of the `length` bytes at `va`, if they are in two pages that
    /// native code may access directly.
    #[inline]
    fn native_parts(&self, va: u64, length: usize, write: bool) -> Option<[Part; 2]> {
        let first = (PAGE_BYTES - va % PAGE_BYTES) as usize;
        let armed = self.jit.multi_block_active && self.jit.fast_tlb.armed;
        if first >= length || length > MOST_BYTES || !armed {
            return None;
        }
        let second_page = va.checked_add(first as u64)?;
        let part = |va, bytes| {
            let host = self
                .jit
                .fast_tlb
                .native_address(self.current_el, va, write)?;
            Some(Part { host, bytes })
        };
        let parts = [part(va, first)?, part(second_page, length - first)?];
        #[cfg(test)]
        ACCESSES.set(ACCESSES.get() + 1);
        Some(parts)
    }

    /// Load the bytes at `va` if they cross a page and the fast TLB has both
    /// pages. Returns whether it did.
    #[inline]
    pub(super) fn jit_load_across_pages(&self, va: u64, bytes: &mut [u8]) -> bool {
        let Some([first, second]) = self.native_parts(va, bytes.len(), false) else {
            return false;
        };
        // Whole words up to the end of the first page, and from the start of
        // the second one. No element that is aligned is in two of them.
        let skipped = first.host as usize % WORD;
        let mut words = [0; MOST_BYTES + 2 * WORD];
        let mut chunks = words.chunks_exact_mut(WORD);
        for (start, length) in [
            (first.host - skipped as u64, skipped + first.bytes),
            (second.host, second.bytes),
        ] {
            for offset in (0..length).step_by(WORD) {
                // SAFETY: a valid entry covers a live, page-aligned 4 KiB range
                // of guest RAM. The words are aligned and have a byte of the
                // access in that range, so they are inside it. Other threads
                // write guest RAM only as bytes or atomically.
                let word = unsafe {
                    let source = (start + offset as u64) as *const u8;
                    atomic_load_le_ptr(source, WORD, Ordering::Relaxed)
                };
                if let Some(chunk) = chunks.next() {
                    chunk.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        bytes.copy_from_slice(&words[skipped..skipped + bytes.len()]);
        true
    }

    /// Store `bytes` at `va` if they cross a page and the fast TLB has both
    /// pages. Returns whether it did.
    #[inline]
    pub(super) fn jit_store_across_pages(&self, va: u64, bytes: &[u8]) -> bool {
        let Some([first, second]) = self.native_parts(va, bytes.len(), true) else {
            return false;
        };
        let (head, tail) = bytes.split_at(first.bytes);
        for (part, bytes) in [(first, head), (second, tail)] {
            let mut done = 0;
            while done < part.bytes {
                // The largest aligned block, which contains each aligned element
                // that starts here.
                let host = part.host + done as u64;
                let alignment = 1 << host.trailing_zeros().min(WORD.ilog2());
                let left = 1 << (part.bytes - done).ilog2();
                let count: usize = alignment.min(left);
                let mut word = [0; WORD];
                word[..count].copy_from_slice(&bytes[done..done + count]);
                // SAFETY: as for the loads. The block is a part of the access,
                // and the entry permits writes to a page without compiled code.
                unsafe {
                    let value = u64::from_le_bytes(word);
                    atomic_store_le_ptr(host as *mut u8, count, value, Ordering::Relaxed);
                }
                done += count;
            }
        }
        true
    }

    /// The instruction at `pc`, if the fast TLB has its page. Compiled code
    /// leaves when its instructions change, so this is the one it runs.
    fn native_instruction(&self, pc: u64) -> Option<u32> {
        let tlb = &self.jit.fast_tlb;
        let host = tlb.native_address(self.current_el, pc, false)?;
        // SAFETY: a valid entry covers a live, page-aligned 4 KiB range of guest
        // RAM, and the PC is aligned.
        let word = unsafe { atomic_load_le_ptr(host as *const u8, 4, Ordering::Relaxed) };
        Some(word as u32)
    }

    /// Complete the instruction at `pc` in `registers`, if it transfers the
    /// `length` bytes at `va` between two pages in the fast TLB and whole vector
    /// registers. Returns whether it did.
    pub(super) fn jit_move_structures_across_pages(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        pc: u64,
        va: u64,
        length: u64,
    ) -> bool {
        if va % PAGE_BYTES + length <= PAGE_BYTES || !self.jit.native_fp {
            return false;
        }
        let Some(word) = self.native_instruction(pc) else {
            // For the next one.
            self.jit_cache_page(pc, false, false);
            return false;
        };
        let field = |low: u32| (word >> low & 31) as usize;
        let (first, base, index) = (field(0), field(5), field(16));
        let writes_back = word & 1 << 23 != 0;
        let loads = word & 1 << 22 != 0;
        let structures = Structures::of(word).filter(|it| it.bytes() as u64 == length);
        // The interpreter finds out whether native code may use the new SP.
        let Some(structures) = structures.filter(|_| base != 31 || !writes_back) else {
            return false;
        };

        let mut memory = [0; MOST_BYTES];
        let memory = &mut memory[..structures.bytes()];
        let mut values = [[0; 16]; 4];
        let numbers = (first..).map(|number| number % 32);
        if loads {
            if !self.jit_load_across_pages(va, memory) {
                return false;
            }
            structures.copy(memory, &mut values, true);
            for (number, value) in numbers.zip(&values[..structures.registers]) {
                let value = u128::from_le_bytes(*value);
                registers.v[2 * number] = value as u64;
                registers.v[2 * number + 1] = (value >> 64) as u64;
            }
        } else {
            for (number, value) in numbers.zip(&mut values[..structures.registers]) {
                let [low, high] = [registers.v[2 * number], registers.v[2 * number + 1]];
                *value = (u128::from(high) << 64 | u128::from(low)).to_le_bytes();
            }
            structures.copy(memory, &mut values, false);
            if !self.jit_store_across_pages(va, memory) {
                return false;
            }
        }
        if writes_back {
            let amount = registers.x.get(index).copied().unwrap_or(length);
            registers.x[base] = registers.x[base].wrapping_add(amount);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::cpu::AArch64Config;
    use rax_model_arm::common::cpu::ArmCpu;
    use rax_model_arm::common::memory::FlatMemory;

    #[test]
    fn an_access_across_pages_uses_two_entries() {
        let memory = Box::new(FlatMemory::new(0, 0x4000));
        let mut cpu = AArch64Cpu::new(AArch64Config::default(), memory);
        cpu.set_jit_mem(true);
        let pattern: Vec<u8> = (0..0x3000u32).map(|i| (i * 7 + 1) as u8).collect();
        cpu.write_memory(0, &pattern).unwrap();

        let mut loaded = [0; 8];
        assert!(!cpu.jit_load_across_pages(0xffc, &mut loaded), "disabled");
        cpu.jit.multi_block_active = true;
        assert!(!cpu.jit_load_across_pages(0xffc, &mut loaded), "disabled");
        cpu.jit.fast_tlb.armed = true;
        assert!(!cpu.jit_load_across_pages(0xffc, &mut loaded), "no entry");
        cpu.populate_jit_fast_tlb(0, false);
        assert!(!cpu.jit_load_across_pages(0xffc, &mut loaded), "one entry");
        cpu.populate_jit_fast_tlb(0x1000, false);
        assert!(!cpu.jit_store_across_pages(0xffc, &loaded), "read only");
        cpu.populate_jit_fast_tlb(0, true);
        cpu.populate_jit_fast_tlb(0x1000, true);
        assert!(!cpu.jit_load_across_pages(0xff8, &mut loaded), "one page");

        for length in [2, 4, 8, 16, 32] {
            for va in 0x1000 - length + 1..0x1000 {
                let mut bytes = vec![0; length];
                assert!(cpu.jit_load_across_pages(va as u64, &mut bytes));
                assert_eq!(bytes, pattern[va..va + length], "{va:#x}+{length}");

                let stored: Vec<u8> = (0..length).map(|i| 0x80 ^ (i + va) as u8).collect();
                assert!(cpu.jit_store_across_pages(va as u64, &stored));
                let mut expected = pattern.clone();
                expected[va..va + length].copy_from_slice(&stored);
                let memory = cpu.read_memory(0, pattern.len()).unwrap();
                assert!(memory == expected, "{va:#x}+{length}");
                cpu.write_memory(0, &pattern).unwrap();
            }
        }
    }
}
