//! Exception frames and vectors in RAM that native code can access.
//!
//! An exception entry stores eight words and loads a vector, and the return
//! loads the words again. The memory object finds the region, the monitors and
//! the observers of the memory for each access, which takes longer than
//! everything else that the entry does. The host addresses that native code
//! has for its own accesses serve here as well, under the same rules.

use std::sync::atomic::{AtomicU32, Ordering};

use super::Jit;
use super::code_map::CodeMap;
use crate::cortex_m::cpu::CortexMCpu;
use rax_model_arm::common::memory::ArmMemory;

/// The page of `words` words at `address`, if they are aligned and end inside
/// the page.
fn page_of_words(address: u32, words: usize) -> Option<u32> {
    let offset = address & 0xFFF;
    (offset % 4 == 0 && offset as usize + 4 * words <= 0x1000).then_some(address - offset)
}

/// The `N` words at `host`.
///
/// # Safety
///
/// `host` must be the address of as many words of RAM, which stay mapped as
/// long as the result is used, and which other threads only access atomically.
unsafe fn words_at<'a, const N: usize>(host: *mut u8) -> Option<&'a [AtomicU32; N]> {
    let words = host.cast::<[AtomicU32; N]>();
    // SAFETY: The caller guarantees the memory and how others use it. An
    // atomic word has the size of a word, and every value is valid.
    words.is_aligned().then(|| unsafe { &*words })
}

impl Jit {
    /// The host address of `words` words at `address` for loads.
    fn words_to_load(
        &mut self,
        memory: &dyn ArmMemory,
        address: u32,
        words: usize,
    ) -> Option<*mut u8> {
        let page = page_of_words(address, words)?;
        if self.tlb.read.host(address).is_none() {
            let host = memory.jit_ram_page_host_ptr(page.into(), false)?;
            self.tlb.read.insert(page, host);
        }
        self.tlb.read.host(address)
    }

    /// The host address of `words` words at `address` for stores that nobody
    /// has to see. The processor has announced that it stores directly.
    fn words_to_store(
        &mut self,
        memory: &dyn ArmMemory,
        code: &CodeMap,
        address: u32,
        words: usize,
    ) -> Option<*mut u8> {
        let page = page_of_words(address, words)?;
        if self.tlb.write.host(address).is_none() {
            if code.is_code_page(page) {
                return None;
            }
            let host = memory.jit_ram_page_host_ptr(page.into(), true)?;
            self.tlb.write.insert(page, host);
        }
        self.tlb.write.host(address)
    }
}

impl CortexMCpu {
    /// Loads the words at `address`, or returns `None` if the memory object has
    /// to do it.
    pub(in crate::cortex_m) fn load_words<const N: usize>(
        &mut self,
        address: u32,
    ) -> Option<[u32; N]> {
        let jit = self.jit.as_deref_mut().filter(|jit| !jit.verify)?;
        let host = jit.words_to_load(self.memory.as_ref(), address, N)?;
        // SAFETY: The table for loads has the addresses of whole pages of RAM.
        // They stay mapped while the CPU has the memory object, and every
        // processor and device accesses them atomically.
        let words = unsafe { words_at::<N>(host) }?;
        Some(
            words
                .each_ref()
                .map(|word| u32::from_le(word.load(Ordering::Relaxed))),
        )
    }

    /// Loads ascending words from `address` for the registers in `list`, or
    /// returns `None` if the memory object has to do it.
    pub(super) fn load_list(&mut self, address: u32, list: u16) -> Option<[u32; 16]> {
        let jit = self.jit.as_deref_mut().filter(|jit| !jit.verify)?;
        let words = list.count_ones() as usize;
        let mut host = jit
            .words_to_load(self.memory.as_ref(), address, words)?
            .cast::<AtomicU32>();
        if !host.is_aligned() {
            return None;
        }
        let mut values = [0; 16];
        for (register, value) in values.iter_mut().enumerate() {
            if list & 1 << register != 0 {
                // SAFETY: The table for loads has the addresses of whole pages
                // of RAM, which hold all words of the list. They stay mapped
                // while the CPU has the memory object, and every processor and
                // device accesses them atomically.
                *value = u32::from_le(unsafe { &*host }.load(Ordering::Relaxed));
                host = host.wrapping_add(1);
            }
        }
        Some(values)
    }

    /// Stores `words` at `address`. Returns `false` if the memory object has to
    /// do it.
    pub(in crate::cortex_m) fn store_words<const N: usize>(
        &mut self,
        address: u32,
        words: &[u32; N],
    ) -> bool {
        if self.code.log.is_some() {
            return false;
        }
        let Some(jit) = self.jit.as_deref_mut() else {
            return false;
        };
        if jit.verify || !jit.direct_writes {
            return false;
        }
        // Another processor that takes the address back waits for the end of
        // the announcement, so the address is good until then.
        let is_announced = jit.sharing.is_some();
        if let Some(sharing) = &jit.sharing
            && self.memory.begin_direct_stores(&sharing.kick)
        {
            jit.tlb.write.clear();
        }
        let host = jit.words_to_store(self.memory.as_ref(), &self.code, address, N);
        // SAFETY: The table for stores has the addresses of whole pages of RAM.
        // They stay mapped while the CPU has the memory object, and every
        // processor and device accesses them atomically.
        let targets = host.and_then(|host| unsafe { words_at::<N>(host) });
        if let Some(targets) = targets {
            for (target, word) in targets.iter().zip(words) {
                target.store(word.to_le(), Ordering::Relaxed);
            }
        }
        let is_stored = targets.is_some();
        if is_announced {
            self.memory.end_direct_stores();
        }
        is_stored
    }
}
