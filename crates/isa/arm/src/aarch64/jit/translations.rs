//! Native code that several CPUs and address spaces use.
//!
//! The CPUs of a cluster and the threads of a process execute much of the same
//! guest code, and so do the address spaces of one CPU. Whatever is compiled for
//! one of them is a candidate for the others. A CPU takes it if it finds the same
//! instructions in the same physical pages, and from then on discards it for the
//! same reasons as code that it has compiled itself.
//!
//! The code reaches the state of a CPU only through the register file that it is
//! called with. All other properties of the CPU that it depends on are part of
//! its [`TranslationKey`].

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use super::compile::RegionCode;
use super::state::PolicyBits;
use super::*;
use rax_smir::hash::{FastHashMap, FastHashSet};

/// Most guest and native code that [`Translations`] keeps.
const TRANSLATION_BYTES: usize = 32 * 1024 * 1024;
/// Most accesses in `Entries::scattered`. Reaching the limit forgets them all.
const SCATTERED_LIMIT: usize = 4096;

/// Properties of a CPU that software does not change, but that may differ
/// between two CPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CpuProfile {
    /// [`ArmFeatures::bits`].
    features: u64,
    /// `ID_AA64MMFR1_EL1` and `ID_AA64MMFR2_EL1`.
    memory_features: [u64; 2],
    dczid_el0: u64,
    has_fp_traps: bool,
    has_peers: bool,
}

/// What native code was compiled for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct TranslationKey {
    entry_pc: u64,
    policy: PolicyBits,
    profile: CpuProfile,
}

#[derive(Default)]
struct Entries {
    code: FastHashMap<TranslationKey, Arc<RegionCode>>,
    /// Sum of `RegionCode::bytes` over `code`.
    bytes: usize,
    /// PCs of the accesses that change their page most of the time, see
    /// [`super::scattered`]. Other instructions at the same address, for example
    /// of another process, only run slower if they are taken for these.
    scattered: FastHashSet<u64>,
}

/// Native code by its key. No lock of another object is taken with the one of
/// the entries, and nothing is executed or compiled under it.
#[derive(Default)]
pub(crate) struct Translations(Mutex<Entries>);

impl Translations {
    fn entries(&self) -> MutexGuard<'_, Entries> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The code for `key`, unless more is known about its accesses by now.
    fn find(&self, key: &TranslationKey) -> Option<Arc<RegionCode>> {
        let entries = self.entries();
        let code = entries.code.get(key)?;
        let mut scattered = entries.scattered.iter();
        let is_outdated = scattered.any(|&pc| code.compares_page_of(pc));
        (!is_outdated).then(|| Arc::clone(code))
    }

    /// Remember that `accesses` change their page most of the time.
    pub(super) fn add_scattered(&self, accesses: &FastHashSet<u64>) {
        let scattered = &mut self.entries().scattered;
        if scattered.len() + accesses.len() > SCATTERED_LIMIT {
            scattered.clear();
        }
        scattered.extend(accesses);
    }

    /// The accesses between these addresses that change their page most of the
    /// time.
    pub(super) fn scattered_in(&self, ranges: &[(u64, u64)]) -> FastHashSet<u64> {
        let scattered = &self.entries().scattered;
        let is_inside = |pc: u64| ranges.iter().any(|&(start, end)| start <= pc && pc < end);
        let accesses = scattered.iter().copied();
        accesses.filter(|&pc| is_inside(pc)).collect()
    }

    fn keep(&self, key: TranslationKey, code: &Arc<RegionCode>) {
        if code.bytes > TRANSLATION_BYTES {
            return;
        }
        let mut entries = self.entries();
        let full = entries.bytes + code.bytes > TRANSLATION_BYTES;
        let discarded = full.then(|| std::mem::take(&mut *entries));
        let replaced = entries.code.insert(key, Arc::clone(code));
        entries.bytes += code.bytes;
        entries.bytes -= replaced.as_ref().map_or(0, |old| old.bytes);
        // The executable memory is released without the lock.
        drop(entries);
        drop((discarded, replaced));
    }

    /// Remove `code`, whose instructions have changed.
    fn forget(&self, key: &TranslationKey, code: &Arc<RegionCode>) {
        let mut entries = self.entries();
        if entries
            .code
            .get(key)
            .is_some_and(|kept| Arc::ptr_eq(kept, code))
        {
            entries.code.remove(key);
            entries.bytes -= code.bytes;
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries().code.len()
    }
}

/// Make this host CPU fetch what another thread may have written to executable
/// memory. That thread has made it visible to instruction fetches before it
/// published the code, but this host CPU may have fetched instructions ahead.
fn synchronize_instruction_fetches() {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `ISB` only discards instructions that were fetched ahead.
    unsafe {
        core::arch::asm!("isb", options(nomem, nostack, preserves_flags));
    }
    // Intel SDM volume 3A, 10.1.3: the processor that executes cross-modified
    // code has to execute a serializing instruction first.
    #[cfg(target_arch = "x86_64")]
    core::hint::black_box(core::arch::x86_64::__cpuid(0));
}

impl AArch64Cpu {
    fn jit_translation_key(&self, entry_pc: u64, mode: JitModeTag) -> TranslationKey {
        let ids = &self.sysregs;
        TranslationKey {
            entry_pc,
            policy: mode.policy_bits(),
            profile: CpuProfile {
                features: self.config.features.bits(),
                memory_features: [ids.id_aa64mmfr1_el1, ids.id_aa64mmfr2_el1],
                dczid_el0: ids.dczid_el0,
                has_fp_traps: self.fp_trapping_profile(),
                has_peers: self.jit_has_peers(),
            },
        }
    }

    /// Code that was compiled for `entry_pc` in another address space or by
    /// another CPU, if its instructions are mapped here as well. Equal ones in
    /// other frames need a region of their own, which their own frames
    /// invalidate.
    pub(super) fn jit_find_translation(
        &self,
        entry_pc: u64,
        mode: JitModeTag,
    ) -> Option<Arc<RegionCode>> {
        let key = self.jit_translation_key(entry_pc, mode);
        let code = self.jit.translations.find(&key)?;
        let in_bounds = self
            .pc_bounds
            .is_none_or(|(low, high)| code.source.is_within(low, high));
        if !in_bounds || !self.jit_source_is_current(&code.source, true) {
            return None;
        }
        synchronize_instruction_fetches();
        Some(code)
    }

    /// Offer `code` to other address spaces and CPUs.
    pub(super) fn jit_keep_translation(&self, mode: JitModeTag, code: &Arc<RegionCode>) {
        let key = self.jit_translation_key(code.entry_pc, mode);
        self.jit.translations.keep(key, code);
    }

    /// Stop offering `code`, whose instructions have changed.
    pub(super) fn jit_forget_translation(&self, mode: JitModeTag, code: &Arc<RegionCode>) {
        let key = self.jit_translation_key(code.entry_pc, mode);
        self.jit.translations.forget(&key, code);
    }

    /// Leave the native code to the CPUs it was shared with. The CPUs of a
    /// cluster go on sharing what they compile.
    ///
    /// A fork child calls this, where another thread of its parent may have held
    /// the lock of the entries. It does not use them.
    pub(in crate::aarch64) fn jit_reset_translations(&mut self) {
        self.jit.translations = match &self.cluster_coherency {
            Some(coherency) if coherency.is_smp() => coherency.caches.translations(),
            _ => Default::default(),
        };
    }
}
