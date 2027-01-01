//! Compiled regions that outlive the region table.
//!
//! An entry of the region table belongs to one address space and goes when the
//! guest invalidates translations. The regions themselves stay here with the
//! bytes that they were compiled from. A region runs again at the same address
//! as soon as the same code is there. If its physical pages are the same and no
//! CPU has written to them, it returns at its first use.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, PoisonError, RwLock, RwLockWriteGuard};

use super::JitRegion;
use super::compile::JIT_LIFT_WINDOW;
use super::state::JitHashMap;
use crate::cpu::X86_64Vcpu;
use crate::memory::{AccessType, Mmu};
use rax_state::snapshot::SystemRegisters;

/// Bits of a region's mode tag that select its native code. The other bits are
/// the address space.
pub(super) const CODE_POLICY: u64 = 0xFFF0_0000_0000_0FFF;

/// Regions of one entry address, which different programs can have in common.
const MAX_VERSIONS: usize = 4;

/// Bytes of guest and host code after which the table starts again.
const CAPACITY: usize = 64 * 1024 * 1024;

/// Compilations of code that other CPUs are changing before the entry counts as
/// unsuitable.
const COMPILE_ATTEMPTS: usize = 3;

/// Physical page that holds a source page of a region.
#[derive(Clone, Copy)]
pub(in super::super) struct SourceFrame {
    address: u64,
    /// Number of stores to the page when the region was last compared with the
    /// code. `None` if nobody counts them.
    writes: Option<u64>,
}

/// The physical pages of a region. Only its CPU uses them, so that the lock is
/// always free. A mutex needs a call to the C library on macOS.
pub(in super::super) type SourceFrames = RwLock<Vec<SourceFrame>>;

/// Linear and physical addresses of the two pages that can hold the code of a
/// region.
#[cfg(target_arch = "aarch64")]
pub(super) type SourcePlaces = [(u64, u64); 2];

struct Translation {
    source: Box<[u8]>,
    region: Arc<JitRegion>,
}

impl Translation {
    fn size(&self) -> usize {
        self.source.len() + self.region.exec.mapping_bounds().1
    }
}

/// Entry address, code policy and permission for native calls.
type Key = (u64, u64, bool);

/// Compiled regions by entry address, the most recent ones first.
#[derive(Default)]
pub(in super::super) struct Translations {
    versions: JitHashMap<Key, Vec<Translation>>,
    size: usize,
}

impl Translations {
    fn get(&self, key: &Key) -> &[Translation] {
        self.versions.get(key).map_or(&[], Vec::as_slice)
    }

    fn insert(&mut self, key: Key, source: Vec<u8>, region: &Arc<JitRegion>) {
        let translation = Translation {
            source: source.into_boxed_slice(),
            region: Arc::clone(region),
        };
        let size = translation.size();
        if size > CAPACITY {
            return;
        }
        if self.size + size > CAPACITY {
            *self = Self::default();
        }
        let versions = self.versions.entry(key).or_default();
        versions.insert(0, translation);
        self.size += size;
        if let Some(oldest) = versions.get(MAX_VERSIONS) {
            self.size -= oldest.size();
            versions.truncate(MAX_VERSIONS);
        }
    }

    /// Drop the regions for which `is_stale` holds.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn forget(&mut self, is_stale: impl Fn(&JitRegion) -> bool) {
        let size = &mut self.size;
        self.versions.retain(|_, versions| {
            versions.retain(|translation| {
                let keeps = !is_stale(&translation.region);
                if !keeps {
                    *size -= translation.size();
                }
                keeps
            });
            !versions.is_empty()
        });
    }
}

impl JitRegion {
    fn lock_source_frames(&self) -> RwLockWriteGuard<'_, Vec<SourceFrame>> {
        self.source_frames
            .write()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Linear and physical address of each source page. `None` if the physical
    /// pages are not known.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn source_page_addresses(&self) -> Option<Vec<(u64, u64)>> {
        let frames = self.lock_source_frames();
        let addresses = frames.iter().map(|frame| frame.address);
        (frames.len() == self.source_pages.len())
            .then(|| self.source_pages.iter().copied().zip(addresses).collect())
    }

    /// Places of the code. A single one is there twice. `None` if the physical
    /// pages are not known.
    #[cfg(target_arch = "aarch64")]
    pub(super) fn source_places(&self) -> Option<SourcePlaces> {
        let frames = self
            .source_frames
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        let place =
            |index: usize| Some((*self.source_pages.get(index)?, frames.get(index)?.address));
        match self.source_pages.len() {
            1 => Some([place(0)?; 2]),
            2 => Some([place(0)?, place(1)?]),
            _ => None,
        }
    }

    /// Claim that the code, which is in one page, is at the physical page
    /// `address`.
    #[cfg(all(test, target_arch = "aarch64"))]
    pub(super) fn move_source_for_test(&self, address: u64) {
        self.lock_source_frames()[0].address = address;
    }

    /// Require a new check of the source pages, and a new registration of them
    /// as code.
    fn require_check(&self) {
        self.exec_valid_gen.store(0, Relaxed);
        self.marked_code_epoch.store(0, Relaxed);
    }

    /// Whether the physical pages in `frames` hold the code of the region.
    fn source_is_in(&self, frames: &[SourceFrame], mmu: &Mmu) -> bool {
        let holds = |page: usize, offset: u64, code: &[u8]| {
            mmu.holds_code(frames[page].address + offset, code)
        };
        self.source.is_confirmed(mmu.source_comparison(), holds)
    }

    /// Whether the physical pages of the last check still hold the code.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn source_is_unchanged(&self, mmu: &Mmu) -> bool {
        let frames = self.lock_source_frames();
        frames.len() == self.source_pages.len() && self.source_is_in(&frames, mmu)
    }

    /// Whether the source pages are the physical pages that the region was
    /// compared with, without a store of a CPU since then and without a store
    /// that nobody has counted.
    fn source_is_unwritten(&self, mmu: &mut Mmu, sregs: &SystemRegisters) -> bool {
        let frames = self.lock_source_frames();
        frames.len() == self.source_pages.len()
            && self
                .source_pages
                .iter()
                .zip(&*frames)
                .all(|(&page, frame)| {
                    frame.writes.is_some()
                        && mmu
                            .translate(page, AccessType::Execute, sregs)
                            .is_ok_and(|address| address == frame.address)
                        && mmu.code_write_epoch(frame.address) == frame.writes
                })
            && self.source_is_in(&frames, mmu)
    }
}

impl X86_64Vcpu {
    /// Value of [`JitRegion::source_frames`] for code that has just been read
    /// from `source_pages`.
    pub(in super::super) fn jit_source_frames(&mut self, source_pages: &[u64]) -> SourceFrames {
        let frames = source_pages.iter().map(|&page| {
            let address = self.mmu.translate(page, AccessType::Execute, &self.sregs);
            Some(SourceFrame {
                address: address.ok()?,
                writes: None,
            })
        });
        SourceFrames::new(frames.collect::<Option<_>>().unwrap_or_default())
    }

    /// Translate the source pages of `region`, and compare their physical
    /// addresses and the code there with those of the region. A reload of CR3
    /// can map other pages there without an instruction that names the address,
    /// and nobody counts stores of the host. The next instruction boundary then
    /// drops the region.
    pub(super) fn jit_check_source_frames(&mut self, region: &JitRegion) -> bool {
        let mut frames = region.lock_source_frames();
        let known = frames.len() == region.source_pages.len();
        if !known {
            frames.clear();
            region.source.move_to_other_pages();
        }
        let mut is_current = true;
        for (index, &page) in region.source_pages.iter().enumerate() {
            let translation = self.mmu.translate(page, AccessType::Execute, &self.sregs);
            let Ok(address) = translation else {
                return false;
            };
            if known {
                is_current &= frames[index].address == address;
            } else {
                frames.push(SourceFrame {
                    address,
                    writes: None,
                });
            }
        }
        is_current = is_current && region.source_is_in(&frames, &self.mmu);
        if !is_current {
            for &page in &region.source_pages {
                self.mmu.journal_code_page(page);
            }
        }
        is_current
    }

    /// Register the source pages of `region` as code and count the stores to
    /// them from now on. Returns whether the code at `linear` is still `source`,
    /// from which the region was compiled: another CPU can store to a page
    /// before it learns that the page has code.
    fn jit_observe_source(&mut self, region: &JitRegion, linear: u64, source: &[u8]) -> bool {
        region.require_check();
        let code_pages = self.mmu.code_page_epoch();
        let mut frames = Vec::with_capacity(region.source_pages.len());
        for &page in &region.source_pages {
            self.mmu.mark_code_page_in_directory(page, &self.sregs);
            let translation = self.mmu.translate(page, AccessType::Execute, &self.sregs);
            let Ok(address) = translation else {
                return false;
            };
            frames.push(SourceFrame {
                address,
                writes: self.mmu.code_write_epoch(address),
            });
        }
        let current = self.jit_read_plain_lift_window(linear, source.len());
        if current.as_deref() != Some(source) {
            return false;
        }
        *region.lock_source_frames() = frames;
        region.marked_code_epoch.store(code_pages, Relaxed);
        true
    }

    /// Linear address of code whose regions can return, if the lift window is
    /// plain RAM.
    fn jit_translation_source(&mut self, pc: u64) -> Option<(u64, Vec<u8>)> {
        let linear = if self.sregs.cs.l {
            pc
        } else {
            self.jit_flat_code_window(pc)?
        };
        let bytes = self.jit_read_plain_lift_window(linear, JIT_LIFT_WINDOW)?;
        Some((linear, bytes))
    }

    /// Linear address of the lift window at `pc` outside 64-bit mode, if no
    /// segment base or limit of the address space changes it.
    fn jit_flat_code_window(&self, pc: u64) -> Option<u64> {
        // An x86-64 host keeps translations of 64-bit code only.
        let flat = cfg!(target_arch = "aarch64")
            && self.jit_execution_mode() == rax_smir::lift::x86_64::X86LiftMode::Mode32
            && self.sregs.cs.base == 0;
        (flat && pc <= (1 << 32) - JIT_LIFT_WINDOW as u64).then_some(pc)
    }

    /// Translation for the key of the region table whose physical pages have
    /// not changed since it was compiled or last compared. Its code is compared
    /// again if the owner of the CPU can have stored to it.
    pub(super) fn jit_unwritten_translation(
        &mut self,
        (pc, tag): (u64, u64),
        allow_call: bool,
    ) -> Option<Arc<JitRegion>> {
        let key = (pc, tag & CODE_POLICY, allow_call);
        let bounds = self.jit_pc_bounds;
        let limit = self.code_limit();
        let mut versions = self.jit_translations.get(&key).iter();
        let translation = versions.find(|translation| {
            translation.region.is_within(bounds)
                && translation.region.has_code_limit(limit)
                && translation
                    .region
                    .source_is_unwritten(&mut self.mmu, &self.sregs)
        })?;
        translation.region.require_check();
        Some(Arc::clone(&translation.region))
    }

    /// Translation for the key of the region table that was compiled from the
    /// bytes that are there now.
    pub(in super::super) fn jit_match_translation(
        &mut self,
        (pc, tag): (u64, u64),
        allow_call: bool,
    ) -> Option<Arc<JitRegion>> {
        let key = (pc, tag & CODE_POLICY, allow_call);
        if self.jit_translations.get(&key).is_empty() {
            return None;
        }
        let (linear, bytes) = self.jit_translation_source(pc)?;
        let limit = self.code_limit();
        let region = self
            .jit_translations
            .get(&key)
            .iter()
            .find(|translation| {
                translation.region.is_within(self.jit_pc_bounds)
                    && translation.region.has_code_limit(limit)
                    && *translation.source == bytes[..]
            })
            .map(|translation| Arc::clone(&translation.region))?;
        self.jit_observe_source(&region, linear, &bytes)
            .then_some(region)
    }

    /// Compile the region at RIP, whose key in the region table is given, and
    /// keep it for other address spaces.
    pub(in super::super) fn jit_compile_hot_translation(
        &mut self,
        (pc, tag): (u64, u64),
        allow_call: bool,
    ) -> Option<Arc<JitRegion>> {
        for _ in 0..COMPILE_ATTEMPTS {
            let source = self.jit_translation_source(pc);
            let bytes = source.as_ref().map(|(_, bytes)| bytes.as_slice());
            let region = self
                .jit_compile_region_with_options(true, allow_call, bytes)
                .ok()??;
            let region = Arc::new(region);
            let Some((linear, bytes)) = source else {
                return Some(region);
            };
            if self.jit_observe_source(&region, linear, &bytes) {
                let key = (pc, tag & CODE_POLICY, allow_call);
                self.jit_translations.insert(key, bytes, &region);
                return Some(region);
            }
        }
        None
    }
}
