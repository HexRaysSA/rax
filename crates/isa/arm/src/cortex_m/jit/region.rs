//! Compiled regions.

use std::sync::Arc;

use rax_core::stops::StopRanges;
use rax_model_arm::common::memory::ArmMemory;
use rax_smir::abi::aarch64::Aarch64GuestRegs;
use rax_smir::hash::FastHashSet;
use rax_smir::lower::SmirLowerer;
use rax_smir::lower::aarch64::A64LinkedRegion;
use rax_smir::runtime::executable_memory::ExecutableMemory;
use rax_smir::runtime::page_changes::ComparedPages;

use super::KeyMap;
use super::exit::ExitInfo;
use super::kind::Features;
use super::plan::{Loc, Mode, Plan, Size, discover};
use super::translate::{Translation, translate};

/// The native code of a region and what its exits mean.
pub(super) struct Region {
    exec: ExecutableMemory,
    /// Where the processor enters the code.
    entry_offset: usize,
    /// Where other regions enter it.
    linked_offset: usize,
    pub entry: Loc,
    /// The keys of the mode and the size. Only regions of the same variant
    /// continue in this one.
    pub variant: u64,
    /// The most instructions between two checks of the instruction limit.
    pub longest_path: u64,
    /// The state at the exits in the middle of blocks, by the PC they report.
    pub exits: KeyMap<ExitInfo>,
    /// The guest code the region was compiled from, by address.
    pub source: Vec<(u32, Vec<u8>)>,
    /// The addresses that the region does not execute.
    stops: Arc<StopRanges>,
    /// The instructions whose accesses look at the last page of their base register first.
    pub compared: ComparedPages,
    /// The code generation the source was last compared in.
    pub verified: u64,
    /// The size of the native code in bytes.
    pub size: usize,
}

/// Instructions that the compiler treats differently, by their addresses.
pub(super) struct Marks<'a> {
    /// A region leaves in front of these.
    pub stops: &'a Arc<StopRanges>,
    /// Their accesses often change the page of their base register.
    pub scattered: &'a FastHashSet<u64>,
}

/// Why there is no native code for an address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// There is a stop at the address, or no plain memory.
    Unreadable,
    /// The compiler failed.
    Failed,
}

/// The code of a region, and the offsets of its two entries.
struct Lowered {
    code: Vec<u8>,
    entry_offset: usize,
    linked_offset: usize,
}

impl Region {
    /// Compiles the region at `entry`, which gets the index `index`.
    pub fn compile(
        memory: &dyn ArmMemory,
        entry: Loc,
        features: Features,
        mode: Mode,
        size: Size,
        index: usize,
        marks: Marks,
    ) -> Result<Region, Refusal> {
        let Marks { stops, scattered } = marks;
        let plan =
            discover(memory, entry, features, mode, size, stops).ok_or(Refusal::Unreadable)?;
        let source = source_bytes(&plan);
        let translation = translate(&plan, mode, features, index);
        let mut compared = Vec::new();
        let mut scattered_keys = FastHashSet::default();
        // Every instruction with an access has an exit.
        for (&key, info) in &translation.exit_state {
            let address = u64::from(info.loc.pc);
            if scattered.contains(&address) {
                scattered_keys.insert(key);
            } else {
                compared.push(address);
            }
        }
        compared.sort_unstable();
        let lowered = lower(&translation, scattered_keys).ok_or(Refusal::Failed)?;
        Ok(Region {
            exec: ExecutableMemory::new(&lowered.code).map_err(|_| Refusal::Failed)?,
            entry_offset: lowered.entry_offset,
            linked_offset: lowered.linked_offset,
            entry,
            variant: mode.key() | size.key(),
            longest_path: translation.longest_path,
            exits: translation.exit_state,
            source,
            stops: Arc::clone(stops),
            compared: ComparedPages::new(compared, plan.insns.len() as u64),
            verified: 0,
            size: lowered.code.len(),
        })
    }

    /// Whether guest memory still holds the code the region was compiled from.
    pub fn is_current(&self, memory: &dyn ArmMemory) -> bool {
        let mut bytes = Vec::new();
        self.source.iter().all(|(address, source)| {
            bytes.resize(source.len(), 0);
            memory.jit_ram_snapshot(u64::from(*address), &mut bytes) && bytes == *source
        })
    }

    /// Whether the region leaves in front of the instructions at `stops`.
    pub fn avoids(&self, stops: &Arc<StopRanges>) -> bool {
        self.stops == *stops
            || !self.source.iter().any(|(start, code)| {
                let start = u64::from(*start);
                stops.meets(start, start + code.len() as u64 - 1)
            })
    }

    /// The host address where other regions enter this one.
    pub fn linked_entry(&self) -> u64 {
        self.exec.as_ptr() as u64 + self.linked_offset as u64
    }

    /// Runs the region and those it continues in.
    ///
    /// # Safety
    ///
    /// The helper pointers in `registers` must take the context it points to,
    /// which must stay valid and unborrowed for the whole call. The regions in
    /// its jump table must stay mapped as long.
    pub unsafe fn enter(&self, registers: &mut Aarch64GuestRegs) {
        // SAFETY: `entry_offset` is the entry that the lowerer for this host
        // reported for the code in `exec`. The code does not use vector
        // registers.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            self.exec.run_aarch64(self.entry_offset, registers);

            #[cfg(target_arch = "aarch64")]
            self.exec.run_aarch64_identity(self.entry_offset, registers);
        }
    }
}

/// The code of `plan` as contiguous runs of bytes.
fn source_bytes(plan: &Plan) -> Vec<(u32, Vec<u8>)> {
    let mut runs: Vec<(u32, Vec<u8>)> = Vec::new();
    for &(address, halfword) in &plan.code {
        match runs.last_mut() {
            Some((start, bytes)) if start.wrapping_add(bytes.len() as u32) == address => {
                bytes.extend(halfword.to_le_bytes());
            }
            _ => runs.push((address, halfword.to_le_bytes().to_vec())),
        }
    }
    runs
}

fn linked_region(translation: &Translation) -> A64LinkedRegion {
    A64LinkedRegion {
        entry_pc: translation.entry.key(),
        longest_pass: translation.longest_path,
        returning_exits: translation.returning_exits.clone(),
        request_checks: translation.request_checks.clone(),
        ..Default::default()
    }
}

/// Lowers a region for an x86-64 host. `scattered` has the keys of the instructions whose
/// accesses look into the whole table at once.
#[cfg(target_arch = "x86_64")]
fn lower(translation: &Translation, scattered: FastHashSet<u64>) -> Option<Lowered> {
    use rax_smir::lower::cross::arm::aarch64::x86_64::Aarch64X86_64Lowerer;

    let mut lowerer = Aarch64X86_64Lowerer::new();
    lowerer.set_hot_gpr_cache(true);
    lowerer.set_fast_tlb(true);
    lowerer.set_recent_pages(true);
    lowerer.set_scattered_accesses(scattered);
    lowerer.set_atomic_helpers(true);
    // The exclusive monitor of the memory object serves all accesses.
    lowerer.set_shared_memory(true);
    lowerer.set_atomic_pair_helpers(true);
    lowerer.set_native_exits(translation.exits.clone());
    lowerer.set_budgeted_native_exit_edges(!translation.limit_checks.is_empty());
    lowerer.set_native_exit_edges(translation.limit_checks.clone());
    lowerer.set_block_insn_counts(translation.counts.clone());
    lowerer.set_linked_region(linked_region(translation));
    finish(&mut lowerer, translation, |lowerer| {
        lowerer.linked_entry_offset()
    })
}

/// Lowers a region for an AArch64 host. `scattered` has the keys of the instructions whose
/// accesses look into the whole table at once.
#[cfg(target_arch = "aarch64")]
fn lower(translation: &Translation, scattered: FastHashSet<u64>) -> Option<Lowered> {
    use rax_smir::lower::aarch64::Aarch64Lowerer;

    let mut lowerer = Aarch64Lowerer::new();
    lowerer.set_hybrid_state_regs(true);
    lowerer.set_mem_helpers(true);
    lowerer.set_fast_tlb(true);
    lowerer.set_recent_pages(true);
    lowerer.set_scattered_accesses(scattered);
    lowerer.set_atomic_pair_helpers(true);
    lowerer.set_shared_state_transfer(true);
    lowerer.set_aarch64_control_exits(true);
    lowerer.set_native_exits(translation.exits.clone());
    lowerer.set_budgeted_native_exit_edges(!translation.limit_checks.is_empty());
    lowerer.set_native_exit_edges(translation.limit_checks.clone());
    lowerer.set_block_insn_counts(translation.counts.clone(), false);
    lowerer.set_linked_region(linked_region(translation));
    finish(&mut lowerer, translation, |lowerer| {
        lowerer.linked_entry_offset()
    })
}

fn finish<L: SmirLowerer>(
    lowerer: &mut L,
    translation: &Translation,
    linked_offset: impl Fn(&L) -> Option<usize>,
) -> Option<Lowered> {
    let result = match lowerer.lower_function(&translation.function) {
        Ok(result) => result,
        Err(error) => {
            debug_assert!(false, "a Cortex-M region does not lower: {error:?}");
            return None;
        }
    };
    if !result.relocations.is_empty() {
        return None;
    }
    Some(Lowered {
        code: lowerer.finalize().ok()?,
        entry_offset: result.entry_offset,
        linked_offset: linked_offset(lowerer)?,
    })
}
