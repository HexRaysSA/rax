//! Interface of the RISC-V region compiler that both hosts share.

use std::collections::HashMap;
use std::marker::PhantomData;
use std::sync::Arc;

use super::engine;
use super::region::RiscVRegionExits;
use crate::hash::FastHashSet;
use crate::ir::SmirFunction;
use crate::ir::types::BlockId;
use crate::lower::{CodeBuffer, LowerError, LowerResult, SmirLowerer};

/// Caller-supplied description of a region.
#[derive(Clone, Debug, Default)]
pub struct RegionOptions {
    pub(super) return_pcs: HashMap<BlockId, u64>,
    pub(super) fast_tlb: bool,
    pub(super) expects_distances: bool,
    /// Guest PCs of the accesses that do not look at a recent page, or `None` if the
    /// tables have no recent pages.
    pub(super) scattered: Option<Arc<FastHashSet<u64>>>,
    pub(super) inline_atomics: bool,
    pub(super) inline_reservations: bool,
    pub(super) entry_vtype: Option<u8>,
    pub(super) unknown_floats: bool,
    pub(super) block_insn_counts: HashMap<BlockId, u64>,
    pub(super) backedges: HashMap<(BlockId, BlockId), u64>,
    /// Guest addresses of calls and those behind them.
    pub(super) recursive_calls: HashMap<u64, u64>,
    pub(super) exits: RiscVRegionExits,
}

/// A compiled region.
pub struct RegionCode {
    pub bytes: Vec<u8>,
    /// Its offsets refer to `bytes`.
    pub result: LowerResult,
    /// Sorted guest PCs of the accesses that look at a recent page.
    pub compared_pages: Vec<u64>,
}

/// Host that RISC-V regions are compiled for.
pub trait RegionHost: Send {
    const NAME: &'static str;
    /// Whether [`RiscVLowerer::set_recursive_calls`] has an effect.
    const REMEMBERS_CALLS: bool;

    /// Compile `func` to position-independent code. The function that the
    /// runtime calls is at `entry_offset` of the result. A chained exit of
    /// another region continues at offset 0 instead, which expects the state
    /// pointer in its register and the registers of the host saved.
    fn compile(func: &SmirFunction, options: &RegionOptions) -> Result<RegionCode, LowerError>;
}

/// Lowers RISC-V SMIR regions that work on a
/// [`RiscVGuestRegs`](crate::abi::riscv::registers::RiscVGuestRegs) state.
///
/// The code is a function of the host's C ABI (System V on x86-64) that takes
/// the state pointer. It returns with the guest PC, the exit reason and every
/// register the region changed stored in the state.
pub struct RiscVLowerer<H> {
    options: RegionOptions,
    code: CodeBuffer,
    compared_pages: Vec<u64>,
    host: PhantomData<fn() -> H>,
}

impl<H> Default for RiscVLowerer<H> {
    fn default() -> Self {
        Self {
            options: RegionOptions::default(),
            code: CodeBuffer::new(),
            compared_pages: Vec::new(),
            host: PhantomData,
        }
    }
}

impl<H: RegionHost> RiscVLowerer<H> {
    /// [`RegionHost::REMEMBERS_CALLS`] of the host.
    pub const REMEMBERS_CALLS: bool = H::REMEMBERS_CALLS;
}

impl<H> RiscVLowerer<H> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the guest PC at which execution resumes after a block whose
    /// terminator returns.
    pub fn set_return_pcs(&mut self, pcs: HashMap<BlockId, u64>) {
        self.options.return_pcs = pcs;
    }

    /// Translate memory accesses through the 1024-entry direct-mapped tables
    /// at `read_tlb_ptr` and `write_tlb_ptr` before calling the runtime.
    pub fn set_fast_tlb(&mut self, on: bool) {
        self.options.fast_tlb = on;
    }

    /// Let loads that decide a branch use the last distance between guest and host
    /// addresses of their base register, before the TLB confirms it. The state
    /// counts how often it was wrong
    /// ([`distance_mistakes`](crate::abi::riscv::registers::RiscVGuestRegs::distance_mistakes)),
    /// and only the speed of the region depends on it.
    pub fn set_expected_distances(&mut self, on: bool) {
        self.options.expects_distances = on;
    }

    /// Let loads and stores look at the last page of their base register before they look
    /// into the whole TLB, except those at the guest PCs `scattered`. The tables at
    /// `read_tlb_ptr` and `write_tlb_ptr` then need
    /// [`RecentPages`](crate::abi::recent_pages::RecentPages) in front of them. The
    /// state counts how often an access changed the page
    /// ([`page_changes_left`](crate::abi::riscv::registers::RiscVGuestRegs::page_changes_left)),
    /// and only the speed of the region depends on it.
    pub fn set_recent_pages(&mut self, scattered: Arc<FastHashSet<u64>>) {
        self.options.scattered = Some(scattered);
    }

    /// Sorted guest PCs of the accesses of the last region that look at a recent page.
    pub fn compared_pages(&self) -> &[u64] {
        &self.compared_pages
    }

    /// Run atomic memory operations of 32 and 64 bits that hit the write TLB
    /// with host atomic instructions.
    ///
    /// Pages with a write entry must then be readable, and every other access
    /// to the same memory must be single-copy atomic with respect to them. A
    /// runtime that emulates atomicity by excluding other harts during its
    /// callbacks does not satisfy this while another hart can run.
    pub fn set_inline_atomics(&mut self, on: bool) {
        self.options.inline_atomics = on;
    }

    /// Execute an SC that follows its LR without another memory access in
    /// between as a compare-and-swap through the write TLB. The rules of
    /// [`Self::set_inline_atomics`] apply.
    ///
    /// The runtime then has to maintain
    /// [`reservation`](crate::abi::riscv::registers::RiscVGuestRegs::reservation)
    /// and to provide `settle_reservation_fn`. A `cas_fn` call with an open
    /// reservation stands for the SC and ends the reservation, except when the
    /// interpreter has to repeat the instruction.
    pub fn set_inline_reservations(&mut self, on: bool) {
        self.options.inline_reservations = on;
    }

    /// Expect the region to be entered with this `vtype`, usually the current
    /// one. Vector instructions that no `vsetvli` in the region configures are
    /// then compiled for it.
    ///
    /// A region that relies on the value checks it. An entry with another
    /// `vtype` leaves at the entry PC with
    /// [`EXIT_TRAP`](crate::abi::riscv::registers::RiscVGuestRegs::EXIT_TRAP)
    /// before any instruction retires, and the runtime executes the instruction
    /// there. An illegal `vtype` has no effect.
    pub fn set_entry_vtype(&mut self, vtype: u64) {
        self.options.entry_vtype = u8::try_from(vtype)
            .ok()
            .filter(|&vtype| engine::is_vector_type(vtype));
    }

    /// Do not rely on NaN-boxed binary32 values in the registers that the
    /// region reads as such, or on a rounding mode in `frm` that the host has.
    /// Otherwise the entry may check them once for the whole region and leave
    /// like for another `vtype`.
    pub fn set_unknown_floats(&mut self, on: bool) {
        self.options.unknown_floats = on;
    }

    /// Set the number of guest instructions that retire when a block completes.
    pub fn set_block_insn_counts(&mut self, counts: HashMap<BlockId, u64>) {
        self.options.block_insn_counts = counts;
    }

    /// Mark `(from, to) -> guest PC of to` edges that may leave the region when
    /// the budget is used up or an exit is requested.
    pub fn set_backedges(&mut self, backedges: HashMap<(BlockId, BlockId), u64>) {
        self.options.backedges = backedges;
    }

    /// Name the calls of procedures that call themselves in the region, as `(PC of
    /// the call -> return address)`. A call ends its block with a jump to the
    /// procedure, and an indirect jump with the return address among its targets
    /// returns to it. A host that remembers its calls then knows where a return
    /// goes. Needs exact retirement bounds, see [`Self::set_region_exits`].
    pub fn set_recursive_calls(&mut self, calls: HashMap<u64, u64>) {
        self.options.recursive_calls = calls;
    }

    /// Set callouts, exact retirement bounds and direct continuation in other
    /// regions.
    pub fn set_region_exits(&mut self, exits: RiscVRegionExits) {
        self.options.exits = exits;
    }
}

impl<H: RegionHost> SmirLowerer for RiscVLowerer<H> {
    fn target_arch(&self) -> &'static str {
        H::NAME
    }

    fn lower_function(&mut self, func: &SmirFunction) -> Result<LowerResult, LowerError> {
        self.code = CodeBuffer::new();
        let region = H::compile(func, &self.options)?;
        self.code = CodeBuffer::with_capacity(region.bytes.len());
        self.code.emit_bytes(&region.bytes);
        self.compared_pages = region.compared_pages;
        Ok(region.result)
    }

    fn code_buffer(&self) -> &CodeBuffer {
        &self.code
    }

    fn finalize(&mut self) -> Result<Vec<u8>, LowerError> {
        Ok(self.code.as_slice().to_vec())
    }
}
