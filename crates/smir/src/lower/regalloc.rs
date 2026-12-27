//! Register allocation for SMIR lowering.
//!
//! This module implements a simple linear-scan register allocator for
//! mapping SMIR virtual registers to physical machine registers.

use std::collections::HashMap;

use crate::hash::{FastHashMap, FastHashSet};
use crate::ir::types::{Address, ArchReg, BlockId, LocalId, VReg, VirtualId, X86Reg};
use crate::ir::{CallTarget, LocalSlot, SmirBlock, SmirFunction, Terminator};

use super::LowerError;

// ============================================================================
// Physical Register
// ============================================================================

/// Physical x86_64 register
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhysReg {
    // General purpose registers
    Rax,
    Rcx,
    Rdx,
    Rbx,
    Rsp,
    Rbp,
    Rsi,
    Rdi,
    R8,
    R9,
    R10,
    R11,
    R12,
    R13,
    R14,
    R15,
    // Vector registers
    Mm(u8),
    Xmm(u8),
    Ymm(u8),
    Zmm(u8),
}

impl PhysReg {
    /// Get register encoding (for ModR/M, etc.)
    pub fn encoding(self) -> u8 {
        match self {
            PhysReg::Rax => 0,
            PhysReg::Rcx => 1,
            PhysReg::Rdx => 2,
            PhysReg::Rbx => 3,
            PhysReg::Rsp => 4,
            PhysReg::Rbp => 5,
            PhysReg::Rsi => 6,
            PhysReg::Rdi => 7,
            PhysReg::R8 => 8,
            PhysReg::R9 => 9,
            PhysReg::R10 => 10,
            PhysReg::R11 => 11,
            PhysReg::R12 => 12,
            PhysReg::R13 => 13,
            PhysReg::R14 => 14,
            PhysReg::R15 => 15,
            PhysReg::Mm(idx) | PhysReg::Xmm(idx) | PhysReg::Ymm(idx) | PhysReg::Zmm(idx) => idx,
        }
    }

    /// Check if this is an extended register (R8-R15)
    pub fn is_extended(self) -> bool {
        self.encoding() >= 8
    }

    /// Check if this register requires REX.B for reg field
    pub fn needs_rex_b(self) -> bool {
        self.is_extended()
    }

    /// Check if this register requires REX.R for reg field
    pub fn needs_rex_r(self) -> bool {
        self.is_extended()
    }

    /// Check if this register requires REX.X for index field
    pub fn needs_rex_x(self) -> bool {
        self.is_extended()
    }

    /// Get the low 3 bits of encoding (for instruction encoding)
    pub fn low3(self) -> u8 {
        self.encoding() & 0x7
    }

    pub fn vec_ext(self) -> u8 {
        (self.encoding() >> 3) & 0x1
    }

    pub fn vec_ext2(self) -> u8 {
        (self.encoding() >> 4) & 0x1
    }

    pub fn is_vec(self) -> bool {
        matches!(self, PhysReg::Xmm(_) | PhysReg::Ymm(_) | PhysReg::Zmm(_))
    }

    pub fn is_mmx(self) -> bool {
        matches!(self, PhysReg::Mm(_))
    }

    pub fn is_xmm(self) -> bool {
        matches!(self, PhysReg::Xmm(_))
    }

    pub fn is_ymm(self) -> bool {
        matches!(self, PhysReg::Ymm(_))
    }

    pub fn is_zmm(self) -> bool {
        matches!(self, PhysReg::Zmm(_))
    }

    /// All general purpose registers
    pub const ALL_GPR: [PhysReg; 16] = [
        PhysReg::Rax,
        PhysReg::Rcx,
        PhysReg::Rdx,
        PhysReg::Rbx,
        PhysReg::Rsp,
        PhysReg::Rbp,
        PhysReg::Rsi,
        PhysReg::Rdi,
        PhysReg::R8,
        PhysReg::R9,
        PhysReg::R10,
        PhysReg::R11,
        PhysReg::R12,
        PhysReg::R13,
        PhysReg::R14,
        PhysReg::R15,
    ];

    /// Caller-saved registers (scratch registers)
    pub const CALLER_SAVED: [PhysReg; 9] = [
        PhysReg::Rax,
        PhysReg::Rcx,
        PhysReg::Rdx,
        PhysReg::Rsi,
        PhysReg::Rdi,
        PhysReg::R8,
        PhysReg::R9,
        PhysReg::R10,
        PhysReg::R11,
    ];

    /// Callee-saved registers
    pub const CALLEE_SAVED: [PhysReg; 5] = [
        PhysReg::Rbx,
        PhysReg::R12,
        PhysReg::R13,
        PhysReg::R14,
        PhysReg::R15,
    ];

    /// Registers available for allocation (excluding RSP, RBP)
    pub const ALLOCATABLE: [PhysReg; 14] = [
        PhysReg::Rax,
        PhysReg::Rcx,
        PhysReg::Rdx,
        PhysReg::Rbx,
        PhysReg::Rsi,
        PhysReg::Rdi,
        PhysReg::R8,
        PhysReg::R9,
        PhysReg::R10,
        PhysReg::R11,
        PhysReg::R12,
        PhysReg::R13,
        PhysReg::R14,
        PhysReg::R15,
    ];

    /// Convert from X86Reg
    pub fn from_x86_reg(reg: X86Reg) -> Option<PhysReg> {
        match reg {
            X86Reg::Rax => Some(PhysReg::Rax),
            X86Reg::Rcx => Some(PhysReg::Rcx),
            X86Reg::Rdx => Some(PhysReg::Rdx),
            X86Reg::Rbx => Some(PhysReg::Rbx),
            X86Reg::Rsp => Some(PhysReg::Rsp),
            X86Reg::Rbp => Some(PhysReg::Rbp),
            X86Reg::Rsi => Some(PhysReg::Rsi),
            X86Reg::Rdi => Some(PhysReg::Rdi),
            X86Reg::R8 => Some(PhysReg::R8),
            X86Reg::R9 => Some(PhysReg::R9),
            X86Reg::R10 => Some(PhysReg::R10),
            X86Reg::R11 => Some(PhysReg::R11),
            X86Reg::R12 => Some(PhysReg::R12),
            X86Reg::R13 => Some(PhysReg::R13),
            X86Reg::R14 => Some(PhysReg::R14),
            X86Reg::R15 => Some(PhysReg::R15),
            X86Reg::Mm(n) => Some(PhysReg::Mm(n)),
            X86Reg::Xmm(n) => Some(PhysReg::Xmm(n)),
            X86Reg::Ymm(n) => Some(PhysReg::Ymm(n)),
            X86Reg::Zmm(n) => Some(PhysReg::Zmm(n)),
            _ => None,
        }
    }

    /// Convert to X86Reg
    pub fn to_x86_reg(self) -> X86Reg {
        match self {
            PhysReg::Rax => X86Reg::Rax,
            PhysReg::Rcx => X86Reg::Rcx,
            PhysReg::Rdx => X86Reg::Rdx,
            PhysReg::Rbx => X86Reg::Rbx,
            PhysReg::Rsp => X86Reg::Rsp,
            PhysReg::Rbp => X86Reg::Rbp,
            PhysReg::Rsi => X86Reg::Rsi,
            PhysReg::Rdi => X86Reg::Rdi,
            PhysReg::R8 => X86Reg::R8,
            PhysReg::R9 => X86Reg::R9,
            PhysReg::R10 => X86Reg::R10,
            PhysReg::R11 => X86Reg::R11,
            PhysReg::R12 => X86Reg::R12,
            PhysReg::R13 => X86Reg::R13,
            PhysReg::R14 => X86Reg::R14,
            PhysReg::R15 => X86Reg::R15,
            PhysReg::Mm(n) => X86Reg::Mm(n),
            PhysReg::Xmm(n) => X86Reg::Xmm(n),
            PhysReg::Ymm(n) => X86Reg::Ymm(n),
            PhysReg::Zmm(n) => X86Reg::Zmm(n),
        }
    }
}

// ============================================================================
// Register Location
// ============================================================================

/// Location of a value (register or stack slot)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegLocation {
    /// Value is in a physical register
    Register(PhysReg),

    /// Value is on the stack at [RBP - offset]
    Stack(i32),

    /// Value is a constant (no allocation needed)
    Constant(i64),

    /// Value is not yet allocated
    Unallocated,
}

impl RegLocation {
    /// Check if this is a register
    pub fn is_register(&self) -> bool {
        matches!(self, RegLocation::Register(_))
    }

    /// Check if this is a stack slot
    pub fn is_stack(&self) -> bool {
        matches!(self, RegLocation::Stack(_))
    }

    /// Get the physical register if this is a register location
    pub fn as_register(&self) -> Option<PhysReg> {
        if let RegLocation::Register(r) = self {
            Some(*r)
        } else {
            None
        }
    }

    /// Get the stack offset if this is a stack location
    pub fn as_stack_offset(&self) -> Option<i32> {
        if let RegLocation::Stack(off) = self {
            Some(*off)
        } else {
            None
        }
    }
}

// ============================================================================
// Liveness Analysis
// ============================================================================

/// Liveness information for a virtual register
#[derive(Clone, Debug)]
pub struct LiveRange {
    /// First use (op index)
    pub start: usize,

    /// Last use (op index)
    pub end: usize,

    /// Is this a definition (vs just a use)
    pub is_def: bool,
}

fn push_address_vregs(addr: &Address, out: &mut Vec<VReg>) {
    match addr {
        Address::Direct(r) | Address::BaseOffset { base: r, .. } => out.push(*r),
        Address::BaseIndexScale { base, index, .. } => {
            if let Some(b) = base {
                out.push(*b);
            }
            out.push(*index);
        }
        Address::X86Addr16(inner) | Address::X86Addr32(inner) => push_address_vregs(inner, out),
        Address::SegmentRel {
            segment,
            base,
            index,
            ..
        } => {
            out.push(*segment);
            if let Some(b) = base {
                out.push(*b);
            }
            if let Some(i) = index {
                out.push(*i);
            }
        }
        Address::Absolute(_) | Address::PcRel { .. } | Address::GpRel { .. } => {}
    }
}

fn collect_terminator_vregs(term: &Terminator, out: &mut Vec<VReg>) {
    match term {
        Terminator::CondBranch { cond, .. } => out.push(*cond),
        Terminator::Switch { index, .. } => out.push(*index),
        Terminator::IndirectBranch { target, .. } => out.push(*target),
        Terminator::IndirectBranchMem { addr, .. } => push_address_vregs(addr, out),
        Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
            match target {
                CallTarget::Indirect(r) | CallTarget::IndirectInterworking(r) => out.push(*r),
                CallTarget::IndirectMem(addr) | CallTarget::X86IndirectMemAddr32(addr) => {
                    push_address_vregs(addr, out)
                }
                CallTarget::Direct(_)
                | CallTarget::GuestAddr(_)
                | CallTarget::GuestAddrInterworking { .. }
                | CallTarget::Runtime(_) => {}
            }
            out.extend(args.iter().copied());
        }
        Terminator::Return { values } => out.extend(values.iter().copied()),
        Terminator::Branch { .. } | Terminator::Trap { .. } | Terminator::Unreachable => {}
    }
}

/// Compute live ranges for all virtual registers in a block, including
/// phi definitions (at index 0) and terminator uses (at index `block.ops.len()`).
pub fn compute_live_ranges(block: &SmirBlock) -> HashMap<VirtualId, LiveRange> {
    compute_live_ranges_into::<std::collections::hash_map::RandomState>(block)
}

fn compute_live_ranges_fast(block: &SmirBlock) -> FastHashMap<VirtualId, LiveRange> {
    compute_live_ranges_into::<crate::hash::FastBuildHasher>(block)
}

fn compute_live_ranges_into<S: std::hash::BuildHasher + Default>(
    block: &SmirBlock,
) -> HashMap<VirtualId, LiveRange, S> {
    let mut ranges: HashMap<VirtualId, LiveRange, S> = HashMap::default();

    for phi in &block.phis {
        if let VReg::Virtual(id) = phi.dst {
            ranges
                .entry(id)
                .and_modify(|r| {
                    r.start = 0;
                    r.is_def = true;
                })
                .or_insert(LiveRange {
                    start: 0,
                    end: 0,
                    is_def: true,
                });
        }
    }

    for (idx, op) in block.ops.iter().enumerate() {
        // Get destinations (definitions)
        for dst in op.kind.dests() {
            if let VReg::Virtual(id) = dst {
                ranges
                    .entry(id)
                    .and_modify(|r| {
                        r.start = r.start.min(idx);
                        r.end = r.end.max(idx);
                    })
                    .or_insert(LiveRange {
                        start: idx,
                        end: idx,
                        is_def: true,
                    });
            }
        }

        // Get sources (uses)
        for src in op.kind.source_vregs() {
            if let VReg::Virtual(id) = src {
                ranges
                    .entry(id)
                    .and_modify(|r| {
                        r.start = r.start.min(idx);
                        r.end = r.end.max(idx);
                    })
                    .or_insert(LiveRange {
                        start: idx,
                        end: idx,
                        is_def: false,
                    });
            }
        }
    }

    let term_idx = block.ops.len();
    let mut term_vregs = Vec::new();
    collect_terminator_vregs(&block.terminator, &mut term_vregs);
    for vreg in term_vregs {
        if let VReg::Virtual(id) = vreg {
            ranges
                .entry(id)
                .and_modify(|r| {
                    r.start = r.start.min(term_idx);
                    r.end = r.end.max(term_idx);
                })
                .or_insert(LiveRange {
                    start: term_idx,
                    end: term_idx,
                    is_def: false,
                });
        }
    }

    ranges
}

// ============================================================================
// Register Allocator
// ============================================================================

/// Register allocator state
pub struct RegAlloc {
    /// Mapping from virtual register to location
    vreg_locations: FastHashMap<VirtualId, RegLocation>,

    /// Mapping from arch register to location
    arch_locations: FastHashMap<ArchReg, RegLocation>,

    /// Architectural x86 GPRs referenced anywhere in the current function.
    /// Virtual registers and scratch temporaries never alias these registers.
    pinned_arch: FastHashSet<PhysReg>,

    /// Virtual registers live across basic-block boundaries (or participating
    /// in phi nodes). Their locations remain fixed for the entire function.
    cross_block_virtuals: FastHashSet<VirtualId>,

    /// Lazy 8-byte stack slot used to break cycles in parallel phi copies.
    phi_scratch_slot: Option<i32>,

    /// Lazy 64-byte stack slot used to break cycles in parallel vector phi copies.
    vec_phi_scratch_slot: Option<i32>,

    /// Which physical registers are currently free
    free_regs: Vec<PhysReg>,

    /// Which physical registers are currently in use
    used_regs: FastHashSet<PhysReg>,

    /// Callee-saved registers that we've used (need to save/restore)
    callee_saved_used: Vec<PhysReg>,

    /// Next stack slot offset (grows negative from RBP)
    next_stack_slot: i32,

    /// Stack slots used for spills
    spill_slots: Vec<i32>,

    /// Aligned RBP-relative stack offsets reserved for `SmirFunction.locals`.
    local_slots: FastHashMap<LocalId, i32>,

    /// Live ranges (computed once per block)
    live_ranges: FastHashMap<VirtualId, LiveRange>,

    /// Current instruction index (for liveness checking)
    current_idx: usize,
}

impl RegAlloc {
    /// Create a new register allocator
    pub fn new() -> Self {
        let free_regs: Vec<PhysReg> = PhysReg::ALLOCATABLE.into_iter().collect();

        RegAlloc {
            vreg_locations: FastHashMap::default(),
            arch_locations: FastHashMap::default(),
            pinned_arch: FastHashSet::default(),
            cross_block_virtuals: FastHashSet::default(),
            phi_scratch_slot: None,
            vec_phi_scratch_slot: None,
            free_regs,
            used_regs: FastHashSet::default(),
            callee_saved_used: Vec::new(),
            next_stack_slot: -8, // First slot at [RBP-8]
            spill_slots: Vec::new(),
            local_slots: FastHashMap::default(),
            live_ranges: FastHashMap::default(),
            current_idx: 0,
        }
    }

    /// Reserve aligned `[rbp - off]` frame slots for all function locals.
    /// Fails closed with [`LowerError::StackOverflow`] on invalid alignments
    /// or frame sizes exceeding the disp32 prologue/epilogue envelope.
    pub fn reserve_locals(&mut self, locals: &[LocalSlot]) -> Result<(), LowerError> {
        const MAX_FRAME_BYTES: i64 = (i32::MAX as i64) - 4096;
        let limit = MAX_FRAME_BYTES as usize;
        for local in locals {
            let align = local.align.max(8);
            if !align.is_power_of_two() || align > (1 << 20) {
                return Err(LowerError::StackOverflow {
                    required: local.align as usize,
                    limit: 1 << 20,
                });
            }
            let size = i64::from(local.size.max(1));
            let align_i64 = i64::from(align);
            let cur_depth = i64::from(-self.next_stack_slot - 8);
            let raw_end = cur_depth
                .checked_add(size)
                .ok_or(LowerError::StackOverflow {
                    required: usize::MAX,
                    limit,
                })?;
            let aligned_end = raw_end
                .checked_add(align_i64 - 1)
                .map(|v| v & !(align_i64 - 1))
                .ok_or(LowerError::StackOverflow {
                    required: usize::MAX,
                    limit,
                })?;
            if aligned_end > MAX_FRAME_BYTES {
                return Err(LowerError::StackOverflow {
                    required: aligned_end as usize,
                    limit,
                });
            }
            let slot_off = -(aligned_end as i32);
            self.local_slots.insert(local.id, slot_off);
            self.next_stack_slot = slot_off - 8;
        }
        Ok(())
    }

    /// Look up the reserved RBP-relative stack offset for a function local.
    pub fn local_offset(&self, id: LocalId) -> Option<i32> {
        self.local_slots.get(&id).copied()
    }

    /// Analyze a function before lowering any block:
    /// 1. Pin all architectural x86 GPRs touched in non-exit blocks so virtual
    ///    registers never alias live architectural registers.
    /// 2. Identify cross-block virtuals and phi operands/destinations so they
    ///    receive stable locations across the entire function.
    pub fn prepare_function(
        &mut self,
        func: &SmirFunction,
        native_exits: &HashMap<BlockId, u64>,
    ) -> Result<(), LowerError> {
        // `Some(first_block)` => seen in 1 block so far; `None` => seen in >=2 blocks.
        let mut virtual_blocks: FastHashMap<VirtualId, Option<BlockId>> = FastHashMap::default();
        let mut phi_virtuals: FastHashSet<VirtualId> = FastHashSet::default();
        let mut pinned: FastHashSet<PhysReg> = FastHashSet::default();

        let record_vreg = |vreg: VReg,
                           block_id: BlockId,
                           virtual_blocks: &mut FastHashMap<VirtualId, Option<BlockId>>,
                           pinned: &mut FastHashSet<PhysReg>| {
            match vreg {
                VReg::Virtual(id) => {
                    virtual_blocks
                        .entry(id)
                        .and_modify(|slot| {
                            if *slot != Some(block_id) {
                                *slot = None;
                            }
                        })
                        .or_insert(Some(block_id));
                }
                VReg::Arch(ArchReg::X86(x86_reg)) => {
                    if let Some(phys) = PhysReg::from_x86_reg(x86_reg) {
                        if PhysReg::ALLOCATABLE.contains(&phys) {
                            pinned.insert(phys);
                        }
                    }
                }
                _ => {}
            }
        };

        let mut term_vregs = Vec::new();
        for block in &func.blocks {
            if native_exits.contains_key(&block.id) {
                continue;
            }
            for phi in &block.phis {
                record_vreg(phi.dst, block.id, &mut virtual_blocks, &mut pinned);
                if let VReg::Virtual(id) = phi.dst {
                    phi_virtuals.insert(id);
                }
                for &(pred_id, src) in &phi.sources {
                    record_vreg(src, pred_id, &mut virtual_blocks, &mut pinned);
                    if let VReg::Virtual(id) = src {
                        phi_virtuals.insert(id);
                    }
                }
            }
            for op in &block.ops {
                for dst in op.kind.dests() {
                    record_vreg(dst, block.id, &mut virtual_blocks, &mut pinned);
                }
                for src in op.kind.source_vregs() {
                    record_vreg(src, block.id, &mut virtual_blocks, &mut pinned);
                }
            }
            term_vregs.clear();
            collect_terminator_vregs(&block.terminator, &mut term_vregs);
            for &vreg in &term_vregs {
                record_vreg(vreg, block.id, &mut virtual_blocks, &mut pinned);
            }
        }

        // Pin architectural registers without perturbing `callee_saved_used`
        // (existing frame-size calculations for non-spilling blocks stay exact).
        for phys in pinned {
            self.pinned_arch.insert(phys);
            if let Some(pos) = self.free_regs.iter().position(|&r| r == phys) {
                self.free_regs.remove(pos);
            }
        }

        let total_virtuals = virtual_blocks.len();
        let mut cross: Vec<VirtualId> = virtual_blocks
            .into_iter()
            .filter(|(id, single_block)| single_block.is_none() || phi_virtuals.contains(id))
            .map(|(id, _)| id)
            .collect();
        cross.sort_by_key(|id| id.0);
        // If total virtual pressure exceeds available non-pinned GPRs, keep up
        // to 3 scratch GPRs unallocated by cross-block virtuals so spilled
        // stack operands always have scratch registers without ever moving a
        // cross-block virtual's location mid-function.
        let scratch_reserve = if total_virtuals > self.free_regs.len() {
            3.min(self.free_regs.len())
        } else {
            0
        };
        for id in cross {
            self.cross_block_virtuals.insert(id);
            if self.free_regs.len() > scratch_reserve {
                self.alloc_vreg(VReg::Virtual(id))?;
            } else {
                let slot = self.alloc_stack_slot();
                self.vreg_locations.insert(id, RegLocation::Stack(slot));
            }
        }
        Ok(())
    }

    /// True if `vreg` is a cross-block or phi-participating virtual register.
    pub fn is_cross_block_virtual(&self, vreg: VReg) -> bool {
        matches!(vreg, VReg::Virtual(id) if self.cross_block_virtuals.contains(&id))
    }

    /// True if `phys` is pinned to a live architectural register in this function.
    pub fn is_pinned_arch(&self, phys: PhysReg) -> bool {
        self.pinned_arch.contains(&phys)
    }

    /// Keep a register that no value of the function uses out of the allocation.
    /// Returns false if it is not free.
    pub fn reserve_register(&mut self, phys: PhysReg) -> bool {
        let Some(position) = self.free_regs.iter().position(|&free| free == phys) else {
            return false;
        };
        self.free_regs.remove(position);
        self.pinned_arch.insert(phys)
    }

    /// Allocate (or reuse) an 8-byte stack slot for cycle-breaking phi copies.
    pub fn alloc_phi_scratch_slot(&mut self) -> i32 {
        if let Some(slot) = self.phi_scratch_slot {
            slot
        } else {
            let slot = self.alloc_stack_slot();
            self.phi_scratch_slot = Some(slot);
            slot
        }
    }

    /// Allocate (or reuse) a 64-byte stack slot for cycle-breaking vector phi copies.
    /// The returned negative `RBP` offset points to the lowest byte of `[rbp + slot .. rbp + slot + 64]`.
    pub fn alloc_vec_phi_scratch_slot(&mut self) -> i32 {
        if let Some(slot) = self.vec_phi_scratch_slot {
            slot
        } else {
            // `next_stack_slot + 8` is the exclusive upper bound of free stack
            // below all previously allocated slots.
            let slot = self.next_stack_slot + 8 - 64;
            self.next_stack_slot = slot - 8;
            self.spill_slots.push(slot);
            self.vec_phi_scratch_slot = Some(slot);
            slot
        }
    }

    /// Prepare for a new block
    pub fn begin_block(&mut self, block: &SmirBlock) {
        self.live_ranges = compute_live_ranges_fast(block);
        self.current_idx = 0;
    }

    /// Set current instruction index (for liveness tracking)
    pub fn set_current_idx(&mut self, idx: usize) {
        self.current_idx = idx;
        if self.vreg_locations.is_empty() {
            return;
        }

        // Free registers for block-local values that are no longer live.
        let mut to_free = Vec::new();
        for (&vid, &loc) in &self.vreg_locations {
            if self.cross_block_virtuals.contains(&vid) {
                continue;
            }
            if let Some(range) = self.live_ranges.get(&vid) {
                if range.end < idx {
                    if let RegLocation::Register(r) = loc {
                        to_free.push((vid, r));
                    }
                }
            }
        }

        for (vid, r) in to_free {
            self.vreg_locations.remove(&vid);
            self.free_reg(r);
        }
    }

    /// Allocate a register for a virtual register
    pub fn alloc_vreg(&mut self, vreg: VReg) -> Result<RegLocation, LowerError> {
        match vreg {
            VReg::Virtual(id) => {
                // Check if already allocated
                if let Some(&loc) = self.vreg_locations.get(&id) {
                    return Ok(loc);
                }

                // Try to allocate a physical register
                if let Some(reg) = self.alloc_phys_reg() {
                    let loc = RegLocation::Register(reg);
                    self.vreg_locations.insert(id, loc);
                    Ok(loc)
                } else {
                    // Need to spill - allocate stack slot
                    let slot = self.alloc_stack_slot();
                    let loc = RegLocation::Stack(slot);
                    self.vreg_locations.insert(id, loc);
                    Ok(loc)
                }
            }

            VReg::Arch(arch_reg) => {
                // Arch registers have fixed locations
                if let Some(&loc) = self.arch_locations.get(&arch_reg) {
                    return Ok(loc);
                }

                // Map to physical register if possible
                if let ArchReg::X86(x86_reg) = arch_reg {
                    if let Some(phys) = PhysReg::from_x86_reg(x86_reg) {
                        // Mark as used
                        self.use_phys_reg(phys);
                        let loc = RegLocation::Register(phys);
                        self.arch_locations.insert(arch_reg, loc);
                        return Ok(loc);
                    }
                    return Err(LowerError::UnsupportedOp {
                        op: format!("state-backed x86 register {x86_reg:?}"),
                    });
                }

                // Otherwise allocate normally
                if let Some(reg) = self.alloc_phys_reg() {
                    let loc = RegLocation::Register(reg);
                    self.arch_locations.insert(arch_reg, loc);
                    Ok(loc)
                } else {
                    let slot = self.alloc_stack_slot();
                    let loc = RegLocation::Stack(slot);
                    self.arch_locations.insert(arch_reg, loc);
                    Ok(loc)
                }
            }

            VReg::Imm(val) => Ok(RegLocation::Constant(val)),
        }
    }

    /// Get the location of a virtual register (must already be allocated)
    pub fn get_vreg_location(&self, vreg: VReg) -> Option<RegLocation> {
        match vreg {
            VReg::Virtual(id) => self.vreg_locations.get(&id).copied(),
            VReg::Arch(arch_reg) => self.arch_locations.get(&arch_reg).copied(),
            VReg::Imm(val) => Some(RegLocation::Constant(val)),
        }
    }

    /// Allocate a temporary register (caller must free it)
    pub fn alloc_temp(&mut self) -> Result<PhysReg, LowerError> {
        self.alloc_phys_reg()
            .ok_or_else(|| LowerError::RegisterAllocationFailed {
                reason: "no free registers for temporary".to_string(),
            })
    }

    /// Try to allocate a temporary register without spilling, excluding `locked`.
    pub fn try_alloc_temp_excluding(&mut self, locked: &[PhysReg]) -> Option<PhysReg> {
        self.alloc_phys_reg_excluding(locked)
    }

    /// Free a temporary register
    pub fn free_temp(&mut self, reg: PhysReg) {
        self.free_reg(reg);
    }

    /// Allocate a scratch register not in `locked` and never aliasing a pinned
    /// architectural register. If no free register exists, spills the virtual
    /// register with the furthest live-range end and returns
    /// `(reg, Some(spill_slot))` so the caller emits `mov [rbp + slot], reg`
    /// before overwriting `reg`.
    pub fn alloc_scratch_excluding(
        &mut self,
        locked: &[PhysReg],
    ) -> Result<(PhysReg, Option<i32>), LowerError> {
        if let Some(reg) = self.alloc_phys_reg_excluding(locked) {
            return Ok((reg, None));
        }

        // Select a spill victim among non-locked, non-pinned, block-local
        // virtuals (never move cross-block virtuals mid-function because
        // loop headers and predecessors depend on their fixed locations).
        let victim = self
            .vreg_locations
            .iter()
            .filter_map(|(&vid, &loc)| {
                let RegLocation::Register(reg) = loc else {
                    return None;
                };
                if locked.contains(&reg)
                    || self.pinned_arch.contains(&reg)
                    || self.cross_block_virtuals.contains(&vid)
                {
                    return None;
                }
                let end = self.live_ranges.get(&vid).map_or(usize::MAX, |r| r.end);
                Some((end, vid.0, vid, reg))
            })
            .max_by_key(|&(end, id_key, _, _)| (end, id_key));

        let Some((_, _, vid, reg)) = victim else {
            return Err(LowerError::RegisterAllocationFailed {
                reason: "no free or spillable register available without clobbering pinned or cross-block registers".to_string(),
            });
        };

        let slot = self.alloc_stack_slot();
        self.vreg_locations.insert(vid, RegLocation::Stack(slot));
        self.used_regs.insert(reg);
        Ok((reg, Some(slot)))
    }

    /// Get a scratch register (spill if needed)
    pub fn get_scratch(&mut self) -> Result<PhysReg, LowerError> {
        self.alloc_scratch_excluding(&[]).map(|(reg, _)| reg)
    }

    /// Spill a register to stack
    pub fn spill_reg(&mut self, reg: PhysReg) -> Result<i32, LowerError> {
        if self.pinned_arch.contains(&reg) {
            return Err(LowerError::RegisterAllocationFailed {
                reason: format!("cannot spill pinned architectural register {reg:?}"),
            });
        }
        // Find which vreg is in this register
        let mut vreg_to_spill = None;
        for (&vid, &loc) in &self.vreg_locations {
            if loc == RegLocation::Register(reg) {
                vreg_to_spill = Some(vid);
                break;
            }
        }

        if let Some(vid) = vreg_to_spill {
            let slot = self.alloc_stack_slot();
            self.vreg_locations.insert(vid, RegLocation::Stack(slot));
            self.free_reg(reg);
            Ok(slot)
        } else {
            // Register wasn't holding a vreg, just mark it free
            self.free_reg(reg);
            Ok(0) // No actual spill needed
        }
    }

    /// Allocate a physical register from the free list
    fn alloc_phys_reg(&mut self) -> Option<PhysReg> {
        self.alloc_phys_reg_excluding(&[])
    }

    fn alloc_phys_reg_excluding(&mut self, locked: &[PhysReg]) -> Option<PhysReg> {
        // Prefer caller-saved registers first
        for &reg in &PhysReg::CALLER_SAVED {
            if locked.contains(&reg) || self.pinned_arch.contains(&reg) {
                continue;
            }
            if let Some(pos) = self.free_regs.iter().position(|&r| r == reg) {
                self.free_regs.remove(pos);
                self.used_regs.insert(reg);
                return Some(reg);
            }
        }

        // Then try callee-saved
        for pos in (0..self.free_regs.len()).rev() {
            let reg = self.free_regs[pos];
            if locked.contains(&reg) || self.pinned_arch.contains(&reg) {
                continue;
            }
            self.free_regs.remove(pos);
            self.used_regs.insert(reg);

            // Track callee-saved usage
            if PhysReg::CALLEE_SAVED.contains(&reg) && !self.callee_saved_used.contains(&reg) {
                self.callee_saved_used.push(reg);
            }

            return Some(reg);
        }

        None
    }

    /// Mark a physical register as used (for fixed register constraints)
    fn use_phys_reg(&mut self, reg: PhysReg) {
        if let Some(pos) = self.free_regs.iter().position(|&r| r == reg) {
            self.free_regs.remove(pos);
        }
        self.used_regs.insert(reg);

        if PhysReg::CALLEE_SAVED.contains(&reg) && !self.callee_saved_used.contains(&reg) {
            self.callee_saved_used.push(reg);
        }
    }

    /// Free a physical register
    fn free_reg(&mut self, reg: PhysReg) {
        if self.pinned_arch.contains(&reg) {
            return;
        }
        if self.used_regs.remove(&reg) && PhysReg::ALLOCATABLE.contains(&reg) {
            self.free_regs.push(reg);
        }
    }

    /// Allocate a stack slot
    pub fn alloc_stack_slot(&mut self) -> i32 {
        let slot = self.next_stack_slot;
        self.next_stack_slot -= 8; // 8-byte slots
        self.spill_slots.push(slot);
        slot
    }

    /// Get total stack space needed for spills
    pub fn spill_stack_size(&self) -> usize {
        (-self.next_stack_slot - 8).max(0) as usize
    }

    /// Get callee-saved registers that were used
    pub fn callee_saved_used(&self) -> &[PhysReg] {
        &self.callee_saved_used
    }

    /// Total stack frame size (spills + callee-saved)
    pub fn frame_size(&self) -> usize {
        let spill_size = self.spill_stack_size();
        let save_size = self.callee_saved_used.len() * 8;
        // Round up to 16-byte alignment
        let total = spill_size + save_size;
        (total + 15) & !15
    }

    /// Reset allocator state for a new function
    pub fn reset(&mut self) {
        self.vreg_locations.clear();
        self.arch_locations.clear();
        self.pinned_arch.clear();
        self.cross_block_virtuals.clear();
        self.phi_scratch_slot = None;
        self.vec_phi_scratch_slot = None;
        self.free_regs = PhysReg::ALLOCATABLE.into_iter().collect();
        self.used_regs.clear();
        self.callee_saved_used.clear();
        self.next_stack_slot = -8;
        self.spill_slots.clear();
        self.local_slots.clear();
        self.live_ranges.clear();
        self.current_idx = 0;
    }
}

impl Default for RegAlloc {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phys_reg_encoding() {
        assert_eq!(PhysReg::Rax.encoding(), 0);
        assert_eq!(PhysReg::Rcx.encoding(), 1);
        assert_eq!(PhysReg::R8.encoding(), 8);
        assert_eq!(PhysReg::R15.encoding(), 15);
        assert_eq!(PhysReg::Mm(7).encoding(), 7);

        assert!(!PhysReg::Rax.is_extended());
        assert!(PhysReg::R8.is_extended());
        assert!(PhysReg::Mm(0).is_mmx());
        assert!(!PhysReg::Mm(0).is_vec());
        assert_eq!(PhysReg::from_x86_reg(X86Reg::Mm(6)), Some(PhysReg::Mm(6)));
        assert_eq!(PhysReg::Mm(6).to_x86_reg(), X86Reg::Mm(6));
    }

    #[test]
    fn test_reg_alloc_basic() {
        let mut alloc = RegAlloc::new();

        let v0 = VReg::Virtual(VirtualId(0));
        let v1 = VReg::Virtual(VirtualId(1));

        let loc0 = alloc.alloc_vreg(v0).unwrap();
        let loc1 = alloc.alloc_vreg(v1).unwrap();

        assert!(loc0.is_register());
        assert!(loc1.is_register());
        assert_ne!(loc0, loc1);

        // Same vreg should return same location
        let loc0_again = alloc.alloc_vreg(v0).unwrap();
        assert_eq!(loc0, loc0_again);
    }

    #[test]
    fn test_reg_alloc_immediate() {
        let alloc = RegAlloc::new();

        let imm = VReg::Imm(42);
        let loc = alloc.get_vreg_location(imm).unwrap();

        assert_eq!(loc, RegLocation::Constant(42));
    }

    #[test]
    fn test_reg_alloc_spill() {
        let mut alloc = RegAlloc::new();

        // Allocate all available registers
        for i in 0..PhysReg::ALLOCATABLE.len() {
            let vreg = VReg::Virtual(VirtualId(i as u32));
            let loc = alloc.alloc_vreg(vreg).unwrap();
            assert!(loc.is_register());
        }

        // Next allocation should spill to stack
        let vreg = VReg::Virtual(VirtualId(100));
        let loc = alloc.alloc_vreg(vreg).unwrap();
        assert!(loc.is_stack());
    }

    #[test]
    fn test_reg_alloc_temp() {
        let mut alloc = RegAlloc::new();

        let temp = alloc.alloc_temp().unwrap();
        assert!(PhysReg::ALLOCATABLE.contains(&temp));

        alloc.free_temp(temp);

        // Should be able to allocate again
        let temp2 = alloc.alloc_temp().unwrap();
        assert_eq!(temp, temp2);
    }

    #[test]
    fn test_frame_size() {
        let mut alloc = RegAlloc::new();

        // Force some spills
        for i in 0..20 {
            let vreg = VReg::Virtual(VirtualId(i));
            alloc.alloc_vreg(vreg).unwrap();
        }

        let frame_size = alloc.frame_size();
        assert!(frame_size > 0);
        assert_eq!(frame_size % 16, 0); // Must be 16-byte aligned
    }

    #[test]
    fn live_ranges_span_phis_and_terminators_and_pin_arch_regs() {
        use crate::ir::ops::OpKind;
        use crate::ir::types::{FunctionId, OpWidth, SrcOperand};
        use crate::ir::{FunctionBuilder, PhiNode, Terminator};

        let mut b = FunctionBuilder::new(FunctionId(99), 0x1000);
        let entry = b.current_block();
        let target = b.create_block(0x1010);
        let v_phi = b.alloc_vreg();
        let v_idx = b.alloc_vreg();
        b.push_op(
            0x1000,
            OpKind::Mov {
                dst: v_idx,
                src: SrcOperand::Reg(VReg::Arch(ArchReg::X86(X86Reg::Rax))),
                width: OpWidth::W64,
            },
        );
        b.push_op(0x1004, OpKind::Nop);
        b.set_terminator(Terminator::Switch {
            index: v_idx,
            targets: vec![target],
            default: target,
        });
        b.switch_to_block(target);
        b.set_terminator(Terminator::Return { values: Vec::new() });
        let mut func = b.finish();
        func.get_block_mut(target).unwrap().phis.push(PhiNode {
            dst: v_phi,
            sources: vec![(entry, v_idx)],
        });

        let ranges = compute_live_ranges(&func.blocks[0]);
        let VReg::Virtual(idx_id) = v_idx else {
            unreachable!()
        };
        // Live from op 0 all the way through terminator at index block.ops.len() == 2!
        assert_eq!(ranges[&idx_id].start, 0);
        assert_eq!(ranges[&idx_id].end, 2);

        let mut alloc = RegAlloc::new();
        alloc
            .prepare_function(&func, &HashMap::new())
            .expect("prepare_function");
        assert!(alloc.is_pinned_arch(PhysReg::Rax));
        // Virtual must NEVER be assigned the pinned architectural register RAX!
        assert_ne!(
            alloc.get_vreg_location(v_idx),
            Some(RegLocation::Register(PhysReg::Rax))
        );
        assert_ne!(
            alloc.get_vreg_location(v_phi),
            Some(RegLocation::Register(PhysReg::Rax))
        );
        assert!(alloc.is_cross_block_virtual(v_idx));
        assert!(alloc.is_cross_block_virtual(v_phi));
    }
}
