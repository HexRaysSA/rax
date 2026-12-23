//! Inline 1024-entry direct-mapped fast-TLB probe with deferred cold helper
//! slow paths for `Aarch64X86_64Lowerer`.
//!
//! Fast path for plain-RAM aligned/unaligned single-page loads and stores:
//! - Guest virtual address is already in `ADDR` (`RSI`).
//! - For stores, value is already in `HI` (`RDX`), and the second value of a
//!   pair is in `RHS` (`RCX`).
//! - Probe uses only `B0` (`R8`), `B1` (`R9`), `B2` (`R10`) and host `RFLAGS`
//!   (guest `NZCV` lives in `[STATE + A64_NZCV_OFFSET]`), leaving `ADDR`, `HI`
//!   and `RHS` intact for both the fast access and the cold helper slow path.
//! - One probe covers both halves of a register pair. A pair that crosses a
//!   page takes the slow path, whose helper checks each page.
//! - On miss (cross-page, null TLB pointer, or tag mismatch), jumps to a cold
//!   deferred stub emitted at the tail of `lower_function` that invokes the
//!   checked MMU helper, which translates, accesses, and populates the fast TLB
//!   entry for subsequent iterations.
//!
//! `vector_memory` emits the accesses to V registers.

use crate::abi::aarch64::{A64_FAST_TLB_MASK, Aarch64GuestRegs};
use crate::ir::types::{DispSize, OpWidth};
use crate::lower::LowerError;
use crate::lower::x86_64::{X86Cond, X86Emitter};

use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, B1, B2, HI, RHS, STATE};

/// The checked callback that completes an access after a fast-TLB miss.
#[derive(Clone, Copy, Debug)]
pub(super) enum SlowAccess {
    /// Load into `ACC`.
    Load { signed: bool },
    /// Store `HI`.
    Store,
    /// Load into `ACC` and `HI`.
    LoadPair,
    /// Store `HI` and `RHS`.
    StorePair,
    /// The callback writes the V slot.
    VectorLoad { dst: u8 },
    /// The callback reads the V slot.
    VectorStore { src: u8 },
    /// The callback writes both V slots.
    VectorLoadPair { dsts: [u8; 2] },
    /// The callback reads both V slots.
    VectorStorePair { srcs: [u8; 2] },
}

/// One deferred out-of-line slow path for a fast-TLB memory load or store.
pub(super) struct DeferredA64X86SlowPath {
    /// Rel32 branch patch offsets in the hot path that jump to this slow stub.
    pub miss_jumps: Vec<usize>,
    /// Hot-path offset to jump back to after the slow helper succeeds.
    pub resume_offset: usize,
    pub guest_pc: u64,
    /// Bytes of one register, also for a pair.
    pub size: i64,
    pub access: SlowAccess,
}

impl Aarch64X86_64Lowerer {
    /// Enable inline 1024-entry read/write fast-TLB probing for loads, stores,
    /// and register pairs. Safe even if `read_tlb_ptr`/`write_tlb_ptr` is null
    /// at runtime (falls through to the cold MMU helper).
    pub fn set_fast_tlb(&mut self, enable: bool) {
        self.fast_tlb_enabled = enable;
    }

    /// Emit the common fast-TLB tag check for `size` bytes at `ADDR` (`RSI`),
    /// leaving the host pointer in `B2` and returning the miss jumps. Preserves
    /// `ADDR` (`RSI`), `HI` (`RDX`), and `RHS` (`RCX`).
    pub(super) fn emit_fast_tlb_probe(&mut self, size: i64, is_store: bool) -> Vec<usize> {
        let mut misses = Vec::with_capacity(3);
        let tlb_ptr_off = if is_store {
            Aarch64GuestRegs::WRITE_TLB_PTR_OFFSET
        } else {
            Aarch64GuestRegs::READ_TLB_PTR_OFFSET
        };

        // 1. Cross-page guard (only needed when size > 1).
        if size > 1 {
            {
                let mut e = X86Emitter::new(&mut self.code);
                e.emit_mov_rr(B0, ADDR, OpWidth::W32);
                e.emit_and_ri(B0, 0xfff, OpWidth::W32);
                e.emit_cmp_ri(B0, 4096 - size, OpWidth::W32);
            }
            misses.push(self.emit_jcc_placeholder(X86Cond::A));
        }

        // 2. Load TLB table base pointer; bail to slow path if null.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B1, STATE, tlb_ptr_off, OpWidth::W64);
            e.emit_test_rr(B1, B1, OpWidth::W64);
        }
        misses.push(self.emit_jcc_placeholder(X86Cond::E));

        // 3. Direct-mapped lookup:
        //    slot = ((ADDR >> 12) & MASK) * 16
        //    vpage_tag = ADDR & !0xFFF
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rr(B2, ADDR, OpWidth::W64);
            e.emit_shr_ri(B2, 12, OpWidth::W64);
            e.emit_and_ri(B2, A64_FAST_TLB_MASK as i64, OpWidth::W32);
            e.emit_shl_ri(B2, 4, OpWidth::W64);
            e.emit_add_rr(B1, B2, OpWidth::W64);
            e.emit_mov_rr(B0, ADDR, OpWidth::W64);
            e.emit_and_ri(B0, -4096, OpWidth::W64);
            // B2 = entry.vpage_tag ([B1 + 0]); compare with B0 (ADDR & !0xFFF).
            e.emit_mov_rm(B2, B1, 0, OpWidth::W64);
            e.emit_cmp_rr(B2, B0, OpWidth::W64);
        }
        misses.push(self.emit_jcc_placeholder(X86Cond::Ne));

        // 4. Hit! host_ptr = entry.host_addend + ADDR.
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B2, B1, 8, OpWidth::W64);
            e.emit_add_rr(B2, ADDR, OpWidth::W64);
        }
        misses
    }

    /// Emit fast-TLB scalar load from `ADDR` (`RSI`) into `ACC` (`RAX`),
    /// queuing a cold helper slow path on miss.
    pub(super) fn emit_fast_tlb_mem_load(&mut self, guest_pc: u64, size: i64, signed: bool) {
        let misses = self.emit_fast_tlb_probe(size, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            match (size, signed) {
                (1, false) => {
                    e.emit_movzx_rm_disp(ACC, B2, 0, DispSize::Auto, OpWidth::W8, OpWidth::W64)
                }
                (1, true) => {
                    e.emit_movsx_rm_disp(ACC, B2, 0, DispSize::Auto, OpWidth::W8, OpWidth::W64)
                }
                (2, false) => {
                    e.emit_movzx_rm_disp(ACC, B2, 0, DispSize::Auto, OpWidth::W16, OpWidth::W64)
                }
                (2, true) => {
                    e.emit_movsx_rm_disp(ACC, B2, 0, DispSize::Auto, OpWidth::W16, OpWidth::W64)
                }
                (4, false) => e.emit_mov_rm(ACC, B2, 0, OpWidth::W32),
                (4, true) => {
                    e.emit_movsx_rm_disp(ACC, B2, 0, DispSize::Auto, OpWidth::W32, OpWidth::W64)
                }
                (8, _) => e.emit_mov_rm(ACC, B2, 0, OpWidth::W64),
                _ => unreachable!("scalar_mem_width validates 1|2|4|8"),
            }
        }
        let resume_offset = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64X86SlowPath {
            miss_jumps: misses,
            resume_offset,
            guest_pc,
            size,
            access: SlowAccess::Load { signed },
        });
    }

    /// Emit fast-TLB scalar store of `HI` (`RDX`) to `ADDR` (`RSI`),
    /// queuing a cold helper slow path on miss.
    pub(super) fn emit_fast_tlb_mem_store(&mut self, guest_pc: u64, size: i64) {
        let misses = self.emit_fast_tlb_probe(size, true);
        {
            let mut e = X86Emitter::new(&mut self.code);
            let width = match size {
                1 => OpWidth::W8,
                2 => OpWidth::W16,
                4 => OpWidth::W32,
                8 => OpWidth::W64,
                _ => unreachable!("scalar_mem_width validates 1|2|4|8"),
            };
            e.emit_mov_mr(B2, 0, HI, width);
        }
        let resume_offset = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64X86SlowPath {
            miss_jumps: misses,
            resume_offset,
            guest_pc,
            size,
            access: SlowAccess::Store,
        });
    }

    fn pair_register_width(size: i64) -> OpWidth {
        if size == 4 {
            OpWidth::W32
        } else {
            OpWidth::W64
        }
    }

    /// Emit a fast-TLB load of two zero-extended 4- or 8-byte registers from
    /// `ADDR` (`RSI`) into `ACC` (`RAX`) and `HI` (`RDX`), queuing a cold
    /// helper slow path on miss.
    pub(super) fn emit_fast_tlb_pair_load(&mut self, guest_pc: u64, size: i64) {
        let miss_jumps = self.emit_fast_tlb_probe(2 * size, false);
        {
            let width = Self::pair_register_width(size);
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(ACC, B2, 0, width);
            e.emit_mov_rm(HI, B2, size as i32, width);
        }
        let resume_offset = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64X86SlowPath {
            miss_jumps,
            resume_offset,
            guest_pc,
            size,
            access: SlowAccess::LoadPair,
        });
    }

    /// Emit a fast-TLB store of the low `size` bytes of `HI` (`RDX`) and `RHS`
    /// (`RCX`) to `ADDR` (`RSI`), queuing a cold helper slow path on miss.
    pub(super) fn emit_fast_tlb_pair_store(&mut self, guest_pc: u64, size: i64) {
        let miss_jumps = self.emit_fast_tlb_probe(2 * size, true);
        {
            let width = Self::pair_register_width(size);
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_mr(B2, 0, HI, width);
            e.emit_mov_mr(B2, size as i32, RHS, width);
        }
        let resume_offset = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64X86SlowPath {
            miss_jumps,
            resume_offset,
            guest_pc,
            size,
            access: SlowAccess::StorePair,
        });
    }

    /// Emit all queued deferred fast-TLB slow paths at the tail of the compiled
    /// function and patch their miss branches and resume jumps.
    pub(super) fn emit_deferred_mem_slow_paths(&mut self) -> Result<(), LowerError> {
        let stubs = std::mem::take(&mut self.deferred_mem_slow_paths);
        for stub in stubs {
            for miss in stub.miss_jumps {
                self.patch_rel32_to_current(miss)?;
            }
            let (guest_pc, size) = (stub.guest_pc, stub.size);
            match stub.access {
                SlowAccess::Load { signed } => {
                    self.emit_checked_mem_load(guest_pc, size, signed)?
                }
                SlowAccess::Store => self.emit_checked_mem_store(guest_pc, size)?,
                SlowAccess::LoadPair => self.emit_checked_pair_load(guest_pc, size)?,
                SlowAccess::StorePair => self.emit_checked_pair_store(guest_pc, size)?,
                SlowAccess::VectorLoad { dst } => {
                    self.emit_checked_vector_load(guest_pc, dst, size)?
                }
                SlowAccess::VectorStore { src } => {
                    self.emit_checked_vector_store(guest_pc, src, size)?
                }
                SlowAccess::VectorLoadPair { dsts } => {
                    self.emit_checked_vector_pair_load(guest_pc, dsts, size)?
                }
                SlowAccess::VectorStorePair { srcs } => {
                    self.emit_checked_vector_pair_store(guest_pc, srcs, size)?
                }
            }
            let jmp_off = self.emit_jmp_placeholder();
            let rel = stub.resume_offset as i64 - jmp_off as i64 - 4;
            if rel < i32::MIN as i64 || rel > i32::MAX as i64 {
                return Err(LowerError::RelocationOutOfRange {
                    offset: jmp_off,
                    target: stub.resume_offset,
                });
            }
            self.code.patch_i32(jmp_off, rel as i32);
        }
        Ok(())
    }
}
