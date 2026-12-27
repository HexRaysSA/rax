//! Inline direct-mapped JIT fast-TLB path for scalar guest memory ops.
//!
//! When executing guest regions with `GuestRegs::jit_read_tlb` /
//! `GuestRegs::jit_write_tlb` armed by the runtime, single-page plain-RAM loads
//! and stores probe the 1024-entry direct-mapped fast-TLB inline using only 3
//! scratch registers (`RAX`, `RSI`, `RDI`) and `RFLAGS`, completely bypassing
//! the 14-GPR spill, C helper call, MMU translation, and 14-GPR reload on hit.
//!
//! An offset with a 16-bit or 32-bit address size wraps before the segment base
//! is added. Outside 64-bit mode the linear address then wraps at 4 GiB.
//!
//! A page-crossing access, non-canonical address, code-page store, MMIO page, or
//! TLB miss restores `RFLAGS`, `RDI`, `RSI`, `RAX` untouched and falls straight
//! into the exact helper-backed slow path. The runtime disables the lookup with
//! a table in which every address misses (`x86_disabled_tlb`).

use super::super::{X86_64Lowerer, X86Emitter};
use super::memory_address::x86_guest_segment_base_offset;
use crate::regalloc::PhysReg;
use crate::{
    LowerError, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET, X86_STATE_PTR_AT_RBP,
};
use rax_smir::ir::types::{Address, DispSize, MemWidth, OpWidth, SignExtend};

/// Patch information returned by [`X86_64Lowerer::emit_jit_mem_fast_tlb`].
pub(super) enum FastTlbPatch {
    /// Slow path is emitted inline immediately following; caller patches the
    /// `jmp rel32` at this offset to the `.done` label after the slow path.
    InlineDoneJmp(usize),
    /// Slow path is deferred to the cold tail of `lower_function`; fast path
    /// falls straight through with zero taken jump.
    Deferred {
        /// `rel32` field of the jump to the slow path.
        miss: usize,
        /// Hot code behind a load that has left its value in RAX.
        value_pos: Option<usize>,
        /// Hot code that releases the frame of the probe.
        release_pos: usize,
        resume_pos: usize,
        use_lahf: bool,
    },
}

/// Deferred cold helper-backed slow path for a scalar fast-TLB memory access.
pub(in super::super) struct DeferredMemSlowPath {
    pub(super) miss: usize,
    pub(super) value_pos: Option<usize>,
    pub(super) release_pos: usize,
    pub(super) resume_pos: usize,
    pub(super) use_lahf: bool,
    pub(super) guest_pc: u64,
    /// Completed instructions in front of the access that no code has counted.
    pub(super) retired: i32,
    pub(super) is_load: bool,
    pub(super) load_dst_enc: Option<u8>,
    pub(super) load_stack_dst: Option<i32>,
    pub(super) store_src_enc: Option<u8>,
    pub(super) store_src_imm: Option<i64>,
    pub(super) store_stack_src: Option<i32>,
    pub(super) addr: Address,
    pub(super) mem_width: MemWidth,
    pub(super) sign: SignExtend,
    pub(super) size: i32,
    pub(super) signed: i32,
    pub(super) fault_stack_cleanup: i32,
    pub(super) linear_offset: i32,
    pub(super) zero_extend_stack_store: bool,
}

/// Pre-validated addressing shape eligible for the inline fast-TLB path.
pub(super) enum FastTlbAddr {
    Direct(u8),
    BaseOffset(u8, i64),
    BaseIndexScale {
        base: Option<u8>,
        index: u8,
        shift: u8,
        disp: i64,
    },
    Absolute(u64),
    SegmentRel {
        seg_off: i32,
        base: Option<u8>,
        index: Option<u8>,
        shift: u8,
        disp: i64,
    },
    /// Offset with a 32-bit or 16-bit address size, and a segment base that is
    /// added behind the wrap.
    Narrow {
        seg_off: Option<i32>,
        base: Option<u8>,
        index: Option<(u8, u8)>,
        disp: u32,
        bits: NarrowOffset,
    },
}

/// `segment base + (base + (index << shift) + displacement)`, in which `bits` is
/// the size of the offset if it is below 64 bits.
pub(super) struct AddressParts {
    /// Offset of the segment base in the state.
    pub(super) segment: Option<i32>,
    pub(super) base: Option<u8>,
    /// Register and shift.
    pub(super) index: Option<(u8, u8)>,
    pub(super) displacement: i64,
    pub(super) bits: Option<NarrowOffset>,
}

impl FastTlbAddr {
    pub(super) fn parts(&self) -> AddressParts {
        let (segment, base, index, displacement, bits) = match *self {
            Self::Direct(base) => (None, Some(base), None, 0, None),
            Self::BaseOffset(base, offset) => (None, Some(base), None, offset, None),
            Self::BaseIndexScale {
                base,
                index,
                shift,
                disp,
            } => (None, base, Some((index, shift)), disp, None),
            Self::Absolute(address) => (None, None, None, address as i64, None),
            Self::SegmentRel {
                seg_off,
                base,
                index,
                shift,
                disp,
            } => {
                let index = index.map(|index| (index, shift));
                (Some(seg_off), base, index, disp, None)
            }
            Self::Narrow {
                seg_off,
                base,
                index,
                disp,
                bits,
            } => (seg_off, base, index, i64::from(disp as i32), Some(bits)),
        };
        AddressParts {
            segment,
            base,
            index,
            displacement,
            bits,
        }
    }
}

/// Address size of an offset below 64 bits.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum NarrowOffset {
    Bits16,
    Bits32,
}

/// Whether the host x86-64 CPU supports 64-bit `LAHF`/`SAHF` (`CPUID.80000001H:ECX[0]`),
/// letting the fast-TLB save/restore all 6 status flags in ~4 cycles instead of
/// `PUSHFQ`/`POPFQ`'s ~25-cycle microcoded round-trip.
#[inline]
pub(in super::super) fn host_supports_lahf_lm() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static SUPPORTED: OnceLock<bool> = OnceLock::new();
        *SUPPORTED.get_or_init(|| {
            // SAFETY: `CPUID` is always present on x86-64 hosts; check the
            // maximum extended leaf before querying leaf 0x8000_0001 ECX[0].
            unsafe {
                let max_ext = std::arch::x86_64::__cpuid(0x8000_0000).eax;
                max_ext >= 0x8000_0001 && (std::arch::x86_64::__cpuid(0x8000_0001).ecx & 1) != 0
            }
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Map a live hardware-resident guest GPR encoding (excluding the 3 saved
/// scratch registers `RAX=0`, `RSI=6`, `RDI=7` and state-backed `RSP=4`,
/// `RBP=5`, `R16..=R31`) to its host [`PhysReg`].
#[inline]
pub(super) fn fast_tlb_live_phys_reg(enc: u8) -> Option<PhysReg> {
    match enc {
        1 => Some(PhysReg::Rcx),
        2 => Some(PhysReg::Rdx),
        3 => Some(PhysReg::Rbx),
        8 => Some(PhysReg::R8),
        9 => Some(PhysReg::R9),
        10 => Some(PhysReg::R10),
        11 => Some(PhysReg::R11),
        12 => Some(PhysReg::R12),
        13 => Some(PhysReg::R13),
        14 => Some(PhysReg::R14),
        15 => Some(PhysReg::R15),
        _ => None,
    }
}

impl X86_64Lowerer {
    pub(super) fn classify_fast_tlb_addr(&self, addr: &Address) -> Option<FastTlbAddr> {
        match addr {
            Address::Direct(b) => Some(FastTlbAddr::Direct(self.jit_arch_enc(*b).ok()?)),
            Address::BaseOffset { base, offset, .. } => Some(FastTlbAddr::BaseOffset(
                self.jit_arch_enc(*base).ok()?,
                *offset,
            )),
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => {
                if !matches!(*scale, 1 | 2 | 4 | 8) {
                    return None;
                }
                let base_enc = match base {
                    Some(b) => Some(self.jit_arch_enc(*b).ok()?),
                    None => None,
                };
                let index_enc = self.jit_arch_enc(*index).ok()?;
                Some(FastTlbAddr::BaseIndexScale {
                    base: base_enc,
                    index: index_enc,
                    shift: (*scale as u32).trailing_zeros() as u8,
                    disp: i64::from(*disp),
                })
            }
            Address::Absolute(a) => Some(FastTlbAddr::Absolute(*a)),
            Address::PcRel {
                offset,
                base: Some(b),
                ..
            } => Some(FastTlbAddr::Absolute(b.wrapping_add(*offset as u64))),
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => {
                let seg_off = x86_guest_segment_base_offset(*segment)?;
                if index.is_some() && !matches!(*scale, 1 | 2 | 4 | 8) {
                    return None;
                }
                let base_enc = match base {
                    Some(b) => Some(self.jit_arch_enc(*b).ok()?),
                    None => None,
                };
                let index_enc = match index {
                    Some(i) => Some(self.jit_arch_enc(*i).ok()?),
                    None => None,
                };
                Some(FastTlbAddr::SegmentRel {
                    seg_off,
                    base: base_enc,
                    index: index_enc,
                    shift: if index_enc.is_some() {
                        (*scale as u32).trailing_zeros() as u8
                    } else {
                        0
                    },
                    disp: *disp,
                })
            }
            Address::X86Addr32(inner) => self.classify_narrow_addr(inner, NarrowOffset::Bits32),
            Address::X86Addr16(inner) => self.classify_narrow_addr(inner, NarrowOffset::Bits16),
            _ => None,
        }
    }

    /// Operands of the offset inside an address with an explicit address size.
    fn classify_narrow_addr(&self, addr: &Address, bits: NarrowOffset) -> Option<FastTlbAddr> {
        let (segment, base, index, scale, disp) = match addr {
            Address::Direct(base) => (None, Some(*base), None, 1, 0),
            Address::BaseOffset { base, offset, .. } => (None, Some(*base), None, 1, *offset),
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => (None, *base, Some(*index), *scale, i64::from(*disp)),
            Address::Absolute(offset) => (None, None, None, 1, *offset as i64),
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => (Some(*segment), *base, *index, *scale, *disp),
            _ => return None,
        };
        let seg_off = match segment {
            Some(segment) => Some(x86_guest_segment_base_offset(segment)?),
            None => None,
        };
        let base = match base {
            Some(base) => Some(self.jit_arch_enc(base).ok()?),
            None => None,
        };
        let index = match index {
            Some(_) if !matches!(scale, 1 | 2 | 4 | 8) => return None,
            Some(index) => Some((self.jit_arch_enc(index).ok()?, scale.trailing_zeros() as u8)),
            None => None,
        };
        Some(FastTlbAddr::Narrow {
            seg_off,
            base,
            index,
            disp: disp as u32,
            bits,
        })
    }

    /// Compute a [`FastTlbAddr::Narrow`] address into RSI with RDI as scratch.
    /// RAX holds the state pointer.
    fn emit_fast_tlb_narrow_address(
        &mut self,
        seg_off: Option<i32>,
        base: Option<u8>,
        index: Option<(u8, u8)>,
        disp: u32,
        bits: NarrowOffset,
    ) {
        match base {
            Some(base) => self.emit_fast_tlb_read_guest_gpr(PhysReg::Rsi, base, PhysReg::Rax),
            None => self.code.emit_bytes(&[0x31, 0xF6]), // xor esi, esi
        }
        // The upper half of a register does not take part, and each of the
        // 32-bit operations clears the upper half of its result.
        self.code.emit_bytes(&[0x89, 0xF6]); // mov esi, esi
        if let Some((index, shift)) = index {
            self.emit_fast_tlb_read_guest_gpr(PhysReg::Rdi, index, PhysReg::Rax);
            if shift > 0 {
                self.code.emit_bytes(&[0xC1, 0xE7, shift]); // shl edi, shift
            }
            self.code.emit_bytes(&[0x01, 0xFE]); // add esi, edi
        }
        if disp != 0 {
            self.code.emit_bytes(&[0x81, 0xC6]); // add esi, disp
            self.code.emit_u32(disp);
        }
        if bits == NarrowOffset::Bits16 {
            self.code.emit_bytes(&[0x0F, 0xB7, 0xF6]); // movzx esi, si
        }
        if let Some(seg_off) = seg_off {
            self.code.emit_bytes(&[0x48, 0x03, 0xB0]); // add rsi, [rax + seg_off]
            self.code.emit_u32(seg_off as u32);
        }
    }

    /// Read guest GPR `enc` into `dst` (`Rsi`, `Rdi`, or `Rax`) while inside
    /// the fast-TLB frame (`[rsp+24]=RAX, [rsp+16]=RSI, [rsp+8]=RDI`, and
    /// `state_base` holds `&GuestRegs`).
    pub(super) fn emit_fast_tlb_read_guest_gpr(
        &mut self,
        dst: PhysReg,
        enc: u8,
        state_base: PhysReg,
    ) {
        match enc {
            0 => {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(dst, PhysReg::Rsp, 24, OpWidth::W64);
            }
            6 => {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(dst, PhysReg::Rsp, 16, OpWidth::W64);
            }
            7 => {
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rm(dst, PhysReg::Rsp, 8, OpWidth::W64);
            }
            4 | 5 | 16..=31 => {
                self.emit_struct_mov(state_base, dst.encoding(), (enc as i32) * 8, false);
            }
            _ => {
                let src =
                    fast_tlb_live_phys_reg(enc).expect("validated architectural x86 GPR encoding");
                let mut emitter = X86Emitter::new(&mut self.code);
                emitter.emit_mov_rr(dst, src, OpWidth::W64);
            }
        }
    }

    /// Write `src` into the guest GPR `enc`, inside the same frame and with the
    /// same operands as [`Self::emit_fast_tlb_read_guest_gpr`].
    pub(super) fn emit_fast_tlb_write_guest_gpr(
        &mut self,
        enc: u8,
        src: PhysReg,
        state_base: PhysReg,
    ) {
        let (rsp, rbp) = (PhysReg::Rsp, PhysReg::Rbp);
        let mut emitter = X86Emitter::new(&mut self.code);
        match enc {
            0 => emitter.emit_mov_mr(rsp, 24, src, OpWidth::W64),
            6 => emitter.emit_mov_mr(rsp, 16, src, OpWidth::W64),
            7 => emitter.emit_mov_mr(rsp, 8, src, OpWidth::W64),
            4 | 5 | 16..=31 => {
                emitter.emit_mov_mr(state_base, i32::from(enc) * 8, src, OpWidth::W64);
                if enc == 5 {
                    // The frame of the region also holds the guest RBP.
                    emitter.emit_mov_mr(rbp, 0, src, OpWidth::W64);
                }
            }
            _ => {
                let dst =
                    fast_tlb_live_phys_reg(enc).expect("validated architectural x86 GPR encoding");
                emitter.emit_mov_rr(dst, src, OpWidth::W64);
            }
        }
    }

    /// Emit `mov rdi, [rbp + X86_STATE_PTR_AT_RBP]` to reload `&GuestRegs`
    /// into `RDI` after the TLB probe has reused `RAX`.
    pub(super) fn emit_load_state_ptr_rdi(&mut self) {
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x7D);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);
    }

    /// Emit the slow-path landing pad restoring the fast-TLB scratch frame
    /// (`flags`, `RDI`, `RSI`, `RAX`) before entering the helper-backed slow path.
    pub(super) fn emit_fast_tlb_slow_restore(&mut self, use_lahf: bool) {
        self.emit_restore_status_flags(use_lahf);
        self.code.emit_u8(0x5F); // pop rdi
        self.code.emit_u8(0x5E); // pop rsi
        self.code.emit_u8(0x58); // pop rax
    }

    /// Release the frame of a probe behind the access.
    pub(super) fn emit_fast_tlb_release(&mut self, use_lahf: bool) {
        self.emit_release_status_flags(use_lahf);
        self.code.emit_u8(0x5F); // pop rdi
        self.code.emit_u8(0x5E); // pop rsi
        self.code.emit_u8(0x58); // pop rax
    }

    /// Save RAX, RSI, RDI and the status flags, and translate `fast_addr` plus
    /// `linear_offset` for an access of 1 byte to one page. An `alignment` above
    /// 1 is at least `size`, and any other address takes the slow path.
    ///
    /// On a hit, RSI holds the host pointer, RAX and RDI are free, and
    /// [`Self::emit_fast_tlb_slow_restore`] releases the frame. The jump at the
    /// returned `rel32` field leaves for the slow path with the same frame.
    pub(super) fn emit_fast_tlb_probe(
        &mut self,
        fast_addr: FastTlbAddr,
        is_load: bool,
        size: i32,
        alignment: i32,
        linear_offset: i32,
        use_lahf: bool,
    ) -> usize {
        debug_assert!((1..=0x1000).contains(&size));
        debug_assert!(alignment == 1 || alignment.count_ones() == 1 && size <= alignment);
        let tlb_off: i32 = if is_load {
            X86_GUEST_READ_TLB_OFFSET
        } else {
            X86_GUEST_WRITE_TLB_OFFSET
        };

        self.emit_fast_tlb_frame(use_lahf);
        self.emit_load_state_ptr_rax();
        self.emit_fast_tlb_address(fast_addr, linear_offset);
        self.emit_tlb_lookup(tlb_off, size, alignment)
    }

    /// Save three registers and the status flags:
    /// `[rsp+24]` = guest RAX, `[rsp+16]` = guest RSI, `[rsp+8]` = guest RDI,
    /// `[rsp]` = status flags.
    pub(super) fn emit_fast_tlb_frame(&mut self, use_lahf: bool) {
        self.code.emit_u8(0x50); // push rax
        self.code.emit_u8(0x56); // push rsi
        self.code.emit_u8(0x57); // push rdi
        self.emit_save_status_flags(use_lahf);
    }

    /// Compute the linear address of `fast_addr` plus `linear_offset` into RSI.
    /// RAX holds the state pointer, RDI is free, and the frame of
    /// [`Self::emit_fast_tlb_frame`] is on the stack.
    pub(super) fn emit_fast_tlb_address(&mut self, fast_addr: FastTlbAddr, linear_offset: i32) {
        match fast_addr {
            FastTlbAddr::Direct(b) => {
                self.emit_fast_tlb_read_guest_gpr(PhysReg::Rsi, b, PhysReg::Rax);
            }
            FastTlbAddr::BaseOffset(b, offset) => {
                if let (Some(src), Ok(disp32)) = (fast_tlb_live_phys_reg(b), i32::try_from(offset))
                {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_lea(PhysReg::Rsi, src, disp32);
                } else {
                    self.emit_fast_tlb_read_guest_gpr(PhysReg::Rsi, b, PhysReg::Rax);
                    self.emit_add_rsi_wrapping_i64(offset);
                }
            }
            FastTlbAddr::BaseIndexScale {
                base,
                index,
                shift,
                disp,
            } => {
                match base {
                    Some(b) => self.emit_fast_tlb_read_guest_gpr(PhysReg::Rsi, b, PhysReg::Rax),
                    None => self.code.emit_bytes(&[0x31, 0xF6]), // xor esi, esi
                }
                self.emit_fast_tlb_read_guest_gpr(PhysReg::Rdi, index, PhysReg::Rax);
                if shift > 0 {
                    // shl rdi, shift
                    self.code.emit_bytes(&[0x48, 0xC1, 0xE7, shift]);
                }
                // add rsi, rdi
                self.code.emit_bytes(&[0x48, 0x01, 0xFE]);
                self.emit_add_rsi_wrapping_i64(disp);
            }
            FastTlbAddr::Absolute(a) => {
                self.emit_movabs(6, a);
            }
            FastTlbAddr::SegmentRel {
                seg_off,
                base,
                index,
                shift,
                disp,
            } => {
                self.emit_struct_mov(PhysReg::Rax, 6, seg_off, false); // rsi = seg base
                if let Some(b) = base {
                    self.emit_fast_tlb_read_guest_gpr(PhysReg::Rdi, b, PhysReg::Rax);
                    self.code.emit_bytes(&[0x48, 0x01, 0xFE]); // add rsi, rdi
                }
                if let Some(idx) = index {
                    self.emit_fast_tlb_read_guest_gpr(PhysReg::Rdi, idx, PhysReg::Rax);
                    if shift > 0 {
                        self.code.emit_bytes(&[0x48, 0xC1, 0xE7, shift]);
                    }
                    self.code.emit_bytes(&[0x48, 0x01, 0xFE]); // add rsi, rdi
                }
                self.emit_add_rsi_wrapping_i64(disp);
            }
            FastTlbAddr::Narrow {
                seg_off,
                base,
                index,
                disp,
                bits,
            } => self.emit_fast_tlb_narrow_address(seg_off, base, index, disp, bits),
        }
        if linear_offset != 0 {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsi, PhysReg::Rsi, linear_offset);
        }
        if self.x86_mode32 || self.x86_mode16 {
            self.code.emit_bytes(&[0x89, 0xF6]); // mov esi, esi
        }
    }

    /// Translate the linear address in RSI with the table that the state in RAX
    /// refers to at `tlb_off`. On a hit, RSI is the host address. The returned
    /// `rel32` field is the jump of a miss, which has not changed RSI. RAX, RDI
    /// and the flags change.
    pub(super) fn emit_tlb_lookup(&mut self, tlb_off: i32, size: i32, alignment: i32) -> usize {
        // Direct-mapped 1024-entry fast-TLB probe (16 bytes/entry) fused with
        // single-page crossing detection:
        //   slot = (rsi >> 12) & 0x3FF; rdi = [rax + tlb_off] + slot * 16
        //   end_page = (rsi + (size - 1)) & !0xFFF
        //   if end_page != [rdi].tag -> .slow_path
        //   rsi += [rdi].addend  (=> host RAM pointer)
        //
        // Proof of fused page-crossing check (for any size up to one page):
        // Every valid entry at `tlb[slot]` has `(tag >> 12) & 0x3FF == slot`
        // and `tag & 0xFFF == 0` (invalid entries have `tag == u64::MAX`).
        // If `[rsi, rsi + size - 1]` stays within one 4 KiB page, `end_page ==
        // rsi & !0xFFF` and matches iff hit. If it crosses a page boundary (or
        // wraps past u64::MAX), `end_page == (rsi & !0xFFF).wrapping_add(0x1000)`,
        // whose slot is `(slot + 1) & 0x3FF != slot`, so `end_page` can NEVER
        // equal `tlb[slot].tag`, guaranteeing a jump to `.slow_path`.
        //
        // An access with an alignment compares `rsi & (!0xFFF | (alignment - 1))`
        // instead. It stays in its page if it is aligned, and otherwise the low
        // bits differ from those of every tag.
        self.emit_tlb_entry(tlb_off);
        if size > 1 && alignment == 1 {
            X86Emitter::new(&mut self.code).emit_lea(PhysReg::Rax, PhysReg::Rsi, size - 1);
        } else {
            self.code.emit_bytes(&[0x48, 0x89, 0xF0]); // mov rax, rsi
        }
        self.emit_tlb_tag_check(alignment)
    }

    /// [`Self::emit_tlb_lookup`] for RCX elements of `1 << shift` bytes from
    /// RSI upwards. RCX is at least 1, and all of them fit into a page.
    pub(super) fn emit_tlb_lookup_elements(&mut self, tlb_off: i32, shift: u8) -> usize {
        self.emit_tlb_entry(tlb_off);
        // lea rax, [rsi + rcx * size - 1]
        self.code
            .emit_bytes(&[0x48, 0x8D, 0x44, shift << 6 | 0x0E, 0xFF]);
        self.emit_tlb_tag_check(1)
    }

    /// Point RDI to the entry of the address in RSI. RAX holds the state
    /// pointer.
    fn emit_tlb_entry(&mut self, tlb_off: i32) {
        // The slot is in bits 21:12 of the address.
        self.code.emit_bytes(&[0x89, 0xF7]); // mov edi, esi
        self.code.emit_bytes(&[0xC1, 0xEF, 0x08]); // shr edi, 8
        self.code.emit_bytes(&[0x81, 0xE7]); // and edi, 0x3FF0
        self.code.emit_u32(0x3FF0);
        self.code.emit_bytes(&[0x48, 0x03, 0xB8]); // add rdi, [rax + tlb_off]
        self.code.emit_u32(tlb_off as u32);
    }

    /// Compare the address in RAX with the tag of the entry at RDI and add the
    /// distance to host memory to RSI. Returns the jump of a miss.
    fn emit_tlb_tag_check(&mut self, alignment: i32) -> usize {
        self.code.emit_bytes(&[0x48, 0x25]); // and rax, imm32
        self.code.emit_i32(-0x1000 | (alignment - 1));
        self.code.emit_bytes(&[0x48, 0x3B, 0x07]); // cmp rax, [rdi]
        self.code.emit_bytes(&[0x0F, 0x85]); // jne .slow_path
        let miss = self.code.position();
        self.code.emit_u32(0);
        self.code.emit_bytes(&[0x48, 0x03, 0x77, 0x08]); // add rsi, [rdi + 8]
        miss
    }

    /// Emit the optional inline fast-TLB prefix for a scalar guest memory
    /// access. When `defer_slow_path` is true, the hot path falls straight
    /// through without a `jmp .done` and returns [`FastTlbPatch::Deferred`] so
    /// the cold helper path can be emitted out-of-line at the tail of the
    /// function.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_jit_mem_fast_tlb(
        &mut self,
        is_load: bool,
        load_dst_enc: Option<u8>,
        load_stack_dst: Option<i32>,
        store_src_enc: Option<u8>,
        store_src_imm: Option<i64>,
        store_stack_src: Option<i32>,
        addr: &Address,
        mem_width: MemWidth,
        sign: SignExtend,
        size: i32,
        linear_offset: i32,
        zero_extend_stack_store: bool,
        defer_slow_path: bool,
    ) -> Result<Option<FastTlbPatch>, LowerError> {
        let Some(fast_addr) = self.classify_fast_tlb_addr(addr) else {
            return Ok(None);
        };
        let use_lahf = host_supports_lahf_lm();
        let miss = self.emit_fast_tlb_probe(fast_addr, is_load, size, 1, linear_offset, use_lahf);
        let mut value_pos = None;

        // --- Fast-path memory access at host pointer [rsi] ---
        if is_load {
            let direct_live_dst = if load_stack_dst.is_none() {
                load_dst_enc.filter(|&d| fast_tlb_live_phys_reg(d).is_some())
            } else {
                None
            };
            if let Some(denc) = direct_live_dst {
                let reg = denc & 7;
                let rex_r = if denc >= 8 { 0x04 } else { 0x00 };
                let modrm = (reg << 3) | 0x06; // reg, [rsi]
                match (mem_width, sign) {
                    (MemWidth::B1, SignExtend::Zero) => {
                        // Partial-register B1 load preserves upper 56 bits: mov r<d>b, byte [rsi]
                        if rex_r != 0 {
                            self.code.emit_u8(0x40 | rex_r);
                        }
                        self.code.emit_bytes(&[0x8A, modrm]);
                    }
                    (MemWidth::B1, SignExtend::Sign) => {
                        self.code.emit_bytes(&[0x48 | rex_r, 0x0F, 0xBE, modrm]);
                    }
                    (MemWidth::B2, SignExtend::Zero) => {
                        // Partial-register B2 load preserves upper 48 bits: mov r<d>w, word [rsi]
                        self.code.emit_u8(0x66);
                        if rex_r != 0 {
                            self.code.emit_u8(0x40 | rex_r);
                        }
                        self.code.emit_bytes(&[0x8B, modrm]);
                    }
                    (MemWidth::B2, SignExtend::Sign) => {
                        self.code.emit_bytes(&[0x48 | rex_r, 0x0F, 0xBF, modrm]);
                    }
                    (MemWidth::B4, SignExtend::Zero) => {
                        if rex_r != 0 {
                            self.code.emit_u8(0x40 | rex_r);
                        }
                        self.code.emit_bytes(&[0x8B, modrm]);
                    }
                    (MemWidth::B4, SignExtend::Sign) => {
                        self.code.emit_bytes(&[0x48 | rex_r, 0x63, modrm]);
                    }
                    (MemWidth::B8, _) => {
                        self.code.emit_bytes(&[0x48 | rex_r, 0x8B, modrm]);
                    }
                    _ => unreachable!("scalar mem_width validated by caller"),
                }
            } else {
                match (mem_width, sign) {
                    (MemWidth::B1, SignExtend::Zero) => self.code.emit_bytes(&[0x0F, 0xB6, 0x06]), // movzx eax, byte [rsi]
                    (MemWidth::B1, SignExtend::Sign) => {
                        self.code.emit_bytes(&[0x48, 0x0F, 0xBE, 0x06])
                    } // movsx rax, byte [rsi]
                    (MemWidth::B2, SignExtend::Zero) => self.code.emit_bytes(&[0x0F, 0xB7, 0x06]), // movzx eax, word [rsi]
                    (MemWidth::B2, SignExtend::Sign) => {
                        self.code.emit_bytes(&[0x48, 0x0F, 0xBF, 0x06])
                    } // movsx rax, word [rsi]
                    (MemWidth::B4, SignExtend::Zero) => self.code.emit_bytes(&[0x8B, 0x06]), // mov eax, dword [rsi]
                    (MemWidth::B4, SignExtend::Sign) => self.code.emit_bytes(&[0x48, 0x63, 0x06]), // movsxd rax, dword [rsi]
                    (MemWidth::B8, _) => self.code.emit_bytes(&[0x48, 0x8B, 0x06]), // mov rax, qword [rsi]
                    _ => unreachable!("scalar mem_width validated by caller"),
                }
                value_pos = Some(self.code.position());

                if let Some(stack_off) = load_stack_dst {
                    let mut emitter = X86Emitter::new(&mut self.code);
                    emitter.emit_mov_mr(PhysReg::Rsp, stack_off + 16, PhysReg::Rax, OpWidth::W64);
                } else {
                    let denc = load_dst_enc.expect("load_dst_enc validated by caller");
                    let partial_b1 = matches!((mem_width, sign), (MemWidth::B1, SignExtend::Zero));
                    let partial_b2 = matches!((mem_width, sign), (MemWidth::B2, SignExtend::Zero));
                    match denc {
                        0 | 6 | 7 => {
                            let slot_off: u8 = match denc {
                                0 => 24,
                                6 => 16,
                                7 => 8,
                                _ => unreachable!(),
                            };
                            if partial_b1 {
                                // mov byte ptr [rsp + slot_off], al
                                self.code.emit_bytes(&[0x88, 0x44, 0x24, slot_off]);
                            } else if partial_b2 {
                                // mov word ptr [rsp + slot_off], ax
                                self.code.emit_bytes(&[0x66, 0x89, 0x44, 0x24, slot_off]);
                            } else {
                                // mov qword ptr [rsp + slot_off], rax
                                self.code.emit_bytes(&[0x48, 0x89, 0x44, 0x24, slot_off]);
                            }
                        }
                        4 | 5 | 16..=31 => {
                            self.emit_load_state_ptr_rdi();
                            let off = ((denc as i32) * 8) as u32;
                            if partial_b1 {
                                // mov byte ptr [rdi + off], al
                                self.code.emit_bytes(&[0x88, 0x87]);
                                self.code.emit_u32(off);
                            } else if partial_b2 {
                                // mov word ptr [rdi + off], ax
                                self.code.emit_bytes(&[0x66, 0x89, 0x87]);
                                self.code.emit_u32(off);
                            } else {
                                // mov qword ptr [rdi + off], rax
                                self.code.emit_bytes(&[0x48, 0x89, 0x87]);
                                self.code.emit_u32(off);
                            }
                            if denc == 5 {
                                self.emit_sync_saved_rbp_from_state(PhysReg::Rdi);
                            }
                        }
                        _ => unreachable!("live register handled directly above"),
                    }
                }
            }
        } else {
            let direct_live_src = if store_stack_src.is_none() && store_src_imm.is_none() {
                store_src_enc.filter(|&s| fast_tlb_live_phys_reg(s).is_some())
            } else {
                None
            };
            if let Some(senc) = direct_live_src {
                let reg = senc & 7;
                let rex_r = if senc >= 8 { 0x04 } else { 0x00 };
                let modrm = (reg << 3) | 0x06; // [rsi], reg
                match mem_width {
                    MemWidth::B1 => {
                        if rex_r != 0 {
                            self.code.emit_u8(0x40 | rex_r);
                        }
                        self.code.emit_bytes(&[0x88, modrm]);
                    }
                    MemWidth::B2 => {
                        self.code.emit_u8(0x66);
                        if rex_r != 0 {
                            self.code.emit_u8(0x40 | rex_r);
                        }
                        self.code.emit_bytes(&[0x89, modrm]);
                    }
                    MemWidth::B4 => {
                        if rex_r != 0 {
                            self.code.emit_u8(0x40 | rex_r);
                        }
                        self.code.emit_bytes(&[0x89, modrm]);
                    }
                    MemWidth::B8 => {
                        self.code.emit_bytes(&[0x48 | rex_r, 0x89, modrm]);
                    }
                    _ => unreachable!("scalar mem_width validated by caller"),
                }
            } else {
                self.emit_fast_tlb_store_value(
                    store_src_enc,
                    store_src_imm,
                    store_stack_src,
                    zero_extend_stack_store,
                    mem_width,
                );

                // Store RAX to host pointer [rsi]
                match mem_width {
                    MemWidth::B1 => self.code.emit_bytes(&[0x88, 0x06]), // mov byte [rsi], al
                    MemWidth::B2 => self.code.emit_bytes(&[0x66, 0x89, 0x06]), // mov word [rsi], ax
                    MemWidth::B4 => self.code.emit_bytes(&[0x89, 0x06]), // mov dword [rsi], eax
                    MemWidth::B8 => self.code.emit_bytes(&[0x48, 0x89, 0x06]), // mov qword [rsi], rax
                    _ => unreachable!("scalar mem_width validated by caller"),
                }
            }
        }

        let release_pos = self.code.position();
        self.emit_fast_tlb_release(use_lahf);
        if defer_slow_path {
            let resume_pos = self.code.position();
            return Ok(Some(FastTlbPatch::Deferred {
                miss,
                value_pos,
                release_pos,
                resume_pos,
                use_lahf,
            }));
        }
        self.code.emit_u8(0xE9); // jmp .done
        let done_jmp_pos = self.code.position();
        self.code.emit_u32(0);

        // Inline slow-path landing pad (used only by standalone `lower_block` callers).
        self.patch_rel32_to_current(miss)?;
        self.emit_fast_tlb_slow_restore(use_lahf);

        Ok(Some(FastTlbPatch::InlineDoneJmp(done_jmp_pos)))
    }

    /// Load the value of a store to RAX, inside the frame of the probe. RDI is
    /// free.
    pub(super) fn emit_fast_tlb_store_value(
        &mut self,
        register: Option<u8>,
        immediate: Option<i64>,
        stack: Option<i32>,
        zero_extend_stack: bool,
        mem_width: MemWidth,
    ) {
        let rax = PhysReg::Rax;
        if let Some(offset) = stack {
            // The frame is 16 bytes larger than the one of the helper call.
            let offset = offset + 16;
            let width = mem_width.to_op_width().unwrap_or(OpWidth::W64);
            let mut emitter = X86Emitter::new(&mut self.code);
            if zero_extend_stack && width != OpWidth::W64 {
                emitter.emit_movzx_rm_disp(
                    rax,
                    PhysReg::Rsp,
                    offset,
                    DispSize::Auto,
                    width,
                    OpWidth::W64,
                );
            } else {
                emitter.emit_mov_rm(rax, PhysReg::Rsp, offset, OpWidth::W64);
            }
        } else if let Some(immediate) = immediate {
            if immediate == 0 {
                self.code.emit_bytes(&[0x31, 0xC0]); // xor eax, eax
            } else {
                self.emit_movabs(0, immediate as u64);
            }
        } else {
            let register = register.expect("a store has exactly one source");
            if matches!(register, 4 | 5 | 16..=31) {
                self.emit_load_state_ptr_rdi();
            }
            self.emit_fast_tlb_read_guest_gpr(rax, register, PhysReg::Rdi);
        }
    }
}
