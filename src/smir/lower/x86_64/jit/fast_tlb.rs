//! Inline direct-mapped JIT fast-TLB path for 64-bit scalar guest memory ops.
//!
//! When executing 64-bit guest regions (`!x86_mode32 && !x86_mode16`) with
//! `GuestRegs::jit_read_tlb` / `GuestRegs::jit_write_tlb` armed by the runtime,
//! single-page plain-RAM loads and stores probe the 1024-entry direct-mapped
//! fast-TLB inline using only 3 scratch registers (`RAX`, `RSI`, `RDI`) and
//! `RFLAGS`, completely bypassing the 14-GPR spill, C helper call, MMU
//! translation, and 14-GPR reload on hit.
//!
//! Any disabled pointer (`0`), page-crossing access, non-canonical address,
//! code-page store, MMIO page, or TLB miss restores `RFLAGS`, `RDI`, `RSI`,
//! `RAX` untouched and falls straight into the exact helper-backed slow path.

use super::super::{X86_64Lowerer, X86Emitter};
use super::memory_address::x86_guest_segment_base_offset;
use crate::smir::ir::types::{Address, DispSize, MemWidth, OpWidth, SignExtend};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{
    LowerError, X86_GUEST_READ_TLB_OFFSET, X86_GUEST_WRITE_TLB_OFFSET, X86_STATE_PTR_AT_RBP,
};

/// Patch information returned by [`X86_64Lowerer::emit_jit_mem_fast_tlb`].
pub(super) enum FastTlbPatch {
    /// Slow path is emitted inline immediately following; caller patches the
    /// `jmp rel32` at this offset to the `.done` label after the slow path.
    InlineDoneJmp(usize),
    /// Slow path is deferred to the cold tail of `lower_function`; fast path
    /// falls straight through with zero taken jump.
    Deferred {
        slow_jumps: [usize; 2],
        slow_jump_count: usize,
        resume_pos: usize,
        use_lahf: bool,
    },
}

/// Deferred cold helper-backed slow path for a scalar fast-TLB memory access.
pub(in super::super) struct DeferredMemSlowPath {
    pub(super) slow_jumps: [usize; 2],
    pub(super) slow_jump_count: usize,
    pub(super) resume_pos: usize,
    pub(super) use_lahf: bool,
    pub(super) guest_pc: u64,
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

/// Pre-validated 64-bit addressing shape eligible for the inline fast-TLB path.
enum FastTlbAddr {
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
fn fast_tlb_live_phys_reg(enc: u8) -> Option<PhysReg> {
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
    fn classify_fast_tlb_addr(&self, addr: &Address) -> Option<FastTlbAddr> {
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
            _ => None,
        }
    }

    /// Read guest GPR `enc` into `dst` (`Rsi`, `Rdi`, or `Rax`) while inside
    /// the fast-TLB frame (`[rsp+24]=RAX, [rsp+16]=RSI, [rsp+8]=RDI`, and
    /// `state_base` holds `&GuestRegs`).
    fn emit_fast_tlb_read_guest_gpr(&mut self, dst: PhysReg, enc: u8, state_base: PhysReg) {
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

    /// Emit `mov rdi, [rbp + X86_STATE_PTR_AT_RBP]` to reload `&GuestRegs`
    /// into `RDI` after the TLB probe has reused `RAX`.
    fn emit_load_state_ptr_rdi(&mut self) {
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x7D);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);
    }

    /// Emit the slow-path landing pad restoring the fast-TLB scratch frame
    /// (`flags`, `RDI`, `RSI`, `RAX`) before entering the helper-backed slow path.
    pub(super) fn emit_fast_tlb_slow_restore(&mut self, use_lahf: bool) {
        if use_lahf {
            self.code.emit_u8(0x58); // pop rax
            self.code.emit_bytes(&[0x04, 0x7F]); // add al, 0x7F
            self.code.emit_u8(0x9E); // sahf
        } else {
            self.code.emit_u8(0x9D); // popfq
        }
        self.code.emit_u8(0x5F); // pop rdi
        self.code.emit_u8(0x5E); // pop rsi
        self.code.emit_u8(0x58); // pop rax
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
        if self.x86_mode32 || self.x86_mode16 {
            return Ok(None);
        }
        let Some(fast_addr) = self.classify_fast_tlb_addr(addr) else {
            return Ok(None);
        };
        let tlb_off: i32 = if is_load {
            X86_GUEST_READ_TLB_OFFSET
        } else {
            X86_GUEST_WRITE_TLB_OFFSET
        };

        let use_lahf = host_supports_lahf_lm();

        // Save 3 scratch GPRs + status flags:
        // [rsp+24] = guest RAX, [rsp+16] = guest RSI, [rsp+8] = guest RDI,
        // [rsp+0]  = saved status flags. Total delta = -32 bytes (16 bytes
        // deeper than the slow path's `push rax; pushfq`).
        self.code.emit_u8(0x50); // push rax
        self.code.emit_u8(0x56); // push rsi
        self.code.emit_u8(0x57); // push rdi
        if use_lahf {
            self.code.emit_u8(0x9F); // lahf        (AH = SF:ZF:0:AF:0:PF:1:CF)
            self.code.emit_bytes(&[0x0F, 0x90, 0xC0]); // seto al  (AL = OF)
            self.code.emit_u8(0x50); // push rax
        } else {
            self.code.emit_u8(0x9C); // pushfq
        }

        // mov rax, [rbp + X86_STATE_PTR_AT_RBP]
        self.code.emit_u8(0x48);
        self.code.emit_u8(0x8B);
        self.code.emit_u8(0x45);
        self.code.emit_u8(X86_STATE_PTR_AT_RBP as u8);

        let mut slow_jumps = [0usize; 2];
        let mut slow_jump_count = 0usize;

        // Compute effective guest linear address into RSI (RDI = scratch, RAX = &GuestRegs).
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
        }
        if linear_offset != 0 {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsi, PhysReg::Rsi, linear_offset);
        }

        // Direct-mapped 1024-entry fast-TLB probe (16 bytes/entry) fused with
        // single-page crossing detection:
        //   rdi = [rax + tlb_off]; if rdi == 0 -> .slow_path
        //   slot = (rsi >> 12) & 0x3FF; rdi += slot * 16
        //   end_page = (rsi + (size - 1)) & !0xFFF
        //   if end_page != [rdi].tag -> .slow_path
        //   rsi += [rdi].addend  (=> host RAM pointer)
        //
        // Proof of fused page-crossing check (for size in {1, 2, 4, 8}):
        // Every valid entry at `tlb[slot]` has `(tag >> 12) & 0x3FF == slot`
        // and `tag & 0xFFF == 0` (invalid entries have `tag == u64::MAX`).
        // If `[rsi, rsi + size - 1]` stays within one 4 KiB page, `end_page ==
        // rsi & !0xFFF` and matches iff hit. If it crosses a page boundary (or
        // wraps past u64::MAX), `end_page == (rsi & !0xFFF).wrapping_add(0x1000)`,
        // whose slot is `(slot + 1) & 0x3FF != slot`, so `end_page` can NEVER
        // equal `tlb[slot].tag`, guaranteeing a jump to `.slow_path`.
        self.code.emit_bytes(&[0x48, 0x8B, 0xB8]); // mov rdi, [rax + tlb_off]
        self.code.emit_u32(tlb_off as u32);
        self.code.emit_bytes(&[0x48, 0x85, 0xFF]); // test rdi, rdi
        self.code.emit_bytes(&[0x0F, 0x84]); // jz .slow_path
        slow_jumps[slow_jump_count] = self.code.position();
        slow_jump_count += 1;
        self.code.emit_u32(0);
        self.code.emit_bytes(&[0x48, 0x89, 0xF0]); // mov rax, rsi
        self.code.emit_bytes(&[0x48, 0xC1, 0xE8, 0x08]); // shr rax, 8
        self.code.emit_u8(0x25); // and eax, 0x3FF0
        self.code.emit_u32(0x3FF0);
        self.code.emit_bytes(&[0x48, 0x01, 0xC7]); // add rdi, rax
        if size > 1 {
            // lea rax, [rsi + (size - 1)]
            self.code.emit_bytes(&[0x48, 0x8D, 0x46, (size - 1) as u8]);
        } else {
            self.code.emit_bytes(&[0x48, 0x89, 0xF0]); // mov rax, rsi
        }
        self.code.emit_bytes(&[0x48, 0x25, 0x00, 0xF0, 0xFF, 0xFF]); // and rax, -0x1000
        self.code.emit_bytes(&[0x48, 0x3B, 0x07]); // cmp rax, [rdi]
        self.code.emit_bytes(&[0x0F, 0x85]); // jne .slow_path
        slow_jumps[slow_jump_count] = self.code.position();
        slow_jump_count += 1;
        self.code.emit_u32(0);
        self.code.emit_bytes(&[0x48, 0x03, 0x77, 0x08]); // add rsi, [rdi + 8]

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
                // Store value -> RAX
                if let Some(stack_off) = store_stack_src {
                    let fast_off = stack_off + 16;
                    if zero_extend_stack_store {
                        let width = mem_width
                            .to_op_width()
                            .expect("scalar store width validated by caller");
                        let mut emitter = X86Emitter::new(&mut self.code);
                        match width {
                            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 => emitter
                                .emit_movzx_rm_disp(
                                    PhysReg::Rax,
                                    PhysReg::Rsp,
                                    fast_off,
                                    DispSize::Auto,
                                    width,
                                    OpWidth::W64,
                                ),
                            OpWidth::W64 => emitter.emit_mov_rm(
                                PhysReg::Rax,
                                PhysReg::Rsp,
                                fast_off,
                                OpWidth::W64,
                            ),
                            OpWidth::W128 => unreachable!("scalar store width validated by caller"),
                        }
                    } else {
                        let mut emitter = X86Emitter::new(&mut self.code);
                        emitter.emit_mov_rm(PhysReg::Rax, PhysReg::Rsp, fast_off, OpWidth::W64);
                    }
                } else if let Some(imm) = store_src_imm {
                    if imm == 0 {
                        self.code.emit_bytes(&[0x31, 0xC0]); // xor eax, eax
                    } else {
                        self.emit_movabs(0, imm as u64);
                    }
                } else {
                    let senc = store_src_enc.expect("store_src_enc validated by caller");
                    match senc {
                        4 | 5 | 16..=31 => {
                            self.emit_load_state_ptr_rdi();
                            self.emit_struct_mov(PhysReg::Rdi, 0, (senc as i32) * 8, false);
                        }
                        _ => self.emit_fast_tlb_read_guest_gpr(PhysReg::Rax, senc, PhysReg::Rdi),
                    }
                }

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

        // Fast-path exit: restore flags + RDI/RSI/RAX.
        self.emit_fast_tlb_slow_restore(use_lahf);
        if defer_slow_path {
            let resume_pos = self.code.position();
            return Ok(Some(FastTlbPatch::Deferred {
                slow_jumps,
                slow_jump_count,
                resume_pos,
                use_lahf,
            }));
        }
        self.code.emit_u8(0xE9); // jmp .done
        let done_jmp_pos = self.code.position();
        self.code.emit_u32(0);

        // Inline slow-path landing pad (used only by standalone `lower_block` callers).
        let slow_pos = self.code.position();
        for &jpos in &slow_jumps[..slow_jump_count] {
            self.code
                .patch_i32(jpos, (slow_pos as i64 - (jpos as i64 + 4)) as i32);
        }
        self.emit_fast_tlb_slow_restore(use_lahf);

        Ok(Some(FastTlbPatch::InlineDoneJmp(done_jmp_pos)))
    }
}
