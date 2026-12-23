//! Vector loads, stores, and register pairs for `Aarch64X86_64Lowerer`.
//!
//! With the fast TLB enabled, one probe covers the whole access, and a hit
//! copies between guest RAM and the `Aarch64GuestRegs` V slots:
//! - A load reads guest memory in pieces of at most 8 bytes, so each aligned
//!   doubleword stays single-copy atomic, and writes each slot with one 16-byte
//!   store. Later vector instructions can then forward from that store. A pair
//!   reads both registers before it writes either slot.
//! - A store copies through a GPR in the same pieces. Those reads forward from
//!   any earlier write of the slot, whether it was 8 or 16 bytes wide.
//!
//! A miss calls the checked callback, which accesses the V slots itself and
//! fills the TLB. Without the fast TLB every access uses the callback.

use crate::ir::types::{Address, ArchReg, ArmReg, DispSize, MemWidth, OpWidth, VReg, VecWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::{X86Cond, X86Emitter};

use super::fast_tlb::{DeferredA64X86SlowPath, SlowAccess};
use super::{
    A64_VEC_LOAD_FN_OFFSET, A64_VEC_PAIR_LOAD_FN_OFFSET, A64_VEC_PAIR_STORE_FN_OFFSET,
    A64_VEC_STORE_FN_OFFSET, ACC, ADDR, Aarch64X86_64Lowerer, B0, B2, B3, HI, RHS, STATE,
};

const XMM0: PhysReg = PhysReg::Xmm(0);
const XMM1: PhysReg = PhysReg::Xmm(1);

/// Whether a `LoadPair` or `StorePair` operand is a V register.
pub(super) fn is_vector_register(vreg: VReg) -> bool {
    matches!(vreg, VReg::Arch(ArchReg::Arm(ArmReg::V(_))))
}

impl Aarch64X86_64Lowerer {
    fn vector_index(vreg: VReg, operand: &str) -> Result<u8, LowerError> {
        match vreg {
            VReg::Arch(ArchReg::Arm(ArmReg::V(index))) if index < 32 => Ok(index),
            VReg::Arch(ArchReg::Arm(ArmReg::V(index))) => {
                Err(LowerError::InvalidRegister(format!("V{index}")))
            }
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 {operand} is not a V register: {other:?}"),
            }),
        }
    }

    fn vector_bytes(width: VecWidth) -> Result<i64, LowerError> {
        match width {
            VecWidth::V64 => Ok(8),
            VecWidth::V128 => Ok(16),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 vector memory width {other:?}"),
            }),
        }
    }

    /// Bytes of one register in a V pair.
    fn vector_pair_bytes(width: MemWidth) -> Result<i64, LowerError> {
        match width {
            MemWidth::B4 => Ok(4),
            MemWidth::B8 => Ok(8),
            MemWidth::B16 => Ok(16),
            other => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 vector pair width {other:?}"),
            }),
        }
    }

    /// Read `size` bytes at `[B2 + offset]` into `xmm`, zero-extended to 128 bits.
    fn emit_read_guest_vector(&mut self, xmm: PhysReg, offset: i32, size: i64) {
        let mut e = X86Emitter::new(&mut self.code);
        if size == 4 {
            // movd xmm, dword [B2 + offset]
            e.emit_sse_mov_rm_disp(Some(0x66), 0x6E, xmm, B2, offset, DispSize::Auto);
            return;
        }
        // movq xmm, qword [B2 + offset]
        e.emit_sse_mov_rm_disp(Some(0xF3), 0x7E, xmm, B2, offset, DispSize::Auto);
        if size == 16 {
            // movhps xmm, qword [B2 + offset + 8]
            e.emit_sse_mov_rm_disp(None, 0x16, xmm, B2, offset + 8, DispSize::Auto);
        }
    }

    /// Copy the low `size` bytes of V register `src` to `[B2 + offset]`.
    fn emit_write_guest_vector(
        &mut self,
        src: VReg,
        offset: i32,
        size: i64,
    ) -> Result<(), LowerError> {
        let (base, disp) = self.vec_storage(src)?;
        let mut e = X86Emitter::new(&mut self.code);
        if size == 4 {
            e.emit_mov_rm(ACC, base, disp, OpWidth::W32);
            e.emit_mov_mr(B2, offset, ACC, OpWidth::W32);
            return Ok(());
        }
        e.emit_mov_rm(ACC, base, disp, OpWidth::W64);
        if size == 16 {
            e.emit_mov_rm(HI, base, disp + 8, OpWidth::W64);
        }
        e.emit_mov_mr(B2, offset, ACC, OpWidth::W64);
        if size == 16 {
            e.emit_mov_mr(B2, offset + 8, HI, OpWidth::W64);
        }
        Ok(())
    }

    fn defer_vector_slow_path(
        &mut self,
        miss_jumps: Vec<usize>,
        guest_pc: u64,
        size: i64,
        access: SlowAccess,
    ) {
        let resume_offset = self.code.position();
        self.deferred_mem_slow_paths.push(DeferredA64X86SlowPath {
            miss_jumps,
            resume_offset,
            guest_pc,
            size,
            access,
        });
    }

    /// Call `callback(STATE, ADDR, arguments...) -> ok`, which accesses the V
    /// slots itself. Bails cleanly at `guest_pc` if the callback is missing or
    /// refuses the access.
    fn emit_checked_vector_call(
        &mut self,
        guest_pc: u64,
        callback_offset: i32,
        arguments: &[(PhysReg, i64)],
    ) -> Result<(), LowerError> {
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_mov_rm(B3, STATE, callback_offset, OpWidth::W64);
            e.emit_test_rr(B3, B3, OpWidth::W64);
        }
        let null_fn = self.emit_jcc_placeholder(X86Cond::E);
        {
            let mut e = X86Emitter::new(&mut self.code);
            for &(register, value) in arguments {
                e.emit_mov_ri(register, value, OpWidth::W64);
            }
        }
        self.emit_state_helper_call(B3, false);
        {
            let mut e = X86Emitter::new(&mut self.code);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let ok = self.emit_jcc_placeholder(X86Cond::Ne);
        self.patch_rel32_to_current(null_fn)?;
        self.emit_fault_bail(guest_pc);
        self.patch_rel32_to_current(ok)
    }

    /// `vec_load_fn(state, ADDR, dst, size) -> ok`.
    pub(super) fn emit_checked_vector_load(
        &mut self,
        guest_pc: u64,
        dst: u8,
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_checked_vector_call(
            guest_pc,
            A64_VEC_LOAD_FN_OFFSET,
            &[(HI, i64::from(dst)), (RHS, size)],
        )
    }

    /// `vec_store_fn(state, ADDR, src, size) -> ok`.
    pub(super) fn emit_checked_vector_store(
        &mut self,
        guest_pc: u64,
        src: u8,
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_checked_vector_call(
            guest_pc,
            A64_VEC_STORE_FN_OFFSET,
            &[(HI, i64::from(src)), (RHS, size)],
        )
    }

    /// `vec_pair_load_fn(state, ADDR, dst1, dst2, size) -> ok`.
    pub(super) fn emit_checked_vector_pair_load(
        &mut self,
        guest_pc: u64,
        dsts: [u8; 2],
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_checked_vector_call(
            guest_pc,
            A64_VEC_PAIR_LOAD_FN_OFFSET,
            &[
                (HI, i64::from(dsts[0])),
                (RHS, i64::from(dsts[1])),
                (B0, size),
            ],
        )
    }

    /// `vec_pair_store_fn(state, ADDR, src1, src2, size) -> ok`.
    pub(super) fn emit_checked_vector_pair_store(
        &mut self,
        guest_pc: u64,
        srcs: [u8; 2],
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_checked_vector_call(
            guest_pc,
            A64_VEC_PAIR_STORE_FN_OFFSET,
            &[
                (HI, i64::from(srcs[0])),
                (RHS, i64::from(srcs[1])),
                (B0, size),
            ],
        )
    }

    pub(super) fn lower_vload(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let size = Self::vector_bytes(width)?;
        let index = Self::vector_index(dst, "VLoad destination")?;
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if !self.fast_tlb_enabled {
            return self.emit_checked_vector_load(guest_pc, index, size);
        }
        let misses = self.emit_fast_tlb_probe(size, false);
        self.emit_read_guest_vector(XMM0, 0, size);
        self.store_xmm_to_vec(dst, XMM0, false)?;
        self.defer_vector_slow_path(
            misses,
            guest_pc,
            size,
            SlowAccess::VectorLoad { dst: index },
        );
        Ok(())
    }

    pub(super) fn lower_vstore(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let size = Self::vector_bytes(width)?;
        let index = Self::vector_index(src, "VStore source")?;
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if !self.fast_tlb_enabled {
            return self.emit_checked_vector_store(guest_pc, index, size);
        }
        let misses = self.emit_fast_tlb_probe(size, true);
        self.emit_write_guest_vector(src, 0, size)?;
        self.defer_vector_slow_path(
            misses,
            guest_pc,
            size,
            SlowAccess::VectorStore { src: index },
        );
        Ok(())
    }

    /// Only the pair callback checks both halves before it accesses either, so
    /// a V pair without it has no precise slow path.
    fn require_vector_pair_callbacks(&self) -> Result<(), LowerError> {
        if self.atomic_pair_helpers {
            Ok(())
        } else {
            Err(LowerError::UnsupportedOp {
                op: "AArch64 V-register pair without fault-atomic pair helpers".into(),
            })
        }
    }

    pub(super) fn lower_vector_load_pair(
        &mut self,
        guest_pc: u64,
        dsts: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        self.require_vector_pair_callbacks()?;
        let size = Self::vector_pair_bytes(width)?;
        let indices = [
            Self::vector_index(dsts[0], "LoadPair destination")?,
            Self::vector_index(dsts[1], "LoadPair destination")?,
        ];
        if indices[0] == indices[1] {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 LoadPair with equal destinations V{}", indices[0]),
            });
        }
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if !self.fast_tlb_enabled {
            return self.emit_checked_vector_pair_load(guest_pc, indices, size);
        }
        let misses = self.emit_fast_tlb_probe(2 * size, false);
        self.emit_read_guest_vector(XMM0, 0, size);
        self.emit_read_guest_vector(XMM1, size as i32, size);
        self.store_xmm_to_vec(dsts[0], XMM0, false)?;
        self.store_xmm_to_vec(dsts[1], XMM1, false)?;
        self.defer_vector_slow_path(
            misses,
            guest_pc,
            size,
            SlowAccess::VectorLoadPair { dsts: indices },
        );
        Ok(())
    }

    pub(super) fn lower_vector_store_pair(
        &mut self,
        guest_pc: u64,
        srcs: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        self.require_vector_pair_callbacks()?;
        let size = Self::vector_pair_bytes(width)?;
        let indices = [
            Self::vector_index(srcs[0], "StorePair source")?,
            Self::vector_index(srcs[1], "StorePair source")?,
        ];
        self.load_addr_to(addr, guest_pc, ADDR)?;
        if !self.fast_tlb_enabled {
            return self.emit_checked_vector_pair_store(guest_pc, indices, size);
        }
        let misses = self.emit_fast_tlb_probe(2 * size, true);
        self.emit_write_guest_vector(srcs[0], 0, size)?;
        self.emit_write_guest_vector(srcs[1], size as i32, size)?;
        self.defer_vector_slow_path(
            misses,
            guest_pc,
            size,
            SlowAccess::VectorStorePair { srcs: indices },
        );
        Ok(())
    }
}
