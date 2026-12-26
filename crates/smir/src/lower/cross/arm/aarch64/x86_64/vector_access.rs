//! Loads and stores of vector registers.
//!
//! The callbacks for V registers access the slots in the guest state, which the
//! code around a call keeps current. Other vectors pass through the callbacks
//! for pairs of general registers.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::types::{Address, ArchReg, ArmReg, MemWidth, OpWidth, VReg, VecWidth};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;

use super::access::{Outcome, Receiver, is_vector_register};
use super::asm::{Mem, X0, X1};
use super::{ADDR, Aarch64X86_64Lowerer, B0, HI, RHS};

/// Index of a V register.
fn vector_index(vreg: VReg) -> Result<Option<u8>, LowerError> {
    match vreg {
        VReg::Arch(ArchReg::Arm(ArmReg::V(index))) if index < 32 => Ok(Some(index)),
        VReg::Arch(ArchReg::Arm(ArmReg::V(index))) => {
            Err(LowerError::InvalidRegister(format!("V{index}")))
        }
        _ => Ok(None),
    }
}

/// Indices of a pair in which at least one register is a V register.
fn vector_pair(pair: [VReg; 2]) -> Result<[u8; 2], LowerError> {
    match (vector_index(pair[0])?, vector_index(pair[1])?) {
        (Some(first), Some(second)) => Ok([first, second]),
        _ => Err(LowerError::UnsupportedOp {
            op: format!("AArch64 pair of a V register and another one: {pair:?}"),
        }),
    }
}

/// Bytes of one register in a vector pair.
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

fn vector_bytes(width: VecWidth) -> Result<i64, LowerError> {
    match width {
        VecWidth::V64 => Ok(8),
        VecWidth::V128 => Ok(16),
        other => Err(LowerError::UnsupportedOp {
            op: format!("AArch64 vector memory width {other:?}"),
        }),
    }
}

impl Aarch64X86_64Lowerer {
    /// Load `size` bytes, zero-extended to 128 bits. Each aligned doubleword is
    /// read at once. Hosts with AVX do that for the halves of a 16-byte load.
    pub(super) fn emit_host_vector_load(&mut self, dst: PhysReg, mem: Mem, size: i64) {
        match size {
            4 => self.load_vector32(dst, mem),
            8 => self.load_vector64(dst, mem),
            _ if self.host.avx => self.load_vector128(dst, mem),
            _ => {
                self.load_vector64(dst, mem);
                self.load_vector_high64(dst, mem.offset(8));
            }
        }
    }

    pub(super) fn emit_host_vector_store(&mut self, mem: Mem, src: PhysReg, size: i64) {
        match size {
            4 => self.store_vector32(mem, src),
            8 => self.store_vector64(mem, src),
            _ if self.host.avx => self.store_vector128(mem, src),
            _ => {
                self.store_vector64(mem, src);
                self.store_vector_high64(mem.offset(8), src);
            }
        }
    }

    /// Call a vector callback `(state, address, constants...) -> ok`.
    fn emit_vector_call(
        &mut self,
        guest_pc: u64,
        callback: i32,
        address: PhysReg,
        constants: &[i64],
    ) -> Result<(), LowerError> {
        self.emit_copy(ADDR, address, OpWidth::W64);
        for (&register, &value) in [HI, RHS, B0].iter().zip(constants) {
            self.emit_mov_imm(register, value, OpWidth::W64);
        }
        self.emit_checked_call(guest_pc, callback, Receiver::State, Outcome::Status, None)
    }

    fn emit_checked_vector_load(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        if let Some(index) = vector_index(dst)? {
            // vec_load_fn(state, address, dst, size)
            return self.emit_vector_call(
                guest_pc,
                Aarch64GuestRegs::VEC_LOAD_FN_OFFSET,
                address,
                &[i64::from(index), size],
            );
        }
        self.require_pair_callbacks()?;
        // Two halves of a vector are a pair of registers of half the size.
        let block = self.emit_pair_load_call(guest_pc, address, size / 2)?;
        let block = Mem::at(PhysReg::Rbp, block);
        let work = self.dst_vector(dst, X0);
        self.load_vector64(work, block);
        self.load_vector64(X1, block.offset(8));
        if size == 16 {
            self.sse(super::asm::PUNPCKLQDQ, work, X1);
        } else {
            self.sse(super::asm::PUNPCKLDQ, work, X1);
        }
        self.write_vector(dst, work)
    }

    fn emit_checked_vector_store(
        &mut self,
        guest_pc: u64,
        src: VReg,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        if let Some(index) = vector_index(src)? {
            // vec_store_fn(state, address, src, size)
            return self.emit_vector_call(
                guest_pc,
                Aarch64GuestRegs::VEC_STORE_FN_OFFSET,
                address,
                &[i64::from(index), size],
            );
        }
        if size == 8 {
            self.load_vreg_to(src, HI, OpWidth::W64)?;
            return self.emit_store_call(guest_pc, address, size);
        }
        self.require_pair_callbacks()?;
        let block = self.call_block();
        let source = self.read_vector(src, X0)?;
        self.store_vector128(Mem::at(PhysReg::Rbp, block), source);
        {
            let mut e = self.asm();
            e.emit_mov_rm(HI, PhysReg::Rbp, block, OpWidth::W64);
            e.emit_mov_rm(RHS, PhysReg::Rbp, block + 8, OpWidth::W64);
        }
        self.emit_pair_store_call(guest_pc, address, 8)
    }

    pub(super) fn lower_vload(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let size = vector_bytes(width)?;
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_checked_vector_load(guest_pc, dst, address, size)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let inline = move |s: &mut Self, mem: Mem| {
            let work = s.dst_vector(dst, X0);
            s.emit_host_vector_load(work, mem, size);
            s.write_vector(dst, work)
        };
        let translation = self.begin_access(guest_pc, addr, size, false)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }

    pub(super) fn lower_vstore(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: VecWidth,
    ) -> Result<(), LowerError> {
        let size = vector_bytes(width)?;
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_checked_vector_store(guest_pc, src, address, size)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let source = self.read_vector(src, X0)?;
        let inline = move |s: &mut Self, mem: Mem| {
            s.emit_host_vector_store(mem, source, size);
            Ok(())
        };
        let translation = self.begin_access(guest_pc, addr, size, true)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }

    /// Only the callbacks for pairs check both halves before they access either,
    /// so a V pair without them has no precise slow path.
    fn require_pair_callbacks(&self) -> Result<(), LowerError> {
        if self.atomic_pair_helpers {
            Ok(())
        } else {
            Err(LowerError::UnsupportedOp {
                op: "AArch64 V-register pair without fault-atomic pair helpers".into(),
            })
        }
    }

    /// `callback(state, address, first, second, size) -> ok`.
    fn emit_vector_pair_call(
        &mut self,
        guest_pc: u64,
        callback: i32,
        pair: [u8; 2],
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        let [first, second] = pair.map(i64::from);
        self.emit_vector_call(guest_pc, callback, address, &[first, second, size])
    }

    pub(super) fn lower_vector_load_pair(
        &mut self,
        guest_pc: u64,
        dsts: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        const CALLBACK: i32 = Aarch64GuestRegs::VEC_PAIR_LOAD_FN_OFFSET;
        self.require_pair_callbacks()?;
        let size = vector_pair_bytes(width)?;
        let indices = vector_pair(dsts)?;
        if indices[0] == indices[1] {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 LoadPair with equal destinations V{}", indices[0]),
            });
        }
        debug_assert!(dsts.into_iter().all(is_vector_register));
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_vector_pair_call(guest_pc, CALLBACK, indices, address, size)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let inline = move |s: &mut Self, mem: Mem| {
            let [first, second] = [s.dst_vector(dsts[0], X0), s.dst_vector(dsts[1], X1)];
            s.emit_host_vector_load(first, mem, size);
            s.emit_host_vector_load(second, mem.offset(size as i32), size);
            s.write_vector(dsts[0], first)?;
            s.write_vector(dsts[1], second)
        };
        let translation = self.begin_access(guest_pc, addr, 2 * size, false)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }

    pub(super) fn lower_vector_store_pair(
        &mut self,
        guest_pc: u64,
        srcs: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        const CALLBACK: i32 = Aarch64GuestRegs::VEC_PAIR_STORE_FN_OFFSET;
        self.require_pair_callbacks()?;
        let size = vector_pair_bytes(width)?;
        let indices = vector_pair(srcs)?;
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_vector_pair_call(guest_pc, CALLBACK, indices, address, size)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let first = self.read_vector(srcs[0], X0)?;
        let second = self.read_vector(srcs[1], X1)?;
        let inline = move |s: &mut Self, mem: Mem| {
            s.emit_host_vector_store(mem, first, size);
            s.emit_host_vector_store(mem.offset(size as i32), second, size);
            Ok(())
        };
        let translation = self.begin_access(guest_pc, addr, 2 * size, true)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }
}
