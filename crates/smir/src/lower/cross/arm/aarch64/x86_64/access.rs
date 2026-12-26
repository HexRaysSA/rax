//! Loads and stores of general registers, and calls of the memory callbacks.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::ir::types::{Address, DispSize, MemWidth, OpWidth, SignExtend, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::X86Cond;

use super::asm::{Mem, X0};
use super::integer::immediate;
use super::{ACC, ADDR, Aarch64X86_64Lowerer, B0, HI, RHS, STATE};
use crate::ir::types::SrcOperand;

/// First argument of a callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Receiver {
    /// The guest state.
    State,
    /// The CPU that the guest state names in `ctx`.
    Context,
}

/// Results of a callback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    /// `ACC` is nonzero for success.
    Status,
    /// `ACC` has a value, and `HI` is nonzero for success.
    Value,
    /// `ACC` has a value, and the callback never fails.
    Result,
}

/// The value that a store writes.
#[derive(Clone, Copy, Debug)]
pub(super) enum Stored {
    Immediate(i64),
    General(PhysReg),
    Vector(PhysReg),
}

/// Whether a `LoadPair` or `StorePair` operand is a V register.
pub(super) fn is_vector_register(vreg: VReg) -> bool {
    use crate::ir::types::{ArchReg, ArmReg};
    matches!(vreg, VReg::Arch(ArchReg::Arm(ArmReg::V(_))))
}

impl Aarch64X86_64Lowerer {
    pub(super) fn scalar_mem_width(width: MemWidth) -> Result<(OpWidth, i64), LowerError> {
        match width {
            MemWidth::B1 => Ok((OpWidth::W8, 1)),
            MemWidth::B2 => Ok((OpWidth::W16, 2)),
            MemWidth::B4 => Ok((OpWidth::W32, 4)),
            MemWidth::B8 => Ok((OpWidth::W64, 8)),
            _ => Err(LowerError::UnsupportedOp {
                op: format!("AArch64 scalar memory width {width:?}"),
            }),
        }
    }

    /// Call the callback in the guest state at `callback`. Arguments 2 to 5 are
    /// in `ADDR`, `HI`, `RHS` and `B0`; `sixth` is a constant. The function
    /// leaves at `guest_pc` if the callback is missing or fails.
    pub(super) fn emit_checked_call(
        &mut self,
        guest_pc: u64,
        callback: i32,
        receiver: Receiver,
        outcome: Outcome,
        sixth: Option<i64>,
    ) -> Result<(), LowerError> {
        {
            let mut e = self.asm();
            e.emit_mov_rm(ACC, STATE, callback, OpWidth::W64);
            e.emit_test_rr(ACC, ACC, OpWidth::W64);
        }
        let missing = self.emit_jcc_placeholder(X86Cond::E);
        let live = self.homes.live_temporaries(self.operation);
        self.emit_spill(&live)?;
        if let Some(value) = sixth {
            self.emit_mov_imm(PhysReg::R9, value, OpWidth::W64);
        }
        let returns_pair = outcome == Outcome::Value;
        match receiver {
            Receiver::State => self.emit_state_helper_call(ACC, returns_pair),
            Receiver::Context => self.emit_ctx_helper_call(ACC, returns_pair),
        }
        self.emit_reload(&live)?;
        let mut failures = vec![missing];
        let status = match outcome {
            Outcome::Status => Some(ACC),
            Outcome::Value => Some(HI),
            Outcome::Result => None,
        };
        if let Some(status) = status {
            self.asm().emit_test_rr(status, status, OpWidth::W64);
            failures.push(self.emit_jcc_placeholder(X86Cond::E));
        }
        self.emit_cold_path(failures, move |s| {
            s.emit_fault_bail(guest_pc);
            Ok(())
        });
        Ok(())
    }

    /// The frame block for arguments and results of callbacks.
    pub(super) fn call_block(&mut self) -> i32 {
        match self.call_block {
            Some(block) => block,
            None => {
                let block = self.frame_slot(64);
                self.call_block = Some(block);
                block
            }
        }
    }

    /// `load_fn(ctx, address, size, signed) -> { ACC: value, HI: ok }`.
    pub(super) fn emit_load_call(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
        signed: bool,
    ) -> Result<(), LowerError> {
        self.emit_copy(ADDR, address, OpWidth::W64);
        self.emit_mov_imm(HI, size, OpWidth::W64);
        self.emit_mov_imm(RHS, i64::from(signed), OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::LOAD_FN_OFFSET,
            Receiver::Context,
            Outcome::Value,
            None,
        )
    }

    /// `store_fn(ctx, address, HI, size) -> ok`.
    pub(super) fn emit_store_call(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_copy(ADDR, address, OpWidth::W64);
        self.emit_mov_imm(RHS, size, OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::STORE_FN_OFFSET,
            Receiver::Context,
            Outcome::Status,
            None,
        )
    }

    /// Load `size` bytes, extended to 64 bits.
    pub(super) fn emit_host_load(&mut self, dst: PhysReg, mem: Mem, size: i64, signed: bool) {
        let from = match size {
            1 => OpWidth::W8,
            2 => OpWidth::W16,
            4 => OpWidth::W32,
            _ => OpWidth::W64,
        };
        let mut e = self.asm();
        let Some(index) = mem.index else {
            match (from, signed) {
                (OpWidth::W64, _) | (OpWidth::W32, false) => {
                    e.emit_mov_rm(dst, mem.base, mem.disp, from)
                }
                (_, true) => e.emit_movsx_rm_disp(
                    dst,
                    mem.base,
                    mem.disp,
                    DispSize::Auto,
                    from,
                    OpWidth::W64,
                ),
                (_, false) => e.emit_movzx_rm_disp(
                    dst,
                    mem.base,
                    mem.disp,
                    DispSize::Auto,
                    from,
                    OpWidth::W32,
                ),
            }
            return;
        };
        let (base, disp, auto) = (Some(mem.base), mem.disp, DispSize::Auto);
        match (from, signed) {
            (OpWidth::W64, _) | (OpWidth::W32, false) => {
                e.emit_mov_rm_sib_disp(dst, base, index, 1, disp, auto, from)
            }
            (_, true) => {
                e.emit_movsx_rm_sib_disp(dst, base, index, 1, disp, auto, from, OpWidth::W64)
            }
            (_, false) => {
                e.emit_movzx_rm_sib_disp(dst, base, index, 1, disp, auto, from, OpWidth::W32)
            }
        }
    }

    pub(super) fn lower_load(
        &mut self,
        guest_pc: u64,
        dst: VReg,
        addr: &Address,
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<(), LowerError> {
        let (_, size) = Self::scalar_mem_width(width)?;
        let signed = matches!(sign, SignExtend::Sign);
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_load_call(guest_pc, address, size, signed)?;
            s.write_gpr(dst, ACC)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let inline = move |s: &mut Self, mem: Mem| {
            if s.is_vector_value(dst) && size >= 4 && !signed {
                let work = s.dst_vector(dst, X0);
                if size == 4 {
                    s.load_vector32(work, mem);
                } else {
                    s.load_vector64(work, mem);
                }
                s.write_vector(dst, work)
            } else {
                let work = s.dst_gpr(dst, ACC);
                s.emit_host_load(work, mem, size, signed);
                s.write_gpr(dst, work)
            }
        };
        let translation = self.begin_access(guest_pc, addr, size, false)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }

    /// The operand of a store of `size` bytes, in `HI` if it has no register.
    fn read_stored(&mut self, src: VReg, size: i64) -> Result<Stored, LowerError> {
        let width = if size == 8 {
            OpWidth::W64
        } else {
            OpWidth::W32
        };
        if let Some(value) = immediate(&SrcOperand::Reg(src), width)
            && i32::try_from(value).is_ok()
        {
            return Ok(Stored::Immediate(value));
        }
        if size >= 4
            && let Some(home) = self.home(src)
            && home.is_xmm()
        {
            return Ok(Stored::Vector(home));
        }
        Ok(Stored::General(self.read_gpr(src, HI)?))
    }

    pub(super) fn emit_host_store(&mut self, mem: Mem, value: Stored, size: i64) {
        let width = match size {
            1 => OpWidth::W8,
            2 => OpWidth::W16,
            4 => OpWidth::W32,
            _ => OpWidth::W64,
        };
        let Mem { base, index, disp } = mem;
        let auto = DispSize::Auto;
        let mut e = self.asm();
        match (value, index) {
            (Stored::Vector(src), _) if size == 4 => self.store_vector32(mem, src),
            (Stored::Vector(src), _) => self.store_vector64(mem, src),
            (Stored::General(src), Some(index)) => {
                e.emit_mov_mr_sib_disp(Some(base), index, 1, disp, auto, src, width)
            }
            (Stored::General(src), None) => e.emit_mov_mr(base, disp, src, width),
            (Stored::Immediate(value), Some(index)) => {
                e.emit_mov_mi_sib_disp(Some(base), index, 1, disp, auto, value, width)
            }
            (Stored::Immediate(value), None) => e.emit_mov_mi_disp(base, disp, auto, value, width),
        }
    }

    /// Copy a stored value to a general register.
    fn emit_stored_value(&mut self, dst: PhysReg, value: Stored) {
        match value {
            Stored::Immediate(value) => self.emit_mov_imm(dst, value, OpWidth::W64),
            Stored::General(src) => self.emit_copy(dst, src, OpWidth::W64),
            Stored::Vector(src) => self.vector_to_gpr(dst, src),
        }
    }

    pub(super) fn lower_store(
        &mut self,
        guest_pc: u64,
        src: VReg,
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let (_, size) = Self::scalar_mem_width(width)?;
        let value = self.read_stored(src, size)?;
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_stored_value(HI, value);
            s.emit_store_call(guest_pc, address, size)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let inline = move |s: &mut Self, mem: Mem| {
            s.emit_host_store(mem, value, size);
            Ok(())
        };
        let translation = self.begin_access(guest_pc, addr, size, true)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }

    /// `pair_load_fn(ctx, address, size, &first, &second) -> ok`, which checks
    /// both halves before it reads either. The values are left in the call
    /// block.
    pub(super) fn emit_pair_load_call(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
    ) -> Result<i32, LowerError> {
        let block = self.call_block();
        self.emit_copy(ADDR, address, OpWidth::W64);
        self.emit_mov_imm(HI, size, OpWidth::W64);
        {
            let mut e = self.asm();
            e.emit_lea(RHS, PhysReg::Rbp, block);
            e.emit_lea(B0, PhysReg::Rbp, block + 8);
        }
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::PAIR_LOAD_FN_OFFSET,
            Receiver::Context,
            Outcome::Status,
            None,
        )?;
        Ok(block)
    }

    /// `pair_store_fn(ctx, address, HI, RHS, size) -> ok`, which checks both
    /// halves before it writes either.
    pub(super) fn emit_pair_store_call(
        &mut self,
        guest_pc: u64,
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        self.emit_copy(ADDR, address, OpWidth::W64);
        self.emit_mov_imm(B0, size, OpWidth::W64);
        self.emit_checked_call(
            guest_pc,
            Aarch64GuestRegs::PAIR_STORE_FN_OFFSET,
            Receiver::Context,
            Outcome::Status,
            None,
        )
    }

    /// Load both registers of a pair through callbacks. A fault in the second
    /// half changes neither.
    fn emit_checked_pair_load(
        &mut self,
        guest_pc: u64,
        dsts: [VReg; 2],
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        let block = self.call_block();
        if self.atomic_pair_helpers {
            self.emit_pair_load_call(guest_pc, address, size)?;
        } else {
            self.asm()
                .emit_mov_mr(PhysReg::Rbp, block + 16, address, OpWidth::W64);
            for half in 0..2 {
                {
                    let mut e = self.asm();
                    e.emit_mov_rm(ADDR, PhysReg::Rbp, block + 16, OpWidth::W64);
                    e.emit_add_ri(ADDR, half * size, OpWidth::W64);
                }
                self.emit_load_call(guest_pc, ADDR, size, false)?;
                let slot = block + 8 * half as i32;
                self.asm()
                    .emit_mov_mr(PhysReg::Rbp, slot, ACC, OpWidth::W64);
            }
        }
        for (dst, slot) in [(dsts[1], block + 8), (dsts[0], block)] {
            self.asm()
                .emit_mov_rm(ACC, PhysReg::Rbp, slot, OpWidth::W64);
            self.write_gpr(dst, ACC)?;
        }
        Ok(())
    }

    pub(super) fn lower_load_pair(
        &mut self,
        guest_pc: u64,
        dsts: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if dsts.into_iter().any(is_vector_register) {
            return self.lower_vector_load_pair(guest_pc, dsts, addr, width);
        }
        let (_, size) = Self::scalar_mem_width(width)?;
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_checked_pair_load(guest_pc, dsts, address, size)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let inline = move |s: &mut Self, mem: Mem| {
            // The home of the first destination may hold the address.
            let mut first = s.dst_gpr(dsts[0], HI);
            if mem.index == Some(first) || dsts[0] == dsts[1] {
                first = HI;
            }
            let second = s.dst_gpr(dsts[1], RHS);
            s.emit_host_load(first, mem, size, false);
            s.emit_host_load(second, mem.offset(size as i32), size, false);
            s.write_gpr(dsts[1], second)?;
            s.write_gpr(dsts[0], first)
        };
        let translation = self.begin_access(guest_pc, addr, 2 * size, false)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }

    /// Store both registers of a pair through callbacks. Without the callback
    /// for pairs, a fault in the second half leaves the first one written, and
    /// the instruction starts again.
    fn emit_checked_pair_store(
        &mut self,
        guest_pc: u64,
        srcs: [VReg; 2],
        address: PhysReg,
        size: i64,
    ) -> Result<(), LowerError> {
        if self.atomic_pair_helpers {
            self.load_vreg_to(srcs[0], HI, OpWidth::W64)?;
            self.load_vreg_to(srcs[1], RHS, OpWidth::W64)?;
            return self.emit_pair_store_call(guest_pc, address, size);
        }
        let block = self.call_block();
        self.asm()
            .emit_mov_mr(PhysReg::Rbp, block, address, OpWidth::W64);
        for (half, src) in srcs.into_iter().enumerate() {
            {
                let mut e = self.asm();
                e.emit_mov_rm(ADDR, PhysReg::Rbp, block, OpWidth::W64);
                e.emit_add_ri(ADDR, half as i64 * size, OpWidth::W64);
            }
            self.load_vreg_to(src, HI, OpWidth::W64)?;
            self.emit_store_call(guest_pc, ADDR, size)?;
        }
        Ok(())
    }

    pub(super) fn lower_store_pair(
        &mut self,
        guest_pc: u64,
        srcs: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        if srcs.into_iter().any(is_vector_register) {
            return self.lower_vector_store_pair(guest_pc, srcs, addr, width);
        }
        let (_, size) = Self::scalar_mem_width(width)?;
        let callback = move |s: &mut Self, address: PhysReg| {
            s.emit_checked_pair_store(guest_pc, srcs, address, size)
        };
        if !self.fast_tlb_enabled {
            let address = self.guest_address(addr, guest_pc)?;
            return callback(self, address);
        }
        let first = self.read_stored(srcs[0], size)?;
        let inline = move |s: &mut Self, mem: Mem| {
            s.emit_host_store(mem, first, size);
            // The second value may use HI again, since the first one is stored.
            let second = s.read_stored(srcs[1], size)?;
            s.emit_host_store(mem.offset(size as i32), second, size);
            Ok(())
        };
        let translation = self.begin_access(guest_pc, addr, 2 * size, true)?;
        inline(self, translation.mem)?;
        self.finish_access(guest_pc, translation, inline, callback);
        Ok(())
    }
}
