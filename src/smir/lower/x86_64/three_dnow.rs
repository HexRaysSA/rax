//! Native JIT lowering for all 22 `OpKind::X86ThreeDNow` (3DNow! / 3DNow!+)
//! operations (both register-register and memory-source forms).
//!
//! Invokes a pure, non-faulting C-ABI leaf evaluator backed directly by
//! [`crate::smir::interpret::SmirInterpreter::x86_three_d_now_eval`] while
//! preserving every guest GPR, `RFLAGS`, `MM0..MM7`, active vector state, and
//! 16-byte System V stack alignment. Requires zero host 3DNow! silicon and zero
//! `GuestRegs` layout changes.

#[cfg(feature = "smir-jit")]
use std::collections::HashMap;

use super::{X86_64Lowerer, X86Emitter};
#[cfg(feature = "smir-jit")]
use crate::smir::ir::SmirBlock;
#[cfg(feature = "smir-jit")]
use crate::smir::ir::ops::X86X87ControlKind;
use crate::smir::ir::ops::{OpKind, SmirOp, X86ThreeDNowKind};
use crate::smir::ir::types::{ArchReg, OpWidth, VReg, X86Reg};
#[cfg(feature = "smir-jit")]
use crate::smir::ir::types::{MemWidth, SignExtend, VecWidth};
use crate::smir::lower::regalloc::PhysReg;
use crate::smir::lower::{LowerError, X86_GUEST_MM_OFFSET, X86_STATE_PTR_AT_RBP};

fn encode_three_dnow_kind(kind: X86ThreeDNowKind) -> u32 {
    match kind {
        X86ThreeDNowKind::Pf2Iw => 0,
        X86ThreeDNowKind::PfNAcc => 1,
        X86ThreeDNowKind::PfPNAcc => 2,
        X86ThreeDNowKind::Pi2Fw => 3,
        X86ThreeDNowKind::Pf2Id => 4,
        X86ThreeDNowKind::PfAcc => 5,
        X86ThreeDNowKind::PfAdd => 6,
        X86ThreeDNowKind::PfCmpEq => 7,
        X86ThreeDNowKind::PfCmpGe => 8,
        X86ThreeDNowKind::PfCmpGt => 9,
        X86ThreeDNowKind::PfMax => 10,
        X86ThreeDNowKind::PfMin => 11,
        X86ThreeDNowKind::PfMul => 12,
        X86ThreeDNowKind::PfRcp => 13,
        X86ThreeDNowKind::PfRcpIt1 => 14,
        X86ThreeDNowKind::PfRcpIt2 => 15,
        X86ThreeDNowKind::PfRsqIt1 => 16,
        X86ThreeDNowKind::PfRsqrt => 17,
        X86ThreeDNowKind::PfSub => 18,
        X86ThreeDNowKind::PfSubR => 19,
        X86ThreeDNowKind::Pi2Fd => 20,
        X86ThreeDNowKind::PmulHrw => 21,
    }
}

fn decode_three_dnow_kind(tag: u32) -> Option<X86ThreeDNowKind> {
    Some(match tag {
        0 => X86ThreeDNowKind::Pf2Iw,
        1 => X86ThreeDNowKind::PfNAcc,
        2 => X86ThreeDNowKind::PfPNAcc,
        3 => X86ThreeDNowKind::Pi2Fw,
        4 => X86ThreeDNowKind::Pf2Id,
        5 => X86ThreeDNowKind::PfAcc,
        6 => X86ThreeDNowKind::PfAdd,
        7 => X86ThreeDNowKind::PfCmpEq,
        8 => X86ThreeDNowKind::PfCmpGe,
        9 => X86ThreeDNowKind::PfCmpGt,
        10 => X86ThreeDNowKind::PfMax,
        11 => X86ThreeDNowKind::PfMin,
        12 => X86ThreeDNowKind::PfMul,
        13 => X86ThreeDNowKind::PfRcp,
        14 => X86ThreeDNowKind::PfRcpIt1,
        15 => X86ThreeDNowKind::PfRcpIt2,
        16 => X86ThreeDNowKind::PfRsqIt1,
        17 => X86ThreeDNowKind::PfRsqrt,
        18 => X86ThreeDNowKind::PfSub,
        19 => X86ThreeDNowKind::PfSubR,
        20 => X86ThreeDNowKind::Pi2Fd,
        21 => X86ThreeDNowKind::PmulHrw,
        _ => return None,
    })
}

/// Pure leaf C-ABI evaluator for 3DNow! operations. Never faults, never
/// panics, and matches [`SmirInterpreter::x86_three_d_now_eval`] bit-for-bit.
extern "C" fn rax_jit_three_dnow_eval(kind_tag: u32, first: u64, second: u64) -> u64 {
    let Some(kind) = decode_three_dnow_kind(kind_tag) else {
        return 0;
    };
    crate::smir::interpret::SmirInterpreter::x86_three_d_now_eval(kind, first, second)
}

/// Check whether a 3-op `[VLoad(V64, tmp), X86ThreeDNow { dst: mm, src1: mm, src2: tmp }, EnterMmx]`
/// memory-source sequence is valid at `idx`.
#[cfg(feature = "smir-jit")]
pub(crate) fn x86_jit_three_dnow_memory_sequence_len(
    block: &SmirBlock,
    idx: usize,
    allow_mem: bool,
    virtual_definitions: &HashMap<VReg, usize>,
    virtual_uses: &HashMap<VReg, usize>,
) -> Option<usize> {
    if !allow_mem {
        return None;
    }
    let ops = block.ops.get(idx..idx.checked_add(3)?)?;
    let pc = ops[0].guest_pc;
    if ops[1].guest_pc != pc || ops[2].guest_pc != pc {
        return None;
    }
    let OpKind::VLoad {
        dst: tmp,
        addr,
        width: VecWidth::V64,
    } = &ops[0].kind
    else {
        return None;
    };
    if !matches!(tmp, VReg::Virtual(_))
        || virtual_definitions.get(tmp) != Some(&1)
        || virtual_uses.get(tmp) != Some(&1)
        || !crate::smir::lower::runtime::x86_jit_mem_address_shape_valid(addr)
    {
        return None;
    }
    let OpKind::X86ThreeDNow {
        dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(dst_idx @ 0..=7))),
        src1: VReg::Arch(ArchReg::X86(X86Reg::Mm(src1_idx @ 0..=7))),
        src2,
        ..
    } = &ops[1].kind
    else {
        return None;
    };
    if dst_idx != src1_idx || src2 != tmp || ops[1].x86_hint.is_some() {
        return None;
    }
    let OpKind::X86X87Control {
        kind: X86X87ControlKind::EnterMmx,
        addr: None,
    } = ops[2].kind
    else {
        return None;
    };
    if ops[2].x86_hint.is_some() {
        return None;
    }
    Some(3)
}

impl X86_64Lowerer {
    /// Emit a pure C-ABI call to `rax_jit_three_dnow_eval(kind_tag, mm[src1], second)`
    /// where `second` comes either from `GuestRegs.mm[src2]` (`src2_mm = Some`)
    /// or from caller's `[rsp]` (`src2_mm = None`, after `lea rsp, [rsp-16]` + load).
    fn emit_three_dnow_call(
        &mut self,
        kind: X86ThreeDNowKind,
        dst_mm: u8,
        src1_mm: u8,
        src2_mm: Option<u8>,
    ) {
        let tag = encode_three_dnow_kind(kind);
        self.code.emit_u8(0x50); // push guest RAX
        self.emit_load_state_ptr_rax();
        self.code.emit_u8(0x9C); // pushfq; 16-byte stack aligned (caller stack shifted by +16)
        self.emit_spill_legacy_gprs_to_state_from_rax(8);
        // Always preserve MM0..MM7 (and emit host EMMS) + any live vectors.
        self.emit_helper_mmx_state(PhysReg::Rax, true);
        if self.native_vector_state_active {
            self.emit_helper_vector_state(PhysReg::Rax, true);
        }
        self.code.emit_u8(0xFC); // CLD for Rust ABI

        {
            let mut emitter = X86Emitter::new(&mut self.code);
            // rdi = kind_tag
            emitter.emit_mov_ri(PhysReg::Rdi, i64::from(tag), OpWidth::W32);
            // rsi = GuestRegs.mm[src1_mm]
            emitter.emit_mov_rm(
                PhysReg::Rsi,
                PhysReg::Rax,
                X86_GUEST_MM_OFFSET + i32::from(src1_mm) * 8,
                OpWidth::W64,
            );
            // rdx = GuestRegs.mm[src2_mm] or staged [rsp + 16]
            match src2_mm {
                Some(idx) => {
                    emitter.emit_mov_rm(
                        PhysReg::Rdx,
                        PhysReg::Rax,
                        X86_GUEST_MM_OFFSET + i32::from(idx) * 8,
                        OpWidth::W64,
                    );
                }
                None => {
                    emitter.emit_mov_rm(PhysReg::Rdx, PhysReg::Rsp, 16, OpWidth::W64);
                }
            }
            // movabs rax, rax_jit_three_dnow_eval; call rax
            let fn_addr = rax_jit_three_dnow_eval as *const () as usize as i64;
            emitter.emit_mov_ri(PhysReg::Rax, fn_addr, OpWidth::W64);
        }
        self.code.emit_bytes(&[0xFF, 0xD0]); // call rax

        // Reload GuestRegs ptr into RCX, store result to GuestRegs.mm[dst_mm],
        // restore vectors, MMX, GPRs, and RFLAGS.
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_mov_rm(
                PhysReg::Rcx,
                PhysReg::Rbp,
                X86_STATE_PTR_AT_RBP,
                OpWidth::W64,
            );
            emitter.emit_mov_mr(
                PhysReg::Rcx,
                X86_GUEST_MM_OFFSET + i32::from(dst_mm) * 8,
                PhysReg::Rax,
                OpWidth::W64,
            );
        }
        if self.native_vector_state_active {
            self.emit_helper_vector_state(PhysReg::Rcx, false);
        }
        self.emit_helper_mmx_state(PhysReg::Rcx, false);
        self.emit_reload_all(PhysReg::Rcx);
        self.code.emit_u8(0x9D); // popfq
        self.emit_flag_preserving_stack_pop8();
    }

    /// Lower a register-register `OpKind::X86ThreeDNow` op.
    pub(crate) fn lower_three_dnow(&mut self, op: &SmirOp) -> Result<bool, LowerError> {
        let OpKind::X86ThreeDNow {
            dst,
            src1,
            src2,
            kind,
        } = &op.kind
        else {
            return Ok(false);
        };
        let (
            VReg::Arch(ArchReg::X86(X86Reg::Mm(dst_mm @ 0..=7))),
            VReg::Arch(ArchReg::X86(X86Reg::Mm(src1_mm @ 0..=7))),
            VReg::Arch(ArchReg::X86(X86Reg::Mm(src2_mm @ 0..=7))),
        ) = (dst, src1, src2)
        else {
            return Err(LowerError::InvalidOperand {
                op: "X86ThreeDNow".to_string(),
                operand: "requires architectural MM0..MM7 operands".to_string(),
            });
        };
        if dst_mm != src1_mm || op.x86_hint.is_some() {
            return Err(LowerError::InvalidOperand {
                op: "X86ThreeDNow".to_string(),
                operand: "requires destructive dst == src1 and no hint".to_string(),
            });
        }
        self.emit_three_dnow_call(*kind, *dst_mm, *src1_mm, Some(*src2_mm));
        Ok(true)
    }

    /// Lower a helper-backed 3-op memory-source 3DNow! sequence
    /// `[VLoad(V64, tmp), X86ThreeDNow { dst: mm, src1: mm, src2: tmp }, EnterMmx]`.
    #[cfg(feature = "smir-jit")]
    pub(crate) fn try_lower_jit_three_dnow_memory_source(
        &mut self,
        block: &SmirBlock,
        idx: usize,
        virtual_definitions: &HashMap<VReg, usize>,
        virtual_uses: &HashMap<VReg, usize>,
    ) -> Result<Option<usize>, LowerError> {
        let Some(consumed) = x86_jit_three_dnow_memory_sequence_len(
            block,
            idx,
            true,
            virtual_definitions,
            virtual_uses,
        ) else {
            return Ok(None);
        };
        let OpKind::VLoad { addr, .. } = &block.ops[idx].kind else {
            unreachable!("validated 3DNow! memory sequence starts with VLoad")
        };
        let OpKind::X86ThreeDNow {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Mm(dst_mm))),
            kind,
            ..
        } = &block.ops[idx + 1].kind
        else {
            unreachable!("validated 3DNow! memory sequence has X86ThreeDNow at +1")
        };
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, -16);
        }
        self.emit_jit_mem_op(
            block.ops[idx].guest_pc,
            true,
            None,
            Some(16),
            None,
            None,
            None,
            addr,
            MemWidth::B8,
            SignExtend::Zero,
            16,
        )?;
        self.emit_three_dnow_call(*kind, *dst_mm, *dst_mm, None);
        {
            let mut emitter = X86Emitter::new(&mut self.code);
            emitter.emit_lea(PhysReg::Rsp, PhysReg::Rsp, 16);
        }
        // Commit `EnterMmx` after memory load succeeds!
        self.lower_op(&block.ops[idx + 2])?;
        Ok(Some(consumed))
    }
}
