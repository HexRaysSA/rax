//! Guest vector registers that a region loads and stores itself.
//!
//! A region without a frame expects every guest vector register and MXCSR in the
//! host. The entry trampoline, or a routine between two regions, transfers all
//! of them at each entry and each exit. A region with a [`X86VectorFrame`]
//! starts and ends with the vector registers in `GuestRegs`, like a region
//! without vector operations. It loads the registers that it names, and stores
//! those that it changes in front of every exit.

use std::collections::HashMap;

use super::super::jit::SharedCode;
use super::{X86_64Lowerer, X86Emitter};
use crate::regalloc::PhysReg;
use rax_smir::ir::SmirFunction;
use rax_smir::ir::ops::{OpKind, SmirOp, X86OpHint};
use rax_smir::ir::types::{ArchReg, BlockId, VReg, X86Reg};

/// Registers in the host that the code of a transfer handles in place.
const INLINE_REGISTERS: u32 = 2;

/// Guest vector registers of a region, with a bit for each of XMM0-XMM15 or
/// YMM0-YMM15.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86VectorFrame {
    used: u16,
    changed: u16,
    /// Whether an operation depends on MXCSR or sets a flag in it.
    mxcsr: bool,
}

impl X86VectorFrame {
    /// Frame for the blocks of `func` outside `exits`. `is_scalar` says whether
    /// an operation depends neither on a vector register nor on MXCSR. Returns
    /// `None` if the region needs more registers than a frame has.
    pub fn of(
        func: &SmirFunction,
        exits: &HashMap<BlockId, u64>,
        is_scalar: fn(&OpKind) -> bool,
    ) -> Option<Self> {
        // The callee-saved vector registers of this host are not saved at the
        // entry of a region without vector registers.
        if cfg!(windows) {
            return None;
        }
        let mut frame = Self {
            used: 0,
            changed: 0,
            mxcsr: false,
        };
        func.blocks
            .iter()
            .filter(|block| !exits.contains_key(&block.id))
            .flat_map(|block| &block.ops)
            .all(|op| {
                frame.mxcsr |= !is_scalar(&op.kind) && !is_independent_of_mxcsr(&op.kind);
                frame.add_registers(op)
            })
            .then_some(frame)
    }

    /// Add the registers of `op`. Returns whether a frame can have them.
    fn add_registers(&mut self, op: &SmirOp) -> bool {
        let dests = op.kind.dests();
        let registers = dests.iter().map(|&register| (register, true));
        let sources = op.kind.source_vregs();
        let registers = registers.chain(sources.iter().map(|&register| (register, false)));
        for (register, is_dest) in registers {
            let VReg::Arch(ArchReg::X86(register)) = register else {
                continue;
            };
            let bit = match register {
                X86Reg::Xmm(index @ 0..=15) | X86Reg::Ymm(index @ 0..=15) => 1 << index,
                X86Reg::Xmm(_) | X86Reg::Ymm(_) | X86Reg::Zmm(_) | X86Reg::K(_) => return false,
                _ => continue,
            };
            self.used |= bit;
            if is_dest {
                self.changed |= bit;
            }
        }
        !matches!(op.x86_hint, Some(X86OpHint::EvexOp { .. }))
            && !super::super::avx10::x86_avx10_sw_bridge_eligible(op)
    }
}

/// Whether a vector operation neither reads nor changes MXCSR. Every operation
/// that is not named here counts as one that does.
fn is_independent_of_mxcsr(kind: &OpKind) -> bool {
    match kind {
        OpKind::VLoad { .. }
        | OpKind::VStore { .. }
        | OpKind::VMov { .. }
        | OpKind::VAnd { .. }
        | OpKind::VAndNot { .. }
        | OpKind::VOr { .. }
        | OpKind::VXor { .. }
        | OpKind::VInterleave { .. }
        | OpKind::VShuffle { .. }
        | OpKind::VByteShuffle { .. }
        | OpKind::VBroadcast { .. }
        | OpKind::VInsertLane { .. }
        | OpKind::VExtractLane { .. }
        | OpKind::VShift { .. }
        | OpKind::VPackSat { .. }
        | OpKind::VAddSubSat { .. }
        | OpKind::VSadBytes { .. }
        | OpKind::X86MovMask { .. }
        | OpKind::X86MovdQ { .. }
        | OpKind::X86PackedAlignRight { .. }
        | OpKind::X86PackedShift { .. }
        | OpKind::X86PackedShiftImm { .. }
        | OpKind::X86PackedShuffleImm { .. } => true,
        OpKind::VAdd { elem, .. }
        | OpKind::VSub { elem, .. }
        | OpKind::VMul { elem, .. }
        | OpKind::VDiv { elem, .. }
        | OpKind::VMax { elem, .. }
        | OpKind::VMin { elem, .. }
        | OpKind::VUnary { elem, .. }
        | OpKind::VCmp { elem, .. } => !elem.is_float(),
        _ => false,
    }
}

impl X86_64Lowerer {
    /// Let the region load and store its vector registers. The caller enters it
    /// without vector registers in the host.
    pub fn set_vector_frame(&mut self, frame: Option<X86VectorFrame>) {
        self.vector_frame = frame;
    }

    /// Whether host vector registers have guest values at the exits of the
    /// region.
    pub(in super::super) fn exits_with_vectors(&self) -> bool {
        self.preserve_vector_mem_helpers && self.vector_frame.is_none()
    }

    /// Registers to store in the state or to load from it. Those that the
    /// region does not change are always up to date there.
    pub(super) fn frame_registers(&self, store: bool) -> impl Iterator<Item = u8> + use<> {
        let mask = match self.vector_frame {
            Some(frame) if store => frame.changed,
            Some(frame) => frame.used,
            None => u16::MAX,
        };
        (0..16u8).filter(move |index| mask >> index & 1 != 0)
    }

    /// Whether the host has the guest MXCSR within the region.
    pub(super) fn has_guest_mxcsr(&self) -> bool {
        self.vector_frame.is_none_or(|frame| frame.mxcsr)
    }

    /// Load the registers of the frame at an entry, or store them at an exit.
    /// No general register and no flag changes.
    pub(in super::super) fn emit_vector_frame(&mut self, store: bool) {
        let Some(frame) = self.vector_frame else {
            return;
        };
        let count = self.frame_registers(store).count() as u32;
        if count == 0 && !frame.mxcsr && !(store && self.avx_ymm16_vector_state) {
            return;
        }
        if count <= INLINE_REGISTERS && !frame.mxcsr {
            self.emit_vector_frame_transfer(store);
        } else {
            self.emit_shared_call(SharedCode::VectorFrame { store });
        }
    }

    /// Body of [`SharedCode::VectorFrame`].
    pub(in super::super) fn emit_vector_frame_transfer(&mut self, store: bool) {
        X86Emitter::new(&mut self.code).emit_push(PhysReg::Rax);
        self.emit_load_state_ptr_rax();
        self.emit_helper_vector_state(PhysReg::Rax, store);
        if store && self.avx_ymm16_vector_state {
            self.code.emit_bytes(&[0xC5, 0xF8, 0x77]); // vzeroupper
        }
        X86Emitter::new(&mut self.code).emit_pop(PhysReg::Rax);
    }
}
