//! Loads of a vector register that the last access has stored.
//!
//! A compiler that has run out of vector registers keeps values on the stack, and
//! often reads one again right behind its store. The host then waits for the store.
//! In a fast copy of a [page loop](super::page_loops), both accesses use the same
//! translation, so that equal displacements mean the same bytes and the load cannot
//! fault. The load becomes a copy of the register.
//!
//! No other access may be between the two. The load then can take place at the same
//! time as the store, so no other processor can tell that it did not read memory
//! (Intel SDM Vol. 3A, 10.2.3.5). Behind another load, a store of another processor
//! could already have replaced the value: if the other load has seen something that
//! this processor wrote later, x86 requires the newer value.

use crate::ir::SmirBlock;
use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{Address, ArchReg, VReg, VecWidth, X86Reg};
use crate::optimize::page_loops::single_operand;

use super::super::x86_simd::vectors_written;
use super::RegionEmitter;
use super::liveness::may_exit;
use super::vector::is_vector_instruction;

/// An XMM register whose bits 127:0 are what the last access has stored.
#[derive(Clone, Copy, Debug)]
pub(super) struct StoredVector {
    place: Place,
    register: u8,
}

/// The state offset of a translation that contains the base of an operand, and the
/// displacement of the operand.
type Place = (usize, i64);

/// The only operation of an instruction besides the check of its alignment, which
/// the guard of a page loop replaces.
fn single_access(block: &SmirBlock) -> Option<&SmirOp> {
    let is_check = |op: &&SmirOp| matches!(op.kind, OpKind::X86CheckAlignment { .. });
    let mut ops = block.ops.iter().filter(|op| !is_check(op));
    ops.next().filter(|_| ops.next().is_none())
}

impl RegionEmitter<'_> {
    fn place(&self, block: &SmirBlock) -> Option<Place> {
        let pin = self.page_pin(block.id).filter(|pin| pin.has_base)?;
        match single_operand(block)? {
            Address::Direct(_) => Some((pin.slot, 0)),
            Address::BaseOffset { offset, .. } => Some((pin.slot, *offset)),
            _ => None,
        }
    }

    /// The operation that replaces those of `block`, a load of what the last access
    /// has stored.
    pub(super) fn forwarded_load(&self, block: &SmirBlock) -> Option<SmirOp> {
        let stored = self.vectors.stored?;
        let load = single_access(block)?;
        let &OpKind::VLoad {
            dst: dst @ VReg::Arch(ArchReg::X86(X86Reg::Xmm(_))),
            width: width @ VecWidth::V128,
            ..
        } = &load.kind
        else {
            return None;
        };
        // MOVAPS and its relatives keep the upper part of the register, as a copy
        // with the same hint does.
        let is_move = matches!(load.x86_hint, Some(X86OpHint::SseMov { .. }));
        if !is_move || self.place(block) != Some(stored.place) {
            return None;
        }
        let mut copy = load.clone();
        copy.kind = OpKind::VMov {
            dst,
            src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(stored.register))),
            width,
        };
        Some(copy)
    }

    /// Follow what the last access has stored behind the code of `block`.
    pub(super) fn note_stored_vector(&mut self, block: &SmirBlock) {
        if let Some(access) = single_access(block)
            && let OpKind::VStore {
                src: VReg::Arch(ArchReg::X86(X86Reg::Xmm(register))),
                width: VecWidth::V128,
                ..
            } = access.kind
        {
            let place = self.place(block);
            self.vectors.stored = place.map(|place| StoredVector { place, register });
            return;
        }
        let Some(stored) = self.vectors.stored else {
            return;
        };
        let has_access = |kind: &OpKind| {
            kind.reads_memory() || kind.writes_memory() || matches!(kind, OpKind::Fence { .. })
        };
        // The interpreter can run an instruction that is not complete.
        let completes = if is_vector_instruction(&block.ops) {
            self.vectors.is_complete(block.id)
        } else {
            !block.ops.iter().any(|op| may_exit(&op.kind))
        };
        let keeps_register = vectors_written(&block.ops) >> stored.register & 1 == 0;
        if !completes || !keeps_register || block.ops.iter().any(|op| has_access(&op.kind)) {
            self.vectors.stored = None;
        }
    }
}
