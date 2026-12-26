//! Gathers and scatters, whose elements have addresses of their own.
//!
//! The code for each element checks its condition and skips the access if it is
//! clear. An element that the fast TLB does not cover makes the helper run the
//! whole instruction. A scatter checks all addresses before it stores the first
//! element.

use std::collections::HashSet;

use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{Address, OpWidth, SignExtend, SrcOperand, VReg};

use super::super::emit::{ConditionBit, ScatterStore};
use super::super::graph::{ANY_PIECE, Bit, Bits, Byte, Id, Inline, NoInline, ZERO_BITS};
use super::super::memory::Miss;
use super::Builder;

/// Conditional accesses whose addresses have no fixed distance.
#[derive(Default)]
pub(super) struct SeparateElements {
    /// All conditional stores of the instruction have addresses of their own.
    pub(super) is_scatter: bool,
    /// Indexes and conditions of loads.
    loads: Vec<(usize, Bit)>,
    /// Indexes and conditions of stores.
    stores: Vec<(usize, Bit)>,
}

impl SeparateElements {
    /// Find out whether the instruction is a scatter.
    pub(super) fn collect(&mut self, ops: &[SmirOp]) {
        let mut bases = HashSet::new();
        for op in ops {
            let OpKind::PredStore { addr, width, .. } = &op.kind else {
                continue;
            };
            let base = match addr {
                Address::Direct(base)
                | Address::SegmentRel {
                    base: Some(base),
                    index: None,
                    disp: 0,
                    ..
                } => *base,
                _ => return,
            };
            let is_own = matches!(base, VReg::Virtual(_)) && bases.insert(base);
            if !is_own || width.bytes() < 4 {
                return;
            }
        }
        self.is_scatter = bases.len() > 1;
    }
}

impl Builder {
    /// Load an element at an address of its own if `condition` is set.
    pub(super) fn gather_element(
        &mut self,
        dst: VReg,
        condition: Bit,
        address: &Address,
        bytes: u32,
        sign: SignExtend,
    ) -> Inline<()> {
        if !matches!(dst, VReg::Virtual(_)) {
            return Err(NoInline);
        }
        let address = self.address(address)?;
        let ids = self.load(address, bytes, Miss::Helper)?;
        let mut value = self.loaded_scalar(&ids, 0, bytes, sign);
        if condition != Bit::Const(true) {
            let index = self.p.loads.len() - 1;
            self.separate.loads.push((index, condition));
            let old = self.read_scalar(dst)?;
            value = self.graph().mux(condition, &value, &old);
        }
        self.write_scalar(dst, &value, OpWidth::W64)
    }

    /// Store an element at an address of its own if `condition` is set.
    pub(super) fn scatter_element(
        &mut self,
        src: &SrcOperand,
        condition: Bit,
        address: &Address,
        bytes: u32,
    ) -> Inline<()> {
        if condition == Bit::Const(false) {
            return Ok(());
        }
        let address = self.address(address)?;
        let value = self.read_operand(src)?;
        if condition != Bit::Const(true) {
            let index = self.p.scatter.len();
            self.separate.stores.push((index, condition));
        }
        self.separate_store(address, &value, bytes)
    }

    /// Store the low `bytes` bytes of a scalar after the addresses of all such
    /// stores are known to be accessible.
    pub(super) fn separate_store(&mut self, address: Id, value: &Bits, bytes: u32) -> Inline<()> {
        let value = self.lane_bytes(value, bytes)?;
        let (data, lane) = match self.vector_lane(&value) {
            Some(place) => place,
            None => {
                let mut piece = ANY_PIECE;
                piece[..value.len()].copy_from_slice(&value);
                (self.graph().register(&piece)?, 0)
            }
        };
        self.p.scatter.push(ScatterStore {
            address,
            data,
            lane,
            bytes,
            condition: None,
        });
        Ok(())
    }

    /// The register and the lane that hold `value`.
    fn vector_lane(&mut self, value: &[Byte]) -> Option<(Id, u32)> {
        let Byte::Of(id, first) = value[0] else {
            return None;
        };
        let is_lane = usize::from(first) % value.len() == 0
            && self.graph().is_vector(id)
            && value
                .iter()
                .zip(first..)
                .all(|(byte, from)| *byte == Byte::Of(id, from));
        is_lane.then_some((id, u32::from(first) / value.len() as u32))
    }

    /// Attach the conditions to the accesses.
    pub(super) fn finish_separate_elements(&mut self) -> Inline<()> {
        let loads = std::mem::take(&mut self.separate.loads);
        let stores = std::mem::take(&mut self.separate.stores);
        let conditions: Vec<Bit> = loads.iter().chain(&stores).map(|(_, bit)| *bit).collect();
        let mut places = self.scalar_bits(&conditions)?.into_iter();
        for (index, _) in &loads {
            self.p.loads[*index].condition = places.next();
        }
        for (index, _) in &stores {
            self.p.scatter[*index].condition = places.next();
        }
        Ok(())
    }

    /// Bits of X registers with the values of `conditions`.
    fn scalar_bits(&mut self, conditions: &[Bit]) -> Inline<Vec<ConditionBit>> {
        let direct: Option<Vec<ConditionBit>> = conditions
            .iter()
            .map(|condition| match condition {
                Bit::Of(id, bit) => {
                    let graph = self.graph();
                    let is_scalar = !graph.is_vector(*id) && graph.as_mux(*id).is_none();
                    is_scalar.then_some((*id, *bit))
                }
                Bit::Const(_) => None,
            })
            .collect();
        if let Some(direct) = direct {
            return Ok(direct);
        }
        if conditions.len() > ZERO_BITS.len() {
            return Err(NoInline);
        }
        let mut bits = ZERO_BITS;
        bits[..conditions.len()].copy_from_slice(conditions);
        let id = self.graph().scalar(&bits)?;
        Ok((0..conditions.len() as u8).map(|bit| (id, bit)).collect())
    }
}
