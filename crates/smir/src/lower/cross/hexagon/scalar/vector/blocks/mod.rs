//! Vector operations as [`Kernel`]s for the SIMD registers of the host. The
//! other modules define the same operations as loops over 64-bit cells, which
//! remain in use for everything that has no mapping here.
use super::*;
use crate::ir::types::VecCmpCond;
use crate::lower::cross::hexagon::simd::{Kernel, Machine, Scalar, Shift, V};

mod floats;
mod indexed;
mod lanes;
mod permute;
mod products;
mod shifts;

fn element(elem: VecElementType) -> Option<u8> {
    match elem {
        VecElementType::I8 => Some(8),
        VecElementType::I16 => Some(16),
        VecElementType::I32 => Some(32),
        _ => None,
    }
}

fn cell(span: Span) -> Option<usize> {
    span.base(span.cells())
}

/// Blocks per line of a kernel that is not vertical.
const BLOCKS: usize = 8;

impl<H: Host> Compiler<'_, H> {
    fn line(&mut self, reg: VReg, shape: Shape) -> Option<usize> {
        cell(self.vectors.read(reg, shape)?)
    }

    fn vector(&mut self, reg: VReg) -> Option<usize> {
        self.line(reg, Vector)
    }

    /// Prior value of an accumulated register.
    fn previous(&mut self, reg: VReg, enabled: bool) -> Option<Option<usize>> {
        if enabled {
            self.vector(reg).map(Some)
        } else {
            Some(None)
        }
    }

    /// A scalar operand, as a constant if its value is known. `order` tells
    /// whether it selects the order of lanes.
    fn settled(&mut self, operand: &SrcOperand, order: bool) -> Option<SrcOperand> {
        let SrcOperand::Reg(source) = *operand else {
            return Some(operand.clone());
        };
        let cell = match source {
            VReg::Imm(value) => return Some(SrcOperand::Imm(value)),
            VReg::Arch(arch) => arch_cell(arch)?,
            VReg::Virtual(id) => {
                let index = id.0 as usize;
                self.defined.get(index).filter(|defined| **defined)?;
                self.first_temp + index
            }
        };
        Some(match self.host.constant_amount(cell, order) {
            Some(value) => SrcOperand::Imm(value as i64),
            None => operand.clone(),
        })
    }

    /// Compute scalars for one kernel.
    fn scalars<const N: usize>(&mut self, e: Expr, values: [Value; N]) -> Option<[Scalar; N]> {
        let cells = e.generate(self, values.into_iter(), 0, false)?;
        let first = self.first_temp + self.defined.len() + cells.len();
        let mut scalars = [Scalar::Constant(0); N];
        for (index, value) in values.into_iter().enumerate() {
            scalars[index] = match value {
                Value::Constant(value) => Scalar::Constant(value),
                Value::Result(node) => Scalar::Cell((*cells.get(node)?)?),
                Value::Register(VReg::Imm(value)) => Scalar::Constant(value as u64),
                Value::Register(reg) => {
                    let cell = first + index;
                    if cell >= MAX_CELLS {
                        return None;
                    }
                    self.read(A, reg)?;
                    self.host.store(cell, A);
                    self.high_water = self.high_water.max(cell + 1);
                    Scalar::Cell(cell)
                }
                Value::Chunk(_) | Value::ChunkIndex | Value::Prefix => return None,
            };
        }
        Some(scalars)
    }

    /// Emit a kernel and name its results.
    fn finish_blocks<const N: usize>(
        &mut self,
        kernel: Kernel,
        results: [(VReg, Span); N],
    ) -> Option<()> {
        if !self.host.vectors(kernel.widened()) {
            return None;
        }
        for (reg, span) in results {
            self.bind_vector(reg, span)?;
        }
        Some(())
    }

    /// Compute every block of the results from the same block of the inputs.
    fn vertical<const I: usize, const O: usize>(
        &mut self,
        inputs: [usize; I],
        results: [(VReg, Shape); O],
        mut compute: impl FnMut(&mut Kernel, [V; I]) -> Option<[V; O]>,
    ) -> Option<()> {
        let mut spans = Vec::with_capacity(O);
        for (_, shape) in results {
            spans.push(self.vectors.allocate(shape)?);
        }
        let mut code = |machine| {
            let mut kernel = Kernel::new(machine, true);
            for block in 0..kernel.blocks() {
                let values = inputs.map(|cell| kernel.load(cell, block));
                let values = compute(&mut kernel, values)?;
                for (&span, value) in spans.iter().zip(values) {
                    kernel.store(cell(span)?, block, value);
                }
            }
            Some(kernel)
        };
        let machine = self.host.vector_machine()?;
        let mut kernel = code(machine)?;
        if machine.for_halves() != machine && kernel.mostly_narrows() {
            kernel = code(machine.for_halves())?;
        }
        let mut spans = spans.into_iter();
        let results = results.map(|(reg, _)| spans.next().map(|span| (reg, span)));
        let (_, first) = *results.first()?.as_ref()?;
        let mut named = [(VReg::Imm(0), first); O];
        for (name, result) in named.iter_mut().zip(results) {
            *name = result?;
        }
        self.finish_blocks(kernel, named)
    }

    /// Copy a line without a name, or the complement of its bytes. False if
    /// the host has no SIMD registers for it.
    pub(super) fn copy_blocks(&mut self, to: Span, from: Span, complement: bool) -> Option<bool> {
        let Some(machine) = self.host.vector_machine() else {
            return Some(false);
        };
        let mut kernel = Kernel::new(machine, true);
        for block in 0..kernel.blocks() {
            let value = kernel.load(cell(from)?, block);
            let value = if complement { kernel.not(value) } else { value };
            kernel.store(cell(to)?, block, value);
        }
        Some(self.host.vectors(kernel))
    }

    /// Compute blocks of 128 bits from any part of the inputs.
    fn crossing<const O: usize>(
        &mut self,
        results: [VReg; O],
        mut compute: impl FnMut(&mut Kernel, usize) -> Option<[V; O]>,
    ) -> Option<()> {
        let mut kernel = Kernel::new(self.host.vector_machine()?, false);
        let mut named = [(VReg::Imm(0), self.vectors.allocate(Vector)?); O];
        for (index, reg) in results.into_iter().enumerate() {
            let span = if index == 0 {
                named[0].1
            } else {
                self.vectors.allocate(Vector)?
            };
            named[index] = (reg, span);
        }
        for block in 0..BLOCKS {
            let values = compute(&mut kernel, block)?;
            for (&(_, span), value) in named.iter().zip(values) {
                kernel.store(cell(span)?, block, value);
            }
        }
        self.finish_blocks(kernel, named)
    }

    /// Try to execute an operation in SIMD registers. None leaves all names
    /// as they are, so the caller can continue with the loops.
    pub(super) fn vector_blocks(&mut self, op: &OpKind) -> Option<()> {
        match *op {
            K::VCondMove { .. }
            | K::VBroadcast { .. }
            | K::VLane { .. }
            | K::VAdd { .. }
            | K::VSub { .. }
            | K::VMul { .. }
            | K::VMax { .. }
            | K::VMin { .. }
            | K::VNavg { .. }
            | K::VLaneUnary { .. }
            | K::VAddSubMixedSat { .. }
            | K::VCmpToQ { .. }
            | K::VQFromVAndR { .. }
            | K::VMaskZero { .. }
            | K::VBlend { .. }
            | K::VLaneCond { .. }
            | K::VShuffEqQ { .. }
            | K::VSetPredQ { .. }
            | K::VCarry { .. }
            | K::VSatDW { .. } => self.lane_blocks(op),
            K::VShift { .. }
            | K::VShiftAcc { .. }
            | K::VShiftV { .. }
            | K::VRotr { .. }
            | K::VAsrInto { .. }
            | K::VNarrowShiftSat { .. }
            | K::VNarrowShiftV { .. } => self.shift_blocks(op),
            K::VWidenAddSub { .. }
            | K::VWidenMul { .. }
            | K::VMulEvenWiden { .. }
            | K::VMpyHsatAcc { .. }
            | K::VMulShiftSat { .. }
            | K::VMulSubLane { .. }
            | K::VMulSubLaneSh { .. }
            | K::VMulSubLaneFrac { .. }
            | K::VMpaHhSat { .. }
            | K::VMulWord64Pair { .. }
            | K::V6Mpy { .. }
            | K::VReduceMul { .. }
            | K::VPairReduceMul { .. }
            | K::VPairPairReduceMul { .. }
            | K::VSlideReduceMul { .. }
            | K::VRotReduceMulPair { .. } => self.product_blocks(op),
            K::HvxArithmetic(op) => self.float_blocks(op),
            K::HvxConvert(op) => self.conversion_blocks(op),
            K::VPrefixSumQ {
                dst,
                mask_q,
                elem,
                lanes,
            } => {
                let bits = lane_bits(elem, lanes)?;
                self.prefix_sum_blocks(dst, mask_q, bits as u8)
            }
            _ => self.permute_blocks(op),
        }
    }
}
