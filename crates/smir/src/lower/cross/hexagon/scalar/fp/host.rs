//! Operations that the host computes in its floating point registers.
use super::super::super::float::{FloatOp, Kind};
use super::*;

impl<H: Host> Compiler<'_, H> {
    /// Lower an operation to one of the host. False if the host has none, and
    /// nothing is emitted in that case.
    pub(super) fn host_floating(&mut self, op: &OpKind) -> Option<bool> {
        let (dst, operation, sources) = match *op {
            OpKind::HexFp {
                dst,
                src1,
                src2,
                op,
            } => (dst, FloatOp::Scalar(op), [src1, src2, src1]),
            OpKind::HexFp3 {
                dst,
                src1,
                src2,
                src3,
                negate_product,
                lib,
            } => {
                let operation = FloatOp::Fused {
                    subtract: negate_product,
                    library: lib,
                };
                (dst, operation, [src1, src2, src3])
            }
            _ => return Some(false),
        };
        if !self.host.computes(operation) {
            return Some(false);
        }
        let count = operation.operands();
        for (index, &source) in sources.iter().enumerate() {
            let source = if index < count { source } else { sources[0] };
            self.read(A, source)?;
            self.host.store(SCRATCH + index, A);
        }
        if operation.rounds() {
            self.read(A, VReg::Arch(ArchReg::Hexagon(HexagonReg::Usr)))?;
            self.host.store(SCRATCH + 3, A);
        }
        self.host.float(operation, SCRATCH)?;
        self.host.store(SCRATCH, A);
        if operation.raises() {
            self.host.copy(A, B, W64);
            self.host.load(B, STICKY);
            self.host.binary(Or, W64);
            self.host.store(STICKY, A);
        }
        self.host.load(A, SCRATCH);
        if matches!(operation.shape().0, Kind::Compare(_)) {
            // A predicate has eight equal bits.
            self.host.copy(C, A, W64);
            self.host.immediate(A, 0xff);
            self.host.immediate(B, 0);
            self.host.select();
        }
        self.write(dst, W64)?;
        Some(true)
    }
}
