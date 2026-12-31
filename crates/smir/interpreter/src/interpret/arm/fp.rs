//! Floating-point operations of AArch64 guests.
//!
//! The generic operations of the IR do not define rounding, NaNs or status. For
//! an AArch64 guest they mean the instruction with the same name: the result
//! follows `FPCR`, the exceptions of every element accumulate in `FPSR`, and a
//! result in a V register clears the bits above it (Arm ARM DDI 0487,
//! `shared/functions/float`).

use super::arithmetic::{ArmFpOperation, rounding};
use super::format::half_control;
use super::*;
use rax_smir::ir::types::FpPrecision;

/// The format of an element with the `FPCR` that its operations observe.
#[derive(Clone, Copy)]
struct ElementFormat {
    encoding: X86SimdFpFormat,
    control: u32,
}

impl ElementFormat {
    fn new(precision: FpPrecision, control: u32) -> Option<Self> {
        let (encoding, control) = match precision {
            FpPrecision::F16 => (X86_SIMD_F16, half_control(control)),
            FpPrecision::F32 => (X86_SIMD_F32, control),
            FpPrecision::F64 => (X86_SIMD_F64, control),
            FpPrecision::F80 => return None,
        };
        Some(Self { encoding, control })
    }

    fn mask(self) -> u64 {
        u64::MAX >> (64 - self.encoding.total_bits)
    }

    fn sign(self) -> u64 {
        1 << (self.encoding.total_bits - 1)
    }
}

/// An operation on one element of each source.
#[derive(Clone, Copy)]
enum ElementOperation {
    Arithmetic(ArmFpOperation),
    /// `±first * second ± third`, rounded once.
    Fused {
        negate_product: bool,
        negate_accumulator: bool,
    },
    /// `number` selects the variant that returns the number if the other
    /// operand is a quiet NaN.
    MinMax {
        maximum: bool,
        number: bool,
    },
    Absolute,
    Negate,
    RoundToIntegral(FpRoundMode),
}

impl ElementOperation {
    /// The encoding of the result and the exceptions, as in `FPSR`.
    fn evaluate(self, sources: [u64; 3], format: ElementFormat) -> (u64, u32) {
        let [first, second, third] = sources.map(|source| source & format.mask());
        let ElementFormat { encoding, control } = format;
        let sign = |negate: bool| if negate { format.sign() } else { 0 };
        match self {
            Self::Arithmetic(operation) => SmirInterpreter::arm_eval_arithmetic_format(
                operation, first, second, encoding, control,
            ),
            Self::Fused {
                negate_product,
                negate_accumulator,
            } => SmirInterpreter::arm_eval_fused_format(
                third ^ sign(negate_accumulator),
                first ^ sign(negate_product),
                second,
                encoding,
                control,
            ),
            Self::MinMax { maximum, number } => SmirInterpreter::arm_eval_minmax_format(
                first, second, encoding, maximum, number, control,
            ),
            Self::Absolute => (first & !format.sign(), 0),
            Self::Negate => (first ^ format.sign(), 0),
            Self::RoundToIntegral(mode) => SmirInterpreter::arm_eval_round_integral_format(
                first,
                encoding,
                rounding_mode(mode, control),
                false,
                control,
            ),
        }
    }
}

/// An operation on a scalar or on every lane of vectors.
struct Elementwise {
    dst: VReg,
    sources: [VReg; 3],
    operation: ElementOperation,
    precision: FpPrecision,
    /// The number of lanes of a vector operation.
    lanes: Option<u8>,
}

impl Elementwise {
    fn scalar(
        dst: VReg,
        sources: [VReg; 3],
        operation: ElementOperation,
        precision: FpPrecision,
    ) -> Self {
        Self {
            dst,
            sources,
            operation,
            precision,
            lanes: None,
        }
    }

    /// `None` for integer elements.
    fn vector(
        dst: VReg,
        sources: [VReg; 3],
        operation: ElementOperation,
        elem: VecElementType,
        lanes: u8,
    ) -> Option<Self> {
        Some(Self {
            dst,
            sources,
            operation,
            precision: element_precision(elem)?,
            lanes: Some(lanes),
        })
    }

    fn of(kind: &OpKind) -> Option<Self> {
        use ArmFpOperation::{Add, Divide, Multiply, SquareRoot, Subtract};
        use ElementOperation::{Absolute, Arithmetic, Fused, MinMax, Negate, RoundToIntegral};

        const NONE: VReg = VReg::Imm(0);
        const FUSED: ElementOperation = Fused {
            negate_product: false,
            negate_accumulator: false,
        };
        let number = |maximum| MinMax {
            maximum,
            number: true,
        };
        let propagating = |maximum| MinMax {
            maximum,
            number: false,
        };
        let operation = match *kind {
            OpKind::FAdd {
                dst,
                src1,
                src2,
                precision,
            } => Self::scalar(dst, [src1, src2, NONE], Arithmetic(Add), precision),
            OpKind::FSub {
                dst,
                src1,
                src2,
                precision,
            } => Self::scalar(dst, [src1, src2, NONE], Arithmetic(Subtract), precision),
            OpKind::FMul {
                dst,
                src1,
                src2,
                precision,
            } => Self::scalar(dst, [src1, src2, NONE], Arithmetic(Multiply), precision),
            OpKind::FDiv {
                dst,
                src1,
                src2,
                precision,
            } => Self::scalar(dst, [src1, src2, NONE], Arithmetic(Divide), precision),
            OpKind::FSqrt {
                dst,
                src,
                precision,
            } => Self::scalar(dst, [src, NONE, NONE], Arithmetic(SquareRoot), precision),
            OpKind::FFma {
                dst,
                src1,
                src2,
                src3,
                precision,
            } => Self::scalar(dst, [src1, src2, src3], FUSED, precision),
            OpKind::FMin {
                dst,
                src1,
                src2,
                precision,
            } => Self::scalar(dst, [src1, src2, NONE], number(false), precision),
            OpKind::FMax {
                dst,
                src1,
                src2,
                precision,
            } => Self::scalar(dst, [src1, src2, NONE], number(true), precision),
            OpKind::FAbs {
                dst,
                src,
                precision,
            } => Self::scalar(dst, [src, NONE, NONE], Absolute, precision),
            OpKind::FNeg {
                dst,
                src,
                precision,
            } => Self::scalar(dst, [src, NONE, NONE], Negate, precision),
            OpKind::FRound {
                dst,
                src,
                precision,
                mode,
            } => Self::scalar(dst, [src, NONE, NONE], RoundToIntegral(mode), precision),
            OpKind::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => Self::vector(dst, [src1, src2, NONE], Arithmetic(Add), elem, lanes)?,
            OpKind::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => Self::vector(dst, [src1, src2, NONE], Arithmetic(Subtract), elem, lanes)?,
            OpKind::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => Self::vector(dst, [src1, src2, NONE], Arithmetic(Multiply), elem, lanes)?,
            OpKind::VDiv {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => Self::vector(dst, [src1, src2, NONE], Arithmetic(Divide), elem, lanes)?,
            OpKind::VMax {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => Self::vector(dst, [src1, src2, NONE], propagating(true), elem, lanes)?,
            OpKind::VMin {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed: _,
            } => Self::vector(dst, [src1, src2, NONE], propagating(false), elem, lanes)?,
            OpKind::VFMinMaxNm {
                dst,
                src1,
                src2,
                elem,
                lanes,
                min,
            } => Self::vector(dst, [src1, src2, NONE], number(!min), elem, lanes)?,
            OpKind::VFma {
                dst,
                src1,
                src2,
                acc,
                elem,
                lanes,
                negate_product,
                negate_acc,
            } => {
                let operation = Fused {
                    negate_product,
                    negate_accumulator: negate_acc,
                };
                Self::vector(dst, [src1, src2, acc], operation, elem, lanes)?
            }
            OpKind::VUnary {
                dst,
                src,
                elem,
                lanes,
                op,
            } => {
                let operation = match op {
                    VecUnaryOp::FAbs => Absolute,
                    VecUnaryOp::FNeg => Negate,
                    VecUnaryOp::FSqrt => Arithmetic(SquareRoot),
                    _ => return None,
                };
                Self::vector(dst, [src, NONE, NONE], operation, elem, lanes)?
            }
            _ => return None,
        };
        Some(operation)
    }

    /// Returns `false` if the format has no arithmetic.
    fn execute(self, ctx: &mut SmirContext, control: u32) -> bool {
        let Some(format) = ElementFormat::new(self.precision, control) else {
            return false;
        };
        let Some(lanes) = self.lanes else {
            let sources = self.sources.map(|source| ctx.read_vreg(source));
            let (result, status) = self.operation.evaluate(sources, format);
            write_scalar(ctx, self.dst, result);
            accumulate(ctx, status);
            return true;
        };
        let bits = format.encoding.total_bits;
        let sources = self
            .sources
            .map(|source| SmirInterpreter::read_vec(ctx, source));
        let mut result = [0; 16];
        let mut exceptions = 0;
        for lane in 0..lanes {
            let elements = sources.map(|source| SmirInterpreter::get_lane(&source, lane, bits));
            let (element, status) = self.operation.evaluate(elements, format);
            SmirInterpreter::set_lane(&mut result, lane, bits, element);
            exceptions |= status;
        }
        SmirInterpreter::write_vec(ctx, self.dst, result);
        accumulate(ctx, exceptions);
        true
    }
}

fn element_precision(elem: VecElementType) -> Option<FpPrecision> {
    match elem {
        VecElementType::F16 => Some(FpPrecision::F16),
        VecElementType::F32 => Some(FpPrecision::F32),
        VecElementType::F64 => Some(FpPrecision::F64),
        VecElementType::I8 | VecElementType::I16 | VecElementType::I32 | VecElementType::I64 => {
            None
        }
    }
}

/// The mode of an operation that may name the one in `FPCR`.
fn rounding_mode(mode: FpRoundMode, control: u32) -> FpRoundMode {
    match mode {
        FpRoundMode::Dynamic => rounding(control),
        mode => mode,
    }
}

/// Writes a scalar result, which clears the upper bits of a V register.
fn write_scalar(ctx: &mut SmirContext, dst: VReg, value: u64) {
    ctx.write_vreg(dst, value);
    if let (VReg::Arch(ArchReg::Arm(ArmReg::V(number))), ArchRegState::Aarch64(state)) =
        (dst, &mut ctx.arch_regs)
    {
        state.v[usize::from(number)][1] = 0;
    }
}

/// Adds exceptions to the sticky bits in `FPSR`.
fn accumulate(ctx: &mut SmirContext, status: u32) {
    if let ArchRegState::Aarch64(state) = &mut ctx.arch_regs {
        state.fpsr |= status;
    }
}

impl SmirInterpreter {
    /// Executes a floating-point operation of an AArch64 guest. Returns `false`
    /// without an effect for every other guest and operation.
    pub(in crate::interpret) fn execute_arm_fp(ctx: &mut SmirContext, kind: &OpKind) -> bool {
        let ArchRegState::Aarch64(state) = &ctx.arch_regs else {
            return false;
        };
        let control = state.fpcr;
        if let Some(operation) = Elementwise::of(kind) {
            return operation.execute(ctx, control);
        }
        match *kind {
            OpKind::FCmp {
                src1,
                src2,
                precision,
                signaling,
            } => {
                let Some(format) = ElementFormat::new(precision, control) else {
                    return false;
                };
                let (nzcv, status) = Self::arm_eval_compare_format(
                    ctx.read_vreg(src1) & format.mask(),
                    ctx.read_vreg(src2) & format.mask(),
                    format.encoding,
                    signaling,
                    format.control,
                );
                ctx.write_arch_reg(ArchReg::Arm(ArmReg::Nzcv), u64::from(nzcv));
                accumulate(ctx, status);
            }
            OpKind::FConvert { dst, src, from, to } => {
                // Conversions observe `FZ` and `AHP`, but not `FZ16`.
                let (Some(source), Some(destination)) = (
                    ElementFormat::new(from, control),
                    ElementFormat::new(to, control),
                ) else {
                    return false;
                };
                let (result, status) = Self::arm_eval_precision_conversion_formats(
                    ctx.read_vreg(src) & source.mask(),
                    source.encoding,
                    destination.encoding,
                    control,
                );
                write_scalar(ctx, dst, result);
                accumulate(ctx, status);
            }
            OpKind::FpToInt {
                dst,
                src,
                fp_precision,
                int_width,
                signed,
                round,
            } => {
                if fp_precision == FpPrecision::F80 {
                    return false;
                }
                let (result, status) = Self::arm_eval_scalar_fp_to_int(
                    ctx.read_vreg(src),
                    fp_precision,
                    int_width.bits(),
                    signed,
                    round,
                    control,
                );
                write_scalar(ctx, dst, result & int_width.mask());
                accumulate(ctx, status);
            }
            OpKind::IntToFp {
                dst,
                src,
                int_width,
                fp_precision,
                signed,
            } => {
                if fp_precision == FpPrecision::F80 {
                    return false;
                }
                let (result, status) = Self::arm_eval_scalar_int_to_fp(
                    ctx.read_vreg(src),
                    int_width.bits(),
                    signed,
                    fp_precision,
                    control,
                );
                write_scalar(ctx, dst, result);
                accumulate(ctx, status);
            }
            OpKind::VReduce {
                dst,
                src,
                elem,
                lanes,
                op,
            } => return Self::execute_arm_fp_reduction(ctx, control, dst, src, elem, lanes, op),
            _ => return false,
        }
        true
    }

    /// `Reduce` of the Arm ARM combines the results of both halves, which
    /// decides which NaN the result has.
    fn execute_arm_fp_reduction(
        ctx: &mut SmirContext,
        control: u32,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        lanes: u8,
        op: VecReduceOp,
    ) -> bool {
        let (maximum, number) = match op {
            VecReduceOp::FMax => (true, false),
            VecReduceOp::FMin => (false, false),
            VecReduceOp::FMaxNm => (true, true),
            VecReduceOp::FMinNm => (false, true),
            _ => return false,
        };
        let Some(format) =
            element_precision(elem).and_then(|precision| ElementFormat::new(precision, control))
        else {
            return false;
        };
        let source = Self::read_vec(ctx, src);
        let operation = ElementOperation::MinMax { maximum, number };
        let mut elements: Vec<u64> = (0..lanes)
            .map(|lane| Self::get_lane(&source, lane, format.encoding.total_bits))
            .collect();
        let mut exceptions = 0;
        while elements.len() > 1 {
            elements = elements
                .chunks(2)
                .map(|pair| {
                    let [first, second] = *pair else {
                        return pair[0];
                    };
                    let (result, status) = operation.evaluate([first, second, 0], format);
                    exceptions |= status;
                    result
                })
                .collect();
        }
        write_scalar(ctx, dst, elements.first().copied().unwrap_or(0));
        accumulate(ctx, exceptions);
        true
    }
}
