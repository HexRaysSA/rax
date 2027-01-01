//! Operations on elements that raise exceptions or have a predicate, and that a
//! host may lack.
//!
//! x86-64 neither rounds to odd nor converts to BF16 with exceptions, and few AArch64
//! hosts have the BF16 arithmetic of SVE. Host code computes them with other
//! instructions and leaves the special operands to these functions. As for those in
//! [`vector_functions`](super::vector_functions),
//! [`rax_a64_instruction_helper`](super::helper::rax_a64_instruction_helper)
//! computes them from the registers of the region, and from the predicates in the
//! CPU.

use super::words::is_scalable;
use super::*;
use crate::aarch64::cpu::AArch64Cpu;
use crate::aarch64::execute::math::{
    FPCR_NEP, FpKind, bf16_binop, bf16_clamp, bf16_fma, f16_dotadd, f32_to_bf16_with_fpcr,
    fp_cvt_elem, fp_flush_input_bits_with_fpcr, fp_recpx_status, fp_status_bfcvt_with_fpcr,
    fp_status_cvt_precision_with_fpcr_rounding, sve_fp_recpx, unsigned_recip_estimate,
    unsigned_rsqrt_estimate,
};
use rax_model_arm::aarch64::scalar_float::upper_elements;
use rax_smir::abi::aarch64::Aarch64GuestRegs;

/// The predicate whose lanes are all active.
const ALL: u32 = u32::MAX;

/// What an instruction does with an element of each source.
#[derive(Clone, Copy)]
enum Operation {
    /// `BFADD` and the like of the second and third source.
    Binary(FpKind),
    /// `BFMLA`, or `BFMLS` if it is negated.
    Fused {
        negated: bool,
    },
    /// `BFCLAMP`.
    Clamp,
    /// `FDOT` of two pairs of half-precision numbers.
    HalfDot,
    /// A double-precision number in single precision, rounded to odd.
    RoundToOdd,
    /// A single-precision number as BF16.
    ToBf16,
    ReciprocalExponent,
    UnsignedEstimate(fn(u32) -> u32),
}

impl Operation {
    /// The result for elements of `bytes` bytes and what it adds to FPSR.
    fn apply(self, bytes: usize, [d, n, m]: [u64; 3], fpcr: u32) -> (u64, u32) {
        let number = |(result, status): (u16, u32)| (u64::from(result), status);
        let [bf_d, bf_n, bf_m] = [d, n, m].map(|element| element as u16);
        match self {
            Self::Binary(kind) => number(bf16_binop(kind, bf_n, bf_m, fpcr)),
            Self::Fused { negated } => number(bf16_fma(bf_d, bf_n, bf_m, negated, fpcr)),
            Self::Clamp => number(bf16_clamp(bf_d, bf_n, bf_m, fpcr)),
            Self::HalfDot => {
                let (result, status) = f16_dotadd(d as u32, n as u32, m as u32, fpcr);
                (u64::from(result), status)
            }
            Self::RoundToOdd => {
                let result = fp_cvt_elem(n, 8, 4, true, fpcr);
                let status =
                    fp_status_cvt_precision_with_fpcr_rounding(n, 8, 4, result, true, fpcr);
                (result, status)
            }
            Self::ToBf16 => {
                let result = f32_to_bf16_with_fpcr(n as u32, fpcr);
                let status = fp_status_bfcvt_with_fpcr(n as u32, result, fpcr);
                (u64::from(result), status)
            }
            Self::ReciprocalExponent => {
                let input = fp_flush_input_bits_with_fpcr(n, 8 * bytes as u32, fpcr);
                let status = fp_recpx_status(bytes, n, fpcr);
                (sve_fp_recpx(bytes, input, fpcr), status)
            }
            Self::UnsignedEstimate(estimate) => (u64::from(estimate(n as u32)), 0),
        }
    }
}

/// Where the results go.
#[derive(Clone, Copy)]
enum Placement {
    /// Over the elements of the destination, zero-extended.
    Elements,
    /// Into the upper half of each element of the destination.
    UpperHalves,
    /// One after the other into the lower half of a cleared destination.
    Lower,
    /// One after the other into the upper half of the destination.
    Upper,
}

/// An instruction for vectors of 128 bits.
#[derive(Clone, Copy)]
struct ElementFunction {
    operation: Operation,
    placement: Placement,
    /// The size of the elements of the sources in bytes.
    bytes: usize,
    lanes: usize,
    /// The numbers of the predicate, unless all lanes are active, and of the
    /// second and third source.
    predicate: Option<usize>,
    sources: [u32; 2],
    /// The element of the third source that all lanes use.
    index: Option<usize>,
}

impl ElementFunction {
    /// The function of `word` on a CPU with `features`.
    fn decode(word: u32, features: ArmFeatures) -> Option<Self> {
        if is_scalable(word) {
            Self::scalable(word, features)
        } else {
            Self::advanced_simd(word, features)
        }
    }

    fn advanced_simd(word: u32, features: ArmFeatures) -> Option<Self> {
        let full = word >> 30 & 1 != 0;
        let packed = if full {
            Placement::Upper
        } else {
            Placement::Lower
        };
        let (needed, operation, placement, bytes, lanes) = match word & 0xffff_fc00 {
            // FCVTXN of a scalar.
            0x7e61_6800 => (
                ArmFeatures::empty(),
                Operation::RoundToOdd,
                Placement::Lower,
                8,
                1,
            ),
            // FCVTXN and FCVTXN2.
            0x2e61_6800 | 0x6e61_6800 => {
                (ArmFeatures::empty(), Operation::RoundToOdd, packed, 8, 2)
            }
            // BFCVT.
            0x1e63_4000 => (ArmFeatures::BF16, Operation::ToBf16, Placement::Lower, 4, 1),
            // BFCVTN and BFCVTN2.
            0x0ea1_6800 | 0x4ea1_6800 => (ArmFeatures::BF16, Operation::ToBf16, packed, 4, 4),
            // FRECPX with half precision.
            0x5ef9_f800 => (
                ArmFeatures::FP16,
                Operation::ReciprocalExponent,
                Placement::Lower,
                2,
                1,
            ),
            _ => return None,
        };
        features.contains(needed).then_some(Self {
            operation,
            placement,
            bytes,
            lanes,
            predicate: None,
            sources: [word >> 5 & 31, 0],
            index: None,
        })
    }

    fn scalable(word: u32, features: ArmFeatures) -> Option<Self> {
        let needs = |extension| features.contains(ArmFeatures::SVE | extension);
        let predicate = Some((word >> 10 & 7) as usize);
        let elements = |operation, bytes, predicate, sources| Self {
            operation,
            placement: Placement::Elements,
            bytes,
            lanes: 16 / bytes,
            predicate,
            sources,
            index: None,
        };
        // Zn with Pg.
        let unary = |operation, bytes| elements(operation, bytes, predicate, [word >> 5 & 31, 0]);
        let upper_halves = |function| Self {
            placement: Placement::UpperHalves,
            ..function
        };
        let size = word >> 22 & 3;
        let function = match word & 0xffff_e000 {
            // FCVTX and FCVTXNT.
            0x650a_a000 if needs(ArmFeatures::SVE2) => unary(Operation::RoundToOdd, 8),
            0x640a_a000 if needs(ArmFeatures::SVE2) => {
                upper_halves(unary(Operation::RoundToOdd, 8))
            }
            // BFCVT and BFCVTNT.
            0x658a_a000 if needs(ArmFeatures::BF16) => unary(Operation::ToBf16, 4),
            0x648a_a000 if needs(ArmFeatures::BF16) => upper_halves(unary(Operation::ToBf16, 4)),
            // FRECPX.
            0x654c_a000 | 0x658c_a000 | 0x65cc_a000 if needs(ArmFeatures::empty()) => {
                unary(Operation::ReciprocalExponent, 1 << size)
            }
            // URECPE and URSQRTE.
            0x4480_a000 if needs(ArmFeatures::SVE2) => {
                unary(Operation::UnsignedEstimate(unsigned_recip_estimate), 4)
            }
            0x4481_a000 if needs(ArmFeatures::SVE2) => {
                unary(Operation::UnsignedEstimate(unsigned_rsqrt_estimate), 4)
            }
            _ => {
                let has_dot = needs(ArmFeatures::SVE2P1);
                let has_arithmetic = needs(ArmFeatures::SVE_B16B16);
                let dot = has_dot.then(|| Self::half_dot(word, elements)).flatten();
                return dot.or_else(|| {
                    let arithmetic = || Self::bf16_arithmetic(word, predicate, elements);
                    has_arithmetic.then(arithmetic).flatten()
                });
            }
        };
        Some(function)
    }

    /// `FDOT` from half to single precision, whose elements are pairs of numbers.
    /// `elements` is that of [`Self::bf16_arithmetic`].
    fn half_dot(
        word: u32,
        elements: impl Fn(Operation, usize, Option<usize>, [u32; 2]) -> Self,
    ) -> Option<Self> {
        let [zn, zm] = [5, 16].map(|field| word >> field & 31);
        match word & 0xffe0_fc00 {
            0x6420_8000 => Some(elements(Operation::HalfDot, 4, None, [zn, zm])),
            0x6420_4000 => Some(Self {
                index: Some((zm >> 3) as usize),
                ..elements(Operation::HalfDot, 4, None, [zn, zm & 7])
            }),
            _ => None,
        }
    }

    /// The arithmetic of FEAT_SVE_B16B16. `elements` makes a function of its
    /// operation, the size of an element, a predicate and two sources.
    fn bf16_arithmetic(
        word: u32,
        predicate: Option<usize>,
        elements: impl Fn(Operation, usize, Option<usize>, [u32; 2]) -> Self,
    ) -> Option<Self> {
        let [zd, zn, zm] = [0, 5, 16].map(|field| word >> field & 31);
        let vectors = |operation| elements(operation, 2, None, [zn, zm]);
        // Three registers, and two with a predicate.
        if word & 0xffe0_f000 == 0x6500_0000 {
            let kind = match word >> 10 & 3 {
                0 => FpKind::Add,
                1 => FpKind::Sub,
                2 => FpKind::Mul,
                _ => return None,
            };
            return Some(vectors(Operation::Binary(kind)));
        }
        if word & 0xffe0_e000 == 0x6500_8000 {
            let kind = match word >> 16 & 31 {
                0 => FpKind::Add,
                1 => FpKind::Sub,
                2 => FpKind::Mul,
                4 => FpKind::MaxNm,
                5 => FpKind::MinNm,
                6 => FpKind::Max,
                7 => FpKind::Min,
                _ => return None,
            };
            return Some(elements(Operation::Binary(kind), 2, predicate, [zd, zn]));
        }
        if word & 0xffe0_c000 == 0x6520_0000 {
            let negated = word >> 13 & 1 != 0;
            let operation = Operation::Fused { negated };
            return Some(elements(operation, 2, predicate, [zn, zm]));
        }
        if word & 0xffe0_fc00 == 0x6420_2400 {
            return Some(vectors(Operation::Clamp));
        }
        // One element of Zm, whose number has three bits.
        let operation = match word & 0xffa0_fc00 {
            0x6420_2800 => Operation::Binary(FpKind::Mul),
            0x6420_0800 => Operation::Fused { negated: false },
            0x6420_0c00 => Operation::Fused { negated: true },
            _ => return None,
        };
        Some(Self {
            index: Some((word >> 20 & 4 | word >> 19 & 3) as usize),
            ..elements(operation, 2, None, [zn, zm & 7])
        })
    }

    /// The new value of the destination, whose old one is `destination`, and what
    /// the active lanes add to FPSR.
    fn evaluate(
        &self,
        active: u32,
        destination: u128,
        [second, third]: [u128; 2],
        fpcr: u32,
    ) -> (u128, u32) {
        let mask = |bytes: usize| u128::MAX >> (128 - 8 * bytes);
        let mut result = match self.placement {
            Placement::Elements | Placement::UpperHalves => destination,
            Placement::Upper => destination & mask(8),
            Placement::Lower => 0,
        };
        let half = self.bytes / 2;
        let mut status = 0;
        for lane in 0..self.lanes {
            let offset = lane * self.bytes;
            if active >> offset & 1 == 0 {
                continue;
            }
            let element = |vector: u128, offset| (vector >> (8 * offset) & mask(self.bytes)) as u64;
            let operands = [
                element(destination, offset),
                element(second, offset),
                element(third, self.index.map_or(offset, |index| index * self.bytes)),
            ];
            let (value, raised) = self.operation.apply(self.bytes, operands, fpcr);
            status |= raised;
            let (at, bytes) = match self.placement {
                Placement::Elements => (offset, self.bytes),
                Placement::UpperHalves => (offset + half, half),
                // A single result can be as large as its source.
                Placement::Lower if self.lanes == 1 => (0, self.bytes),
                Placement::Lower => (lane * half, half),
                Placement::Upper => (8 + lane * half, half),
            };
            result &= !(mask(bytes) << (8 * at));
            result |= u128::from(value) << (8 * at);
        }
        (result, status)
    }
}

/// Whether the helper computes `word` without the CPU, as long as FPCR.NEP is
/// clear.
#[cfg(test)]
pub(super) fn is_float_function(word: u32, features: ArmFeatures) -> bool {
    ElementFunction::decode(word, features).is_some()
}

impl AArch64Cpu {
    /// Execute `word` in the registers of a region if it is such a function.
    /// Returns `false` if the CPU has to execute it.
    pub(super) fn execute_float_function(
        &mut self,
        registers: &mut Aarch64GuestRegs,
        word: u32,
    ) -> bool {
        // A region without floating point leaves the registers in the CPU, and
        // none runs while exceptions are trapped. The functions of SVE are for
        // vectors of 128 bits.
        if !self.jit.native_fp || self.sve_vl != 128 && is_scalable(word) {
            return false;
        }
        // Only the CPU changes NEP, so its own FPCR has the current one.
        if self.effective_fpcr() & FPCR_NEP != 0 && upper_elements(word).is_some() {
            return false;
        }
        let fpcr = self.guest_fpcr(registers.fpcr);
        let Some(function) = ElementFunction::decode(word, self.config.features) else {
            return false;
        };
        let vector = |number: u32| {
            let index = 2 * number as usize;
            u128::from(registers.v[index]) | u128::from(registers.v[index + 1]) << 64
        };
        let active = function.predicate.map_or(ALL, |number| self.sve_p[number]);
        let destination = word & 31;
        let sources = function.sources.map(vector);
        let (result, status) = function.evaluate(active, vector(destination), sources, fpcr);
        let index = 2 * destination as usize;
        registers.v[index] = result as u64;
        registers.v[index + 1] = (result >> 64) as u64;
        registers.fpsr |= u64::from(status);
        self.jit_count(|stats| stats.count_helped(word));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::execute::sve::admission::selected;

    /// The instructions here, and the features that each needs besides SVE for
    /// an instruction of SVE.
    const WORDS: [(u32, ArmFeatures); 31] = [
        (0x7e61_6841, ArmFeatures::empty()), // fcvtxn s1, d2
        (0x2e61_6841, ArmFeatures::empty()), // fcvtxn v1.2s, v2.2d
        (0x6e61_6841, ArmFeatures::empty()), // fcvtxn2 v1.4s, v2.2d
        (0x1e63_4041, ArmFeatures::BF16),    // bfcvt h1, s2
        (0x0ea1_6841, ArmFeatures::BF16),    // bfcvtn v1.4h, v2.4s
        (0x4ea1_6841, ArmFeatures::BF16),    // bfcvtn2 v1.8h, v2.4s
        (0x5ef9_f841, ArmFeatures::FP16),    // frecpx h1, h2
        (0x650a_a441, ArmFeatures::SVE2),    // fcvtx z1.s, p1/m, z2.d
        (0x640a_a441, ArmFeatures::SVE2),    // fcvtxnt z1.s, p1/m, z2.d
        (0x658a_a441, ArmFeatures::BF16),    // bfcvt z1.h, p1/m, z2.s
        (0x648a_a441, ArmFeatures::BF16),    // bfcvtnt z1.h, p1/m, z2.s
        (0x654c_a441, ArmFeatures::empty()), // frecpx z1.h, p1/m, z2.h
        (0x65cc_a441, ArmFeatures::empty()), // frecpx z1.d, p1/m, z2.d
        (0x4480_a441, ArmFeatures::SVE2),    // urecpe z1.s, p1/m, z2.s
        (0x4481_a441, ArmFeatures::SVE2),    // ursqrte z1.s, p1/m, z2.s
        (0x6503_0041, BF16_ARITHMETIC),      // bfadd z1.h, z2.h, z3.h
        (0x6503_0441, BF16_ARITHMETIC),      // bfsub z1.h, z2.h, z3.h
        (0x6503_0841, BF16_ARITHMETIC),      // bfmul z1.h, z2.h, z3.h
        (0x6500_8441, BF16_ARITHMETIC),      // bfadd z1.h, p1/m, z1.h, z2.h
        (0x6507_8441, BF16_ARITHMETIC),      // bfmin z1.h, p1/m, z1.h, z2.h
        (0x6523_0441, BF16_ARITHMETIC),      // bfmla z1.h, p1/m, z2.h, z3.h
        (0x6523_2441, BF16_ARITHMETIC),      // bfmls z1.h, p1/m, z2.h, z3.h
        (0x6423_2441, BF16_ARITHMETIC),      // bfclamp z1.h, z2.h, z3.h
        (0x6423_2841, BF16_ARITHMETIC),      // bfmul z1.h, z2.h, z3.h[0]
        (0x647b_2841, BF16_ARITHMETIC),      // bfmul z1.h, z2.h, z3.h[7]
        (0x642b_0841, BF16_ARITHMETIC),      // bfmla z1.h, z2.h, z3.h[1]
        (0x6473_0c41, BF16_ARITHMETIC),      // bfmls z1.h, z2.h, z3.h[6]
        (0x6504_8441, BF16_ARITHMETIC),      // bfmaxnm z1.h, p1/m, z1.h, z2.h
        (0x6423_8041, ArmFeatures::SVE2P1),  // fdot z1.s, z2.h, z3.h
        (0x6423_4041, ArmFeatures::SVE2P1),  // fdot z1.s, z2.h, z3.h[0]
        (0x643f_4041, ArmFeatures::SVE2P1),  // fdot z1.s, z2.h, z7.h[3]
    ];
    const BF16_ARITHMETIC: ArmFeatures = ArmFeatures::SVE_B16B16;

    #[test]
    fn functions_need_the_extension_that_the_cpu_checks() {
        let optional = [
            ArmFeatures::BF16,
            ArmFeatures::FP16,
            ArmFeatures::SVE,
            ArmFeatures::SVE2,
            ArmFeatures::SVE_B16B16,
            ArmFeatures::SVE2P1,
        ];
        for (word, needed) in WORDS {
            for subset in 0..1_u32 << optional.len() {
                let features = optional
                    .into_iter()
                    .enumerate()
                    .filter(|(bit, _)| subset >> bit & 1 != 0)
                    .fold(ArmFeatures::empty(), |all, (_, feature)| all | feature);
                let mut expected = features.contains(needed);
                if is_scalable(word) {
                    expected &= features.contains(ArmFeatures::SVE);
                    let checked = selected(word, features).is_some();
                    let checked = checked && features.contains(ArmFeatures::SVE);
                    assert_eq!(expected, checked, "{word:#010x} with {features:?}");
                }
                let accepted = is_float_function(word, features);
                assert_eq!(accepted, expected, "{word:#010x} with {features:?}");
            }
        }
    }

    #[test]
    fn other_instructions_are_none() {
        for word in [
            0x2e21_6841, // unallocated, fcvtxn of single precision
            0x5ea1_f841, // frecpx s1, s2, which has a native form
            0x1e62_4041, // fcvt s1, d2
            0x0e61_6841, // fcvtn v1.2s, v2.2d
            0x65ca_a441, // fcvt z1.s, p1/m, z2.d
            0x6488_a441, // fcvtnt z1.h, p1/m, z2.s
            0x650c_a441, // unallocated, frecpx of bytes
            0x44c0_a441, // unallocated, urecpe of doublewords
            0x6503_0c41, // ftsmul with size 0
            0x6503_8441, // unallocated
            0x6543_0041, // fadd z1.h, z2.h, z3.h
            0x6463_8041, // bfdot z1.s, z2.h, z3.h
            0x6463_4041, // bfdot z1.s, z2.h, z3.h[0]
            0x6463_2041, // fmul z1.h, z2.h, z3.h[4]
        ] {
            assert!(!is_float_function(word, ArmFeatures::all()), "{word:#010x}");
        }
    }
}
