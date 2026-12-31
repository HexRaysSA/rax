//! Fused multiply-add with one rounding.
//!
//! Single precision computes in FP64, where the product is exact. The sum is
//! rounded to odd: an inexact one becomes the number toward zero with its last
//! bit set. The conversion to FP32 then rounds like an exact sum, and raises its
//! exceptions (S. Boldo, G. Melquiond, "Emulation of a FMA and Correctly Rounded
//! Sums: Proved Algorithms Using Rounding to Odd", IEEE Transactions on
//! Computers 57(4), 2008).
//!
//! Double precision splits the product and the sums into a number and its error,
//! as that paper describes. The exponents of its operands must keep the errors
//! above the denormals. Other operands, and NaNs and infinities of both formats,
//! go to the exact arithmetic of the runtime.

use super::super::super::X86_64Lowerer;
use super::super::super::jit::SharedCode;
use super::super::emit::{
    Operand, Split, VPAND, VPANDN, VPOR, VPXOR, Vex, constant, dwords, qwords, vex,
};
use super::{RIGHT, SCRATCH, SHIFT_QWORDS, ZERO, spill};
use crate::X86_GUEST_VECTOR_SPILL_OFFSET;
use rax_smir::abi::x86_64::GuestRegs;
use rax_smir_interpreter::interpret::SmirInterpreter;

const SHUFPS: Vex = vex(1, 0, 0xC6);
const CVTPS2PD: Vex = vex(1, 0, 0x5A);
const CVTPD2PS: Vex = vex(1, 1, 0x5A);
const UNPCKLPD: Vex = vex(1, 1, 0x14);
const ADDPD: Vex = vex(1, 1, 0x58);
const MULPD: Vex = vex(1, 1, 0x59);
const SUBPD: Vex = vex(1, 1, 0x5C);
const CMPPD: Vex = vex(1, 1, 0xC2);
const EQUAL: u8 = 0;
const NOT_EQUAL: u8 = 4;
const PADDQ: Vex = vex(1, 1, 0xD4);
const PSUBQ: Vex = vex(1, 1, 0xFB);
const PCMPGTD: Vex = vex(1, 1, 0x66);
const PCMPEQQ: Vex = vex(2, 1, 0x29);
const PCMPGTQ: Vex = vex(2, 1, 0x37);
const PMAXSD: Vex = vex(2, 1, 0x3D);
const MOVMSKPS: Vex = vex(1, 0, 0x50);
const LDMXCSR_STMXCSR: Vex = vex(1, 0, 0xAE);
const LOAD: u8 = 2;
const STORE: u8 = 3;

const RCX: u8 = 1;

/// All exceptions masked, rounding to nearest.
const TO_NEAREST: u32 = 0x1F80;
const SIGN: u64 = 1 << 63;

/// Slots of the spill area: MXCSR, the operands, the result of the runtime and
/// numbers in between.
const CONTROL: i32 = SCRATCH;
const MULTIPLICAND: i32 = SCRATCH + 3;
const MULTIPLIER: i32 = SCRATCH + 4;
const ADDEND: i32 = SCRATCH + 5;
const RESULT: i32 = SCRATCH + 6;
const PRODUCT: i32 = SCRATCH + 7;
const SUM: i32 = SCRATCH + 8;
const REST: i32 = RESULT;
/// First of the slots for all host registers.
const REGISTERS: i32 = SCRATCH + 16;

/// Operation of an instruction, without the order of its operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fused {
    is_double: bool,
    is_scalar: bool,
    negates_product: bool,
    /// Whether the even and the odd elements subtract the addend.
    subtracts: [bool; 2],
}

impl Fused {
    fn new(insn: Vex) -> Self {
        let kind = insn.opcode & 0x0F;
        Self {
            is_double: insn.w,
            is_scalar: kind >= 9 && kind & 1 == 1,
            negates_product: kind >= 0xC,
            subtracts: match kind {
                // VFMADDSUB, VFMSUBADD.
                0x6 => [true, false],
                0x7 => [false, true],
                _ => [kind & 2 != 0; 2],
            },
        }
    }

    /// Argument of the runtime function.
    fn descriptor(self) -> u32 {
        let [even, odd] = self.subtracts;
        [
            self.is_double,
            self.is_scalar,
            self.negates_product,
            even,
            odd,
        ]
        .into_iter()
        .enumerate()
        .fold(0, |bits, (index, bit)| bits | u32::from(bit) << index)
    }

    fn from_descriptor(descriptor: u32) -> Self {
        let bit = |index: u32| descriptor >> index & 1 != 0;
        Self {
            is_double: bit(0),
            is_scalar: bit(1),
            negates_product: bit(2),
            subtracts: [bit(3), bit(4)],
        }
    }

    /// Bits that change the sign of the FP64 value of the addend, if any do.
    /// They repeat for every pair of elements.
    fn addend_signs(self) -> Option<Operand> {
        let [even, odd] = self.subtracts;
        (even || odd).then(|| {
            constant(8, |lane| {
                if self.subtracts[lane as usize % 2] {
                    SIGN
                } else {
                    0
                }
            })
        })
    }

    /// Bits of the elements that take part.
    fn selected(self) -> Operand {
        let bytes = if self.is_double { 8 } else { 4 };
        constant(1, |byte| if byte % 16 < bytes { 0xFF } else { 0 })
    }
}

/// Calculate the lanes in the operand slots of the spill area, with the MXCSR in
/// its slot.
fn fused_lanes(state: &mut GuestRegs, descriptor: u32) {
    let operation = Fused::from_descriptor(descriptor);
    let slots = &mut state.vector_spill.0;
    let bits = if operation.is_double { 64 } else { 32 };
    let lanes = if operation.is_scalar { 1 } else { 128 / bits };
    let element = |slot: [u64; 2], lane: usize| {
        let value = slot[lane * bits / 64] >> (lane * bits % 64);
        if operation.is_double {
            value
        } else {
            value & u64::from(u32::MAX)
        }
    };
    let mxcsr = slots[CONTROL as usize][0] as u32;
    let mut result = [0u64; 2];
    let mut exceptions = 0;
    for lane in 0..lanes {
        let [first, second, addend] =
            [MULTIPLICAND, MULTIPLIER, ADDEND].map(|slot| element(slots[slot as usize], lane));
        let (value, raised) = SmirInterpreter::x86_eval_fused(
            [first, second, addend],
            operation.is_double,
            [operation.negates_product, operation.subtracts[lane % 2]],
            mxcsr,
        );
        result[lane * bits / 64] |= value << (lane * bits % 64);
        exceptions |= raised;
    }
    slots[RESULT as usize] = result;
    slots[CONTROL as usize][0] = u64::from(mxcsr | exceptions);
}

/// [`fused_lanes`] for the calling convention of native code.
///
/// # Safety
///
/// `state` must be the state of the running region, which nothing else accesses
/// during the call.
#[cfg(target_arch = "x86_64")]
unsafe extern "sysv64" fn call_fused_lanes(state: *mut GuestRegs, descriptor: u32) {
    // SAFETY: the caller guarantees that `state` is valid and exclusive.
    fused_lanes(unsafe { &mut *state }, descriptor);
}

fn runtime_function() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        call_fused_lanes as *const () as usize as u64
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        // This host does not execute the code.
        fused_lanes as *const () as usize as u64
    }
}

impl Split<'_> {
    /// Replace an instruction of FMA. The target is the third source.
    pub(super) fn fuse(
        &mut self,
        insn: Vex,
        long: bool,
        target: u8,
        source: Operand,
        operand: Operand,
    ) {
        let operation = Fused::new(insn);
        let old = Operand::Register(target);
        // The first two operands are factors.
        let operands = match insn.opcode >> 4 {
            0x9 => [old, operand, source],
            0xA => [source, old, operand],
            _ => [source, operand, old],
        };
        // A branch must not skip the code that saves a guest value.
        self.all_spares();
        self.write_halves(long && !operation.is_scalar, target, |split, upper| {
            let halves = operands.map(|operand| split.part(operand, upper));
            let result = split.fused_half(operation, halves);
            if !operation.is_scalar {
                return result;
            }
            // MOVSS or MOVSD: the target keeps its other elements.
            let merged = split.spare(0);
            let half = split.part(old, false);
            split.get(merged, half);
            let pp = if operation.is_double { 3 } else { 2 };
            split.sse_registers(vex(1, pp, 0x10), merged, result);
            merged
        });
    }

    /// Host register with the result for operands of 128 bits.
    fn fused_half(&mut self, operation: Fused, operands: [Operand; 3]) -> u8 {
        let special = if operation.is_double {
            self.classify_doubles(operation, operands)
        } else {
            self.classify_singles(operation, operands)
        };
        let code = &mut self.lowerer.code;
        code.emit_u8(0x51); // push rcx
        self.sse_registers(MOVMSKPS, RCX, special);
        let code = &mut self.lowerer.code;
        code.emit_bytes(&[0xE3, 0x05]); // jrcxz over the next jump
        let to_runtime = self.emit_forward_jump();
        let result = if operation.is_double {
            self.fuse_doubles(operation)
        } else {
            self.fuse_singles(operation)
        };
        let to_end = self.emit_forward_jump();

        self.end_forward_jump(to_runtime);
        self.lowerer.code.emit_u8(0xB9); // mov ecx, imm32
        self.lowerer.code.emit_u32(operation.descriptor());
        self.lowerer.emit_shared_call(SharedCode::FusedLanes);
        self.get(result, spill(RESULT));
        self.end_forward_jump(to_end);
        self.lowerer.code.emit_u8(0x59); // pop rcx
        result
    }

    /// `jmp rel32`. Returns the position of its displacement.
    fn emit_forward_jump(&mut self) -> usize {
        self.lowerer.code.emit_u8(0xE9);
        let displacement = self.lowerer.code.position();
        self.lowerer.code.emit_i32(0);
        displacement
    }

    /// Let the jump with this displacement end here.
    fn end_forward_jump(&mut self, displacement: usize) {
        let distance = self.lowerer.code.position() - displacement - 4;
        self.lowerer.code.patch_i32(displacement, distance as i32);
    }

    /// Copy an operand to its slot, with zeros for the elements that do not take
    /// part, and to `register`.
    fn stage_operand(&mut self, operation: Fused, slot: i32, register: u8, operand: Operand) {
        self.get(register, operand);
        if operation.is_scalar {
            self.sse_op(VPAND, register, operation.selected(), None);
        }
        self.put(spill(slot), register);
    }

    /// Store the operands. The sign bits of the result select the elements with
    /// a NaN or an infinity.
    fn classify_singles(&mut self, operation: Fused, operands: [Operand; 3]) -> u8 {
        let [largest, value, ..] = self.all_spares();
        let [first, second, addend] = operands;
        let digits = dwords(0x7FFF_FFFF);
        self.stage_operand(operation, MULTIPLICAND, largest, first);
        self.sse_op(VPAND, largest, digits, None);
        for (slot, operand) in [(MULTIPLIER, second), (ADDEND, addend)] {
            self.stage_operand(operation, slot, value, operand);
            self.sse_op(VPAND, value, digits, None);
            self.sse_registers(PMAXSD, largest, value);
        }
        self.sse_op(PCMPGTD, largest, dwords(0x7F7F_FFFF), None);
        largest
    }

    /// Fused operation of FP32 numbers, in the register 4 of the spares.
    fn fuse_singles(&mut self, operation: Fused) -> u8 {
        let [high, low, sum, other, result] = self.all_spares();
        let register = Operand::Register;
        let groups = if operation.is_scalar { 1 } else { 2 };
        for group in 0..groups {
            let pair = |slot| match spill(slot) {
                Operand::State(offset) => Operand::State(offset + 8 * group),
                operand => operand,
            };
            // The product has up to 48 significant bits.
            self.sse_op(CVTPS2PD, high, pair(MULTIPLICAND), None);
            self.sse_op(CVTPS2PD, sum, pair(MULTIPLIER), None);
            self.sse_registers(MULPD, high, sum);
            if operation.negates_product {
                self.sse_op(VPXOR, high, qwords(SIGN), None);
            }
            self.sse_op(CVTPS2PD, low, pair(ADDEND), None);
            if let Some(signs) = operation.addend_signs() {
                self.sse_op(VPXOR, low, signs, None);
            }

            // Exchange both where the addend is larger.
            self.get(sum, register(high));
            self.sse_op(VPAND, sum, qwords(!SIGN), None);
            self.get(other, register(low));
            self.sse_op(VPAND, other, qwords(!SIGN), None);
            self.sse_registers(PCMPGTQ, other, sum);
            self.get(sum, register(high));
            self.sse_registers(VPXOR, sum, low);
            self.sse_registers(VPAND, sum, other);
            self.sse_registers(VPXOR, high, sum);
            self.sse_registers(VPXOR, low, sum);

            // The difference of the sum and the larger operand is exact in every
            // rounding mode. What is left of the smaller one is the error. It
            // can be rounded itself, but then only its sign counts.
            self.get(sum, register(high));
            self.sse_registers(ADDPD, sum, low);
            self.get(other, register(sum));
            self.sse_registers(SUBPD, other, high);
            self.sse_registers(SUBPD, low, other);
            self.round_to_odd(sum, low, other);
            self.sse_registers(CVTPD2PS, sum, sum);
            if group == 0 {
                self.get(result, register(sum));
            } else {
                self.sse_registers(UNPCKLPD, result, sum);
            }
        }
        result
    }

    /// Replace `sum`, a rounding of `sum + error`, by the rounding to odd.
    /// `error` and `free` change.
    fn round_to_odd(&mut self, sum: u8, error: u8, free: u8) {
        let inexact = free;
        self.get(inexact, Operand::Register(error));
        self.sse_op(CMPPD, inexact, ZERO, Some(NOT_EQUAL));
        // The sum is too large if the error has the other sign.
        self.sse_registers(VPXOR, error, sum);
        self.sse_shift(SHIFT_QWORDS, RIGHT, error, 63);
        self.sse_registers(VPAND, error, inexact);
        self.sse_registers(PSUBQ, sum, error);
        self.sse_op(VPAND, inexact, qwords(1), None);
        self.sse_registers(VPOR, sum, inexact);
    }

    /// Store the operands. The sign bits of the result select the elements for
    /// which [`Self::fuse_doubles`] is not exact. The exponents are those of its
    /// comment.
    fn classify_doubles(&mut self, operation: Fused, operands: [Operand; 3]) -> u8 {
        let [special, value, other, ..] = self.all_spares();
        let register = Operand::Register;
        let [first, second, addend] = operands;
        // The upper doublewords of both factors have the exponents.
        self.stage_operand(operation, MULTIPLIER, value, second);
        self.stage_operand(operation, MULTIPLICAND, special, first);
        self.sse_op(SHUFPS, special, register(value), Some(0xDD));
        self.sse_op(VPAND, special, dwords(0x7FFF_FFFF), None);
        self.get(other, dwords((1023 - FACTOR_EXPONENT) << 20));
        self.sse_registers(PCMPGTD, other, special);
        self.sse_op(
            PCMPGTD,
            special,
            dwords(((1024 + FACTOR_EXPONENT) << 20) - 1),
            None,
        );
        self.sse_registers(VPOR, other, special);
        // Zero is no exception.
        self.get(special, spill(MULTIPLICAND));
        for number in [special, value] {
            self.sse_registers(PADDQ, number, number);
            self.sse_op(PCMPEQQ, number, ZERO, None);
        }
        self.sse_op(SHUFPS, special, register(value), Some(0xDD));
        self.sse_registers(VPANDN, special, other);

        self.stage_operand(operation, ADDEND, value, addend);
        self.sse_op(VPAND, value, qwords(!SIGN), None);
        // The comparisons do not hold for any lower doubleword.
        self.get(other, qwords((1023 - ADDEND_EXPONENT) << 52 | 1 << 31));
        self.sse_registers(PCMPGTD, other, value);
        self.sse_op(PCMPGTD, value, qwords(0x7FEF_FFFF_7FFF_FFFF), None);
        self.sse_registers(VPOR, value, other);
        self.get(other, spill(ADDEND));
        self.sse_registers(PADDQ, other, other);
        self.sse_op(PCMPEQQ, other, ZERO, None);
        self.sse_registers(VPANDN, other, value);
        self.sse_registers(VPOR, special, other);
        special
    }

    /// Fused operation of FP64 numbers, in the register 1 of the spares.
    ///
    /// Each factor is zero or has an exponent of at most [`FACTOR_EXPONENT`] in
    /// magnitude. The addend is zero or has an exponent from
    /// -[`ADDEND_EXPONENT`]. The exact result is then a multiple of 2^-1012, so
    /// that nothing here is a denormal, and a tiny result does not exist.
    fn fuse_doubles(&mut self, operation: Fused) -> u8 {
        let [r0, r1, r2, r3, r4] = self.all_spares();
        let register = Operand::Register;
        let control = spill(CONTROL);
        self.sse_op(LDMXCSR_STMXCSR, STORE, control, None);
        self.sse_op(LDMXCSR_STMXCSR, LOAD, dwords(TO_NEAREST), None);
        self.get(r0, spill(ADDEND));
        if let Some(signs) = operation.addend_signs() {
            self.sse_op(VPXOR, r0, signs, None);
            self.put(spill(ADDEND), r0);
        }

        // T. J. Dekker's product: halves of 26 bits and a sign have exact
        // products. Integer arithmetic rounds to the upper half.
        let (low_a, low_b, product, high_a, error) = (r0, r1, r2, r3, r4);
        self.get(low_a, spill(MULTIPLICAND));
        if operation.negates_product {
            self.sse_op(VPXOR, low_a, qwords(SIGN), None);
        }
        self.get(low_b, spill(MULTIPLIER));
        self.get(product, register(low_a));
        self.sse_registers(MULPD, product, low_b);
        self.put(spill(PRODUCT), product);
        let high_b = error;
        for (low, high) in [(low_a, high_a), (low_b, high_b)] {
            self.get(high, register(low));
            self.sse_op(PADDQ, high, qwords(1 << 26), None);
            self.sse_op(VPAND, high, qwords(!((1 << 27) - 1)), None);
            self.sse_registers(SUBPD, low, high);
        }
        self.put(spill(REST), high_b);
        self.sse_registers(MULPD, error, high_a);
        self.sse_registers(SUBPD, error, product);
        self.sse_registers(MULPD, high_a, low_b);
        self.sse_registers(ADDPD, error, high_a);
        let high_b = high_a;
        self.get(high_b, spill(REST));
        self.sse_registers(MULPD, high_b, low_a);
        self.sse_registers(ADDPD, error, high_b);
        self.sse_registers(MULPD, low_a, low_b);
        self.sse_registers(ADDPD, error, low_a);

        // addend + error = r1 + rest
        self.get(r0, spill(ADDEND));
        self.add_exactly([r0, r4], r1, [r2, r3]);
        self.put(spill(REST), r0);
        // product + r1 = sum + r2
        self.get(r2, spill(PRODUCT));
        self.add_exactly([r2, r1], r3, [r0, r4]);
        self.put(spill(SUM), r3);
        // The two rests in one number, rounded to odd
        self.get(r1, spill(REST));
        self.add_exactly([r2, r1], r0, [r3, r4]);
        self.round_to_odd(r0, r2, r1);
        self.sse_op(LDMXCSR_STMXCSR, LOAD, control, None);

        let sum = r3;
        self.get(sum, spill(SUM));
        self.sse_registers(ADDPD, sum, r0);
        // The steps above lose the sign of a zero. It is the one of the rounded
        // product and the addend.
        let (is_zero, zero, addend) = (r1, r2, r0);
        self.get(is_zero, register(sum));
        self.sse_op(CMPPD, is_zero, ZERO, Some(EQUAL));
        self.get(zero, spill(PRODUCT));
        self.sse_registers(VPAND, zero, is_zero);
        self.get(addend, spill(ADDEND));
        self.sse_registers(VPAND, addend, is_zero);
        self.sse_registers(ADDPD, zero, addend);
        self.sse_registers(VPANDN, is_zero, sum);
        self.sse_registers(VPOR, is_zero, zero);
        is_zero
    }

    /// D. E. Knuth's sum: write the rounded sum of `a` and `b` to `sum` and its
    /// error to `a`. `b` and `free` change.
    fn add_exactly(&mut self, [a, b]: [u8; 2], sum: u8, [part, other]: [u8; 2]) {
        self.get(sum, Operand::Register(a));
        self.sse_registers(ADDPD, sum, b);
        self.get(part, Operand::Register(sum));
        self.sse_registers(SUBPD, part, a);
        self.get(other, Operand::Register(sum));
        self.sse_registers(SUBPD, other, part);
        self.sse_registers(SUBPD, a, other);
        self.sse_registers(SUBPD, b, part);
        self.sse_registers(ADDPD, a, b);
    }
}

/// Largest magnitude of the exponent of a factor.
const FACTOR_EXPONENT: u32 = 450;
/// The exponent of an addend is not below the negative of this one.
const ADDEND_EXPONENT: u64 = 960;

impl X86_64Lowerer {
    /// Call the runtime for the operands in the spill area. RAX holds the state
    /// pointer and ECX the operation. Only the result, MXCSR and RCX change.
    pub(in super::super::super) fn emit_fused_body(&mut self) {
        let slot = |index: i32| X86_GUEST_VECTOR_SPILL_OFFSET + 16 * index;
        self.code.emit_bytes(&[0x9C, 0x50, 0x52, 0x56, 0x57]); // pushfq; push rax, rdx, rsi, rdi
        self.code
            .emit_bytes(&[0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]); // push r8 to r11
        self.emit_fused_registers(0x29); // movaps [rax+disp32], xmm
        self.code.emit_bytes(&[0x0F, 0xAE, 0x98]); // stmxcsr [rax+disp32]
        self.code.emit_i32(slot(CONTROL));
        self.code.emit_bytes(&[0xC7, 0x80]); // mov dword [rax+disp32], imm32
        self.code.emit_i32(slot(CONTROL) + 8);
        self.code.emit_u32(TO_NEAREST);
        self.code.emit_bytes(&[0x0F, 0xAE, 0x90]); // ldmxcsr [rax+disp32]
        self.code.emit_i32(slot(CONTROL) + 8);

        self.code.emit_bytes(&[0x48, 0x89, 0xC7]); // mov rdi, rax
        self.code.emit_bytes(&[0x89, 0xCE]); // mov esi, ecx
        self.code.emit_bytes(&[0x48, 0x89, 0xE2]); // mov rdx, rsp
        self.code.emit_bytes(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
        self.code.emit_bytes(&[0x52, 0x52]); // push rdx; push rdx
        self.code.emit_u8(0xFC); // cld
        self.code.emit_bytes(&[0x48, 0xB8]); // mov rax, imm64
        self.code.emit_u64(runtime_function());
        // This is no helper that the region has to prepare for: it sees only the
        // spill area.
        self.code.emit_bytes(&[0xFF, 0xD0]); // call rax
        self.code.emit_bytes(&[0x48, 0x8B, 0x24, 0x24]); // mov rsp, [rsp]
        self.code
            .emit_bytes(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58]); // pop r11 to r8
        self.code.emit_bytes(&[0x5F, 0x5E, 0x5A, 0x58]); // pop rdi, rsi, rdx, rax
        self.emit_fused_registers(0x28); // movaps xmm, [rax+disp32]
        self.code.emit_bytes(&[0x0F, 0xAE, 0x90]); // ldmxcsr [rax+disp32]
        self.code.emit_i32(slot(CONTROL));
        self.code.emit_u8(0x9D); // popfq
    }

    /// Store or load all vector registers of the host.
    fn emit_fused_registers(&mut self, opcode: u8) {
        for register in 0..16u8 {
            if register >= 8 {
                self.code.emit_u8(0x44); // rex.r
            }
            self.code
                .emit_bytes(&[0x0F, opcode, 0x80 | (register & 7) << 3]);
            let index = REGISTERS + i32::from(register);
            self.code
                .emit_i32(X86_GUEST_VECTOR_SPILL_OFFSET + 16 * index);
        }
    }
}
