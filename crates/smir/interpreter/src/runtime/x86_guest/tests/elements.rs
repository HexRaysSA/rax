//! Instructions whose inline code replaces a loop over their elements. With
//! ordinary operands, they must not need a helper call for any mask or string.

use rax_smir::ir::types::SourceArch;
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{LiftContext, SmirLifter};
use rax_smir::lower::aarch64::host_has_afp;

use super::encodings::{Lifted, PC, Rng};
use super::machine::{
    CR0_EM, CR0_TS, Config, GuestState, MEMORY_BASE, Outcome, compile, interpret, take_helper_calls,
};

/// Instructions with a mask in K1 or YMM2. Memory operands start at RBX and use
/// ZMM6 as the index.
const MASKED: [&[u8]; 17] = [
    // vpgatherdd ymm1, [rbx + 2 * ymm6 + 0x20], ymm2
    &[0xc4, 0xe2, 0x6d, 0x90, 0x4c, 0x73, 0x20],
    // vpgatherdd zmm1{k1}, [rbx + 2 * zmm6 + 0x20]
    &[0x62, 0xf2, 0x7d, 0x49, 0x90, 0x4c, 0x73, 0x08],
    // vgatherqpd zmm1{k1}, [rbx + 2 * zmm6 + 0x40]
    &[0x62, 0xf2, 0xfd, 0x49, 0x93, 0x4c, 0x73, 0x08],
    // vpscatterdd [rbx + 2 * zmm6 + 0x20]{k1}, zmm1
    &[0x62, 0xf2, 0x7d, 0x49, 0xa0, 0x4c, 0x73, 0x08],
    // vscatterqpd [rbx + 2 * zmm6 + 0x40]{k1}, zmm1
    &[0x62, 0xf2, 0xfd, 0x49, 0xa3, 0x4c, 0x73, 0x08],
    // vpcompressd [rbx + 0x20]{k1}, zmm1
    &[0x62, 0xf2, 0x7d, 0x49, 0x8b, 0x4b, 0x08],
    // vpcompressb [rbx + 0x20]{k1}, zmm1
    &[0x62, 0xf2, 0x7d, 0x49, 0x63, 0x4b, 0x20],
    // vpcompressd zmm2{k1}{z}, zmm1
    &[0x62, 0xf2, 0x7d, 0xc9, 0x8b, 0xca],
    // vcompresspd zmm2{k1}, zmm1
    &[0x62, 0xf2, 0xfd, 0x49, 0x8a, 0xca],
    // vpcompressb zmm2{k1}, zmm1
    &[0x62, 0xf2, 0x7d, 0x49, 0x63, 0xca],
    // vpcompressw zmm2{k1}{z}, zmm1
    &[0x62, 0xf2, 0xfd, 0xc9, 0x63, 0xca],
    // vpexpandd zmm1{k1}, [rbx + 0x20]
    &[0x62, 0xf2, 0x7d, 0x49, 0x89, 0x4b, 0x08],
    // vpexpandb zmm1{k1}, [rbx + 0x20]
    &[0x62, 0xf2, 0x7d, 0x49, 0x62, 0x4b, 0x20],
    // vpexpandd zmm1{k1}{z}, zmm2
    &[0x62, 0xf2, 0x7d, 0xc9, 0x89, 0xca],
    // vpexpandb zmm1{k1}, zmm2
    &[0x62, 0xf2, 0x7d, 0x49, 0x62, 0xca],
    // vfixupimmps zmm1{k1}, zmm2, zmm6, 0
    &[0x62, 0xf3, 0x6d, 0x49, 0x54, 0xce, 0x00],
    // vfixupimmpd zmm1{k1}{z}, zmm2, zmm6, 0
    &[0x62, 0xf3, 0xed, 0xc9, 0x54, 0xce, 0x00],
];

/// Lift one instruction of 64-bit mode.
pub(super) fn lift(bytes: &[u8]) -> Lifted {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_interpreter_frontiers(true);
    lifter.set_x87_availability_checks(true);
    lifter.set_sse_alignment_checks(true);
    let mut context = LiftContext::new(SourceArch::X86_64);
    let result = lifter
        .lift_insn(PC, bytes, &mut context)
        .unwrap_or_else(|error| panic!("{bytes:02x?}: {error:?}"));
    assert_eq!(result.bytes_consumed, bytes.len(), "{bytes:02x?}");
    Lifted {
        bytes: bytes.to_vec(),
        ops: result.ops,
    }
}

/// Run `states` states without a helper call and compare them with the
/// interpreter.
fn check(lifted: &Lifted, states: usize, state: impl FnMut() -> GuestState) {
    let helper_calls = compare(lifted, states, state);
    assert_eq!(helper_calls, 0, "{:02x?}", lifted.bytes);
}

/// Run `states` states and compare them with the interpreter. Returns the
/// number of helper calls.
fn compare(lifted: &Lifted, states: usize, mut state: impl FnMut() -> GuestState) -> usize {
    let compiled = compile(&lifted.ops, Config::default()).expect("vector code");
    assert_eq!(compiled.stats.helper, 0, "{:02x?}", lifted.bytes);
    let mut helper_calls = 0;
    for _ in 0..states {
        let mut initial = state();
        initial.cr0 &= !(CR0_EM | CR0_TS);
        let expected = interpret(&lifted.ops, &initial);
        take_helper_calls();
        let actual = compiled.run(&initial, true);
        helper_calls += take_helper_calls();
        let (Outcome::Completed(wanted), Outcome::Completed(found)) = (&expected, &actual) else {
            panic!("{:02x?} left the region", lifted.bytes);
        };
        assert!(
            wanted == found,
            "{:02x?} k1 {:#x} rax {:#x} rdx {:#x} xmm1 {:x?} xmm2 {:x?}\n{}",
            lifted.bytes,
            initial.k[1],
            initial.gpr[0],
            initial.gpr[2],
            &initial.zmm[1][..2],
            &initial.zmm[2][..2],
            wanted.difference(found)
        );
    }
    helper_calls
}

#[test]
fn every_mask_selects_elements_without_a_helper_call() {
    let mut rng = Rng(0x656c_656d);
    for bytes in MASKED {
        let lifted = lift(bytes);
        let mut round = 0u64;
        check(&lifted, 400, || {
            let mut state = GuestState::random(&mut rng);
            state.gpr[3] = MEMORY_BASE + 0x800;
            state.zmm[6] = std::array::from_fn(|_| rng.next() & 0x1ff);
            state.k[1] = match round % 8 {
                0 => 0,
                1 => u64::MAX,
                2 => 1 << rng.below(64),
                3 => !(1 << rng.below(64)),
                4 => u64::MAX << rng.below(64),
                _ => rng.next(),
            };
            round += 1;
            state
        });
    }
}

/// Contents of the vector registers.
#[derive(Clone, Copy, Debug)]
enum Lanes {
    Random,
    /// 32-bit and 64-bit lanes with few different values.
    Repeated,
    /// Single-precision numbers around one.
    Single,
    /// As `Single`, for a conversion to half precision. Some results are tiny,
    /// which only hosts with FEAT_AFP detect like an x86 processor.
    Narrowed,
    /// Single-precision or double-precision positive numbers.
    Positive,
    /// BF16 numbers around one.
    Half,
}

/// Instructions without a loop over the bits of a mask. Memory operands start at
/// RBX.
const UNMASKED: [(&[u8], Lanes); 17] = [
    // phminposuw xmm1, [rbx + 0x20]
    (&[0x66, 0x0f, 0x38, 0x41, 0x4b, 0x20], Lanes::Random),
    // extrq xmm1, xmm2
    (&[0x66, 0x0f, 0x79, 0xca], Lanes::Random),
    // extrq xmm1, 13, 60
    (&[0x66, 0x0f, 0x78, 0xc1, 0x0d, 0x3c], Lanes::Random),
    // insertq xmm1, xmm2
    (&[0xf2, 0x0f, 0x79, 0xca], Lanes::Random),
    // insertq xmm1, xmm2, 0, 0
    (&[0xf2, 0x0f, 0x78, 0xca, 0x00, 0x00], Lanes::Random),
    // movntsd [rbx + 0x20], xmm1
    (&[0xf2, 0x0f, 0x2b, 0x4b, 0x20], Lanes::Random),
    // vp2intersectd k2, ymm1, ymm2
    (&[0x62, 0xf2, 0x77, 0x28, 0x68, 0xd2], Lanes::Repeated),
    // vp2intersectq k2, ymm1, ymm2
    (&[0x62, 0xf2, 0xf7, 0x28, 0x68, 0xd2], Lanes::Repeated),
    // vp2intersectd k2, zmm1, zmm2
    (&[0x62, 0xf2, 0x77, 0x48, 0x68, 0xd2], Lanes::Repeated),
    // vp2intersectq k2, zmm1, zmm2
    (&[0x62, 0xf2, 0xf7, 0x48, 0x68, 0xd2], Lanes::Repeated),
    // vcvtps2ph [rbx + 0x20], ymm1, 4
    (&[0xc4, 0xe3, 0x7d, 0x1d, 0x4b, 0x20, 0x04], Lanes::Narrowed),
    // vcvtps2ph [rbx + 0x20]{k1}, zmm1, 3
    (
        &[0x62, 0xf3, 0x7d, 0x49, 0x1d, 0x4b, 0x01, 0x03],
        Lanes::Narrowed,
    ),
    // vdpbf16ps zmm1{k1}, zmm2, zmm6
    (&[0x62, 0xf2, 0x6e, 0x49, 0x52, 0xce], Lanes::Half),
    // vrcp14ps zmm1{k1}, zmm2
    (&[0x62, 0xf2, 0x7d, 0x49, 0x4c, 0xca], Lanes::Single),
    // vrcp14pd zmm1, zmm2
    (&[0x62, 0xf2, 0xfd, 0x48, 0x4c, 0xca], Lanes::Positive),
    // vrsqrt14ps zmm1, zmm2
    (&[0x62, 0xf2, 0x7d, 0x48, 0x4e, 0xca], Lanes::Positive),
    // vrsqrt14pd zmm1{k1}, zmm2
    (&[0x62, 0xf2, 0xfd, 0x49, 0x4e, 0xca], Lanes::Positive),
];

#[test]
fn unusual_operands_need_no_helper_call() {
    let mut rng = Rng(0x6f70_6572);
    for (bytes, lanes) in UNMASKED {
        let lifted = lift(bytes);
        let helper_calls = compare(&lifted, 400, || {
            let mut state = GuestState::random(&mut rng);
            state.gpr[3] = MEMORY_BASE + 0x800;
            for register in [1, 2, 6] {
                state.zmm[register] = std::array::from_fn(|_| {
                    let bits = rng.next();
                    match lanes {
                        Lanes::Random => bits,
                        Lanes::Repeated => bits & 0x3_0000_0007,
                        Lanes::Single | Lanes::Narrowed => {
                            bits & 0x8fff_ffff_8fff_ffff | 0x3000_0000_3000_0000
                        }
                        Lanes::Positive => bits & 0x0fff_ffff_0fff_ffff | 0x3000_0000_3000_0000,
                        Lanes::Half => bits & 0x8fff_8fff_8fff_8fff | 0x3000_3000_3000_3000,
                    }
                });
            }
            state
        });
        if host_has_afp() || !matches!(lanes, Lanes::Narrowed) {
            assert_eq!(helper_calls, 0, "{bytes:02x?} {lanes:?}");
        }
    }
}

/// Fields of a floating-point number whose function has a normal result.
struct FpFields {
    is_binary64: bool,
    fraction_bits: u32,
    bias: u64,
}

impl FpFields {
    fn new(is_binary64: bool) -> Self {
        Self {
            is_binary64,
            fraction_bits: if is_binary64 { 52 } else { 23 },
            bias: if is_binary64 { 1023 } else { 127 },
        }
    }

    /// Numbers with the biased exponents `exponents`, next to the lowest one of
    /// each of 256 segments.
    fn segment_boundaries(&self, exponents: &[u64]) -> Vec<u64> {
        let lowest_bit = self.fraction_bits - 8;
        let fraction_mask = (1 << self.fraction_bits) - 1;
        let mut numbers = Vec::new();
        for exponent in exponents {
            for segment in 0u64..256 {
                for distance in [u64::MAX, 0, 1, 1 << (lowest_bit - 1)] {
                    let fraction = (segment << lowest_bit).wrapping_add(distance) & fraction_mask;
                    numbers.push(exponent << self.fraction_bits | fraction);
                }
            }
        }
        numbers
    }

    /// Numbers next to multiples of 1/64 and halfway between multiples of
    /// 2^-24, up to the largest n for which 2^n and 2^-n are normal.
    fn power_boundaries(&self) -> Vec<u64> {
        let limit = self.bias - 1;
        let (sign, encoded_limit) = if self.is_binary64 {
            (1 << 63, f64::to_bits(limit as f64))
        } else {
            (1 << 31, f32::to_bits(limit as f32).into())
        };
        // Zeros, a denormal number and the smallest normal one.
        let mut numbers = vec![0, 1, 1 << self.fraction_bits, encoded_limit];
        for segment in (0..64 * limit).step_by(if self.is_binary64 { 7 } else { 1 }) {
            let number = segment as f64 / 64.0;
            let tie = number + 0.5f64.powi(25);
            for number in [number, tie, tie + 0.5f64.powi(24)] {
                let bits = if self.is_binary64 {
                    number.to_bits()
                } else {
                    (number as f32).to_bits().into()
                };
                numbers.extend([bits.saturating_sub(1), bits, bits + 1]);
            }
        }
        let negative: Vec<u64> = numbers.iter().map(|bits| bits | sign).collect();
        numbers.extend(negative);
        numbers
    }
}

/// `VEXP2`, `VRCP28` and `VRSQRT28` of ZMM2.
#[test]
fn estimates_match_the_interpreter_at_their_boundaries() {
    let mut rng = Rng(0x6573_7469);
    for (opcode, w) in [
        (0xc8, 0x7d),
        (0xc8, 0xfd),
        (0xca, 0x7d),
        (0xca, 0xfd),
        (0xcc, 0x7d),
        (0xcc, 0xfd),
    ] {
        let fields = FpFields::new(w == 0xfd);
        let bias = fields.bias;
        let numbers = match opcode {
            0xc8 => fields.power_boundaries(),
            0xca => {
                let exponents = [1, 2, bias - 1, bias, bias + 1, 2 * bias - 2];
                let sign = 1 << if fields.is_binary64 { 63 } else { 31 };
                let mut numbers = fields.segment_boundaries(&exponents);
                numbers.extend(numbers.clone().into_iter().map(|bits| bits | sign));
                numbers
            }
            _ => {
                let exponents = [1, 2, bias - 1, bias, bias + 1, 2 * bias - 1, 2 * bias];
                fields.segment_boundaries(&exponents)
            }
        };
        // vexp2ps zmm1, zmm2 and so on.
        let lifted = lift(&[0x62, 0xf2, w, 0x48, opcode, 0xca]);
        let mut remaining = numbers.iter().copied().cycle();
        let mut next = || remaining.next().unwrap();
        let lanes = if fields.is_binary64 { 8 } else { 16 };
        check(&lifted, numbers.len().div_ceil(lanes), || {
            let mut state = GuestState::random(&mut rng);
            state.zmm[2] = std::array::from_fn(|_| {
                let low = next();
                if fields.is_binary64 {
                    low
                } else {
                    next() << 32 | low
                }
            });
            state
        });
    }
}

/// Every control byte, with strings of few different elements and with lengths
/// around the number of elements.
#[test]
fn packed_strings_are_compared_without_a_helper_call() {
    const BYTES: [u8; 8] = [b'a', b'b', b'a', b'c', b'a', 0x80, 0xff, 0];
    let mut rng = Rng(0x7374_7269);
    for opcode in 0x60..=0x63 {
        for control in 0..0x80 {
            // xmm1, xmm2
            let legacy = [0x66, 0x0f, 0x3a, opcode, 0xca, control];
            let vex = [0xc4, 0xe3, 0x79, opcode, 0xca, control];
            for bytes in [legacy, vex] {
                let lifted = lift(&bytes);
                check(&lifted, 40, || {
                    let mut state = GuestState::random(&mut rng);
                    // Fewer different elements make long matches likely.
                    let choices = [1, 2, 4, 7, 8][rng.below(5) as usize];
                    let is_word = control & 1 != 0;
                    let mut vector = || {
                        let element = |rng: &mut Rng| BYTES[rng.below(choices) as usize];
                        let mut bytes: [u8; 16] = std::array::from_fn(|_| element(&mut rng));
                        let is_terminated = rng.one_in(3);
                        let end = rng.below(16) as usize & !usize::from(is_word);
                        if is_terminated {
                            bytes[end] = 0;
                        }
                        if is_word {
                            for index in (1..16).step_by(2) {
                                bytes[index] = if bytes[index - 1] == 0x80 { 0xff } else { 0 };
                            }
                        }
                        let bits = u128::from_le_bytes(bytes);
                        [bits as u64, (bits >> 64) as u64]
                    };
                    let (first, second) = (vector(), vector());
                    state.zmm[1][..2].copy_from_slice(&first);
                    state.zmm[2][..2].copy_from_slice(&second);
                    for register in [0, 2] {
                        let length = rng.below(40).wrapping_sub(20);
                        // The upper half has no influence without VEX.W.
                        state.gpr[register] = length & 0xffff_ffff | rng.next() << 32;
                    }
                    state
                });
            }
        }
    }
}
