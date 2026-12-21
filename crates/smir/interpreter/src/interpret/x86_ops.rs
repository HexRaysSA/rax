//! Scalar x86 operation interpretation

use crate::interpret::*;

impl SmirInterpreter {
    pub(crate) fn x86_rcl(
        val: u64,
        count: u64,
        carry_in: bool,
        width: OpWidth,
    ) -> (u64, bool, u64) {
        let bits = width.bits() as u64;
        let cmask = if bits == 64 { 0x3F } else { 0x1F };
        let effective = (count & cmask) % (bits + 1);
        let mut result = val & width.mask();
        let mut carry = carry_in;

        for _ in 0..effective {
            let msb = ((result >> (bits - 1)) & 1) != 0;
            result = ((result << 1) | u64::from(carry)) & width.mask();
            carry = msb;
        }

        (result, carry, effective)
    }

    pub(crate) fn x86_rcr(
        val: u64,
        count: u64,
        carry_in: bool,
        width: OpWidth,
    ) -> (u64, bool, u64) {
        let bits = width.bits() as u64;
        let cmask = if bits == 64 { 0x3F } else { 0x1F };
        let effective = (count & cmask) % (bits + 1);
        let mut result = val & width.mask();
        let mut carry = carry_in;

        for _ in 0..effective {
            let lsb = (result & 1) != 0;
            result = (result >> 1) | (u64::from(carry) << (bits - 1));
            carry = lsb;
        }

        (result & width.mask(), carry, effective)
    }

    pub fn x86_hardware_random(width: OpWidth, _seed: bool) -> (u64, bool) {
        #[cfg(unix)]
        {
            use std::io::Read;

            // `/dev/urandom` is available across the supported Unix hosts and
            // avoids linking libc's `getentropy`, which is absent from the old
            // glibc sysroots used by several cross targets.
            let bytes = (width.bits() / 8) as usize;
            let mut value_bytes = [0u8; 8];
            if std::fs::File::open("/dev/urandom")
                .and_then(|mut source| source.read_exact(&mut value_bytes[..bytes]))
                .is_ok()
            {
                let value = u64::from_le_bytes(value_bytes);
                return (value & width.mask(), true);
            }
        }
        // Architecturally permitted source-not-ready outcome.
        (0, false)
    }

    pub(crate) fn x86_approx28_emulate(
        argument: u64,
        coefficients: &[(u64, u64, u64)],
    ) -> (u64, i32) {
        let index = (argument >> 22) as usize;
        let fraction = argument & 0x3F_FFFF;
        let square = fraction * fraction >> 24;
        let (a_raw, b_raw, c_raw) = coefficients[index];
        let a = (a_raw << 20) as i64;
        let b = ((b_raw as i64) - 0x40_0000) << 3;
        let c = (c_raw << 3) as i64;
        let polynomial = a + b * fraction as i64 + c * square as i64;
        debug_assert!(polynomial > 0);
        let polynomial = polynomial as u64;
        let shift = polynomial.leading_zeros();
        debug_assert!(shift <= 11);
        (polynomial << shift, 1033 - shift as i32)
    }

    pub(in crate::interpret) fn x86_approx28_finish(
        sign: u64,
        mut significand: u64,
        polynomial_exponent: i32,
        scale: i32,
        format: X86SimdFpFormat,
    ) -> u64 {
        match format.total_bits {
            32 => {
                let mut final_scale = scale + polynomial_exponent + 127 - 1023;
                final_scale = final_scale.max(-25);
                while final_scale <= 0 {
                    final_scale += 1;
                    significand = (significand >> 1) | (significand & 1);
                }

                let increment = 1u64 << 39;
                let mut round_state = (significand >> 39) & 3;
                if significand & (increment - 1) != 0 {
                    round_state |= 2;
                }
                if round_state == 3 {
                    significand = significand.wrapping_add(increment);
                }
                if significand < increment {
                    final_scale += 1;
                    significand = (significand >> 1) | (1u64 << 63);
                }

                let result = significand >> 40;
                if result < (1 << 23) {
                    sign
                } else if final_scale > 254 {
                    sign | 0x7F80_0000
                } else {
                    sign | ((final_scale as u64) << 23) | (result & 0x7F_FFFF)
                }
            }
            64 => {
                let mut final_scale = scale + polynomial_exponent;
                final_scale = final_scale.max(-54);
                while final_scale <= 0 {
                    final_scale += 1;
                    significand = (significand >> 1) | (significand & 1);
                }
                let result = significand >> 11;
                if result < (1u64 << 52) {
                    sign
                } else if final_scale > 2046 {
                    sign | 0x7FF0_0000_0000_0000
                } else {
                    sign | ((final_scale as u64) << 52) | (result & 0xF_FFFF_FFFF_FFFF)
                }
            }
            _ => unreachable!("VRCP28 supports FP32 and FP64"),
        }
    }

    pub(crate) fn x86_exp2_emulate_fraction(argument: u64) -> (u64, i32) {
        let index = (argument >> 22) as usize;
        let fraction = argument & 0x3F_FFFF;
        let square = fraction * fraction >> 24;
        let (a, b, c) = X86_EXP2_23_COEFFICIENTS[index];
        let polynomial = (a << 24) + (b << 9) * fraction + (c << 9) * square;
        let shift = polynomial.leading_zeros();
        debug_assert!(shift <= 11);
        (polynomial << shift, 1033 - shift as i32)
    }
}
