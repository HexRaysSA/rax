//! Vector lane access, masking and element-wise operations.

use super::*;

impl SmirInterpreter {
    pub fn get_lane(value: &VecValue, lane: u8, elem_bits: u32) -> u64 {
        let bit_index = lane as u32 * elem_bits;
        let word_index = (bit_index / 64) as usize;
        let bit_offset = bit_index % 64;

        // VecValue is a fixed 1024-bit (16-word) backing store. A lane whose
        // bits fall outside it has no storage; reading it as 0 keeps an
        // oversized/invalid VLane lane count from indexing out of bounds and
        // panicking (or aborting an aborting build) instead of corrupting memory.
        if word_index >= value.len() {
            return 0;
        }

        if elem_bits == 64 {
            return value[word_index];
        }

        let mask = (1u64 << elem_bits) - 1;
        if bit_offset + elem_bits <= 64 {
            (value[word_index] >> bit_offset) & mask
        } else {
            let low = value[word_index] >> bit_offset;
            let high = value
                .get(word_index + 1)
                .map_or(0, |w| w << (64 - bit_offset));
            (low | high) & mask
        }
    }

    pub fn set_lane(value: &mut VecValue, lane: u8, elem_bits: u32, bits: u64) {
        let bit_index = lane as u32 * elem_bits;
        let word_index = (bit_index / 64) as usize;
        let bit_offset = bit_index % 64;

        // Out-of-range lanes (see `get_lane`) have no backing storage; drop the
        // write rather than indexing past the 1024-bit VecValue and aborting.
        if word_index >= value.len() {
            return;
        }

        if elem_bits == 64 {
            value[word_index] = bits;
            return;
        }

        let mask = (1u64 << elem_bits) - 1;
        let bits = bits & mask;
        if bit_offset + elem_bits <= 64 {
            let clear = !(mask << bit_offset);
            value[word_index] = (value[word_index] & clear) | (bits << bit_offset);
        } else if word_index + 1 < value.len() {
            let low_bits = 64 - bit_offset;
            let low_mask = (1u64 << low_bits) - 1;
            let high_bits = elem_bits - low_bits;
            let high_mask = (1u64 << high_bits) - 1;

            value[word_index] =
                (value[word_index] & !(low_mask << bit_offset)) | ((bits & low_mask) << bit_offset);
            value[word_index + 1] = (value[word_index + 1] & !high_mask) | (bits >> low_bits);
        }
    }

    pub(crate) fn apply_vector_mask(
        result: &mut VecValue,
        old: &VecValue,
        mask_bits: Option<u64>,
        zeroing: bool,
        width: VecWidth,
        elem: VecElementType,
    ) {
        let Some(mask_bits) = mask_bits else {
            return;
        };
        let bits = elem.bytes() * 8;
        for lane in 0..width.lanes(elem) as u8 {
            if mask_bits & (1u64 << lane) == 0 {
                let inactive = if zeroing {
                    0
                } else {
                    Self::get_lane(old, lane, bits)
                };
                Self::set_lane(result, lane, bits, inactive);
            }
        }
    }

    pub fn vec_binary_op<F>(
        &self,
        ctx: &mut SmirContext,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        elem: VecElementType,
        lanes: u8,
        op: F,
    ) where
        F: Fn(u64, u64) -> u64,
    {
        let a = Self::read_vec(ctx, src1);
        let b = Self::read_vec(ctx, src2);

        let elem_bits = elem.bytes() * 8;
        let mut result = [0u64; 16];

        for lane in 0..lanes {
            let a_elem = Self::get_lane(&a, lane, elem_bits);
            let b_elem = Self::get_lane(&b, lane, elem_bits);
            let res_elem = op(a_elem, b_elem);
            Self::set_lane(&mut result, lane, elem_bits, res_elem);
        }

        Self::write_vec(ctx, dst, result);
    }

    pub(crate) fn vec_unary_op<F>(
        &self,
        ctx: &mut SmirContext,
        dst: VReg,
        src: VReg,
        elem: VecElementType,
        lanes: u8,
        op: F,
    ) where
        F: Fn(u64) -> u64,
    {
        let a = Self::read_vec(ctx, src);
        let elem_bits = elem.bytes() * 8;
        let mut result = [0u64; 16];
        for lane in 0..lanes {
            let a_elem = Self::get_lane(&a, lane, elem_bits);
            Self::set_lane(&mut result, lane, elem_bits, op(a_elem));
        }
        Self::write_vec(ctx, dst, result);
    }

    pub(crate) fn vec_unary_op_f32<F>(
        &self,
        ctx: &mut SmirContext,
        dst: VReg,
        src: VReg,
        lanes: u8,
        op: F,
    ) where
        F: Fn(f32) -> f32,
    {
        let a = Self::read_vec(ctx, src);
        let mut result = [0u64; 16];
        for lane in 0..lanes {
            let a_bits = Self::get_lane(&a, lane, 32) as u32;
            let res = op(f32::from_bits(a_bits));
            Self::set_lane(&mut result, lane, 32, res.to_bits() as u64);
        }
        Self::write_vec(ctx, dst, result);
    }

    pub(crate) fn vec_unary_op_f64<F>(
        &self,
        ctx: &mut SmirContext,
        dst: VReg,
        src: VReg,
        lanes: u8,
        op: F,
    ) where
        F: Fn(f64) -> f64,
    {
        let a = Self::read_vec(ctx, src);
        let mut result = [0u64; 16];
        for lane in 0..lanes {
            let a_bits = Self::get_lane(&a, lane, 64);
            let res = op(f64::from_bits(a_bits));
            Self::set_lane(&mut result, lane, 64, res.to_bits());
        }
        Self::write_vec(ctx, dst, result);
    }

    pub(crate) fn vec_binary_op_f32<F>(
        &self,
        ctx: &mut SmirContext,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        lanes: u8,
        op: F,
    ) where
        F: Fn(f32, f32) -> f32,
    {
        let a = Self::read_vec(ctx, src1);
        let b = Self::read_vec(ctx, src2);
        let mut result = [0u64; 16];

        for lane in 0..lanes {
            let a_bits = Self::get_lane(&a, lane, 32) as u32;
            let b_bits = Self::get_lane(&b, lane, 32) as u32;
            let res = op(f32::from_bits(a_bits), f32::from_bits(b_bits));
            Self::set_lane(&mut result, lane, 32, res.to_bits() as u64);
        }

        Self::write_vec(ctx, dst, result);
    }

    pub(crate) fn vec_binary_op_f64<F>(
        &self,
        ctx: &mut SmirContext,
        dst: VReg,
        src1: VReg,
        src2: VReg,
        lanes: u8,
        op: F,
    ) where
        F: Fn(f64, f64) -> f64,
    {
        let a = Self::read_vec(ctx, src1);
        let b = Self::read_vec(ctx, src2);
        let mut result = [0u64; 16];

        for lane in 0..lanes {
            let a_bits = Self::get_lane(&a, lane, 64);
            let b_bits = Self::get_lane(&b, lane, 64);
            let res = op(f64::from_bits(a_bits), f64::from_bits(b_bits));
            Self::set_lane(&mut result, lane, 64, res.to_bits());
        }

        Self::write_vec(ctx, dst, result);
    }
}
