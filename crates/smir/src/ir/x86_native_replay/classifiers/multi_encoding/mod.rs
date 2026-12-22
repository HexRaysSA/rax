//! Replay classifiers for operations with several of the legacy, VEX and EVEX encodings.

use super::*;

mod fp16_narrow;
mod fp32_fp64_convert;
mod fp_arithmetic;
mod fp_compare;
mod fp_estimate;
mod fp_horizontal;
mod fp_round;
mod fp_shuffle;
mod fp_sqrt;
mod gfni;
mod packed_extend;
mod packed_move;
mod scalar_fp_convert;
mod scalar_fp_to_int;
mod scalar_int_to_fp;
mod scalar_lane_transfer;
mod scalar_move;
mod vpclmulqdq;

pub use fp_compare::*;
pub use fp_round::*;
pub use fp16_narrow::*;
pub use gfni::*;
pub use packed_extend::*;
pub use packed_move::*;
pub use scalar_fp_convert::*;
pub use scalar_lane_transfer::*;
