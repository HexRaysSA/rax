//! Replay classification of operations with several of the legacy, VEX and EVEX encodings.

use super::*;

mod fp_arithmetic;
mod fp_compare;
mod fp_estimate;
mod fp_horizontal_addsub;
mod fp_shuffle;
mod high_low_move;
mod legacy_vex_fp_compare;
mod packed_extend;
mod scalar_fp_to_int;
mod scalar_int_to_fp;
mod scalar_move;
