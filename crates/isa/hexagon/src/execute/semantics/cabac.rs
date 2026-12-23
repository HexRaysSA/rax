//! CABAC regular-bin decoding: `S2_cabacdecbin`, `Rdd = decbin(Rss,Rtt)`, which
//! also writes P0.
//!
//! Semantics are taken verbatim from the Hexagon V68 spec
//! (`tools/generators/hexagon/qemu/imported/shift.idef`) and verified against
//! the `qemu-hexagon` reference oracle
//! (`tests/suites/differential/hexagon/scalar.rs`).

use super::{SemCtx, fld};
use rax_model_hexagon::cabac::{AC_NEXT_STATE_LPS_64, AC_NEXT_STATE_MPS_64, R_LPS_TABLE_64X4};
use rax_model_hexagon::opcode::{DecodedOp, Opcode};

/// Execute a CABAC opcode. Returns `false` if `op` is not in this class.
pub fn exec(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    match op {
        // S2_cabacdecbin: Rdd32 = decbin(Rss32,Rtt32)  (also writes P0)
        Opcode::S2_cabacdecbin => {
            let rss = ctx.rp(fld(d, b's'));
            let rtt = ctx.rp(fld(d, b't'));

            let rtt_w1 = (rtt >> 32) as u32;
            let rtt_w0 = rtt as u32;
            let state = (rtt_w1 & 0x3f) as usize; // bits [5:0]
            let val_mps = (rtt_w1 >> 8) & 1; // bit [8]
            let bitpos = rtt_w0 & 0x1f; // bits [4:0]

            let mut range = rss as u32; // Rss.w0
            let mut offset = (rss >> 32) as u32; // Rss.w1

            range <<= bitpos;
            offset <<= bitpos;

            let r_lps = (R_LPS_TABLE_64X4[state][((range >> 29) & 3) as usize] as u32) << 23;
            let r_mps = (range & 0xff80_0000).wrapping_sub(r_lps);

            let mut rdd_w0: u32;
            let rdd_w1: u32;
            let p0: u8;

            if offset < r_mps {
                // most probable region
                rdd_w0 = AC_NEXT_STATE_MPS_64[state] as u32;
                rdd_w0 = insert_range(rdd_w0, 8, 8, val_mps);
                rdd_w0 = insert_range(rdd_w0, 31, 23, r_mps >> 23);
                rdd_w1 = offset;
                p0 = val_mps as u8;
            } else {
                // least probable region
                rdd_w0 = AC_NEXT_STATE_LPS_64[state] as u32;
                let mps_bit = if state == 0 { 1 - val_mps } else { val_mps };
                rdd_w0 = insert_range(rdd_w0, 8, 8, mps_bit);
                rdd_w0 = insert_range(rdd_w0, 31, 23, r_lps >> 23);
                rdd_w1 = offset.wrapping_sub(r_mps);
                p0 = (val_mps ^ 1) as u8;
            }

            let rdd = (rdd_w0 as u64) | ((rdd_w1 as u64) << 32);
            ctx.set_rp(fld(d, b'd'), rdd);
            ctx.set_p(0, p0);
        }

        _ => return false,
    }
    true
}

/// `fINSERT_RANGE(reg, hibit, lobit, val)`: replace bits `[hibit:lobit]` of
/// `reg` with the low `(hibit-lobit+1)` bits of `val`.
#[inline]
fn insert_range(reg: u32, hibit: u32, lobit: u32, val: u32) -> u32 {
    let width = hibit - lobit + 1;
    let field_mask = if width >= 32 {
        u32::MAX
    } else {
        (1u32 << width) - 1
    };
    (reg & !(field_mask << lobit)) | ((val & field_mask) << lobit)
}
