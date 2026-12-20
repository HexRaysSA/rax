//! Additional scalar register-only instructions that route through the sem
//! dispatch layer but were previously unimplemented:
//!   * `A5_ACS`         -- `Rxx,Pe = vacsh(Rss,Rtt)` (vector add-compare-select).
//!   * `S2_cabacdecbin` -- `Rdd = decbin(Rss,Rtt)` (CABAC regular-bin decode, +P0).
//!   * `A4_tlbmatch`    -- `Pd = tlbmatch(Rss,Rt)` (pure-function TLB-entry match).
//!
//! Semantics are taken verbatim from the Hexagon V68 spec
//! (`tools/generators/hexagon/qemu/imported/{alu,shift,compare}.idef`) and verified against
//! the `qemu-hexagon` reference oracle
//! (`tests/suites/differential/hexagon/scalar.rs`).

use super::{SemCtx, fld};
use rax_model_hexagon::opcode::{DecodedOp, Opcode};

use rax_model_hexagon::cabac::{AC_NEXT_STATE_LPS_64, AC_NEXT_STATE_MPS_64, R_LPS_TABLE_64X4};

/// Execute an "extra2" opcode. Returns `false` if `op` is not in this set.
pub fn exec(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    match op {
        // A5_ACS: Rxx32,Pe4 = vacsh(Rss32,Rtt32)
        //
        //   for i in 0..4:
        //     xv = (int)Rxx.h[i];  sv = (int)Rss.h[i];  tv = (int)Rtt.h[i];
        //     xv = xv + tv;     // 17-bit datapath, no saturation here
        //     sv = sv - tv;     // 17-bit datapath, no saturation here
        //     Pe[2i]   = Pe[2i+1] = (xv > sv);
        //     Rxx.h[i] = fSATH(fMAX(xv, sv));
        Opcode::A5_ACS => {
            let rxx = ctx.rp(fld(d, b'x'));
            let rss = ctx.rp(fld(d, b's'));
            let rtt = ctx.rp(fld(d, b't'));
            let mut out: u64 = 0;
            let mut pe: u8 = 0;
            for i in 0..4 {
                let xv = ((rxx >> (i * 16)) & 0xffff) as u16 as i16 as i32;
                let sv0 = ((rss >> (i * 16)) & 0xffff) as u16 as i16 as i32;
                let tv = ((rtt >> (i * 16)) & 0xffff) as u16 as i16 as i32;
                let xv = xv + tv;
                let sv = sv0 - tv;
                if xv > sv {
                    pe |= 0b11 << (i * 2);
                }
                let max = if xv > sv { xv } else { sv };
                // fSATH(16): saturating clamp that raises the sticky USR overflow
                // bit when it clamps (matches hardware USR:0 semantics).
                let h = ctx.sat_n(max as i64, 16) as u16 as u64;
                out |= h << (i * 16);
            }
            ctx.set_rp(fld(d, b'x'), out);
            ctx.set_p(fld(d, b'e'), pe);
        }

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

        // A4_tlbmatch: Pd4 = tlbmatch(Rss32,Rt32)
        //
        //   MASK  = 0x07ffffff
        //   TLBLO = Rss.w0;  TLBHI = Rss.w1
        //   SIZE  = min(6, cl1(~brev(TLBLO)))      // count leading ones of reverse(~TLBLO)
        //   MASK &= 0xffffffff << (2*SIZE)
        //   Pd = 8bitsof( bit31(TLBHI) && ((TLBHI & MASK) == (Rt & MASK)) )
        Opcode::A4_tlbmatch => {
            let rss = ctx.rp(fld(d, b's'));
            let rt = ctx.r(fld(d, b't'));
            let tlblo = rss as u32; // Rss.w0
            let tlbhi = (rss >> 32) as u32; // Rss.w1
            let mut mask: u32 = 0x07ff_ffff;
            // cl1_4(~brev_4(TLBLO)) = leading ones of bit-reversed (~TLBLO).
            let v = (!tlblo).reverse_bits();
            let size = v.leading_ones().min(6);
            mask &= 0xffff_ffffu32.wrapping_shl(2 * size);
            let valid = (tlbhi >> 31) & 1 != 0;
            let matched = valid && ((tlbhi & mask) == (rt & mask));
            ctx.set_p(fld(d, b'd'), if matched { 0xff } else { 0x00 });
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
