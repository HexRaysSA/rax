//! Scalar/pair ALU instructions (`A2_*`, `A4_*`): nop, add/sub/logical, min/max,
//! abs/neg, saturate, sign-extend, halfword shift and combine. Semantics from
//! the Hexagon V68 spec.

use super::{SemCtx, fimm_s, fld};
use rax_model_hexagon::opcode::{DecodedOp, Opcode};

/// Execute an ALU-class opcode. Returns `false` if `op` is not in this class.
pub fn exec(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    // Field readers, scoped to this instruction.
    let s = |c: &SemCtx| c.r(fld(d, b's'));
    let t = |c: &SemCtx| c.r(fld(d, b't'));
    let sp = |c: &SemCtx| c.rp(fld(d, b's'));
    let tp = |c: &SemCtx| c.rp(fld(d, b't'));
    let rd = fld(d, b'd');

    match op {
        Opcode::A2_nop => {}

        // ---- 64-bit pair add/sub/logical ----
        Opcode::A2_addp => {
            let v = sp(ctx).wrapping_add(tp(ctx));
            ctx.set_rp(rd, v);
        }
        Opcode::A2_subp => {
            let v = tp(ctx).wrapping_sub(sp(ctx)); // sub(Rtt,Rss)
            ctx.set_rp(rd, v);
        }
        Opcode::A2_andp => {
            let v = sp(ctx) & tp(ctx);
            ctx.set_rp(rd, v);
        }
        Opcode::A2_orp => {
            let v = sp(ctx) | tp(ctx);
            ctx.set_rp(rd, v);
        }
        Opcode::A2_xorp => {
            let v = sp(ctx) ^ tp(ctx);
            ctx.set_rp(rd, v);
        }
        Opcode::A2_negp => {
            let v = (sp(ctx) as i64).wrapping_neg() as u64;
            ctx.set_rp(rd, v);
        }
        Opcode::A2_notp => {
            let v = !sp(ctx);
            ctx.set_rp(rd, v);
        }
        Opcode::A4_andnp => {
            let v = tp(ctx) & !sp(ctx); // and(Rtt,~Rss)
            ctx.set_rp(rd, v);
        }
        Opcode::A4_ornp => {
            let v = tp(ctx) | !sp(ctx); // or(Rtt,~Rss)
            ctx.set_rp(rd, v);
        }

        // ---- 64-bit pair abs / min / max ----
        Opcode::A2_absp => {
            let v = (sp(ctx) as i64).wrapping_abs() as u64;
            ctx.set_rp(rd, v);
        }
        Opcode::A2_maxp => {
            let v = (sp(ctx) as i64).max(tp(ctx) as i64) as u64;
            ctx.set_rp(rd, v);
        }
        Opcode::A2_minp => {
            let v = (tp(ctx) as i64).min(sp(ctx) as i64) as u64; // min(Rtt,Rss)
            ctx.set_rp(rd, v);
        }
        Opcode::A2_maxup => {
            let v = sp(ctx).max(tp(ctx));
            ctx.set_rp(rd, v);
        }
        Opcode::A2_minup => {
            let v = tp(ctx).min(sp(ctx)); // minu(Rtt,Rss)
            ctx.set_rp(rd, v);
        }

        // ---- 64-bit saturating add (fADDSAT64) ----
        Opcode::A2_addpsat => {
            let a = sp(ctx) as i64;
            let b = tp(ctx) as i64;
            let (sum, ovf) = a.overflowing_add(b);
            let r = if ovf {
                ctx.set_ovf();
                if a < 0 { i64::MIN } else { i64::MAX }
            } else {
                sum
            };
            ctx.set_rp(rd, r as u64);
        }

        // ---- halfword shifts (32-bit) ----
        Opcode::A2_aslh => {
            let v = s(ctx) << 16;
            ctx.set_r(rd, v);
        }
        Opcode::A2_asrh => {
            let v = ((s(ctx) as i32) >> 16) as u32;
            ctx.set_r(rd, v);
        }

        // ---- abs / neg (32-bit) ----
        Opcode::A2_abs => {
            let v = (s(ctx) as i32).wrapping_abs() as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_abssat => {
            let a = (s(ctx) as i32 as i64).abs();
            let v = ctx.sat_n(a, 32) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_negsat => {
            let v = ctx.sat_n(-(s(ctx) as i32 as i64), 32) as u32;
            ctx.set_r(rd, v);
        }

        // ---- min / max (32-bit) ----  (note operand order differs per spec)
        Opcode::A2_max => {
            let v = (s(ctx) as i32).max(t(ctx) as i32) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_maxu => {
            let v = s(ctx).max(t(ctx));
            ctx.set_r(rd, v);
        }
        Opcode::A2_min => {
            let v = (t(ctx) as i32).min(s(ctx) as i32) as u32; // min(Rt,Rs)
            ctx.set_r(rd, v);
        }
        Opcode::A2_minu => {
            let v = t(ctx).min(s(ctx));
            ctx.set_r(rd, v);
        }

        // ---- saturating add/sub (32-bit, computed in 64-bit) ----
        Opcode::A2_addsat => {
            let v = ctx.sat_n(s(ctx) as i32 as i64 + t(ctx) as i32 as i64, 32) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_subsat => {
            let v = ctx.sat_n(t(ctx) as i32 as i64 - s(ctx) as i32 as i64, 32) as u32; // sub(Rt,Rs)
            ctx.set_r(rd, v);
        }

        // ---- saturate / sign-extend ----
        Opcode::A2_sat => {
            let v = ctx.sat_n(sp(ctx) as i64, 32) as u32; // sat(Rss) 64->32
            ctx.set_r(rd, v);
        }
        Opcode::A2_satb => {
            let v = ctx.sat_n(s(ctx) as i32 as i64, 8) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_sath => {
            let v = ctx.sat_n(s(ctx) as i32 as i64, 16) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_satub => {
            let v = ctx.satu_n(s(ctx) as i32 as i64, 8) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_satuh => {
            let v = ctx.satu_n(s(ctx) as i32 as i64, 16) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_sxtw => {
            let v = s(ctx) as i32 as i64 as u64;
            ctx.set_rp(rd, v);
        }

        // ---- logical with negated operand ----
        Opcode::A4_andn => {
            let v = t(ctx) & !s(ctx); // and(Rt,~Rs)
            ctx.set_r(rd, v);
        }
        Opcode::A4_orn => {
            let v = t(ctx) | !s(ctx); // or(Rt,~Rs)
            ctx.set_r(rd, v);
        }

        // ---- immediate or/sub-reverse ----
        Opcode::A2_orir => {
            let v = s(ctx) | fimm_s(d, b'i', ctx.immext) as u32;
            ctx.set_r(rd, v);
        }
        Opcode::A2_subri => {
            let v = (fimm_s(d, b'i', ctx.immext) as u32).wrapping_sub(s(ctx));
            ctx.set_r(rd, v);
        }

        // ---- combine ----
        Opcode::A2_combinew => {
            // combine(Rs,Rt): high word = Rs, low word = Rt.
            let v = ((s(ctx) as u64) << 32) | (t(ctx) as u64);
            ctx.set_rp(rd, v);
        }
        Opcode::A2_combineii => {
            // combine(#s8,#S8): high = siV (field i, extendable), low = SiV (field I).
            let hi = fimm_s(d, b'i', ctx.immext) as u32 as u64;
            let lo = fimm_s(d, b'I', None) as u32 as u64;
            ctx.set_rp(rd, (hi << 32) | lo);
        }

        // ---- halfword combine: Rd = (Rt.X << 16) | Rs.Y ----
        Opcode::A2_combine_hh => {
            let v = ((t(ctx) >> 16) << 16) | (s(ctx) >> 16);
            ctx.set_r(rd, v);
        }
        Opcode::A2_combine_hl => {
            let v = ((t(ctx) >> 16) << 16) | (s(ctx) & 0xffff);
            ctx.set_r(rd, v);
        }
        Opcode::A2_combine_lh => {
            let v = ((t(ctx) & 0xffff) << 16) | (s(ctx) >> 16);
            ctx.set_r(rd, v);
        }
        Opcode::A2_combine_ll => {
            let v = ((t(ctx) & 0xffff) << 16) | (s(ctx) & 0xffff);
            ctx.set_r(rd, v);
        }

        _ => return false,
    }
    true
}
