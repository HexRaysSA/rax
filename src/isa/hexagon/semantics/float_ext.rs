//! Integer partial products and register operations in the extension table.

use super::{SemCtx, fld};
use crate::isa::hexagon::opcode::{DecodedOp, Opcode};

#[inline]
fn getuword(v: u64, n: u32) -> u64 {
    (v >> (n * 32)) & 0xffff_ffff
}

pub fn exec(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    let rd = fld(d, b'd');
    let sp = |c: &SemCtx| c.rp(fld(d, b's'));
    let tp = |c: &SemCtx| c.rp(fld(d, b't'));
    match op {
        Opcode::F2_dfmpyll => {
            let prod = getuword(sp(ctx), 0).wrapping_mul(getuword(tp(ctx), 0)); // u32*u32 -> u64
            let mut rdd = (prod >> 32) << 1;
            if getuword(prod, 0) != 0 {
                rdd |= 1; // fSETBIT(0,RddV,1)
            }
            ctx.set_rp(rd, rdd);
        }
        Opcode::F2_dfmpylh => {
            // V68 PRM p. 529. This integer partial product reads and
            // writes the same accumulator pair, including operand aliases.
            let x = fld(d, b'x');
            let accumulator = ctx.rp(x);
            let low = getuword(sp(ctx), 0);
            let high = getuword(tp(ctx), 1);
            let mantissa = 0x0010_0000 | (high & 0x000f_ffff);
            let addend = (low * mantissa) << 1;
            ctx.set_rp(x, accumulator.wrapping_add(addend));
        }
        Opcode::C2_vmux => {
            let pu = ctx.p(fld(d, b'u'));
            let ss = sp(ctx);
            let tt = tp(ctx);
            let mut rdd = 0u64;
            for i in 0..8u32 {
                let byte = if (pu >> i) & 1 == 1 {
                    (ss >> (i * 8)) & 0xff
                } else {
                    (tt >> (i * 8)) & 0xff
                };
                rdd |= byte << (i * 8);
            }
            ctx.set_rp(rd, rdd);
        }

        Opcode::Y2_barrier | Opcode::Y2_syncht => {
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        }

        Opcode::R6_release_at_vi | Opcode::R6_release_st_vi => {
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        }

        Opcode::Y2_dccleana
        | Opcode::Y2_dccleaninva
        | Opcode::Y2_dcinva
        | Opcode::Y4_l2fetch
        | Opcode::Y5_l2fetch
        | Opcode::Y2_dcfetchbo
        | Opcode::Y2_icinva
        | Opcode::Y2_isync => {
            // No register results. The CPU checks ICINVA translation and
            // retires invalidation and ISYNC at the packet boundary.
        }

        _ => return false,
    }
    true
}
