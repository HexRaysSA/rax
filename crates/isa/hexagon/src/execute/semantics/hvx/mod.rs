//! Dispatch HVX instructions over 128-byte vector registers.
//!
//! The lane arithmetic below handles byte, halfword and word operations.
//! The remaining instruction families use the same packet context.

use super::{SemCtx, fimm_u, fld};
use rax_model_hexagon::opcode::{DecodedOp, Opcode};

mod addsub;
mod carry;
mod cmp;
mod cmpacc;
mod cmpy;
mod conv;
mod float;
mod hist;
mod lut;
mod minmax;
mod mpy;
mod mpys;
mod mpyv;
mod perm;
mod permx;
mod predop;
mod rmpy;
mod round;
mod shift;
mod transfers;
mod v6mpy;

pub(super) fn dispatch(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    float::exec(op, d, ctx)
        || lane_arithmetic(op, d, ctx)
        || mpy::exec(op, d, ctx)
        || perm::exec(op, d, ctx)
        || cmp::exec(op, d, ctx)
        || shift::exec(op, d, ctx)
        || minmax::exec(op, d, ctx)
        || mpyv::exec(op, d, ctx)
        || mpys::exec(op, d, ctx)
        || rmpy::exec(op, d, ctx)
        || cmpy::exec(op, d, ctx)
        || conv::exec(op, d, ctx)
        || lut::exec(op, d, ctx)
        || addsub::exec(op, d, ctx)
        || round::exec(op, d, ctx)
        || permx::exec(op, d, ctx)
        || predop::exec(op, d, ctx)
        || cmpacc::exec(op, d, ctx)
        || transfers::exec(op, d, ctx)
        || carry::exec(op, d, ctx)
        || hist::exec(op, d, ctx)
        || v6mpy::exec(op, d, ctx)
}

/// HVX fVSAT operations clamp the lane without updating the scalar USR:OVF.
/// The HVX instruction definitions distinguish these from scalar fSAT.
#[inline]
fn sat_signed(value: i64, bits: u32) -> i64 {
    let sign = 1i64 << (bits - 1);
    value.clamp(-sign, sign - 1)
}

#[inline]
fn sat_unsigned(value: i64, bits: u32) -> i64 {
    value.clamp(0, (1i64 << bits) - 1)
}

/// 128-byte vector viewed as raw bytes (little-endian within each u32 word).
type Bytes = [u8; 128];

#[inline]
fn to_bytes(v: &[u32; 32]) -> Bytes {
    let mut b = [0u8; 128];
    for i in 0..32 {
        b[i * 4..i * 4 + 4].copy_from_slice(&v[i].to_le_bytes());
    }
    b
}

#[inline]
fn from_bytes(b: &Bytes) -> [u32; 32] {
    let mut v = [0u32; 32];
    for i in 0..32 {
        v[i] = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    }
    v
}

#[inline]
fn get_h(b: &Bytes, i: usize) -> u16 {
    u16::from_le_bytes([b[i * 2], b[i * 2 + 1]])
}
#[inline]
fn set_h(b: &mut Bytes, i: usize, val: u16) {
    b[i * 2..i * 2 + 2].copy_from_slice(&val.to_le_bytes());
}
#[inline]
fn get_w(b: &Bytes, i: usize) -> u32 {
    u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]])
}
#[inline]
fn set_w(b: &mut Bytes, i: usize, val: u32) {
    b[i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
}

/// Apply a per-byte binary op across all 128 byte lanes.
fn map_b(a: &Bytes, c: &Bytes, f: impl Fn(u8, u8) -> u8) -> Bytes {
    let mut o = [0u8; 128];
    for i in 0..128 {
        o[i] = f(a[i], c[i]);
    }
    o
}
/// Apply a per-halfword op across all 64 halfword lanes.
fn map_h(a: &Bytes, c: &Bytes, f: impl Fn(u16, u16) -> u16) -> Bytes {
    let mut o = [0u8; 128];
    for i in 0..64 {
        set_h(&mut o, i, f(get_h(a, i), get_h(c, i)));
    }
    o
}
/// Apply a per-word op across all 32 word lanes.
fn map_w(a: &Bytes, c: &Bytes, f: impl Fn(u32, u32) -> u32) -> Bytes {
    let mut o = [0u8; 128];
    for i in 0..32 {
        set_w(&mut o, i, f(get_w(a, i), get_w(c, i)));
    }
    o
}

/// Execute an HVX opcode. Returns `false` if `op` is not handled here.
fn lane_arithmetic(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    let vu = to_bytes(&ctx.vread(fld(d, b'u')));
    let vv = to_bytes(&ctx.vread(fld(d, b'v')));
    let rd = fld(d, b'd');

    let out = match op {
        // ---- non-saturating add ----
        Opcode::V6_vaddb => map_b(&vu, &vv, |a, b| a.wrapping_add(b)),
        Opcode::V6_vaddh => map_h(&vu, &vv, |a, b| a.wrapping_add(b)),
        Opcode::V6_vaddw => map_w(&vu, &vv, |a, b| a.wrapping_add(b)),
        // ---- non-saturating sub ----
        Opcode::V6_vsubb => map_b(&vu, &vv, |a, b| a.wrapping_sub(b)),
        Opcode::V6_vsubh => map_h(&vu, &vv, |a, b| a.wrapping_sub(b)),
        Opcode::V6_vsubw => map_w(&vu, &vv, |a, b| a.wrapping_sub(b)),
        // ---- signed saturating add/sub ----
        Opcode::V6_vaddbsat => map_b(&vu, &vv, |a, b| {
            (a as i8 as i16 + b as i8 as i16).clamp(-128, 127) as u8
        }),
        Opcode::V6_vaddhsat => map_h(&vu, &vv, |a, b| {
            (a as i16 as i32 + b as i16 as i32).clamp(-32768, 32767) as u16
        }),
        Opcode::V6_vaddwsat => map_w(&vu, &vv, |a, b| {
            (a as i32 as i64 + b as i32 as i64).clamp(i32::MIN as i64, i32::MAX as i64) as u32
        }),
        Opcode::V6_vsubbsat => map_b(&vu, &vv, |a, b| {
            (a as i8 as i16 - b as i8 as i16).clamp(-128, 127) as u8
        }),
        Opcode::V6_vsubhsat => map_h(&vu, &vv, |a, b| {
            (a as i16 as i32 - b as i16 as i32).clamp(-32768, 32767) as u16
        }),
        Opcode::V6_vsubwsat => map_w(&vu, &vv, |a, b| {
            (a as i32 as i64 - b as i32 as i64).clamp(i32::MIN as i64, i32::MAX as i64) as u32
        }),
        // ---- unsigned saturating add/sub ----
        Opcode::V6_vaddubsat => map_b(&vu, &vv, |a, b| (a as u16 + b as u16).min(255) as u8),
        Opcode::V6_vadduhsat => map_h(&vu, &vv, |a, b| (a as u32 + b as u32).min(65535) as u16),
        Opcode::V6_vadduwsat => map_w(&vu, &vv, |a, b| a.checked_add(b).unwrap_or(u32::MAX)),
        Opcode::V6_vsububsat => map_b(&vu, &vv, |a, b| a.saturating_sub(b)),
        Opcode::V6_vsubuhsat => map_h(&vu, &vv, |a, b| a.saturating_sub(b)),
        // ---- bitwise ----
        Opcode::V6_vand => map_w(&vu, &vv, |a, b| a & b),
        Opcode::V6_vor => map_w(&vu, &vv, |a, b| a | b),
        Opcode::V6_vxor => map_w(&vu, &vv, |a, b| a ^ b),

        _ => return false,
    };
    ctx.set_v(rd, from_bytes(&out));
    true
}
