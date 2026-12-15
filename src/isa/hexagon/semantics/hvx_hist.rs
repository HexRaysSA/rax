//! (hvx_hist) HVX histogram instructions: vhist / vhist(Qv) / vwhist128* /
//! vwhist256*. Each tallies byte/halfword values from an input vector into
//! histogram bins held across the whole vector register file V0..V31. Matched
//! element-for-element to the V68 HVX PRM pseudocode and verified live against
//! the qemu-hexagon memory+vector oracle
//! (`tests/suites/differential/hexagon/hvx_memory.rs`).
//!
//! ## Input vector
//! A histogram consumes the single temporary vector, regardless of the
//! producer's destination. V69 HVX §4.5.1 uses V31.tmp. Both a temporary
//! assignment and a temporary load supply data. The original register file
//! holds the bins, including the register named by the producer.
//!
//! ## Histogram model (PRM)
//! The register file is treated as 8 independent 128-bit "slices" (lanes), one
//! per 16-byte group of the 128-byte input. `VELEM(128) = 1024/128 = 8`.
//!
//! * vhist: for each of the 8 lanes, each of its 16 input bytes `value` selects
//!   `regno = value>>3` and `element = value&7`; `V[regno].uh[8*lane+element]`
//!   is incremented by 1 (wrapping at 16 bits). The Qv form gates each increment
//!   on the per-vector-byte predicate bit `Qv[16*lane+i]` (old Q, produced in an
//!   earlier packet — Hexagon does not forward Q within a packet).
//! * vwhist128: VELEM(16)=64 halfwords; the even byte is the bucket and the odd
//!   byte the weight. `vindex = (bucket>>3)&0x1F` selects the register;
//!   `elindex = ((i>>1)&~3) | ((bucket>>1)&3)` selects a 32-bit bin;
//!   `V[vindex].uw[elindex] += weight` (wrapping). Variants gate the add on the
//!   bucket LSB (`#u1`: `(bucket&1)==#u`) and/or the predicate bit `Qv[2*i]`.
//! * vwhist256: same bucket/weight split, `vindex = (bucket>>3)&0x1F`, but
//!   `elindex = (i&~7) | (bucket&7)` selects a 16-bit bin;
//!   `V[vindex].uh[elindex] += weight`. The `:sat` forms saturate the 16-bit bin
//!   unsigned (usat_16); the Qv forms gate on `Qv[2*i]`.

use super::super::opcode::{DecodedOp, Opcode};
use super::{SemCtx, fimm_u, fld};

/// Working register file as 32 * 128 bytes (little-endian within each word).
type File = [[u8; 128]; 32];

#[inline]
fn load_file(ctx: &SemCtx) -> File {
    let mut f = [[0u8; 128]; 32];
    for r in 0..32 {
        // The temporary supplies histogram input, never the existing bins.
        let v = &ctx.regs.v[r];
        for w in 0..32 {
            f[r][w * 4..w * 4 + 4].copy_from_slice(&v[w].to_le_bytes());
        }
    }
    f
}

#[inline]
fn store_file(ctx: &mut SemCtx, f: &File) {
    for r in 0..32 {
        let mut v = [0u32; 32];
        for w in 0..32 {
            v[w] = u32::from_le_bytes([
                f[r][w * 4],
                f[r][w * 4 + 1],
                f[r][w * 4 + 2],
                f[r][w * 4 + 3],
            ]);
        }
        ctx.set_v(r as u8, v);
    }
}

/// A bare histogram and a two-vector temporary have no unique input.
fn input_bytes(ctx: &SemCtx) -> Option<[u8; 128]> {
    let mut inputs = ctx.vtmp.iter().flatten();
    let v = inputs.next()?;
    if inputs.next().is_some() {
        return None;
    }
    let mut bytes = [0; 128];
    for (chunk, word) in bytes.chunks_exact_mut(4).zip(v) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    Some(bytes)
}

/// Read vector-byte predicate bit `i` (0..128) from a Q register value.
#[inline]
fn qbit(q: &[u32; 4], i: usize) -> bool {
    (q[i >> 5] >> (i & 31)) & 1 != 0
}

#[inline]
fn get_uh(f: &File, reg: usize, i: usize) -> u32 {
    u16::from_le_bytes([f[reg][i * 2], f[reg][i * 2 + 1]]) as u32
}
#[inline]
fn set_uh(f: &mut File, reg: usize, i: usize, val: u32) {
    f[reg][i * 2..i * 2 + 2].copy_from_slice(&(val as u16).to_le_bytes());
}
#[inline]
fn get_uw(f: &File, reg: usize, i: usize) -> u32 {
    u32::from_le_bytes([
        f[reg][i * 4],
        f[reg][i * 4 + 1],
        f[reg][i * 4 + 2],
        f[reg][i * 4 + 3],
    ])
}
#[inline]
fn set_uw(f: &mut File, reg: usize, i: usize, val: u32) {
    f[reg][i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
}

/// Execute a hvx_hist opcode. Returns `false` if `op` is not handled here.
pub fn exec(op: Opcode, d: &DecodedOp, ctx: &mut SemCtx) -> bool {
    let is_hist = matches!(
        op,
        Opcode::V6_vhist
            | Opcode::V6_vhistq
            | Opcode::V6_vwhist128
            | Opcode::V6_vwhist128m
            | Opcode::V6_vwhist128q
            | Opcode::V6_vwhist128qm
            | Opcode::V6_vwhist256
            | Opcode::V6_vwhist256_sat
            | Opcode::V6_vwhist256q
            | Opcode::V6_vwhist256q_sat
    );
    if !is_hist {
        return false;
    }
    let Some(inp) = input_bytes(ctx) else {
        return false;
    };
    match op {
        // ---- vhist / vhist(Qv): 8 lanes x 16 bytes -> uh bins, +1 ----
        Opcode::V6_vhist | Opcode::V6_vhistq => {
            let qv = if op == Opcode::V6_vhistq {
                Some(ctx.qread(fld(d, b'v')))
            } else {
                None
            };
            let mut f = load_file(ctx);
            for lane in 0..8 {
                for i in 0..16 {
                    if let Some(ref q) = qv {
                        if !qbit(q, 16 * lane + i) {
                            continue;
                        }
                    }
                    let value = inp[16 * lane + i] as usize;
                    let regno = value >> 3;
                    let element = value & 7;
                    let idx = 8 * lane + element;
                    let cur = get_uh(&f, regno, idx);
                    set_uh(&mut f, regno, idx, cur.wrapping_add(1) & 0xffff);
                }
            }
            store_file(ctx, &f);
        }

        // ---- vwhist128 family: 64 halfwords -> uw bins, += weight ----
        // bucket = even byte, weight = odd byte; bits 2:1 of bucket pick the bin.
        Opcode::V6_vwhist128
        | Opcode::V6_vwhist128m
        | Opcode::V6_vwhist128q
        | Opcode::V6_vwhist128qm => {
            let qv = matches!(op, Opcode::V6_vwhist128q | Opcode::V6_vwhist128qm)
                .then(|| ctx.qread(fld(d, b'v')));
            let imm = matches!(op, Opcode::V6_vwhist128m | Opcode::V6_vwhist128qm)
                .then(|| (fimm_u(d, b'i', ctx.immext) & 1) as u8);
            let mut f = load_file(ctx);
            for i in 0..64 {
                let bucket = inp[2 * i] as usize;
                let weight = inp[2 * i + 1] as u32;
                let vindex = (bucket >> 3) & 0x1f;
                let elindex = ((i >> 1) & !3) | ((bucket >> 1) & 3);
                let mut cond = true;
                if let Some(u) = imm {
                    cond &= (bucket & 1) as u8 == u;
                }
                if let Some(ref q) = qv {
                    cond &= qbit(q, 2 * i);
                }
                if cond {
                    let cur = get_uw(&f, vindex, elindex);
                    set_uw(&mut f, vindex, elindex, cur.wrapping_add(weight));
                }
            }
            store_file(ctx, &f);
        }

        // ---- vwhist256 family: 64 halfwords -> uh bins, += weight (opt sat) ----
        // bucket = even byte, weight = odd byte; low 3 bits of bucket pick the bin.
        Opcode::V6_vwhist256
        | Opcode::V6_vwhist256_sat
        | Opcode::V6_vwhist256q
        | Opcode::V6_vwhist256q_sat => {
            let qv = matches!(op, Opcode::V6_vwhist256q | Opcode::V6_vwhist256q_sat)
                .then(|| ctx.qread(fld(d, b'v')));
            let sat = matches!(op, Opcode::V6_vwhist256_sat | Opcode::V6_vwhist256q_sat);
            let mut f = load_file(ctx);
            for i in 0..64 {
                let bucket = inp[2 * i] as usize;
                let weight = inp[2 * i + 1] as u32;
                let vindex = (bucket >> 3) & 0x1f;
                let elindex = (i & !7) | (bucket & 7);
                let cond = match qv {
                    Some(ref q) => qbit(q, 2 * i),
                    None => true,
                };
                if cond {
                    let sum = get_uh(&f, vindex, elindex).wrapping_add(weight);
                    let val = if sat { sum.min(0xffff) } else { sum & 0xffff };
                    set_uh(&mut f, vindex, elindex, val);
                }
            }
            store_file(ctx, &f);
        }

        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::hexagon::opcode::decode_word;
    use crate::vm::vcpu::HexagonRegisters;

    fn run_vhist(inputs: &[usize]) -> bool {
        let decoded = decode_word(0x1e00_2080).expect("decodes to V6_vhist");
        assert_eq!(decoded.opcode, Opcode::V6_vhist);
        let regs = HexagonRegisters::default();
        let mut new_r = [None; 32];
        let mut new_p = [None; 4];
        let mut vtmp = [None; 32];
        for &index in inputs {
            vtmp[index] = Some([0; 32]);
        }
        let vnone = [None; 32];
        let qnone = [None; 4];
        let mut ctx = SemCtx {
            isa: crate::config::HexagonIsa::V68,
            regs: &regs,
            new_r: &mut new_r,
            new_p: &mut new_p,
            immext: None,
            usr_or: 0,
            vnew: &vnone,
            vtmp: &vtmp,
            qnew: &qnone,
            v_writes: Vec::new(),
            q_writes: Vec::new(),
            invalid_hvx_access: std::cell::Cell::new(false),
        };
        exec(decoded.opcode, &decoded, &mut ctx)
    }

    #[test]
    fn vhist_requires_one_temporary_vector_named_by_any_register() {
        assert!(!run_vhist(&[]));
        assert!(!run_vhist(&[0, 1]));
        for reg in 0..32 {
            assert!(run_vhist(&[reg]));
        }
    }
}
