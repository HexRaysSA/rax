//! V69 HVX §6.1. The input is independent of the original histogram bins.
use crate::smir::interpret::SmirInterpreter;
use crate::smir::ir::context::{SmirContext, VecValue};
use crate::smir::ir::types::{ArchReg, HexagonReg, VReg};

impl SmirInterpreter {
    pub(super) fn hvx_histogram(
        ctx: &mut SmirContext,
        inp: &[u8; 128],
        mask_q: Option<VReg>,
        imm_match: Option<u8>,
        sat: bool,
        kind: u8,
    ) {
        // Read the WHOLE V file into a 32 x 128-byte bin matrix.
        let mut file = [[0u8; 128]; 32];
        for r in 0..32u8 {
            let v = Self::read_vec(ctx, VReg::Arch(ArchReg::Hexagon(HexagonReg::V(r))));
            for w in 0..16usize {
                file[r as usize][w * 8..w * 8 + 8].copy_from_slice(&v[w].to_le_bytes());
            }
        }

        // q-mask (vector-byte predicate bits) for the q-forms.
        let qv = mask_q.map(|reg| Self::read_vec(ctx, reg));
        // Q layout in a VecValue: bit i lives in lane (i>>6), bit (i&63).
        let qbit = |q: &VecValue, i: usize| -> bool { (q[i >> 6] >> (i & 63)) & 1 != 0 };
        let get_uh = |f: &[[u8; 128]; 32], reg: usize, i: usize| -> u32 {
            u16::from_le_bytes([f[reg][i * 2], f[reg][i * 2 + 1]]) as u32
        };
        let set_uh = |f: &mut [[u8; 128]; 32], reg: usize, i: usize, val: u32| {
            f[reg][i * 2..i * 2 + 2].copy_from_slice(&(val as u16).to_le_bytes());
        };
        let get_uw = |f: &[[u8; 128]; 32], reg: usize, i: usize| -> u32 {
            u32::from_le_bytes([
                f[reg][i * 4],
                f[reg][i * 4 + 1],
                f[reg][i * 4 + 2],
                f[reg][i * 4 + 3],
            ])
        };
        let set_uw = |f: &mut [[u8; 128]; 32], reg: usize, i: usize, val: u32| {
            f[reg][i * 4..i * 4 + 4].copy_from_slice(&val.to_le_bytes());
        };

        // Run the bin-update loop for this family.
        match kind {
            // vhist / vhistq: 8 lanes x 16 bytes -> uh bins, += 1.
            0 => {
                for lane in 0..8usize {
                    for i in 0..16usize {
                        if let Some(ref q) = qv {
                            if !qbit(q, 16 * lane + i) {
                                continue;
                            }
                        }
                        let value = inp[16 * lane + i] as usize;
                        let regno = value >> 3;
                        let element = value & 7;
                        let idx = 8 * lane + element;
                        let cur = get_uh(&file, regno, idx);
                        set_uh(&mut file, regno, idx, cur.wrapping_add(1) & 0xffff);
                    }
                }
            }
            // vwhist128 family: 64 halfwords -> uw bins, += weight.
            1 => {
                for i in 0..64usize {
                    let bucket = inp[2 * i] as usize;
                    let weight = inp[2 * i + 1] as u32;
                    let vindex = (bucket >> 3) & 0x1f;
                    let elindex = ((i >> 1) & !3) | ((bucket >> 1) & 3);
                    let mut cond = true;
                    if let Some(u) = imm_match {
                        cond &= (bucket & 1) as u8 == u;
                    }
                    if let Some(ref q) = qv {
                        cond &= qbit(q, 2 * i);
                    }
                    if cond {
                        let cur = get_uw(&file, vindex, elindex);
                        set_uw(&mut file, vindex, elindex, cur.wrapping_add(weight));
                    }
                }
            }
            // vwhist256 family: 64 halfwords -> uh bins, += weight (opt sat).
            _ => {
                for i in 0..64usize {
                    let bucket = inp[2 * i] as usize;
                    let weight = inp[2 * i + 1] as u32;
                    let vindex = (bucket >> 3) & 0x1f;
                    let elindex = (i & !7) | (bucket & 7);
                    let cond = match qv {
                        Some(ref q) => qbit(q, 2 * i),
                        None => true,
                    };
                    if cond {
                        let sum = get_uh(&file, vindex, elindex).wrapping_add(weight);
                        let val = if sat { sum.min(0xffff) } else { sum & 0xffff };
                        set_uh(&mut file, vindex, elindex, val);
                    }
                }
            }
        }

        // Write the WHOLE V file back.
        for r in 0..32u8 {
            let mut v = [0u64; 16];
            for w in 0..16usize {
                v[w] = u64::from_le_bytes([
                    file[r as usize][w * 8],
                    file[r as usize][w * 8 + 1],
                    file[r as usize][w * 8 + 2],
                    file[r as usize][w * 8 + 3],
                    file[r as usize][w * 8 + 4],
                    file[r as usize][w * 8 + 5],
                    file[r as usize][w * 8 + 6],
                    file[r as usize][w * 8 + 7],
                ]);
            }
            Self::write_vec(ctx, VReg::Arch(ArchReg::Hexagon(HexagonReg::V(r))), v);
        }
    }
}
