//! Cryptographic instructions.

use crate::ir::ops::{OpKind, SmirOp, X86Sha32Op};
use crate::ir::types::{OpWidth, SrcOperand, VReg, VecWidth, X86AesOp};

use super::super::encoding::{ADD, EOR};
use super::super::graph::{Byte, Graph, Id, Inline, NoInline, Piece, ZERO_PIECE};
use super::{Builder, lane_bits};

const AESE: u32 = 0x4e28_4800;
const AESD: u32 = 0x4e28_5800;
const AESMC: u32 = 0x4e28_6800;
const AESIMC: u32 = 0x4e28_7800;
/// `PMULL Vd.1Q, Vn.1D, Vm.1D`.
const PMULL_1Q: u32 = 0x0ee0_e000;
const SHA1C: u32 = 0x5e00_0000;
const SHA1P: u32 = 0x5e00_1000;
const SHA1M: u32 = 0x5e00_2000;
const SHA1H: u32 = 0x5e28_0800;
const SHA1SU1: u32 = 0x5e28_1800;
const SHA256H: u32 = 0x5e00_4000;
const SHA256H2: u32 = 0x5e00_5000;
const SHA256SU0: u32 = 0x5e28_2800;
const SHA256SU1: u32 = 0x5e00_6000;
const SHA512H: u32 = 0xce60_8000;
const SHA512H2: u32 = 0xce60_8400;
const SHA512SU0: u32 = 0xcec0_8000;
const SHA512SU1: u32 = 0xce60_8800;

/// The SHA-1 round constants in the order of the immediate operand.
const SHA1_CONSTANTS: [u32; 4] = [0x5a82_7999, 0x6ed9_eba1, 0x8f1b_bcdc, 0xca62_c1d6];

/// Lane `lane` of `size` bytes.
pub(super) fn lane_of(piece: &Piece, lane: usize, size: usize) -> &[Byte] {
    &piece[lane * size..(lane + 1) * size]
}

/// A piece that consists of the listed lanes.
pub(super) fn collect_lanes<const N: usize>(lanes: [(&Piece, usize); N]) -> Piece {
    let size = 16 / N;
    let mut result = ZERO_PIECE;
    for (target, (piece, lane)) in result.chunks_exact_mut(size).zip(lanes) {
        target.copy_from_slice(lane_of(piece, lane, size));
    }
    result
}

/// The four words in reverse order. The SHA instructions of x86 have the first
/// word in the highest lane, those of the host in the lowest one.
fn reversed_words(piece: &Piece) -> Piece {
    collect_lanes([(piece, 3), (piece, 2), (piece, 1), (piece, 0)])
}

impl Builder {
    pub(super) fn crypto_op(&mut self, op: &SmirOp) -> Inline<bool> {
        match &op.kind {
            OpKind::X86Aes {
                dst,
                src1,
                src2,
                width,
                op,
                imm,
            } => self.aes(*dst, (*src1, *src2), *width, *op, *imm)?,
            OpKind::ClMul {
                dst,
                dst_hi,
                src1,
                src2,
                elem_bits: 64,
                lanes: 1,
                acc: false,
            } => {
                if !self.features.pmull {
                    return Err(NoInline);
                }
                let left = self.multiplicand(src1)?;
                let right = self.multiplicand(src2)?;
                let product = self.graph().v3(PMULL_1Q, left, right);
                let product = self.graph().piece(product);
                self.write_scalar(*dst, &lane_bits(&product, 0, 8), OpWidth::W64)?;
                if let Some(dst_hi) = dst_hi {
                    self.write_scalar(*dst_hi, &lane_bits(&product, 8, 8), OpWidth::W64)?;
                }
            }
            OpKind::X86Sha32 {
                dst,
                src1,
                src2,
                wk,
                op,
                imm,
            } => {
                if !self.features.sha2 {
                    return Err(NoInline);
                }
                let first = self.read_vector(*src1)?[0];
                let second = self.read_vector(*src2)?[0];
                let result = match op {
                    X86Sha32Op::Sha256Rounds2 => {
                        let wk = self.read_vector((*wk).ok_or(NoInline)?)?[0];
                        self.graph().sha256_rounds(&first, &second, &wk)?
                    }
                    X86Sha32Op::Sha256Msg1 | X86Sha32Op::Sha256Msg2 => {
                        self.graph().sha256_schedule(*op, &first, &second)?
                    }
                    _ => self.graph().sha1(*op, &first, &second, *imm)?,
                };
                self.write_piece(*dst, &result)?;
            }
            OpKind::X86Sha512Msg1 { dst, src } => {
                let old = self.sha512_operand(*dst)?;
                let source = self.sha512_operand(*src)?;
                let low = self.graph().tied(SHA512SU0, old[0], &[old[1]]);
                let high = self.graph().tied(SHA512SU0, old[1], &[source[0]]);
                self.write_ids(*dst, &[low, high], 32, false)?;
            }
            OpKind::X86Sha512Msg2 { dst, src } => {
                let old = self.sha512_operand(*dst)?;
                let source = self.sha512_operand(*src)?;
                let zero = self.graph().zero();
                let low = self.graph().tied(SHA512SU1, old[0], &[source[1], zero]);
                let high = self.graph().tied(SHA512SU1, old[1], &[low, zero]);
                self.write_ids(*dst, &[low, high], 32, false)?;
            }
            OpKind::X86Sha512Rounds2 { dst, state, wk } => {
                if !self.features.sha512 {
                    return Err(NoInline);
                }
                let cdgh = self.read_vector(*dst)?;
                let abef = self.read_vector(*state)?;
                let constants = self.read_vector(*wk)?[0];
                let result = self.graph().sha512_rounds(
                    [cdgh[0], cdgh[1]],
                    [abef[0], abef[1]],
                    &constants,
                )?;
                let mut value = [ZERO_PIECE; 4];
                value[..2].copy_from_slice(&result);
                self.write_vector(*dst, &value, false)?;
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub(super) fn write_piece(&mut self, dst: VReg, value: &Piece) -> Inline<()> {
        self.write_vector(dst, &[*value, ZERO_PIECE, ZERO_PIECE, ZERO_PIECE], false)
    }

    fn sha512_operand(&mut self, reg: VReg) -> Inline<Vec<Id>> {
        if !self.features.sha512 {
            return Err(NoInline);
        }
        self.vector_ids(reg, 32)
    }

    /// A V register with a 64-bit operand in its low half.
    fn multiplicand(&mut self, operand: &SrcOperand) -> Inline<Id> {
        let bits = self.read_operand(operand)?;
        let bytes = self.lane_bytes(&bits, 8)?;
        let mut piece = [Byte::Any; 16];
        piece[..8].copy_from_slice(&bytes);
        self.graph().register(&piece)
    }

    fn aes(
        &mut self,
        dst: VReg,
        (state, key): (VReg, Option<VReg>),
        width: VecWidth,
        op: X86AesOp,
        imm: u8,
    ) -> Inline<()> {
        if !self.features.aes {
            return Err(NoInline);
        }
        let bytes = width.bytes();
        let state = self.vector_ids(state, bytes)?;
        let keys = match key {
            Some(key) => self.vector_ids(key, bytes)?,
            None => Vec::new(),
        };
        let mut result = Vec::with_capacity(state.len());
        for (piece, state) in state.into_iter().enumerate() {
            let graph = self.graph();
            let value = match op {
                X86AesOp::InvMixColumns => graph.v2(AESIMC, state),
                X86AesOp::KeygenAssist => graph.aes_key_words(state, imm)?,
                _ => {
                    // The host adds the round key first. Adding zero there
                    // leaves the substitution and the row shift.
                    let zero = graph.zero();
                    let value = match op {
                        X86AesOp::Enc => {
                            let value = graph.tied(AESE, state, &[zero]);
                            graph.v2(AESMC, value)
                        }
                        X86AesOp::EncLast => graph.tied(AESE, state, &[zero]),
                        X86AesOp::Dec => {
                            let value = graph.tied(AESD, state, &[zero]);
                            graph.v2(AESIMC, value)
                        }
                        _ => graph.tied(AESD, state, &[zero]),
                    };
                    let key = *keys.get(piece).ok_or(NoInline)?;
                    graph.eor(value, key)
                }
            };
            result.push(value);
        }
        self.write_ids(dst, &result, bytes, false)
    }
}

impl Graph {
    /// AESKEYGENASSIST.
    fn aes_key_words(&mut self, source: Id, constant: u8) -> Inline<Id> {
        let zero = self.zero();
        let substituted = self.tied(AESE, source, &[zero]);
        let substituted = self.piece(substituted);
        // AESE also shifts row `r` left by `r` columns.
        let byte = |word: usize, row: usize| substituted[row + 4 * ((word + 4 - row) % 4)];
        let mut words = ZERO_PIECE;
        for (target, word) in [(0, 1), (2, 3)] {
            for row in 0..4 {
                words[4 * target + row] = byte(word, row);
                words[4 * (target + 1) + row] = byte(word, (row + 1) % 4);
            }
        }
        let words = self.register(&words)?;
        let mut constants = [0; 16];
        constants[4] = constant;
        constants[12] = constant;
        let constants = self.constant(constants);
        Ok(self.eor(words, constants))
    }

    fn sha1(&mut self, op: X86Sha32Op, first: &Piece, second: &Piece, imm: u8) -> Inline<Piece> {
        match op {
            X86Sha32Op::Sha1Rounds4 => {
                let round = usize::from(imm & 3);
                let state = self.register(&reversed_words(first))?;
                // The first word already contains E.
                let words = self.register(&reversed_words(second))?;
                let constant = self.splat(4, u64::from(SHA1_CONSTANTS[round]));
                let words = self.v3s(ADD, 4, words, constant);
                let zero = self.zero();
                let word = [SHA1C, SHA1P, SHA1M, SHA1P][round];
                let state = self.tied(word, state, &[zero, words]);
                let state = self.piece(state);
                Ok(reversed_words(&state))
            }
            X86Sha32Op::Sha1Nexte => {
                let mut last = [Byte::Any; 16];
                last[..4].copy_from_slice(lane_of(first, 3, 4));
                let last = self.register(&last)?;
                // Rotate left by 30 bits.
                let next = self.v2(SHA1H, last);
                let next = self.piece(next);
                let mut addend = ZERO_PIECE;
                addend[12..].copy_from_slice(lane_of(&next, 0, 4));
                let addend = self.register(&addend)?;
                let second = self.register(second)?;
                let sum = self.v3s(ADD, 4, second, addend);
                Ok(self.piece(sum))
            }
            X86Sha32Op::Sha1Msg1 => {
                let older = collect_lanes([(second, 1), (first, 0)]);
                let older = self.register(&older)?;
                let first = self.register(first)?;
                let words = self.v3(EOR, first, older);
                Ok(self.piece(words))
            }
            X86Sha32Op::Sha1Msg2 => {
                let first = self.register(&reversed_words(first))?;
                let second = self.register(&reversed_words(second))?;
                let words = self.tied(SHA1SU1, first, &[second]);
                let words = self.piece(words);
                Ok(reversed_words(&words))
            }
            _ => Err(NoInline),
        }
    }

    fn sha256_schedule(&mut self, op: X86Sha32Op, first: &Piece, second: &Piece) -> Inline<Piece> {
        let words = self.register(first)?;
        let words = if op == X86Sha32Op::Sha256Msg1 {
            let second = self.register(second)?;
            self.tied(SHA256SU0, words, &[second])
        } else {
            // SHA256SU1 also adds words 1 to 3 of its second operand and word 0
            // of its third operand.
            let zero = self.zero();
            let mut last = ZERO_PIECE;
            last[4..8].fill(Byte::Any);
            last[8..].copy_from_slice(&second[8..]);
            let last = self.register(&last)?;
            self.tied(SHA256SU1, words, &[zero, last])
        };
        Ok(self.piece(words))
    }

    /// Two rounds. The host instructions compute four rounds, of which the last
    /// two do not affect the values that the first two leave in lanes 2 and 3.
    fn sha256_rounds(&mut self, cdgh: &Piece, abef: &Piece, wk: &Piece) -> Inline<Piece> {
        let abcd = collect_lanes([(abef, 3), (abef, 2), (cdgh, 3), (cdgh, 2)]);
        let efgh = collect_lanes([(abef, 1), (abef, 0), (cdgh, 1), (cdgh, 0)]);
        let abcd = self.register(&abcd)?;
        let efgh = self.register(&efgh)?;
        let wk = self.register(wk)?;
        let new_abcd = self.tied(SHA256H, abcd, &[efgh, wk]);
        let new_efgh = self.tied(SHA256H2, efgh, &[abcd, wk]);
        let new_abcd = self.piece(new_abcd);
        let new_efgh = self.piece(new_efgh);
        Ok(collect_lanes([
            (&new_efgh, 3),
            (&new_efgh, 2),
            (&new_abcd, 3),
            (&new_abcd, 2),
        ]))
    }

    /// Two rounds. The operands and the result have the lanes H, G, D, C and F,
    /// E, B, A.
    fn sha512_rounds(
        &mut self,
        [hg, dc]: [Piece; 2],
        [fe, ba]: [Piece; 2],
        wk: &Piece,
    ) -> Inline<[Piece; 2]> {
        let hg = self.register(&hg)?;
        let wk = self.register(wk)?;
        let sums = self.v3s(ADD, 8, hg, wk);
        let sums = self.piece(sums);
        let sums = self.register(&collect_lanes([(&sums, 1), (&sums, 0)]))?;
        let hg = self.piece(hg);
        let fg = self.register(&collect_lanes([(&fe, 0), (&hg, 1)]))?;
        let de = self.register(&collect_lanes([(&dc, 0), (&fe, 1)]))?;
        let first = self.tied(SHA512H, sums, &[fg, de]);

        let cd = self.register(&collect_lanes([(&dc, 1), (&dc, 0)]))?;
        let ab = self.register(&collect_lanes([(&ba, 1), (&ba, 0)]))?;
        let new_ab = self.tied(SHA512H2, first, &[cd, ab]);
        let new_ef = self.v3s(ADD, 8, cd, first);
        let new_ab = self.piece(new_ab);
        let new_ef = self.piece(new_ef);
        Ok([
            collect_lanes([(&new_ef, 1), (&new_ef, 0)]),
            collect_lanes([(&new_ab, 1), (&new_ab, 0)]),
        ])
    }
}
