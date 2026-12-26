//! Dataflow graph of one vector instruction.
//!
//! The lifter splits most vector instructions into operations on single lanes.
//! Lowering them one by one would need a scalar round trip for each lane, so the
//! builder tracks where every byte of a vector and every bit of a scalar comes
//! from. Copies, shuffles, inserts, extracts and lane selection only change this
//! symbolic state. Operations that compute something add a [`Node`] whose
//! operands are complete host registers.
//!
//! Nodes are unique: two requests for the same computation return the same node.
//! A node that no result needs costs nothing, because the emitter starts from
//! the results.

use std::collections::HashMap;

use super::encoding::{
    ADD, AND, BIC, CMEQ, CMGE, CMGT, CMHI, CMHS, CMLT_ZERO, EOR, ORR, SHL, SSHR, USHR, lane_size,
};

/// Index of a [`Node`].
pub(super) type Id = u32;

/// The operation has no inline sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct NoInline;

pub(super) type Inline<T> = Result<T, NoInline>;

/// One byte of a vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Byte {
    /// The value has no influence on the result.
    Any,
    Const(u8),
    /// Byte of the register that a node defines.
    Of(Id, u8),
}

/// One bit of a scalar.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Bit {
    Const(bool),
    /// Bit of the register that a node defines.
    Of(Id, u8),
}

/// 128 bits of a vector.
pub(super) type Piece = [Byte; 16];
/// A 512-bit vector.
pub(super) type Vector = [Piece; 4];
/// A 64-bit scalar.
pub(super) type Bits = [Bit; 64];

pub(super) const ZERO_PIECE: Piece = [Byte::Const(0); 16];
pub(super) const ANY_PIECE: Piece = [Byte::Any; 16];
pub(super) const ZERO_BITS: Bits = [Bit::Const(false); 64];

/// Register file of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum File {
    V,
    X,
}

/// Floating-point environment of an instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct FpEnv {
    /// `FPCR.RMode` instead of the rounding mode of MXCSR.
    pub(super) rounding: Option<u8>,
    /// Do not record exceptions.
    pub(super) quiet: bool,
    /// Use denormal numbers whatever the DAZ and FTZ bits of MXCSR are.
    pub(super) denormals: bool,
}

/// What a node computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Op {
    /// The initial value of V0..V15.
    Xmm(u8),
    /// The initial value of an X register that holds guest state.
    Gpr(u8),
    /// Field of the extension state in a V register.
    ExtVector {
        offset: u16,
        bytes: u8,
    },
    /// Field of the extension state in an X register.
    ExtWord {
        offset: u16,
        bytes: u8,
    },
    /// 64-bit field of `Aarch64GuestRegs`.
    StateWord {
        offset: u16,
    },
    /// `bytes` bytes, 4 or 16, of the estimate table. The operand is the number of
    /// such entries between the 32-bit word `first` and this one.
    EstimateEntry {
        first: u16,
        bytes: u8,
    },
    /// NZCV at the start of the instruction.
    Nzcv,
    /// FPSR at the start of the instruction.
    Fpsr,
    /// Bits of RFLAGS that native code does not track. Never needs a register.
    OtherFlags,
    Const([u8; 16]),
    Imm(u64),
    /// Instruction word with the operands in Rn, Rm and Ra. If it is tied, the
    /// first operand is in Rd and the others are in Rn and Rm.
    Insn {
        word: u32,
        tied: bool,
    },
    /// The same for an instruction that depends on FPCR and changes FPSR.
    FpInsn {
        word: u32,
        tied: bool,
        env: FpEnv,
    },
    /// For each bit of the first operand, the second operand if the bit is set
    /// and the third one otherwise.
    Select,
    /// Table lookup. The last operand is the index vector.
    Table,
    /// 128 bits of a guest memory operand.
    Load {
        index: u8,
        piece: u8,
    },
    /// Entry of [`Graph::muxes`]. Never needs a register.
    Mux(u16),
}

/// The value of one host register.
#[derive(Clone, Debug)]
pub(super) struct Node {
    pub(super) op: Op,
    pub(super) args: Vec<Id>,
    pub(super) file: File,
    /// The bytes from this one on are zero.
    pub(super) bytes: u8,
    /// Lanes of this many bytes are all zeros or all ones. 0 means unknown.
    pub(super) mask_lane: u8,
    /// Set for a scalar instruction that keeps the lanes above its result.
    pub(super) merge: Option<Merge>,
}

/// Origin of the lanes that a scalar floating-point instruction does not
/// compute while `FPCR.NEP` is set.
#[derive(Clone, Copy, Debug)]
pub(super) struct Merge {
    /// The instruction computes the bytes in front of this one.
    pub(super) computed: u8,
    /// Node with the other bytes. The node itself stands for the previous
    /// contents of its register, which nothing may use.
    pub(super) rest: Id,
    /// Another node computes the same lane in a register with the right rest.
    pub(super) is_replaced: bool,
}

/// `on` if `condition` is set, otherwise `off`.
#[derive(Clone, Debug)]
pub(super) struct Mux {
    pub(super) condition: Bit,
    pub(super) on: Bits,
    pub(super) off: Bits,
}

#[derive(Default)]
pub(super) struct Graph {
    pub(super) nodes: Vec<Node>,
    pub(super) muxes: Vec<Mux>,
    unique: HashMap<(Op, Vec<Id>), Id>,
    pub(super) pieces: HashMap<Piece, Id>,
    pub(super) scalars: HashMap<Bits, Id>,
    /// The code runs with `FPCR.NEP` set, so scalar floating-point instructions
    /// keep the other lanes of one of their registers.
    pub(super) merges_lanes: bool,
    /// Initial value of the guest register that receives the next selected
    /// piece. A sequence that modifies this register is the shortest one.
    pub(super) destination: Option<Id>,
}

/// `UBFM Xd, Xn, #0, #0`, `SBFM` and `ORR Xd, Xn, Xm`.
const UBFM: u32 = 0xd340_0000;
const SBFM: u32 = 0x9340_0000;
pub(super) const X_AND: u32 = 0x8a00_0000;
pub(super) const X_BIC: u32 = 0x8a20_0000;
pub(super) const X_ORR: u32 = 0xaa00_0000;
pub(super) const X_ORN: u32 = 0xaa20_0000;
pub(super) const X_EOR: u32 = 0xca00_0000;
pub(super) const X_ADD: u32 = 0x8b00_0000;
pub(super) const X_SUB: u32 = 0xcb00_0000;
/// `CLZ Xd, Xn`.
const CLZ: u32 = 0xdac0_1000;

impl Graph {
    pub(super) fn node(&self, id: Id) -> &Node {
        &self.nodes[id as usize]
    }

    pub(super) fn is_vector(&self, id: Id) -> bool {
        self.node(id).file == File::V
    }

    pub(super) fn add(&mut self, op: Op, args: &[Id], file: File, bytes: u8) -> Id {
        let key = (op, args.to_vec());
        if let Some(id) = self.unique.get(&key) {
            return *id;
        }
        let id = self.nodes.len() as Id;
        self.nodes.push(Node {
            op,
            args: key.1.clone(),
            file,
            bytes,
            mask_lane: mask_lane(op),
            merge: None,
        });
        self.unique.insert(key, id);
        id
    }

    /// The 32-bit word `first + index` of the estimate table. The caller limits
    /// `index` to the entries of its function.
    pub(super) fn linear_estimate(&mut self, first: usize, index: Id) -> Id {
        let (first, bytes) = (first as u16, 4);
        self.add(Op::EstimateEntry { first, bytes }, &[index], File::X, bytes)
    }

    /// The four 32-bit words of the estimate table from `first + 4 * index` on.
    /// The caller limits `index` to the entries of its function.
    pub(super) fn quadratic_estimate(&mut self, first: usize, index: Id) -> Id {
        let (first, bytes) = (first as u16, 16);
        self.add(Op::EstimateEntry { first, bytes }, &[index], File::V, bytes)
    }

    /// Record that the bytes of `id` from `bytes` on are zero.
    pub(super) fn set_bytes(&mut self, id: Id, bytes: u8) {
        self.nodes[id as usize].bytes = bytes;
    }

    /// Record that the computed lanes of `lane` bytes of `id` are all zeros or
    /// all ones.
    pub(super) fn set_mask_lane(&mut self, id: Id, lane: u8) {
        let rest = self.node(id).merge.map(|merge| merge.rest);
        let rest_lane = rest.map_or(lane, |rest| self.node(rest).mask_lane);
        self.nodes[id as usize].mask_lane = if rest_lane >= lane { lane } else { 0 };
    }

    /// Record which lanes of `id` a scalar floating-point instruction keeps.
    /// `computed` is the size of its result in bytes.
    fn set_merge(&mut self, id: Id, word: u32, tied: bool, computed: u8) {
        if !self.merges_lanes {
            return;
        }
        let args = &self.node(id).args;
        let rest = match kept_lanes(word) {
            KeptLanes::None => return,
            KeptLanes::Operand(index) => args[index],
            KeptLanes::Destination if tied => args[0],
            KeptLanes::Destination => id,
        };
        let node = &mut self.nodes[id as usize];
        node.bytes = 16;
        node.merge.get_or_insert(Merge {
            computed,
            rest,
            is_replaced: false,
        });
    }

    // ---------------------------------------------------------------------
    // Vector instructions
    // ---------------------------------------------------------------------

    /// Instruction with any number of vector operands.
    pub(super) fn vector(&mut self, word: u32, args: &[Id]) -> Id {
        self.add(Op::Insn { word, tied: false }, args, File::V, 16)
    }

    pub(super) fn v3(&mut self, word: u32, n: Id, m: Id) -> Id {
        self.vector(word, &[n, m])
    }

    pub(super) fn v3s(&mut self, base: u32, lane: u32, n: Id, m: Id) -> Id {
        self.v3(base | (lane_size(lane) << 22), n, m)
    }

    pub(super) fn v2(&mut self, word: u32, n: Id) -> Id {
        self.vector(word, &[n])
    }

    pub(super) fn v2s(&mut self, base: u32, lane: u32, n: Id) -> Id {
        self.v2(base | (lane_size(lane) << 22), n)
    }

    /// Instruction that also reads its destination, `d`.
    pub(super) fn tied(&mut self, word: u32, d: Id, others: &[Id]) -> Id {
        let args: Vec<Id> = std::iter::once(d).chain(others.iter().copied()).collect();
        self.add(Op::Insn { word, tied: true }, &args, File::V, 16)
    }

    pub(super) fn tied_s(&mut self, base: u32, lane: u32, d: Id, others: &[Id]) -> Id {
        self.tied(base | (lane_size(lane) << 22), d, others)
    }

    /// Floating-point instruction whose exceptions belong to the guest.
    pub(super) fn fp(&mut self, word: u32, env: FpEnv, args: &[Id], bytes: u8) -> Id {
        let op = Op::FpInsn {
            word,
            tied: false,
            env,
        };
        let id = self.add(op, args, File::V, bytes);
        self.set_merge(id, word, false, bytes);
        id
    }

    /// The same for an instruction that also reads its destination, `d`.
    pub(super) fn fp_tied(&mut self, word: u32, env: FpEnv, d: Id, others: &[Id], bytes: u8) -> Id {
        let args: Vec<Id> = std::iter::once(d).chain(others.iter().copied()).collect();
        let op = Op::FpInsn {
            word,
            tied: true,
            env,
        };
        let id = self.add(op, &args, File::V, bytes);
        self.set_merge(id, word, true, bytes);
        id
    }

    /// Repeat the scalar instruction with one operand that computes the node
    /// `id`, but in a register with the other lanes of `rest`. Returns `None` for
    /// any other node.
    pub(super) fn merged(&mut self, id: Id, rest: Id) -> Option<Id> {
        let node = self.node(id);
        let merge = node.merge.filter(|merge| merge.rest == id)?;
        let Op::FpInsn { word, env, .. } = node.op else {
            return None;
        };
        let args = node.args.clone();
        if let Some(merge) = &mut self.nodes[id as usize].merge {
            merge.is_replaced = true;
        }
        Some(self.fp_tied(word, env, rest, &args, merge.computed))
    }

    /// Left shift by less than the lane width.
    pub(super) fn shl(&mut self, base: u32, lane: u32, n: Id, amount: u32) -> Id {
        debug_assert!(amount < lane * 8);
        if base == SHL && amount == 0 {
            return n;
        }
        self.v2(base | ((lane * 8 + amount) << 16), n)
    }

    /// Right shift by 1 to the lane width.
    pub(super) fn shr(&mut self, base: u32, lane: u32, n: Id, amount: u32) -> Id {
        debug_assert!((0..=lane * 8).contains(&amount));
        if amount == 0 && (base == USHR || base == SSHR) {
            return n;
        }
        self.v2(base | ((lane * 16 - amount) << 16), n)
    }

    /// Insert the low bits of the V or X register `n` into a lane of `d`.
    pub(super) fn insert(&mut self, lane: u32, d: Id, to: u32, n: Id, from: u32) -> Id {
        let imm5 = (to * 2 + 1) * lane;
        let word = if self.is_vector(n) {
            0x6e00_0400 | (imm5 << 16) | ((from * lane) << 11)
        } else {
            debug_assert_eq!(from, 0);
            0x4e00_1c00 | (imm5 << 16)
        };
        self.tied(word, d, &[n])
    }

    /// Copy lane `from` of a V register or the low bits of an X register to
    /// every lane.
    pub(super) fn duplicate(&mut self, lane: u32, n: Id, from: u32) -> Id {
        let imm5 = (from * 2 + 1) * lane;
        let base = if self.is_vector(n) {
            0x4e00_0400
        } else {
            0x4e00_0c00
        };
        self.v2(base | (imm5 << 16), n)
    }

    /// Bytes `index..index + 16` of the concatenation `m:n`.
    pub(super) fn extract(&mut self, n: Id, m: Id, index: u32) -> Id {
        debug_assert!(index < 16);
        self.v3(0x6e00_0000 | (index << 11), n, m)
    }

    pub(super) fn select(&mut self, mask: Id, on: Id, off: Id) -> Id {
        if on == off {
            return on;
        }
        self.add(Op::Select, &[mask, on, off], File::V, 16)
    }

    /// Look up the bytes of `index` in the concatenation of `tables`. An index
    /// outside the tables yields zero.
    pub(super) fn table(&mut self, tables: &[Id], index: Id) -> Id {
        let args: Vec<Id> = tables.iter().copied().chain([index]).collect();
        self.add(Op::Table, &args, File::V, 16)
    }

    /// Clear bytes 8..16.
    pub(super) fn low_half(&mut self, n: Id) -> Id {
        if self.node(n).bytes <= 8 {
            return n;
        }
        self.add(
            Op::Insn {
                // FMOV Dd, Dn
                word: 0x1e60_4000,
                tied: false,
            },
            &[n],
            File::V,
            8,
        )
    }

    pub(super) fn constant(&mut self, bytes: [u8; 16]) -> Id {
        let used = 16 - bytes.iter().rev().take_while(|byte| **byte == 0).count() as u8;
        let id = self.add(Op::Const(bytes), &[], File::V, used);
        if bytes.iter().all(|byte| matches!(byte, 0 | 0xff)) {
            let lane = [8, 4, 2, 1].into_iter().find(|lane| {
                bytes
                    .chunks_exact(usize::from(*lane))
                    .all(|chunk| chunk.iter().all(|byte| *byte == chunk[0]))
            });
            self.nodes[id as usize].mask_lane = lane.unwrap_or(0);
        }
        id
    }

    /// Constant with `value` in every lane.
    pub(super) fn splat(&mut self, lane: u32, value: u64) -> Id {
        let bytes = value.to_le_bytes();
        self.constant(std::array::from_fn(|index| bytes[index % lane as usize]))
    }

    pub(super) fn zero(&mut self) -> Id {
        self.constant([0; 16])
    }

    pub(super) fn ones(&mut self) -> Id {
        self.constant([0xff; 16])
    }

    /// `AND`, `BIC`, `ORR`, `ORN` or `EOR`. The result of an operation on two
    /// lane masks is a lane mask.
    pub(super) fn bitwise(&mut self, word: u32, n: Id, m: Id) -> Id {
        if n == m {
            match word {
                AND | ORR => return n,
                EOR | BIC => return self.zero(),
                _ => {}
            }
        }
        let (left, right) = (self.node(n), self.node(m));
        let mask_lane = left.mask_lane.min(right.mask_lane);
        let bytes = match word {
            AND => left.bytes.min(right.bytes),
            BIC => left.bytes,
            ORR | EOR => left.bytes.max(right.bytes),
            _ => 16,
        };
        let id = self.v3(word, n, m);
        self.nodes[id as usize].mask_lane = mask_lane;
        self.nodes[id as usize].bytes = bytes;
        id
    }

    pub(super) fn and(&mut self, n: Id, m: Id) -> Id {
        self.bitwise(AND, n, m)
    }

    pub(super) fn orr(&mut self, n: Id, m: Id) -> Id {
        self.bitwise(ORR, n, m)
    }

    pub(super) fn eor(&mut self, n: Id, m: Id) -> Id {
        self.bitwise(EOR, n, m)
    }

    pub(super) fn not(&mut self, n: Id) -> Id {
        let mask_lane = self.node(n).mask_lane;
        let id = self.v2(super::encoding::NOT, n);
        self.nodes[id as usize].mask_lane = mask_lane;
        id
    }

    /// Lane-wise sum.
    pub(super) fn sum(&mut self, lane: u32, n: Id, m: Id) -> Id {
        self.v3s(ADD, lane, n, m)
    }

    /// All ones in every lane whose top bit is set.
    pub(super) fn sign_mask(&mut self, lane: u32, n: Id) -> Id {
        if u32::from(self.node(n).mask_lane) >= lane {
            return n;
        }
        self.v2s(CMLT_ZERO, lane, n)
    }

    // ---------------------------------------------------------------------
    // Scalar instructions
    // ---------------------------------------------------------------------

    pub(super) fn imm(&mut self, value: u64) -> Id {
        let used = 8 - value.leading_zeros() as u8 / 8;
        self.add(Op::Imm(value), &[], File::X, used)
    }

    /// Instruction with an X destination and any operands.
    pub(super) fn scalar_insn(&mut self, word: u32, args: &[Id], bytes: u8) -> Id {
        self.add(Op::Insn { word, tied: false }, args, File::X, bytes)
    }

    pub(super) fn x3(&mut self, word: u32, n: Id, m: Id) -> Id {
        self.scalar_insn(word, &[n, m], 8)
    }

    /// `len` bits of `n` from bit `lsb` on, zero-extended.
    pub(super) fn ubfx(&mut self, n: Id, lsb: u32, len: u32) -> Id {
        if lsb == 0 && u32::from(self.node(n).bytes) * 8 <= len {
            return n;
        }
        let word = UBFM | (lsb << 16) | ((lsb + len - 1) << 10);
        self.scalar_insn(word, &[n], len.div_ceil(8) as u8)
    }

    /// `len` bits of `n` from bit `lsb` on, sign-extended to 64 bits.
    pub(super) fn sbfx(&mut self, n: Id, lsb: u32, len: u32) -> Id {
        let word = SBFM | (lsb << 16) | ((lsb + len - 1) << 10);
        self.scalar_insn(word, &[n], 8)
    }

    /// The low `len` bits of `n` at bit `at`, with zeros around them.
    pub(super) fn ubfiz(&mut self, n: Id, at: u32, len: u32) -> Id {
        if at == 0 {
            return self.ubfx(n, 0, len);
        }
        let word = UBFM | ((64 - at) << 16) | ((len - 1) << 10);
        self.scalar_insn(word, &[n], (at + len).div_ceil(8) as u8)
    }

    /// `n | (m << shift)`.
    pub(super) fn or_shifted(&mut self, n: Id, m: Id, shift: u32) -> Id {
        self.x3(X_ORR | (shift << 10), n, m)
    }

    /// Zero-extend lane `from` of a V register.
    pub(super) fn umov(&mut self, lane: u32, n: Id, from: u32) -> Id {
        if from == 0 && lane >= 4 {
            let word = if lane == 8 { 0x9e66_0000 } else { 0x1e26_0000 };
            return self.scalar_insn(word, &[n], lane as u8);
        }
        let base = if lane == 8 { 0x4e00_3c00 } else { 0x0e00_3c00 };
        let imm5 = (from * 2 + 1) * lane;
        self.scalar_insn(base | (imm5 << 16), &[n], lane as u8)
    }

    /// Sign-extend lane `from` of a V register to 64 bits.
    pub(super) fn smov(&mut self, lane: u32, n: Id, from: u32) -> Id {
        if lane == 8 {
            return self.umov(8, n, from);
        }
        let imm5 = (from * 2 + 1) * lane;
        self.scalar_insn(0x4e00_2c00 | (imm5 << 16), &[n], 8)
    }

    /// One if `n` is zero and zero otherwise. Leaves NZCV alone.
    pub(super) fn is_zero(&mut self, n: Id) -> Bit {
        let n = self.any_vector_half(n).unwrap_or(n);
        // CLZ is 64 only for zero.
        let count = self.scalar_insn(CLZ, &[n], 1);
        Bit::Of(count, 6)
    }

    /// The register that `bit` compares with zero if [`Self::is_zero`] made it.
    pub(super) fn tested_for_zero(&self, bit: Bit) -> Option<Id> {
        let Bit::Of(count, 6) = bit else { return None };
        let node = self.node(count);
        let is_count = matches!(node.op, Op::Insn { word: CLZ, .. });
        is_count.then(|| node.args[0])
    }

    /// If `n` is the disjunction of both halves of vectors, a register that is
    /// zero for the same operands and that needs a single transfer.
    fn any_vector_half(&mut self, n: Id) -> Option<Id> {
        // Vectors and which of their halves are a part of the disjunction.
        let mut vectors: Vec<(Id, [bool; 2])> = Vec::new();
        let mut pending = vec![n];
        while let Some(id) = pending.pop() {
            if let Some([left, right]) = self.operands_of(id, X_ORR) {
                pending.extend([right, left]);
                continue;
            }
            let (vector, half) = self.vector_half(id)?;
            match vectors.iter_mut().find(|(other, _)| *other == vector) {
                Some((_, halves)) => halves[half] = true,
                None => vectors.push((vector, std::array::from_fn(|index| index == half))),
            }
        }
        if vectors.iter().any(|(_, halves)| *halves != [true; 2]) {
            return None;
        }
        let vectors: Vec<Id> = vectors.into_iter().map(|(vector, _)| vector).collect();
        let any = vectors.into_iter().reduce(|any, id| self.orr(any, id))?;
        let any = self.v2s(super::encoding::UMAXV, 4, any);
        self.set_bytes(any, 4);
        Some(self.umov(4, any, 0))
    }

    /// The vector and the index of its 64-bit half that `id` is a copy of. `AND`
    /// and `BIC` of two such copies count as a half of the combined vectors.
    fn vector_half(&mut self, id: Id) -> Option<(Id, usize)> {
        for half in 0..2 {
            let node = self.node(id);
            let [vector] = node.args[..] else { break };
            if self.is_vector(vector) && self.umov(8, vector, half) == id {
                return Some((vector, half as usize));
            }
        }
        for (scalar, word) in [(X_AND, AND), (X_BIC, BIC)] {
            if let Some([left, right]) = self.operands_of(id, scalar) {
                let (left, half) = self.vector_half(left)?;
                let (right, other) = self.vector_half(right)?;
                return (half == other).then(|| (self.bitwise(word, left, right), half));
            }
        }
        None
    }

    /// The operands of `id` if it is the instruction `word`.
    fn operands_of(&self, id: Id, word: u32) -> Option<[Id; 2]> {
        let node = self.node(id);
        let is_insn = node.op == Op::Insn { word, tied: false };
        is_insn.then(|| [node.args[0], node.args[1]])
    }

    /// The bit that is set if any of `bits` is set, provided that they are the
    /// top bits of all lanes of lane masks.
    pub(super) fn any_mask_lane(&mut self, bits: &Bits) -> Option<Bit> {
        // Registers with the places that `bits` has of them.
        let mut masks: Vec<(Id, u128)> = Vec::new();
        for bit in bits {
            match *bit {
                Bit::Const(false) => {}
                Bit::Of(id, from) if self.is_vector(id) => {
                    match masks.iter_mut().find(|(other, _)| *other == id) {
                        Some((_, places)) => *places |= 1 << from,
                        None => masks.push((id, 1 << from)),
                    }
                }
                _ => return None,
            }
        }
        let (first, _) = *masks.first()?;
        let lane = u32::from(self.node(first).mask_lane);
        if lane == 0 {
            return None;
        }
        let tops = (0..16 / lane).fold(0, |tops, index| tops | 1 << (8 * lane * (index + 1) - 1));
        let is_complete = |(id, places): &(Id, u128)| {
            u32::from(self.node(*id).mask_lane) == lane && *places == tops
        };
        if !masks.iter().all(is_complete) {
            return None;
        }
        let any = masks[1..]
            .iter()
            .fold(first, |any, (id, _)| self.orr(any, *id));
        // The maximum of 64-bit lanes does not exist.
        let lane = lane.min(4);
        let any = self.v2s(super::encoding::UMAXV, lane, any);
        self.set_bytes(any, lane as u8);
        Some(Bit::Of(any, 8 * lane as u8 - 1))
    }

    /// Symbolic value `if condition { on } else { off }`.
    pub(super) fn mux(&mut self, condition: Bit, on: &Bits, off: &Bits) -> Bits {
        match condition {
            Bit::Const(true) => return *on,
            Bit::Const(false) => return *off,
            Bit::Of(..) => {}
        }
        let mut different = (0..on.len()).filter(|bit| on[*bit] != off[*bit]);
        let (Some(first), second) = (different.next(), different.next()) else {
            return *on;
        };
        let is_condition =
            second.is_none() && on[first] == Bit::Const(true) && off[first] == Bit::Const(false);
        if is_condition {
            let mut bits = *off;
            bits[first] = condition;
            return bits;
        }
        let index = self.muxes.len() as u16;
        self.muxes.push(Mux {
            condition,
            on: *on,
            off: *off,
        });
        let id = self.add(Op::Mux(index), &[], File::X, 8);
        std::array::from_fn(|bit| {
            if on[bit] == off[bit] {
                on[bit]
            } else {
                Bit::Of(id, bit as u8)
            }
        })
    }

    /// The mux that defines `id`.
    pub(super) fn as_mux(&self, id: Id) -> Option<&Mux> {
        match self.node(id).op {
            Op::Mux(index) => Some(&self.muxes[usize::from(index)]),
            _ => None,
        }
    }

    // ---------------------------------------------------------------------
    // Symbolic values
    // ---------------------------------------------------------------------

    /// All bytes of a V register.
    pub(super) fn piece(&self, id: Id) -> Piece {
        let node = self.node(id);
        if let Op::Const(bytes) = node.op {
            return bytes.map(Byte::Const);
        }
        let own: Piece = std::array::from_fn(|index| {
            if index < usize::from(node.bytes) {
                Byte::Of(id, index as u8)
            } else {
                Byte::Const(0)
            }
        });
        match node.merge {
            Some(merge) if merge.rest != id => {
                let mut piece = self.piece(merge.rest);
                let computed = ..usize::from(merge.computed);
                piece[computed].copy_from_slice(&own[computed]);
                piece
            }
            _ => own,
        }
    }

    /// All bits of an X register, or the low 64 bits of a V register.
    pub(super) fn bits(&self, id: Id) -> Bits {
        let node = self.node(id);
        if let Op::Imm(value) = node.op {
            return constant_bits(value);
        }
        if node.merge.is_some() {
            let piece = self.piece(id);
            return std::array::from_fn(|bit| Self::bit_of_byte(piece[bit / 8], (bit % 8) as u8));
        }
        std::array::from_fn(|bit| {
            if bit < 8 * usize::from(node.bytes) {
                Bit::Of(id, bit as u8)
            } else {
                Bit::Const(false)
            }
        })
    }

    /// Bit `bit` of byte `byte`, or `None` for a byte that can have any value.
    pub(super) fn bit_of_byte(byte: Byte, bit: u8) -> Bit {
        match byte {
            Byte::Any => Bit::Const(false),
            Byte::Const(value) => Bit::Const(value >> bit & 1 != 0),
            Byte::Of(id, index) => Bit::Of(id, 8 * index + bit),
        }
    }

    /// The byte that eight bits form, if they are a byte of one node.
    pub(super) fn byte_of_bits(&mut self, bits: &[Bit]) -> Option<Byte> {
        match bits[0] {
            Bit::Const(_) => {
                let mut value = 0;
                for (index, bit) in bits.iter().enumerate() {
                    let Bit::Const(bit) = bit else { return None };
                    value |= u8::from(*bit) << index;
                }
                Some(Byte::Const(value))
            }
            Bit::Of(id, first) => {
                if first % 8 == 0
                    && bits
                        .iter()
                        .enumerate()
                        .all(|(index, bit)| *bit == Bit::Of(id, first + index as u8))
                {
                    return Some(Byte::Of(id, first / 8));
                }
                let is_fill = first % 8 == 7 && bits.iter().all(|bit| *bit == bits[0]);
                if is_fill && self.is_vector(id) {
                    let sign = self.sign_bytes(id);
                    return Some(Byte::Of(sign, first / 8));
                }
                None
            }
        }
    }

    /// Every byte replaced by eight copies of its top bit.
    pub(super) fn sign_bytes(&mut self, id: Id) -> Id {
        if self.node(id).mask_lane >= 1 {
            return id;
        }
        self.shr(SSHR, 1, id, 7)
    }
}

pub(super) fn constant_bits(value: u64) -> Bits {
    std::array::from_fn(|bit| Bit::Const(value >> bit & 1 != 0))
}

/// The value of `bits` if all of them are constant.
pub(super) fn constant_value(bits: &[Bit]) -> Option<u64> {
    let mut value = 0;
    for (index, bit) in bits.iter().enumerate() {
        let Bit::Const(bit) = bit else { return None };
        value |= u64::from(*bit) << index;
    }
    Some(value)
}

/// Register whose upper lanes a scalar floating-point instruction copies to its
/// result while `FPCR.NEP` is set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KeptLanes {
    /// The instruction always clears the other lanes or computes all of them.
    None,
    /// The operand in Rn, Rm or Ra.
    Operand(usize),
    /// The previous value of Rd.
    Destination,
}

/// The rules for `FPCR.NEP` of the Arm Architecture Reference Manual.
fn kept_lanes(word: u32) -> KeptLanes {
    let has = |mask: u32, value: u32| word & mask == value;
    // FMADD, FMSUB, FNMADD and FNMSUB.
    if has(0xff00_0000, 0x1f00_0000) {
        return KeptLanes::Operand(2);
    }
    // Two operands: FMUL to FNMUL.
    if has(0xff20_0c00, 0x1e20_0800) {
        return KeptLanes::Operand(0);
    }
    // One operand: FABS to FRINT64X. Only FMOV clears the other lanes.
    if has(0xff20_7c00, 0x1e20_4000) {
        return if has(0xff3f_fc00, 0x1e20_4000) {
            KeptLanes::None
        } else {
            KeptLanes::Destination
        };
    }
    // SCVTF and UCVTF from a general-purpose register.
    if has(0x7f3e_fc00, 0x1e22_0000) {
        return KeptLanes::Destination;
    }
    // The scalar forms in the vector encoding space. The bit that only
    // half-precision forms have does not matter below.
    if has(0xdf20_c400, 0x5e20_c400) || has(0xdf60_c400, 0x5e40_0400) {
        // The comparisons keep the lanes of Rm.
        let opcode = word >> 11 & 7;
        return if matches!(opcode, 0b100 | 0b101) {
            KeptLanes::Operand(1)
        } else {
            KeptLanes::Operand(0)
        };
    }
    if has(0xdf3e_0c00, 0x5e20_0800) || has(0xdf7e_0c00, 0x5e78_0800) {
        // FCMGT, FCMGE, FCMEQ, FCMLE and FCMLT with zero.
        let opcode = word >> 12 & 0x1f;
        return if matches!(opcode, 0b01100..=0b01110) {
            KeptLanes::None
        } else {
            KeptLanes::Destination
        };
    }
    KeptLanes::None
}

/// Lane size of instructions whose result lanes are all zeros or all ones.
fn mask_lane(op: Op) -> u8 {
    let word = match op {
        Op::Insn { word, tied: false } | Op::FpInsn { word, .. } => word,
        _ => return 0,
    };
    const SIZE: u32 = 0b11 << 22;
    let is_integer_compare = [
        CMGT,
        CMGE,
        CMHI,
        CMHS,
        CMEQ,
        CMLT_ZERO,
        super::encoding::CMTST,
    ]
    .contains(&(word & !SIZE))
        || word & !SIZE == super::encoding::CMEQ_ZERO;
    if is_integer_compare {
        return 1 << (word >> 22 & 3);
    }
    const DOUBLE: u32 = 1 << 22;
    let vector = word & !DOUBLE;
    if [
        super::encoding::FCMEQ,
        super::encoding::FCMGE,
        super::encoding::FCMGT,
    ]
    .contains(&vector)
    {
        return if word & DOUBLE != 0 { 8 } else { 4 };
    }
    // SSHR by lane width - 1, whose immediate is lane width + 1.
    if word & 0xff80_ffff == SSHR {
        let imm = word >> 16 & 0x7f;
        for lane in [1, 2, 4, 8] {
            if imm == 8 * lane + 1 {
                return lane as u8;
            }
        }
    }
    0
}
