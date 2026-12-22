//! Frontier-aware register and flag liveness for SMIR regions.

use crate::hash::{FastHashMap, FastHashSet};

use crate::ir::flags::FlagSet;
use crate::ir::ops::OpKind;
use crate::ir::types::{BlockId, OpWidth, VReg, VecWidth};
use crate::ir::{FunctionAttrs, SmirFunction, Terminator};

/// Destination width of an integer op, when it has architecturally meaningful
/// width (used for x86 partial-register liveness). `None` for ops without a
/// single integer result width (vectors, memory, etc.).
pub(super) fn op_out_width(kind: &OpKind) -> Option<OpWidth> {
    match kind {
        OpKind::ArmDpRegShift { .. } => Some(OpWidth::W32),
        OpKind::Add { width, .. }
        | OpKind::X86Xadd(crate::ir::ops::X86XaddOp { width, .. })
        | OpKind::Sub { width, .. }
        | OpKind::Adc { width, .. }
        | OpKind::Sbb { width, .. }
        | OpKind::Neg { width, .. }
        | OpKind::Inc { width, .. }
        | OpKind::Dec { width, .. }
        | OpKind::And { width, .. }
        | OpKind::Or { width, .. }
        | OpKind::Xor { width, .. }
        | OpKind::AndNot { width, .. }
        | OpKind::Not { width, .. }
        | OpKind::Shl { width, .. }
        | OpKind::Shr { width, .. }
        | OpKind::Sar { width, .. }
        | OpKind::Shld { width, .. }
        | OpKind::Shrd { width, .. }
        | OpKind::X86NddDoubleShift { width, .. }
        | OpKind::Rol { width, .. }
        | OpKind::Ror { width, .. }
        | OpKind::ArmRegShift { width, .. }
        | OpKind::Rcl { width, .. }
        | OpKind::Rcr { width, .. }
        | OpKind::MulU { width, .. }
        | OpKind::MulS { width, .. }
        | OpKind::DivU { width, .. }
        | OpKind::DivS { width, .. }
        | OpKind::Mov { width, .. }
        | OpKind::Cwd { width, .. }
        | OpKind::Clz { width, .. }
        | OpKind::Ctz { width, .. }
        | OpKind::Popcnt { width, .. }
        | OpKind::X86Count { width, .. }
        | OpKind::X86Bls { width, .. }
        | OpKind::X86Tbm { width, .. }
        | OpKind::X86Adx { width, .. }
        | OpKind::Bswap { width, .. }
        | OpKind::Bt { width, .. }
        | OpKind::Bts { width, .. }
        | OpKind::Btr { width, .. }
        | OpKind::Btc { width, .. } => Some(*width),
        // CRC32 always commits a zero-extended 32-bit Castagnoli residue,
        // including the r64,r/m64 encoding, so it fully defines the GPR.
        OpKind::Crc32C { .. } => Some(OpWidth::W64),
        // ZeroExtend / SignExtend write the *destination* (to) width.
        OpKind::ZeroExtend { to_width, .. } | OpKind::SignExtend { to_width, .. } => {
            Some(*to_width)
        }
        // LEA computes a full pointer; SETcc writes a single byte.
        OpKind::Lea { .. } => Some(OpWidth::W64),
        OpKind::X86Lea { width, .. } => Some(*width),
        OpKind::SetCC { .. } => Some(OpWidth::W8),
        OpKind::VBitSelect { width, .. } => match width {
            VecWidth::V64 => Some(OpWidth::W64),
            VecWidth::V128 => Some(OpWidth::W128),
            _ => None,
        },
        OpKind::X86XopPackedBit { .. } => Some(OpWidth::W128),
        _ => None,
    }
}

/// True if executing `op` fully overwrites every architectural register it
/// defines, so an earlier definition of the same register becomes dead.
/// Conservative: returns false when unsure (the register stays live — this is
/// the safe direction; it can only cost a missed optimization, never delete a
/// live definition).
pub(super) fn op_fully_defines(kind: &OpKind) -> bool {
    let dests = kind.dests();
    if dests.is_empty() {
        return true;
    }
    // Conditional or input-dependent writes may preserve their prior
    // destination value (CMOVcc when the condition is false; BSF/BSR when the
    // source is zero on x86-64 hardware and the direct interpreter). Never
    // treat them as killing an earlier definition of `dst`.
    if matches!(
        kind,
        OpKind::CMove { .. } | OpKind::Bsf { .. } | OpKind::Bsr { .. }
    ) {
        return false;
    }
    // SSA virtual temporaries are defined in full by their (single) writer.
    if dests.iter().all(|d| matches!(d, VReg::Virtual(_))) {
        return true;
    }
    matches!(
        op_out_width(kind),
        Some(OpWidth::W32) | Some(OpWidth::W64) | Some(OpWidth::W128)
    )
}

/// Whether an operation has a conditional edge that returns control to the
/// architectural interpreter before any following operation executes.
///
/// Every architectural register and status flag is observable on that edge.
/// This is intentionally narrower than `has_side_effects`: ordinary state
/// updates are not optimization frontiers. Extend this predicate whenever an
/// op gains an in-block deoptimization path whose state is captured at entry.
pub(super) fn op_has_precise_deopt_edge(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::ArmInstructionBegin { .. }
            | OpKind::ArmInstructionCommit { .. }
            | OpKind::ArmPauth(..)
            | OpKind::X86RequireApx
            | OpKind::X86RequireSse4a
            | OpKind::X86RequireTbm
            | OpKind::X86RequireXop
            | OpKind::IoIn { .. }
            | OpKind::IoOut { .. }
            | OpKind::AtomicLoad { .. }
            | OpKind::AtomicStore { .. }
            | OpKind::AtomicRmw { .. }
            | OpKind::Cas { .. }
            | OpKind::CasPair { .. }
            | OpKind::AtomicCmpXadd { .. }
            | OpKind::X86Cmpxchg8b16b { .. }
            | OpKind::LoadExclusive { .. }
            | OpKind::StoreExclusive { .. }
            | OpKind::Fence { .. }
    )
}

/// Whether the interpreter can take over at `kind` in a function with `attrs`,
/// and so observe the registers and flags defined before it.
pub(super) fn op_exit_observes_state(kind: &OpKind, attrs: &FunctionAttrs) -> bool {
    op_has_precise_deopt_edge(kind)
        || (attrs.precise_memory_exits && (kind.reads_memory() || kind.writes_memory()))
}

/// Registers read by a terminator (used at the block's exit point).
pub fn terminator_reg_uses(term: &Terminator) -> Vec<VReg> {
    let mut v = Vec::new();
    match term {
        Terminator::CondBranch { cond, .. } => v.push(*cond),
        Terminator::Switch { index, .. } => v.push(*index),
        Terminator::IndirectBranch { target, .. } => v.push(*target),
        Terminator::IndirectBranchMem { addr, .. } => v.extend(addr.regs()),
        Terminator::Return { values } => v.extend(values.iter().copied()),
        Terminator::Call { target, args, .. } | Terminator::TailCall { target, args } => {
            v.extend(target.regs());
            v.extend(args.iter().copied());
        }
        _ => {}
    }
    v
}

/// Does this terminator hand control out of the region (back to the
/// interpreter, a callee, or an unknown target)? Anything that is not an
/// internal branch whose every target is a block present in `func`.
fn terminator_is_exit(block_index: &FastHashMap<BlockId, usize>, term: &Terminator) -> bool {
    let in_func = |id: BlockId| block_index.contains_key(&id);
    match term {
        Terminator::Branch { target } => !in_func(*target),
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => !in_func(*true_target) || !in_func(*false_target),
        Terminator::Switch {
            targets, default, ..
        } => !in_func(*default) || targets.iter().any(|t| !in_func(*t)),
        // Indirect branches (incomplete target lists), calls (escape to a
        // callee), tail calls, traps, returns, unreachable: all exits.
        _ => true,
    }
}

/// Per-block live-out sets after a frontier-aware backward dataflow fixpoint.
pub(super) struct FuncLiveness {
    pub(super) reg_out: FastHashMap<BlockId, FastHashSet<VReg>>,
    pub(super) flag_out: FastHashMap<BlockId, FlagSet>,
}

/// Compute per-block register + flag live-out for a function, with all
/// architectural state live at frontier exits.
///
/// Precomputes affine per-block register/flag `(gen, kill)` summaries over a
/// dense bitset encoding of referenced `VReg`s and sweeps blocks in reverse
/// order so straight-line and mostly-acyclic CFGs converge in O(B + E) bitset
/// operations instead of repeated per-op `HashSet` traversals.
pub(super) fn compute_liveness(func: &SmirFunction) -> FuncLiveness {
    let num_blocks = func.blocks.len();
    if num_blocks == 0 {
        return FuncLiveness {
            reg_out: FastHashMap::default(),
            flag_out: FastHashMap::default(),
        };
    }

    // Assign dense bit positions to every VReg referenced anywhere in `func`,
    // and track the bitmask of architectural registers (`universe`) live at
    // region exits and precise deoptimization edges.
    let mut vreg_to_bit: FastHashMap<VReg, usize> = FastHashMap::default();
    let mut bit_to_vreg: Vec<VReg> = Vec::new();
    let mut intern = |v: VReg| -> usize {
        if let Some(&idx) = vreg_to_bit.get(&v) {
            idx
        } else {
            let idx = bit_to_vreg.len();
            bit_to_vreg.push(v);
            vreg_to_bit.insert(v, idx);
            idx
        }
    };

    let mut term_use_bits: Vec<Vec<usize>> = Vec::with_capacity(num_blocks);
    for block in &func.blocks {
        for op in &block.ops {
            for d in op.kind.dests() {
                intern(d);
            }
            for s in op.kind.source_vregs() {
                intern(s);
            }
        }
        let uses = terminator_reg_uses(&block.terminator)
            .into_iter()
            .map(&mut intern)
            .collect();
        term_use_bits.push(uses);
    }

    let words = bit_to_vreg.len().div_ceil(64);
    let mut universe_bits = vec![0u64; words];
    for (idx, vreg) in bit_to_vreg.iter().enumerate() {
        if matches!(vreg, VReg::Arch(_)) {
            universe_bits[idx / 64] |= 1u64 << (idx % 64);
        }
    }

    let block_index: FastHashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(idx, b)| (b.id, idx))
        .collect();

    let mut is_exit: Vec<bool> = Vec::with_capacity(num_blocks);
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(num_blocks);
    for block in &func.blocks {
        let raw_succs = block.terminator.successors();
        let has_yielded_backedge = if func.attrs.yield_backward_edges {
            let terminator_pc = block
                .ops
                .last()
                .map(|op| op.guest_pc)
                .unwrap_or(block.guest_pc);
            raw_succs.iter().any(|&s| {
                s == block.id
                    || block_index
                        .get(&s)
                        .is_some_and(|&si| func.blocks[si].guest_pc < terminator_pc)
            })
        } else {
            false
        };
        is_exit.push(terminator_is_exit(&block_index, &block.terminator) || has_yielded_backedge);
        succs.push(
            raw_succs
                .into_iter()
                .filter_map(|s| block_index.get(&s).copied())
                .collect(),
        );
    }

    // Precompute affine block transfer summaries:
    //   rin = (rout & !r_kill) | r_gen
    //   fin = (fout \ f_kill) | f_gen
    // Walking ops forward matches the backward transfer in `block_transfer`:
    // a deopt edge makes `universe` / `ALL_X86` live before the op executes
    // (masked only by earlier full kills in the same block).
    let mut r_gen: Vec<Vec<u64>> = Vec::with_capacity(num_blocks);
    let mut r_kill: Vec<Vec<u64>> = Vec::with_capacity(num_blocks);
    let mut f_gen: Vec<FlagSet> = Vec::with_capacity(num_blocks);
    let mut f_kill: Vec<FlagSet> = Vec::with_capacity(num_blocks);

    for block in &func.blocks {
        let mut rg = vec![0u64; words];
        let mut rk = vec![0u64; words];
        let mut fg = FlagSet::EMPTY;
        let mut fk = FlagSet::EMPTY;

        for op in &block.ops {
            if op_exit_observes_state(&op.kind, &func.attrs) {
                for w in 0..words {
                    rg[w] |= universe_bits[w] & !rk[w];
                }
                fg = fg.union(FlagSet::ALL_X86.difference(fk));
            }
            let full = op_fully_defines(&op.kind);
            let dests = op.kind.dests();
            for s in op.kind.source_vregs() {
                let bit = vreg_to_bit[&s];
                let mask = 1u64 << (bit % 64);
                if (rk[bit / 64] & mask) == 0 {
                    rg[bit / 64] |= mask;
                }
            }
            if !full {
                for d in &dests {
                    let bit = vreg_to_bit[d];
                    let mask = 1u64 << (bit % 64);
                    if (rk[bit / 64] & mask) == 0 {
                        rg[bit / 64] |= mask;
                    }
                }
            } else {
                for d in &dests {
                    let bit = vreg_to_bit[d];
                    rk[bit / 64] |= 1u64 << (bit % 64);
                }
            }
            fg = fg.union(op.kind.flags_read().difference(fk));
            fk = fk.union(op.kind.flags_must_write());
        }

        r_gen.push(rg);
        r_kill.push(rk);
        f_gen.push(fg);
        f_kill.push(fk);
    }

    let mut reg_in: Vec<Vec<u64>> = (0..num_blocks).map(|_| vec![0u64; words]).collect();
    let mut flag_in: Vec<FlagSet> = vec![FlagSet::EMPTY; num_blocks];
    let mut rout_scratch = vec![0u64; words];

    // Iterate to fixpoint in reverse block order (live sets grow monotonically).
    let max_iters = num_blocks + 2;
    for _ in 0..max_iters {
        let mut changed = false;
        for idx in (0..num_blocks).rev() {
            if is_exit[idx] {
                rout_scratch.copy_from_slice(&universe_bits);
            } else {
                rout_scratch.fill(0);
            }
            let mut fout = if is_exit[idx] {
                FlagSet::ALL_X86
            } else {
                FlagSet::EMPTY
            };
            for &si in &succs[idx] {
                let s_rin = &reg_in[si];
                for w in 0..words {
                    rout_scratch[w] |= s_rin[w];
                }
                fout = fout.union(flag_in[si]);
            }
            for &bit in &term_use_bits[idx] {
                rout_scratch[bit / 64] |= 1u64 << (bit % 64);
            }

            let rg = &r_gen[idx];
            let rk = &r_kill[idx];
            let dst_rin = &mut reg_in[idx];
            for w in 0..words {
                let next_word = (rout_scratch[w] & !rk[w]) | rg[w];
                if dst_rin[w] != next_word {
                    dst_rin[w] = next_word;
                    changed = true;
                }
            }
            let next_fin = fout.difference(f_kill[idx]).union(f_gen[idx]);
            if flag_in[idx] != next_fin {
                flag_in[idx] = next_fin;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Materialize live-out per block from the converged live-in sets.
    let mut reg_out = FastHashMap::with_capacity_and_hasher(num_blocks, Default::default());
    let mut flag_out = FastHashMap::with_capacity_and_hasher(num_blocks, Default::default());
    for (idx, block) in func.blocks.iter().enumerate() {
        if is_exit[idx] {
            rout_scratch.copy_from_slice(&universe_bits);
        } else {
            rout_scratch.fill(0);
        }
        let mut fout = if is_exit[idx] {
            FlagSet::ALL_X86
        } else {
            FlagSet::EMPTY
        };
        for &si in &succs[idx] {
            let s_rin = &reg_in[si];
            for w in 0..words {
                rout_scratch[w] |= s_rin[w];
            }
            fout = fout.union(flag_in[si]);
        }
        for &bit in &term_use_bits[idx] {
            rout_scratch[bit / 64] |= 1u64 << (bit % 64);
        }

        let mut set = FastHashSet::default();
        for (w, &bits) in rout_scratch.iter().enumerate() {
            let mut remaining = bits;
            while remaining != 0 {
                let tz = remaining.trailing_zeros() as usize;
                set.insert(bit_to_vreg[w * 64 + tz]);
                remaining &= remaining - 1;
            }
        }
        reg_out.insert(block.id, set);
        flag_out.insert(block.id, fout);
    }

    FuncLiveness { reg_out, flag_out }
}
