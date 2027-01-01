//! SMIR optimization passes.
//!
//! This module implements optimization passes for SMIR to improve execution performance.
//! The most impactful optimization for x86 is dead flag elimination, which removes
//! flag updates that are never read.

use crate::ir::SmirBlock;
use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{ArchReg, OpWidth, ShiftOp, SrcOperand, VReg, X86Reg};

mod analysis;
mod cfg;
pub mod constant_objects;
mod dead_code;
pub mod deciding_loads;
pub(crate) mod entry_loop;
mod global;
mod liveness;
mod local;
mod memory;
pub mod moving_objects;
pub mod page_loops;
mod pipeline;
mod registry;
pub mod shared_pages;

#[cfg(test)]
mod tests;

pub(crate) use analysis::accesses::{
    AccessRun, RunAccess, access_runs, has_displaced_base, ordinary_access,
};
pub use cfg::{block_merging, branch_folding};
pub use dead_code::{
    dead_code_elimination, dead_code_elimination_with, dead_flag_elimination,
    dead_flag_elimination_with,
};
pub use entry_loop::block_weights;
pub use global::layout::arrange_blocks;
pub(crate) use liveness::op_fully_defines;
pub use liveness::{flags_observed_after, flags_observed_before, terminator_reg_uses};
pub use local::{simplify_scalars, simplify_scalars_with};
pub use pipeline::{
    RegionContract, optimize_function, optimize_function_with_stats, optimize_region, pass_names,
    run_passes,
};

use analysis::register_map::RegisterMap;
use analysis::registers::holds_plain_value;
use local::guest::Guest;

// ============================================================================
// Optimization Level
// ============================================================================

/// Optimization level
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OptLevel {
    /// No optimization (for debugging)
    #[default]
    O0,

    /// Basic optimizations (fast compile, some speedup)
    O1,

    /// Full optimization (slower compile, best runtime)
    O2,
}

// ============================================================================
// Optimization Statistics
// ============================================================================

/// Statistics from optimization passes
#[derive(Clone, Debug, Default)]
pub struct OptStats {
    /// Dead flag updates eliminated
    pub dead_flags_eliminated: usize,

    /// Constants propagated
    pub constants_propagated: usize,

    /// Dead ops eliminated
    pub dead_ops_eliminated: usize,

    /// Blocks merged
    pub blocks_merged: usize,

    /// Copy-propagation operand rewrites
    pub copies_propagated: usize,

    /// Branch foldings / unreachable blocks removed
    pub branches_folded: usize,

    /// Operations removed because the register or the flags already held the
    /// value
    pub redundant_ops_eliminated: usize,

    /// Rewrites of the algebraic and idiom passes in `local/`
    pub local_rewrites: usize,

    /// Rewrites of the memory passes in `memory/`
    pub memory_rewrites: usize,
}

impl OptStats {
    /// Create new empty stats
    pub fn new() -> Self {
        Self::default()
    }

    /// Merge stats from another run
    pub fn merge(&mut self, other: &OptStats) {
        self.dead_flags_eliminated += other.dead_flags_eliminated;
        self.constants_propagated += other.constants_propagated;
        self.dead_ops_eliminated += other.dead_ops_eliminated;
        self.blocks_merged += other.blocks_merged;
        self.copies_propagated += other.copies_propagated;
        self.branches_folded += other.branches_folded;
        self.redundant_ops_eliminated += other.redundant_ops_eliminated;
        self.local_rewrites += other.local_rewrites;
        self.memory_rewrites += other.memory_rewrites;
    }

    /// Total optimizations applied
    pub fn total(&self) -> usize {
        self.dead_flags_eliminated
            + self.constants_propagated
            + self.dead_ops_eliminated
            + self.blocks_merged
            + self.copies_propagated
            + self.branches_folded
            + self.redundant_ops_eliminated
            + self.local_rewrites
            + self.memory_rewrites
    }
}

// ============================================================================
// Constant Propagation
// ============================================================================

/// Registers with a known value. Registers that change without a write to
/// their name are never recorded.
#[derive(Default)]
struct KnownConstants(RegisterMap<i64>);

impl KnownConstants {
    fn get(&self, register: &VReg) -> Option<&i64> {
        self.0.get(*register)
    }

    fn insert(&mut self, register: VReg, value: i64) {
        if holds_plain_value(register) {
            self.0.insert(register, value);
        }
    }

    fn remove(&mut self, register: &VReg) {
        self.0.remove(*register);
    }
}

/// Whether `kind` gives a register a known value without another known one.
fn loads_constant(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Mov {
            src: SrcOperand::Imm(_),
            width: OpWidth::W32 | OpWidth::W64,
            ..
        }
    )
}

/// Constant propagation within a block.
///
/// Tracks known constant values through the block and replaces register
/// operands with immediate values when possible.
///
/// Returns the number of constants propagated.
pub fn constant_propagation(block: &mut SmirBlock) -> usize {
    // Tracked values are the FULL architectural register value (for x86, a W32
    // definition zero-extends, so we mask to 32 bits and store the
    // zero-extended 64-bit value). Partial-width (8/16-bit) definitions leave
    // the upper bits unknown, so they are NOT tracked.
    let mut constants = KnownConstants::default();
    let mut propagated = 0;

    // Mask a value to a width (the register value the op produces / sees).
    fn m(v: i64, w: OpWidth) -> i64 {
        ((v as u64) & w.mask()) as i64
    }
    // Only W32/W64 definitions fully overwrite the destination register.
    fn trackable(w: OpWidth) -> bool {
        matches!(w, OpWidth::W32 | OpWidth::W64)
    }
    fn crc32c(mut crc: u32, data: u64, width: OpWidth) -> Option<u32> {
        if !matches!(
            width,
            OpWidth::W8 | OpWidth::W16 | OpWidth::W32 | OpWidth::W64
        ) {
            return None;
        }
        const POLY_REFLECTED: u32 = 0x82F6_3B78;
        for byte in 0..(width.bits() / 8) {
            crc ^= ((data >> (byte * 8)) & 0xff) as u32;
            for _ in 0..8 {
                crc = (crc >> 1) ^ (POLY_REFLECTED & 0u32.wrapping_sub(crc & 1));
            }
        }
        Some(crc)
    }

    let Some(first) = block.ops.iter().position(|op| loads_constant(&op.kind)) else {
        return 0;
    };
    let guest = Guest::of_block(block);
    let mut dests = Vec::new();

    for op in &mut block.ops[first..] {
        // CRC32 has no flag effects. When both explicit input registers are
        // known, evaluate the Castagnoli recurrence at compile time and expose
        // the zero-extended result to subsequent propagation.
        let folded_crc =
            match &op.kind {
                OpKind::Crc32C {
                    dst,
                    crc,
                    data,
                    data_width,
                } => constants.get(crc).zip(constants.get(data)).and_then(
                    |(&crc_value, &data_value)| {
                        crc32c(crc_value as u32, data_value as u64, *data_width)
                            .map(|value| (*dst, value))
                    },
                ),
                _ => None,
            };
        if let Some((dst, value)) = folded_crc {
            op.kind = OpKind::Mov {
                dst,
                src: SrcOperand::Imm(i64::from(value)),
                width: OpWidth::W64,
            };
            op.x86_hint = None;
            constants.insert(dst, i64::from(value));
            propagated += 1;
            continue;
        }

        // Discriminants read before the mutable borrow of `op.kind` below.
        let alu = alu_tag(&op.kind);
        let is_shl = matches!(op.kind, OpKind::Shl { .. });
        let is_sar = matches!(op.kind, OpKind::Sar { .. });
        match &mut op.kind {
            OpKind::Mov { dst, src, width } => {
                if let SrcOperand::Imm(imm) = src {
                    if trackable(*width) {
                        constants.insert(*dst, m(*imm, *width));
                    } else {
                        constants.remove(dst);
                    }
                } else if let SrcOperand::Reg(r) = src {
                    if let Some(&val) = constants.get(r) {
                        *src = SrcOperand::Imm(m(val, *width));
                        propagated += 1;
                        if trackable(*width) {
                            constants.insert(*dst, m(val, *width));
                        } else {
                            constants.remove(dst);
                        }
                    } else {
                        constants.remove(dst);
                    }
                } else {
                    constants.remove(dst);
                }
            }

            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | OpKind::And {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | OpKind::Or {
                dst,
                src1,
                src2,
                width,
                ..
            }
            | OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                ..
            } => {
                // Substitute a known constant for the register second operand.
                if let SrcOperand::Reg(r) = src2 {
                    if let Some(&val) = constants.get(r) {
                        *src2 = SrcOperand::Imm(m(val, *width));
                        propagated += 1;
                    }
                }
                // Fold the result if both operands are now known constants.
                let folded = if let (Some(&v1), SrcOperand::Imm(v2)) = (constants.get(src1), &*src2)
                {
                    let a = (v1 as u64) & width.mask();
                    let b = (*v2 as u64) & width.mask();
                    let r = match alu {
                        AluTag::Add => a.wrapping_add(b),
                        AluTag::Sub => a.wrapping_sub(b),
                        AluTag::And => a & b,
                        AluTag::Or => a | b,
                        AluTag::Xor => a ^ b,
                    } & width.mask();
                    Some(r as i64)
                } else {
                    None
                };
                match (folded, trackable(*width)) {
                    (Some(r), true) => {
                        constants.insert(*dst, r);
                    }
                    _ => {
                        constants.remove(dst);
                    }
                }
            }

            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                ..
            }
            | OpKind::Shr {
                dst,
                src,
                amount,
                width,
                ..
            }
            | OpKind::Sar {
                dst,
                src,
                amount,
                width,
                ..
            } => {
                if let SrcOperand::Reg(r) = amount {
                    if let Some(&val) = constants.get(r) {
                        *amount = SrcOperand::Imm(val);
                        propagated += 1;
                    }
                }
                // The guest decides how many bits of the count a shift reads.
                // Counts at or above the operand width saturate the result,
                // which is observable for AArch32 LSR/ASR #32.
                let folded = if let (Some(&v), SrcOperand::Imm(a)) = (constants.get(src), &*amount)
                    && let Some(cnt) = guest.shift_count(*a as u64, *width)
                {
                    let base = (v as u64) & width.mask();
                    let r = if cnt >= width.bits() {
                        if is_sar && (base & width.sign_bit()) != 0 {
                            width.mask()
                        } else {
                            0
                        }
                    } else if is_shl {
                        base << cnt
                    } else if is_sar {
                        ((base as i64) << (64 - width.bits()) >> (64 - width.bits()) >> cnt) as u64
                    } else {
                        base >> cnt
                    } & width.mask();
                    Some(r as i64)
                } else {
                    None
                };
                match (folded, trackable(*width)) {
                    (Some(r), true) => {
                        constants.insert(*dst, r);
                    }
                    _ => {
                        constants.remove(dst);
                    }
                }
            }

            OpKind::ArmRegShift {
                dst,
                src,
                amount,
                shift,
                width,
                ..
            } => {
                if let SrcOperand::Reg(r) = amount {
                    if let Some(&val) = constants.get(r) {
                        *amount = SrcOperand::Imm(val);
                        propagated += 1;
                    }
                }
                let folded = if *width == OpWidth::W32 {
                    if let (Some(&value), SrcOperand::Imm(raw_count)) =
                        (constants.get(src), &*amount)
                    {
                        let value = value as u32;
                        let count = (*raw_count as u64 & 0xff) as u32;
                        match shift {
                            ShiftOp::Lsl if count < 32 => Some(value.wrapping_shl(count) as i64),
                            ShiftOp::Lsl => Some(0),
                            ShiftOp::Lsr if count < 32 => Some(value.wrapping_shr(count) as i64),
                            ShiftOp::Lsr => Some(0),
                            ShiftOp::Asr if count < 32 => {
                                Some(((value as i32) >> count) as u32 as i64)
                            }
                            ShiftOp::Asr => Some(if value & 0x8000_0000 != 0 {
                                i64::from(u32::MAX)
                            } else {
                                0
                            }),
                            ShiftOp::Ror => Some(value.rotate_right(count % 32) as i64),
                            ShiftOp::Rrx => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(value) = folded {
                    constants.insert(*dst, value);
                } else {
                    constants.remove(dst);
                }
            }

            OpKind::Load { dst, .. } | OpKind::AtomicLoad { dst, .. } => {
                // Loads produce unknown values.
                constants.remove(dst);
            }

            _ => {
                // For other ops, invalidate destinations.
                dests.clear();
                op.kind.append_dests(&mut dests);
                for dst in &dests {
                    constants.remove(dst);
                }
            }
        }
    }

    propagated
}

/// Small discriminant for the ALU constant-fold in `constant_propagation`.
#[derive(Clone, Copy)]
enum AluTag {
    Add,
    Sub,
    And,
    Or,
    Xor,
}

fn alu_tag(kind: &OpKind) -> AluTag {
    match kind {
        OpKind::Sub { .. } => AluTag::Sub,
        OpKind::And { .. } => AluTag::And,
        OpKind::Or { .. } => AluTag::Or,
        OpKind::Xor { .. } => AluTag::Xor,
        // Add and anything else (the tag is only consulted in the ALU arm).
        _ => AluTag::Add,
    }
}

// ============================================================================
// Copy Propagation
// ============================================================================

/// Apply `f` to every PURE-SOURCE register operand of `kind` (operands that are
/// read but never also written — so never a destination or read-modify-write
/// field). Returns how many operands changed. RMW fields (Shld/Shrd dst, Xchg,
/// CMove dst, accumulators) are intentionally left untouched: a missed rewrite
/// only forgoes an optimization, never changes semantics. Address registers and
/// stored values are rewritten outside x86 only.
fn rewrite_pure_src_vregs(op: &mut SmirOp, f: &dyn Fn(VReg) -> VReg) -> usize {
    let mut n = 0usize;
    let do_v = |v: &mut VReg, n: &mut usize| {
        let nv = f(*v);
        if nv != *v {
            *v = nv;
            *n += 1;
        }
    };
    let do_s = |s: &mut SrcOperand, n: &mut usize| {
        if let SrcOperand::Reg(r) = s {
            let nv = f(*r);
            if nv != *r {
                *s = SrcOperand::Reg(nv);
                *n += 1;
            }
        }
    };
    let x86_rax = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    let x86_rcx = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    let x86_rdx = VReg::Arch(ArchReg::X86(X86Reg::Rdx));
    let hint = op.x86_hint;
    match &mut op.kind {
        OpKind::Add { src1, src2, .. }
        | OpKind::Sub { src1, src2, .. }
        | OpKind::Adc { src1, src2, .. }
        | OpKind::Sbb { src1, src2, .. }
        | OpKind::And { src1, src2, .. }
        | OpKind::Or { src1, src2, .. }
        | OpKind::Xor { src1, src2, .. }
        | OpKind::AndNot { src1, src2, .. }
        | OpKind::Cmp { src1, src2, .. }
        | OpKind::Cmn { src1, src2, .. }
        | OpKind::Test { src1, src2, .. } => {
            do_v(src1, &mut n);
            do_s(src2, &mut n);
        }
        // Preserve x86 implicit-operand shapes: MULX requires `src1 == RDX`,
        // and full-width x86 MUL/IMUL (`RAX` / `RDX:RAX`) requires `src1 == RAX`.
        OpKind::MulU {
            dst_lo,
            dst_hi,
            src1,
            src2,
            width,
            ..
        }
        | OpKind::MulS {
            dst_lo,
            dst_hi,
            src1,
            src2,
            width,
            ..
        } => {
            let implicit_mulx = matches!(hint, Some(X86OpHint::Mulx)) && *src1 == x86_rdx;
            let implicit_rax = *src1 == x86_rax
                && *dst_lo == x86_rax
                && (*dst_hi == Some(x86_rdx) || *width == OpWidth::W8);
            if !implicit_mulx && !implicit_rax {
                do_v(src1, &mut n);
            }
            do_s(src2, &mut n);
        }
        // Preserve x86 implicit `RDX:RAX` / `AX` dividend contract: rewriting
        // `src1` away from `RAX` breaks W8 interpretation, standalone
        // `x86_implicit` detection, and guarded native DIV/IDIV admission.
        OpKind::DivU { src1, src2, .. } | OpKind::DivS { src1, src2, .. } => {
            if *src1 != x86_rax {
                do_v(src1, &mut n);
            }
            do_s(src2, &mut n);
        }
        OpKind::Mov { src, .. } => do_s(src, &mut n),
        // Preserve x86 `CWD`/`CDQ`/`CQO` (`RAX -> RDX`) implicit source.
        OpKind::Cwd { dst, src, .. } => {
            if !(*dst == x86_rdx && *src == x86_rax) {
                do_v(src, &mut n);
            }
        }
        OpKind::Neg { src, .. }
        | OpKind::Inc { src, .. }
        | OpKind::Dec { src, .. }
        | OpKind::Not { src, .. }
        | OpKind::Bsf { src, .. }
        | OpKind::Bsr { src, .. }
        | OpKind::Clz { src, .. }
        | OpKind::Ctz { src, .. }
        | OpKind::Popcnt { src, .. }
        | OpKind::X86Count { src, .. }
        | OpKind::Bswap { src, .. }
        | OpKind::Rbit { src, .. }
        | OpKind::ZeroExtend { src, .. }
        | OpKind::SignExtend { src, .. }
        | OpKind::Truncate { src, .. } => do_v(src, &mut n),
        OpKind::Shl { src, amount, .. }
        | OpKind::Shr { src, amount, .. }
        | OpKind::Sar { src, amount, .. }
        | OpKind::Rol { src, amount, .. }
        | OpKind::Ror { src, amount, .. }
        | OpKind::Rcl { src, amount, .. }
        | OpKind::Rcr { src, amount, .. } => {
            do_v(src, &mut n);
            do_s(amount, &mut n);
        }
        // Shld/Shrd: `dst` is read-modify-write (skip); variable counts on x86
        // require `CL` (`RCX`), so preserve `Reg(Rcx)`.
        OpKind::Shld { src, amount, .. } | OpKind::Shrd { src, amount, .. } => {
            do_v(src, &mut n);
            if !matches!(amount, SrcOperand::Reg(r) if *r == x86_rcx) {
                do_s(amount, &mut n);
            }
        }
        OpKind::X86NddDoubleShift {
            base, fill, amount, ..
        } => {
            do_v(base, &mut n);
            do_v(fill, &mut n);
            if !matches!(amount, SrcOperand::Reg(r) if *r == x86_rcx) {
                do_s(amount, &mut n);
            }
        }
        OpKind::CMove { src, .. } => do_v(src, &mut n),
        OpKind::Bt { src, index, .. }
        | OpKind::Bts { src, index, .. }
        | OpKind::Btr { src, index, .. }
        | OpKind::Btc { src, index, .. } => {
            do_v(src, &mut n);
            do_s(index, &mut n);
        }
        OpKind::Select {
            cond,
            src_true,
            src_false,
            ..
        } => {
            do_v(cond, &mut n);
            do_v(src_true, &mut n);
            do_v(src_false, &mut n);
        }
        OpKind::X86Sha32 { src1, src2, wk, .. } => {
            do_v(src1, &mut n);
            do_v(src2, &mut n);
            if let Some(wk) = wk {
                do_v(wk, &mut n);
            }
        }
        // A W64 MOV establishes scalar equality only. The string sources
        // live in separate vector storage. Keep architectural RAX/RDX
        // lengths pinned for native PCMPESTRM/I and exact source replay.
        OpKind::X86PackedStringCompare { len1, len2, .. } => {
            for length in [len1, len2].into_iter().flatten() {
                if matches!(length, VReg::Virtual(_)) {
                    do_v(length, &mut n);
                }
            }
        }
        // XGETBV, XSETBV, and CPUID expose their implicit architectural
        // operands in `source_vregs()` for liveness, but native helper ABIs
        // require those operands to remain ECX or EAX/ECX. Do not rewrite them.
        _ => {}
    }
    n += local::operands::rewrite_copied_operands(&mut op.kind, f);
    n
}

/// Copy propagation within a block.
///
/// For `mov dst, reg(src)` (a full-width register copy), later pure-source uses
/// of `dst` are rewritten to `src` until `dst` or `src` is redefined. This
/// turns the very common lifted pattern `mov vtmp, r; OP _, vtmp` into
/// `OP _, r`, letting dead-code elimination drop the now-unused copy.
///
/// Returns the number of operand rewrites performed.
pub fn copy_propagation(block: &mut SmirBlock) -> usize {
    // `copies[d] = s` means "register d currently holds the same value as s".
    let mut copies: RegisterMap<VReg> = RegisterMap::default();
    let mut count = 0;
    let mut dests = Vec::new();

    for op in &mut block.ops {
        if !copies.is_empty() {
            // 1) Rewrite pure-source uses through the copy map.
            let map = &copies;
            count += rewrite_pure_src_vregs(op, &|v| map.get(v).copied().unwrap_or(v));

            // 2) Invalidate copies killed by this op's destinations.
            dests.clear();
            op.kind.append_dests(&mut dests);
            for &dest in &dests {
                copies.remove(dest);
            }
            copies.retain(|source| !dests.contains(source));
        }

        // 3) Record a new register copy. ONLY W64 moves give full-register
        //    equality (`rcx == rax`); a W32 `mov ecx, eax` yields
        //    `ecx == zero_extend(low32(eax))`, which is not equal to `eax` when
        //    its upper bits are set, so substituting it into a 64-bit use would
        //    be wrong. Restrict to W64 to stay correct regardless of use width.
        if let OpKind::Mov {
            dst,
            src: SrcOperand::Reg(s),
            width: OpWidth::W64,
        } = &op.kind
        {
            // The EVEX sequences of the x86-64 lowerer name the opmask in the
            // place of its copy. A temporary belongs to one instruction, so
            // that a state restore cannot come between the two.
            let is_opmask_copy = matches!(
                (dst, s),
                (VReg::Virtual(_), VReg::Arch(ArchReg::X86(X86Reg::K(_))))
            );
            let is_plain_copy = holds_plain_value(*dst) && holds_plain_value(*s);
            // Every exit observes an architectural register, so its write
            // stays. A temporary that takes its place in later operations would
            // have to stay as well, for example the written-back address in
            // `stp x29, x30, [sp, #-32]!` and `mov x29, sp`. Temporaries of
            // RISC-V instructions may outlive them.
            let prolongs_temporary = matches!(s, VReg::Virtual(_))
                && matches!(dst, VReg::Arch(register) if !matches!(register, ArchReg::RiscV(_)));
            if dst != s && (is_plain_copy || is_opmask_copy) && !prolongs_temporary {
                copies.insert(*dst, *s);
            }
        }
    }

    count
}
