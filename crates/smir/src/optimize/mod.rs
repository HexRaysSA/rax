//! SMIR optimization passes.
//!
//! This module implements optimization passes for SMIR to improve execution performance.
//! The most impactful optimization for x86 is dead flag elimination, which removes
//! flag updates that are never read.

use crate::hash::FastHashMap;
use crate::ir::SmirBlock;
use crate::ir::flags::FlagUpdate;
use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{ArchReg, OpWidth, ShiftOp, SrcOperand, VReg, X86Reg};

mod analysis;
mod cfg;
mod dead_code;
mod flags;
mod global;
mod liveness;
mod local;
mod memory;
mod pipeline;
mod redundant_loads;
mod registry;
mod vector_alignment;

#[cfg(test)]
mod tests;

pub(crate) use analysis::accesses::{AccessRun, RunAccess, access_runs, access_runs_of};
pub use cfg::{block_merging, branch_folding};
pub use dead_code::{
    dead_code_elimination, dead_code_elimination_with, dead_flag_elimination,
    dead_flag_elimination_with,
};
pub use global::layout::arrange_blocks;
pub(crate) use liveness::op_fully_defines;
pub use liveness::{flags_observed_after, flags_observed_before, terminator_reg_uses};
pub use local::{simplify_scalars, simplify_scalars_with};
pub use pipeline::{
    RegionContract, optimize_function, optimize_function_with_stats, optimize_region, pass_names,
    run_passes,
};
pub use redundant_loads::redundant_load_elimination;
pub use vector_alignment::vector_alignment_inference;

use analysis::registers::holds_plain_value;
use local::guest::Guest;
use local::is_part_of_instruction;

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

    /// Expressions folded
    pub expressions_folded: usize,

    /// Dead ops eliminated
    pub dead_ops_eliminated: usize,

    /// Strength reductions applied
    pub strength_reductions: usize,

    /// Blocks merged
    pub blocks_merged: usize,

    /// Redundant loads eliminated
    pub redundant_loads_eliminated: usize,

    /// Vector alignment hints inferred
    pub vector_alignments_inferred: usize,

    /// Copy-propagation operand rewrites
    pub copies_propagated: usize,

    /// Branch foldings / unreachable blocks removed
    pub branches_folded: usize,

    /// Operations removed because the register or the flags already held the
    /// value
    pub redundant_ops_eliminated: usize,

    /// Rewrites of the algebraic and idiom passes in `local/`
    pub local_rewrites: usize,

    /// Rewrites of the status-flag passes in `flags/`
    pub flag_rewrites: usize,

    /// Rewrites of the memory passes in `memory/`
    pub memory_rewrites: usize,

    /// Rewrites of the vector passes in `vector/`
    pub vector_rewrites: usize,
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
        self.expressions_folded += other.expressions_folded;
        self.dead_ops_eliminated += other.dead_ops_eliminated;
        self.strength_reductions += other.strength_reductions;
        self.blocks_merged += other.blocks_merged;
        self.redundant_loads_eliminated += other.redundant_loads_eliminated;
        self.vector_alignments_inferred += other.vector_alignments_inferred;
        self.copies_propagated += other.copies_propagated;
        self.branches_folded += other.branches_folded;
        self.redundant_ops_eliminated += other.redundant_ops_eliminated;
        self.local_rewrites += other.local_rewrites;
        self.flag_rewrites += other.flag_rewrites;
        self.memory_rewrites += other.memory_rewrites;
        self.vector_rewrites += other.vector_rewrites;
    }

    /// Total optimizations applied
    pub fn total(&self) -> usize {
        self.dead_flags_eliminated
            + self.constants_propagated
            + self.expressions_folded
            + self.dead_ops_eliminated
            + self.strength_reductions
            + self.blocks_merged
            + self.redundant_loads_eliminated
            + self.vector_alignments_inferred
            + self.copies_propagated
            + self.branches_folded
            + self.redundant_ops_eliminated
            + self.local_rewrites
            + self.flag_rewrites
            + self.memory_rewrites
            + self.vector_rewrites
    }
}

// ============================================================================
// Constant Propagation
// ============================================================================

/// Registers with a known value. Registers that change without a write to
/// their name are never recorded.
#[derive(Default)]
struct KnownConstants(FastHashMap<VReg, i64>);

impl KnownConstants {
    fn get(&self, register: &VReg) -> Option<&i64> {
        self.0.get(register)
    }

    fn insert(&mut self, register: VReg, value: i64) {
        if holds_plain_value(register) {
            self.0.insert(register, value);
        }
    }

    fn remove(&mut self, register: &VReg) {
        self.0.remove(register);
    }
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

    let masks_narrow_counts = matches!(Guest::of_block(block), Guest::X86 | Guest::Ebpf);

    for op in &mut block.ops {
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
                // SMIR shifts retain a six-bit count. Counts at or above the
                // operand width saturate the result, which is observable for
                // AArch32 LSR/ASR #32. Only x86 and eBPF shifts below 64 bits
                // mask the count to five bits, so a longer one stays.
                let folded = if let (Some(&v), SrcOperand::Imm(a)) = (constants.get(src), &*amount)
                    && (*width == OpWidth::W64 || *a & 0x20 == 0 || !masks_narrow_counts)
                {
                    let cnt = (*a as u64) & 0x3f;
                    let base = (v as u64) & width.mask();
                    let r = if cnt >= u64::from(width.bits()) {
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
                for dst in op.kind.dests() {
                    constants.remove(&dst);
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
// Constant Folding
// ============================================================================

/// Fold constant expressions at compile time.
///
/// Evaluates operations where all operands are constants and replaces them
/// with simple moves.
///
/// Returns the number of expressions folded.
pub fn constant_folding(block: &mut SmirBlock) -> usize {
    let mut folded = 0;

    for i in 0..block.ops.len() {
        // Rewrites that turn a flag-setting op into a flag-less `Mov` are only
        // legal when the op's flags are dead (`FlagUpdate::None`, established by
        // `dead_flag_elimination`). Shift-by-0 is exempt: x86 leaves flags
        // untouched on a zero count, so the `Mov` is flag-equivalent regardless.
        let new_kind = match &block.ops[i].kind {
            // The operand of an Arm conditional select keeps its form.
            OpKind::Add {
                dst: VReg::Virtual(_),
                src2: SrcOperand::Imm(1),
                ..
            } if is_part_of_instruction(&block.ops[i..])
                && Guest::of_block(block) == Guest::Arm =>
            {
                None
            }

            // Add with two immediates
            OpKind::Add {
                dst,
                src1,
                src2: SrcOperand::Imm(v2),
                width,
                flags,
            } if matches!(src1, VReg::Imm(..)) && matches!(flags, FlagUpdate::None) => {
                if let VReg::Imm(v1) = src1 {
                    let result = ((*v1 as u64).wrapping_add(*v2 as u64)) & width.mask();
                    Some(OpKind::Mov {
                        dst: *dst,
                        src: SrcOperand::Imm(result as i64),
                        width: *width,
                    })
                } else {
                    None
                }
            }

            // Sub with two immediates
            OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(v2),
                width,
                flags,
            } if matches!(src1, VReg::Imm(..)) && matches!(flags, FlagUpdate::None) => {
                if let VReg::Imm(v1) = src1 {
                    let result = ((*v1 as u64).wrapping_sub(*v2 as u64)) & width.mask();
                    Some(OpKind::Mov {
                        dst: *dst,
                        src: SrcOperand::Imm(result as i64),
                        width: *width,
                    })
                } else {
                    None
                }
            }

            // And with zero -> 0
            OpKind::And {
                dst,
                src2: SrcOperand::Imm(0),
                width,
                flags,
                ..
            } if matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Imm(0),
                width: *width,
            }),

            // And with -1 (all bits) -> mov src1
            OpKind::And {
                dst,
                src1,
                src2: SrcOperand::Imm(-1),
                width,
                flags,
            } if matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src1),
                width: *width,
            }),

            // Or with zero -> mov src1
            OpKind::Or {
                dst,
                src1,
                src2: SrcOperand::Imm(0),
                width,
                flags,
            } if matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src1),
                width: *width,
            }),

            // Xor with zero -> mov src1
            OpKind::Xor {
                dst,
                src1,
                src2: SrcOperand::Imm(0),
                width,
                flags,
            } if matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src1),
                width: *width,
            }),

            // Xor of same register -> 0
            OpKind::Xor {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width,
                flags,
            } if src1 == src2 && matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Imm(0),
                width: *width,
            }),

            // Sub of same register -> 0
            OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width,
                flags,
            } if src1 == src2 && matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Imm(0),
                width: *width,
            }),

            // And/Or of a register with itself -> mov src1 (idempotent).
            OpKind::And {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width,
                flags,
            }
            | OpKind::Or {
                dst,
                src1,
                src2: SrcOperand::Reg(src2),
                width,
                flags,
            } if src1 == src2 && matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src1),
                width: *width,
            }),

            // Byte multiplies write a 16-bit product, so they stay.
            OpKind::MulU {
                width: OpWidth::W8, ..
            }
            | OpKind::MulS {
                width: OpWidth::W8, ..
            } => None,

            // Multiply by 1 -> mov src1 (no high half, flags dead).
            OpKind::MulU {
                dst_lo,
                dst_hi: None,
                src1,
                src2: SrcOperand::Imm(1),
                width,
                flags: FlagUpdate::None,
            }
            | OpKind::MulS {
                dst_lo,
                dst_hi: None,
                src1,
                src2: SrcOperand::Imm(1),
                width,
                flags: FlagUpdate::None,
            } => Some(OpKind::Mov {
                dst: *dst_lo,
                src: SrcOperand::Reg(*src1),
                width: *width,
            }),

            // Multiply by 0 -> mov 0 (no high half, flags dead).
            OpKind::MulU {
                dst_lo,
                dst_hi: None,
                src2: SrcOperand::Imm(0),
                width,
                flags: FlagUpdate::None,
                ..
            }
            | OpKind::MulS {
                dst_lo,
                dst_hi: None,
                src2: SrcOperand::Imm(0),
                width,
                flags: FlagUpdate::None,
                ..
            } => Some(OpKind::Mov {
                dst: *dst_lo,
                src: SrcOperand::Imm(0),
                width: *width,
            }),

            // Shift by zero -> mov src (flags untouched on x86 zero count).
            OpKind::Shl {
                dst,
                src,
                amount: SrcOperand::Imm(0),
                width,
                ..
            }
            | OpKind::Shr {
                dst,
                src,
                amount: SrcOperand::Imm(0),
                width,
                ..
            }
            | OpKind::Sar {
                dst,
                src,
                amount: SrcOperand::Imm(0),
                width,
                ..
            } => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src),
                width: *width,
            }),

            // Add zero -> mov src1
            OpKind::Add {
                dst,
                src1,
                src2: SrcOperand::Imm(0),
                width,
                flags,
            } if matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src1),
                width: *width,
            }),

            // Sub zero -> mov src1
            OpKind::Sub {
                dst,
                src1,
                src2: SrcOperand::Imm(0),
                width,
                flags,
            } if matches!(flags, FlagUpdate::None) => Some(OpKind::Mov {
                dst: *dst,
                src: SrcOperand::Reg(*src1),
                width: *width,
            }),

            _ => None,
        };

        if let Some(new_kind) = new_kind {
            let op = &mut block.ops[i];
            // The hint of the SAL alias /6 also covers the move that a count of
            // zero leaves. No other hint describes the replacement.
            let is_alias_without_shift = matches!(op.x86_hint, Some(X86OpHint::ShiftGroup6))
                && matches!(
                    new_kind,
                    OpKind::Mov { dst, src: SrcOperand::Reg(src), .. } if dst == src
                );
            op.kind = new_kind;
            if !is_alias_without_shift {
                op.x86_hint = None;
            }
            folded += 1;
        }
    }

    folded
}

// ============================================================================
// Strength Reduction
// ============================================================================

/// Shift count that multiplies by `value`, when the operand bits of `width` in
/// `value` are a power of two.
fn power_of_two(value: i64, width: OpWidth) -> Option<i64> {
    let operand = value as u64 & width.mask();
    operand
        .is_power_of_two()
        .then(|| i64::from(operand.trailing_zeros()))
}

/// Strength reduction transformations.
///
/// Replaces expensive operations with cheaper equivalents:
/// - Multiply by power of 2 -> shift left
/// - Unsigned divide by power of 2 -> shift right
///
/// Returns the number of reductions applied.
pub fn strength_reduction(block: &mut SmirBlock) -> usize {
    let mut reductions = 0;

    for op in &mut block.ops {
        let new_kind = match &op.kind {
            // Byte multiplies write a 16-bit product, so they stay.
            OpKind::MulU {
                width: OpWidth::W8, ..
            }
            | OpKind::MulS {
                width: OpWidth::W8, ..
            } => None,

            // Multiply by power of 2 -> shift. Only legal when there is no
            // high-half result to produce (`dst_hi == None`) and the multiply's
            // flags are dead (a shift's CF/OF differ from MUL/IMUL's), which
            // `dead_flag_elimination` establishes as `FlagUpdate::None`.
            OpKind::MulU {
                dst_lo,
                dst_hi: None,
                src1,
                src2: SrcOperand::Imm(imm),
                width,
                flags: FlagUpdate::None,
            }
            | OpKind::MulS {
                dst_lo,
                dst_hi: None,
                src1,
                src2: SrcOperand::Imm(imm),
                width,
                flags: FlagUpdate::None,
            } => power_of_two(*imm, *width).map(|shift| OpKind::Shl {
                dst: *dst_lo,
                src: *src1,
                amount: SrcOperand::Imm(shift),
                width: *width,
                flags: FlagUpdate::None,
            }),

            // Unsigned divide by power of 2 -> shift right. Only legal when the
            // remainder is not needed (`rem == None`); the quotient of an
            // unsigned divide by 2^k is exactly `src >> k`.
            OpKind::DivU {
                quot,
                rem: None,
                src1,
                src2: SrcOperand::Imm(imm),
                width,
                flags: FlagUpdate::None,
            } => power_of_two(*imm, *width).map(|shift| OpKind::Shr {
                dst: *quot,
                src: *src1,
                amount: SrcOperand::Imm(shift),
                width: *width,
                flags: FlagUpdate::None,
            }),

            _ => None,
        };

        if let Some(new_kind) = new_kind {
            op.kind = new_kind;
            op.x86_hint = None;
            reductions += 1;
        }
    }

    reductions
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
    let mut copies: FastHashMap<VReg, VReg> = FastHashMap::default();
    let mut count = 0;

    for op in &mut block.ops {
        // 1) Rewrite pure-source uses through the copy map.
        if !copies.is_empty() {
            let map = &copies;
            count += rewrite_pure_src_vregs(op, &|v| map.get(&v).copied().unwrap_or(v));
        }

        // 2) Invalidate copies killed by this op's destinations.
        let dests = op.kind.dests();
        if !dests.is_empty() {
            for d in &dests {
                copies.remove(d);
            }
            copies.retain(|_, val| !dests.contains(val));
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
            if dst != s && (is_plain_copy || is_opmask_copy) {
                copies.insert(*dst, *s);
            }
        }
    }

    count
}
