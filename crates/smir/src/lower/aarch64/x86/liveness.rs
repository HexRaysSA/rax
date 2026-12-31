//! Flag liveness of a region and the operation order within an instruction.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::mem::discriminant;

use crate::ir::flags::{FlagState, FlagUpdate};
use crate::ir::ops::{OpKind, SmirOp, X86AdxKind, X86CacheControlKind};
use crate::ir::types::{Address, BlockId, DispSize, OpWidth, SrcOperand, VReg, VirtualId};
use crate::ir::{SmirBlock, SmirFunction, Terminator};

use super::memory::{ReadModifyWrite, find_read_modify_write};
use super::page_loops::PageCopies;
use super::state::{AF, ALL, CF, NZCV, OF, guest_gpr};
use super::{X86A64RegionOptions, control};

/// Operations of one instruction in the form in which they are emitted.
pub(super) struct Plan<'f> {
    pub ops: Cow<'f, [SmirOp]>,
    pub read_modify_write: Option<ReadModifyWrite>,
    /// The operations that can leave the instruction early.
    exits: Vec<bool>,
}

/// Whether an operation can end or restart its instruction. Everything that is
/// not known to complete unconditionally can.
pub(super) fn may_exit(kind: &OpKind) -> bool {
    !matches!(
        kind,
        OpKind::Add { .. }
            | OpKind::Sub { .. }
            | OpKind::Adc { .. }
            | OpKind::Sbb { .. }
            | OpKind::Neg { .. }
            | OpKind::Inc { .. }
            | OpKind::Dec { .. }
            | OpKind::Cmp { .. }
            | OpKind::MulU { .. }
            | OpKind::MulS { .. }
            | OpKind::And { .. }
            | OpKind::Or { .. }
            | OpKind::Xor { .. }
            | OpKind::Not { .. }
            | OpKind::Test { .. }
            | OpKind::AndNot { .. }
            | OpKind::Shl { .. }
            | OpKind::Shr { .. }
            | OpKind::Sar { .. }
            | OpKind::Shld { .. }
            | OpKind::Shrd { .. }
            | OpKind::X86NddDoubleShift { .. }
            | OpKind::Rol { .. }
            | OpKind::Ror { .. }
            | OpKind::Rcl { .. }
            | OpKind::Rcr { .. }
            | OpKind::Crc32C { .. }
            | OpKind::Bt { .. }
            | OpKind::Bts { .. }
            | OpKind::Btr { .. }
            | OpKind::Btc { .. }
            | OpKind::Bsf { .. }
            | OpKind::Bsr { .. }
            | OpKind::Bextr { .. }
            | OpKind::Bzhi { .. }
            | OpKind::X86Bls { .. }
            | OpKind::X86Tbm { .. }
            | OpKind::X86Adx { .. }
            | OpKind::Pdep { .. }
            | OpKind::Pext { .. }
            | OpKind::X86Count { .. }
            | OpKind::Bswap { .. }
            | OpKind::Bfi { .. }
            | OpKind::Mov { .. }
            | OpKind::CMove { .. }
            | OpKind::Select { .. }
            | OpKind::SetCC { .. }
            | OpKind::TestCondition { .. }
            | OpKind::ZeroExtend { .. }
            | OpKind::SignExtend { .. }
            | OpKind::Truncate { .. }
            | OpKind::Cwd { .. }
            | OpKind::Lea { .. }
            | OpKind::X86Lea { .. }
            | OpKind::Xchg { .. }
            | OpKind::X86Xadd(..)
            | OpKind::X86Cmpxchg(..)
            | OpKind::ReadFlags { .. }
            | OpKind::WriteFlags { .. }
            | OpKind::SetCF { .. }
            | OpKind::CmcCF
            | OpKind::SetDF { .. }
            | OpKind::Fence { .. }
            | OpKind::X86XTest
            | OpKind::X86ReadPid { .. }
            | OpKind::X86CacheControl {
                kind: X86CacheControlKind::Cldemote,
                ..
            }
            | OpKind::X86RequireApx
            | OpKind::X86RequireTbm
            | OpKind::Nop
    )
}

pub(super) fn is_ordinary_access(kind: &OpKind) -> bool {
    matches!(kind, OpKind::Load { .. } | OpKind::Store { .. })
}

/// Operations that complete although [`may_exit`] is true for them.
#[derive(Default)]
pub(super) struct Completing<'f> {
    /// The fast copies of loops. An access that uses a translation from the guard
    /// of its loop can neither miss nor fault.
    pub pages: Option<&'f PageCopies>,
    /// Vector instructions without cold code that leaves them.
    pub vectors: HashSet<BlockId>,
}

impl Completing<'_> {
    fn contains(&self, block: BlockId, kind: &OpKind) -> bool {
        self.vectors.contains(&block)
            || is_ordinary_access(kind)
                && self.pages.is_some_and(|pages| pages.pin(block).is_some())
    }
}

/// Flags whose old values an operation that completes needs.
fn flags_read(kind: &OpKind) -> u8 {
    match kind {
        OpKind::Adc { .. } | OpKind::Sbb { .. } | OpKind::CmcCF => CF,
        OpKind::Rcl { .. } | OpKind::Rcr { .. } => CF,
        OpKind::X86Adx { kind, .. } => match kind {
            X86AdxKind::Adcx => CF,
            X86AdxKind::Adox => OF,
        },
        OpKind::CMove { cond, .. }
        | OpKind::SetCC { cond, .. }
        | OpKind::TestCondition { cond, .. } => FlagState::required_flags(*cond).0,
        OpKind::ReadFlags { .. } | OpKind::WriteFlags { .. } => ALL,
        kind if may_exit(kind) => kind.flags_read().0 & ALL,
        _ => 0,
    }
}

/// Shift count after masking, if it is an immediate.
pub(super) fn immediate_count(amount: &SrcOperand, width: OpWidth) -> Option<u32> {
    let (SrcOperand::Imm(value) | SrcOperand::Imm64(value)) = amount else {
        return None;
    };
    let mask = if width == OpWidth::W64 { 63 } else { 31 };
    Some(*value as u32 & mask)
}

/// Flags that an operation defines whatever its operands are.
fn flags_defined(kind: &OpKind) -> u8 {
    let set = |flags: &FlagUpdate| flags.as_set().0;
    match kind {
        OpKind::Add { flags, .. }
        | OpKind::Sub { flags, .. }
        | OpKind::Adc { flags, .. }
        | OpKind::Sbb { flags, .. }
        | OpKind::Neg { flags, .. }
        | OpKind::And { flags, .. }
        | OpKind::Or { flags, .. }
        | OpKind::Xor { flags, .. } => set(flags),
        OpKind::AndNot { flags, .. } => set(flags) & NZCV,
        OpKind::Inc { flags, .. } | OpKind::Dec { flags, .. } => set(flags) & !CF,
        OpKind::Cmp { .. } | OpKind::Test { .. } | OpKind::X86XTest => ALL,
        // The other flags are undefined and keep their values.
        OpKind::MulU { flags, .. } | OpKind::MulS { flags, .. } => set(flags) & (CF | OF),
        OpKind::Shl {
            amount,
            width,
            flags,
            ..
        }
        | OpKind::Shr {
            amount,
            width,
            flags,
            ..
        }
        | OpKind::Sar {
            amount,
            width,
            flags,
            ..
        } if immediate_count(amount, *width).is_some_and(|count| count != 0) => set(flags) & !AF,
        OpKind::Bt { .. }
        | OpKind::Bts { .. }
        | OpKind::Btr { .. }
        | OpKind::Btc { .. }
        | OpKind::SetCF { .. } => CF,
        kind if may_exit(kind) => kind.flags_must_write().0 & ALL,
        _ => 0,
    }
}

/// Whether an operation can change a status flag.
fn writes_flags(kind: &OpKind) -> bool {
    match kind {
        OpKind::Cmp { .. }
        | OpKind::Test { .. }
        | OpKind::Bt { .. }
        | OpKind::Bts { .. }
        | OpKind::Btr { .. }
        | OpKind::Btc { .. }
        | OpKind::WriteFlags { .. }
        | OpKind::SetCF { .. }
        | OpKind::SetDF { .. }
        | OpKind::X86XTest
        | OpKind::X86WaitPkg(_)
        | OpKind::CmcCF => true,
        OpKind::Bsf { flags, .. }
        | OpKind::Bsr { flags, .. }
        | OpKind::Bextr { flags, .. }
        | OpKind::Bzhi { flags, .. }
        | OpKind::X86Bls { flags, .. }
        | OpKind::X86Tbm { flags, .. }
        | OpKind::X86Adx { flags, .. }
        | OpKind::X86Count { flags, .. }
        | OpKind::MulU { flags, .. }
        | OpKind::MulS { flags, .. }
        | OpKind::AndNot { flags, .. }
        | OpKind::X86NddDoubleShift { flags, .. } => flags.updates_any(),
        OpKind::X86Xadd(op) => op.flags.updates_any(),
        OpKind::X86Cmpxchg(op) => op.flags.updates_any(),
        kind => {
            destination_and_flags(&mut kind.clone()).is_some_and(|(_, flags)| flags.updates_any())
        }
    }
}

/// Registers that a store needs in addition to its address.
fn stored_registers(kind: &OpKind) -> Vec<VReg> {
    match kind {
        OpKind::Store { src, .. } => vec![*src],
        OpKind::PredStore {
            src: SrcOperand::Reg(src),
            cond,
            ..
        } => vec![*src, *cond],
        OpKind::PredStore { cond, .. } => vec![*cond],
        kind => kind.source_vregs(),
    }
}

fn virtual_id(reg: VReg) -> Option<VirtualId> {
    match reg {
        VReg::Virtual(id) => Some(id),
        _ => None,
    }
}

impl Plan<'_> {
    /// Index of the last operation that can leave the instruction early.
    pub(super) fn last_exit(&self) -> Option<usize> {
        self.exits.iter().rposition(|can_leave| *can_leave)
    }

    /// Whether the store of a read-modify-write access is at `index`. The load
    /// has already checked the address for it.
    pub(super) fn is_merged_store(&self, index: usize) -> bool {
        self.read_modify_write
            .is_some_and(|access| access.store == index)
    }

    /// Index of the last operation that names each register. The terminator
    /// counts as the operation behind the last one.
    pub(super) fn last_uses(&self, block: &SmirBlock) -> HashMap<VReg, usize> {
        let mut last_uses = HashMap::new();
        for (index, op) in self.ops.iter().enumerate() {
            let registers = if self.is_merged_store(index) {
                stored_registers(&op.kind)
            } else {
                let mut registers = op.kind.source_vregs();
                registers.extend(op.kind.dests());
                registers
            };
            last_uses.extend(registers.into_iter().map(|register| (register, index)));
        }
        let read_at_end = control::terminator_registers(block);
        last_uses.extend(
            read_at_end
                .into_iter()
                .map(|register| (register, self.ops.len())),
        );
        last_uses
    }

    /// Whether nothing that the interpreter could observe has changed when an
    /// operation leaves the instruction. Writes to guest registers may precede
    /// such an operation, because they wait in temporaries.
    pub(super) fn is_restartable(&self) -> bool {
        let checked = self.last_exit().unwrap_or(0);
        !self.ops[..checked]
            .iter()
            .any(|op| writes_flags(&op.kind) || op.kind.writes_memory())
    }

    /// Flags that are live before each operation, followed by `live_out`.
    pub(super) fn live_around_ops(&self, live_out: u8) -> Vec<u8> {
        let mut live = vec![live_out; self.ops.len() + 1];
        for (index, op) in self.ops.iter().enumerate().rev() {
            // An exit needs all of them.
            let read = if self.exits[index] {
                ALL
            } else {
                flags_read(&op.kind)
            };
            live[index] = (live[index + 1] & !flags_defined(&op.kind)) | read;
        }
        live
    }
}

/// Flags that must have their architectural values when a block is reached
/// from `source`.
fn live_at_edge(
    source: &SmirBlock,
    target: BlockId,
    function: &SmirFunction,
    live_in: &HashMap<BlockId, u8>,
    options: &X86A64RegionOptions,
) -> u8 {
    if options.exits.contains_key(&target) {
        return ALL;
    }
    match function.get_block(target) {
        // Every backward edge can leave the region.
        Some(block) if block.guest_pc <= source.guest_pc => ALL,
        Some(_) => live_in.get(&target).copied().unwrap_or(ALL),
        None => ALL,
    }
}

/// Flags that are live behind the operations of a block.
pub(super) fn live_out(
    block: &SmirBlock,
    function: &SmirFunction,
    live_in: &HashMap<BlockId, u8>,
    options: &X86A64RegionOptions,
) -> u8 {
    let edge = |target| live_at_edge(block, target, function, live_in, options);
    match &block.terminator {
        Terminator::Branch { target } => edge(*target),
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => edge(*true_target) | edge(*false_target),
        _ => ALL,
    }
}

/// Flags that are live at the head of each block. Blocks in `callouts` run
/// through the interpreter, which can observe all flags.
///
/// Backward edges count as reads of all flags, so one pass in descending
/// address order suffices.
pub(super) fn live_in(
    function: &SmirFunction,
    options: &X86A64RegionOptions,
    callouts: &HashSet<BlockId>,
    completing: &Completing<'_>,
) -> HashMap<BlockId, u8> {
    let mut blocks: Vec<&SmirBlock> = function.blocks.iter().collect();
    blocks.sort_by_key(|block| std::cmp::Reverse(block.guest_pc));
    let mut result = HashMap::with_capacity(blocks.len());
    for block in blocks {
        let live = if options.exits.contains_key(&block.id) || callouts.contains(&block.id) {
            ALL
        } else {
            let out = live_out(block, function, &result, options);
            plan(block, completing).live_around_ops(out)[0]
        };
        result.insert(block.id, live);
    }
    result
}

/// Decide in which form the operations of a block are emitted.
pub(super) fn plan<'f>(block: &'f SmirBlock, completing: &Completing<'_>) -> Plan<'f> {
    let mut ops = Cow::Borrowed(&block.ops[..]);
    if let Some(insertion) = high_byte_insertion(&ops) {
        let start = ops.len() - 4;
        let ops = ops.to_mut();
        ops.truncate(start);
        ops.push(insertion);
    }
    store_before_decrement(&mut ops);
    let mut index = 0;
    while index < ops.len() {
        match forward_copy(block, &ops, index) {
            Some(forwarded) => ops = Cow::Owned(forwarded),
            None => index += 1,
        }
    }
    let read_modify_write = find_read_modify_write(&ops, may_exit);
    if let Some(access) = read_modify_write {
        merge_flag_recomputation(&mut ops, access);
        select_on_comparison(&mut ops, access);
    }
    let can_leave = |(index, op): (usize, &SmirOp)| {
        let merged_store = read_modify_write.is_some_and(|access| access.store == index);
        !merged_store && may_exit(&op.kind) && !completing.contains(block.id, &op.kind)
    };
    let exits = ops.iter().enumerate().map(can_leave).collect();
    Plan {
        ops,
        read_modify_write,
        exits,
    }
}

/// PUSH decrements RSP in front of its store, which can fault. Let the store use
/// the old value, so that the new one does not wait for it in a temporary.
fn store_before_decrement(ops: &mut Cow<'_, [SmirOp]>) {
    let [.., decrement, store] = &ops[..] else {
        return;
    };
    let (
        &OpKind::Sub {
            dst: pointer,
            src1: old,
            src2: SrcOperand::Imm(distance),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        &OpKind::Store {
            src,
            ref addr,
            width,
        },
    ) = (&decrement.kind, &store.kind)
    else {
        return;
    };
    let offset = match addr {
        Address::Direct(base) if *base == pointer => 0,
        Address::BaseOffset { base, offset, .. } if *base == pointer => *offset,
        _ => return,
    };
    if old != pointer || src == pointer {
        return;
    }
    let addr = Address::BaseOffset {
        base: pointer,
        offset: offset.wrapping_sub(distance),
        disp_size: DispSize::Auto,
    };
    let mut store = store.clone();
    store.kind = OpKind::Store { src, addr, width };
    let decrement = decrement.clone();
    let first = ops.len() - 2;
    let ops = ops.to_mut();
    ops.truncate(first);
    ops.extend([store, decrement]);
}

/// Let the readers of the copy that the operation at `index` makes read its
/// source instead, so that the copy occupies no host register. Returns the
/// operations without the copy.
fn forward_copy(block: &SmirBlock, ops: &[SmirOp], index: usize) -> Option<Vec<SmirOp>> {
    let OpKind::Mov {
        dst: copy,
        src: SrcOperand::Reg(source),
        width,
    } = ops[index].kind
    else {
        return None;
    };
    let has_host_register = virtual_id(source).is_some() || guest_gpr(source).is_some();
    if virtual_id(copy).is_none()
        || !has_host_register
        || control::terminator_registers(block).contains(&copy)
    {
        return None;
    }
    let mut rest = ops[index + 1..].to_vec();
    let mut source_is_intact = true;
    for op in &mut rest {
        if op.kind.source_vregs().contains(&copy) {
            // Bits of the source above those of the copy do not count only for
            // operations that ignore them.
            let (registers, bits) = value_operands(&mut op.kind)?;
            if !source_is_intact || bits > width.bits() {
                return None;
            }
            for register in registers.into_iter().flatten() {
                if *register == copy {
                    *register = source;
                }
            }
        }
        let written = op.kind.dests();
        if written.contains(&copy) || op.kind.source_vregs().contains(&copy) {
            return None;
        }
        source_is_intact &= !written.contains(&source);
    }
    Some([&ops[..index], &rest].concat())
}

/// Operands of which an operation reads only the lowest bits, and the number of
/// these bits.
fn value_operands(kind: &mut OpKind) -> Option<([Option<&mut VReg>; 2], u32)> {
    fn register(operand: &mut SrcOperand) -> Option<&mut VReg> {
        match operand {
            SrcOperand::Reg(register) => Some(register),
            _ => None,
        }
    }
    match kind {
        OpKind::Add {
            src1, src2, width, ..
        }
        | OpKind::Sub {
            src1, src2, width, ..
        }
        | OpKind::Adc {
            src1, src2, width, ..
        }
        | OpKind::Sbb {
            src1, src2, width, ..
        }
        | OpKind::And {
            src1, src2, width, ..
        }
        | OpKind::Or {
            src1, src2, width, ..
        }
        | OpKind::Xor {
            src1, src2, width, ..
        }
        | OpKind::Cmp { src1, src2, width } => Some(([Some(src1), register(src2)], width.bits())),
        OpKind::Select {
            src_true,
            src_false,
            width,
            ..
        } => Some(([Some(src_true), Some(src_false)], width.bits())),
        OpKind::Store { src, width, .. } | OpKind::AtomicRmw { src, width, .. } => {
            Some(([Some(src), None], width.bytes() * 8))
        }
        OpKind::Cas {
            expected,
            new_val,
            width,
            ..
        } => Some(([Some(expected), Some(new_val)], width.bytes() * 8)),
        _ => None,
    }
}

/// CMPXCHG without LOCK stores its source or the old value (Intel SDM Vol. 2A).
/// Select it with the flags of the comparison in front of the store.
fn select_on_comparison(ops: &mut Cow<'_, [SmirOp]>, access: ReadModifyWrite) {
    let [.., comparison, selection, store] = &ops[access.load + 1..=access.store] else {
        return;
    };
    let (
        &OpKind::SetCC {
            dst: matched, cond, ..
        },
        &OpKind::Select {
            dst: stored,
            cond: selector,
            src_true: replacement,
            src_false: old,
            width,
        },
        OpKind::Store {
            src: value,
            addr,
            width: memory_width,
        },
    ) = (&comparison.kind, &selection.kind, &store.kind)
    else {
        return;
    };
    let chained =
        selector == matched && *value == stored && ops[access.load].kind.dests().contains(&old);
    let matched_is_dead = ops[access.store + 1..]
        .iter()
        .all(|op| !op.kind.source_vregs().contains(&matched));
    if !chained || !matched_is_dead || virtual_id(matched).is_none() {
        return;
    }
    // The comparison is still in the flags, so its result needs no register.
    let replaced = [
        OpKind::Mov {
            dst: stored,
            src: SrcOperand::Reg(old),
            width,
        },
        OpKind::CMove {
            dst: stored,
            src: replacement,
            cond,
            width,
        },
        OpKind::Store {
            src: stored,
            addr: addr.clone(),
            width: *memory_width,
        },
    ];
    for (op, kind) in ops.to_mut()[access.store - 2..].iter_mut().zip(replaced) {
        op.kind = kind;
    }
}

/// Recognize the operations at the end of an instruction that write a byte to
/// AH, BH, CH or DH.
fn high_byte_insertion(ops: &[SmirOp]) -> Option<SmirOp> {
    let [.., low, shifted, kept, merged] = ops else {
        return None;
    };
    let (
        OpKind::And {
            dst: low_reg,
            src1: value,
            src2: SrcOperand::Imm(0xff),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Shl {
            dst: shifted_reg,
            src: shift_source,
            amount: SrcOperand::Imm(8),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::And {
            dst: kept_reg,
            src1: container,
            src2: SrcOperand::Imm(-0xff01),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
        OpKind::Or {
            dst,
            src1: merge_left,
            src2: SrcOperand::Reg(merge_right),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        },
    ) = (&low.kind, &shifted.kind, &kept.kind, &merged.kind)
    else {
        return None;
    };
    let chained = shift_source == low_reg
        && merge_left == kept_reg
        && merge_right == shifted_reg
        && container == dst
        && [low_reg, shifted_reg, kept_reg]
            .into_iter()
            .all(|reg| virtual_id(*reg).is_some());
    chained.then(|| {
        let mut insertion = merged.clone();
        insertion.kind = OpKind::Bfi {
            dst: *dst,
            dst_in: *container,
            src: *value,
            lsb: 8,
            width_bits: 8,
            op_width: OpWidth::W64,
        };
        insertion
    })
}

/// The lifter computes the value for a store and repeats the operation behind
/// the store to set the flags. Let the first one set them, because the store
/// cannot fault any more.
fn merge_flag_recomputation(ops: &mut Cow<'_, [SmirOp]>, access: ReadModifyWrite) {
    let (first, second) = (access.store - 1, access.store + 1);
    if first <= access.load || second + 1 != ops.len() {
        return;
    }
    let mut stored = ops[first].kind.clone();
    let mut repeated = ops[second].kind.clone();
    let (Some((value, value_flags)), Some((unused, repeated_flags))) = (
        destination_and_flags(&mut stored),
        destination_and_flags(&mut repeated),
    ) else {
        return;
    };
    // The repeated result is a new virtual register, and the instruction ends
    // behind it.
    if virtual_id(*unused).is_none()
        || virtual_id(*value).is_none()
        || *value_flags != FlagUpdate::None
    {
        return;
    }
    *value_flags = *repeated_flags;
    // The first operation must not have replaced an operand of the second.
    if discriminant(&stored) == discriminant(&repeated)
        && operands(&stored).is_some()
        && operands(&stored) == operands(&repeated)
        && !stored
            .dests()
            .iter()
            .any(|dst| stored.source_vregs().contains(dst))
    {
        let ops = ops.to_mut();
        ops[first].kind = stored;
        ops.truncate(second);
    }
}

/// Operands and width of the operations that the lifter repeats.
fn operands(kind: &OpKind) -> Option<(VReg, Option<&SrcOperand>, OpWidth)> {
    match kind {
        OpKind::Add {
            src1, src2, width, ..
        }
        | OpKind::Sub {
            src1, src2, width, ..
        }
        | OpKind::Adc {
            src1, src2, width, ..
        }
        | OpKind::Sbb {
            src1, src2, width, ..
        }
        | OpKind::And {
            src1, src2, width, ..
        }
        | OpKind::Or {
            src1, src2, width, ..
        }
        | OpKind::Xor {
            src1, src2, width, ..
        } => Some((*src1, Some(src2), *width)),
        OpKind::Neg { src, width, .. }
        | OpKind::Inc { src, width, .. }
        | OpKind::Dec { src, width, .. } => Some((*src, None, *width)),
        OpKind::Shl {
            src, amount, width, ..
        }
        | OpKind::Shr {
            src, amount, width, ..
        }
        | OpKind::Sar {
            src, amount, width, ..
        }
        | OpKind::Rol {
            src, amount, width, ..
        }
        | OpKind::Ror {
            src, amount, width, ..
        }
        | OpKind::Rcl {
            src, amount, width, ..
        }
        | OpKind::Rcr {
            src, amount, width, ..
        } => Some((*src, Some(amount), *width)),
        _ => None,
    }
}

/// Destination and flag update of an operation with a single result.
fn destination_and_flags(kind: &mut OpKind) -> Option<(&mut VReg, &mut FlagUpdate)> {
    match kind {
        OpKind::Add { dst, flags, .. }
        | OpKind::Sub { dst, flags, .. }
        | OpKind::Adc { dst, flags, .. }
        | OpKind::Sbb { dst, flags, .. }
        | OpKind::Neg { dst, flags, .. }
        | OpKind::Inc { dst, flags, .. }
        | OpKind::Dec { dst, flags, .. }
        | OpKind::And { dst, flags, .. }
        | OpKind::Or { dst, flags, .. }
        | OpKind::Xor { dst, flags, .. }
        | OpKind::Shl { dst, flags, .. }
        | OpKind::Shr { dst, flags, .. }
        | OpKind::Sar { dst, flags, .. }
        | OpKind::Shld { dst, flags, .. }
        | OpKind::Shrd { dst, flags, .. }
        | OpKind::Rol { dst, flags, .. }
        | OpKind::Ror { dst, flags, .. }
        | OpKind::Rcl { dst, flags, .. }
        | OpKind::Rcr { dst, flags, .. } => Some((dst, flags)),
        _ => None,
    }
}
