//! Narrow results whose other bits a later extension replaces.
//!
//! An x86 instruction with an 8-bit or 16-bit result keeps the other bits of its
//! register. The host computes the result and then inserts it, which is one more step
//! on the way to every later use. Compilers often put a MOVZX or MOVSX of the same
//! register behind such instructions, as in `xor cl, al` and `movzx ecx, cl`. It
//! replaces the bits that the first instruction kept, so that one can write 32 bits.
//!
//! The low bits of a sum, a difference and a logical operation depend only on as many
//! low bits of the operands. Of the status flags, PF and AF do so as well, and CF and
//! OF of a logical operation are zero. An instruction stays as it is while something
//! observes another flag.
//!
//! Between the two instructions, nothing may observe the register: no instruction that
//! the runtime executes, no operation that can leave its instruction, no backward edge
//! and no exit.

use std::collections::{HashMap, HashSet};

use crate::ir::ops::{OpKind, SmirOp, X86OpHint};
use crate::ir::types::{BlockId, OpWidth, VReg};
use crate::ir::{SmirBlock, SmirFunction, Terminator};

use super::liveness::may_exit;
use super::state::{AF, CF, OF, PF, guest_gpr};
use super::{X86A64RegionOptions, liveness};

/// Instructions between a narrow result and its extension.
const DISTANCE: usize = 4;

/// The blocks whose instruction can write 32 bits instead of 8 or 16. `live_in` has the
/// flags that are live at the head of each block, and `callouts` the blocks that the
/// runtime executes.
pub(super) fn wide_results(
    function: &SmirFunction,
    options: &X86A64RegionOptions,
    callouts: &HashSet<BlockId>,
    live_in: &HashMap<BlockId, u8>,
) -> HashSet<BlockId> {
    let is_native = |id: &BlockId| !callouts.contains(id) && !options.exits.contains_key(id);
    let can_be_wide = |block: &&SmirBlock| {
        let Some((register, width)) = narrow_result(block) else {
            return false;
        };
        let kind = &block.ops[0].kind;
        let live = liveness::live_out(block, function, live_in, options);
        let observed = live & kind.flags_written().0;
        observed & !flags_of_low_bits(kind) == 0
            && is_extended(function, block, register, width, is_native)
    };
    let blocks = function.blocks.iter().filter(|block| is_native(&block.id));
    blocks.filter(can_be_wide).map(|block| block.id).collect()
}

/// Let the only operation of `ops`, for which [`wide_results`] has the block, write 32
/// bits.
pub(super) fn widen(ops: &mut [SmirOp]) {
    if let [op] = ops
        && let Some((_, width)) = low_bits_operation(&mut op.kind)
    {
        *width = OpWidth::W32;
    }
}

/// Destination and width of an operation whose low result bits depend only on as many
/// low bits of its operands.
fn low_bits_operation(kind: &mut OpKind) -> Option<(VReg, &mut OpWidth)> {
    match kind {
        OpKind::Add { dst, width, .. }
        | OpKind::Sub { dst, width, .. }
        | OpKind::And { dst, width, .. }
        | OpKind::Or { dst, width, .. }
        | OpKind::Xor { dst, width, .. }
        | OpKind::Not { dst, width, .. }
        | OpKind::Neg { dst, width, .. }
        | OpKind::Mov { dst, width, .. } => Some((*dst, width)),
        _ => None,
    }
}

/// The flags that such an operation sets to the same values at every width.
fn flags_of_low_bits(kind: &OpKind) -> u8 {
    match kind {
        OpKind::And { .. } | OpKind::Or { .. } | OpKind::Xor { .. } => PF | AF | CF | OF,
        _ => PF | AF,
    }
}

/// Whether the operands of an operation are where it says. AH, CH, DH and BH are not.
fn has_plain_operands(op: &SmirOp) -> bool {
    !matches!(op.x86_hint, Some(X86OpHint::LegacyHighByteReg))
}

/// Destination and width of the narrow result of an instruction that has a wide form.
fn narrow_result(block: &SmirBlock) -> Option<(VReg, OpWidth)> {
    let [op] = &block.ops[..] else {
        return None;
    };
    let (register, width) = low_bits_operation(&mut op.kind.clone()).map(|(r, w)| (r, *w))?;
    let is_narrow = matches!(width, OpWidth::W8 | OpWidth::W16);
    (is_narrow && has_plain_operands(op) && guest_gpr(register).is_some())
        .then_some((register, width))
}

/// Whether an instruction behind `block` replaces the bits of `register` above `width`
/// before anything reads them.
fn is_extended(
    function: &SmirFunction,
    block: &SmirBlock,
    register: VReg,
    width: OpWidth,
    is_native: impl Fn(&BlockId) -> bool,
) -> bool {
    let mut block = block;
    for _ in 0..DISTANCE {
        let Terminator::Branch { target } = &block.terminator else {
            return false;
        };
        let Some(next) = function.get_block(*target).filter(|next| {
            is_native(&next.id) && next.phis.is_empty() && next.guest_pc > block.guest_pc
        }) else {
            return false;
        };
        for op in &next.ops {
            match effect_on(op, register, width) {
                Effect::None => {}
                Effect::Replaces => return true,
                Effect::Observes => return false,
            }
        }
        block = next;
    }
    false
}

enum Effect {
    /// The bits above the narrow result stay where they are, unread.
    None,
    Replaces,
    Observes,
}

/// What `op` does with the bits of `register` above `width`.
fn effect_on(op: &SmirOp, register: VReg, width: OpWidth) -> Effect {
    if may_exit(&op.kind) || !has_plain_operands(op) {
        return Effect::Observes;
    }
    let is_source = op.kind.source_vregs().contains(&register);
    let is_result = op.kind.dests().contains(&register);
    let mut kind = op.kind.clone();
    let width_of_low_bits = match &mut kind {
        OpKind::Cmp { width, .. } | OpKind::Test { width, .. } => Some(width),
        kind => low_bits_operation(kind).map(|(_, width)| width),
    };
    if width_of_low_bits.is_some_and(|operand| operand.bits() <= width.bits()) {
        return Effect::None;
    }
    match &op.kind {
        OpKind::ZeroExtend {
            from_width,
            to_width,
            ..
        }
        | OpKind::SignExtend {
            from_width,
            to_width,
            ..
        } => {
            if is_source && from_width.bits() > width.bits() {
                Effect::Observes
            } else if !is_result {
                Effect::None
            } else if to_width.bits() >= 32 {
                Effect::Replaces
            } else {
                Effect::Observes
            }
        }
        _ if is_source || is_result => Effect::Observes,
        _ => Effect::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::types::OpWidth::{W8, W16, W32, W64};
    use crate::ir::types::{
        Address, ArchReg, Condition, FunctionId, MemWidth, OpId, SignExtend, SrcOperand, X86Reg,
    };

    const RAX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rax));
    const RCX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rcx));
    const RDX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rdx));

    const NONE: [u32; 0] = [];

    fn xor(dst: VReg, src: VReg, width: OpWidth, flags: FlagUpdate) -> OpKind {
        OpKind::Xor {
            dst,
            src1: dst,
            src2: SrcOperand::Reg(src),
            width,
            flags,
        }
    }

    fn sum(dst: VReg, src: VReg, width: OpWidth) -> OpKind {
        OpKind::Add {
            dst,
            src1: dst,
            src2: SrcOperand::Reg(src),
            width,
            flags: FlagUpdate::All,
        }
    }

    fn movzx(dst: VReg, src: VReg, from_width: OpWidth, to_width: OpWidth) -> OpKind {
        OpKind::ZeroExtend {
            dst,
            src,
            from_width,
            to_width,
        }
    }

    fn compare(left: VReg, right: VReg, width: OpWidth) -> OpKind {
        OpKind::Cmp {
            src1: left,
            src2: SrcOperand::Reg(right),
            width,
        }
    }

    fn setcc(cond: Condition) -> OpKind {
        OpKind::SetCC {
            dst: RDX,
            cond,
            width: W8,
        }
    }

    fn load() -> OpKind {
        OpKind::Load {
            dst: RAX,
            addr: Address::Direct(RDX),
            width: MemWidth::B4,
            sign: SignExtend::Zero,
        }
    }

    /// A region with an instruction for each of `kinds`, which ends behind them.
    fn region(kinds: &[OpKind]) -> (SmirFunction, X86A64RegionOptions) {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        for (id, kind) in (0..).zip(kinds) {
            let mut block = SmirBlock::new(BlockId(id), u64::from(id));
            let op = SmirOp::new(OpId(0), block.guest_pc, kind.clone());
            block.ops.push(op);
            let target = BlockId(id + 1);
            block.terminator = Terminator::Branch { target };
            function.add_block(block);
        }
        let end = BlockId(kinds.len() as u32);
        function.add_block(SmirBlock::new(end, u64::from(end.0)));
        let exits = [(end, u64::from(end.0))].into();
        let options = X86A64RegionOptions {
            exits,
            ..Default::default()
        };
        (function, options)
    }

    fn wide_ones(function: &SmirFunction, options: &X86A64RegionOptions) -> Vec<u32> {
        let completing = liveness::Completing::default();
        let live_in = liveness::live_in(function, options, &options.callouts, &completing);
        let wide = wide_results(function, options, &options.callouts, &live_in);
        let mut wide: Vec<u32> = wide.into_iter().map(|id| id.0).collect();
        wide.sort_unstable();
        wide
    }

    /// The instructions of `kinds` that can write 32 bits. A comparison behind them
    /// replaces all flags.
    fn wide(kinds: &[OpKind]) -> Vec<u32> {
        let (function, options) = region(&[kinds, &[compare(RAX, RDX, W32)]].concat());
        wide_ones(&function, &options)
    }

    fn quiet(width: OpWidth) -> OpKind {
        xor(RCX, RAX, width, FlagUpdate::None)
    }

    #[test]
    fn an_extension_replaces_the_other_bits() {
        for (width, read, extended) in [(W8, W8, W32), (W16, W16, W64), (W16, W8, W32)] {
            let extension = movzx(RCX, RCX, read, extended);
            assert_eq!(wide(&[quiet(width), extension]), [0], "{width:?} {read:?}");
        }
        // The extension reads bits that the narrow result does not have.
        assert_eq!(wide(&[quiet(W8), movzx(RCX, RCX, W16, W32)]), NONE);
        // The register keeps its other bits.
        assert_eq!(wide(&[quiet(W8), movzx(RAX, RCX, W8, W32)]), NONE);
        assert_eq!(wide(&[quiet(W8), movzx(RCX, RCX, W8, W16)]), NONE);
        assert_eq!(wide(&[quiet(W8)]), NONE);
        // It already has them all.
        assert_eq!(wide(&[quiet(W32), movzx(RCX, RCX, W8, W32)]), NONE);
    }

    #[test]
    fn a_widened_operation_has_32_bits() {
        let (mut function, _) = region(&[quiet(W8), quiet(W16)]);
        for block in &mut function.blocks[..2] {
            widen(&mut block.ops);
            assert!(matches!(block.ops[0].kind, OpKind::Xor { width: W32, .. }));
        }
    }

    #[test]
    fn instructions_between_the_two_read_only_low_bits() {
        let extension = movzx(RCX, RCX, W8, W32);
        for (between, is_wide) in [
            (movzx(RAX, RCX, W8, W32), true),
            (movzx(RAX, RCX, W16, W32), false),
            (compare(RAX, RCX, W8), true),
            (compare(RCX, RAX, W16), false),
            (compare(RAX, RDX, W64), true),
            (xor(RAX, RCX, W32, FlagUpdate::None), false),
            (xor(RAX, RDX, W32, FlagUpdate::None), true),
            // It can fault.
            (load(), false),
        ] {
            let kinds = [quiet(W8), between.clone(), extension.clone()];
            assert_eq!(!wide(&kinds).is_empty(), is_wide, "{between:?}");
        }
        let chain = [quiet(W8), quiet(W8), quiet(W8), extension.clone()];
        assert_eq!(wide(&chain), [0, 1, 2]);
        let long = [&vec![quiet(W8); DISTANCE + 1][..], &[extension]].concat();
        let expected: Vec<u32> = (1..=DISTANCE as u32).collect();
        assert_eq!(wide(&long), expected);
    }

    #[test]
    fn flags_that_depend_on_the_width_keep_it() {
        let extension = movzx(RCX, RCX, W8, W32);
        let with_reader = |first: OpKind, cond| wide(&[first, extension.clone(), setcc(cond)]);
        let logic = xor(RCX, RAX, W8, FlagUpdate::All);
        for (cond, of_logic, of_sum) in [
            (Condition::Eq, false, false),
            (Condition::Negative, false, false),
            (Condition::Ult, true, false),
            (Condition::Overflow, true, false),
            (Condition::Parity, true, true),
        ] {
            assert_eq!(
                !with_reader(logic.clone(), cond).is_empty(),
                of_logic,
                "{cond:?}"
            );
            let sum = sum(RCX, RAX, W8);
            assert_eq!(!with_reader(sum, cond).is_empty(), of_sum, "{cond:?}");
        }
        // The program observes all flags behind the region.
        let (function, options) = region(&[logic, extension]);
        assert_eq!(wide_ones(&function, &options), NONE);
    }

    /// The runtime, a backward edge and the end of the region can observe the register
    /// between the two instructions.
    #[test]
    fn nothing_observes_the_register_in_front_of_its_extension() {
        let kinds = [quiet(W8), movzx(RCX, RCX, W8, W32), compare(RAX, RDX, W32)];
        let (function, options) = region(&kinds);
        assert_eq!(wide_ones(&function, &options), [0]);

        for callout in [0, 1] {
            let mut options = options.clone();
            options.callouts.insert(BlockId(callout));
            assert_eq!(wide_ones(&function, &options), NONE, "callout {callout}");
        }
        let mut exit = options.clone();
        exit.exits.insert(BlockId(1), 1);
        assert_eq!(wide_ones(&function, &exit), NONE);

        let mut backward = function.clone();
        backward.blocks[1].guest_pc = 0;
        backward.blocks[0].guest_pc = 1;
        assert_eq!(wide_ones(&backward, &options), NONE);
    }

    /// MOVZX ECX, CH reads bits 15:8, and AH is not in the low bits of its register.
    #[test]
    fn high_bytes_are_not_low_bits() {
        let kinds = [quiet(W8), movzx(RCX, RCX, W8, W32), compare(RAX, RDX, W32)];
        for index in [0, 1] {
            let (mut function, options) = region(&kinds);
            function.blocks[index].ops[0].x86_hint = Some(X86OpHint::LegacyHighByteReg);
            assert_eq!(wide_ones(&function, &options), NONE, "{index}");
        }
    }
}
