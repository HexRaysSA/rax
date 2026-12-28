//! Consistency checks of SMIR functions for tests and debug builds.
//!
//! [`validate`] checks what every function must satisfy. [`FunctionShape`]
//! records what a transformation must keep and checks the transformed function
//! against it. The optimizer runs the second check after every pass in builds
//! with debug assertions, and the random-program tests run it in every build.
//!
//! The checks find broken structure, not wrong values: comparing the
//! interpretation of both functions is the job of the tests.

use std::collections::{HashMap, HashSet};
use std::mem::{Discriminant, discriminant};

use super::CallTarget;
use super::ops::{OpKind, X86OpHint, contract};
use super::types::{ArchReg, ArmReg, EbpfReg, HexagonReg, RiscVReg, SourceArch, X86Reg};
use super::types::{BlockId, GuestAddr, VReg, VirtualId};
use super::{SmirFunction, Terminator, X86InstructionBytes};

/// Check the structure of `function`:
///
/// - block IDs are unique, the entry block exists and every successor of a
///   terminator exists,
/// - x86 instruction bytes belong to existing blocks,
/// - each Hexagon packet opens and closes within one block,
/// - operation and transfer operands, register indices, and writes are valid.
///
/// Runs in O(B + E + I) time for the blocks, edges and operations.
pub fn validate(function: &SmirFunction) -> Result<(), String> {
    validate_inner(function, None)
}

/// Also require architectural operands to belong to the selected guest.
pub fn validate_for_arch(function: &SmirFunction, arch: SourceArch) -> Result<(), String> {
    validate_inner(function, Some(arch))
}

fn validate_inner(function: &SmirFunction, arch: Option<SourceArch>) -> Result<(), String> {
    let mut blocks = HashSet::with_capacity(function.blocks.len());
    for block in &function.blocks {
        if !blocks.insert(block.id) {
            return Err(format!("{:?} occurs twice", block.id));
        }
    }
    if !blocks.contains(&function.entry) {
        return Err(format!("the entry {:?} does not exist", function.entry));
    }
    for block in &function.blocks {
        for successor in block.successors() {
            if !blocks.contains(&successor) {
                return Err(format!(
                    "{:?} at {:#x} continues at the missing {successor:?}",
                    block.id, block.guest_pc
                ));
            }
        }
        for phi in &block.phis {
            check_register(phi.dst, true, arch)?;
            for &(id, reg) in &phi.sources {
                if !blocks.contains(&id) {
                    return Err(format!("missing phi source {id:?}"));
                }
                check_register(reg, false, arch)?;
            }
        }
        for op in &block.ops {
            check_operation(&op.kind, arch).map_err(|why| {
                format!("{:?} {:?} at {:#x}: {why}", block.id, op.id, op.guest_pc)
            })?;
        }
        check_terminator(&block.terminator, arch)
            .map_err(|why| format!("{:?} at {:#x}: {why}", block.id, block.terminal_pc()))?;
        validate_packets(block.ops.iter().map(|op| (op.guest_pc, &op.kind)))
            .map_err(|message| format!("{:?} at {:#x}: {message}", block.id, block.guest_pc))?;
    }
    for &(block, pc) in function.x86_instruction_bytes.keys() {
        if !blocks.contains(&block) {
            return Err(format!(
                "the x86 instruction at {pc:#x} belongs to the missing {block:?}"
            ));
        }
    }
    Ok(())
}

/// Whether `kind` opens or closes a Hexagon packet.
fn packet_boundary(kind: &OpKind) -> Option<bool> {
    match kind {
        OpKind::HexagonPacketBegin => Some(true),
        OpKind::HexagonPacketCommit
        | OpKind::HexagonEncodedCommit { .. }
        | OpKind::HexagonCyclePacketCommit
        | OpKind::HexagonLegacyPacketCommit => Some(false),
        _ => None,
    }
}

/// Check that no packet of a block opens inside another one. A block without
/// packet boundaries is valid: scalar tests build such blocks directly.
fn validate_packets<'a>(ops: impl Iterator<Item = (GuestAddr, &'a OpKind)>) -> Result<(), String> {
    let mut open = None;
    for (pc, kind) in ops {
        match (packet_boundary(kind), open) {
            (Some(true), Some(outer)) => {
                return Err(format!(
                    "the packet at {pc:#x} opens inside the one at {outer:#x}"
                ));
            }
            (Some(true), None) => open = Some(pc),
            (Some(false), None) => return Err(format!("commit at {pc:#x} without a packet")),
            (Some(false), Some(_)) => open = None,
            (None, _) => {}
        }
    }
    if let Some(pc) = open {
        return Err(format!("unclosed packet at {pc:#x}"));
    }
    Ok(())
}

fn check_register(reg: VReg, write: bool, arch: Option<SourceArch>) -> Result<(), String> {
    let VReg::Arch(reg) = reg else {
        return if write && reg.is_imm() {
            Err("immediate destination".into())
        } else {
            Ok(())
        };
    };
    let (in_range, guest) = match reg {
        ArchReg::X86(r) => (
            match r {
                X86Reg::Mm(i) | X86Reg::K(i) => i < 8,
                X86Reg::Xmm(i) | X86Reg::Ymm(i) | X86Reg::Zmm(i) => i < 32,
                _ => true,
            },
            arch.is_none_or(|a| a == SourceArch::X86_64),
        ),
        ArchReg::Arm(r) => (
            match r {
                ArmReg::X(i) => i < 31,
                ArmReg::V(i) => i < 32,
                ArmReg::SpEl(i) => i < 4,
                _ => true,
            },
            arch.is_none_or(|a| {
                matches!(
                    a,
                    SourceArch::Aarch64 | SourceArch::Aarch32 | SourceArch::Thumb
                )
            }),
        ),
        ArchReg::Hexagon(r) => (
            match r {
                HexagonReg::R(i) | HexagonReg::V(i) => i < 32,
                HexagonReg::P(i) | HexagonReg::Q(i) => i < 4,
                HexagonReg::M(i) | HexagonReg::Cs(i) => i < 2,
                _ => true,
            },
            arch.is_none_or(|a| a == SourceArch::Hexagon),
        ),
        ArchReg::RiscV(r) => (
            match r {
                RiscVReg::X(i) | RiscVReg::V(i) | RiscVReg::F(i) => i < 32,
                RiscVReg::Csr(i) => i < 4096,
                RiscVReg::Pc => true,
            },
            arch.is_none_or(|a| matches!(a, SourceArch::RiscV32 | SourceArch::RiscV64)),
        ),
        ArchReg::Ebpf(r) => (
            !matches!(r, EbpfReg::R(11..)),
            arch.is_none_or(|a| a == SourceArch::Ebpf),
        ),
    };
    if !in_range {
        return Err(format!("invalid register index {reg:?}"));
    }
    if !guest {
        return Err(format!("wrong architecture for {reg:?}"));
    }
    Ok(())
}

/// Avoid allocating diagnostics on the native rejection path.
pub(super) fn native_operands(kind: &OpKind) -> bool {
    let mut registers = true;
    let rule = kind.inspect(contract::Inspection::Native, |reg, write| {
        registers = registers && check_register(reg, write, None).is_ok();
    });
    rule.valid && registers && rule.written.contains(rule.must_write)
}

fn check_operation(kind: &OpKind, arch: Option<SourceArch>) -> Result<(), String> {
    let mut registers = Ok(());
    let rule = kind.inspect(contract::Inspection::Validate, |reg, write| {
        if registers.is_ok() {
            registers = check_register(reg, write, arch);
        }
    });
    if !rule.valid {
        return Err(format!(
            "invalid operand class, width or immediate in {kind:?}"
        ));
    }
    registers?;
    if !rule.written.contains(rule.must_write) {
        return Err("unreported unconditional flag write".into());
    }
    Ok(())
}

fn check_terminator(term: &Terminator, arch: Option<SourceArch>) -> Result<(), String> {
    for reg in terminator_reads(term) {
        check_register(reg, false, arch)?;
    }
    let valid = match term {
        Terminator::CondBranch { cond, .. } => contract::integer(*cond),
        Terminator::Switch { index, .. } => contract::integer(*index),
        Terminator::IndirectBranch { target, .. } => contract::integer(*target),
        Terminator::IndirectBranchMem { addr, .. } => contract::address(addr),
        Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => match target {
            CallTarget::IndirectMem(addr) | CallTarget::X86IndirectMemAddr32(addr) => {
                contract::address(addr)
            }
            CallTarget::Indirect(reg) | CallTarget::IndirectInterworking(reg) => {
                contract::integer(*reg)
            }
            CallTarget::GuestAddrInterworking { addr, .. } => addr & 1 == 0,
            CallTarget::GuestAddr(_) | CallTarget::Direct(_) | CallTarget::Runtime(_) => true,
        },
        Terminator::Return { values } if arch == Some(SourceArch::X86_64) => {
            values.len() <= 1 && values.iter().copied().all(contract::integer)
        }
        Terminator::Return { .. }
        | Terminator::Trap { .. }
        | Terminator::Branch { .. }
        | Terminator::Unreachable => true,
    };
    if valid {
        Ok(())
    } else {
        Err("invalid control transfer operand".into())
    }
}

/// Virtual registers that `function` may read before any definition.
///
/// A read counts when some path from the entry reaches it without a definition.
/// Unreachable blocks do not count. Runs in O(B + E + I) time when every block
/// defines the virtual registers it reads, which is the usual form.
fn undefined_reads(function: &SmirFunction) -> HashSet<VReg> {
    // Reads that the block itself does not define first, and definitions.
    let mut exposed: HashSet<VirtualId> = HashSet::new();
    let blocks: Vec<(HashSet<VirtualId>, HashSet<VirtualId>)> = function
        .blocks
        .iter()
        .map(|block| {
            let mut reads = HashSet::new();
            let mut defined = HashSet::new();
            let mut read = |register: VReg, defined: &HashSet<VirtualId>| {
                if let VReg::Virtual(id) = register
                    && !defined.contains(&id)
                {
                    reads.insert(id);
                }
            };
            for op in &block.ops {
                op.kind
                    .inspect(contract::Inspection::Analyze, |register, write| {
                        if !write {
                            read(register, &defined);
                        } else if let VReg::Virtual(id) = register {
                            defined.insert(id);
                        }
                    });
            }
            for register in terminator_reads(&block.terminator) {
                read(register, &defined);
            }
            exposed.extend(&reads);
            (reads, defined)
        })
        .collect();
    if exposed.is_empty() {
        return HashSet::new();
    }

    // Registers defined on every path to each block. `None` is a block that no
    // path has reached.
    let positions: HashMap<BlockId, usize> = function
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.id, index))
        .collect();
    let mut defined_in: Vec<Option<HashSet<VirtualId>>> = vec![None; blocks.len()];
    let Some(&entry) = positions.get(&function.entry) else {
        return HashSet::new();
    };
    defined_in[entry] = Some(HashSet::new());
    let mut work = vec![entry];
    while let Some(index) = work.pop() {
        let Some(mut out) = defined_in[index].clone() else {
            continue;
        };
        out.extend(blocks[index].1.intersection(&exposed));
        for successor in function.blocks[index].successors() {
            let Some(&successor) = positions.get(&successor) else {
                continue;
            };
            let merged = match &defined_in[successor] {
                None => out.clone(),
                Some(known) => known.intersection(&out).copied().collect(),
            };
            if defined_in[successor].as_ref() != Some(&merged) {
                defined_in[successor] = Some(merged);
                work.push(successor);
            }
        }
    }
    blocks
        .iter()
        .zip(&defined_in)
        .filter_map(|((reads, _), defined)| Some((reads, defined.as_ref()?)))
        .flat_map(|(reads, defined)| reads.difference(defined))
        .map(|&id| VReg::Virtual(id))
        .collect()
}

/// Registers that a terminator reads.
fn terminator_reads(terminator: &Terminator) -> Vec<VReg> {
    crate::optimize::terminator_reg_uses(terminator)
}

/// Whether an operation acts on more than its destinations, so that a second
/// copy of it would be visible.
fn acts(kind: &OpKind) -> bool {
    kind.writes_memory() || kind.has_side_effects()
}

/// Address and kind of an operation with an encoding hint.
type HintedOperation = (GuestAddr, Discriminant<OpKind>);

/// Properties of a function that a transformation keeps.
pub struct FunctionShape {
    entry: BlockId,
    blocks: HashMap<BlockId, GuestAddr>,
    addresses: HashSet<GuestAddr>,
    /// Operations of each guest instruction that a copy would repeat.
    acts: HashMap<GuestAddr, usize>,
    hints: HashMap<HintedOperation, Vec<X86OpHint>>,
    undefined: HashSet<VReg>,
    instructions: HashMap<GuestAddr, X86InstructionBytes>,
}

impl FunctionShape {
    /// Record the shape of `function`.
    pub fn of(function: &SmirFunction) -> Self {
        let mut original_hints: HashMap<HintedOperation, Vec<X86OpHint>> = HashMap::new();
        for (operation, hint) in hints(function) {
            original_hints.entry(operation).or_default().push(hint);
        }
        Self {
            entry: function.entry,
            blocks: function
                .blocks
                .iter()
                .map(|block| (block.id, block.guest_pc))
                .collect(),
            addresses: operations(function).map(|(pc, _, _)| pc).collect(),
            acts: count_acts(function),
            hints: original_hints,
            undefined: undefined_reads(function),
            instructions: function
                .x86_instruction_bytes
                .iter()
                .map(|(&(_, pc), &bytes)| (pc, bytes))
                .collect(),
        }
    }

    /// Check a transformed function. On top of [`validate`] it must
    ///
    /// - keep the entry and introduce no block, block address or operation
    ///   address: exits and profiles name the original ones,
    /// - repeat no store and no operation with other side effects,
    /// - read no virtual register before its definition, unless the original
    ///   function did,
    /// - drop the encoding hint of an operation that became another one, and
    ///   neither change nor add a hint,
    /// - keep the bytes of the x86 instructions that it still names.
    pub fn check(&self, function: &SmirFunction) -> Result<(), String> {
        validate(function)?;
        if function.entry != self.entry {
            return Err(format!(
                "the entry moved from {:?} to {:?}",
                self.entry, function.entry
            ));
        }
        for block in &function.blocks {
            if self.blocks.get(&block.id) != Some(&block.guest_pc) {
                return Err(format!(
                    "{:?} at {:#x} is not a block of the original function",
                    block.id, block.guest_pc
                ));
            }
        }
        for (pc, kind, _) in operations(function) {
            if !self.addresses.contains(&pc) {
                return Err(format!("no original operation at {pc:#x}: {kind:?}"));
            }
        }
        for (pc, count) in count_acts(function) {
            let original = self.acts.get(&pc).copied().unwrap_or(0);
            if count > original {
                return Err(format!(
                    "{count} operations with side effects at {pc:#x} instead of {original}"
                ));
            }
        }
        for (operation, hint) in hints(function) {
            let original = self.hints.get(&operation);
            if !original.is_some_and(|hints| hints.contains(&hint)) {
                return Err(format!(
                    "no such operation at {:#x} had the hint {hint:?}",
                    operation.0
                ));
            }
        }
        if let Some(register) = undefined_reads(function).difference(&self.undefined).next() {
            return Err(format!("{register:?} is read before its definition"));
        }
        for (&(_, pc), bytes) in &function.x86_instruction_bytes {
            if self.instructions.get(&pc) != Some(bytes) {
                return Err(format!("the x86 instruction at {pc:#x} changed"));
            }
        }
        Ok(())
    }
}

fn operations(
    function: &SmirFunction,
) -> impl Iterator<Item = (GuestAddr, &OpKind, Option<X86OpHint>)> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.ops)
        .map(|op| (op.guest_pc, &op.kind, op.x86_hint))
}

fn count_acts(function: &SmirFunction) -> HashMap<GuestAddr, usize> {
    let mut counts = HashMap::new();
    for (pc, _, _) in operations(function).filter(|(_, kind, _)| acts(kind)) {
        *counts.entry(pc).or_insert(0) += 1;
    }
    counts
}

fn hints(function: &SmirFunction) -> impl Iterator<Item = (HintedOperation, X86OpHint)> {
    operations(function).filter_map(|(pc, kind, hint)| Some(((pc, discriminant(kind)), hint?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::FunctionBuilder;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::X86VecAlign;
    use crate::ir::types::{
        Address, ArchReg, FunctionId, MemWidth, OpWidth, SrcOperand, VecWidth, X86Reg,
    };

    const RAX: VReg = VReg::Arch(ArchReg::X86(X86Reg::Rax));

    fn mov(dst: VReg, src: VReg) -> OpKind {
        OpKind::Mov {
            dst,
            src: SrcOperand::Reg(src),
            width: OpWidth::W64,
        }
    }

    fn function(ops: Vec<OpKind>) -> SmirFunction {
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        for (index, kind) in ops.into_iter().enumerate() {
            builder.push_op(0x1000 + index as u64, kind);
        }
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        builder.finish()
    }

    #[track_caller]
    fn assert_rejected(result: Result<(), String>, reason: &str) {
        let message = result.expect_err("the function is invalid");
        assert!(message.contains(reason), "{message}");
    }

    #[test]
    fn structure_errors_are_reported() {
        let valid = function(vec![mov(RAX, RAX)]);
        assert_eq!(validate(&valid), Ok(()));

        let mut missing_target = valid.clone();
        missing_target.blocks[0].set_terminator(Terminator::Branch { target: BlockId(7) });
        assert_rejected(validate(&missing_target), "missing");

        let mut missing_entry = valid.clone();
        missing_entry.entry = BlockId(9);
        assert_rejected(validate(&missing_entry), "entry");

        let mut duplicate = valid.clone();
        duplicate.blocks.push(valid.blocks[0].clone());
        assert_rejected(validate(&duplicate), "twice");

        assert_rejected(
            validate(&function(vec![OpKind::HexagonPacketBegin])),
            "unclosed",
        );
        for commit in [
            OpKind::HexagonPacketCommit,
            OpKind::HexagonCyclePacketCommit,
            OpKind::HexagonLegacyPacketCommit,
        ] {
            assert_rejected(validate(&function(vec![commit])), "without a packet");
        }
        let nested = function(vec![OpKind::HexagonPacketBegin, OpKind::HexagonPacketBegin]);
        assert_rejected(validate(&nested), "opens inside");
        let sequence = function(vec![
            OpKind::HexagonPacketBegin,
            OpKind::HexagonPacketCommit,
            OpKind::HexagonPacketBegin,
            OpKind::HexagonPacketCommit,
        ]);
        assert_eq!(validate(&sequence), Ok(()));
    }

    #[test]
    fn invalid_operands_name_the_exact_operation() {
        use crate::ir::types::{DispSize, SignExtend, VecElementType};
        let bad = Address::BaseIndexScale {
            base: None,
            index: RAX,
            scale: 3,
            disp: 0,
            disp_size: DispSize::Auto,
        };
        let xmm = VReg::Arch(ArchReg::X86(X86Reg::Xmm(0)));
        for op in [
            mov(VReg::Imm(1), RAX),
            mov(RAX, VReg::Arch(ArchReg::X86(X86Reg::K(8)))),
            OpKind::Load {
                dst: RAX,
                addr: Address::Direct(RAX),
                width: MemWidth::B16,
                sign: SignExtend::Zero,
            },
            OpKind::Store {
                src: RAX,
                addr: bad.clone(),
                width: MemWidth::B1,
            },
            OpKind::Bfx {
                dst: RAX,
                src: RAX,
                lsb: 31,
                width_bits: 2,
                sign_extend: false,
                op_width: OpWidth::W32,
            },
            OpKind::VExtractLane {
                dst: RAX,
                vec: xmm,
                lane: 4,
                elem: VecElementType::I32,
                sign: SignExtend::Zero,
            },
            OpKind::VLoad {
                dst: RAX,
                addr: Address::Direct(RAX),
                width: VecWidth::V128,
            },
            OpKind::X86CheckAlignment {
                addr: Address::Direct(RAX),
                alignment: 3,
            },
            OpKind::RvIntCrypto {
                op: rax_model_riscv::Op::Add,
                dst: RAX,
                src1: RAX,
                src2: RAX,
                imm: 0,
                xlen: 16,
            },
        ] {
            assert!(
                !crate::ir::ops::SmirOp::new(crate::ir::types::OpId(0), 0, op.clone())
                    .is_jit_safe(),
                "{op:?}"
            );
            let error = validate(&function(vec![OpKind::Nop, op])).unwrap_err();
            assert!(error.contains("BlockId(0) OpId(1) at 0x1001"), "{error}");
        }
        let mut f = function(vec![mov(RAX, VReg::virt(10))]);
        validate_for_arch(&f, SourceArch::X86_64).unwrap();
        assert_rejected(
            validate_for_arch(&f, SourceArch::Aarch64),
            "wrong architecture",
        );
        f.blocks[0].terminator = Terminator::IndirectBranchMem {
            addr: bad,
            possible_targets: vec![],
        };
        assert_rejected(validate(&f), "control transfer");
    }

    #[test]
    fn arm_vector_pairs_and_zero_comparisons_have_distinct_domains() {
        use crate::ir::types::{FpPrecision, VecCmpCond, VecElementType};
        let vector = |i| VReg::Arch(ArchReg::Arm(ArmReg::V(i)));
        let compare = |src2, lanes| OpKind::VCmp {
            dst: vector(0),
            src1: vector(1),
            src2,
            cond: VecCmpCond::Eq,
            elem: VecElementType::I32,
            lanes,
        };
        let pair = OpKind::LoadPair {
            dst1: vector(0),
            dst2: vector(1),
            addr: Address::Direct(VReg::Arch(ArchReg::Arm(ArmReg::Sp))),
            width: MemWidth::B16,
        };
        assert_eq!(pair.dests(), [vector(0), vector(1)]);
        assert!(pair.reads_memory() && pair.has_side_effects() && !pair.writes_memory());
        let valid = function(vec![
            pair,
            compare(VReg::Imm(0), 4),
            OpKind::FCmp {
                src1: vector(1),
                src2: VReg::Imm(0),
                precision: FpPrecision::F64,
                signaling: false,
            },
        ]);
        validate_for_arch(&valid, SourceArch::Aarch64).unwrap();
        for bad in [
            compare(VReg::Imm(1), 4),
            compare(vector(2), 5),
            compare(vector(32), 4),
        ] {
            assert!(validate(&function(vec![bad])).is_err());
        }
    }

    #[test]
    fn scalar_widths_and_shifted_registers_agree_with_metadata() {
        use crate::ir::ops::SmirOp;
        use crate::ir::types::{OpId, ShiftOp};
        for width in [
            OpWidth::W8,
            OpWidth::W16,
            OpWidth::W32,
            OpWidth::W64,
            OpWidth::W128,
        ] {
            let reg = VReg::virt(9);
            let op = SmirOp::new(
                OpId(0),
                0,
                OpKind::Add {
                    dst: RAX,
                    src1: RAX,
                    src2: SrcOperand::Shifted {
                        reg,
                        shift: ShiftOp::Lsl,
                        amount: 2,
                    },
                    width,
                    flags: FlagUpdate::None,
                },
            );
            assert_eq!(op.kind.source_vregs(), [RAX, reg]);
            assert_eq!(op.kind.dests(), [RAX]);
            assert!(!op.kind.reads_memory() && !op.kind.writes_memory());
            assert!(op.kind.flags_read().is_empty() && op.kind.flags_written().is_empty());
            assert_eq!(op.is_jit_safe(), width != OpWidth::W128);
            assert!(op.kind.is_jit_safe(), "Add is a generic candidate");
            assert_eq!(
                validate(&function(vec![op.kind])).is_ok(),
                width != OpWidth::W128
            );
        }
    }

    #[test]
    fn a_shape_accepts_removals_and_rejects_additions() {
        let store = OpKind::Store {
            src: RAX,
            addr: Address::Direct(RAX),
            width: MemWidth::B8,
        };
        let original = function(vec![
            mov(VReg::virt(0), RAX),
            mov(RAX, VReg::virt(0)),
            store.clone(),
        ]);
        let shape = FunctionShape::of(&original);
        assert_eq!(shape.check(&original), Ok(()));

        let mut shorter = original.clone();
        shorter.blocks[0].ops.remove(1);
        assert_eq!(shape.check(&shorter), Ok(()));

        let mut undefined = original.clone();
        undefined.blocks[0].ops.remove(0);
        assert_rejected(shape.check(&undefined), "before its definition");
        // The original function already read the register.
        assert_eq!(FunctionShape::of(&undefined).check(&undefined), Ok(()));

        let mut repeated = original.clone();
        let copy = repeated.blocks[0].ops[2].clone();
        repeated.blocks[0].ops.push(copy);
        assert_rejected(shape.check(&repeated), "side effects");

        let mut moved = original.clone();
        moved.blocks[0].ops[0].guest_pc = 0x4000;
        assert_rejected(shape.check(&moved), "no original operation");
    }

    #[test]
    fn a_replaced_operation_must_lose_its_encoding_hint() {
        let mut original = function(vec![OpKind::MulS {
            dst_lo: RAX,
            dst_hi: None,
            src1: RAX,
            src2: SrcOperand::Imm(1),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }]);
        original.blocks[0].ops[0].x86_hint = Some(X86OpHint::ImulImm8);
        let shape = FunctionShape::of(&original);
        let mut replaced = original.clone();
        replaced.blocks[0].ops[0].kind = mov(RAX, RAX);
        assert_rejected(shape.check(&replaced), "had the hint");
        replaced.blocks[0].ops[0].x86_hint = None;
        assert_eq!(shape.check(&replaced), Ok(()));
    }

    /// An aligned move faults on other addresses than an unaligned one.
    #[test]
    fn alignment_hints_neither_appear_nor_change() {
        const ALIGNED: Option<X86OpHint> = Some(X86OpHint::VecAlign(X86VecAlign::Aligned));
        const UNALIGNED: Option<X86OpHint> = Some(X86OpHint::VecAlign(X86VecAlign::Unaligned));
        let load = OpKind::VLoad {
            dst: VReg::Arch(ArchReg::X86(X86Reg::Xmm(0))),
            addr: Address::Direct(RAX),
            width: VecWidth::V128,
        };
        for (before, after) in [(None, ALIGNED), (UNALIGNED, ALIGNED), (ALIGNED, UNALIGNED)] {
            let mut original = function(vec![load.clone()]);
            original.blocks[0].ops[0].x86_hint = before;
            let shape = FunctionShape::of(&original);
            assert_eq!(shape.check(&original), Ok(()));
            let mut hinted = original.clone();
            hinted.blocks[0].ops[0].x86_hint = after;
            assert_rejected(shape.check(&hinted), "had the hint");
        }
    }

    #[test]
    fn reads_are_undefined_when_one_path_skips_the_definition() {
        // Block 0 branches to 1 or 2; only 1 defines the register; 3 reads it.
        let mut builder = FunctionBuilder::new(FunctionId(0), 0x1000);
        let blocks: Vec<BlockId> = (1..4)
            .map(|index| builder.create_block(0x1000 + index * 0x10))
            .collect();
        builder.set_terminator(Terminator::CondBranch {
            cond: RAX,
            true_target: blocks[0],
            false_target: blocks[1],
        });
        builder.switch_to_block(blocks[0]);
        builder.push_op(0x1010, mov(VReg::virt(3), RAX));
        builder.set_terminator(Terminator::Branch { target: blocks[2] });
        builder.switch_to_block(blocks[1]);
        builder.set_terminator(Terminator::Branch { target: blocks[2] });
        builder.switch_to_block(blocks[2]);
        builder.push_op(0x1030, mov(RAX, VReg::virt(3)));
        builder.set_terminator(Terminator::Return { values: Vec::new() });
        let mut function = builder.finish();
        assert_eq!(undefined_reads(&function), HashSet::from([VReg::virt(3)]));

        // A definition in the entry block covers both paths.
        let definition = function.blocks[1].ops[0].clone();
        function.blocks[0].ops.push(definition);
        assert!(undefined_reads(&function).is_empty());
    }
}
