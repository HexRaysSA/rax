//! Instructions that execute on the host address of their memory operand.
//!
//! A block with one guest instruction translates the address of its operand once
//! and then contains the same instruction for the host. A load, a comparison and
//! a read-modify-write take one probe each, and the flags of the host are those
//! of the guest. Behind a miss, the instruction works on a copy of its element.

use super::super::{X86_64Lowerer, X86Emitter};
use super::compact::resident;
use super::fast_tlb::host_supports_lahf_lm;
use super::flag_places::FlagUse;
use super::local_call::LocalCalls;
use super::shared_pages::PageRole;
use crate::LowerError;
use crate::regalloc::PhysReg;
use rax_smir::hash::{FastHashMap, FastHashSet};
use rax_smir::ir::flags::FlagUpdate;
use rax_smir::ir::ops::{OpKind, SmirOp, X86AluEncoding, X86OpHint};
use rax_smir::ir::types::{
    Address, ArchReg, BlockId, DispSize, MemWidth, OpWidth, SignExtend, SrcOperand, VReg,
};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::optimize::page_loops::single_operand;

mod borrowed;
mod miss;
mod probe;
mod spared;
mod stack_home;
mod vector;

use borrowed::BorrowedRegisters;
use miss::ElementSlots;
pub(in super::super) use miss::HostMiss;
use probe::ElementUse;
pub(super) use probe::{HostTranslation, LentElement, ProbeRegisters};
pub use spared::SparedRegisters;
use stack_home::StackHome;
pub(super) use vector::VectorHostAccess;
use vector::VectorMiss;

/// Second operand of an instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    /// Number of a guest GPR.
    Register(u8),
    Immediate(i64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unary {
    Inc,
    Dec,
    Not,
    Neg,
}

/// An instruction whose memory operand is `element`. `digit` is the number of
/// an operation in group 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Instruction {
    /// An unsigned load of 1 or 2 bytes keeps the bits above them.
    Load {
        to: u8,
        signed: bool,
    },
    Extend {
        to: u8,
        width: OpWidth,
        signed: bool,
    },
    Store(Value),
    /// `to = to op element`
    Combine {
        digit: u8,
        to: u8,
    },
    /// `to = to * element`, or `to = element * factor` with the size of the
    /// immediate.
    Multiply {
        to: u8,
        factor: Option<(i32, bool)>,
    },
    Compare {
        other: Value,
        element_first: bool,
    },
    Test(Value),
    /// `element = element op by`
    Update {
        digit: u8,
        by: Value,
    },
    UpdateUnary(Unary),
}

/// The only instruction of a block, with an operand in memory.
#[derive(Clone, Debug, PartialEq)]
pub(in super::super) struct HostAccess {
    guest_pc: u64,
    address: Address,
    width: OpWidth,
    instruction: Instruction,
    /// Word of the frame that keeps the element behind the instruction.
    kept_at: Option<i32>,
}

/// The accesses of a region that use this form.
#[derive(Default)]
pub(in super::super) struct HostOperands {
    accesses: FastHashMap<BlockId, HostAccess>,
    slots: Option<ElementSlots>,
    borrowed: BorrowedRegisters,
    stack_home: StackHome,
    /// The region can borrow registers.
    borrows: bool,
    /// When it keeps registers that it names in the state.
    spares: SparedRegisters,
    /// Those registers of the last function, one bit for each from R8 on.
    spared: u8,
    /// Every access uses the general forms.
    is_disabled: bool,
    /// How the current block shares the translation of its vector operand or of the
    /// memory of its transfer, until its code has done so.
    operand_role: Option<PageRole>,
    vector_misses: Vec<VectorMiss>,
    /// Blocks of the function whose code did not share its translation.
    refused_pins: FastHashSet<BlockId>,
}

impl HostOperands {
    pub(in super::super) fn get(&self, block: BlockId) -> Option<&HostAccess> {
        self.accesses.get(&block)
    }

    /// Whether no access of the region can save the flags in the frame.
    pub(super) fn is_empty(&self) -> bool {
        self.accesses.is_empty() && self.borrowed.registers().is_empty()
    }
}

/// Fields that the two-operand operations have in common.
struct Binary<'a> {
    digit: u8,
    to: VReg,
    left: VReg,
    right: &'a SrcOperand,
    width: OpWidth,
    flags: FlagUpdate,
}

impl<'a> Binary<'a> {
    fn of(kind: &'a OpKind) -> Option<Self> {
        let digit = match kind {
            OpKind::Add { .. } => 0,
            OpKind::Or { .. } => 1,
            OpKind::Adc { .. } => 2,
            OpKind::Sbb { .. } => 3,
            OpKind::And { .. } => 4,
            OpKind::Sub { .. } => 5,
            OpKind::Xor { .. } => 6,
            _ => return None,
        };
        match kind {
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | OpKind::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | OpKind::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            }
            | OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => Some(Self {
                digit,
                to: *dst,
                left: *src1,
                right: src2,
                width: *width,
                flags: *flags,
            }),
            _ => None,
        }
    }

    /// SUB and SBB have an order.
    fn is_commutative(&self) -> bool {
        !matches!(self.digit, 3 | 5)
    }
}

fn gpr_index(register: VReg) -> Option<u8> {
    match register {
        VReg::Arch(ArchReg::X86(register)) => register.gpr_index(),
        _ => None,
    }
}

fn value_of(operand: &SrcOperand) -> Option<Value> {
    match operand {
        SrcOperand::Reg(register) => gpr_index(*register).map(Value::Register),
        SrcOperand::Imm(value) | SrcOperand::Imm64(value) => Some(Value::Immediate(*value)),
        _ => None,
    }
}

/// Fields of an operation with one operand: which one, its destination and
/// source, its width and its flags.
fn unary(kind: &OpKind) -> Option<(Unary, VReg, VReg, OpWidth, FlagUpdate)> {
    match kind {
        OpKind::Inc {
            dst,
            src,
            width,
            flags,
        } => Some((Unary::Inc, *dst, *src, *width, *flags)),
        OpKind::Dec {
            dst,
            src,
            width,
            flags,
        } => Some((Unary::Dec, *dst, *src, *width, *flags)),
        OpKind::Neg {
            dst,
            src,
            width,
            flags,
        } => Some((Unary::Neg, *dst, *src, *width, *flags)),
        OpKind::Not { dst, src, width } => Some((Unary::Not, *dst, *src, *width, FlagUpdate::None)),
        _ => None,
    }
}

fn has_plain_encoding(op: &SmirOp) -> bool {
    matches!(op.x86_hint, None | Some(X86OpHint::AluEncoding(_)))
}

impl Instruction {
    /// Instruction that `consumer` forms with a load of `element`.
    fn with_source(consumer: &SmirOp, element: VReg, width: OpWidth) -> Option<Self> {
        let is_element = |operand: &SrcOperand| *operand == SrcOperand::Reg(element);
        if let OpKind::MulS {
            dst_lo,
            dst_hi: None,
            src1,
            src2,
            width: product_width,
            flags: FlagUpdate::All,
        } = &consumer.kind
        {
            let to = gpr_index(*dst_lo)?;
            if *product_width != width || width == OpWidth::W8 {
                return None;
            }
            let short = match consumer.x86_hint {
                Some(X86OpHint::ImulImm8) => Some(true),
                Some(X86OpHint::ImulImm32) => Some(false),
                None if src1 == dst_lo && is_element(src2) => None,
                _ => return None,
            };
            let factor = match short {
                Some(short) if *src1 == element => {
                    Some((i32::try_from(src2.as_imm()?).ok()?, short))
                }
                Some(_) => return None,
                None => None,
            };
            return Some(Self::Multiply { to, factor });
        }
        if !has_plain_encoding(consumer) {
            return None;
        }
        if let Some(operation) = Binary::of(&consumer.kind) {
            let to = gpr_index(operation.to)?;
            let in_order = operation.left == operation.to && is_element(operation.right);
            let swapped = operation.left == element
                && *operation.right == SrcOperand::Reg(operation.to)
                && operation.is_commutative();
            let digit = operation.digit;
            return ((in_order || swapped)
                && operation.width == width
                && operation.flags == FlagUpdate::All)
                .then_some(Self::Combine { digit, to });
        }
        match &consumer.kind {
            OpKind::Cmp {
                src1,
                src2,
                width: compared,
            } if *compared == width => {
                if *src1 == element {
                    let other = value_of(src2)?;
                    return Some(Self::Compare {
                        other,
                        element_first: true,
                    });
                }
                let other = Value::Register(gpr_index(*src1)?);
                is_element(src2).then_some(Self::Compare {
                    other,
                    element_first: false,
                })
            }
            OpKind::Test {
                src1,
                src2,
                width: tested,
            } if *tested == width => {
                if *src1 == element {
                    return value_of(src2).map(Self::Test);
                }
                let other = Value::Register(gpr_index(*src1)?);
                is_element(src2).then_some(Self::Test(other))
            }
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            }
            | OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                let signed = matches!(consumer.kind, OpKind::SignExtend { .. });
                let widens = *from_width == width && from_width.bits() < to_width.bits();
                let to = gpr_index(*dst)?;
                (*src == element && widens).then_some(Self::Extend {
                    to,
                    width: *to_width,
                    signed,
                })
            }
            _ => None,
        }
    }

    /// Instruction that computes a new value from the loaded one, `old`, and
    /// stores it. The operation behind the store repeats the computation for the
    /// flags. `stored` is the source of the store.
    fn with_destination(
        compute: &SmirOp,
        replay: Option<&SmirOp>,
        old: VReg,
        stored: VReg,
        width: OpWidth,
    ) -> Option<Self> {
        if !has_plain_encoding(compute) || replay.is_some_and(|op| !has_plain_encoding(op)) {
            return None;
        }
        if let Some((operation, to, from, size, flags)) = unary(&compute.kind) {
            let computes = from == old && to == stored && size == width;
            if !computes || !matches!(to, VReg::Virtual(_)) || flags != FlagUpdate::None {
                return None;
            }
            let repeats = match replay {
                None => operation == Unary::Not,
                Some(replay) => {
                    let (again, to, from, size, flags) = unary(&replay.kind)?;
                    (again, from, size, flags) == (operation, old, width, FlagUpdate::All)
                        && matches!(to, VReg::Virtual(_))
                }
            };
            return repeats.then_some(Self::UpdateUnary(operation));
        }
        let operation = Binary::of(&compute.kind)?;
        let again = Binary::of(&replay?.kind)?;
        let virtual_results = [operation.to, again.to]
            .iter()
            .all(|to| matches!(to, VReg::Virtual(_)));
        let by = value_of(operation.right)?;
        let valid = virtual_results
            && operation.to == stored
            && operation.digit == again.digit
            && value_of(again.right) == Some(by)
            && [operation.left, again.left] == [old, old]
            && [operation.width, again.width] == [width, width]
            && [operation.flags, again.flags] == [FlagUpdate::None, FlagUpdate::All];
        let digit = operation.digit;
        valid.then_some(Self::Update { digit, by })
    }

    fn element_use(self) -> ElementUse {
        match self {
            Self::Store(_) => ElementUse::Write,
            Self::Update { .. } | Self::UpdateUnary(_) => ElementUse::Update,
            _ => ElementUse::Read,
        }
    }

    /// Operand besides the one in memory.
    fn value(self) -> Option<Value> {
        match self {
            Self::Load { to, .. }
            | Self::Extend { to, .. }
            | Self::Combine { to, .. }
            | Self::Multiply { to, .. } => Some(Value::Register(to)),
            Self::Store(value)
            | Self::Test(value)
            | Self::Compare { other: value, .. }
            | Self::Update { by: value, .. } => Some(value),
            Self::UpdateUnary(_) => None,
        }
    }

    fn flag_use(self) -> FlagUse {
        match self {
            Self::Load { .. }
            | Self::Extend { .. }
            | Self::Store(_)
            | Self::UpdateUnary(Unary::Not) => FlagUse::Access,
            // ADC and SBB read CF. INC and DEC keep it.
            Self::Combine { digit: 2 | 3, .. }
            | Self::Update { digit: 2 | 3, .. }
            | Self::UpdateUnary(Unary::Inc | Unary::Dec) => FlagUse::AccessThenReads,
            _ => FlagUse::AccessThenReplaces,
        }
    }
}

impl HostAccess {
    fn of(block: &SmirBlock) -> Option<Self> {
        if !block.phis.is_empty() || !matches!(block.terminator, Terminator::Branch { .. }) {
            return None;
        }
        let (first, rest) = block.ops.split_first()?;
        if first.x86_hint.is_some() || rest.iter().any(|op| op.guest_pc != first.guest_pc) {
            return None;
        }
        let (address, element) = match &first.kind {
            OpKind::Load { addr, width, .. } | OpKind::Store { addr, width, .. } => (addr, *width),
            _ => return None,
        };
        if !matches!(
            element,
            MemWidth::B1 | MemWidth::B2 | MemWidth::B4 | MemWidth::B8
        ) {
            return None;
        }
        let width = element.to_op_width()?;
        let instruction = match (&first.kind, rest) {
            (OpKind::Store { src, .. }, []) => Instruction::Store(match *src {
                VReg::Imm(value) => Value::Immediate(value),
                register => Value::Register(gpr_index(register)?),
            }),
            (OpKind::Load { dst, sign, .. }, []) => Instruction::Load {
                to: gpr_index(*dst)?,
                signed: *sign == SignExtend::Sign,
            },
            (
                OpKind::Load {
                    dst: dst @ VReg::Virtual(_),
                    ..
                },
                [consumer],
            ) => Instruction::with_source(consumer, *dst, width)?,
            (
                OpKind::Load {
                    dst: dst @ VReg::Virtual(_),
                    ..
                },
                [compute, store, replay @ ..],
            ) if replay.len() < 2 => {
                let OpKind::Store {
                    src,
                    addr,
                    width: stored_width,
                } = &store.kind
                else {
                    return None;
                };
                if addr != address || *stored_width != element || store.x86_hint.is_some() {
                    return None;
                }
                Instruction::with_destination(compute, replay.first(), *dst, *src, width)?
            }
            _ => return None,
        };
        Some(Self {
            guest_pc: first.guest_pc,
            address: address.clone(),
            width,
            instruction,
            kept_at: None,
        })
    }

    pub(in super::super) fn flag_use(&self) -> FlagUse {
        self.instruction.flag_use()
    }

    /// Whether the instruction needs a register for its operand besides the ones
    /// of the guest.
    fn needs_value_register(&self) -> bool {
        match self.instruction.value() {
            Some(Value::Register(register)) => resident(register).is_none(),
            Some(Value::Immediate(value)) => {
                self.width == OpWidth::W64 && i32::try_from(value).is_err()
            }
            None => false,
        }
    }
}

impl X86_64Lowerer {
    /// Execute instructions on the host address of their memory operand, which
    /// is the default. Otherwise each access uses the general forms.
    pub fn set_host_operands(&mut self, on: bool) {
        self.host_operands.is_disabled = !on;
    }

    /// Find the blocks that use this form, and borrow registers for them. The
    /// register allocator knows the function.
    pub(in super::super) fn find_host_accesses(&mut self, func: &SmirFunction) {
        self.host_operands.accesses.clear();
        self.host_operands.borrowed = BorrowedRegisters::default();
        self.host_operands.stack_home = StackHome::default();
        self.host_operands.slots = None;
        self.host_operands.operand_role = None;
        self.host_operands.vector_misses.clear();
        self.local_calls = LocalCalls::default();
        if self.host_operands.is_disabled || !self.mem_helpers || !host_supports_lahf_lm() {
            return;
        }
        // The table of the accesses has 32 bits for the distance of two PCs.
        let start = func.guest_range.0;
        let is_near = |pc: u64| pc.wrapping_sub(start) < 1 << 30;
        let mut accesses: Vec<(BlockId, HostAccess)> = func
            .blocks
            .iter()
            .filter(|block| self.lowers_operations(block.id) && !self.defines_shared_virtual(block))
            .filter_map(|block| Some((block.id, HostAccess::of(block)?)))
            .filter(|(_, access)| is_near(access.guest_pc))
            .collect();
        let vectors = func.blocks.iter().filter(|block| {
            self.lowers_operations(block.id)
                && single_operand(block).is_some()
                && self.is_vector_operand(block)
        });
        let vectors = vectors.count();
        let loads_target =
            |block: &&SmirBlock| matches!(block.terminator, Terminator::IndirectBranchMem { .. });
        let jumps = if self.has_links() {
            func.blocks.iter().filter(loads_target).count()
        } else {
            0
        };
        self.find_local_calls(func);
        self.borrow_registers(func, accesses.len() + vectors + jumps);
        self.check_local_calls();
        accesses.retain(|(_, access)| self.can_use_host_address(access));
        if accesses.is_empty() {
            return;
        }
        self.host_operands.accesses.extend(accesses);
        self.host_operands.slots = Some(ElementSlots {
            element: self.regalloc.alloc_stack_slot(),
            address: self.regalloc.alloc_stack_slot(),
            site: self.regalloc.alloc_stack_slot(),
        });
    }

    /// Whether another block uses a value that the block computes. This form
    /// computes only architectural results.
    fn defines_shared_virtual(&self, block: &SmirBlock) -> bool {
        block
            .ops
            .iter()
            .flat_map(|op| op.kind.dests())
            .any(|dest| self.regalloc.is_cross_block_virtual(dest))
    }

    fn host_probe_registers(&self, access: &HostAccess) -> Option<ProbeRegisters> {
        let address = self.classify_fast_tlb_addr(&access.address)?.parts();
        let index = address.index.map(|(register, _)| register);
        let value = match access.instruction.value() {
            Some(Value::Register(register)) => Some(register),
            _ => None,
        };
        let involved = [address.base, index, value];
        Some(self.probe_registers(|register| {
            let guest = involved.iter().flatten();
            guest.copied().filter_map(resident).any(|r| r == register)
        }))
    }

    /// The register for the element of the block, if the flags depend on it and the
    /// code can keep it with [`Self::keep_element`].
    pub(super) fn keepable_element(&self, block: &SmirBlock) -> Option<VReg> {
        const ADD: u8 = 0;
        const SUB: u8 = 5;
        let access = self.host_operands.get(block.id)?;
        let is_operand = matches!(
            access.instruction,
            Instruction::Compare { .. }
                | Instruction::Test(_)
                | Instruction::Combine {
                    digit: ADD | SUB,
                    ..
                }
        );
        let OpKind::Load { dst, .. } = &block.ops.first()?.kind else {
            return None;
        };
        is_operand.then_some(*dst)
    }

    /// Store the element of the block at `word` of the frame behind its
    /// instruction. This needs the registers of the region.
    pub(super) fn keep_element(&mut self, block: BlockId, word: i32) {
        if let Some(access) = self.host_operands.accesses.get_mut(&block) {
            access.kept_at = Some(word);
        }
    }

    fn can_use_host_address(&self, access: &HostAccess) -> bool {
        let Some(registers) = self.host_probe_registers(access) else {
            return false;
        };
        (registers.scratch().is_some() || !access.needs_value_register())
            && self
                .classify_fast_tlb_addr(&access.address)
                .is_some_and(|address| self.can_form_host_address(&address.parts(), &registers))
    }

    /// Whether the memory operand of the block can use a translation from a slot
    /// of the frame.
    pub(in super::super) fn can_use_pin(&self, block: &SmirBlock) -> bool {
        !self.host_operands.is_disabled
            && !self.refuses_role(block.id)
            && (HostAccess::of(block).is_some() || self.is_vector_operand(block))
    }

    /// The same for the lookup of its operand, whose translation can then go into
    /// such a slot.
    pub(super) fn can_lead_page(&self, block: &SmirBlock) -> bool {
        self.can_use_pin(block)
            && (self.host_operands.get(block.id).is_some() || self.is_vector_operand(block))
    }

    /// Whether the code has refused to let the block share its translation.
    pub(in super::super) fn refuses_role(&self, block: BlockId) -> bool {
        let original = self.original_block(block);
        self.host_operands.refused_pins.contains(&original)
    }

    /// Number of blocks for which [`Self::can_use_pin`] was wrong.
    pub(in super::super) fn refused_pins(&self) -> usize {
        self.host_operands.refused_pins.len()
    }

    /// Start with the blocks of another function.
    pub(in super::super) fn forget_refused_pins(&mut self) {
        self.host_operands.refused_pins.clear();
    }

    /// Emit the hot code of the instruction. Returns what the end of the region
    /// needs for a miss, if the shared code cannot handle it. With a `role`, the
    /// instruction shares its translation, and its own code has no miss.
    pub(in super::super) fn emit_host_access(
        &mut self,
        access: &HostAccess,
        role: Option<PageRole>,
    ) -> Result<Option<HostMiss>, LowerError> {
        let address = self.classify_fast_tlb_addr(&access.address);
        let (Some(address), Some(registers)) = (address, self.host_probe_registers(access)) else {
            return Err(LowerError::UnsupportedOp {
                op: "host operand without an address".to_string(),
            });
        };
        match role {
            Some(PageRole::Follow(pin)) => {
                self.emit_pinned_address(&registers, &address.parts(), pin);
                self.emit_host_instruction(access, &registers);
                self.emit_host_probe_end(&registers);
                return Ok(None);
            }
            Some(PageRole::Lead(lead)) => {
                let lookup = self.emit_leading_lookup(&address.parts(), &lead)?;
                self.emit_lent_release(&lookup);
                self.emit_host_instruction(access, &registers);
                return Ok(None);
            }
            None => {}
        }
        let element = access.instruction.element_use();
        let size = (access.width.bits() / 8) as u8;
        let probe =
            self.emit_host_probe(registers, &address.parts(), element, size, access.guest_pc);
        self.emit_host_instruction(access, &registers);
        let resume = self.code.position();
        self.emit_host_probe_end(&registers);
        Ok(probe.needs_code().then(|| HostMiss {
            access: access.clone(),
            probe,
            resume,
            retired: self.unpublished_retirement,
        }))
    }

    /// Emit the instruction with its operand at `registers.address`. The guest
    /// registers are live, and so are the flags if the instruction uses them.
    fn emit_host_instruction(&mut self, access: &HostAccess, registers: &ProbeRegisters) {
        if let Some(word) = access.kept_at {
            self.emit_kept_element(access, registers, word);
            return;
        }
        let (at, width) = (registers.address, access.width);
        let near = DispSize::Auto;
        match access.instruction {
            Instruction::Load { to, signed } => {
                let keeps = !signed && matches!(width, OpWidth::W8 | OpWidth::W16);
                let register = self.emit_begin_host_result(to, keeps, registers);
                let mut emitter = X86Emitter::new(&mut self.code);
                if signed && width != OpWidth::W64 {
                    emitter.emit_movsx_rm_disp(register, at, 0, near, width, OpWidth::W64);
                } else {
                    emitter.emit_mov_rm(register, at, 0, width);
                }
                self.emit_end_host_result(to, register, registers);
            }
            Instruction::Extend {
                to,
                width: to_width,
                signed,
            } => {
                let keeps = to_width == OpWidth::W16;
                let register = self.emit_begin_host_result(to, keeps, registers);
                let mut emitter = X86Emitter::new(&mut self.code);
                if signed {
                    emitter.emit_movsx_rm_disp(register, at, 0, near, width, to_width);
                } else {
                    emitter.emit_movzx_rm_disp(register, at, 0, near, width, to_width);
                }
                self.emit_end_host_result(to, register, registers);
            }
            Instruction::Combine { digit, to } => {
                let register = self.emit_begin_host_result(to, true, registers);
                let encoding = X86AluEncoding::RegRm;
                X86Emitter::new(&mut self.code).emit_alu_mem_disp(
                    digit * 8,
                    register,
                    at,
                    0,
                    near,
                    width,
                    encoding,
                );
                self.emit_end_host_result(to, register, registers);
            }
            Instruction::Multiply { to, factor } => {
                let keeps = factor.is_none() || width == OpWidth::W16;
                let register = self.emit_begin_host_result(to, keeps, registers);
                let mut emitter = X86Emitter::new(&mut self.code);
                match factor {
                    Some((factor, short)) => {
                        emitter.emit_imul_rmi_disp(register, at, 0, near, factor, width, short);
                    }
                    None => emitter.emit_imul_rm_disp(register, at, 0, near, width),
                }
                self.emit_end_host_result(to, register, registers);
            }
            Instruction::Store(value) => match self.emit_host_value(value, width, registers) {
                Value::Register(_) => {
                    let source = self.host_value_register(value, registers);
                    X86Emitter::new(&mut self.code).emit_mov_mr(at, 0, source, width);
                }
                Value::Immediate(value) => {
                    X86Emitter::new(&mut self.code).emit_mov_mi_disp(at, 0, near, value, width);
                }
            },
            Instruction::Compare {
                other,
                element_first,
            } => {
                let encoding = if element_first {
                    X86AluEncoding::RmReg
                } else {
                    X86AluEncoding::RegRm
                };
                self.emit_host_group1(7, other, encoding, access, registers);
            }
            Instruction::Update { digit, by } => {
                self.emit_host_group1(digit, by, X86AluEncoding::RmReg, access, registers);
            }
            Instruction::Test(value) => match self.emit_host_value(value, width, registers) {
                Value::Register(_) => {
                    let other = self.host_value_register(value, registers);
                    X86Emitter::new(&mut self.code).emit_test_mr_disp(at, 0, near, other, width);
                }
                Value::Immediate(value) => {
                    X86Emitter::new(&mut self.code).emit_test_mi_disp(at, 0, near, value, width);
                }
            },
            Instruction::UpdateUnary(operation) => {
                let mut emitter = X86Emitter::new(&mut self.code);
                let digit = match operation {
                    Unary::Not => return emitter.emit_group3_m_disp(2, at, 0, near, width),
                    Unary::Neg => return emitter.emit_group3_m_disp(3, at, 0, near, width),
                    Unary::Inc => PhysReg::Rax,
                    Unary::Dec => PhysReg::Rcx,
                };
                emitter.emit_rex_for_width_mem(width, at, None);
                let opcode = if width == OpWidth::W8 { 0xFE } else { 0xFF };
                emitter.code.emit_u8(opcode);
                emitter.emit_modrm_mem_disp(digit, at, 0, near);
            }
        }
    }

    /// The same for an instruction whose element the frame keeps at `word`. Only
    /// one load can read it, because another CPU can change it.
    fn emit_kept_element(&mut self, access: &HostAccess, registers: &ProbeRegisters, word: i32) {
        const CMP: u8 = 7;
        let (at, element, width) = (registers.address, registers.tag, access.width);
        let near = DispSize::Auto;
        let mut emitter = X86Emitter::new(&mut self.code);
        if matches!(width, OpWidth::W8 | OpWidth::W16) {
            emitter.emit_movzx_rm_disp(element, at, 0, near, width, OpWidth::W32);
        } else {
            emitter.emit_mov_rm(element, at, 0, width);
        }
        match access.instruction {
            Instruction::Combine { digit, to } => {
                let register = self.emit_begin_host_result(to, true, registers);
                X86Emitter::new(&mut self.code).emit_alu_rr(digit << 3, register, element, width);
                self.emit_end_host_result(to, register, registers);
            }
            Instruction::Compare { other, .. } | Instruction::Test(other) => {
                let is_test = matches!(access.instruction, Instruction::Test(_));
                let element_first = !matches!(
                    access.instruction,
                    Instruction::Compare {
                        element_first: false,
                        ..
                    }
                );
                let other = match self.emit_host_value(other, width, registers) {
                    Value::Register(_) => Ok(self.host_value_register(other, registers)),
                    Value::Immediate(value) => Err(value),
                };
                let mut emitter = X86Emitter::new(&mut self.code);
                match other {
                    Ok(other) if is_test => emitter.emit_test_rr(element, other, width),
                    Err(value) if is_test => emitter.emit_test_ri(element, value, width),
                    Ok(other) if element_first => {
                        emitter.emit_alu_rr(CMP << 3, element, other, width);
                    }
                    Ok(other) => emitter.emit_alu_rr(CMP << 3, other, element, width),
                    Err(value) => emitter.emit_alu_ri(CMP, element, value, width),
                }
            }
            _ => unreachable!("the flags of the instruction depend on another value"),
        }
        X86Emitter::new(&mut self.code).emit_mov_mr(PhysReg::Rbp, word, element, OpWidth::W64);
    }

    /// Emit an instruction of group 1 with the element as one operand.
    fn emit_host_group1(
        &mut self,
        digit: u8,
        value: Value,
        encoding: X86AluEncoding,
        access: &HostAccess,
        registers: &ProbeRegisters,
    ) {
        let (at, width, near) = (registers.address, access.width, DispSize::Auto);
        match self.emit_host_value(value, width, registers) {
            Value::Register(_) => {
                let other = self.host_value_register(value, registers);
                X86Emitter::new(&mut self.code).emit_alu_mem_disp(
                    digit * 8,
                    other,
                    at,
                    0,
                    near,
                    width,
                    encoding,
                );
            }
            Value::Immediate(value) => {
                X86Emitter::new(&mut self.code).emit_alu_mi_disp(digit, at, 0, near, value, width);
            }
        }
    }

    /// Bring a value that no instruction can contain into a register. Returns
    /// whether the instruction takes a register or an immediate. No flag
    /// changes.
    fn emit_host_value(
        &mut self,
        value: Value,
        width: OpWidth,
        registers: &ProbeRegisters,
    ) -> Value {
        match value {
            Value::Register(register) if resident(register).is_none() => {
                let scratch = registers.expect_scratch();
                let offset = i32::from(register) * 8;
                self.emit_host_load_state(scratch, offset, OpWidth::W64, registers);
            }
            Value::Immediate(immediate)
                if width == OpWidth::W64 && i32::try_from(immediate).is_err() =>
            {
                let scratch = registers.expect_scratch();
                self.emit_movabs(scratch.encoding(), immediate as u64);
                return Value::Register(scratch.encoding());
            }
            _ => {}
        }
        value
    }

    /// Host register behind [`Self::emit_host_value`], if it takes one.
    fn host_value_register(&self, value: Value, registers: &ProbeRegisters) -> PhysReg {
        match value {
            Value::Register(register) => resident(register),
            Value::Immediate(_) => None,
        }
        .unwrap_or_else(|| registers.expect_scratch())
    }

    /// Host register for a result in guest register `to`. It has the old value
    /// if the instruction `keeps` a part of it or reads it.
    fn emit_begin_host_result(
        &mut self,
        to: u8,
        keeps: bool,
        registers: &ProbeRegisters,
    ) -> PhysReg {
        if let Some(register) = resident(to) {
            return register;
        }
        let scratch = registers.expect_scratch();
        if keeps {
            self.emit_host_load_state(scratch, i32::from(to) * 8, OpWidth::W64, registers);
        }
        scratch
    }

    /// Write a result to the state if its guest register is there. No flag
    /// changes.
    fn emit_end_host_result(&mut self, to: u8, from: PhysReg, registers: &ProbeRegisters) {
        if resident(to).is_some() {
            return;
        }
        let state = self.emit_host_state_pointer(registers);
        let mut emitter = X86Emitter::new(&mut self.code);
        emitter.emit_mov_mr(state, i32::from(to) * 8, from, OpWidth::W64);
        if to == 5 {
            // The epilogue returns the word at RBP as guest RBP.
            emitter.emit_mov_mr(PhysReg::Rbp, 0, from, OpWidth::W64);
        }
    }
}
