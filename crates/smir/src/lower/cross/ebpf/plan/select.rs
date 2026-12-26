//! Selection of host-independent operations from lifted SMIR.

use rax_model_ebpf::decode::{AtomicKind, EbpfMemWidth};
use rax_model_ebpf::platform::EbpfHelperKey;
use rax_model_ebpf::{CallForm, EbpfConfig, INSN_SIZE};

use super::*;
use crate::abi::ebpf::TEMPORARY_SLOTS;
use crate::hash::FastHashMap;
use crate::ir::ops::{OpKind, SmirOp};
use crate::ir::types::{
    self as ir, ArchReg, AtomicOp, BlockId, Condition, EbpfReg, MemWidth, OpWidth, SignExtend,
    SrcOperand, VReg, VirtualId,
};
use crate::ir::{CallTarget, SmirBlock, Terminator, TrapKind};

/// Select every function of a lifted program.
pub(in crate::lower::cross::ebpf) fn plan_program(
    functions: &[SmirFunction],
    config: &EbpfConfig,
) -> Result<Plan, LowerError> {
    let mut entries = FastHashMap::default();
    for (index, function) in functions.iter().enumerate() {
        entries.insert(entry_pc(function)?, index);
    }
    let mut plan = Plan::default();
    for function in functions {
        let planned = plan_function(function, config, &entries, &mut plan.sites)?;
        plan.functions.push(planned);
    }
    Ok(plan)
}

fn entry_pc(function: &SmirFunction) -> Result<u64, LowerError> {
    function
        .blocks
        .iter()
        .find(|block| block.id == function.entry)
        .map(|block| block.guest_pc)
        .ok_or_else(|| unsupported("function without an entry block"))
}

fn plan_function(
    function: &SmirFunction,
    config: &EbpfConfig,
    entries: &FastHashMap<u64, usize>,
    sites: &mut Vec<EbpfSite>,
) -> Result<Function, LowerError> {
    let mut order: Vec<&SmirBlock> = function.blocks.iter().collect();
    order.sort_by_key(|block| block.guest_pc);
    let mut layout = Layout::default();
    for (index, block) in order.iter().enumerate() {
        layout.by_id.insert(block.id, index);
        layout.by_pc.insert(block.guest_pc, index);
        layout.pcs.push(block.guest_pc);
    }
    let entry = *layout
        .by_id
        .get(&function.entry)
        .ok_or_else(|| unsupported("function without an entry block"))?;
    let blocks = order
        .iter()
        .map(|block| {
            let mut selector = Selector::new(block, config, &layout, entries, sites);
            selector.block(block)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Function {
        pc: entry_pc(function)?,
        entry,
        blocks,
    })
}

/// Positions of a function's blocks.
#[derive(Default)]
struct Layout {
    by_id: FastHashMap<BlockId, usize>,
    by_pc: FastHashMap<u64, usize>,
    pcs: Vec<u64>,
}

/// Operands of the latest `Cmp` or `Test`.
#[derive(Clone, Copy)]
struct Flags {
    left: Value,
    right: Value,
    width: Width,
    mask: bool,
}

pub(super) struct Selector<'a> {
    config: &'a EbpfConfig,
    layout: &'a Layout,
    entries: &'a FastHashMap<u64, usize>,
    sites: &'a mut Vec<EbpfSite>,
    /// Address and size of every instruction of the block.
    instructions: Vec<(u64, u64)>,
    /// Instructions selected so far, including the current one.
    started: usize,
    /// Remaining reads of each SMIR temporary.
    pub(super) uses: FastHashMap<VirtualId, u32>,
    definitions: FastHashMap<VirtualId, u32>,
    constants: FastHashMap<VirtualId, u64>,
    slots: FastHashMap<VirtualId, u8>,
    occupied: u64,
    /// Temporaries whose last read is in the current operation.
    finished: Vec<VirtualId>,
    flags: Option<Flags>,
    /// Slots that keep comparison operands alive until the next comparison.
    held: Vec<u8>,
    held_temporaries: Vec<VirtualId>,
    /// Comparison read only by the block's branch.
    branch: Option<Compare>,
    operations: Vec<Operation>,
}

impl<'a> Selector<'a> {
    fn new(
        block: &SmirBlock,
        config: &'a EbpfConfig,
        layout: &'a Layout,
        entries: &'a FastHashMap<u64, usize>,
        sites: &'a mut Vec<EbpfSite>,
    ) -> Self {
        let mut uses = FastHashMap::default();
        let mut definitions = FastHashMap::default();
        let mut instructions = Vec::new();
        for op in &block.ops {
            if let OpKind::EbpfInstruction { size, .. } = op.kind {
                instructions.push((op.guest_pc, u64::from(size)));
            }
            for source in op.kind.source_vregs() {
                if let VReg::Virtual(id) = source {
                    *uses.entry(id).or_insert(0) += 1;
                }
            }
            for dst in op.kind.dests() {
                if let VReg::Virtual(id) = dst {
                    *definitions.entry(id).or_insert(0) += 1;
                }
            }
        }
        if let Terminator::CondBranch {
            cond: VReg::Virtual(id),
            ..
        } = block.terminator
        {
            *uses.entry(id).or_insert(0) += 1;
        }
        Self {
            config,
            layout,
            entries,
            sites,
            instructions,
            started: 0,
            uses,
            definitions,
            constants: FastHashMap::default(),
            slots: FastHashMap::default(),
            occupied: 0,
            finished: Vec::new(),
            flags: None,
            held: Vec::new(),
            held_temporaries: Vec::new(),
            branch: None,
            operations: Vec::new(),
        }
    }

    fn block(&mut self, block: &SmirBlock) -> Result<Block, LowerError> {
        if !block.phis.is_empty() {
            return Err(unsupported("phi nodes"));
        }
        let instructions = self.instructions.len() as u32;
        let site = self.add_site(EbpfSite {
            pc: block.guest_pc,
            next_pc: block.guest_pc,
            charged: instructions,
            action: EbpfSiteAction::Block,
        });
        if !is_reachable(self.config, block.guest_pc) {
            return Ok(Block {
                pc: block.guest_pc,
                instructions,
                site,
                operations: Vec::new(),
                end: End::Step { site },
            });
        }
        let mut position = 0;
        while position < block.ops.len() {
            position += self.select(&block.ops[position..], &block.terminator)?;
            self.release_finished();
        }
        let end = self.end(&block.terminator)?;
        Ok(Block {
            pc: block.guest_pc,
            instructions,
            site,
            operations: std::mem::take(&mut self.operations),
            end,
        })
    }

    // ------------------------------------------------------------------
    // Operands
    // ------------------------------------------------------------------

    fn register(reg: ArchReg) -> Result<u8, LowerError> {
        match reg {
            ArchReg::Ebpf(EbpfReg::R(index)) if index <= 10 => Ok(index),
            other => Err(unsupported(format!("register {other:?}"))),
        }
    }

    pub(super) fn read(&mut self, reg: VReg, width: Width) -> Result<Value, LowerError> {
        match reg {
            VReg::Arch(reg) => Self::register(reg).map(Value::Register),
            VReg::Imm(value) => Ok(Value::Constant(width.truncate(value as u64))),
            VReg::Virtual(id) => {
                if let Some(remaining) = self.uses.get_mut(&id) {
                    *remaining = remaining.saturating_sub(1);
                    if *remaining == 0 {
                        self.finished.push(id);
                    }
                }
                if let Some(&value) = self.constants.get(&id) {
                    return Ok(Value::Constant(width.truncate(value)));
                }
                self.slots
                    .get(&id)
                    .map(|&slot| Value::Temporary(slot))
                    .ok_or_else(|| unsupported("temporary that lives across blocks"))
            }
        }
    }

    pub(super) fn operand(
        &mut self,
        operand: &SrcOperand,
        width: Width,
    ) -> Result<Value, LowerError> {
        match operand {
            SrcOperand::Reg(reg) => self.read(*reg, width),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                Ok(Value::Constant(width.truncate(*value as u64)))
            }
            other => Err(unsupported(format!("operand {other:?}"))),
        }
    }

    fn allocate_slot(&mut self) -> Result<u8, LowerError> {
        let slot = self.occupied.trailing_ones();
        if slot as usize >= TEMPORARY_SLOTS {
            return Err(LowerError::StackOverflow {
                required: slot as usize + 1,
                limit: TEMPORARY_SLOTS,
            });
        }
        self.occupied |= 1 << slot;
        Ok(slot as u8)
    }

    /// Destination of an operation, or `None` for a temporary nothing reads.
    pub(super) fn write(&mut self, reg: VReg) -> Result<Option<Place>, LowerError> {
        match reg {
            VReg::Arch(reg) => Self::register(reg).map(|index| Some(Place::Register(index))),
            VReg::Imm(_) => Err(unsupported("immediate destination")),
            VReg::Virtual(id) => {
                if self.uses.get(&id).copied().unwrap_or(0) == 0 {
                    return Ok(None);
                }
                self.constants.remove(&id);
                if let Some(&slot) = self.slots.get(&id) {
                    self.finished.retain(|&finished| finished != id);
                    return Ok(Some(Place::Temporary(slot)));
                }
                let slot = self.allocate_slot()?;
                self.slots.insert(id, slot);
                Ok(Some(Place::Temporary(slot)))
            }
        }
    }

    /// A destination whose value is discarded.
    fn discard(&mut self) -> Result<Place, LowerError> {
        let slot = self.allocate_slot()?;
        self.occupied &= !(1 << slot);
        Ok(Place::Temporary(slot))
    }

    fn free_temporary(&mut self, id: VirtualId) {
        if let Some(slot) = self.slots.remove(&id) {
            self.occupied &= !(1 << slot);
        }
    }

    fn release_finished(&mut self) {
        for id in std::mem::take(&mut self.finished) {
            if !self.held_temporaries.contains(&id) {
                self.free_temporary(id);
            }
        }
    }

    fn width(width: OpWidth) -> Result<Width, LowerError> {
        match width {
            OpWidth::W32 => Ok(Width::W32),
            OpWidth::W64 => Ok(Width::W64),
            other => Err(unsupported(format!("operation width {other:?}"))),
        }
    }

    /// Whether `reg` is a temporary with one definition and one read left.
    fn is_private(&self, reg: VReg) -> bool {
        match reg {
            VReg::Virtual(id) => {
                self.uses.get(&id) == Some(&1) && self.definitions.get(&id) == Some(&1)
            }
            _ => false,
        }
    }

    // ------------------------------------------------------------------
    // Sites
    // ------------------------------------------------------------------

    fn add_site(&mut self, site: EbpfSite) -> u32 {
        self.sites.push(site);
        self.sites.len() as u32 - 1
    }

    /// Site of the current instruction.
    pub(super) fn site(&mut self, action: EbpfSiteAction) -> Result<u32, LowerError> {
        let index = self
            .started
            .checked_sub(1)
            .ok_or_else(|| unsupported("operation before the first instruction"))?;
        let (pc, size) = self.instructions[index];
        Ok(self.add_site(EbpfSite {
            pc,
            next_pc: pc.wrapping_add(size),
            charged: (self.instructions.len() - index) as u32,
            action,
        }))
    }

    // ------------------------------------------------------------------
    // Emission
    // ------------------------------------------------------------------

    /// Append `operation`, joining it with the previous one where the pair is
    /// one host operation. Joined operations are free of exits, so no exit
    /// observes the skipped intermediate value.
    pub(super) fn push(&mut self, operation: Operation) {
        let operation = simplify_division(operation);
        if let Some(previous) = self.operations.last().copied()
            && let Some(joined) = join(previous, operation)
        {
            self.operations.pop();
            if let Some(joined) = joined {
                self.push(joined);
            } else {
                self.operations.push(previous);
            }
            return;
        }
        self.operations.push(operation);
    }

    /// Emit an operation without side effects, unless nothing reads it.
    fn compute(
        &mut self,
        dst: VReg,
        build: impl FnOnce(Place) -> Operation,
    ) -> Result<(), LowerError> {
        if let Some(dst) = self.write(dst)? {
            self.push(build(dst));
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Operations
    // ------------------------------------------------------------------

    /// Select the operation at the front of `ops`; returns how many SMIR
    /// operations it covers.
    fn select(&mut self, ops: &[SmirOp], terminator: &Terminator) -> Result<usize, LowerError> {
        if let Some(consumed) = self.total_division(ops)? {
            return Ok(consumed);
        }
        match &ops[0].kind {
            OpKind::EbpfInstruction { .. } => self.started += 1,
            OpKind::Mov { dst, src, width } => self.select_move(*dst, src, *width)?,
            OpKind::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => self.binary(Binary::Add, *dst, *src1, src2, *width)?,
            OpKind::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => {
                self.binary(Binary::Subtract, *dst, *src1, src2, *width)?
            }
            OpKind::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => self.binary(Binary::And, *dst, *src1, src2, *width)?,
            OpKind::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => self.binary(Binary::Or, *dst, *src1, src2, *width)?,
            OpKind::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => self.binary(Binary::Xor, *dst, *src1, src2, *width)?,
            OpKind::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => {
                self.multiply(false, *dst_lo, *dst_hi, *src1, src2, *width)?;
            }
            OpKind::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => {
                self.multiply(true, *dst_lo, *dst_hi, *src1, src2, *width)?;
            }
            OpKind::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => {
                self.trapping_division(false, *quot, *rem, *src1, src2, *width)?;
            }
            OpKind::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            } if !flags.updates_any() => {
                self.trapping_division(true, *quot, *rem, *src1, src2, *width)?;
            }
            OpKind::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } if !flags.updates_any() => self.shift(Shift::Left, *dst, *src, amount, *width)?,
            OpKind::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } if !flags.updates_any() => {
                self.shift(Shift::RightLogical, *dst, *src, amount, *width)?;
            }
            OpKind::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } if !flags.updates_any() => {
                self.shift(Shift::RightArithmetic, *dst, *src, amount, *width)?;
            }
            OpKind::Neg {
                dst,
                src,
                width,
                flags,
            } if !flags.updates_any() => {
                let width = Self::width(*width)?;
                let b = self.read(*src, width)?;
                self.compute(*dst, |dst| Operation::Binary {
                    op: Binary::Subtract,
                    dst,
                    a: Value::Constant(0),
                    b,
                    width,
                })?;
            }
            OpKind::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => self.extend(*dst, *src, *from_width, *to_width, true)?,
            OpKind::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => self.extend(*dst, *src, *from_width, *to_width, false)?,
            OpKind::Truncate {
                dst, src, to_width, ..
            } => self.extend(*dst, *src, *to_width, OpWidth::W64, false)?,
            OpKind::Bswap { dst, src, width } => return self.byte_swap(ops, *dst, *src, *width),
            OpKind::Load {
                dst,
                addr,
                width,
                sign,
            } => return self.load(ops, *dst, addr, *width, *sign),
            OpKind::Store { src, addr, width } => self.store(*src, addr, *width, false)?,
            OpKind::AtomicRmw {
                dst,
                addr,
                src,
                op,
                width,
                ..
            } => self.atomic_update(*dst, addr, *src, *op, *width)?,
            OpKind::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                ..
            } => self.compare_exchange(*dst, *success, addr, *expected, *new_val, *width)?,
            OpKind::Cmp { src1, src2, width } => {
                self.compare(ops, terminator, *src1, src2, *width, false)?;
            }
            OpKind::Test { src1, src2, width } => {
                self.compare(ops, terminator, *src1, src2, *width, true)?;
            }
            OpKind::SetCC { dst, cond, .. } => self.set_condition(terminator, *dst, *cond)?,
            OpKind::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                let width = Self::width(*width)?;
                let cond = self.read(*cond, Width::W64)?;
                let if_true = self.read(*src_true, width)?;
                let if_false = self.read(*src_false, width)?;
                self.compute(*dst, |dst| Operation::Select {
                    dst,
                    cond,
                    if_true,
                    if_false,
                    width,
                })?;
            }
            OpKind::Syscall { num, .. } => {
                let Value::Constant(key) = self.read(*num, Width::W64)? else {
                    return Err(unsupported("computed helper key"));
                };
                let key = EbpfHelperKey::from_smir(key);
                let site = self.site(EbpfSiteAction::Helper(key))?;
                self.push(Operation::Helper { site });
            }
            OpKind::Nop => {}
            other => return Err(unsupported(format!("operation {other:?}"))),
        }
        Ok(1)
    }

    fn select_move(
        &mut self,
        dst: VReg,
        src: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let width = Self::width(width)?;
        let src = self.operand(src, width)?;
        if let (VReg::Virtual(id), Value::Constant(value)) = (dst, src)
            && self.definitions.get(&id) == Some(&1)
        {
            self.constants.insert(id, value);
            return Ok(());
        }
        self.compute(dst, |dst| Operation::Move { dst, src, width })
    }

    fn binary(
        &mut self,
        op: Binary,
        dst: VReg,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        // The one-bit truth values of the lifter's guards combine in 8 bits.
        let narrow = width == OpWidth::W8;
        let logical = matches!(op, Binary::And | Binary::Or | Binary::Xor);
        let width = if narrow && logical {
            Width::W32
        } else {
            Self::width(width)?
        };
        let a = self.read(src1, width)?;
        let b = self.operand(src2, width)?;
        let Some(dst) = self.write(dst)? else {
            return Ok(());
        };
        self.push(Operation::Binary {
            op,
            dst,
            a,
            b,
            width,
        });
        if narrow {
            self.push(Operation::Extend {
                dst,
                src: dst.value(),
                from: 8,
                signed: false,
                width: Width::W64,
            });
        }
        Ok(())
    }

    fn shift(
        &mut self,
        op: Shift,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let width = Self::width(width)?;
        let a = self.read(src, width)?;
        let amount = match self.operand(amount, width)? {
            Value::Constant(amount) => Value::Constant(amount & u64::from(width.bits() - 1)),
            amount => amount,
        };
        self.compute(dst, |dst| Operation::Shift {
            op,
            dst,
            a,
            amount,
            width,
        })
    }

    fn multiply(
        &mut self,
        signed: bool,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let width = Self::width(width)?;
        let a = self.read(src1, width)?;
        let b = self.operand(src2, width)?;
        let high = match dst_hi {
            Some(dst) => self.write(dst)?,
            None => None,
        };
        let low = self.write(dst_lo)?;
        if high.is_some() && width == Width::W32 {
            return Err(unsupported("upper half of a 32-bit product"));
        }
        let low_product = |dst| Operation::Binary {
            op: Binary::Multiply,
            dst,
            a,
            b,
            width,
        };
        match (high, low) {
            (Some(dst), None) => self.push(Operation::MultiplyHigh { signed, dst, a, b }),
            (Some(dst), Some(low)) => {
                let upper = self.discard()?;
                self.push(Operation::MultiplyHigh {
                    signed,
                    dst: upper,
                    a,
                    b,
                });
                self.push(low_product(low));
                self.push(Operation::Move {
                    dst,
                    src: upper.value(),
                    width: Width::W64,
                });
            }
            (None, Some(low)) => self.push(low_product(low)),
            (None, None) => {}
        }
        Ok(())
    }

    fn trapping_division(
        &mut self,
        signed: bool,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LowerError> {
        let width = Self::width(width)?;
        let a = self.read(src1, width)?;
        let b = self.operand(src2, width)?;
        let quotient = self.write(quot)?;
        let remainder = match rem {
            Some(rem) => self.write(rem)?,
            None => None,
        };
        let trap = Some(self.site(EbpfSiteAction::Divide)?);
        let divide = |remainder, dst| Operation::Divide {
            signed,
            remainder,
            dst,
            a,
            b,
            width,
            trap,
        };
        match (quotient, remainder) {
            (Some(quotient), Some(remainder)) => {
                let held = self.discard()?;
                self.push(divide(false, held));
                self.push(divide(true, remainder));
                self.push(Operation::Move {
                    dst: quotient,
                    src: held.value(),
                    width: Width::W64,
                });
            }
            (Some(quotient), None) => self.push(divide(false, quotient)),
            (None, Some(remainder)) => self.push(divide(true, remainder)),
            (None, None) => {
                let dst = self.discard()?;
                self.push(divide(false, dst));
            }
        }
        Ok(())
    }

    fn extend(
        &mut self,
        dst: VReg,
        src: VReg,
        from: OpWidth,
        to: OpWidth,
        signed: bool,
    ) -> Result<(), LowerError> {
        let width = Self::width(to)?;
        let src = self.read(src, Width::W64)?;
        let from = from.bits();
        self.compute(dst, |dst| match src {
            _ if from >= width.bits() => Operation::Move { dst, src, width },
            Value::Constant(value) => {
                let shift = 64 - from;
                let value = if signed {
                    (((value << shift) as i64) >> shift) as u64
                } else {
                    (value << shift) >> shift
                };
                Operation::Move {
                    dst,
                    src: Value::Constant(width.truncate(value)),
                    width,
                }
            }
            _ => Operation::Extend {
                dst,
                src,
                from,
                signed,
                width,
            },
        })
    }

    fn byte_swap(
        &mut self,
        ops: &[SmirOp],
        dst: VReg,
        src: VReg,
        width: OpWidth,
    ) -> Result<usize, LowerError> {
        if let Some(SmirOp {
            kind:
                OpKind::Store {
                    src: stored,
                    addr,
                    width: stored_width,
                },
            ..
        }) = ops.get(1)
            && *stored == dst
            && self.is_private(dst)
            && stored_width.bytes() == width.bytes()
        {
            self.store(src, addr, *stored_width, true)?;
            return Ok(2);
        }
        let bits = match width {
            OpWidth::W16 | OpWidth::W32 | OpWidth::W64 => width.bits(),
            other => return Err(unsupported(format!("byte swap width {other:?}"))),
        };
        let src = self.read(src, Width::W64)?;
        self.compute(dst, |dst| Operation::ByteSwap { dst, src, bits })?;
        Ok(1)
    }

    // ------------------------------------------------------------------
    // Memory
    // ------------------------------------------------------------------

    fn address(&mut self, address: &ir::Address) -> Result<Address, LowerError> {
        let (base, offset) = match address {
            ir::Address::Direct(base) => (self.read(*base, Width::W64)?, 0),
            ir::Address::BaseOffset { base, offset, .. } => {
                (self.read(*base, Width::W64)?, *offset)
            }
            ir::Address::Absolute(address) => (Value::Constant(*address), 0),
            other => return Err(unsupported(format!("address {other:?}"))),
        };
        Ok(match base {
            Value::Constant(base) => Address {
                base: Value::Constant(base.wrapping_add(offset as u64)),
                offset: 0,
                located: None,
            },
            base => Address {
                base,
                offset,
                located: None,
            },
        })
    }

    fn access_width(width: MemWidth) -> Result<EbpfMemWidth, LowerError> {
        Ok(match width {
            MemWidth::B1 => EbpfMemWidth::B1,
            MemWidth::B2 => EbpfMemWidth::B2,
            MemWidth::B4 => EbpfMemWidth::B4,
            MemWidth::B8 => EbpfMemWidth::B8,
            other => return Err(unsupported(format!("access width {other:?}"))),
        })
    }

    fn load(
        &mut self,
        ops: &[SmirOp],
        dst: VReg,
        address: &ir::Address,
        width: MemWidth,
        sign: SignExtend,
    ) -> Result<usize, LowerError> {
        let model_width = Self::access_width(width)?;
        let mut access = Access {
            bytes: width.bytes(),
            swap: false,
            signed: sign == SignExtend::Sign,
        };
        let mut target = dst;
        let mut consumed = 1;
        if let Some(SmirOp {
            kind:
                OpKind::Bswap {
                    dst: swapped,
                    src,
                    width: swap_width,
                },
            ..
        }) = ops.get(1)
            && *src == dst
            && self.is_private(dst)
            && swap_width.bytes() == access.bytes
            && !access.signed
        {
            access.swap = true;
            target = *swapped;
            consumed = 2;
            if let Some(SmirOp {
                kind:
                    OpKind::SignExtend {
                        dst: extended,
                        src,
                        from_width,
                        to_width: OpWidth::W64,
                    },
                ..
            }) = ops.get(2)
                && *extended == target
                && *src == target
                && from_width.bytes() == access.bytes
            {
                access.signed = true;
                consumed = 3;
            }
        }
        let address = self.address(address)?;
        let site = self.site(EbpfSiteAction::Load {
            width: model_width,
            sign_extend: access.signed,
            endian: self.memory_order(access),
        })?;
        let dst = match self.write(target)? {
            Some(dst) => dst,
            None => self.discard()?,
        };
        self.push(Operation::Load {
            dst,
            address,
            access,
            site,
        });
        Ok(consumed)
    }

    fn store(
        &mut self,
        src: VReg,
        address: &ir::Address,
        width: MemWidth,
        swap: bool,
    ) -> Result<(), LowerError> {
        let model_width = Self::access_width(width)?;
        let access = Access {
            bytes: width.bytes(),
            swap,
            signed: false,
        };
        let src = self.read(src, Width::W64)?;
        let address = self.address(address)?;
        let site = self.site(EbpfSiteAction::Store {
            width: model_width,
            endian: self.memory_order(access),
        })?;
        self.push(Operation::Store {
            src,
            address,
            access,
            site,
        });
        Ok(())
    }

    /// Byte order in which the runtime transfers the register form of an
    /// access. A single byte has none; it keeps the configured one.
    fn memory_order(&self, access: Access) -> ir::Endian {
        if access.bytes == 1 {
            self.config.endian
        } else if access.swap {
            ir::Endian::Big
        } else {
            ir::Endian::Little
        }
    }

    fn atomic_access(&self, width: MemWidth) -> Result<Access, LowerError> {
        if !matches!(width, MemWidth::B4 | MemWidth::B8) {
            return Err(unsupported(format!("atomic width {width:?}")));
        }
        Ok(Access {
            bytes: width.bytes(),
            swap: self.config.endian == ir::Endian::Big,
            signed: false,
        })
    }

    fn atomic_update(
        &mut self,
        dst: VReg,
        address: &ir::Address,
        src: VReg,
        op: AtomicOp,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let access = self.atomic_access(width)?;
        let model_width = Self::access_width(width)?;
        let src = self.read(src, Width::W64)?;
        let address = self.address(address)?;
        let dst = self.write(dst)?;
        let fetch = dst.is_some();
        let (op, kind) = match op {
            AtomicOp::Add => (Atomic::Add, AtomicKind::Add { fetch }),
            AtomicOp::Or => (Atomic::Or, AtomicKind::Or { fetch }),
            AtomicOp::And => (Atomic::And, AtomicKind::And { fetch }),
            AtomicOp::Xor => (Atomic::Xor, AtomicKind::Xor { fetch }),
            AtomicOp::Swap => (Atomic::Exchange, AtomicKind::Xchg),
            other => return Err(unsupported(format!("atomic operation {other:?}"))),
        };
        let site = self.site(EbpfSiteAction::Atomic(model_width, kind))?;
        self.push(Operation::AtomicUpdate {
            op,
            dst,
            src,
            address,
            access,
            site,
        });
        Ok(())
    }

    fn compare_exchange(
        &mut self,
        dst: VReg,
        success: VReg,
        address: &ir::Address,
        expected: VReg,
        new: VReg,
        width: MemWidth,
    ) -> Result<(), LowerError> {
        let access = self.atomic_access(width)?;
        let model_width = Self::access_width(width)?;
        let expected = self.read(expected, Width::W64)?;
        let new = self.read(new, Width::W64)?;
        let address = self.address(address)?;
        let dst = match self.write(dst)? {
            Some(dst) => dst,
            None => self.discard()?,
        };
        let success = self.write(success)?;
        let kind = AtomicKind::Cmpxchg;
        let site = self.site(EbpfSiteAction::Atomic(model_width, kind))?;
        self.push(Operation::CompareExchange {
            dst,
            success,
            expected,
            new,
            address,
            access,
            site,
        });
        Ok(())
    }

    // ------------------------------------------------------------------
    // Conditions
    // ------------------------------------------------------------------

    /// Record the operands of `Cmp` or `Test`. Readers evaluate the
    /// comparison themselves, so operands that change before the last reader
    /// move to spill slots.
    fn compare(
        &mut self,
        ops: &[SmirOp],
        terminator: &Terminator,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        mask: bool,
    ) -> Result<(), LowerError> {
        self.release_flags();
        let width = Self::width(width)?;
        let mut flags = Flags {
            left: self.read(src1, width)?,
            right: self.operand(src2, width)?,
            width,
            mask,
        };
        let sources = src2.regs().into_iter().chain([src1]);
        for source in sources {
            if let VReg::Virtual(id) = source {
                self.held_temporaries.push(id);
            }
        }

        let next_compare = ops[1..]
            .iter()
            .position(|op| matches!(op.kind, OpKind::Cmp { .. } | OpKind::Test { .. }))
            .map_or(ops.len(), |distance| distance + 1);
        let mut last_reader = 0;
        for (index, op) in ops[..next_compare].iter().enumerate() {
            if let OpKind::SetCC { dst, .. } = op.kind {
                last_reader = if self.feeds_only_branch(terminator, dst) {
                    next_compare
                } else {
                    last_reader.max(index)
                };
            }
        }
        for operand in [&mut flags.left, &mut flags.right] {
            let changes = ops[1..]
                .iter()
                .take(last_reader.saturating_sub(1))
                .flat_map(|op| op.kind.dests())
                .any(|dst| match (dst, *operand) {
                    (VReg::Arch(reg), Value::Register(index)) => {
                        reg == ArchReg::Ebpf(EbpfReg::R(index))
                    }
                    (VReg::Virtual(id), Value::Temporary(slot)) => {
                        self.slots.get(&id) == Some(&slot)
                    }
                    _ => false,
                });
            if changes {
                let slot = self.allocate_slot()?;
                self.held.push(slot);
                let src = std::mem::replace(operand, Value::Temporary(slot));
                self.push(Operation::Move {
                    dst: Place::Temporary(slot),
                    src,
                    width: Width::W64,
                });
            }
        }
        self.flags = Some(flags);
        Ok(())
    }

    fn release_flags(&mut self) {
        self.flags = None;
        for slot in std::mem::take(&mut self.held) {
            self.occupied &= !(1 << slot);
        }
        for id in std::mem::take(&mut self.held_temporaries) {
            if self.uses.get(&id).copied().unwrap_or(0) == 0 {
                self.free_temporary(id);
            }
        }
    }

    /// Whether the block's branch is the only reader of condition `dst`.
    fn feeds_only_branch(&self, terminator: &Terminator, dst: VReg) -> bool {
        matches!(terminator, Terminator::CondBranch { cond, .. } if *cond == dst)
            && self.is_private(dst)
    }

    fn set_condition(
        &mut self,
        terminator: &Terminator,
        dst: VReg,
        condition: Condition,
    ) -> Result<(), LowerError> {
        let flags = self
            .flags
            .ok_or_else(|| unsupported("condition without a comparison in its block"))?;
        let relation = match condition {
            Condition::Eq => Relation::Equal,
            Condition::Ne => Relation::NotEqual,
            _ if flags.mask => {
                return Err(unsupported(format!("condition {condition:?} of a test")));
            }
            Condition::Ult => Relation::Below,
            Condition::Ule => Relation::BelowEqual,
            Condition::Ugt => Relation::Above,
            Condition::Uge => Relation::AboveEqual,
            Condition::Slt => Relation::Less,
            Condition::Sle => Relation::LessEqual,
            Condition::Sgt => Relation::Greater,
            Condition::Sge => Relation::GreaterEqual,
            other => return Err(unsupported(format!("condition {other:?}"))),
        };
        let compare = Compare {
            left: flags.left,
            right: flags.right,
            width: flags.width,
            mask: flags.mask,
            relation,
        };
        if self.feeds_only_branch(terminator, dst) {
            self.branch = Some(compare);
            return Ok(());
        }
        self.compute(dst, |dst| Operation::SetIf { dst, compare })
    }

    // ------------------------------------------------------------------
    // Block ends
    // ------------------------------------------------------------------

    fn block_index(&self, id: BlockId) -> Result<usize, LowerError> {
        self.layout
            .by_id
            .get(&id)
            .copied()
            .ok_or_else(|| unsupported("branch to a block outside the function"))
    }

    /// Edge of a branch instruction, which checks its target itself.
    fn branch_edge(&self, id: BlockId) -> Result<Edge, LowerError> {
        let index = self.block_index(id)?;
        Ok(if is_reachable(self.config, self.layout.pcs[index]) {
            Edge::Block(index)
        } else {
            Edge::Invalid
        })
    }

    fn end(&mut self, terminator: &Terminator) -> Result<End, LowerError> {
        match terminator {
            Terminator::Branch { target } => {
                let target = self.branch_edge(*target)?;
                let site = self.site(EbpfSiteAction::Step)?;
                Ok(End::Jump { target, site })
            }
            Terminator::CondBranch {
                cond,
                true_target,
                false_target,
            } => {
                let taken = self.branch_edge(*true_target)?;
                let otherwise = Edge::Block(self.block_index(*false_target)?);
                let site = self.site(EbpfSiteAction::Step)?;
                let compare = match self.branch {
                    Some(compare) => compare,
                    None => Compare {
                        left: self.read(*cond, Width::W64)?,
                        right: Value::Constant(0),
                        width: Width::W64,
                        mask: false,
                        relation: Relation::NotEqual,
                    },
                };
                if let (Value::Constant(left), Value::Constant(right)) =
                    (compare.left, compare.right)
                {
                    let holds = if compare.mask {
                        compare.relation.holds(left & right, 0, compare.width)
                    } else {
                        compare.relation.holds(left, right, compare.width)
                    };
                    let target = if holds { taken } else { otherwise };
                    return Ok(End::Jump { target, site });
                }
                Ok(End::Branch {
                    compare,
                    taken,
                    otherwise,
                    site,
                })
            }
            Terminator::Call {
                target,
                continuation,
                ..
            } => self.call(target, *continuation),
            Terminator::Return { .. } => Ok(End::Return {
                site: self.site(EbpfSiteAction::Return)?,
            }),
            Terminator::Trap {
                kind: TrapKind::SystemCall,
            } => self.after_helper(),
            Terminator::Trap {
                kind: TrapKind::Ebpf(_),
            } => Ok(End::Step {
                site: self.site(EbpfSiteAction::Step)?,
            }),
            other => Err(unsupported(format!("terminator {other:?}"))),
        }
    }

    fn call(&mut self, target: &CallTarget, continuation: BlockId) -> Result<End, LowerError> {
        let next = self.block_index(continuation)?;
        let (callee, source, indirect) = match target {
            CallTarget::GuestAddr(target) => {
                let callee = if !is_reachable(self.config, *target) {
                    Callee::Invalid
                } else if let Some(&index) = self.entries.get(target) {
                    Callee::Function(index)
                } else {
                    Callee::External(*target)
                };
                (callee, EbpfCallTargetSource::Direct(*target), false)
            }
            CallTarget::Indirect(VReg::Arch(reg)) => {
                let register = Self::register(*reg)?;
                let source = EbpfCallTargetSource::Register(register);
                (Callee::Register(register), source, true)
            }
            other => return Err(unsupported(format!("call target {other:?}"))),
        };
        let site = self.site(EbpfSiteAction::Call(EbpfCallSite {
            form: CallForm::of_guest_call(self.config.dialect, indirect),
            target: source,
        }))?;
        Ok(End::Call { callee, next, site })
    }

    /// A completed helper continues at the following instruction, which is not
    /// a successor of the SMIR terminator.
    fn after_helper(&mut self) -> Result<End, LowerError> {
        let site = self.site(EbpfSiteAction::Step)?;
        let next_pc = self.sites[site as usize].next_pc;
        if let Some(&index) = self.layout.by_pc.get(&next_pc) {
            return Ok(End::Jump {
                target: Edge::Block(index),
                site,
            });
        }
        self.sites[site as usize] = EbpfSite {
            pc: next_pc,
            next_pc: next_pc.wrapping_add(INSN_SIZE as u64),
            charged: 0,
            action: EbpfSiteAction::Step,
        };
        Ok(End::Step { site })
    }
}

/// Replace an unsigned division by a power of two, and drop the traps that a
/// constant divisor rules out.
fn simplify_division(operation: Operation) -> Operation {
    let Operation::Divide {
        signed,
        remainder,
        dst,
        a,
        b: Value::Constant(divisor),
        width,
        ..
    } = operation
    else {
        return operation;
    };
    let minus_one = width.truncate(u64::MAX);
    if divisor == 0 || (signed && divisor == minus_one) {
        return operation;
    }
    match (signed, remainder) {
        (false, false) if divisor.is_power_of_two() => Operation::Shift {
            op: Shift::RightLogical,
            dst,
            a,
            amount: Value::Constant(u64::from(divisor.trailing_zeros())),
            width,
        },
        (false, true) if divisor.is_power_of_two() => Operation::Binary {
            op: Binary::And,
            dst,
            a,
            b: Value::Constant(divisor - 1),
            width,
        },
        _ => Operation::Divide {
            signed,
            remainder,
            dst,
            a,
            b: Value::Constant(divisor),
            width,
            trap: None,
        },
    }
}

/// Combine two adjacent operations. `Some(None)` keeps `first` and drops
/// `second`.
fn join(first: Operation, second: Operation) -> Option<Option<Operation>> {
    // A 32-bit move or extension of a value whose upper half is clear.
    match second {
        Operation::Move {
            dst,
            src,
            width: Width::W32,
        }
        | Operation::Extend {
            dst,
            src,
            from: 32,
            signed: false,
            ..
        } if dst.is(src) && first.clears_upper_half(dst) => return Some(None),
        _ => {}
    }

    // Shifting up and down by the same amount extends the low bits.
    if let (
        Operation::Shift {
            op: Shift::Left,
            dst,
            a,
            amount: Value::Constant(up),
            width: Width::W64,
        },
        Operation::Shift {
            op,
            dst: second_dst,
            a: shifted,
            amount: Value::Constant(down),
            width: Width::W64,
        },
    ) = (first, second)
        && op != Shift::Left
        && up == down
        && matches!(up, 32 | 48 | 56)
        && dst.is(shifted)
        && dst == second_dst
    {
        return Some(Some(Operation::Extend {
            dst,
            src: a,
            from: 64 - up as u32,
            signed: op == Shift::RightArithmetic,
            width: Width::W64,
        }));
    }

    // A move into the register that the next operation reads and replaces.
    let Operation::Move {
        dst: copy,
        src,
        width: copied,
    } = first
    else {
        return None;
    };
    if second.pure_destination() != Some(copy) {
        return None;
    }
    let mut joined = second;
    let (first_operand, other, width): (&mut Value, Option<Value>, Width) = match &mut joined {
        Operation::Binary { a, b, width, .. } => (a, Some(*b), *width),
        Operation::Shift {
            a, amount, width, ..
        } => (a, Some(*amount), *width),
        Operation::MultiplyHigh { a, b, .. } => (a, Some(*b), Width::W64),
        Operation::Divide { a, b, width, .. } => (a, Some(*b), *width),
        Operation::ByteSwap { src, bits, .. } => {
            let width = if *bits <= 32 { Width::W32 } else { Width::W64 };
            (src, None, width)
        }
        Operation::Extend { src, .. } => (src, None, Width::W32),
        _ => return None,
    };
    // A 64-bit reader sees the cleared upper half of a 32-bit copy.
    let compatible = copied == Width::W64 || width == Width::W32;
    let reads_copy_again = other.is_some_and(|other| copy.is(other));
    if !copy.is(*first_operand) || reads_copy_again || !compatible {
        return None;
    }
    if matches!(src, Value::Constant(_)) {
        return None;
    }
    *first_operand = src;
    Some(Some(joined))
}
