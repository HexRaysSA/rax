//! Guest registers that a region keeps in the state for the sake of its probes.
//!
//! A region that names all registers from R8 to R15 has none to lend. Each of its
//! accesses then keeps guest registers on the host stack: about nine instructions more,
//! and the registers of the program pass through memory every time. It is better to keep
//! the few values there that the region uses least.
//!
//! The lowerer has code for operands in the state, because RSP, RBP and R16 to R31 have
//! no host register. So the region is lowered with register `n + 16` in place of register
//! `n`. This is possible only if the guest has no APX: then no program can see the words
//! of R16 to R31, and nobody reads them behind the region. The entry stores the values
//! there, and every exit loads them.
//!
//! Correct code needs no knowledge about this elsewhere, because the operations, and the
//! bytes that some of them have, name the new registers.

use super::super::super::{X86_64Lowerer, X86BlockAnalyses, X86Emitter};
use super::borrowed::{CANDIDATES, MAX_BORROWED, extended_registers};
use crate::regalloc::PhysReg;
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::{Address, ArchReg, BlockId, OpWidth, SrcOperand, VReg, X86Reg};
use rax_smir::ir::{SmirBlock, SmirFunction, Terminator};
use rax_smir::lower::LowerResult;
use rax_smir::optimize::{block_weights, terminator_reg_uses};

/// Host instructions that an access saves with registers of its own, and one other
/// instruction with an operand in the state.
const ACCESS_GAIN: u64 = 9;
const STATE_USE_GAIN: u64 = 3;
/// What an instruction loses with an operand in the state. Its load and its store take
/// more time than others, because the next instruction often waits for them.
const OPERAND_COST: u64 = 3;
/// What an entry with its exit costs.
const PASS_COST: u64 = 12;

/// When a region keeps registers in the state that the program has in registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SparedRegisters {
    /// Never. The guest can have APX.
    #[default]
    Never,
    /// If that probably gains time.
    IfUseful,
    /// Whenever it is possible, for tests.
    Always,
}

/// Call `visit` with each register that the operation names. Returns `false` without a
/// call for an operation that is not known here.
fn visit_registers(kind: &mut OpKind, mut visit: impl FnMut(&mut VReg)) -> bool {
    let mut operand = |visit: &mut dyn FnMut(&mut VReg), operand: &mut SrcOperand| {
        if let SrcOperand::Reg(register) = operand {
            visit(register);
        }
    };
    match kind {
        OpKind::Add {
            dst, src1, src2, ..
        }
        | OpKind::Sub {
            dst, src1, src2, ..
        }
        | OpKind::Adc {
            dst, src1, src2, ..
        }
        | OpKind::Sbb {
            dst, src1, src2, ..
        }
        | OpKind::And {
            dst, src1, src2, ..
        }
        | OpKind::Or {
            dst, src1, src2, ..
        }
        | OpKind::Xor {
            dst, src1, src2, ..
        } => {
            visit(dst);
            visit(src1);
            operand(&mut visit, src2);
        }
        OpKind::Cmp { src1, src2, .. } | OpKind::Test { src1, src2, .. } => {
            visit(src1);
            operand(&mut visit, src2);
        }
        OpKind::MulS {
            dst_lo,
            dst_hi,
            src1,
            src2,
            ..
        }
        | OpKind::MulU {
            dst_lo,
            dst_hi,
            src1,
            src2,
            ..
        } => {
            visit(dst_lo);
            dst_hi.iter_mut().for_each(&mut visit);
            visit(src1);
            operand(&mut visit, src2);
        }
        OpKind::Neg { dst, src, .. }
        | OpKind::Inc { dst, src, .. }
        | OpKind::Dec { dst, src, .. }
        | OpKind::Not { dst, src, .. }
        | OpKind::Bswap { dst, src, .. }
        | OpKind::Popcnt { dst, src, .. }
        | OpKind::CMove { dst, src, .. }
        | OpKind::ZeroExtend { dst, src, .. }
        | OpKind::SignExtend { dst, src, .. }
        | OpKind::Cwd { dst, src, .. } => {
            visit(dst);
            visit(src);
        }
        OpKind::Shl {
            dst, src, amount, ..
        }
        | OpKind::Shr {
            dst, src, amount, ..
        }
        | OpKind::Sar {
            dst, src, amount, ..
        }
        | OpKind::Rol {
            dst, src, amount, ..
        }
        | OpKind::Ror {
            dst, src, amount, ..
        } => {
            visit(dst);
            visit(src);
            operand(&mut visit, amount);
        }
        OpKind::Bt { src, index, .. } => {
            visit(src);
            operand(&mut visit, index);
        }
        OpKind::SetCC { dst, .. } => visit(dst),
        OpKind::Mov { dst, src, .. } => {
            visit(dst);
            operand(&mut visit, src);
        }
        OpKind::Lea { dst, addr } | OpKind::X86Lea { dst, addr, .. } => {
            visit(dst);
            visit_address(addr, &mut visit);
        }
        OpKind::Load { dst, addr, .. } => {
            visit(dst);
            visit_address(addr, &mut visit);
        }
        OpKind::Store { src, addr, .. } => {
            visit(src);
            visit_address(addr, &mut visit);
        }
        _ => return false,
    }
    true
}

fn visit_address(address: &mut Address, visit: &mut impl FnMut(&mut VReg)) {
    match address {
        Address::X86Addr16(inner) | Address::X86Addr32(inner) => visit_address(inner, visit),
        Address::Direct(base) | Address::BaseOffset { base, .. } => visit(base),
        Address::BaseIndexScale { base, index, .. } => {
            base.iter_mut().for_each(&mut *visit);
            visit(index);
        }
        Address::SegmentRel { base, index, .. } => {
            base.iter_mut().chain(index).for_each(visit);
        }
        Address::PcRel { .. } | Address::GpRel { .. } | Address::Absolute(_) => {}
    }
}

/// Bit of a register from R8 to R15.
fn bit_of(register: VReg) -> u8 {
    match register {
        VReg::Arch(ArchReg::X86(register)) => match register.gpr_index() {
            Some(number @ 8..=15) => 1 << (number - 8),
            _ => 0,
        },
        _ => 0,
    }
}

fn names(registers: impl IntoIterator<Item = VReg>) -> u8 {
    registers.into_iter().fold(0, |bits, r| bits | bit_of(r))
}

/// What a region does with the registers from R8 to R15.
#[derive(Default)]
struct Uses {
    /// Registers that it names, one bit each.
    named: u8,
    /// Those of them that have to stay in the host.
    fixed: u8,
    /// How often instructions name each of them.
    counts: [u64; 8],
    /// Host instructions that the registers of a probe save.
    gain: u64,
}

impl X86_64Lowerer {
    /// Permit the region to keep guest registers in the words of R16 to R31. The guest
    /// must not have APX. This needs [`Self::set_borrowed_registers`].
    pub fn set_spared_registers(&mut self, spared: SparedRegisters) {
        self.host_operands.spares = spared;
    }

    /// Bits of the registers from R8 to R15 that the last function has kept in the state.
    pub fn spared_registers(&self) -> u8 {
        self.host_operands.spared
    }

    /// Lower the function with registers in the state, if that is possible and useful.
    pub(in super::super::super) fn lower_with_spared_registers(
        &mut self,
        func: &SmirFunction,
    ) -> Option<LowerResult> {
        self.host_operands.spared = 0;
        let (renamed, spared) = self.spare_registers(func)?;
        self.host_operands.spared = spared;
        let lowered = self.lower_attempts(&renamed, X86BlockAnalyses::default());
        let lowered = lowered.ok().filter(|result| {
            let has_all = CANDIDATES.iter().filter(|r| self.is_spared(**r));
            has_all.clone().all(|r| self.lent_registers().contains(r))
                && self.lends_state_pointer()
                && result.relocations.is_empty()
        });
        if lowered.is_none() {
            self.host_operands.spared = 0;
        }
        lowered
    }

    /// Whether the last function keeps this register from R8 to R15 in the state.
    pub(super) fn is_spared(&self, register: PhysReg) -> bool {
        self.host_operands.spared >> (register.encoding() - 8) & 1 != 0
    }

    /// What the function does with its registers, where a block counts as often as
    /// `weights` says.
    fn uses_of(&self, func: &SmirFunction, weights: &dyn Fn(BlockId) -> u64) -> Uses {
        let mut uses = Uses::default();
        for block in &func.blocks {
            if self.native_exits.contains_key(&block.id) {
                continue;
            }
            let ends = names(terminator_reg_uses(&block.terminator));
            uses.named |= ends;
            uses.fixed |= ends;
            let registers = block.ops.iter().fold(0, |bits, op| {
                let registers = op.kind.dests().into_iter().chain(op.kind.source_vregs());
                bits | names(registers)
            });
            uses.named |= registers;
            if !self.lowers_operations(block.id) || !block.phis.is_empty() {
                uses.fixed |= registers | self.bytes_of(func, block);
                continue;
            }

            let mut copies = block.ops.iter().map(|op| op.kind.clone());
            if !copies.all(|mut kind| visit_registers(&mut kind, |_| {})) {
                uses.fixed |= registers | self.bytes_of(func, block);
            }
            let weight = weights(block.id);
            for register in (0..8).filter(|register| registers >> register & 1 != 0) {
                uses.counts[register] += weight;
            }
            uses.gain += weight * gain_of(block);
        }
        uses.named |= uses.fixed;
        uses
    }

    /// Registers that the encodings of the block can name.
    fn bytes_of(&self, func: &SmirFunction, block: &SmirBlock) -> u8 {
        let mut addresses: Vec<u64> = block.ops.iter().map(|op| op.guest_pc).collect();
        addresses.push(block.guest_pc);
        addresses.dedup();
        let bytes = |pc| func.x86_instruction_bytes.get(&(block.id, pc));
        let encodings = addresses.into_iter().filter_map(bytes);
        encodings.fold(0, |bits, bytes| bits | extended_registers(bytes.as_slice()))
    }

    /// The function with some registers in the state, so that it can lend as many as a
    /// probe needs, and the bits of these. `None` if it has enough of them already, if too
    /// many have to stay in the host, or if that would gain nothing.
    fn spare_registers(&self, func: &SmirFunction) -> Option<(SmirFunction, u8)> {
        let mode = self.host_operands.spares;
        if mode == SparedRegisters::Never
            || !self.host_operands.borrows
            || self.host_operands.is_disabled
            || !self.mem_helpers
            || func.attrs.x86_mode32
            || func.attrs.x86_mode16
        {
            return None;
        }
        let named = self.uses_of(func, &|_| 1).named;
        let free = named.count_zeros() as usize;
        let missing = MAX_BORROWED.checked_sub(free).filter(|&count| count > 0)?;

        let weights = block_weights(func);
        let uses = self.uses_of(func, &|block| weights.get(&block).copied().unwrap_or(1));
        // An address with one of the first registers is shorter.
        let mut choices: Vec<u8> = CANDIDATES
            .iter()
            .map(|register| register.encoding() - 8)
            .filter(|register| (uses.named & !uses.fixed) >> register & 1 != 0)
            .collect();
        choices.sort_by_key(|&register| uses.counts[usize::from(register)]);
        let chosen = choices.get(..missing)?;
        let users: u64 = chosen.iter().map(|&r| uses.counts[usize::from(r)]).sum();
        let cost = users * OPERAND_COST + PASS_COST;
        if mode == SparedRegisters::IfUseful && uses.gain <= cost {
            return None;
        }
        let spared = chosen.iter().fold(0, |bits, register| bits | 1 << register);
        Some((self.with_registers_in_state(func, spared)?, spared))
    }

    /// The function with register `n + 16` in place of each register `n` in `spared`.
    fn with_registers_in_state(&self, func: &SmirFunction, spared: u8) -> Option<SmirFunction> {
        let mut renamed = func.clone();
        let mut encodings = std::mem::take(&mut renamed.x86_instruction_bytes);
        let rename = |register: &mut VReg| {
            if bit_of(*register) & spared != 0
                && let VReg::Arch(ArchReg::X86(name)) = register
                && let Some(number) = name.gpr_index()
            {
                *name = X86Reg::gpr(number + 16);
            }
        };
        for block in &mut renamed.blocks {
            if self.native_exits.contains_key(&block.id) {
                continue;
            }
            let mut changed = None;
            for op in &mut block.ops {
                let registers = op.kind.dests().into_iter().chain(op.kind.source_vregs());
                if names(registers) & spared == 0 {
                    continue;
                }
                if !visit_registers(&mut op.kind, rename) {
                    return None;
                }
                debug_assert_eq!(
                    names(op.kind.dests().into_iter().chain(op.kind.source_vregs())) & spared,
                    0
                );
                if changed != Some(op.guest_pc)
                    && let Some(bytes) = encodings.get_mut(&(block.id, op.guest_pc))
                {
                    *bytes = bytes.with_registers_above_r15(spared)?;
                }
                changed = Some(op.guest_pc);
            }
        }
        renamed.x86_instruction_bytes = encodings;
        Some(renamed)
    }

    /// Store the spared registers in the state at an entry, or load them at an exit. The
    /// state pointer is in `state`, which can be one of them. Its value is in the word
    /// `saved` of the frame at an entry. No flag changes.
    pub(super) fn emit_spared_registers(&mut self, state: PhysReg, saved: i32, leaves: bool) {
        let slot = |register: PhysReg| i32::from(register.encoding() + 16) * 8;
        let others = CANDIDATES.into_iter().filter(|&register| register != state);
        let spared: Vec<_> = others.filter(|&other| self.is_spared(other)).collect();
        for register in spared {
            let mut emitter = X86Emitter::new(&mut self.code);
            if leaves {
                emitter.emit_mov_rm(register, state, slot(register), OpWidth::W64);
            } else {
                emitter.emit_mov_mr(state, slot(register), register, OpWidth::W64);
            }
        }
        if !self.is_spared(state) {
            return;
        }
        let mut emitter = X86Emitter::new(&mut self.code);
        if leaves {
            emitter.emit_mov_rm(state, state, slot(state), OpWidth::W64);
        } else {
            // The frame has the value, and another register is free already.
            let free = self.host_operands.borrowed.registers()[0];
            emitter.emit_mov_rm(free, PhysReg::Rbp, saved, OpWidth::W64);
            emitter.emit_mov_mr(state, slot(state), free, OpWidth::W64);
        }
    }
}

/// Host instructions that the block saves with registers for a probe.
fn gain_of(block: &SmirBlock) -> u64 {
    let in_state = |register: VReg| match register {
        VReg::Arch(ArchReg::X86(register)) => register
            .gpr_index()
            .is_some_and(|index| matches!(index, 4 | 5 | 16..=31)),
        _ => false,
    };
    let accesses = |kind: &OpKind| kind.reads_memory() || kind.writes_memory();
    let transfers = matches!(
        block.terminator,
        Terminator::Call { .. } | Terminator::Return { .. } | Terminator::IndirectBranchMem { .. }
    );
    if transfers || block.ops.iter().any(|op| accesses(&op.kind)) {
        return ACCESS_GAIN;
    }
    let uses_state = block.ops.iter().any(|op| {
        let registers = op.kind.dests().into_iter().chain(op.kind.source_vregs());
        registers.into_iter().any(in_state)
    });
    if uses_state { STATE_USE_GAIN } else { 0 }
}
