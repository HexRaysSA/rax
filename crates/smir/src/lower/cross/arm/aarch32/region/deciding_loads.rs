//! Loads that decide a branch close behind them.
//!
//! The host guesses the direction of a branch that depends on loaded data. A wrong
//! guess costs the time until the load has completed, so such a load gains from an
//! address that is known early. [`crate::optimize::deciding_loads`] has the same
//! rules for SMIR.
//!
//! These loads expect the distance between guest and host addresses that the last
//! ones through the same base register had. A wrong expectation costs time, never
//! correctness, so an operation that this analysis does not know ends the search
//! without harm.

use std::collections::VecDeque;

use super::effects::Registers;
use super::op::{Address, Insn, Offset, Op, Operand2, Value};
use super::pairs::Position;
use super::{Block, Region};
use crate::abi::aarch32::region::A32_CONSTANT_DISTANCE;

/// Instructions behind a load up to the branch. The host has found the value of an
/// earlier load when it reaches the branch.
const DISTANCE: usize = 16;

const SP: u8 = 13;

/// The loads of a region that decide a branch, in the order in which the searches
/// find them.
#[derive(Debug, Default)]
pub(super) struct DecidingLoads(Vec<Position>);

impl DecidingLoads {
    /// `successors` are the blocks that can follow each block.
    pub(super) fn find(region: &Region, successors: &[Vec<usize>]) -> Self {
        let mut previous = vec![Vec::new(); region.blocks.len()];
        for (block, following) in successors.iter().enumerate() {
            for &next in following {
                previous[next].push(block);
            }
        }
        let mut found = Vec::new();
        for (index, block) in region.blocks.iter().enumerate() {
            let Some(start) = Search::of_branch(block) else {
                continue;
            };
            // The first arrival at a block has the shortest way to the branch.
            let mut reached = vec![false; region.blocks.len()];
            let mut searches = VecDeque::from([(index, block.insns.len(), start)]);
            while let Some((index, end, mut search)) = searches.pop_front() {
                let insns = region.blocks[index].insns[..end].iter().enumerate();
                for (position, insn) in insns.rev() {
                    if search.is_done() {
                        break;
                    }
                    let at = (index, position);
                    if search.visit(insn) && !found.contains(&at) {
                        found.push(at);
                    }
                }
                if search.is_done() {
                    continue;
                }
                for &before in &previous[index] {
                    if !std::mem::replace(&mut reached[before], true) {
                        let end = region.blocks[before].insns.len();
                        searches.push_back((before, end, search.clone()));
                    }
                }
            }
        }
        DecidingLoads(found)
    }

    /// Whether the load at a position decides a branch.
    pub(super) fn contains(&self, at: Position) -> bool {
        self.0.contains(&at)
    }

    /// The number of the distance that the instruction at a position expects, if it
    /// is a load that decides a branch.
    pub(super) fn distance_of_load(&self, at: Position, op: &Op) -> Option<usize> {
        if !self.contains(at) {
            return None;
        }
        match op {
            Op::Load { address, .. } | Op::LoadDual { address, .. } => {
                match (address.base, address.offset) {
                    (Value::Const(_), Offset::Reg { .. }) => Some(A32_CONSTANT_DISTANCE),
                    (base, _) => distance_of(base),
                }
            }
            Op::LoadMultiple { transfer, .. } => distance_of(Value::Reg(transfer.rn)),
            _ => None,
        }
    }
}

/// The number of the distance of the object at an address. A constant address is
/// known early. The stack has no distance, since the accesses to it seldom decide a
/// branch that is hard to guess.
pub(super) fn distance_of(base: Value) -> Option<usize> {
    match base {
        Value::Reg(register) => (register != SP).then_some(usize::from(register)),
        Value::Const(_) => None,
    }
}

/// The registers and flags that decide a branch at a position in front of it.
#[derive(Clone)]
struct Search {
    registers: Registers,
    flags: bool,
    distance: usize,
}

impl Search {
    /// The search behind the branch that ends a block, if its direction or its
    /// target depends on data.
    fn of_branch(block: &Block) -> Option<Self> {
        let last = block.insns.last()?;
        let is_register = matches!(last.op, Op::CompareBranch { .. });
        (is_register || last.condition.is_some()).then_some(Search {
            registers: if is_register { sources(&last.op) } else { 0 },
            flags: last.condition.is_some(),
            distance: 0,
        })
    }

    fn is_done(&self) -> bool {
        self.distance >= DISTANCE || (self.registers == 0 && !self.flags)
    }

    /// Continues in front of an instruction. Returns whether it is a load that
    /// decides the branch.
    fn visit(&mut self, insn: &Insn) -> bool {
        self.distance += 1;
        let written = insn.op.registers_written();
        let writes_flags = insn.op.flags_written() != 0;
        if self.registers & written == 0 && !(self.flags && writes_flags) {
            return false;
        }
        let loads = self.registers & loaded(&insn.op) != 0;
        if insn.condition.is_none() {
            self.registers &= !written;
            self.flags &= !writes_flags;
        }
        self.flags |= insn.condition.is_some() || insn.op.flags_read() != 0;
        self.registers |= sources(&insn.op);
        loads
    }
}

/// The registers that a load takes from memory.
fn loaded(op: &Op) -> Registers {
    match op {
        Op::Load { address, .. } | Op::LoadDual { address, .. } => {
            let base = address.written_base().map_or(0, |base| 1 << base);
            op.registers_written() & !base
        }
        Op::LoadMultiple { transfer, .. } => transfer.list & 0x7fff,
        _ => 0,
    }
}

/// The registers from which the operations in front of a branch compute.
fn sources(op: &Op) -> Registers {
    let one = |register: u8| 1 << register;
    let of_value = |value: Value| match value {
        Value::Reg(register) => one(register),
        Value::Const(_) => 0,
    };
    let of_address = |address: &Address| {
        let index = match address.offset {
            Offset::Reg { rm, .. } => one(rm),
            Offset::Const(_) => 0,
        };
        of_value(address.base) | index
    };
    match *op {
        Op::Alu {
            kind, rn, operand2, ..
        } => {
            let first = if kind.is_unary() { 0 } else { of_value(rn) };
            first
                | match operand2 {
                    Operand2::Const { .. } => 0,
                    Operand2::Reg(rm) | Operand2::Shift { rm, .. } | Operand2::Rrx { rm } => {
                        one(rm)
                    }
                    Operand2::ShiftReg { rm, rs, .. } => one(rm) | one(rs),
                }
        }
        Op::MoveTop { rd, .. } => one(rd),
        Op::Multiply { rn, rm, ra, .. } => one(rn) | one(rm) | ra.map_or(0, one),
        Op::CountLeadingZeros { rm, .. }
        | Op::ReverseBytes { rm, .. }
        | Op::ReverseBytes16 { rm, .. }
        | Op::ReverseBits { rm, .. } => one(rm),
        Op::BitfieldExtract { rn, .. } => one(rn),
        Op::BitfieldInsert { rd, rn, .. } => one(rd) | rn.map_or(0, one),
        Op::Extend { rn, rm, .. } => one(rm) | rn.map_or(0, one),
        Op::Load { ref address, .. } | Op::LoadDual { ref address, .. } => of_address(address),
        Op::LoadMultiple { transfer, .. } => one(transfer.rn),
        Op::CompareBranch { rn, .. } => one(rn),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit::successors;
    use super::super::tests::{a32_block, config};
    use super::*;
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    /// The loads of consecutive blocks that decide a branch, with the numbers of
    /// their distances.
    fn found(blocks: &[&[u32]]) -> Vec<(Position, Option<usize>)> {
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let mut pc = 0x8000;
        let mut region = Region { blocks: Vec::new() };
        for words in blocks {
            region.blocks.push(a32_block(&config, pc, words));
            pc += 4 * words.len() as u32;
        }
        let successors: Vec<_> = (0..blocks.len())
            .map(|index| successors(&region, index))
            .collect();
        let loads = DecidingLoads::find(&region, &successors);
        let mut found: Vec<_> = (loads.0.iter())
            .map(|&(block, position)| {
                let op = &region.blocks[block].insns[position].op;
                let at = (block, position);
                (at, loads.distance_of_load(at, op))
            })
            .collect();
        found.sort_unstable();
        found
    }

    #[test]
    fn a_compared_value_decides() {
        // ldr r3, [r0, #8]; ldr r4, [r0, #12]; cmp r1, r3; bge +8
        let words = [0xe590_3008, 0xe590_400c, 0xe151_0003, 0xaa00_0002];
        assert_eq!(found(&[&words]), [((0, 0), Some(0))]);
        // ldr r3, [r0, #8]; cmp r1, r3; mov r2, r1; b +8
        let words = [0xe590_3008, 0xe151_0003, 0xe1a0_2001, 0xea00_0002];
        assert_eq!(found(&[&words]), []);
        // ldr r3, [r0, #8]; cmp r1, r3; bxge lr
        let words = [0xe590_3008, 0xe151_0003, 0xa12f_ff1e];
        assert_eq!(found(&[&words]), [((0, 0), Some(0))]);
    }

    /// The address of a load that decides comes from another load, and that of a
    /// table is a constant.
    #[test]
    fn the_search_goes_through_addresses() {
        // ldr r3, [r5]; add r3, r3, #4; ldrb r2, [r3, r6]!; cmp r2, #0; bne +8
        let words = [
            0xe595_3000,
            0xe283_3004,
            0xe7f3_2006,
            0xe352_0000,
            0x1a00_0002,
        ];
        assert_eq!(found(&[&words]), [((0, 0), Some(5)), ((0, 2), Some(3))]);
        // ldr r2, [pc, r2, lsl #2]; cmp r2, #0; bne +8
        let words = [0xe79f_2102, 0xe352_0000, 0x1a00_0002];
        assert_eq!(found(&[&words]), [((0, 0), Some(A32_CONSTANT_DISTANCE))]);
        // ldr r2, [pc, #8]; ldr r3, [sp]; cmp r2, r3; bne +8
        let words = [0xe59f_2008, 0xe59d_3000, 0xe152_0003, 0x1a00_0002];
        assert_eq!(found(&[&words]), [((0, 0), None), ((0, 1), None)]);
    }

    /// The new value of a base register does not come from memory.
    #[test]
    fn a_written_base_is_not_loaded() {
        // ldr r3, [r0], #4; cmp r0, r1; bne +8
        let words = [0xe490_3004, 0xe150_0001, 0x1a00_0002];
        assert_eq!(found(&[&words]), []);
    }

    /// A function that tests a pointer first is called behind the load of it.
    #[test]
    fn the_search_goes_on_in_front_of_all_ways_to_a_block() {
        let test: &[u32] = &[0xe350_0000, 0x0a00_0004]; // cmp r0, #0; beq +16
        let follow: &[u32] = &[0xe590_0004, 0xeaff_fffb]; // ldr r0, [r0, #4]; b test
        assert_eq!(found(&[test, follow]), [((1, 0), Some(0))]);
        let load: &[u32] = &[0xe595_0004, 0xe1a0_1002]; // ldr r0, [r5, #4]; mov r1, r2
        assert_eq!(
            found(&[load, test, follow]),
            [((0, 0), Some(5)), ((2, 0), Some(0))]
        );
        // The value has arrived long before the branch.
        let mut long = vec![0xe595_0004];
        long.extend([0xe1a0_1002; DISTANCE]);
        assert_eq!(found(&[&long, test]), []);
    }

    /// A value that an instruction might replace still decides.
    #[test]
    fn a_conditional_write_keeps_the_older_value() {
        // ldr r3, [r5]; cmp r1, #0; ldrne r3, [r6]; cmp r3, #0; beq +8
        let words = [
            0xe595_3000,
            0xe351_0000,
            0x1596_3000,
            0xe353_0000,
            0x0a00_0002,
        ];
        assert_eq!(found(&[&words]), [((0, 0), Some(5)), ((0, 2), Some(6))]);
    }
}
