//! Accesses at addresses that the program contains.
//!
//! A register that a function loads with the address of a constant or of a variable
//! points at something else behind the next function. Its number tells little about
//! the page of these accesses, but the address does. [`constant_objects`] follows such
//! addresses to the operands that use them.
//!
//! An element of a table with an unknown index does not count. It can be in another
//! page than the constants next to the table.
//!
//! The result is a guess that decides about the speed of the code only. At the head
//! of a loop, the values from its last iteration do not count, so a pointer that
//! walks through a table has the address of its start.

use super::analysis::graph::{Graph, Structure};
use crate::hash::FastHashMap;
use crate::ir::SmirFunction;
use crate::ir::ops::OpKind;
use crate::ir::types::{Address, BlockId, SrcOperand, VReg};

/// Constants below this one are offsets and indices.
const LOWEST_ADDRESS: u64 = 1 << 16;

/// Registers with an address that the program contains.
type Objects = FastHashMap<VReg, u64>;

/// The addresses of the operands that the program contains, by block and position of
/// the operation.
pub fn constant_objects(function: &SmirFunction) -> FastHashMap<(BlockId, usize), u64> {
    let mut found = FastHashMap::default();
    let graph = Graph::new(function);
    let Some(entry) = graph.position(function.entry) else {
        return found;
    };
    let structure = Structure::new(&graph, entry);
    let mut objects_at: FastHashMap<usize, Objects> = FastHashMap::default();
    for &position in &structure.order[..structure.reachable] {
        let position = position as usize;
        let mut objects = objects_at.remove(&position).unwrap_or_default();
        let block = &function.blocks[position];
        for (index, op) in block.ops.iter().enumerate() {
            if let Some(object) = accessed(&op.kind, &objects) {
                found.insert((block.id, index), object);
            }
            let object = result(&op.kind, &objects);
            for dest in op.kind.dests() {
                match object {
                    Some(object) => objects.insert(dest, object),
                    None => objects.remove(&dest),
                };
            }
        }
        objects.retain(|register, _| matches!(register, VReg::Arch(_)));
        for &next in graph.successors(position) {
            let next = next as usize;
            if !structure.precedes(position, next) {
                continue;
            }
            objects_at
                .entry(next)
                .and_modify(|known| known.retain(|key, value| objects.get(key) == Some(value)))
                .or_insert_with(|| objects.clone());
        }
    }
    found
}

fn accessed(kind: &OpKind, objects: &Objects) -> Option<u64> {
    match kind {
        OpKind::Load { addr, .. }
        | OpKind::Store { addr, .. }
        | OpKind::VLoad { addr, .. }
        | OpKind::VStore { addr, .. } => object_at(addr, objects),
        _ => None,
    }
}

fn object_at(address: &Address, objects: &Objects) -> Option<u64> {
    let known = |register: &VReg| objects.get(register).copied();
    match address {
        Address::X86Addr32(address) | Address::X86Addr16(address) => object_at(address, objects),
        Address::Direct(base) => known(base),
        Address::BaseOffset { base, offset, .. } => Some(known(base)?.wrapping_add(*offset as u64)),
        Address::PcRel {
            offset,
            base: Some(base),
            ..
        } => Some(base.wrapping_add(*offset as u64)),
        Address::Absolute(address) => Some(*address),
        _ => None,
    }
}

/// The address that an operation computes.
fn result(kind: &OpKind, objects: &Objects) -> Option<u64> {
    let known = |register: &VReg| objects.get(register).copied();
    let is_address = |value: &u64| (LOWEST_ADDRESS..LOWEST_ADDRESS.wrapping_neg()).contains(value);
    match kind {
        OpKind::Mov { src, .. } => match src {
            SrcOperand::Reg(register) => known(register),
            SrcOperand::Imm(value) => Some(*value as u64).filter(is_address),
            _ => None,
        },
        OpKind::Add {
            src1,
            src2: SrcOperand::Imm(value),
            ..
        } => Some(known(src1)?.wrapping_add(*value as u64)),
        OpKind::Sub {
            src1,
            src2: SrcOperand::Imm(value),
            ..
        } => Some(known(src1)?.wrapping_sub(*value as u64)),
        OpKind::Lea { addr, .. } | OpKind::X86Lea { addr, .. } => object_at(addr, objects),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::SmirOp;
    use crate::ir::types::{ArchReg, FunctionId, MemWidth, OpId, OpWidth, RiscVReg, SignExtend};
    use crate::ir::{SmirBlock, Terminator};

    const TABLE: u64 = 0x12_3000;

    fn x(number: u8) -> VReg {
        VReg::Arch(ArchReg::RiscV(RiscVReg::X(number)))
    }

    fn load(addr: Address) -> OpKind {
        OpKind::Load {
            dst: x(1),
            addr,
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }
    }

    fn mov(dst: VReg, src: SrcOperand) -> OpKind {
        OpKind::Mov {
            dst,
            src,
            width: OpWidth::W64,
        }
    }

    fn add(dst: VReg, src1: VReg, src2: SrcOperand) -> OpKind {
        OpKind::Add {
            dst,
            src1,
            src2,
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }
    }

    fn table(offset: i64) -> SrcOperand {
        SrcOperand::Imm(TABLE as i64 + offset)
    }

    /// The accesses in blocks with their successors, as block, position and object.
    fn found(blocks: Vec<(Vec<OpKind>, &[u32])>) -> Vec<(u32, usize, u64)> {
        let mut function = SmirFunction::new(FunctionId(0), BlockId(0), 0);
        for (index, (kinds, targets)) in blocks.into_iter().enumerate() {
            let mut block = SmirBlock::new(BlockId(index as u32), index as u64);
            for (position, kind) in kinds.into_iter().enumerate() {
                block.push_op(SmirOp::new(OpId(position as u16), index as u64, kind));
            }
            block.terminator = match *targets {
                [] => Terminator::Return { values: Vec::new() },
                [target] => Terminator::Branch {
                    target: BlockId(target),
                },
                [first, second] => Terminator::CondBranch {
                    cond: VReg::virt(0),
                    true_target: BlockId(first),
                    false_target: BlockId(second),
                },
                _ => unreachable!("a test block has at most two successors"),
            };
            function.add_block(block);
        }
        let accesses = constant_objects(&function);
        let mut found: Vec<_> = accesses
            .into_iter()
            .map(|((block, position), object)| (block.0, position, object))
            .collect();
        found.sort_unstable();
        found
    }

    #[test]
    fn sums_of_constants_are_followed() {
        let ops = vec![
            mov(x(5), table(0)),
            add(x(6), x(5), SrcOperand::Imm(0x2000)),
            add(x(7), x(6), SrcOperand::Reg(x(10))),
            load(Address::base_off(x(5), 8)),
            load(Address::Direct(x(6))),
            load(Address::Absolute(TABLE + 1)),
            // The index can lead to another page.
            load(Address::Direct(x(7))),
            load(Address::sib(Some(x(5)), x(10), 8, 16)),
            // X5 has another value now.
            mov(x(5), SrcOperand::Reg(x(10))),
            load(Address::Direct(x(5))),
            // The result of a load has replaced X1.
            mov(x(1), table(0)),
            load(Address::Direct(x(1))),
            load(Address::Direct(x(1))),
            // An offset is not an address.
            mov(x(8), SrcOperand::Imm(-8)),
            load(Address::Direct(x(8))),
        ];
        assert_eq!(
            found(vec![(ops, &[])]),
            [
                (0, 3, TABLE + 8),
                (0, 4, TABLE + 0x2000),
                (0, 5, TABLE + 1),
                (0, 11, TABLE),
            ]
        );
    }

    #[test]
    fn all_paths_to_an_access_must_have_the_same_object() {
        let blocks = |other: i64| {
            vec![
                (vec![mov(x(6), table(0))], &[1u32, 2] as &[u32]),
                (vec![mov(x(5), table(0))], &[3]),
                (vec![mov(x(5), table(other))], &[3]),
                (
                    vec![load(Address::Direct(x(5))), load(Address::Direct(x(6)))],
                    &[],
                ),
            ]
        };
        assert_eq!(found(blocks(0)), [(3, 0, TABLE), (3, 1, TABLE)]);
        assert_eq!(found(blocks(0x4000)), [(3, 1, TABLE)]);
    }

    #[test]
    fn a_pointer_that_a_loop_moves_has_the_address_of_its_start() {
        let step = add(x(5), x(5), SrcOperand::Imm(8));
        let blocks = vec![
            (vec![mov(x(5), table(0))], &[1u32] as &[u32]),
            (vec![load(Address::Direct(x(5))), step], &[1, 2]),
            (vec![], &[]),
        ];
        assert_eq!(found(blocks), [(1, 0, TABLE)]);
    }
}
