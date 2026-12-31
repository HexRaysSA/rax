//! Accesses of a straight path that use one address translation.
//!
//! The instructions of a function reach its stack frame and the fields of an
//! object through a few registers and constants. [`shared_pages`] follows the
//! values of the registers along a path and finds the accesses with a constant
//! distance from an earlier one, the leader. A lowerer can let the lookup of the
//! leader check all of these bytes, and keep the translation for the others. If
//! the lookup fails, a second copy of the path performs every access on its own.
//!
//! A path is a sequence of blocks in which each one is the only way into the next.
//! It can leave through the branches of its blocks. An access behind such a branch
//! may never happen, so the leader does not look for its rights and its alignment.
//!
//! The analysis knows nothing about the memory of the guest. The lowerer decides
//! how long a translation stays valid, and ends the path in front of an
//! instruction that can end this.

use std::ops::Range;

use super::analysis::accesses::{ABSOLUTE, Values, ordinary_access};
use super::page_loops::Alignment;
use crate::ir::ops::OpKind;
use crate::ir::types::Address;
use crate::ir::{SmirBlock, Terminator};

/// Bits of an address that select its page. Larger pages consist of these.
const PAGE_MASK: i64 = !0xFFF;

/// Adjacent blocks of a path whose accesses use one translation.
#[derive(Clone, Debug)]
pub struct PathUnit {
    /// Positions in the path.
    pub blocks: Range<usize>,
    /// Whether its lookup can keep the translation for others.
    pub leads: bool,
    /// Whether it can use the translation of another one.
    pub follows: bool,
    /// Address and size of an access of its terminator, and whether that writes.
    pub transfer: Option<(Address, u32, bool)>,
}

/// Which accesses share a translation.
#[derive(Clone, Copy, Debug)]
pub struct SharedPageRules {
    /// Most bytes from the first to the last one that the lookup checks. Constant
    /// addresses share a translation in the whole page.
    pub span: i64,
    /// Most blocks from the leader to an access that uses its translation.
    pub distance: usize,
    /// Most translations at once.
    pub slots: usize,
}

/// A translation that several units use.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedPage {
    /// Number of the unit that looks it up, and of the others in their order.
    pub leader: usize,
    pub followers: Vec<usize>,
    /// The bytes of all accesses, as distances from the first byte of the leader.
    pub bytes: Range<i64>,
    /// Some of the accesses write, so the translation has to be one for writes.
    pub writes: bool,
    /// The first byte of the leader plus the distance has to be a multiple.
    pub alignment: Option<Alignment>,
    /// Number of the translation among those that the path needs at once.
    pub slot: usize,
}

/// The accesses of a unit: an address as a distance from a root value.
struct UnitAccess {
    root: u32,
    bytes: Range<i64>,
    writes: bool,
    alignment: Option<Alignment>,
}

/// A leader with the units that have joined it. All distances start at the root.
struct Group {
    root: u32,
    first_byte: i64,
    /// Branches of the path in front of the leader.
    branches: usize,
    page: SharedPage,
}

impl UnitAccess {
    /// Join the accesses of one unit. `None` if they have no constant distance.
    fn join(self, other: Self) -> Option<Self> {
        let alignment = match (self.alignment, other.alignment) {
            (Some(known), Some(needed)) => Some(known.and(needed)?),
            (known, needed) => known.or(needed),
        };
        (self.root == other.root).then(|| Self {
            root: self.root,
            bytes: join_ranges(&self.bytes, &other.bytes),
            writes: self.writes || other.writes,
            alignment,
        })
    }

    /// The accesses of the unit in `path`, and the values behind them. `None` if
    /// there are none, or some that no single translation covers.
    fn of(unit: &PathUnit, path: &[&SmirBlock], values: &mut Values) -> Option<Self> {
        let mut found: Option<Self> = None;
        let mut is_covered = true;
        let mut add = |access: Option<Self>| {
            found = match (found.take(), access) {
                (Some(known), Some(access)) => known.join(access),
                (_, access) => access,
            };
            is_covered &= found.is_some();
        };
        for block in &path[unit.blocks.clone()] {
            let mut checked: Option<(&Address, u8)> = None;
            for op in &block.ops {
                if let OpKind::X86CheckAlignment { addr, alignment } = &op.kind {
                    checked = Some((addr, *alignment));
                } else if let Some((address, bytes, writes)) = ordinary_access(&op.kind) {
                    let known = checked.filter(|&(checked, _)| checked == address);
                    let alignment = known.map(|(_, alignment)| alignment);
                    let location = values.location(address);
                    add(Self::at(location, bytes, writes, alignment));
                } else if op.kind.reads_memory() || op.kind.writes_memory() {
                    add(None);
                }
                values.step(&op.kind);
            }
        }
        if let Some((address, bytes, writes)) = &unit.transfer {
            add(Self::at(values.location(address), *bytes, *writes, None));
        }
        found.filter(|_| is_covered)
    }

    fn at(
        location: Option<(u32, i64)>,
        bytes: u32,
        writes: bool,
        alignment: Option<u8>,
    ) -> Option<Self> {
        let (root, distance) = location?;
        Some(Self {
            root,
            bytes: distance..distance.checked_add(i64::from(bytes))?,
            writes,
            alignment: alignment.map(|bytes| Alignment { bytes, distance }),
        })
    }
}

impl Group {
    /// Let the unit use the translation if the lookup of the leader can check its
    /// bytes. `branches` counts the branches of the path in front of the unit.
    fn accept(
        &mut self,
        unit: usize,
        access: &UnitAccess,
        branches: usize,
        rules: &SharedPageRules,
    ) -> bool {
        let bytes = join_ranges(&self.page.bytes, &access.bytes);
        let fits = if access.root == ABSOLUTE {
            // The lookup would fail each time for two pages.
            bytes.start & PAGE_MASK == bytes.end.wrapping_sub(1) & PAGE_MASK
        } else {
            let span = bytes.end.checked_sub(bytes.start);
            span.is_some_and(|span| span <= rules.span)
        };
        if self.root != access.root || !fits {
            return false;
        }
        let writes = self.page.writes || access.writes;
        let alignment = match (self.page.alignment, access.alignment) {
            (Some(known), Some(needed)) => match known.and(needed) {
                Some(both) => Some(both),
                None => return false,
            },
            (known, needed) => known.or(needed),
        };
        let needs_more = writes != self.page.writes || alignment != self.page.alignment;
        if needs_more && branches != self.branches {
            return false;
        }
        self.page.bytes = bytes;
        self.page.writes = writes;
        self.page.alignment = alignment;
        self.page.followers.push(unit);
        true
    }

    /// The result, with distances from the leader.
    fn finish(self) -> Option<SharedPage> {
        let Self {
            first_byte,
            mut page,
            ..
        } = self;
        let Range { start, end } = page.bytes;
        page.bytes = start.checked_sub(first_byte)?..end.checked_sub(first_byte)?;
        if let Some(alignment) = &mut page.alignment {
            alignment.distance = alignment.distance.wrapping_sub(first_byte);
        }
        Some(page)
    }
}

fn join_ranges(a: &Range<i64>, b: &Range<i64>) -> Range<i64> {
    a.start.min(b.start)..a.end.max(b.end)
}

/// Find the accesses of a path that can share translations, in the order of the
/// leaders. `units` covers every block of the path in its order. An access joins
/// the last leader that accepts it. O(N * L) for `N` operations and `L` leaders.
pub fn shared_pages(
    path: &[&SmirBlock],
    units: &[PathUnit],
    rules: &SharedPageRules,
) -> Vec<SharedPage> {
    let mut values = Values::default();
    let mut groups: Vec<Group> = Vec::new();
    let mut branches = 0;
    for (number, unit) in units.iter().enumerate() {
        if let Some(access) = UnitAccess::of(unit, path, &mut values) {
            let first_block = unit.blocks.start;
            let is_near = |group: &Group| {
                let leader = units[group.page.leader].blocks.start;
                first_block - leader <= rules.distance
            };
            let mut near = groups.iter_mut().rev().take_while(|group| is_near(group));
            let joined =
                unit.follows && near.any(|group| group.accept(number, &access, branches, rules));
            if !joined && unit.leads {
                groups.push(Group {
                    root: access.root,
                    first_byte: access.bytes.start,
                    branches,
                    page: SharedPage {
                        leader: number,
                        followers: Vec::new(),
                        bytes: access.bytes,
                        writes: access.writes,
                        alignment: access.alignment,
                        slot: 0,
                    },
                });
            }
        }
        let leaves = |block: &&&SmirBlock| !matches!(block.terminator, Terminator::Branch { .. });
        branches += path[unit.blocks.clone()].iter().filter(leaves).count();
    }

    // The last unit that uses each slot.
    let mut uses: Vec<usize> = Vec::new();
    let mut pages = Vec::new();
    for mut page in groups.into_iter().filter_map(Group::finish) {
        let Some(&last) = page.followers.last() else {
            continue;
        };
        let free = uses.iter().position(|&last| last < page.leader);
        page.slot = free.unwrap_or(uses.len());
        if page.slot == rules.slots {
            continue;
        }
        match free {
            Some(slot) => uses[slot] = last,
            None => uses.push(last),
        }
        pages.push(page);
    }
    pages
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::flags::FlagUpdate;
    use crate::ir::ops::SmirOp;
    use crate::ir::types::{
        ArchReg, BlockId, DispSize, MemWidth, OpId, OpWidth, SignExtend, SrcOperand, VReg,
        VecWidth, X86Reg,
    };

    const RULES: SharedPageRules = SharedPageRules {
        span: 128,
        distance: 8,
        slots: 2,
    };

    fn reg(register: X86Reg) -> VReg {
        VReg::Arch(ArchReg::X86(register))
    }

    fn at(base: X86Reg, offset: i64) -> Address {
        Address::BaseOffset {
            base: reg(base),
            offset,
            disp_size: DispSize::Auto,
        }
    }

    fn load(dst: X86Reg, addr: Address) -> Vec<OpKind> {
        vec![OpKind::Load {
            dst: reg(dst),
            addr,
            width: MemWidth::B8,
            sign: SignExtend::Zero,
        }]
    }

    fn store(addr: Address) -> Vec<OpKind> {
        vec![OpKind::Store {
            src: reg(X86Reg::Rax),
            addr,
            width: MemWidth::B4,
        }]
    }

    /// A load of 16 bytes that need their natural alignment.
    fn aligned(addr: Address) -> Vec<OpKind> {
        vec![
            OpKind::X86CheckAlignment {
                addr: addr.clone(),
                alignment: 16,
            },
            OpKind::VLoad {
                dst: reg(X86Reg::Xmm(0)),
                addr,
                width: VecWidth::V128,
            },
        ]
    }

    fn add(dst: X86Reg, src: X86Reg, value: i64) -> Vec<OpKind> {
        vec![OpKind::Add {
            dst: reg(dst),
            src1: reg(src),
            src2: SrcOperand::Imm(value),
            width: OpWidth::W64,
            flags: FlagUpdate::None,
        }]
    }

    /// Stands for a conditional branch out of the path.
    fn branch() -> Vec<OpKind> {
        Vec::new()
    }

    /// The pages of a path with one instruction in each block and each unit.
    fn pages(instructions: Vec<Vec<OpKind>>, rules: &SharedPageRules) -> Vec<SharedPage> {
        let count = instructions.len() as u32;
        let blocks: Vec<SmirBlock> = instructions
            .into_iter()
            .zip(0..)
            .map(|(kinds, index)| {
                let mut block = SmirBlock::new(BlockId(index), u64::from(index));
                let next = BlockId(index + 1);
                block.terminator = if kinds.is_empty() {
                    Terminator::CondBranch {
                        cond: reg(X86Reg::Rcx),
                        true_target: BlockId(count + 1),
                        false_target: next,
                    }
                } else {
                    Terminator::Branch { target: next }
                };
                for (kind, id) in kinds.into_iter().zip(0..) {
                    block.push_op(SmirOp::new(OpId(id), u64::from(index), kind));
                }
                block
            })
            .collect();
        let path: Vec<&SmirBlock> = blocks.iter().collect();
        let units: Vec<PathUnit> = (0..path.len()).map(unit).collect();
        shared_pages(&path, &units, rules)
    }

    fn unit(index: usize) -> PathUnit {
        PathUnit {
            blocks: index..index + 1,
            leads: true,
            follows: true,
            transfer: None,
        }
    }

    /// Leader, followers and bytes.
    fn shapes(pages: &[SharedPage]) -> Vec<(usize, &[usize], Range<i64>)> {
        let shape = |page: &'_ SharedPage| page.bytes.clone();
        pages
            .iter()
            .map(|page| (page.leader, page.followers.as_slice(), shape(page)))
            .collect()
    }

    use X86Reg::{Rax, Rbx, Rcx, Rdi, Rsi, Rsp};

    #[test]
    fn accesses_with_a_constant_distance_share_a_page() {
        let found = pages(
            vec![
                load(Rcx, at(Rax, 0)),
                // The base of the next one is a copy that has moved.
                add(Rdi, Rax, 8),
                add(Rax, Rax, -16),
                load(Rsi, at(Rdi, -4)),
                load(Rax, at(Rax, 0)),
                // The base is new.
                load(Rbx, at(Rax, 0)),
                load(Rbx, at(Rax, 8)),
            ],
            &RULES,
        );
        assert_eq!(
            shapes(&found),
            [(0, &[3, 4][..], -16..12), (5, &[6][..], 0..16)]
        );
        assert_eq!(found[1].slot, 0, "the first page has no other use");
    }

    #[test]
    fn an_index_and_a_constant_address_are_values_like_a_base() {
        let element = |scale, disp| Address::BaseIndexScale {
            base: Some(reg(Rbx)),
            index: reg(Rcx),
            scale,
            disp,
            disp_size: DispSize::Auto,
        };
        let relative = |offset| Address::PcRel {
            offset,
            disp_size: DispSize::Disp32,
            base: Some(0x1000),
        };
        let found = pages(
            vec![
                load(Rax, element(4, 0)),
                add(Rcx, Rcx, 2),
                load(Rax, element(4, 0)),
                load(Rax, element(8, 0)),
                store(relative(0x20)),
                store(Address::Absolute(0x1010)),
            ],
            &RULES,
        );
        assert_eq!(
            shapes(&found),
            [(0, &[2][..], 0..16), (4, &[5][..], -16..4)]
        );
    }

    #[test]
    fn constant_addresses_share_one_page_and_no_two() {
        let load = |address| load(Rax, Address::Absolute(address));
        let far = pages(vec![load(0x5000), load(0x5FF8), load(0x5010)], &RULES);
        assert_eq!(shapes(&far), [(0, &[1, 2][..], 0..0x1000)]);

        // The bytes of the second access are in both pages.
        let addresses = [0x5FF0, 0x5FF9, 0x6008, 0x5FE8, 0x6000];
        let found = pages(addresses.map(load).to_vec(), &RULES);
        assert_eq!(shapes(&found), [(0, &[3][..], -8..8), (2, &[4][..], -8..8)]);
    }

    #[test]
    fn an_access_behind_a_branch_asks_for_no_other_rights() {
        let path = |between: Vec<OpKind>, last: Vec<OpKind>| {
            vec![load(Rcx, at(Rsp, 0)), between, last, load(Rcx, at(Rsp, 24))]
        };
        let other = || add(Rsi, Rsi, 1);
        for last in [store(at(Rsp, 16)), aligned(at(Rsp, 16))] {
            let found = pages(path(other(), last.clone()), &RULES);
            assert_eq!(shapes(&found), [(0, &[2, 3][..], 0..32)]);
            let is_store = last.len() == 1;
            let distance = 16;
            let alignment = (!is_store).then_some(Alignment {
                bytes: 16,
                distance,
            });
            assert_eq!((found[0].writes, found[0].alignment), (is_store, alignment));

            // It leads the ones behind it, which can use its rights.
            let found = pages(path(branch(), last), &RULES);
            assert_eq!(shapes(&found), [(2, &[3][..], 0..16)]);
        }
        let found = pages(path(branch(), load(Rax, at(Rsp, 16))), &RULES);
        assert_eq!(shapes(&found), [(0, &[2, 3][..], 0..32)]);
        assert!(!found[0].writes);
    }

    #[test]
    fn alignments_that_exclude_each_other_do_not_join() {
        let found = pages(
            vec![
                aligned(at(Rsp, 0)),
                aligned(at(Rsp, 8)),
                aligned(at(Rsp, 32)),
            ],
            &RULES,
        );
        assert_eq!(shapes(&found), [(0, &[2][..], 0..48)]);
        let alignment = Alignment {
            bytes: 16,
            distance: 0,
        };
        assert_eq!(found[0].alignment, Some(alignment));
    }

    #[test]
    fn a_page_has_a_limit_for_its_bytes_and_for_the_distance() {
        let far = vec![
            load(Rcx, at(Rsp, 0)),
            load(Rcx, at(Rsp, 121)),
            load(Rcx, at(Rsp, 200)),
        ];
        assert_eq!(shapes(&pages(far, &RULES)), [(1, &[2][..], 0..87)]);

        let mut late = vec![load(Rcx, at(Rsp, 0))];
        late.extend((0..7).map(|_| add(Rsi, Rsi, 1)));
        late.push(load(Rcx, at(Rsp, 8)));
        assert_eq!(shapes(&pages(late.clone(), &RULES)), [(0, &[8][..], 0..16)]);
        late.insert(1, add(Rsi, Rsi, 1));
        assert_eq!(shapes(&pages(late, &RULES)), []);
    }

    #[test]
    fn pages_that_overlap_have_their_own_slots() {
        let path = |registers: &[X86Reg]| {
            let first = registers.iter().map(|&base| load(Rax, at(base, 0)));
            let second = registers.iter().map(|&base| load(Rax, at(base, 8)));
            first.chain(second).collect::<Vec<_>>()
        };
        let slots = |registers: &[X86Reg]| {
            let pages = pages(path(registers), &RULES);
            let slots = pages.iter().map(|page| (page.leader, page.slot));
            slots.collect::<Vec<_>>()
        };
        assert_eq!(slots(&[Rbx, Rcx]), [(0, 0), (1, 1)]);
        assert_eq!(slots(&[Rbx, Rcx, Rsi]), [(0, 0), (1, 1)]);
    }

    #[test]
    fn the_accesses_of_one_unit_need_one_root() {
        let mut blocks: Vec<SmirBlock> = Vec::new();
        for (index, kinds) in [
            load(Rcx, at(Rsp, 0)),
            load(Rsi, at(Rsp, 8)),
            load(Rcx, at(Rsp, 16)),
            load(Rcx, at(Rsi, 24)),
        ]
        .into_iter()
        .enumerate()
        {
            let mut block = SmirBlock::new(BlockId(index as u32), index as u64);
            block.terminator = Terminator::Branch {
                target: BlockId(index as u32 + 1),
            };
            for kind in kinds {
                block.push_op(SmirOp::new(OpId(0), index as u64, kind));
            }
            blocks.push(block);
        }
        let path: Vec<&SmirBlock> = blocks.iter().collect();
        let units = |last: Range<usize>| {
            [0..1, 1..2, last].map(|blocks| PathUnit {
                leads: blocks.start == 0,
                follows: blocks.start == 2,
                blocks,
                transfer: None,
            })
        };
        let found = shared_pages(&path[..3], &units(2..3), &RULES);
        assert_eq!(shapes(&found), [(0, &[2][..], 0..24)]);
        assert_eq!(shared_pages(&path, &units(2..4), &RULES), []);
    }

    #[test]
    fn the_access_of_a_terminator_belongs_to_its_unit() {
        let mut path: Vec<SmirBlock> = Vec::new();
        for (index, kinds) in [store(at(Rsp, 0)), add(Rsp, Rsp, -16), Vec::new()]
            .into_iter()
            .enumerate()
        {
            let mut block = SmirBlock::new(BlockId(index as u32), index as u64);
            block.terminator = Terminator::Branch {
                target: BlockId(index as u32 + 1),
            };
            for kind in kinds {
                block.push_op(SmirOp::new(OpId(0), index as u64, kind));
            }
            path.push(block);
        }
        let path: Vec<&SmirBlock> = path.iter().collect();
        let mut units = [0, 1, 2].map(unit);
        assert_eq!(shared_pages(&path, &units, &RULES), []);
        // A CALL stores its return address.
        units[2].transfer = Some((at(Rsp, -8), 8, true));
        let found = shared_pages(&path, &units, &RULES);
        assert_eq!(shapes(&found), [(0, &[2][..], -24..4)]);
    }
}
