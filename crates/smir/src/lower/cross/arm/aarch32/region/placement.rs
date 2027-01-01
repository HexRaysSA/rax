//! Which guest registers the loops of a region keep in host registers.
//!
//! An x86-64 host has too few registers for all of the guest. Most code names R8-R11 least
//! often, so they are in memory. A loop that uses one of them more than a register with a
//! place in the host exchanges the two: the code in front of the loop stores one and loads
//! the other, and the code behind it does the reverse. Calls of the runtime and other
//! regions find every register where it is elsewhere, so each way there and back has the
//! same two instructions.
//!
//! The decision compares how often the instructions of the loop name both registers with how
//! often these ways run. An instruction in a loop counts [`ROUNDS`] times as often as one in
//! front of it.

use super::Region;
use super::calls::{self, Flow};
use super::copies::blocks_of_loop;
use super::effects::Registers;
use super::op::Op;
use super::pairs::ExclusivePair;

/// The assumed number of iterations of a loop.
const ROUNDS: u32 = 8;
/// The deepest loop that counts. The numbers of a region with 230 instructions fit in 32
/// bits then.
const DEEPEST: u32 = 5;
/// The instructions of an exchange.
const STEPS: u32 = 2;
/// The guest registers that can be in memory.
const MOST: usize = 4;

/// Two guest registers that have exchanged their places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Exchange {
    /// It is in memory elsewhere, and in the host register of the other one here.
    pub loaded: u8,
    pub stored: u8,
}

/// All exchanges at a point of the code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Exchanges([Option<Exchange>; MOST]);

impl Exchanges {
    pub fn iter(self) -> impl Iterator<Item = Exchange> {
        self.0.into_iter().flatten()
    }

    pub fn is_empty(self) -> bool {
        self.0[0].is_none()
    }

    /// Pairs the registers in memory that are used most with those in the host that are
    /// used least, as long as the difference is larger than `cost`. Also returns what the
    /// exchanges save.
    fn of(uses: &[u32; 15], in_memory: Registers, cost: u32) -> (Self, u32) {
        let uses_of = |register: u8| uses[usize::from(register)];
        let is_in_memory = |register: &u8| in_memory >> register & 1 != 0;
        let (mut loaded, mut stored): (Vec<u8>, Vec<u8>) = (0..15).partition(is_in_memory);
        loaded.sort_by_key(|&register| std::cmp::Reverse(uses_of(register)));
        stored.sort_by_key(|&register| uses_of(register));
        let mut exchanges = Exchanges::default();
        let mut saved = 0;
        for ((place, loaded), stored) in exchanges.0.iter_mut().zip(loaded).zip(stored) {
            let paid = uses_of(stored) + cost;
            if uses_of(loaded) <= paid {
                break;
            }
            *place = Some(Exchange { loaded, stored });
            saved += uses_of(loaded) - paid;
        }
        (exchanges, saved)
    }
}

/// The exchanges in each block of a region.
pub(super) struct PlacementPlan(Vec<Exchanges>);

impl PlacementPlan {
    /// Finds the exchanges that make the loops of `region` faster. `successors` are the
    /// blocks that can follow each block. Elsewhere, the registers in the set `in_memory`
    /// have no host register. `is_served` tells whether the runtime executes an operation
    /// each time. All blocks of a pair in `pairs` get the same exchanges.
    pub fn new(
        region: &Region,
        successors: &[Vec<usize>],
        in_memory: Registers,
        pairs: &[ExclusivePair],
        is_served: impl Fn(&Op) -> bool,
    ) -> Self {
        let mut plan = PlacementPlan(vec![Exchanges::default(); region.blocks.len()]);
        // A change of the mode or of the translation goes on in code that all regions share,
        // which finds the registers where they are outside of loops.
        let mut insns = region.blocks.iter().flat_map(|block| &block.insns);
        if in_memory == 0 || insns.any(|insn| insn.op.changes_state()) {
            return plan;
        }
        let successors = calls::with_returns(region, successors);
        let loops: Vec<_> = (0..region.blocks.len())
            .map(|first| blocks_of_loop(&successors, first))
            .filter(|blocks| !blocks.is_empty())
            .collect();
        let runs = runs(&loops, region.blocks.len());
        let mut candidates: Vec<_> = loops
            .iter()
            .filter(|blocks| pairs.iter().all(|pair| !is_divided(pair, blocks)))
            .map(|blocks| {
                let uses = uses(region, blocks, &runs);
                let cost = STEPS * ways(region, blocks, &runs, &is_served);
                let (exchanges, saved) = Exchanges::of(&uses, in_memory, cost);
                (saved, exchanges, blocks)
            })
            .filter(|(saved, ..)| *saved > 0)
            .collect();
        candidates.sort_by_key(|(saved, ..)| std::cmp::Reverse(*saved));
        for (_, exchanges, blocks) in candidates {
            if blocks.iter().all(|&block| plan.of(block).is_empty()) {
                for &block in blocks {
                    plan.0[block] = exchanges;
                }
            }
        }
        plan
    }

    pub fn of(&self, block: usize) -> Exchanges {
        self.0[block]
    }
}

/// How often each of `count` blocks runs for one run of the region.
fn runs(loops: &[Vec<usize>], count: usize) -> Vec<u32> {
    let depth = |block: usize| {
        let around = loops.iter().filter(|blocks| blocks.contains(&block));
        DEEPEST.min(around.count() as u32)
    };
    (0..count).map(|block| ROUNDS.pow(depth(block))).collect()
}

/// How often the instructions of a loop name each register.
fn uses(region: &Region, blocks: &[usize], runs: &[u32]) -> [u32; 15] {
    let mut uses = [0; 15];
    for &block in blocks {
        for insn in &region.blocks[block].insns {
            let sets = [insn.op.registers_read(), insn.op.registers_written()];
            for (register, uses) in uses.iter_mut().enumerate() {
                let named = sets.iter().filter(|&&set| set >> register & 1 != 0);
                *uses += named.count() as u32 * runs[block];
            }
        }
    }
    uses
}

/// How often the code goes into the loop or out of it, also for a call or for an operation
/// that the runtime executes.
fn ways(region: &Region, blocks: &[usize], runs: &[u32], is_served: impl Fn(&Op) -> bool) -> u32 {
    let of_block = |&block: &usize| {
        let insns = &region.blocks[block].insns;
        let served = insns.iter().filter(|insn| is_served(&insn.op)).count();
        let calls = calls::flow_behind(&region.blocks[block]) == Flow::Call;
        let interruptions = served as u32 + u32::from(calls);
        2 * interruptions * runs[block]
    };
    let inside: u32 = blocks.iter().map(of_block).sum();
    inside + 2 * runs[blocks[0]] / ROUNDS
}

/// Whether only some blocks of an exclusive pair are in the loop.
fn is_divided(pair: &ExclusivePair, blocks: &[usize]) -> bool {
    let is_inside = blocks.contains(&pair.load.0);
    let mut following = pair.following.iter();
    following.any(|block| blocks.contains(block) != is_inside)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::cross::arm::aarch32::region::emit;
    use crate::lower::cross::arm::aarch32::region::op::Insn;
    use crate::lower::cross::arm::aarch32::region::tests::{a32_block, config};
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    /// R8-R11.
    const IN_MEMORY: Registers = 0x0f00;

    const ADD_R8: u32 = 0xe288_8001; // add r8, r8, #1
    const ADD_R9: u32 = 0xe289_9001; // add r9, r9, #1
    const COUNT: u32 = 0xe250_0001; // subs r0, r0, #1
    const COUNT_OUTER: u32 = 0xe251_1001; // subs r1, r1, #1
    const CALL: u32 = 0xeb00_1000; // bl out of the region
    const RETURN: u32 = 0xe12f_ff1e; // bx lr

    /// bne to the instruction `distance` words behind this one.
    fn branch(distance: i32) -> u32 {
        0x1a00_0000 | (distance - 2) as u32 & 0x00ff_ffff
    }

    /// A region of blocks that follow each other.
    fn region(blocks: &[&[u32]]) -> Region {
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let mut pc = 0x8000;
        let blocks = blocks.iter().map(|words| {
            let block = a32_block(&config, pc, words);
            pc += 4 * words.len() as u32;
            block
        });
        Region {
            blocks: blocks.collect(),
        }
    }

    fn plan(region: &Region, pairs: &[ExclusivePair]) -> Vec<Vec<(u8, u8)>> {
        let successors: Vec<_> = (0..region.blocks.len())
            .map(|index| emit::successors(region, index))
            .collect();
        let plan = PlacementPlan::new(region, &successors, IN_MEMORY, pairs, Op::is_served);
        let of_block = |exchanges: &Exchanges| {
            let pairs = exchanges.iter();
            pairs.map(|pair| (pair.loaded, pair.stored)).collect()
        };
        plan.0.iter().map(of_block).collect()
    }

    #[test]
    fn a_loop_keeps_its_most_used_registers_in_the_host() {
        let body = [
            0xe089_9008, // add r9, r9, r8
            0xe089_9182, // add r9, r9, r2, lsl #3
            COUNT,
            branch(-3),
        ];
        let blocks = region(&[&[ADD_R8, ADD_R8], &body, &[ADD_R8, RETURN]]);
        // R0 and R2 are in use.
        assert_eq!(plan(&blocks, &[]), [vec![], vec![(9, 1), (8, 3)], vec![]]);
        // The loop uses no register in memory.
        let blocks = region(&[&[ADD_R8], &[COUNT, branch(-1)], &[RETURN]]);
        assert_eq!(plan(&blocks, &[]), [const { Vec::new() }; 3]);
    }

    #[test]
    fn exchanges_save_more_than_their_ways_cost() {
        let with = |additions: usize| {
            let mut first = vec![ADD_R8; additions];
            first.push(CALL);
            let count = [COUNT, branch(-(additions as i32) - 2)];
            plan(&region(&[&[COUNT_OUTER], &first, &count, &[RETURN]]), &[])
        };
        // Each round returns the registers for the call and takes them again, with two
        // instructions both times.
        assert_eq!(with(2), [const { Vec::new() }; 4]);
        // The code behind the call belongs to the loop.
        assert_eq!(with(3), [vec![], vec![(8, 1)], vec![(8, 1)], vec![]]);
    }

    #[test]
    fn a_loop_in_a_loop_has_its_own_exchanges() {
        let inner = [ADD_R8, COUNT, branch(-2)];
        let outer = [COUNT_OUTER, branch(-5)];
        let blocks = region(&[&[ADD_R9], &inner, &outer, &[RETURN]]);
        let both = vec![(8, 2), (9, 3)];
        assert_eq!(
            plan(&blocks, &[]),
            [both.clone(), both.clone(), both, vec![]]
        );
        // With two calls in the outer loop, only the inner one exchanges registers.
        let outer = [COUNT_OUTER, branch(-6)];
        let blocks = region(&[&[CALL], &[CALL], &inner, &outer, &[RETURN]]);
        assert_eq!(
            plan(&blocks, &[]),
            [vec![], vec![], vec![(8, 1)], vec![], vec![]]
        );
    }

    #[test]
    fn an_exclusive_pair_has_the_same_exchanges_in_all_blocks() {
        let body = [ADD_R8, ADD_R8, COUNT, branch(-3)];
        let blocks = region(&[&[ADD_R8], &body, &[RETURN]]);
        let pair = |load, store| ExclusivePair {
            load: (load, 0),
            store: (store, 0),
            following: (load + 1..=store).collect(),
        };
        let with_loop = [vec![], vec![(8, 1)], vec![]];
        assert_eq!(plan(&blocks, &[pair(1, 1)]), with_loop);
        for divided in [pair(0, 1), pair(1, 2)] {
            assert_eq!(plan(&blocks, &[divided]), [const { Vec::new() }; 3]);
        }
    }

    #[test]
    fn code_that_changes_the_mode_has_no_exchanges() {
        let body = [ADD_R8, ADD_R8, COUNT, branch(-3)];
        let mut blocks = region(&[&[ADD_R8], &body, &[RETURN]]);
        assert_eq!(plan(&blocks, &[])[1], [(8, 1)]);
        let last = &mut blocks.blocks[2].insns[0];
        *last = Insn {
            op: Op::SupervisorCall { link: 0x8018 },
            ..last.clone()
        };
        assert_eq!(plan(&blocks, &[]), [const { Vec::new() }; 3]);
    }
}
