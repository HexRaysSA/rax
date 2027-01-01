//! Calls and returns of the guest.
//!
//! A CPU remembers where its calls come from and predicts that a return goes to the
//! code behind the last call. A guess from earlier branches is worse, above all in
//! recursive functions. So a host can run a call of the guest as a call of its own
//! and a return as a return. It still jumps to the address that the jump
//! cache has for the target; the prediction only makes this fast.
//!
//! The prediction is right if the code at the return address starts directly
//! behind the call. The jump cache has the entry of a block for that address, so
//! the driver places either the block or a jump to it there.
//!
//! A call without a return, or a return without a call, moves all outer returns to
//! wrong places. Every path that takes one of them has to count.

use super::emit::{Driver, HostEmitter};
use super::op::{AluKind, Dest, Index, Insn, Op, Operand2, PcWrite, Value};
use super::{Block, Region, emit};

const SP: u8 = 13;
const LR: u8 = 14;

/// What a branch does in the program.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Flow {
    #[default]
    Jump,
    /// The function returns to the next instruction.
    Call,
    Return,
}

impl Op {
    /// The meaning of a branch. Programs use no other instructions for a return
    /// than a branch to LR and loads from the stack.
    pub(super) fn flow(&self) -> Flow {
        let is_return = match *self {
            Op::Branch { link: Some(_), .. }
            | Op::BranchRegister { link: Some(_), .. }
            | Op::BranchLinkSuffix { .. } => return Flow::Call,
            Op::BranchRegister { target, .. } => target == Value::Reg(LR),
            Op::Alu {
                kind: AluKind::Mov,
                dest: Dest::Pc(write),
                operand2: Operand2::Reg(LR),
                ..
            } => write != PcWrite::Return,
            Op::Load {
                dest: Dest::Pc(_),
                address,
                ..
            } => address.base == Value::Reg(SP) && address.index == Index::Post,
            Op::LoadMultiple {
                transfer,
                pc: Some(write),
            } => {
                let restores_stack = transfer.rn == SP || transfer.list & 1 << SP != 0;
                write != PcWrite::Return && restores_stack
            }
            _ => false,
        };
        if is_return { Flow::Return } else { Flow::Jump }
    }
}

/// The meaning of the branch at the end of a block.
pub(super) fn flow_behind(block: &Block) -> Flow {
    let last = block.insns.last();
    last.map_or(Flow::Jump, |insn| insn.op.flow())
}

/// The blocks that can follow each block, with the way from a call to the code behind it.
pub(super) fn with_returns(region: &Region, successors: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut all = successors.to_vec();
    for (block, following) in region.blocks.iter().zip(&mut all) {
        if flow_behind(block) == Flow::Call {
            following.extend(emit::block_at(region, block.next_start()));
        }
    }
    all
}

/// Which calls and returns of the guest a host predicts with its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostCalls {
    All,
    /// Those of functions that can call themselves, for hosts on which a call and a
    /// return cost more than two jumps that are predicted well.
    Recursive,
}

/// Tells for each block whether the host predicts the call or return at its end.
pub(super) struct CallPlan(Vec<bool>);

impl CallPlan {
    /// `successors` are the blocks that can follow each block.
    pub(super) fn new(region: &Region, successors: &[Vec<usize>], calls: HostCalls) -> Self {
        let count = region.blocks.len();
        if calls == HostCalls::All {
            return CallPlan(vec![true; count]);
        }
        let functions: Vec<_> = region.blocks.iter().map(|b| function(region, b)).collect();
        let ways = with_returns(region, successors);
        // The same without the ways into other functions.
        let mut ways_inside = ways.clone();
        for (block, following) in region.blocks.iter().zip(&mut ways_inside) {
            if flow_behind(block) == Flow::Call {
                let next = block.next_start();
                following.retain(|&block| region.blocks[block].start() == next);
            }
        }

        let mut plan = vec![false; count];
        for function in 0..count {
            let is_caller = |&block: &usize| functions[block] == Some(function);
            let callers: Vec<_> = (0..count).filter(is_caller).collect();
            let is_reached = reachable(&ways, function);
            if !callers.iter().any(|&caller| is_reached[caller]) {
                continue;
            }
            for caller in callers {
                plan[caller] = true;
            }
            let is_inside = reachable(&ways_inside, function);
            for (block, is_planned) in plan.iter_mut().enumerate() {
                *is_planned |=
                    is_inside[block] && flow_behind(&region.blocks[block]) == Flow::Return;
            }
        }
        CallPlan(plan)
    }

    pub(super) fn contains(&self, block: usize) -> bool {
        self.0[block]
    }
}

/// The first block of the function that `block` calls, if the region has it.
fn function(region: &Region, block: &Block) -> Option<usize> {
    match block.insns.last()?.op {
        Op::Branch {
            target,
            thumb,
            link: Some(_),
        } => emit::block_at(region, emit::branch_target(target, thumb)),
        _ => None,
    }
}

/// Which blocks the code can reach from the block `first`.
fn reachable(ways: &[Vec<usize>], first: usize) -> Vec<bool> {
    let mut is_reached = vec![false; ways.len()];
    let mut pending = vec![first];
    while let Some(block) = pending.pop() {
        if !std::mem::replace(&mut is_reached[block], true) {
            pending.extend(&ways[block]);
        }
    }
    is_reached
}

impl<E: HostEmitter> Driver<'_, E> {
    /// Emits a jump to a function.
    pub(super) fn call(&mut self, target: u64) {
        if !self.is_predicted() {
            self.go_to(target);
            return;
        }
        match self.internal(target) {
            Some(label) => self.emitter.call(label),
            None => self.emitter.leave_to_function(target),
        }
    }

    /// What the emitter has to know about the branch of `insn`.
    pub(super) fn flow(&self, insn: &Insn) -> Flow {
        if self.is_predicted() {
            insn.op.flow()
        } else {
            Flow::Jump
        }
    }

    /// Whether the host predicts the call or return of the current piece.
    fn is_predicted(&self) -> bool {
        let block = self.layout.pieces[self.piece].block;
        self.calls.contains(block) && self.fast_loop().is_none()
    }

    /// Provides the code at the return address of the call that ends `block`,
    /// directly behind it. Returns whether the next piece of code is this code
    /// and nothing may come between.
    pub(super) fn place_return(&mut self, block: &Block) -> bool {
        if flow_behind(block) != Flow::Call || !self.is_predicted() {
            return false;
        }
        let Some(next) = emit::block_at(self.region, block.next_start()) else {
            return false;
        };
        if !self.has_outside_entry(next) {
            return false;
        }
        let follows = self.layout.entry(next) == self.piece + 1;
        if follows && self.is_entry(next) && !self.emitter.stubs_due() {
            return true;
        }
        self.returns.push((next, self.emitter.position()));
        self.enter_from_outside(next);
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::cross::arm::aarch32::region::tests::{a32_block, config};
    use rax_model_arm::aarch32::profile::Aarch32CoreProfile;

    #[test]
    fn branches_have_a_meaning() {
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let cases = [
            (0xeb00_0010, Flow::Call),   // bl
            (0xfa00_0010, Flow::Call),   // blx to Thumb code
            (0xe12f_ff33, Flow::Call),   // blx r3
            (0xe12f_ff1e, Flow::Return), // bx lr
            (0xe1a0_f00e, Flow::Return), // mov pc, lr
            (0xe49d_f004, Flow::Return), // ldr pc, [sp], #4
            (0xe8bd_8010, Flow::Return), // pop {r4, pc}
            (0xe91b_a800, Flow::Return), // ldmdb r11, {r11, sp, pc}
            (0xea00_0010, Flow::Jump),   // b
            (0xe12f_ff13, Flow::Jump),   // bx r3
            (0xe1a0_f003, Flow::Jump),   // mov pc, r3
            (0xe79f_f103, Flow::Jump),   // ldr pc, [pc, r3, lsl #2]
            (0xe59d_f004, Flow::Jump),   // ldr pc, [sp, #4]
            (0xe898_8010, Flow::Jump),   // ldm r8, {r4, pc}
            (0xe1b0_f00e, Flow::Jump),   // movs pc, lr
            (0xe8fd_8010, Flow::Jump),   // ldm sp!, {r4, pc}^
            (0xe280_0001, Flow::Jump),   // add r0, r0, #1
        ];
        for (word, flow) in cases {
            let block = a32_block(&config, 0x8000, &[word]);
            assert_eq!(block.insns[0].op.flow(), flow, "{word:#010x}");
        }
    }

    const RETURN: u32 = 0xe12f_ff1e; // bx lr
    const POP_RETURN: u32 = 0xe8bd_8010; // pop {r4, pc}

    /// A branch from `from` to `to`, with the other bits in `word`: 0xea00_0000 for B and
    /// 0xeb00_0000 for BL.
    fn branch(word: u32, from: u32, to: u32) -> u32 {
        let offset = to.wrapping_sub(from + 8) as i32 >> 2;
        word | offset as u32 & 0x00ff_ffff
    }

    fn region(blocks: &[(u32, u32)]) -> Region {
        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let blocks = blocks.iter();
        Region {
            blocks: blocks
                .map(|&(pc, word)| a32_block(&config, pc, &[word]))
                .collect(),
        }
    }

    /// The addresses of the blocks that end with a call or a return of the host.
    fn host_calls(blocks: &[(u32, u32)], calls: HostCalls) -> Vec<u32> {
        let region = region(blocks);
        let successors: Vec<_> = (0..blocks.len())
            .map(|index| emit::successors(&region, index))
            .collect();
        let plan = CallPlan::new(&region, &successors, calls);
        let planned = blocks.iter().enumerate();
        planned
            .filter(|&(index, _)| plan.contains(index))
            .map(|(_, &(pc, _))| pc)
            .collect()
    }

    #[test]
    fn functions_that_call_themselves_have_host_calls() {
        let call = |from, to| (from, branch(0xeb00_0000, from, to));
        let program = [
            // Calls of both functions in a loop.
            call(0x8000, 0x8100),
            call(0x8004, 0x8200),
            (0x8008, branch(0x1a00_0000, 0x8008, 0x8000)), // bne
            (0x800c, RETURN),
            // The first function calls itself between two returns.
            (0x8100, 0x012f_ff1e), // bxeq lr
            call(0x8104, 0x8100),
            (0x8108, POP_RETURN),
            // The other one does not.
            (0x8200, RETURN),
        ];
        let recursive = host_calls(&program, HostCalls::Recursive);
        assert_eq!(recursive, [0x8000, 0x8100, 0x8104, 0x8108]);
        let all = host_calls(&program, HostCalls::All);
        assert_eq!(all, program.map(|(pc, _)| pc));
    }

    #[test]
    fn functions_that_call_each_other_have_host_calls() {
        let call = |from, to| (from, branch(0xeb00_0000, from, to));
        let program = [
            call(0x8000, 0x8100),
            (0x8004, RETURN),
            // The first function calls the second one, which goes on in the third one.
            call(0x8100, 0x8200),
            (0x8104, RETURN),
            (0x8200, branch(0xea00_0000, 0x8200, 0x8300)),
            call(0x8300, 0x8100),
            (0x8304, POP_RETURN),
        ];
        let recursive = host_calls(&program, HostCalls::Recursive);
        assert_eq!(recursive, [0x8000, 0x8100, 0x8104, 0x8300, 0x8304]);
        // Without the last call, there is no recursion.
        let mut program = program;
        program[5].1 = RETURN;
        assert!(host_calls(&program, HostCalls::Recursive).is_empty());
    }

    /// The call pushes the address of the code behind it. The code that it goes to takes
    /// the address from the stack again, and the return pushes the one that it jumps to.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_code_to_return_to_follows_the_call() {
        use crate::lower::cross::arm::aarch32::region::tests::compile;

        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let call = (0x8000, branch(0xeb00_0000, 0x8000, 0x8000));
        let orders = [
            (1, [call, (0x8004, RETURN), (0x8100, RETURN)]),
            (2, [call, (0x8100, RETURN), (0x8004, RETURN)]),
        ];
        for (index, blocks) in orders {
            let compiled = compile(&region(&blocks), &config, 0);
            let behind = compiled.blocks[index].expect("the block has an entry");
            let (opcode, distance) = compiled.code[behind - 5..behind].split_first().unwrap();
            assert_eq!(*opcode, 0xe8);
            let distance = i32::from_le_bytes(distance.try_into().unwrap());
            let target = behind.strict_add_signed(distance as isize);
            // add rsp, 8
            assert!(compiled.code[target..].starts_with(&[0x48, 0x83, 0xc4, 0x08]));
            // push qword ptr [rcx + 8]; ret
            let mut pairs = compiled.code.windows(4);
            assert!(pairs.any(|code| code == [0xff, 0x71, 0x08, 0xc3]));
        }
    }

    /// The prediction of a return is only right if the jump cache leads to the code
    /// directly behind the call.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn the_code_to_return_to_follows_the_call() {
        use crate::lower::cross::arm::aarch32::region::tests::compile;

        let config = config(Aarch32CoreProfile::cortex_a32_v8a32());
        let block = |pc, words: &[u32]| a32_block(&config, pc, words);
        let function = block(0x8040, &[0xe1a0_f00e]); // mov pc, lr
        let after = block(0x8004, &[0xe12f_ff13]); // bx r3
        let calls = [
            (0xeb00_000e, 0x9400_0000, 0xfc00_0000), // bl 0x8040
            (0xeb00_0400, 0xd63f_0220, 0xffff_ffff), // bl 0x9008: blr x17
            (0xe12f_ff35, 0xd63f_0220, 0xffff_ffff), // blx r5: blr x17
        ];
        for (word, call, mask) in calls {
            let call_block = block(0x8000, &[word]);
            let orders = [
                (1, [call_block.clone(), after.clone(), function.clone()]),
                (2, [call_block, function.clone(), after.clone()]),
            ];
            for (index, blocks) in orders {
                let region = Region {
                    blocks: blocks.to_vec(),
                };
                let compiled = compile(&region, &config, 0);
                let words = compiled.code.chunks_exact(4);
                let found = words
                    .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                    .position(|word| word & mask == call);
                let found = found.expect("the call is one of the host");
                assert_eq!(compiled.blocks[index], Some(4 * found + 4), "{word:#010x}");
            }
        }
    }
}
