//! Translation of a [`Plan`] into SMIR for the AArch64-guest lowerers.

mod alu;
mod dsp;
mod exclusive;
mod memory;
mod system;

use std::collections::{BTreeMap, HashMap, HashSet};

use rax_smir::ir::types::{BlockId, FunctionId, VReg};
use rax_smir::ir::{SmirFunction, Terminator};

use super::KeyMap;
use super::emit::{Emitter, W32, imm, src, x};
use super::exclusive::Reserved;
use super::exit::ExitInfo;
use super::kind::{Features, Kind};
use super::plan::{Insn, Loc, Mode, Plan, flow, leaves_after, selects_mode};

/// A region as SMIR, with the exits and counts its lowering needs.
pub(super) struct Translation {
    pub function: SmirFunction,
    pub entry: Loc,
    /// Empty blocks that leave the region, and the guest PC they report.
    pub exits: HashMap<BlockId, u64>,
    /// Those at which no other region can continue.
    pub returning_exits: HashSet<BlockId>,
    /// Edges that leave the region when the instruction limit does not cover
    /// another `longest_path`, and the guest PC they report.
    pub limit_checks: HashMap<(BlockId, BlockId), u64>,
    /// Blocks behind which native code looks for requests of other processors.
    pub request_checks: HashSet<BlockId>,
    /// Instructions each block retires at its end.
    pub counts: HashMap<BlockId, u64>,
    /// The state at the exits in the middle of blocks, by the PC they report.
    pub exit_state: KeyMap<ExitInfo>,
    /// The most instructions between two checks of the limit.
    pub longest_path: u64,
}

/// Whether translation continues after an instruction in the same block.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Next {
    Falls,
    Ended,
}

/// Translates `plan`, which becomes the region with index `region`.
pub(super) fn translate(plan: &Plan, mode: Mode, features: Features, region: usize) -> Translation {
    let mut emitter = Emitter::new(plan, mode, features, region);
    for &start in &plan.starts {
        emitter.walk(start);
        emitter.finish_edges();
    }
    let (exits, returning_exits) = emitter.take_exits();
    let entry = emitter.block_ids[&plan.entry];
    let mut function = SmirFunction::new(FunctionId(0), entry, plan.entry.key());
    function.attrs.preserve_interpreter_frontiers = true;
    function.attrs.precise_memory_exits = true;
    for block in emitter.blocks {
        function.add_block(block);
    }
    Translation {
        function,
        entry: plan.entry,
        exits,
        returning_exits,
        limit_checks: emitter.limit_checks,
        request_checks: emitter.request_checks,
        counts: emitter.counts,
        exit_state: emitter.exits,
        longest_path: longest_path(plan),
    }
}

/// The most instructions a pass through the region executes between two checks
/// of the limit.
fn longest_path(plan: &Plan) -> u64 {
    let mut longest: BTreeMap<Loc, u64> = BTreeMap::new();
    for (&loc, insn) in plan.insns.iter().rev() {
        let flow = flow(&insn.kind);
        let falls = (flow.falls || insn.cond.is_some()).then_some(insn.next);
        let target = flow.target.map(|pc| Loc { pc, it: 0 });
        let rest = falls
            .into_iter()
            .chain(target)
            .filter(|&next| !plan.checks_limit(loc, next))
            .filter_map(|next| longest.get(&next).copied())
            .max()
            .unwrap_or(0);
        longest.insert(loc, rest + 1);
    }
    longest.values().copied().max().unwrap_or(1)
}

impl Emitter<'_> {
    /// Translates the blocks from `start` up to the next block start.
    fn walk(&mut self, start: Loc) {
        self.next_instruction(start);
        self.begin(self.block_ids[&start]);
        self.enter_block();
        let mut loc = start;
        loop {
            let insn = self.plan.insns[&loc];
            self.enter_instruction(loc, &insn);
            if let Some(reserved) = self.plan.deferrals.before(loc) {
                self.reserve(reserved);
            }
            if let Some(cond) = insn.cond {
                self.conditional_run(loc, cond);
                return;
            }
            if self.instruction(&insn) == Next::Ended {
                return;
            }
            loc = insn.next;
            if self.plan.starts.contains(&loc) || !self.plan.insns.contains_key(&loc) {
                self.jump(loc);
                return;
            }
        }
    }

    fn enter_instruction(&mut self, loc: Loc, insn: &Insn) {
        if self.loc != loc {
            self.next_instruction(loc);
        }
        self.live = insn.live_out;
        self.live_in = self.plan.live_in(loc, self.mode);
        self.reset_temps();
    }

    /// Ends the current block with a branch from the current instruction,
    /// which is complete and counted, to `target`.
    fn jump(&mut self, target: Loc) {
        // A register list can have used all cheap temporaries.
        self.reset_temps();
        let live = self.plan.live_at(self.loc, target, self.mode);
        self.flags_to_host(live);
        let target = self.edge(target);
        self.end(Terminator::Branch { target });
    }

    /// Translates the instructions from `head` that share its condition. They
    /// all retire, whether or not the condition passes, and are counted
    /// before the condition is tested.
    fn conditional_run(&mut self, head: Loc, cond: u8) {
        let length = self.plan.runs[&head];
        let mut after = head;
        for _ in 0..length {
            after = self.plan.insns[&after].next;
        }
        let live_here = self.plan.live_in(head, self.mode);
        let live_after = self.plan.live_at(head, after, self.mode);
        let condition = self.condition(cond, live_here);
        if self.any_lazy(live_after) {
            self.flags_to_host(live_here);
        }
        let body = self.new_block();
        let skip = self.edge(after);
        self.uncounted += length as i64;
        self.branch_if(condition, body, skip);

        self.begin(body);
        self.uncounted = -(length as i64);
        let mut loc = head;
        for _ in 0..length {
            let insn = self.plan.insns[&loc];
            self.enter_instruction(loc, &insn);
            if self.instruction(&insn) == Next::Ended {
                return;
            }
            loc = insn.next;
        }
        self.jump(after);
    }

    /// Translates one instruction whose condition passed.
    fn instruction(&mut self, insn: &Insn) -> Next {
        match insn.kind {
            Kind::Nop | Kind::It(_) => {}
            Kind::Yield => self.op(rax_smir::ir::ops::OpKind::SpinHint),
            Kind::SendEvent => self.send_event(),
            Kind::WaitForEvent => self.wait_for_event(),
            Kind::Barrier => self.barrier(),
            Kind::InstructionBarrier => {
                self.barrier();
                self.check_requests();
            }
            Kind::Const { d, value } => {
                self.define(d);
                self.constant(d, value);
                self.defined(d);
            }
            Kind::Movt { d, imm16 } => self.move_top(d, imm16),
            Kind::Alu {
                op,
                d,
                n,
                operand,
                s,
            } => self.alu(op, d, n, operand, s),
            Kind::ShiftReg { shift, d, n, m, s } => self.shift_register(shift, d, n, m, s),
            Kind::Mul { d, n, m, s } => self.multiply(d, n, m, s),
            Kind::MulAcc {
                d,
                n,
                m,
                a,
                subtract,
            } => self.multiply_accumulate(d, n, m, a, subtract),
            Kind::LongMul {
                lo,
                hi,
                n,
                m,
                signed,
                acc,
            } => self.long_multiply((lo, hi), n, m, signed, acc),
            Kind::Div { d, n, m, signed } => self.divide(d, n, m, signed),
            Kind::BitField {
                d,
                n,
                lsb,
                width,
                signed,
            } => self.bit_field(d, n, lsb, width, signed),
            Kind::BitInsert { d, n, lsb, width } => self.bit_insert(d, n, lsb, width),
            Kind::Extend {
                d,
                n,
                m,
                rotate,
                what,
                signed,
            } => self.extend(d, n, m, rotate, what, signed),
            Kind::Unary { d, m, op } => self.unary(d, m, op),
            Kind::Saturate {
                d,
                n,
                shift,
                amount,
                signed,
                bits,
            } => self.saturate(d, n, (shift, amount), signed, bits),
            Kind::Saturate16 { d, n, signed, bits } => self.saturate16(d, n, signed, bits),
            Kind::SaturatingAdd {
                d,
                n,
                m,
                double,
                subtract,
            } => self.saturating_add(d, n, m, double, subtract),
            Kind::Parallel { d, n, m, op } => self.parallel(d, n, m, op),
            Kind::Select { d, n, m } => self.select_bytes(d, n, m),
            Kind::Pack {
                d,
                n,
                m,
                shift,
                amount,
                tb,
            } => self.pack(d, n, m, (shift, amount), tb),
            Kind::HalfMul {
                d,
                n,
                m,
                a,
                product,
            } => self.half_multiply(d, n, m, a, product),
            Kind::HalfMulLong {
                lo,
                hi,
                n,
                m,
                product,
            } => self.half_multiply_long((lo, hi), n, m, product),
            Kind::WideMul { d, n, m, a, m_top } => self.wide_multiply(d, n, m, a, m_top),
            Kind::HighMul {
                d,
                n,
                m,
                a,
                subtract,
                round,
            } => self.high_multiply(d, n, m, a, subtract, round),
            Kind::AbsDiffSum { d, n, m, a } => self.difference_sum(d, n, m, a),
            Kind::Load {
                t,
                addr,
                size,
                signed,
                writeback,
            } => self.load(t, addr, size, signed, writeback),
            Kind::Store {
                t,
                addr,
                size,
                writeback,
            } => self.store(t, addr, size, writeback),
            Kind::LoadDual {
                t,
                t2,
                addr,
                writeback,
            } => self.load_dual(t, t2, addr, writeback),
            Kind::StoreDual {
                t,
                t2,
                addr,
                writeback,
            } => self.store_dual(t, t2, addr, writeback),
            Kind::LoadMulti {
                n,
                list,
                start,
                writeback,
            } => {
                self.load_multiple(n, list, start, writeback);
                if list & 0x8000 != 0 {
                    return Next::Ended;
                }
            }
            Kind::StoreMulti {
                n,
                list,
                start,
                writeback,
            } => self.store_multiple(n, list, start, writeback),
            Kind::LoadExclusive { t, n, offset, size } => {
                self.load_exclusive(t, Reserved { n, offset, size });
            }
            Kind::StoreExclusive {
                d,
                t,
                n,
                offset,
                size,
            } => self.store_exclusive(d, t, Reserved { n, offset, size }),
            Kind::ClearExclusive => self.clear_exclusive(),
            Kind::Mrs { d, from } => self.read_special(d, from),
            Kind::MsrApsr { n, nzcvq, ge } => self.write_apsr(n, nzcvq, ge),
            Kind::Msr { n, .. } if selects_mode(&insn.kind, self.mode) => {
                self.select_mode(insn, n);
                return Next::Ended;
            }
            Kind::Msr { n, to } => self.write_special(n, to),
            Kind::Cps {
                disable,
                primask,
                faultmask,
            } => self.change_masks(disable, primask, faultmask),
            _ => {
                self.control(insn);
                return Next::Ended;
            }
        }
        if leaves_after(&insn.kind, self.mode) {
            self.leave_after(insn);
            return Next::Ended;
        }
        self.uncounted += 1;
        Next::Falls
    }

    /// Translates an instruction that ends its block.
    fn control(&mut self, insn: &Insn) {
        let here = self.loc;
        match insn.kind {
            Kind::Branch { target } => {
                self.uncounted += 1;
                self.jump(Loc { pc: target, it: 0 });
            }
            Kind::BranchLink { target } => {
                self.link(insn.next.pc);
                self.uncounted += 1;
                self.jump(Loc { pc: target, it: 0 });
            }
            Kind::BranchCond { cond, target } => {
                let condition = self.condition(cond, insn.live_out);
                self.branch_or_fall(insn, condition, target);
            }
            Kind::CompareBranch { n, nonzero, target } => {
                self.branch_or_fall(insn, (x(n), !nonzero), target);
            }
            Kind::BranchExchange { m: None, .. } => {
                let target = self.temp();
                self.constant(target, here.pc.wrapping_add(4));
                self.branch_exchange(target);
            }
            Kind::BranchExchange {
                m: Some(m),
                link: true,
            } => {
                let target = self.temp();
                self.mov(target, src(m));
                self.link(insn.next.pc);
                self.branch_exchange(target);
            }
            Kind::BranchExchange {
                m: Some(m),
                link: false,
            } => {
                self.check_exception_return(m);
                self.branch_exchange(m);
            }
            Kind::BranchRegister { m, offset } => {
                let target = self.temp();
                self.add(target, m, imm(offset), W32);
                self.and(target, target, imm(!1), W32);
                self.indirect_branch(target);
            }
            Kind::TableBranch { n, m, halfwords } => self.table_branch(n, m, halfwords),
            Kind::LoadPc { addr, writeback } => self.load_pc(addr, writeback),
            _ => self.replay(),
        }
    }

    fn branch_or_fall(&mut self, insn: &Insn, condition: (VReg, bool), target: u32) {
        self.flags_to_host(insn.live_out);
        let target = self.edge(Loc { pc: target, it: 0 });
        let next = self.edge(insn.next);
        self.uncounted += 1;
        self.branch_if(condition, target, next);
    }
}
