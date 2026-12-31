//! Region discovery: the instructions a region covers, its block structure,
//! and the liveness of the condition flags.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use rax_core::stops::StopRanges;
use rax_model_arm::common::memory::ArmMemory;

use super::decode::{decode, is_wide};
use super::exclusive::Deferrals;
use super::kind::{Decoded, Exit, Features, Kind, Operand, Special};
use crate::cortex_m::execute::alu::Shift;

/// How much code a region covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Size {
    /// As much as pays off. The region stops for the instruction limit only
    /// where it starts, at its loops and after an ISB.
    Full,
    /// A short piece of code that can stop after every instruction. It runs the
    /// last instructions before a timer event, which a full region could pass.
    Steps,
}

impl Size {
    /// Instructions a region holds at most.
    fn max_insns(self) -> usize {
        match self {
            Size::Full => 400,
            Size::Steps => 64,
        }
    }

    /// The size as a bit that neither [`Loc::key`] nor [`Mode::key`] uses.
    pub fn key(self) -> u64 {
        u64::from(self == Size::Steps) << 54
    }
}

/// Return addresses a return instruction is compared with at most.
const MAX_RETURN_SITES: usize = 4;

/// The APSR condition flags, as the bits of a set.
pub(super) mod flag {
    pub const N: u8 = 8;
    pub const Z: u8 = 4;
    pub const C: u8 = 2;
    pub const V: u8 = 1;
    pub const NZ: u8 = N | Z;
    pub const NZC: u8 = N | Z | C;
    pub const ALL: u8 = 0xF;
}

/// An instruction address together with the ITSTATE the instruction executes
/// with. Both select its behavior, so both identify a place in a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Loc {
    pub pc: u32,
    pub it: u8,
}

impl Loc {
    pub fn new(pc: u32, it: u32) -> Self {
        Loc { pc, it: it as u8 }
    }

    /// The location as the guest PC of native code, in bits [39:0].
    pub fn key(self) -> u64 {
        u64::from(self.pc) | u64::from(self.it) << 32
    }

    pub fn from_key(key: u64) -> Self {
        Loc {
            pc: key as u32,
            it: (key >> 32) as u8,
        }
    }

    /// The condition of an instruction inside an IT block; `None` when it
    /// always executes.
    fn condition(self) -> Option<u8> {
        let cond = self.it >> 4;
        (self.it & 0xF != 0 && cond < 0xE).then_some(cond)
    }
}

/// The processor state a region is specialized for. It cannot change inside
/// the region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct Mode {
    /// Handler mode: PC loads of EXC_RETURN values return from exceptions.
    pub handler: bool,
    pub privileged: bool,
    /// The current stack pointer is PSP.
    pub process_stack: bool,
    /// CCR.UNALIGN_TRP.
    pub unaligned_trap: bool,
    /// CCR.DIV_0_TRP.
    pub divide_trap: bool,
    /// Leave the region after an instruction that can lower the execution
    /// priority, so that the caller polls for pending exceptions.
    pub poll: bool,
}

impl Mode {
    /// The mode as bits that no [`Loc::key`] uses.
    pub fn key(self) -> u64 {
        [
            self.handler,
            self.privileged,
            self.process_stack,
            self.unaligned_trap,
            self.divide_trap,
            self.poll,
        ]
        .into_iter()
        .zip(48..)
        .map(|(set, bit)| u64::from(set) << bit)
        .sum()
    }
}

/// One instruction of a region.
#[derive(Clone, Copy, Debug)]
pub(super) struct Insn {
    pub kind: Kind,
    /// The decoding. Its kind can be another one if the instruction does not
    /// complete in this mode.
    pub decoded: Decoded,
    /// The location that follows in program order.
    pub next: Loc,
    /// The condition of an instruction inside an IT block.
    pub cond: Option<u8>,
    /// The flags later instructions or exits can still observe.
    pub live_out: u8,
}

/// A discovered region.
#[derive(Debug)]
pub(super) struct Plan {
    size: Size,
    pub entry: Loc,
    pub insns: BTreeMap<Loc, Insn>,
    /// The locations that begin blocks: the entry, the targets of branches,
    /// and the places where a conditional path rejoins.
    pub starts: BTreeSet<Loc>,
    /// The first locations of conditional runs and the number of instructions
    /// that share one evaluation of the condition.
    pub runs: BTreeMap<Loc, usize>,
    /// The locations after the calls of each function the region calls.
    calls: BTreeMap<Loc, Vec<Loc>>,
    pub deferrals: Deferrals,
    /// The code bytes the region was decoded from, by address.
    pub code: Vec<(u32, u16)>,
}

/// Where control goes after an instruction whose condition passed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Flow {
    pub falls: bool,
    pub target: Option<u32>,
}

pub(super) fn flow(kind: &Kind) -> Flow {
    let (falls, target) = match *kind {
        Kind::Branch { target } | Kind::BranchLink { target } => (false, Some(target)),
        Kind::BranchCond { target, .. } | Kind::CompareBranch { target, .. } => {
            (true, Some(target))
        }
        Kind::BranchExchange { .. }
        | Kind::BranchRegister { .. }
        | Kind::TableBranch { .. }
        | Kind::LoadPc { .. }
        | Kind::Exit(_) => (false, None),
        Kind::LoadMulti { list, .. } => (list & 0x8000 == 0, None),
        _ => (true, None),
    };
    Flow { falls, target }
}

/// The flags condition `cond` tests.
pub(super) fn condition_flags(cond: u8) -> u8 {
    match cond >> 1 {
        0b000 => flag::Z,
        0b001 => flag::C,
        0b010 => flag::N,
        0b011 => flag::V,
        0b100 => flag::C | flag::Z,
        0b101 => flag::N | flag::V,
        0b110 => flag::N | flag::V | flag::Z,
        _ => 0,
    }
}

/// The flags `kind` writes on every path.
pub(super) fn written(kind: &Kind) -> u8 {
    match *kind {
        Kind::Alu {
            op,
            operand,
            s: true,
            ..
        } => {
            if !op.is_logical() {
                return flag::ALL;
            }
            match operand {
                Operand::Imm { carry: None, .. }
                | Operand::Reg {
                    shift: Shift::Lsl,
                    amount: 0,
                    ..
                } => flag::NZ,
                _ => flag::NZC,
            }
        }
        Kind::ShiftReg { s: true, .. } => flag::NZC,
        Kind::Mul { s: true, .. } => flag::NZ,
        Kind::MsrApsr { nzcvq: true, .. } => flag::ALL,
        _ => 0,
    }
}

/// The flags `kind` depends on when `live` are observed after it. An
/// instruction that can leave the region exposes all of them.
fn read(kind: &Kind, live: u8, mode: Mode) -> u8 {
    match *kind {
        Kind::Alu { op, operand, .. } => {
            let rotates_carry = matches!(
                operand,
                Operand::Reg {
                    shift: Shift::Rrx,
                    ..
                }
            );
            if op.reads_carry() || rotates_carry {
                flag::C
            } else {
                0
            }
        }
        // A shift by zero keeps the carry.
        Kind::ShiftReg { s: true, .. } => live & flag::C,
        Kind::BranchCond { cond, .. } => condition_flags(cond),
        Kind::Mrs {
            from: Special::Psr { apsr: true, .. },
            ..
        } => flag::ALL,
        _ if leaves_after(kind, mode) || selects_mode(kind, mode) => flag::ALL,
        Kind::Div { .. } if mode.divide_trap => flag::ALL,
        Kind::Load { .. }
        | Kind::Store { .. }
        | Kind::LoadPc { .. }
        | Kind::LoadDual { .. }
        | Kind::StoreDual { .. }
        | Kind::LoadMulti { .. }
        | Kind::StoreMulti { .. }
        | Kind::LoadExclusive { .. }
        | Kind::StoreExclusive { .. }
        | Kind::TableBranch { .. }
        | Kind::BranchExchange { .. }
        | Kind::BranchRegister { .. }
        | Kind::WaitForEvent
        | Kind::Exit(_) => flag::ALL,
        _ => 0,
    }
}

/// Whether an instruction can change the stack pointer or the privilege that
/// the region is specialized for.
pub(super) fn selects_mode(kind: &Kind, mode: Mode) -> bool {
    let to_control = matches!(
        kind,
        Kind::Msr {
            to: Special::Control,
            ..
        }
    );
    to_control && mode.privileged && !mode.handler
}

/// Whether the region ends after an instruction so that the caller can take an
/// exception it unmasked.
pub(super) fn leaves_after(kind: &Kind, mode: Mode) -> bool {
    mode.poll && kind.can_unmask()
}

/// Whether the next instruction can share this one's condition evaluation.
fn extends_run(insn: &Insn, mode: Mode) -> bool {
    !matches!(insn.kind, Kind::Exit(_))
        && !leaves_after(&insn.kind, mode)
        && !selects_mode(&insn.kind, mode)
        && flow(&insn.kind)
            == Flow {
                falls: true,
                target: None,
            }
        && written(&insn.kind) == 0
}

/// Reads the halfword at `address` if it is plain memory.
fn code_halfword(memory: &dyn ArmMemory, address: u32) -> Option<u16> {
    let mut bytes = [0u8; 2];
    memory
        .jit_ram_snapshot(u64::from(address), &mut bytes)
        .then(|| u16::from_le_bytes(bytes))
}

/// `ITAdvance()`.
fn advance(it: u8) -> u8 {
    if it & 7 == 0 {
        0
    } else {
        (it & 0xE0) | ((it << 1) & 0x1F)
    }
}

/// Decodes the instruction at `loc`, appending its halfwords to `code`.
fn fetch(
    memory: &dyn ArmMemory,
    loc: Loc,
    features: Features,
    code: &mut Vec<(u32, u16)>,
) -> Option<Decoded> {
    // Sequential execution past the end of the address space is left to the
    // interpreter.
    if loc.pc >= u32::MAX - 3 {
        return None;
    }
    let hw1 = code_halfword(memory, loc.pc)?;
    let wide = is_wide(hw1);
    let insn = if wide {
        let hw2 = code_halfword(memory, loc.pc + 2)?;
        code.push((loc.pc + 2, hw2));
        u32::from(hw1) << 16 | u32::from(hw2)
    } else {
        u32::from(hw1)
    };
    code.push((loc.pc, hw1));
    Some(decode(insn, wide, loc.pc, u32::from(loc.it), features))
}

/// Discovers the region at `entry`, which ends in front of the instructions at
/// `stops`. `None` when its first instruction is one of them or is not in plain
/// memory.
pub(super) fn discover(
    memory: &dyn ArmMemory,
    entry: Loc,
    features: Features,
    mode: Mode,
    size: Size,
    stops: &StopRanges,
) -> Option<Plan> {
    let mut plan = Plan {
        size,
        entry,
        insns: BTreeMap::new(),
        starts: BTreeSet::from([entry]),
        runs: BTreeMap::new(),
        calls: BTreeMap::new(),
        deferrals: Deferrals::default(),
        code: Vec::new(),
    };
    let mut queue = VecDeque::from([entry]);
    while let Some(first) = queue.pop_front() {
        let mut loc = first;
        while plan.insns.len() < size.max_insns()
            && !plan.insns.contains_key(&loc)
            && !stops.contains(loc.pc.into())
        {
            let Some(decoded) = fetch(memory, loc, features, &mut plan.code) else {
                break;
            };
            let kind = if decoded.kind.is_misaligned(mode.unaligned_trap) {
                Kind::Exit(Exit::Unaligned)
            } else {
                decoded.kind
            };
            let breakpoint = kind == Kind::Exit(Exit::Breakpoint);
            let it = match kind {
                Kind::It(it) => it,
                _ => advance(loc.it),
            };
            let insn = Insn {
                kind,
                decoded,
                next: Loc {
                    pc: loc.pc + if decoded.wide { 4 } else { 2 },
                    it,
                },
                // BKPT ignores the condition of its IT block.
                cond: loc.condition().filter(|_| !breakpoint),
                live_out: 0,
            };
            plan.insns.insert(loc, insn);
            let flow = flow(&insn.kind);
            if let Some(target) = flow.target {
                let target = Loc { pc: target, it: 0 };
                plan.starts.insert(target);
                queue.push_back(target);
                if matches!(insn.kind, Kind::BranchLink { .. }) {
                    plan.calls.entry(target).or_default().push(insn.next);
                    plan.starts.insert(insn.next);
                    queue.push_back(insn.next);
                }
            }
            if !flow.falls && insn.cond.is_none() {
                break;
            }
            loc = insn.next;
        }
    }
    if !plan.insns.contains_key(&entry) {
        return None;
    }
    plan.code.sort_unstable();
    plan.code.dedup();
    plan.find_blocks(mode);
    plan.find_live_flags(mode);
    plan.deferrals = Deferrals::find(&plan, mode);
    Some(plan)
}

impl Plan {
    /// Completes `starts` and finds the conditional runs.
    fn find_blocks(&mut self, mode: Mode) {
        let mut followed = BTreeSet::new();
        for insn in self.insns.values() {
            // Two instructions that overlap can have the same successor.
            if !followed.insert(insn.next) {
                self.starts.insert(insn.next);
            }
            let ends_block = match insn.kind {
                Kind::BranchCond { .. } | Kind::CompareBranch { .. } => true,
                Kind::InstructionBarrier => true,
                _ => leaves_after(&insn.kind, mode) || selects_mode(&insn.kind, mode),
            };
            if ends_block || self.size == Size::Steps {
                self.starts.insert(insn.next);
            }
        }
        let mut covered = BTreeSet::new();
        for (&loc, head) in &self.insns {
            if head.cond.is_none() || covered.contains(&loc) {
                continue;
            }
            let mut length = 1;
            let mut last = *head;
            while extends_run(&last, mode) && !self.starts.contains(&last.next) {
                let Some(next) = self.insns.get(&last.next) else {
                    break;
                };
                // An ISB is a run of its own, so that both ways out of it check
                // the limit.
                if next.cond != head.cond || next.kind == Kind::InstructionBarrier {
                    break;
                }
                covered.insert(last.next);
                last = *next;
                length += 1;
            }
            self.starts.insert(last.next);
            self.runs.insert(loc, length);
        }
        self.starts.retain(|loc| self.insns.contains_key(loc));
    }

    /// Where a return instruction at `loc` probably continues in the region:
    /// after the calls of the last function that starts before it.
    pub fn return_sites(&self, loc: Loc) -> impl Iterator<Item = Loc> + '_ {
        let calls = self.calls.range(..=loc).next_back();
        calls
            .into_iter()
            .flat_map(|(_, sites)| sites)
            .copied()
            .filter(|site| self.starts.contains(site))
            .take(MAX_RETURN_SITES)
    }

    /// Whether a return instruction can continue at `loc`.
    pub fn is_return_site(&self, loc: Loc) -> bool {
        self.calls.values().any(|sites| sites.contains(&loc))
    }

    /// Whether native code checks the instruction limit and the requests of
    /// other processors where control goes from `loc` to `target`, and can leave
    /// the region there. Blocks are laid out by location, so every cycle has an
    /// edge to a lower one. After an ISB the code of the region can be old: a
    /// processor that changed it has requested an exit.
    pub fn checks_limit(&self, loc: Loc, target: Loc) -> bool {
        self.size == Size::Steps
            || target <= loc
            || self
                .insns
                .get(&loc)
                .is_some_and(|insn| insn.kind == Kind::InstructionBarrier)
    }

    /// The flags that must be valid before the instruction at `loc`.
    pub fn live_in(&self, loc: Loc, mode: Mode) -> u8 {
        let Some(insn) = self.insns.get(&loc) else {
            return flag::ALL;
        };
        let executed =
            (insn.live_out & !written(&insn.kind)) | read(&insn.kind, insn.live_out, mode);
        match insn.cond {
            None => executed,
            Some(cond) => executed | insn.live_out | condition_flags(cond),
        }
    }

    /// The flags that must be valid where control continues at `target`.
    pub fn live_at(&self, from: Loc, target: Loc, mode: Mode) -> u8 {
        if self.checks_limit(from, target) {
            flag::ALL
        } else {
            self.live_in(target, mode)
        }
    }

    fn find_live_flags(&mut self, mode: Mode) {
        let order: Vec<Loc> = self.insns.keys().rev().copied().collect();
        loop {
            let mut changed = false;
            for &loc in &order {
                let insn = self.insns[&loc];
                let flow = flow(&insn.kind);
                let mut live = 0;
                if flow.falls || insn.cond.is_some() {
                    live |= self.live_at(loc, insn.next, mode);
                }
                if let Some(target) = flow.target {
                    live |= self.live_at(loc, Loc { pc: target, it: 0 }, mode);
                }
                if !flow.falls && flow.target.is_none() {
                    live |= flag::ALL;
                }
                if live != insn.live_out {
                    self.insns.get_mut(&loc).unwrap().live_out = live;
                    changed = true;
                }
            }
            if !changed {
                return;
            }
        }
    }
}
