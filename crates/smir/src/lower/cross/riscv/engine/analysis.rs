//! Region analysis for the RISC-V compiler: register effects, loop weights,
//! host register assignment, dirty registers and liveness.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::masm::{Gpr, Simd};
use super::page_loops::{MAX_STREAMS, PageLoops};
use super::reservations::Reservations;
use super::runs::block_runs;
use super::{csr, fp, vector};
use crate::ir::ops::OpKind;
use crate::ir::types::{ArchReg, BlockId, RiscVReg, VReg, VirtualId};
use crate::ir::{SmirBlock, SmirFunction, Terminator};
use crate::lower::cross::riscv::lowerer::RegionOptions;
use crate::lower::runs::BlockRuns;
use crate::optimize::entry_loop::{ENTRY_LOOP_WEIGHT, entry_loop};
use crate::optimize::page_loops::Role;

/// Integer-class state registers follow the 32 integer registers.
pub(super) const FCSR: usize = 32;
pub(super) const VL: usize = 33;
pub(super) const VTYPE: usize = 34;
pub(super) const VSTART: usize = 35;
pub(super) const VCSR: usize = 36;
pub(super) const JVT: usize = 37;
/// Number of architectural integer-class registers.
pub(super) const GUEST_GPRS: usize = 38;
/// Values derived from the runtime that never change inside a region.
pub(super) const READ_TLB: usize = 40;
pub(super) const WRITE_TLB: usize = 41;
pub(super) const KICK: usize = 42;
/// Instructions that may still retire, or the retired count without exact
/// retirement bounds.
pub(super) const RETIRE: usize = 43;
/// Iterations of a page loop that can follow with the same translations.
pub(super) const PAGE_COUNT: usize = 44;
/// Host addends of the streams of a page loop.
pub(super) const PAGE_ADDENDS: usize = 45;
pub(super) const INT_SLOTS: usize = PAGE_ADDENDS + MAX_STREAMS;
/// Place of the smallest normal numbers among the floating-point registers.
const LEAST: usize = 32;

/// Most temporaries added for shared translations.
const MAX_RUN_TEMPORARIES: usize = 2;
/// Host instructions that an access saves when it uses an earlier translation,
/// rounded down for the ones that keep it. The use of a guest register without a
/// host register costs one.
const PROBE_OPERATIONS: u64 = 4;

/// A set of guest registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct RegSet {
    pub g: u64,
    pub f: u32,
    pub v: u32,
}

impl RegSet {
    pub const ALL: Self = Self {
        g: (1 << GUEST_GPRS) - 1,
        f: u32::MAX,
        v: u32::MAX,
    };

    pub fn union(self, other: Self) -> Self {
        Self {
            g: self.g | other.g,
            f: self.f | other.f,
            v: self.v | other.v,
        }
    }

    pub fn minus(self, other: Self) -> Self {
        Self {
            g: self.g & !other.g,
            f: self.f & !other.f,
            v: self.v & !other.v,
        }
    }

    pub fn intersect(self, other: Self) -> Self {
        Self {
            g: self.g & other.g,
            f: self.f & other.f,
            v: self.v & other.v,
        }
    }
}

/// Guest register named by an SMIR operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Guest {
    Zero,
    /// Constant CSR value.
    Constant(u64),
    Int(usize),
    Float(usize),
}

pub(super) fn guest_register(reg: VReg) -> Option<Guest> {
    let VReg::Arch(ArchReg::RiscV(reg)) = reg else {
        return None;
    };
    Some(match reg {
        RiscVReg::X(0) => Guest::Zero,
        RiscVReg::X(n) if n < 32 => Guest::Int(usize::from(n)),
        RiscVReg::F(n) if n < 32 => Guest::Float(usize::from(n)),
        RiscVReg::Csr(0x003) => Guest::Int(FCSR),
        RiscVReg::Csr(0x008) => Guest::Int(VSTART),
        RiscVReg::Csr(0x00f) => Guest::Int(VCSR),
        RiscVReg::Csr(0x017) => Guest::Int(JVT),
        RiscVReg::Csr(0xc20) => Guest::Int(VL),
        RiscVReg::Csr(0xc21) => Guest::Int(VTYPE),
        RiscVReg::Csr(0xc22) => Guest::Constant(rax_model_riscv::vector::VLENB),
        _ => return None,
    })
}

/// Integer register `n`.
pub(super) fn guest_int(n: usize) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::X(n as u8)))
}

fn add_register(set: &mut RegSet, reg: VReg) {
    match guest_register(reg) {
        Some(Guest::Int(n)) => set.g |= 1 << n,
        Some(Guest::Float(n)) => set.f |= 1 << n,
        _ => {}
    }
}

/// Architectural effects of one operation.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Effects {
    pub uses: RegSet,
    pub defs: RegSet,
    /// Destinations that may keep their previous value.
    pub partial: RegSet,
    pub may_exit: bool,
}

pub(super) fn effects(kind: &OpKind, facts: vector::Facts) -> Effects {
    let mut result = Effects::default();
    if let OpKind::RvVector { insn, xlen, .. } = kind {
        return vector::effects(*insn, *xlen, facts);
    }
    for reg in kind.source_vregs() {
        add_register(&mut result.uses, reg);
    }
    for reg in kind.dests() {
        add_register(&mut result.defs, reg);
    }
    result.may_exit = matches!(
        kind,
        OpKind::Load { .. }
            | OpKind::Store { .. }
            | OpKind::AtomicRmw { .. }
            | OpKind::Cas { .. }
            | OpKind::CasPair { .. }
            | OpKind::LoadExclusive { .. }
            | OpKind::StoreExclusive { .. }
            | OpKind::RvFp { .. }
            | OpKind::Breakpoint
            | OpKind::Syscall { .. }
    );
    result
}

/// Host registers a host lowerer offers for guest values.
pub(super) struct HostRegisters {
    pub saved: &'static [Gpr],
    pub volatile: &'static [Gpr],
    pub simd: &'static [Simd],
    /// Most registers kept for values inside a block.
    pub max_temporaries: usize,
    /// The host detects underflow before rounding. Results are then compared
    /// with a constant in a SIMD register.
    pub early_underflow: bool,
}

/// Region-wide decisions made before any code is emitted.
pub(super) struct Analysis {
    /// Block indices in emission order.
    pub order: Vec<usize>,
    pub int_pins: [Option<Gpr>; INT_SLOTS],
    pub float_pins: [Option<Simd>; 32],
    pub vector_pins: [Option<Simd>; 32],
    /// Register with the smallest normal numbers.
    pub least_pin: Option<Simd>,
    /// Pinned registers whose state copy may be stale at each block entry.
    pub dirty_in: Vec<RegSet>,
    pub live_in: Vec<RegSet>,
    /// Pinned floating-point registers that hold a binary32 value at each
    /// block entry. Only the low 32 bits of the host register are valid.
    pub single_in: Vec<u32>,
    /// Floating-point registers the entry must check for a NaN-boxed binary32.
    pub entry_singles: u32,
    pub facts_in: Vec<vector::Facts>,
    /// The `vtype` the entry must check because `facts_in` relies on it.
    pub entry_vtype: Option<u8>,
    pub temporaries: Vec<Gpr>,
    /// Host instructions compute floating-point results.
    pub has_floats: bool,
    pub has_float_environment: bool,
    pub has_vector: bool,
    pub reservations: Reservations,
    /// Accesses of every block that share a translation.
    pub runs: Vec<BlockRuns>,
    /// How often each block probably runs, relative to the others.
    pub weight: Vec<u64>,
}

pub(super) fn successors(block: &SmirBlock) -> Vec<BlockId> {
    match &block.terminator {
        Terminator::Branch { target } => vec![*target],
        Terminator::CondBranch {
            true_target,
            false_target,
            ..
        } => vec![*true_target, *false_target],
        Terminator::Switch {
            targets, default, ..
        } => {
            let mut result = targets.clone();
            result.push(*default);
            result
        }
        Terminator::IndirectBranch {
            possible_targets, ..
        } => possible_targets.clone(),
        _ => Vec::new(),
    }
}

/// Virtual registers read by a terminator.
pub(super) fn terminator_uses(terminator: &Terminator) -> Vec<VReg> {
    match terminator {
        Terminator::CondBranch { cond, .. } => vec![*cond],
        Terminator::Switch { index, .. } => vec![*index],
        Terminator::IndirectBranch { target, .. } => vec![*target],
        Terminator::Call { target, .. } | Terminator::TailCall { target, .. } => match target {
            crate::ir::CallTarget::Indirect(reg) => vec![*reg],
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// The blocks that can reach a retreating edge to `header` without passing it.
pub(super) struct Loop {
    pub header: usize,
    pub body: BTreeSet<usize>,
}

pub(super) struct Graph {
    pub succs: Vec<Vec<usize>>,
    pub preds: Vec<Vec<usize>>,
    pub order: Vec<usize>,
    pub loops: Vec<Loop>,
    pub weight: Vec<u64>,
}

impl Graph {
    pub fn new(func: &SmirFunction) -> Self {
        let index: HashMap<_, _> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, block)| (block.id, i))
            .collect();
        let count = func.blocks.len();
        let succs: Vec<Vec<usize>> = func
            .blocks
            .iter()
            .map(|block| {
                successors(block)
                    .iter()
                    .filter_map(|id| index.get(id).copied())
                    .collect()
            })
            .collect();
        let mut preds = vec![Vec::new(); count];
        for (from, targets) in succs.iter().enumerate() {
            for &to in targets {
                if !preds[to].contains(&from) {
                    preds[to].push(from);
                }
            }
        }
        let entry = index.get(&func.entry).copied().unwrap_or(0);
        let mut order = vec![entry];
        order.extend((0..count).filter(|&i| i != entry));
        let mut graph = Self {
            succs,
            preds,
            order,
            loops: Vec::new(),
            weight: vec![1; count],
        };
        graph.loops = graph.find_loops(entry);
        // Eight times as much for each loop around a block, up to a nesting
        // depth of four.
        for found in &graph.loops {
            for &block in &found.body {
                graph.weight[block] = (graph.weight[block] * 8).min(4096);
            }
        }
        for block in entry_loop(func) {
            graph.weight[index[&block]] *= ENTRY_LOOP_WEIGHT;
        }
        graph
    }

    fn find_loops(&self, entry: usize) -> Vec<Loop> {
        let count = self.succs.len();
        let mut state = vec![0u8; count];
        let mut stack = vec![(entry, 0usize)];
        let mut retreating = Vec::new();
        state[entry] = 1;
        while let Some((block, next)) = stack.pop() {
            if let Some(&target) = self.succs[block].get(next) {
                stack.push((block, next + 1));
                match state[target] {
                    0 => {
                        state[target] = 1;
                        stack.push((target, 0));
                    }
                    1 => retreating.push((block, target)),
                    _ => {}
                }
            } else {
                state[block] = 2;
            }
        }
        let mut loops: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for (tail, header) in retreating {
            let body = loops.entry(header).or_default();
            body.insert(header);
            let mut work = vec![tail];
            while let Some(block) = work.pop() {
                if body.insert(block) {
                    work.extend(self.preds[block].iter().copied());
                }
            }
        }
        loops
            .into_iter()
            .map(|(header, body)| Loop { header, body })
            .collect()
    }
}

/// Largest number of virtual registers live at once inside a block.
fn temporary_pressure(block: &SmirBlock) -> usize {
    let mut last_use: HashMap<VirtualId, usize> = HashMap::new();
    for (i, op) in block.ops.iter().enumerate() {
        for reg in op.kind.source_vregs() {
            if let VReg::Virtual(id) = reg {
                last_use.insert(id, i);
            }
        }
    }
    for reg in terminator_uses(&block.terminator) {
        if let VReg::Virtual(id) = reg {
            last_use.insert(id, block.ops.len());
        }
    }
    let mut live: HashSet<VirtualId> = HashSet::new();
    let mut most = 0;
    for (i, op) in block.ops.iter().enumerate() {
        for reg in op.kind.dests() {
            if let VReg::Virtual(id) = reg
                && last_use.get(&id).is_some_and(|&last| last > i)
            {
                live.insert(id);
            }
        }
        most = most.max(live.len());
        live.retain(|id| last_use[id] > i);
    }
    most
}

impl Analysis {
    pub fn new(
        func: &SmirFunction,
        options: &RegionOptions,
        host: &HostRegisters,
        inline: fp::Inline,
        pages: Option<&PageLoops>,
    ) -> Self {
        let mut graph = Graph::new(func);
        if let Some(pages) = pages {
            // The copies of a loop are more loops, which run no more often.
            let ids = func.blocks.iter().map(|block| block.id);
            graph.weight = ids.map(|id| pages.weight(id)).collect();
        }
        let entry = graph.order[0];
        let in_runtime: Vec<bool> = func
            .blocks
            .iter()
            .map(|block| options.exits.callouts.contains_key(&block.id))
            .collect();
        let pairs = options.fast_tlb && options.inline_reservations;
        // Blocks that settle a reservation before their operations.
        let settles: Vec<bool> = func
            .blocks
            .iter()
            .zip(&in_runtime)
            .map(|(block, &in_runtime)| {
                in_runtime || pages.is_some_and(|pages| pages.is_guard(block.id))
            })
            .collect();
        let reservations = Reservations::new(func, &graph, &settles, pairs);
        let csr_accesses = func.blocks.iter().map(|block| {
            let access = options.exits.csr_accesses.get(&block.id)?;
            let (uses, defs) = csr::registers(access);
            Some(Effects {
                uses,
                defs,
                partial: RegSet::default(),
                may_exit: true,
            })
        });
        let csr_accesses: Vec<Option<Effects>> = csr_accesses.collect();
        // Blocks that change registers which their operations do not name.
        let callout: Vec<bool> = in_runtime
            .iter()
            .zip(&csr_accesses)
            .map(|(&in_runtime, access)| in_runtime && access.is_none())
            .collect();
        let (facts_in, entry_vtype) = vector_facts(func, &graph, &callout, options.entry_vtype);

        let op_effects: Vec<Vec<Effects>> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, block)| {
                if let Some(access) = csr_accesses[i] {
                    return vec![access];
                }
                let mut facts = if callout[i] {
                    vector::Facts::UNKNOWN
                } else {
                    facts_in[i]
                };
                block
                    .ops
                    .iter()
                    .map(|op| {
                        let result = effects(&op.kind, facts);
                        facts.step(&op.kind);
                        result
                    })
                    .collect()
            })
            .collect();

        let runs: Vec<BlockRuns> = if options.fast_tlb {
            func.blocks.iter().map(block_runs).collect()
        } else {
            func.blocks.iter().map(|_| BlockRuns::default()).collect()
        };

        let mut int_weight = [0u64; INT_SLOTS];
        let mut float_weight = [0u64; 32];
        let mut vector_weight = [0u64; 32];
        let mut single_weight = [0u64; 32];
        let mut has_float_environment = false;
        let mut has_floats = false;
        // An operation makes the constant itself if it has no register.
        let mut least_weight = 0;
        let mut has_vector = false;
        let mut pressure = Vec::with_capacity(func.blocks.len());
        for (i, block) in func.blocks.iter().enumerate() {
            let weight = graph.weight[i];
            pressure.push(temporary_pressure(block));
            if let Some(access) = csr_accesses[i] {
                count_bits(access.uses.g, weight, &mut int_weight);
                count_bits(access.defs.g, weight, &mut int_weight);
            }
            let mut facts = if callout[i] {
                vector::Facts::UNKNOWN
            } else {
                facts_in[i]
            };
            for (position, (op, op_effects)) in block.ops.iter().zip(&op_effects[i]).enumerate() {
                let kind = &op.kind;
                // The callback works on the state copy, so a register it uses
                // gains nothing from a host register.
                let in_registers =
                    !matches!(kind, OpKind::RvVector { .. }) || vector::is_inline(kind, facts);
                facts.step(kind);
                for set in [op_effects.uses, op_effects.defs] {
                    count_bits(set.g, weight, &mut int_weight);
                    count_bits(u64::from(set.f), weight, &mut float_weight);
                    if in_registers {
                        count_bits(u64::from(set.v), weight, &mut vector_weight);
                    }
                }
                let singles = fp::single_sources(kind, inline);
                count_bits(u64::from(singles), weight, &mut single_weight);
                has_vector |= matches!(kind, OpKind::RvVector { .. });
                if fp::needs_environment(kind, inline) || vector::needs_environment(kind) {
                    has_float_environment = true;
                    int_weight[FCSR] += weight;
                }
                if fp::may_underflow(kind, inline) {
                    least_weight += weight;
                }
                has_floats |= fp::is_inline(kind, inline) || vector::needs_environment(kind);
                if runs[i].follows(position) {
                    continue;
                }
                if let Some(stream) = pages.and_then(|pages| pages.stream(block.id, position)) {
                    int_weight[PAGE_ADDENDS + stream] += weight;
                    continue;
                }
                let (reads, writes) = memory_kind(kind);
                int_weight[READ_TLB] += if reads { 2 * weight } else { 0 };
                int_weight[WRITE_TLB] += if writes { 2 * weight } else { 0 };
            }
            for reg in terminator_uses(&block.terminator) {
                let mut set = RegSet::default();
                add_register(&mut set, reg);
                count_bits(set.g, weight, &mut int_weight);
            }
            for target in successors(block) {
                let is_backward = options.backedges.contains_key(&(block.id, target));
                if is_backward && !options.exits.exact_budget {
                    int_weight[KICK] += 2 * weight;
                }
            }
            if let Some(Role::Wait(_) | Role::Step(_)) = pages.and_then(|p| p.role(block.id)) {
                int_weight[PAGE_COUNT] += 2 * weight;
            }
        }
        if !options.fast_tlb {
            int_weight[READ_TLB] = 0;
            int_weight[WRITE_TLB] = 0;
        }

        // These have a host register in every region that uses them.
        let always = |n| n == RETIRE || n == FCSR && has_float_environment;
        let mut ranked: Vec<usize> = (0..INT_SLOTS)
            .filter(|&n| int_weight[n] >= 3 && !always(n))
            .collect();
        ranked.sort_by_key(|&n| (std::cmp::Reverse(int_weight[n]), n));

        // Without virtual registers one temporary still serves results that
        // are written back to the state.
        let most = pressure.iter().copied().max().unwrap_or(0);
        let mut reserve = (most + 1).clamp(2, host.max_temporaries);
        let mut free: Vec<Gpr> = host.saved.iter().chain(host.volatile).copied().collect();
        // Another temporary for shared translations can take the place of a
        // pinned register.
        let pins = free.len() - 1 - usize::from(has_float_environment);
        let shared = |temporaries: usize| -> u64 {
            let blocks = runs.iter().zip(&pressure).zip(&graph.weight);
            blocks
                .map(|((runs, &values), &weight)| {
                    weight * runs.shared_accesses(temporaries.saturating_sub(values.max(1)))
                })
                .sum()
        };
        for _ in 0..MAX_RUN_TEMPORARIES {
            let gain = PROBE_OPERATIONS * (shared(reserve + 1) - shared(reserve));
            let lost = ranked.get(pins - reserve - 1).map_or(0, |&n| int_weight[n]);
            if gain <= lost {
                break;
            }
            reserve += 1;
        }
        let temporaries: Vec<Gpr> = free.split_off(free.len() - reserve);
        free.reverse();

        let mut int_pins = [None; INT_SLOTS];
        int_pins[RETIRE] = free.pop();
        if has_float_environment {
            int_pins[FCSR] = free.pop();
        }
        for n in ranked {
            let Some(reg) = free.pop() else {
                break;
            };
            int_pins[n] = Some(reg);
        }

        let mut float_pins = [None; 32];
        let mut vector_pins = [None; 32];
        let mut least_pin = None;
        let mut simd: Vec<(u64, bool, usize)> = Vec::new();
        if host.early_underflow && least_weight != 0 {
            simd.push((least_weight, false, LEAST));
        }
        for n in 0..32 {
            if float_weight[n] >= 2 {
                simd.push((float_weight[n], false, n));
            }
            if vector_weight[n] >= 3 {
                simd.push((vector_weight[n], true, n));
            }
        }
        simd.sort_by_key(|&(weight, is_vector, n)| (std::cmp::Reverse(weight), is_vector, n));
        simd.truncate(host.simd.len());
        // Scalars take the preferred registers from the front, vectors from
        // the back.
        let (mut front, mut back) = (0, host.simd.len());
        for (_, is_vector, n) in simd {
            if is_vector {
                back -= 1;
                vector_pins[n] = Some(host.simd[back]);
            } else {
                let register = Some(host.simd[front]);
                front += 1;
                match float_pins.get_mut(n) {
                    Some(pin) => *pin = register,
                    None => least_pin = register,
                }
            }
        }

        let pinned = RegSet {
            g: mask_of(&int_pins[..GUEST_GPRS]),
            f: mask_of(&float_pins) as u32,
            v: mask_of(&vector_pins) as u32,
        };

        let dirty_in = forward(
            &graph,
            entry,
            RegSet::default(),
            |a, b| a.union(*b),
            |block, dirty| {
                if callout[block] {
                    *dirty = RegSet::default();
                }
                for op_effects in &op_effects[block] {
                    *dirty = dirty.union(op_effects.defs.intersect(pinned));
                }
            },
        );
        let live_in = liveness(
            func,
            &graph,
            &op_effects,
            &dirty_in,
            &callout,
            pinned,
            options.exits.exact_budget,
        );

        // One check at the entry replaces the checks at several uses.
        let entry_singles = (0..32)
            .filter(|&n| single_weight[n] >= 2 && !options.unknown_floats)
            .fold(0, |set, n| set | (1 << n))
            & anticipated_singles(func, &graph, &callout, inline)
            & pinned.f;
        let single_in = forward(
            &graph,
            entry,
            entry_singles,
            |a, b| a & b,
            |block, singles| {
                if callout[block] {
                    *singles = 0;
                }
                for op in &func.blocks[block].ops {
                    fp::step_singles(&op.kind, inline, pinned.f, singles);
                }
                *singles &= pinned.f;
            },
        );

        Self {
            order: graph.order,
            int_pins,
            float_pins,
            vector_pins,
            least_pin,
            dirty_in,
            live_in,
            single_in,
            entry_singles,
            facts_in,
            entry_vtype,
            temporaries,
            has_floats,
            has_float_environment,
            has_vector,
            reservations,
            runs,
            weight: graph.weight,
        }
    }
}

fn mask_of(pins: &[Option<u8>]) -> u64 {
    pins.iter()
        .enumerate()
        .filter(|(_, pin)| pin.is_some())
        .fold(0, |mask, (n, _)| mask | (1 << n))
}

fn count_bits(mut set: u64, weight: u64, totals: &mut [u64]) {
    while set != 0 {
        let n = set.trailing_zeros() as usize;
        set &= set - 1;
        if let Some(total) = totals.get_mut(n) {
            *total += weight;
        }
    }
}

/// Whether an operation probes the read or the write TLB.
fn memory_kind(kind: &OpKind) -> (bool, bool) {
    match kind {
        OpKind::Load { .. } | OpKind::LoadExclusive { .. } => (true, false),
        OpKind::Store { .. }
        | OpKind::AtomicRmw { .. }
        | OpKind::Cas { .. }
        | OpKind::CasPair { .. }
        | OpKind::StoreExclusive { .. } => (false, true),
        OpKind::RvVector { insn, .. } => match insn & 0x7f {
            0x07 => (true, false),
            0x27 => (false, true),
            _ => (false, false),
        },
        _ => (false, false),
    }
}

/// Vector configuration at every block entry. `entry_vtype` is assumed, and
/// returned, only when it makes an instruction inline that otherwise calls the
/// runtime.
fn vector_facts(
    func: &SmirFunction,
    graph: &Graph,
    callout: &[bool],
    entry_vtype: Option<u8>,
) -> (Vec<vector::Facts>, Option<u8>) {
    let solve = |initial| {
        forward(
            graph,
            graph.order[0],
            initial,
            vector::Facts::meet,
            |block, facts| {
                if callout[block] {
                    *facts = vector::Facts::UNKNOWN;
                }
                for op in &func.blocks[block].ops {
                    facts.step(&op.kind);
                }
            },
        )
    };
    let general = solve(vector::Facts::ENTRY);
    let Some(vtype) = entry_vtype else {
        return (general, None);
    };
    let assumed = solve(vector::Facts {
        vtype: Some(vtype),
        ..vector::Facts::ENTRY
    });
    let gains = func.blocks.iter().enumerate().any(|(i, block)| {
        let (mut without, mut with) = (general[i], assumed[i]);
        without != with
            && !callout[i]
            && block.ops.iter().any(|op| {
                let gain =
                    vector::is_native(&op.kind, with) && !vector::is_native(&op.kind, without);
                without.step(&op.kind);
                with.step(&op.kind);
                gain
            })
    });
    if gains {
        (assumed, Some(vtype))
    } else {
        (general, None)
    }
}

/// Solve a forward problem over blocks reachable from `entry`.
pub(super) fn forward<T: Clone + PartialEq>(
    graph: &Graph,
    entry: usize,
    initial: T,
    meet: impl Fn(&T, &T) -> T,
    transfer: impl Fn(usize, &mut T),
) -> Vec<T> {
    let count = graph.succs.len();
    let mut values: Vec<Option<T>> = vec![None; count];
    values[entry] = Some(initial.clone());
    let mut work = vec![entry];
    while let Some(block) = work.pop() {
        let Some(mut value) = values[block].clone() else {
            continue;
        };
        transfer(block, &mut value);
        for &next in &graph.succs[block] {
            let merged = match &values[next] {
                Some(old) => meet(old, &value),
                None => value.clone(),
            };
            if values[next].as_ref() != Some(&merged) {
                values[next] = Some(merged);
                work.push(next);
            }
        }
    }
    values
        .into_iter()
        .map(|value| value.unwrap_or_else(|| initial.clone()))
        .collect()
}

/// Pinned registers whose value is still needed at each block entry.
fn liveness(
    func: &SmirFunction,
    graph: &Graph,
    op_effects: &[Vec<Effects>],
    dirty_in: &[RegSet],
    callout: &[bool],
    pinned: RegSet,
    exact_budget: bool,
) -> Vec<RegSet> {
    let count = func.blocks.len();
    let mut live_in = vec![RegSet::default(); count];
    loop {
        let mut changed = false;
        for block in (0..count).rev() {
            let mut dirty = if callout[block] {
                RegSet::default()
            } else {
                dirty_in[block]
            };
            let mut dirty_before = Vec::with_capacity(op_effects[block].len());
            for op in &op_effects[block] {
                dirty_before.push(dirty);
                dirty = dirty.union(op.defs.intersect(pinned));
            }
            // Every terminator may leave the region, at the latest through a
            // budgeted backward edge.
            let mut live = dirty;
            for &next in &graph.succs[block] {
                live = live.union(live_in[next]);
            }
            for reg in terminator_uses(&func.blocks[block].terminator) {
                add_register(&mut live, reg);
            }
            for (op, dirty) in op_effects[block].iter().zip(&dirty_before).rev() {
                live = live.minus(op.defs.minus(op.partial)).union(op.uses);
                if op.may_exit {
                    live = live.union(*dirty);
                }
            }
            if callout[block] {
                // The callback reads and writes the state copy.
                live = dirty_in[block];
            } else if exact_budget {
                live = live.union(dirty_in[block]);
            }
            live = live.intersect(pinned);
            if live != live_in[block] {
                live_in[block] = live;
                changed = true;
            }
        }
        if !changed {
            return live_in;
        }
    }
}

/// Registers whose first use on every path from the entry reads a binary32
/// value.
fn anticipated_singles(
    func: &SmirFunction,
    graph: &Graph,
    callout: &[bool],
    inline: fp::Inline,
) -> u32 {
    let count = func.blocks.len();
    let mut result = vec![u32::MAX; count];
    loop {
        let mut changed = false;
        for block in (0..count).rev() {
            // An indirect branch can leave the region at any PC.
            let leaves = matches!(
                func.blocks[block].terminator,
                Terminator::IndirectBranch { .. }
            );
            let mut value = if leaves || graph.succs[block].is_empty() {
                0
            } else {
                graph.succs[block]
                    .iter()
                    .fold(u32::MAX, |value, &next| value & result[next])
            };
            for op in func.blocks[block].ops.iter().rev() {
                fp::step_anticipated(&op.kind, inline, &mut value);
            }
            if callout[block] {
                value = 0;
            }
            if value != result[block] {
                result[block] = value;
                changed = true;
            }
        }
        if !changed {
            return result[graph.order[0]];
        }
    }
}
