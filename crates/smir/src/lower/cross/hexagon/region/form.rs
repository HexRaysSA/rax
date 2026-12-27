//! Selection of the packets of a region and of the registers it keeps in
//! host registers.
use super::*;
use crate::abi::hexagon::frame::{PRED, SYSTEM_IN, SYSTEM_OUT};
use decode::{GuestTransfer, SupervisorOperation, SupervisorTransfer};
use place::place_results;
use values::{Id, Lock, Micro, Store};

pub(super) struct Node {
    pub(super) pc: u32,
    pub(super) words: [Option<u32>; 4],
    /// None if the vCPU has to execute the packet.
    pub(super) packet: Option<Packet>,
    /// Predicted targets of its indirect branch, all of them in the region.
    pub(super) candidates: Vec<u32>,
    /// The packet has HVX instructions.
    pub(super) vector: bool,
    /// The frame can hold a native reservation when the packet starts.
    pub(super) reserved: bool,
}

impl Node {
    /// Whether the frame can hold a native reservation behind the packet.
    pub(super) fn reserves(&self) -> bool {
        match self.packet.as_ref().map(|packet| packet.lock) {
            Some(None) => self.reserved,
            Some(Some(lock)) => matches!(lock, Lock::Reserve { .. }),
            None => false,
        }
    }
}

const SA0: usize = CONTROL;
const SA1: usize = CONTROL + 2;
const USR: usize = CONTROL + 8;
const GP: usize = CONTROL + 11;
const LINK: usize = 31;
/// Fields of USR that decide how the vCPU runs and counts packets: the
/// enables of the FP traps, and PCUME, PCGME and PCMME. They are constant in
/// a region, and so are the traps in the cell `FP_TRAPS`.
const MODES: u64 = 0x1f << 25 | 7 << 10;

/// Weight of a packet inside of a loop, relative to one outside of it.
const LOOP_WEIGHT: u32 = 8;

/// Address after the last word of a packet.
fn end(pc: u32, words: &[Option<u32>; 4]) -> u32 {
    pc.wrapping_add(4 * words.iter().flatten().count() as u32)
}

/// Repeat the admission of the vCPU. None if the packet is not valid, which
/// the vCPU reports when it reaches the packet. The flag is set for packets
/// that write the whole USR and can thereby change `MODES`.
fn admit(isa: HexagonIsa, words: &[Option<u32>; 4]) -> Option<(PacketRules, bool)> {
    use decode::DecodedInsn;
    let mut rules = PacketRules::default();
    let mut status = false;
    let mut extension = None;
    for word in words.iter().copied().flatten() {
        if !rules.word(word) {
            return None;
        }
        if (word >> 14) & 3 == 0 {
            let (high, low) = decode::decode_duplex_extended(word, isa, extension)?;
            if !rules.accept(&high.insn, high.opcode, isa)
                || !rules.accept(&low.insn, low.opcode, isa)
            {
                return None;
            }
            extension = None;
            continue;
        }
        let (decoded, _) = decode::packet_word(word, extension.take(), isa).ok()?;
        if !rules.accept(&decoded.insn, decoded.opcode, isa) {
            return None;
        }
        match decoded.insn {
            DecodedInsn::ImmExt { value } => extension = Some(value),
            DecodedInsn::TfrRrCr { dst: 8, .. } | DecodedInsn::TfrRrCrPair { dst: 8, .. } => {
                status = true;
            }
            _ => {}
        }
    }
    (rules.predicate_error().is_none() && rules.valid_histogram()).then_some((rules, status))
}

fn flow(recorder: &mut Recorder, id: Id, depth: u32) -> Option<Flow> {
    if let Some(pc) = recorder.as_constant(id) {
        return Some(Flow::Constant(pc as u32));
    }
    if let Some(Value::Select(condition, a, b)) = recorder.as_value(id)
        && depth < 4
    {
        return Some(Flow::Select(
            condition,
            Box::new(flow(recorder, a, depth + 1)?),
            Box::new(flow(recorder, b, depth + 1)?),
        ));
    }
    Some(Flow::Value(recorder.word(id)))
}

/// Supervisor registers without an effect on the execution of packets, SGP0,
/// SGP1 and ELR.
const PLAIN: u32 = 0b1011;
const ELR: usize = SUPERVISOR + 3;
/// First half of PCYCLE.
const PCYCLE: usize = SUPERVISOR + 30;

/// Transfer of one or two guest or supervisor registers.
struct SystemTransfer {
    /// Home of the first register, which has the number `index`.
    home: usize,
    index: u8,
    pair: bool,
    writes: bool,
    denied: usize,
}

impl SystemTransfer {
    /// None if the vCPU has to do it.
    fn new(guest: Option<GuestTransfer>, supervisor: Option<SupervisorTransfer>) -> Option<Self> {
        if let Some(access) = guest {
            let last = access.guest + u8::from(access.pair);
            return (supervisor.is_none() && usize::from(last) < EVENT_REGISTERS).then(|| Self {
                home: GUEST + usize::from(access.guest),
                index: access.guest,
                pair: access.pair,
                writes: access.to_guest,
                denied: GUEST_DENIED,
            });
        }
        let access = supervisor?;
        let permitted = match access.operation {
            SupervisorOperation::Read => u32::MAX,
            SupervisorOperation::Write | SupervisorOperation::Swap => PLAIN,
            _ => return None,
        };
        let registers = if access.pair { 3u32 } else { 1 }.checked_shl(access.system.into())?;
        (registers & !permitted == 0).then(|| Self {
            home: SUPERVISOR + usize::from(access.system),
            index: access.system,
            pair: access.pair,
            writes: access.writes_system(),
            denied: SUPERVISOR_DENIED,
        })
    }

    /// Homes of the registers, and the cell of each among the system cells of
    /// a packet.
    fn cells(&self) -> impl Iterator<Item = (usize, usize)> {
        let (home, index) = (self.home, usize::from(self.index));
        (0..=usize::from(self.pair)).map(move |half| (home + half, (index + half) & 1))
    }

    /// Leave the packet to the vCPU without the privilege, and supply the
    /// old values.
    fn begin(&self, recorder: &mut Recorder) {
        let denied = recorder.value(Value::Home(self.denied));
        recorder.step(Step::Guard(denied), 0);
        for (home, cell) in self.cells() {
            let value = if home >= PCYCLE && !self.writes {
                let cycles = recorder.counter(Counter::PCycle);
                recorder.field(cycles, 32 * (home - PCYCLE) as u32, 32, false)
            } else {
                recorder.value(Value::Home(home))
            };
            recorder.cells.insert(SYSTEM_IN + cell, value);
        }
    }

    fn results(&self, recorder: &mut Recorder) -> Vec<(usize, Id)> {
        if !self.writes {
            return Vec::new();
        }
        self.cells()
            .map(|(home, cell)| {
                let value = recorder.cell(SYSTEM_OUT + cell);
                let mut value = recorder.word(value);
                if home == ELR {
                    // Writes clear the low bits.
                    let mask = recorder.constant(0xffff_fffc);
                    value = recorder.value(Value::Binary(And, OpWidth::W32, value, mask));
                }
                (home, value)
            })
            .collect()
    }
}

/// Record a service of the virtual machine that only moves registers or reads
/// the time. The others change the memory map, the controller or the clocks,
/// or leave the instruction stream.
fn service(pc: u32, word: u32) -> Option<Packet> {
    let Some((0, number)) = rax_model_hexagon::hvm::trap_operands(word) else {
        return None;
    };
    let mut recorder = Recorder::new(cfg!(target_arch = "aarch64"), false, None);
    let denied = recorder.value(Value::Home(SERVICES_DENIED));
    recorder.step(Step::Guard(denied), 0);
    let mut registers = Vec::new();
    match number {
        // vmsetie, which returns the old enable.
        3 => {
            let argument = recorder.value(Value::Home(0));
            let enable = recorder.field(argument, 0, 1, false);
            let ready = recorder.value(Value::Home(READY));
            let interrupt = recorder.value(Value::Binary(And, OpWidth::W64, enable, ready));
            recorder.step(Step::Guard(interrupt), 0);
            let old = recorder.value(Value::Home(ENABLE));
            registers.push((0, old));
            registers.push((ENABLE, enable));
        }
        // vmgetie
        4 => registers.push((0, recorder.value(Value::Home(ENABLE)))),
        // vmgettime
        14 => {
            let time = recorder.counter(Counter::Time);
            registers.push((0, recorder.field(time, 0, 32, false)));
            registers.push((1, recorder.field(time, 32, 32, false)));
        }
        // vmsetregs
        21 => {
            for index in 0..EVENT_REGISTERS {
                let value = recorder.value(Value::Home(index));
                registers.push((GUEST + index, recorder.word(value)));
            }
        }
        // vmgetregs
        22 => {
            for index in 0..EVENT_REGISTERS {
                registers.push((index, recorder.value(Value::Home(GUEST + index))));
            }
        }
        _ => return None,
    }
    Some(Packet {
        steps: recorder.steps,
        stores: Vec::new(),
        registers,
        kernels: Vec::new(),
        lines: Vec::new(),
        placed: Vec::new(),
        flow: Flow::Constant(pc.wrapping_add(4)),
        lock: None,
        single: false,
    })
}

/// Record one packet. None if only the vCPU can execute it.
pub(super) fn record(
    isa: HexagonIsa,
    pc: u32,
    words: &[Option<u32>; 4],
    options: Options,
    (rules, status): (&PacketRules, bool),
    vectors: Option<simd::Machine>,
) -> Option<Packet> {
    if rules.rte || rules.machine.is_some() {
        return None;
    }
    // These instructions are alone in their packet.
    if let [Some(word), None, None, None] = *words
        && let Some(packet) = service(pc, word)
    {
        return Some(packet);
    }
    let transfer = match (rules.guest, rules.supervisor) {
        (None, None) => None,
        (guest, supervisor) => Some(SystemTransfer::new(guest, supervisor)?),
    };
    let function = lift(isa, pc, words, options.level)?;
    let block = function.entry_block()?;
    let Terminator::IndirectBranch { target, .. } = block.terminator else {
        return None;
    };
    if function.blocks.len() != 1 {
        return None;
    }
    let mut recorder = Recorder::new(cfg!(target_arch = "aarch64"), options.big_endian, vectors);
    recorder.single = options.single;
    if let Some(transfer) = &transfer {
        transfer.begin(&mut recorder);
    }
    let layout = scalar::lower_in(
        &mut recorder,
        &block.ops,
        Profile::for_isa(isa),
        target,
        PLACEMENT,
    )?;
    if !recorder.complete() {
        return None;
    }
    let controls = layout.controls.ordinary_writes()?;
    let flow = match layout.constant_pc {
        Some(pc) => Flow::Constant(pc),
        None => {
            let next = recorder.cell(NEXT_PC);
            flow(&mut recorder, next, 0)?
        }
    };

    let mut registers = Vec::new();
    let mut commit = |recorder: &mut Recorder, cell: usize, id: Id| {
        if recorder.as_value(id) != Some(Value::Home(cell)) {
            registers.push((cell, id));
        }
    };
    for cell in 0..PRED {
        if recorder.cells.contains_key(&cell) {
            let id = recorder.cell(cell);
            let id = recorder.word(id);
            commit(&mut recorder, cell, id);
        }
    }
    // The end of the inner loop may set P3 for a pipelined loop. Any other
    // predicate that the packet only reads can have temporary writes.
    let predicates = rules.predicate_writes() | u8::from(rules.loop_ends().0) << 3;
    for index in (0..4).filter(|index| predicates & 1 << index != 0) {
        let cell = PRED + index;
        if recorder.cells.contains_key(&cell) {
            let id = recorder.cell(cell);
            let id = recorder.field(id, 0, 8, false);
            commit(&mut recorder, cell, id);
        }
    }
    for cell in (0..32)
        .filter(|index| controls & 1 << index != 0)
        .map(|index| CONTROL + index)
        .filter(|&cell| cell != USR)
    {
        let id = recorder.cell(cell);
        let mut id = recorder.word(id);
        if cell == GP {
            // C11 has no low six bits.
            let mask = recorder.constant(0xffff_ffc0);
            id = recorder.value(Value::Binary(And, OpWidth::W32, id, mask));
        }
        commit(&mut recorder, cell, id);
    }
    if let Some(transfer) = &transfer {
        for (cell, id) in transfer.results(&mut recorder) {
            commit(&mut recorder, cell, id);
        }
    }
    // Loop packets write LPCFG, and arithmetic adds its sticky flags.
    let sticky = recorder.cell(STICKY);
    let flags = recorder.field(sticky, 0, 6, false);
    let new = recorder.cell(USR);
    let new = recorder.word(new);
    if status {
        let old = recorder.value(Value::Home(USR));
        let changed = recorder.value(Value::Binary(Xor, OpWidth::W32, new, old));
        let modes = recorder.constant(MODES);
        let changed = recorder.value(Value::Binary(And, OpWidth::W32, changed, modes));
        recorder.step(Step::Guard(changed), 0);
    }
    let new = recorder.value(Value::Binary(Or, OpWidth::W64, new, flags));
    if rules.has_fp_operation() {
        // V68 PRM §4.3.4. The packet samples all sticky flags, also those of
        // earlier packets.
        let traps = recorder.value(Value::Home(FP_TRAPS));
        let raised = recorder.value(Value::Binary(And, OpWidth::W32, new, traps));
        recorder.step(Step::Guard(raised), 0);
    }
    commit(&mut recorder, USR, new);
    let lock = recorder.lock;
    if let Some(lock) = lock {
        let zero = recorder.constant(0);
        let (host, address, bytes) = match lock {
            Lock::Reserve {
                host,
                address,
                bytes,
            } => (host, address, recorder.constant(bytes.into())),
            Lock::Release => (zero, zero, zero),
        };
        commit(&mut recorder, RESERVED_HOST, host);
        commit(&mut recorder, RESERVED_ADDRESS, address);
        commit(&mut recorder, RESERVED_BYTES, bytes);
    }

    let mut lines: Vec<_> = layout
        .vectors
        .results(VECTORS)
        .filter(|(to, from)| to != from)
        .collect();
    let written: Vec<_> = lines.iter().map(|&(to, _)| to).collect();
    let mut spare = 0;
    for (to, from) in &mut lines {
        // Another result of this packet replaces the source register.
        if written.iter().any(|other| other == from && other != to) {
            if spare == SPARE_LINES {
                return None;
            }
            let copy = SPARE + spare * VECTOR_CELLS;
            spare += 1;
            recorder.step(
                Step::CopyLine {
                    to: copy,
                    from: *from,
                },
                0,
            );
            *from = copy;
        }
    }
    recorder.supported.then_some(Packet {
        steps: recorder.steps,
        stores: recorder.stores,
        registers,
        kernels: Vec::new(),
        lines,
        placed: Vec::new(),
        flow,
        lock,
        single: options.single,
    })
}

/// Visit the direct targets of a packet.
pub(super) fn targets(flow: &Flow, visit: &mut impl FnMut(u32)) {
    match flow {
        Flow::Constant(pc) => visit(*pc),
        Flow::Value(_) => {}
        Flow::Select(_, a, b) => {
            targets(a, visit);
            targets(b, visit);
        }
    }
}

fn indirect(flow: &Flow) -> Option<Id> {
    match flow {
        Flow::Constant(_) => None,
        Flow::Value(id) => Some(*id),
        Flow::Select(_, a, b) => indirect(a).or_else(|| indirect(b)),
    }
}

/// Values that packets of the region give to a register cell.
fn assigned(nodes: &[Node], cell: usize) -> impl Iterator<Item = u32> + '_ {
    nodes.iter().filter_map(move |node| {
        let packet = node.packet.as_ref()?;
        let &(_, id) = packet.registers.iter().find(|&&(to, _)| to == cell)?;
        match packet.steps[id as usize] {
            Step::Value(Value::Constant(value)) => Some(value as u32),
            _ => None,
        }
    })
}

fn predict(nodes: &[Node], node: usize, registers: &HexagonRegisters) -> Vec<u32> {
    let mut candidates = Vec::new();
    let Some(packet) = &nodes[node].packet else {
        return candidates;
    };
    let Some(id) = indirect(&packet.flow) else {
        return candidates;
    };
    let mut add = |pc: u32| {
        if pc != 0 && !candidates.contains(&pc) && candidates.len() < MAX_CANDIDATES {
            candidates.push(pc);
        }
    };
    match packet.steps[id as usize] {
        Step::Value(Value::Home(cell @ (SA0 | SA1))) => {
            assigned(nodes, cell).for_each(&mut add);
            add(registers.control(cell - CONTROL));
        }
        Step::Value(Value::Home(cell)) if cell < PRED && cell != LINK => {
            assigned(nodes, cell).for_each(&mut add);
        }
        // Returns, also with a link register from the stack.
        _ => assigned(nodes, LINK).for_each(&mut add),
    }
    candidates
}

/// Collect the packets that are reachable from `entry`, in an order that
/// lets most of them continue without a branch.
pub(super) fn form(
    isa: HexagonIsa,
    entry: u32,
    registers: &HexagonRegisters,
    options: Options,
    fetch: Fetch<'_>,
) -> Vec<Node> {
    let limit = options.packets;
    let vectors = simd::Machine::detect().filter(|_| options.simd);
    let mut nodes: Vec<Node> = Vec::new();
    let mut known = std::collections::HashSet::new();
    let mut pending = std::collections::VecDeque::from([entry]);
    loop {
        while let Some(start) = pending.pop_front() {
            let mut pc = start;
            while nodes.len() < limit && known.insert(pc) {
                let Some(words) = fetch(pc) else { break };
                let Some((rules, status)) = admit(isa, &words) else {
                    break;
                };
                let rules_and_status = (&rules, status);
                let packet = record(isa, pc, &words, options, rules_and_status, vectors);
                let end = end(pc, &words);
                let mut next = None;
                match &packet {
                    Some(packet) => targets(&packet.flow, &mut |target| {
                        if target == end {
                            next = Some(end);
                        } else if !known.contains(&target) {
                            pending.push_back(target);
                        }
                    }),
                    None => next = Some(end),
                }
                nodes.push(Node {
                    pc,
                    words,
                    packet,
                    candidates: Vec::new(),
                    vector: rules.uses_hvx(),
                    reserved: false,
                });
                let Some(next) = next.or_else(|| {
                    // Keep the target of a jump next to it.
                    while let Some(target) = pending.pop_back() {
                        if !known.contains(&target) {
                            return Some(target);
                        }
                    }
                    None
                }) else {
                    break;
                };
                pc = next;
            }
        }
        for index in 0..nodes.len() {
            nodes[index].candidates = predict(&nodes, index, registers);
        }
        if nodes.len() < limit {
            for node in &nodes {
                let new = node.candidates.iter().filter(|&pc| !known.contains(pc));
                pending.extend(new);
            }
        }
        if pending.is_empty() {
            break;
        }
    }
    let included: std::collections::HashSet<_> = nodes.iter().map(|node| node.pc).collect();
    for node in &mut nodes {
        node.candidates.retain(|pc| included.contains(pc));
    }
    let index: HashMap<u32, usize> = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.pc, index))
        .collect();
    guard_reservations(&mut nodes, &index);
    for packet in nodes.iter_mut().filter_map(|node| node.packet.as_mut()) {
        place_results(packet);
    }
    // A packet alone in its run has no use for the pages of others.
    if !options.single {
        streams::assign(&mut nodes, &index);
    }
    nodes
}

/// Find the packets that a native reservation can reach, and test their
/// stores against it. A region is always entered without a reservation, or
/// again at the packet that it left with one.
fn guard_reservations(nodes: &mut [Node], index: &HashMap<u32, usize>) {
    let mut pending: Vec<usize> = (0..nodes.len()).collect();
    while let Some(source) = pending.pop() {
        if !nodes[source].reserves() {
            continue;
        }
        let mut next = nodes[source].candidates.clone();
        if let Some(packet) = &nodes[source].packet {
            targets(&packet.flow, &mut |pc| next.push(pc));
        }
        for target in next.iter().filter_map(|pc| index.get(pc)) {
            if !std::mem::replace(&mut nodes[*target].reserved, true) {
                pending.push(*target);
            }
        }
    }
    for node in nodes.iter_mut().filter(|node| node.reserved) {
        if let Some(packet) = &mut node.packet {
            packet.guard_reservation();
        }
    }
}

fn mark(registers: &mut Registers, cell: usize) {
    match cell {
        PRED..OLD_PRED => registers.predicates |= 1 << (cell - PRED),
        CONTROL..P3_SELECTED => registers.controls |= 1 << (cell - CONTROL),
        GUEST..SUPERVISOR => registers.guest |= 1 << (cell - GUEST),
        SUPERVISOR..GUEST_DENIED => registers.supervisor |= 1 << (cell - SUPERVISOR),
        COUNTERS..TIMER_PHASE => registers.counters |= 1 << ((cell - COUNTERS) / 2),
        VECTORS..PREDICATES => registers.vectors |= 1 << ((cell - VECTORS) / VECTOR_CELLS),
        PREDICATES..MAX_CELLS => {
            registers.vector_predicates |= 1 << ((cell - PREDICATES) / VECTOR_CELLS)
        }
        _ => {}
    }
}

/// Registers that the packets use and change. The used vector and system
/// registers include the changed ones, because not every path changes them.
pub(super) fn registers(nodes: &[Node]) -> (Registers, Registers) {
    let mut used = Registers::default();
    let mut changed = Registers::default();
    for packet in nodes.iter().filter_map(|node| node.packet.as_ref()) {
        for step in &packet.steps {
            match step {
                Step::Value(Value::Home(cell)) => mark(&mut used, *cell),
                Step::Loop { body, .. } => {
                    for micro in body {
                        if let Micro::LoadChunk(_, base) | Micro::IndexedChunk(base) = micro {
                            mark(&mut used, *base);
                        }
                    }
                }
                Step::Vectors(kernel) => {
                    for cell in kernel.inputs() {
                        mark(&mut used, cell);
                    }
                }
                Step::Row { base, .. } => mark(&mut used, *base),
                Step::CopyLine { from, .. } => mark(&mut used, *from),
                _ => {}
            }
        }
        for store in &packet.stores {
            match store {
                Store::Scalar { .. } => {}
                Store::Line { from, mask, .. } => {
                    mark(&mut used, *from);
                    if let Some(mask) = mask {
                        mark(&mut used, *mask);
                    }
                }
                Store::Elements { from, .. } => mark(&mut used, *from),
            }
        }
        for cell in packet.kernels.iter().flat_map(simd::Kernel::inputs) {
            mark(&mut used, cell);
        }
        for &(cell, _) in &packet.registers {
            mark(&mut changed, cell);
        }
        for &(to, from) in &packet.lines {
            mark(&mut used, from);
            mark(&mut changed, to);
        }
        for &cell in &packet.placed {
            mark(&mut changed, cell);
        }
    }
    used.vectors |= changed.vectors;
    used.vector_predicates |= changed.vector_predicates;
    used.guest |= changed.guest;
    used.supervisor |= changed.supervisor;
    (used, changed)
}

/// Whether the region writes the register in this cell.
pub(super) fn changes(changed: &Registers, nodes: &[Node], cell: usize) -> bool {
    match cell {
        PRED..OLD_PRED => changed.predicates & 1 << (cell - PRED) != 0,
        CONTROL..P3_SELECTED => changed.controls & 1 << (cell - CONTROL) != 0,
        _ => nodes
            .iter()
            .filter_map(|node| node.packet.as_ref())
            .any(|packet| packet.registers.iter().any(|&(to, _)| to == cell)),
    }
}

/// Packets of each loop, from the target of a branch that leads back to the
/// packet with the branch.
pub(super) fn loops(nodes: &[Node], index: &HashMap<u32, usize>) -> Vec<Range<usize>> {
    let mut loops = Vec::new();
    for (source, node) in nodes.iter().enumerate() {
        let Some(packet) = &node.packet else {
            continue;
        };
        let mut add = |pc: u32| {
            if let Some(&target) = index.get(&pc)
                && target <= source
            {
                loops.push(target..source + 1);
            }
        };
        targets(&packet.flow, &mut add);
        node.candidates.iter().copied().for_each(add);
    }
    loops
}

/// Expected executions of each packet, relative to one outside of all loops.
pub(super) fn weights(packets: usize, loops: &[Range<usize>]) -> Vec<u32> {
    let mut weights = vec![1u32; packets];
    for packets in loops {
        for weight in &mut weights[packets.clone()] {
            *weight = weight.saturating_mul(LOOP_WEIGHT).min(1 << 12);
        }
    }
    weights
}

/// Assign host registers to the most used register cells and streams. Exits do
/// not store the registers of a stream. Its cells then keep an earlier page
/// with its distance, so a stream has either two registers or none.
pub(super) fn pins(
    nodes: &[Node],
    index: &HashMap<u32, usize>,
    available: &[Phys],
) -> HashMap<usize, Phys> {
    let weights = weights(nodes.len(), &loops(nodes, index));
    // The state of reservations is only used around locked accesses.
    let pinnable = |cell: usize| cell < P3_SELECTED;
    let mut score: HashMap<usize, u32> = HashMap::new();
    for (node, weight) in nodes.iter().zip(weights) {
        let Some(packet) = &node.packet else {
            continue;
        };
        // The recorder reads registers that some packets do not need.
        let steps = packet.steps.iter().zip(packet.live());
        for (step, _) in steps.filter(|(_, live)| *live) {
            match step {
                Step::Value(Value::Home(cell)) if pinnable(*cell) => {
                    *score.entry(*cell).or_default() += weight;
                }
                // A leading access writes the page to either place.
                Step::Translate {
                    stream: Some(stream),
                    ..
                } if !stream.leads => {
                    let [first, _] = stream.cells();
                    *score.entry(first).or_default() += weight;
                }
                _ => {}
            }
        }
        for &(cell, _) in packet.registers.iter().filter(|(cell, _)| pinnable(*cell)) {
            *score.entry(cell).or_default() += weight;
        }
    }
    let mut order: Vec<_> = score.into_iter().filter(|&(_, score)| score > 1).collect();
    order.sort_unstable_by_key(|&(cell, score)| (std::cmp::Reverse(score), cell));
    let mut free = available;
    let mut pins = HashMap::new();
    for (first, _) in order {
        let cells = if pinnable(first) {
            1
        } else {
            streams::STREAM_STRIDE
        };
        if let Some((registers, rest)) = free.split_at_checked(cells) {
            pins.extend((first..).zip(registers.iter().copied()));
            free = rest;
        }
    }
    pins
}
