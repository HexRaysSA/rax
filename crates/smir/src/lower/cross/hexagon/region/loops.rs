//! Copies of hardware loops with their checks in front of them.
//!
//! Every iteration of a loop compares its addresses with the pages of their
//! streams, and its end looks at SA0 and at LPCFG. If the packets of the loop
//! follow each other and move their base registers by constants, one check in
//! front of the loop can answer all of this for a number of iterations. The
//! copy then only counts them: it ends in the cell `LOOP_STOP`, which has the
//! value of LC0 in the last one.
//!
//! The check and the last iteration of the copy continue in the loop itself,
//! where the vCPU enters as well. The loop leads back to the check.
use super::amounts;
use super::emit::{Flow, Packet};
use super::form::{LC0, Node, SA0, USR};
use super::streams::{Base, Stream};
use super::values::{Id, Recorder, Step, Value};
use super::*;
use OpWidth::{W32, W64};

/// Fewer iterations are not worth the check.
const ITERATIONS: u64 = 4;
/// Greatest step of an address between two iterations.
const STEP: u32 = 256;
/// Greatest distance between accesses with one check.
const LENGTH: u32 = PAGE / 2;
/// LPCFG in USR, the iterations until a pipelined loop sets P3.
const PIPELINE: u64 = 3 << 8;

/// A loop or a block, the check in front of it and its copy.
pub(super) struct Copied {
    pub(super) packets: Range<usize>,
    pub(super) check: Packet,
    pub(super) copy: Vec<Packet>,
    /// The copy leads back to its first packet, without the check.
    pub(super) repeats: bool,
}

/// What the packet at the end of the copy knows.
#[derive(Clone, Copy, Debug)]
pub(super) struct Premise {
    /// SA0, the address of the first packet of the loop.
    head: u32,
    /// The copy has `LOOP_STOP`. Without it, only LC0 ends the loop.
    counted: bool,
}

impl Recorder {
    /// Leave the copy in front of its last packet if the next iteration is not
    /// part of it. The others know that LC0 is above one and LPCFG is zero.
    pub(super) fn begin_end(&mut self, premise: Premise) {
        let count = self.value(Value::Home(LC0));
        let stop = if premise.counted {
            self.value(Value::Home(LOOP_STOP))
        } else {
            self.constant(1)
        };
        let done = self.value(Value::Compare(Condition::Ule, W32, count, stop));
        self.step(Step::Guard(done), 0);
        self.premise = Some(premise);
    }

    /// The constant that a value is because of the premise.
    pub(super) fn established(&self, value: Value) -> Option<u64> {
        if let Value::Home(cell) = value
            && let Some(&given) = self.given.get(&cell)
        {
            return Some(given);
        }
        let premise = self.premise?;
        let is_home = |id: Id, cell: usize| self.as_value(id) == Some(Value::Home(cell));
        match value {
            Value::Home(SA0) => Some(premise.head.into()),
            Value::Compare(condition, W32, count, one)
                if is_home(count, LC0) && self.as_constant(one) == Some(1) =>
            {
                match condition {
                    Condition::Ugt => Some(1),
                    Condition::Ule => Some(0),
                    _ => None,
                }
            }
            Value::Binary(And, _, status, mask)
                if is_home(status, USR)
                    && self.as_constant(mask).is_some_and(|m| m & !PIPELINE == 0) =>
            {
                Some(0)
            }
            _ => None,
        }
    }
}

/// Accesses of one stream in one iteration.
struct Reach {
    stream: Stream,
    access: PageAccess,
    terms: Vec<(usize, u64)>,
    /// Offset of each access from the terms at the start of the iteration, its
    /// extent, and the low bits that its address must not have.
    accesses: Vec<(u32, u32, u32)>,
    step: u32,
}

/// Sum of the constants that a packet adds to a register.
fn increment(packet: &Packet, id: Id, cell: usize) -> Option<u32> {
    let Step::Value(value) = packet.steps[id as usize] else {
        return None;
    };
    match value {
        Value::Home(home) => (home == cell).then_some(0),
        Value::Binary(op @ (Add | Sub), _, a, b) => {
            let Step::Value(Value::Constant(addend)) = packet.steps[b as usize] else {
                return None;
            };
            let sum = increment(packet, a, cell)?;
            Some(match op {
                Add => sum.wrapping_add(addend as u32),
                _ => sum.wrapping_sub(addend as u32),
            })
        }
        Value::Field {
            source,
            lsb: 0,
            bits: 32,
            signed: false,
        } => increment(packet, source, cell),
        _ => None,
    }
}

/// What the packets in front of number `end` add to a register.
fn moved(packets: &[&Packet], cell: usize, end: usize) -> Option<u32> {
    let mut sum = 0u32;
    for packet in &packets[..end] {
        if let Some(&(_, id)) = packet.registers.iter().find(|&&(to, _)| to == cell) {
            sum = sum.wrapping_add(increment(packet, id, cell)?);
        }
    }
    Some(sum)
}

/// The same for the sum of an address.
fn advance(packets: &[&Packet], terms: &[(usize, u64)], end: usize) -> Option<u32> {
    terms.iter().try_fold(0u32, |sum, &(cell, shift)| {
        Some(sum.wrapping_add(moved(packets, cell, end)? << shift))
    })
}

/// The accesses of each stream whose pages the check can find.
fn ranges(packets: &[&Packet]) -> Vec<Reach> {
    let mut ranges: Vec<Option<Reach>> = Vec::new();
    let mut seen: Vec<[usize; 2]> = Vec::new();
    for (number, packet) in packets.iter().enumerate() {
        for step in &packet.steps {
            let Step::Translate {
                address,
                probe,
                stream: Some(stream),
                ..
            } = *step
            else {
                continue;
            };
            let place = match seen.iter().position(|&cells| cells == stream.cells()) {
                Some(place) => place,
                None => {
                    seen.push(stream.cells());
                    let base = Base::of(packet, address);
                    ranges.push(base.and_then(|base| {
                        Some(Reach {
                            stream,
                            access: probe.access,
                            step: advance(packets, &base.terms, packets.len())?,
                            terms: base.terms,
                            accesses: Vec::new(),
                        })
                    }));
                    seen.len() - 1
                }
            };
            let entry = &mut ranges[place];
            let Some(range) = entry else {
                continue;
            };
            let access = Base::of(packet, address)
                .filter(|base| base.terms == range.terms && !stream.leads)
                .and_then(|base| {
                    let moved = advance(packets, &base.terms, number)?;
                    let offset = base.offset.wrapping_add(moved);
                    // An aligned vector is on the page of any of its bytes.
                    let line = probe.aligned && probe.bytes == LINE_BYTES;
                    let extent = if line { 1 } else { probe.bytes };
                    Some((offset, extent, probe.low_bits()))
                });
            match access {
                Some(access) => range.accesses.push(access),
                None => *entry = None,
            }
        }
    }
    let mut ranges: Vec<_> = ranges.into_iter().flatten().collect();
    ranges.retain(Reach::is_small);
    ranges
}

const LINE_BYTES: u32 = 8 * VECTOR_CELLS as u32;

impl Reach {
    /// Offset of the lowest byte.
    fn low(&self) -> u32 {
        let (first, ..) = self.accesses[0];
        let distances = self.accesses.iter();
        let lowest = distances.map(|&(offset, ..)| offset.wrapping_sub(first) as i32);
        first.wrapping_add(lowest.min().unwrap_or(0) as u32)
    }

    /// Bytes from the lowest to the highest one.
    fn bytes(&self) -> u32 {
        let low = self.low();
        let ends = self.accesses.iter();
        ends.map(|&(offset, extent, _)| offset.wrapping_sub(low).saturating_add(extent))
            .max()
            .unwrap_or(0)
    }

    /// The most aligned access: its distance from the lowest byte and the bits
    /// that its address must not have.
    fn alignment(&self) -> (u32, u32) {
        let low = self.low();
        let accesses = self.accesses.iter();
        accesses
            .map(|&(offset, _, bits)| (offset.wrapping_sub(low), bits))
            .max_by_key(|&(_, bits)| bits)
            .unwrap_or((0, 0))
    }

    /// Whether the checks for one iteration also hold for the next ones on the
    /// same page.
    fn is_small(&self) -> bool {
        let step = (self.step as i32).unsigned_abs();
        let (low, (aligned, _)) = (self.low(), self.alignment());
        let is_aligned = |&(offset, _, bits): &(u32, u32, u32)| {
            offset.wrapping_sub(low).wrapping_sub(aligned) & bits == 0 && step & bits == 0
        };
        step <= STEP && self.bytes() <= LENGTH && self.accesses.iter().all(is_aligned)
    }

    /// Find the page of the first iteration. Returns how many more there are on
    /// it, or None if all are.
    fn check(&self, recorder: &mut Recorder) -> Option<Id> {
        let mut sum = recorder.constant(self.low().into());
        for &(cell, shift) in &self.terms {
            let register = recorder.value(Value::Home(cell));
            let shift = recorder.constant(shift);
            let term = recorder.value(Value::Binary(Shl, W32, register, shift));
            sum = recorder.value(Value::Binary(Add, W32, sum, term));
        }
        let (aligned, bits) = self.alignment();
        if bits != 0 {
            let distance = recorder.constant(aligned.into());
            let address = recorder.value(Value::Binary(Add, W32, sum, distance));
            let bits = recorder.constant(bits.into());
            let low = recorder.value(Value::Binary(And, W32, address, bits));
            recorder.step(Step::Guard(low), 0);
        }
        let probe = Probe {
            access: self.access,
            bytes: self.bytes(),
            aligned: false,
            purpose: Purpose::Bytes,
            slot: 0,
        };
        let translate = Step::Translate {
            address: sum,
            enabled: None,
            probe,
            stream: Some(self.stream),
        };
        recorder.step(translate, 64);
        let step = self.step as i32;
        if step == 0 {
            return None;
        }
        let low = recorder.constant(u64::from(PAGE) - 1);
        let offset = recorder.value(Value::Binary(And, W32, sum, low));
        let room = if step > 0 {
            let last = recorder.constant((PAGE - probe.bytes).into());
            recorder.value(Value::Binary(Sub, W32, last, offset))
        } else {
            offset
        };
        Some(divide(recorder, room, step.unsigned_abs()))
    }
}

/// A quotient, or one less, for a dividend below the size of a page.
fn divide(recorder: &mut Recorder, value: Id, divisor: u32) -> Id {
    if divisor.is_power_of_two() {
        let count = recorder.constant(divisor.trailing_zeros().into());
        return recorder.value(Value::Binary(Shr, W32, value, count));
    }
    let reciprocal = recorder.constant((1 << 32) / u64::from(divisor));
    let product = recorder.value(Value::Binary(Mul, W64, value, reciprocal));
    recorder.field(product, 32, 32, false)
}

/// The packet in front of the copy.
fn check(ranges: &[Reach], given: &[(usize, u32)], head: u32, options: Options) -> Packet {
    let mut recorder = Recorder::new(cfg!(target_arch = "aarch64"), options.big_endian, None);
    amounts::compare(&mut recorder, given);
    let count = recorder.value(Value::Home(LC0));
    let least = recorder.constant(ITERATIONS);
    let few = recorder.value(Value::Compare(Condition::Ult, W32, count, least));
    recorder.step(Step::Guard(few), 0);
    let status = recorder.value(Value::Home(USR));
    let pipeline = recorder.constant(PIPELINE);
    let pipelined = recorder.value(Value::Binary(And, W32, status, pipeline));
    recorder.step(Step::Guard(pipelined), 0);
    let start = recorder.value(Value::Home(SA0));
    let head = (recorder.constant(head.into()), head);
    let elsewhere = recorder.value(Value::Compare(Condition::Ne, W32, start, head.0));
    recorder.step(Step::Guard(elsewhere), 0);

    let mut more = None;
    for range in ranges {
        let Some(own) = range.check(&mut recorder) else {
            continue;
        };
        more = Some(match more {
            None => own,
            Some(other) => {
                let less = recorder.value(Value::Compare(Condition::Ult, W32, own, other));
                recorder.value(Value::Select(less, own, other))
            }
        });
    }
    let mut results = Vec::new();
    if let Some(more) = more {
        let rest = recorder.value(Value::Binary(Sub, W32, count, more));
        let one = recorder.constant(1);
        let ends_on_page = recorder.value(Value::Compare(Condition::Ule, W32, count, more));
        let stop = recorder.value(Value::Select(ends_on_page, one, rest));
        results.push((LOOP_STOP, stop));
    }
    recorder.into_packet(results, Flow::Constant(head.1))
}

/// The copy of a loop that ends with the packet `last`, if it has one.
fn copy(
    nodes: &[Node],
    index: &HashMap<u32, usize>,
    last: usize,
    (isa, options): (HexagonIsa, Options),
    registers: &HexagonRegisters,
) -> Option<Copied> {
    let writes = |packet: &Packet, cell| packet.registers.iter().any(|&(to, _)| to == cell);
    let packet = nodes[last].packet.as_ref()?;
    if !writes(packet, LC0) {
        return None;
    }
    let mut first = None;
    packet.flow.targets(&mut |pc, predicted| {
        let head = index.get(&pc).copied();
        first = first.max(head.filter(|&head| predicted && head <= last));
    });
    let first = first?;
    let originals: Option<Vec<&Packet>> = (nodes[first..=last].iter())
        .map(|node| node.packet.as_ref())
        .collect();
    let originals = originals?;
    for (number, packet) in originals.iter().enumerate() {
        let node = &nodes[first + number];
        let next = nodes.get(first + number + 1).map(|node| node.pc);
        let continues =
            matches!(packet.flow, Flow::Constant(pc) if Some(pc) == next && !writes(packet, LC0));
        let ordinary = packet.lock.is_none() && !node.reserved && !packet.flow.switches();
        if !(continues || first + number == last) || !ordinary || writes(packet, SA0) {
            return None;
        }
    }
    let ranges = ranges(&originals);
    let head = nodes[first].pc;
    let premise = Premise {
        head,
        counted: ranges.iter().any(|range| range.step != 0),
    };
    let given = amounts::given(nodes, &originals, registers);
    let known = |stream: Stream| {
        let mut streams = ranges.iter().map(|range| range.stream.cells());
        streams.any(|cells| cells == stream.cells())
    };
    let packets = &nodes[first..=last];
    let premise = Some(premise);
    let copy = amounts::repeat(packets, &originals, (isa, options), &given, premise, &known)?;
    let ends = matches!(copy.last()?.flow, Flow::Constant(pc) if pc == head);
    ends.then(|| Copied {
        packets: first..last + 1,
        check: check(&ranges, &given, head, options),
        copy,
        repeats: true,
    })
}

/// The copies of all loops of a region. The registers predict the values that
/// a loop does not change.
pub(super) fn copies(
    nodes: &[Node],
    isa: HexagonIsa,
    options: Options,
    registers: &HexagonRegisters,
) -> Vec<Copied> {
    // A caller that stops behind every packet needs no fast loops.
    if options.single {
        return Vec::new();
    }
    let index: HashMap<u32, usize> = (nodes.iter().enumerate())
        .map(|(index, node)| (node.pc, index))
        .collect();
    let mut copies: Vec<Copied> = Vec::new();
    for last in 0..nodes.len() {
        let behind = copies.last().map_or(0, |copied| copied.packets.end);
        let copied = copy(nodes, &index, last, (isa, options), registers);
        copies.extend(copied.filter(|copied| copied.packets.start >= behind));
    }
    copies
}

#[cfg(test)]
mod tests {
    use super::super::emit::can_exit;
    use super::super::form::form;
    use super::super::{HexagonIsa, HexagonRegisters, Options};
    use super::*;

    const HEAD: u32 = 0x1000;
    /// { jumpr r31 } behind each loop
    const RETURN: u32 = 0x529f_c000;

    /// Packets of a region in which the loops start at `starts`, loop 0 first.
    fn nodes_of(code: &[u32], starts: [u32; 2], options: Options) -> Vec<Node> {
        let mut registers = HexagonRegisters::default();
        registers.c[0] = starts[0];
        registers.c[2] = starts[1];
        let mut fetch = |pc: u32| {
            let first = pc.checked_sub(HEAD)? as usize / 4;
            let mut words = [None; 4];
            for (word, &value) in words.iter_mut().zip(code.get(first..)?) {
                *word = Some(value);
                if value >> 14 & 3 == 3 {
                    break;
                }
            }
            Some(words)
        };
        form(HexagonIsa::V68, HEAD, &registers, options, &mut fetch)
    }

    /// Compile a loop that starts with the first word.
    fn copies_of(code: &[u32], options: Options) -> Vec<Copied> {
        copies_with(code, options, &HexagonRegisters::default())
    }

    fn copies_with(code: &[u32], options: Options, registers: &HexagonRegisters) -> Vec<Copied> {
        let nodes = nodes_of(code, [HEAD, 0], options);
        copies(&nodes, HexagonIsa::V68, options, registers)
    }

    /// Whether each access of the copy only needs the distance of its page.
    fn known(copied: &Copied) -> Vec<bool> {
        let steps = copied.copy.iter().flat_map(|packet| &packet.steps);
        steps
            .filter_map(|step| match step {
                Step::Translate { stream, .. } => {
                    Some(stream.is_some_and(|stream| stream.known.is_some()))
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn accesses_with_constant_steps_need_no_comparison_in_a_copy() {
        // { r4 = memw(r2++#4) ; r5 = memw(r3++#4) }
        // { r6 = add(r6,r4) ; memw(r8++#4) = r5 }:endloop0
        let code = [0x9b82_4024, 0x9b83_c025, 0xf306_8406, 0xab88_c508, RETURN];
        let copies = copies_of(&code, Options::default());
        let [copied] = &copies[..] else {
            panic!("{} copies", copies.len());
        };
        assert_eq!(copied.packets, 0..2);
        assert_eq!(known(copied), [true; 3]);
        // The check finds the pages and leaves the end of the loop in a cell.
        let steps = copied.check.steps.iter();
        let searches = steps.filter(|step| matches!(step, Step::Translate { .. }));
        assert_eq!(searches.count(), 3);
        assert!(matches!(copied.check.registers[..], [(LOOP_STOP, _)]));
        // Only the comparison with this cell can leave the copy.
        let exits = |packet: &Packet| packet.steps.iter().filter(|step| can_exit(step)).count();
        let exits: Vec<_> = copied.copy.iter().map(exits).collect();
        assert_eq!(exits, [0, 1]);
        assert!(matches!(copied.copy[1].flow, Flow::Constant(HEAD)));
    }

    #[test]
    fn an_access_at_any_address_keeps_its_search_in_a_copy() {
        // { r2 = memw(r2+#0) ; memw(r8++#4) = r5 }:endloop0
        let code = [0x9182_8002, 0xab88_c508, RETURN];
        let copies = copies_of(&code, Options::default());
        let [copied] = &copies[..] else {
            panic!("{} copies", copies.len());
        };
        assert_eq!(known(copied), [false, true]);
    }

    /// Whether the check compares R4, and whether the copy reads it.
    fn uses_of_amount(before: &[u32]) -> [bool; 2] {
        const ROTATE: u32 = 0x1964_c022; // { v2 = vror(v0,r4) }
        let code = [before, &[ROTATE, 0x7f00_8000, 0x7f00_c000, RETURN]].concat();
        let mut registers = HexagonRegisters::default();
        registers.r[4] = 5;
        let copies = copies_with(&code, Options::default(), &registers);
        let [copied] = &copies[..] else {
            panic!("{} copies of {code:08x?}", copies.len());
        };
        let reads = |packet: &Packet| {
            let mut steps = packet.steps.iter();
            steps.any(|step| matches!(step, Step::Value(Value::Home(4))))
        };
        [reads(&copied.check), copied.copy.iter().any(reads)]
    }

    #[test]
    fn a_copy_knows_the_amounts_that_its_loop_does_not_change() {
        assert_eq!(uses_of_amount(&[]), [true, false]);
        // { r4 = #64 }
        assert_eq!(uses_of_amount(&[0x7800_c804]), [false, false]);
        // { r4 = add(r4,#1) }
        assert_eq!(uses_of_amount(&[0xb004_c024]), [false, true]);
        // { r4 = r5 }
        assert_eq!(uses_of_amount(&[0x7065_c004]), [false, true]);
    }

    #[test]
    fn a_packet_can_end_two_loops_in_its_region() {
        let code = [
            0x6235_c001, // { lc0 = r21 }
            0x9b82_c024, // { r4 = memw(r2++#4) }
            0x7f00_8000, // { nop ; nop ; r4 = memw(r2++#4) }:endloop01
            0x7f00_8000,
            0x9b82_c024,
            RETURN,
        ];
        let nodes = nodes_of(&code, [HEAD + 4, HEAD], Options::default());
        let mut targets = Vec::new();
        let packet = nodes[2].packet.as_ref().expect("end of both loops");
        packet.flow.targets(&mut |pc, _| targets.push(pc));
        targets.sort_unstable();
        assert_eq!(targets, [HEAD, HEAD + 4, HEAD + 20]);
        let registers = HexagonRegisters::default();
        let copies = copies(&nodes, HexagonIsa::V68, Options::default(), &registers);
        let copied: Vec<_> = copies.into_iter().map(|copied| copied.packets).collect();
        assert_eq!(copied, [1..3]);
    }

    #[test]
    fn loops_that_the_check_cannot_predict_have_no_copy() {
        const LOAD: u32 = 0x9b82_c024; // { r4 = memw(r2++#4) }
        const END: [u32; 2] = [0x7f00_8000, LOAD]; // the same with :endloop0
        let count = |words: &[u32], options| {
            let code = [words, &END, &[RETURN]].concat();
            copies_of(&code, options).len()
        };
        assert_eq!(count(&[LOAD], Options::default()), 1);
        for packet in [
            0x6235_c000, // { sa0 = r21 }
            0x6235_c001, // { lc0 = r21 }
            0x5cdf_e0ee, // { if (p0) jump:nt . - 36 }
            0x9202_c004, // { r4 = memw_locked(r2) }
        ] {
            assert_eq!(count(&[packet], Options::default()), 0, "{packet:#x}");
        }
        let single = Options {
            single: true,
            ..Options::default()
        };
        assert_eq!(count(&[LOAD], single), 0);
    }
}
