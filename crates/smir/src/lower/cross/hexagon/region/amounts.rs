//! Copies of packets with a known order of lanes.
//!
//! A register names the distances of an exchange network or the offset of an
//! alignment. It rarely changes where the code runs often, and with a constant
//! most of these operations only move whole blocks or need one permutation for
//! each. The copies of loops and of blocks therefore take the values that the
//! registers have while the region is compiled. A check in front of a copy
//! compares them, and continues in the packets themselves if one is different.
use super::emit::{Flow, Packet};
use super::form::{self, Node};
use super::loops::{Copied, Premise};
use super::place::place_results;
use super::streams::Stream;
use super::values::{Id, Recorder, Step, Value};
use super::*;
use OpWidth::W32;

/// Whether a register selects an order of lanes in one of the packets.
fn orders(packets: &[&Packet], cell: usize) -> bool {
    let mut amounts = packets.iter().flat_map(|packet| &packet.amounts);
    amounts.any(|&amount| amount == (cell, true))
}

/// Whether a packet of the region writes a register.
fn changes(nodes: &[Node], cell: usize) -> bool {
    let packets = nodes.iter().filter_map(|node| node.packet.as_ref());
    let mut results = packets.flat_map(|packet| &packet.registers);
    results.any(|&(to, _)| to == cell)
}

/// Registers that select an order of lanes or count shifts of vectors and that
/// none of the packets changes, with their values. A count that is known saves
/// little, so it must be a constant or the same in the whole region.
pub(super) fn given(
    nodes: &[Node],
    packets: &[&Packet],
    registers: &HexagonRegisters,
) -> Vec<(usize, u32)> {
    let mut given: Vec<(usize, u32)> = Vec::new();
    for &(cell, _) in packets.iter().flat_map(|packet| &packet.amounts) {
        let mut results = packets.iter().flat_map(|packet| &packet.registers);
        if results.any(|&(to, _)| to == cell) || given.iter().any(|&(known, _)| known == cell) {
            continue;
        }
        // Another packet of the region can be the one that sets it.
        let assigned = form::assigned(nodes, cell).next();
        let current = registers.r.get(cell).copied();
        let current = current.filter(|_| orders(packets, cell) || !changes(nodes, cell));
        if let Some(value) = assigned.or(current) {
            given.push((cell, value));
        }
    }
    given
}

/// Leave the check in front of a copy if a register has another value.
pub(super) fn compare(recorder: &mut Recorder, given: &[(usize, u32)]) {
    for &(cell, value) in given {
        let register = recorder.value(Value::Home(cell));
        let value = recorder.constant(value.into());
        let other = recorder.value(Value::Compare(Condition::Ne, W32, register, value));
        recorder.step(Step::Guard(other), 0);
    }
}

/// Record packets again that run one after the other, with the given values of
/// registers in front of the first one. `known` tells which streams need no
/// comparison of pages.
pub(super) fn repeat(
    nodes: &[Node],
    originals: &[&Packet],
    (isa, options): (HexagonIsa, Options),
    given: &[(usize, u32)],
    premise: Option<Premise>,
    known: &impl Fn(Stream) -> bool,
) -> Option<Vec<Packet>> {
    let mut given: HashMap<usize, u64> = (given.iter())
        .map(|&(cell, value)| (cell, value.into()))
        .collect();
    let mut packets = Vec::with_capacity(nodes.len());
    for (number, (node, original)) in nodes.iter().zip(originals).enumerate() {
        let premise = premise.filter(|_| number + 1 == nodes.len());
        let mut packet = form::record_again(isa, node, options, &given, premise)?;
        take_streams(&mut packet, original, known);
        place_results(&mut packet, options);
        for &(cell, id) in &packet.registers {
            match packet.steps[id as usize] {
                Step::Value(Value::Constant(value)) => given.insert(cell, value),
                _ => given.remove(&cell),
            };
        }
        packets.push(packet);
    }
    Some(packets)
}

/// Give the accesses of a copied packet the streams of the original one.
fn take_streams(packet: &mut Packet, original: &Packet, known: &impl Fn(Stream) -> bool) {
    for index in 0..packet.steps.len() {
        let Step::Translate { probe, .. } = packet.steps[index] else {
            continue;
        };
        let found = original.steps.iter().find_map(|other| match *other {
            Step::Translate {
                probe: same,
                stream,
                ..
            } if same == probe => stream,
            _ => None,
        });
        let known = found.filter(|&stream| known(stream)).map(|stream| {
            let [_, distance] = stream.cells();
            packet.steps.push(Step::Value(Value::Home(distance)));
            packet.steps.len() as Id - 1
        });
        if let Step::Translate { stream, .. } = &mut packet.steps[index] {
            *stream = found;
            if let Some(stream) = stream {
                stream.known = known;
            }
        }
    }
}

/// The copy of a block, if it orders lanes by registers.
fn copy(
    nodes: &[Node],
    range: Range<usize>,
    (isa, options): (HexagonIsa, Options),
    registers: &HexagonRegisters,
) -> Option<Copied> {
    let block = &nodes[range.clone()];
    let originals: Option<Vec<&Packet>> = block.iter().map(|node| node.packet.as_ref()).collect();
    let originals = originals?;
    let ordinary = |(node, packet): (&Node, &&Packet)| {
        packet.lock.is_none() && !node.reserved && !packet.flow.switches()
    };
    if !block.iter().zip(&originals).all(ordinary) {
        return None;
    }
    let given = given(nodes, &originals, registers);
    if !given.iter().any(|&(cell, _)| orders(&originals, cell)) {
        return None;
    }
    let mut copy = repeat(block, &originals, (isa, options), &given, None, &|_| false)?;
    // Only the last packet can continue at an address in a register.
    let mut addresses = Vec::new();
    let mut flow = originals.last()?.flow.clone();
    flow.values(&mut |_, predicted| addresses.append(predicted));
    (copy.last_mut()?.flow).values(&mut |_, predicted| predicted.clone_from(&addresses));

    let mut recorder = Recorder::new(cfg!(target_arch = "aarch64"), options.big_endian, None);
    compare(&mut recorder, &given);
    Some(Copied {
        packets: range,
        check: recorder.into_packet(Vec::new(), Flow::Constant(block[0].pc)),
        copy,
        repeats: false,
    })
}

/// Copies of the blocks outside of the packets that have one already.
pub(super) fn copies(
    nodes: &[Node],
    heads: &[bool],
    (isa, options): (HexagonIsa, Options),
    registers: &HexagonRegisters,
    copies: &mut Vec<Copied>,
) {
    if options.single {
        return;
    }
    let mut start = 0;
    while start < nodes.len() {
        let next = heads[start + 1..].iter().position(|&head| head);
        let end = next.map_or(nodes.len(), |distance| start + 1 + distance);
        let other = |copied: &Copied| copied.packets.start < end && start < copied.packets.end;
        if !copies.iter().any(other) {
            copies.extend(copy(nodes, start..end, (isa, options), registers));
        }
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIRST: u32 = 0x1000;
    const SHUFFLE: u32 = 0x1b14_e360; // { v1:0 = vshuff(v3,v2,r4) }
    const SHIFT: u32 = 0x1964_c0a2; // { v2.w = vasr(v0.w,r4) }
    const RETURN: u32 = 0x529f_c000; // { jumpr r31 }

    /// Compile single-word packets. Returns the packets of each copy, and
    /// whether its check and its packets read R4.
    fn copies_of(code: &[u32], options: Options) -> Vec<(Range<usize>, [bool; 2])> {
        let mut registers = HexagonRegisters::default();
        registers.r[4] = 64;
        let mut fetch = |pc: u32| {
            let index = pc.checked_sub(FIRST)? as usize / 4;
            Some([code.get(index).copied(), None, None, None])
        };
        let isa = HexagonIsa::V68;
        let nodes = form::form(isa, FIRST, &registers, options, &mut fetch);
        let heads = heads(&nodes, &indices(&nodes), options.single);
        let mut all = Vec::new();
        copies(&nodes, &heads, (isa, options), &registers, &mut all);
        let reads = |packet: &Packet| {
            let mut steps = packet.steps.iter();
            steps.any(|step| matches!(step, Step::Value(Value::Home(4))))
        };
        let parts = |copied: Copied| {
            let read = [reads(&copied.check), copied.copy.iter().any(reads)];
            (copied.packets, read)
        };
        all.into_iter().map(parts).collect()
    }

    #[test]
    fn a_block_with_an_order_of_lanes_in_a_register_has_a_copy() {
        const ROTATE: u32 = 0x1964_c722; // { v2 = vror(v7,r4) }
        const NOP: u32 = 0x7f00_c000;
        let options = Options::default();
        let whole = |code: &[u32]| copies_of(code, options);
        let known = [true, false];
        assert_eq!(whole(&[NOP, SHUFFLE, RETURN]), [(0..3, known)]);
        assert_eq!(whole(&[ROTATE, SHUFFLE, RETURN]), [(0..3, known)]);
        // { r5 = r4 } reads the register for another purpose.
        assert_eq!(whole(&[0x7064_c005, SHUFFLE, RETURN]), [(0..3, known)]);

        for other in [
            NOP,
            0xb004_c024, // { r4 = add(r4,#1) }
            0x7065_c004, // { r4 = r5 }
        ] {
            let copies = whole(&[other, [SHUFFLE, NOP][usize::from(other == NOP)], RETURN]);
            assert_eq!(copies, [], "{other:#x}");
        }
        // The count of a shift does not select an order.
        assert_eq!(whole(&[SHIFT, RETURN]), []);
        assert_eq!(whole(&[0x7800_c804, 0x7f00_c000, SHIFT, RETURN]), []);
        // The packet itself knows the amount.
        assert_eq!(whole(&[0x7800_c804, SHUFFLE, RETURN]), []); // { r4 = #64 }
        let single = Options {
            single: true,
            ..options
        };
        assert_eq!(copies_of(&[SHUFFLE, RETURN], single), []);
    }

    /// Another block of the region sets the register to a constant.
    #[test]
    fn a_copy_uses_the_amount_that_its_region_sets() {
        const SET: u32 = 0x7800_c404; // { r4 = #32 }
        const MOVE: u32 = 0x7065_c004; // { r4 = r5 }
        let known = |first, operation| {
            let code = [
                first,
                0x5c00_c006, // { if (p0) jump:nt .+12 }
                operation,
                operation,
                RETURN,
            ];
            let mut registers = HexagonRegisters::default();
            registers.r[4] = 1;
            let mut fetch = |pc: u32| {
                let index = pc.checked_sub(FIRST)? as usize / 4;
                Some([code.get(index).copied(), None, None, None])
            };
            let options = Options::default();
            let nodes = form::form(HexagonIsa::V68, FIRST, &registers, options, &mut fetch);
            let packets: Vec<_> = (nodes.iter())
                .filter(|node| node.pc >= FIRST + 8)
                .filter_map(|node| node.packet.as_ref())
                .collect();
            given(&nodes, &packets, &registers)
        };
        assert_eq!(known(SET, SHUFFLE), [(4, 32)]);
        assert_eq!(known(MOVE, SHUFFLE), [(4, 1)]);
        // A count that changes is not worth a guess.
        assert_eq!(known(SET, SHIFT), [(4, 32)]);
        assert_eq!(known(MOVE, SHIFT), []);
        assert_eq!(known(0x7f00_c000, SHIFT), [(4, 1)]);
    }
}
