//! Vector results in the lines of their registers.
//!
//! The lowering computes every vector in a line of its own, because an exit
//! has to find the registers unchanged, and the commit copies the line to the
//! register. Behind the last exit of a packet nothing needs the old registers
//! except its own operations. Operations of SIMD registers without a reader
//! in front of an exit therefore move behind the last one, and a result that
//! overwrites nothing which is still read goes to the register itself.
use super::super::simd::{self, LINE};
use super::emit::{Packet, can_exit};
use super::values::{Elements, Step, Store, Value};
use super::{PREDICATES, VECTORS};
use std::ops::Range;

/// Lines of V0..V31 and Q0..Q3.
const REGISTERS: Range<usize> = VECTORS..PREDICATES + 4 * LINE;

fn line(cell: usize) -> Range<usize> {
    cell..cell + LINE
}

fn overlap(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

fn overlaps(ranges: &[Range<usize>], cells: &Range<usize>) -> bool {
    ranges.iter().any(|range| overlap(range, cells))
}

/// Frame cells that a step uses, apart from register homes.
#[derive(Default)]
struct Cells {
    read: Vec<Range<usize>>,
    written: Vec<Range<usize>>,
}

impl Cells {
    /// False for a loop over 64-bit cells, whose cells are not looked at.
    fn add(&mut self, step: &Step) -> bool {
        match step {
            Step::Value(_)
            | Step::Fence
            | Step::Guard(_)
            | Step::Exclude(_)
            | Step::Translate { .. }
            | Step::Fetch { .. }
            | Step::Float { .. }
            | Step::Confine { .. } => {}
            Step::Cell(cell) => self.read.push(*cell..cell + 1),
            Step::Row { base, mask, .. } => self.read.push(*base..base + *mask as usize + 1),
            Step::Put(cell, _) => self.written.push(*cell..cell + 1),
            Step::Loop { .. } => return false,
            Step::Vectors(kernel) => self.add_kernel(kernel),
            Step::CopyLine { to, from } => {
                self.read.push(line(*from));
                self.written.push(line(*to));
            }
            Step::FetchLine { to, .. } => self.written.push(line(*to)),
            Step::Gather { elements, to } => {
                self.add_elements(elements);
                self.written.push(line(*to));
            }
            Step::Locate(elements) => self.add_elements(elements),
        }
        true
    }

    fn add_kernel(&mut self, kernel: &simd::Kernel) {
        self.read.extend(kernel.reads());
        self.written.extend(kernel.writes());
    }

    fn add_elements(&mut self, elements: &Elements) {
        let [first, second] = elements.addresses;
        self.read
            .extend([first, second, elements.mask].into_iter().map(line));
    }

    fn of_store(store: &Store) -> Self {
        let mut cells = Self::default();
        match store {
            Store::Scalar { .. } => {}
            Store::Line { from, mask, .. } => {
                cells.read.push(line(*from));
                cells.read.extend(mask.map(line));
            }
            Store::Elements { elements, from } => {
                cells.add_elements(elements);
                cells.read.push(line(*from));
            }
        }
        cells
    }
}

/// Move the vector operations behind the other steps, unless one of these
/// needs a result or changes an operand.
fn defer(packet: &mut Packet) {
    let mut kept = Cells::default();
    for step in packet.steps.iter_mut().rev() {
        let Step::Vectors(kernel) = step else {
            if !kept.add(step) {
                break;
            }
            continue;
        };
        let mut own = Cells::default();
        own.add_kernel(kernel);
        let fixed = own
            .written
            .iter()
            .any(|cells| overlaps(&kept.read, cells) || overlaps(&kept.written, cells))
            || own.read.iter().any(|cells| overlaps(&kept.written, cells));
        if fixed {
            kept.read.append(&mut own.read);
            kept.written.append(&mut own.written);
            continue;
        }
        // Later steps keep their numbers.
        let unused = Step::Value(Value::Constant(0));
        if let Step::Vectors(kernel) = std::mem::replace(step, unused) {
            packet.kernels.push(kernel);
        }
    }
    packet.kernels.reverse();
}

/// The operation that computes a line, by its position among the steps or
/// among the deferred kernels.
#[derive(Clone, Copy)]
enum Producer {
    Step(usize),
    Kernel(usize),
}

/// Find the only operation that writes the line. None if it is not behind the
/// last exit.
fn producer(packet: &Packet, from: usize, behind: usize) -> Option<Producer> {
    let mut found = None;
    for (index, step) in packet.steps.iter().enumerate() {
        let mut cells = Cells::default();
        if !cells.add(step) || !overlaps(&cells.written, &line(from)) {
            continue;
        }
        let whole = match step {
            Step::CopyLine { to, .. } | Step::FetchLine { to, .. } => *to == from,
            _ => false,
        };
        if found.is_some() || !whole || index < behind {
            return None;
        }
        found = Some(Producer::Step(index));
    }
    for (index, kernel) in packet.kernels.iter().enumerate() {
        if kernel.writes().any(|cells| overlap(&cells, &line(from))) {
            if found.is_some() {
                return None;
            }
            found = Some(Producer::Kernel(index));
        }
    }
    found
}

/// Let the producer of the line at `from` write to the register at `to`.
fn place(packet: &mut Packet, to: usize, from: usize, behind: usize) -> Option<()> {
    if REGISTERS.contains(&from) {
        return None;
    }
    let producer = producer(packet, from, behind)?;
    let (steps, kernels) = match producer {
        Producer::Step(index) => (index + 1, 0),
        Producer::Kernel(index) => {
            if !packet.kernels[index].can_store_to(from, to) {
                return None;
            }
            (packet.steps.len(), index + 1)
        }
    };
    for step in &packet.steps[steps..] {
        let mut cells = Cells::default();
        let known = cells.add(step);
        if !known || overlaps(&cells.read, &line(from)) || overlaps(&cells.read, &line(to)) {
            return None;
        }
    }
    for kernel in &packet.kernels[kernels..] {
        if kernel.reads().any(|cells| overlap(&cells, &line(to))) || !kernel.can_rename(from) {
            return None;
        }
    }
    let old = |store: &Store| overlaps(&Cells::of_store(store).read, &line(to));
    if packet.stores.iter().any(old) || packet.lines.iter().any(|&(_, source)| source == to) {
        return None;
    }

    match producer {
        Producer::Step(index) => match &mut packet.steps[index] {
            Step::CopyLine { to: result, .. } | Step::FetchLine { to: result, .. } => *result = to,
            _ => return None,
        },
        Producer::Kernel(index) => packet.kernels[index].rename(from, to),
    }
    for kernel in &mut packet.kernels[kernels..] {
        kernel.rename(from, to);
    }
    let rename = |cell: &mut usize| {
        if *cell == from {
            *cell = to;
        }
    };
    for store in &mut packet.stores {
        match store {
            Store::Scalar { .. } => {}
            Store::Line { from, mask, .. } => {
                rename(from);
                mask.iter_mut().for_each(rename);
            }
            Store::Elements { elements, from } => {
                rename(from);
                rename(&mut elements.mask);
                elements.addresses.iter_mut().for_each(rename);
            }
        }
    }
    for (_, source) in &mut packet.lines {
        rename(source);
    }
    Some(())
}

/// Compute the vector results of a packet in their registers where possible.
/// No step may follow that can leave the packet.
pub(super) fn place_results(packet: &mut Packet) {
    if packet.lines.is_empty() {
        return;
    }
    defer(packet);
    let last_exit = packet.steps.iter().rposition(can_exit);
    let behind = last_exit.map_or(0, |index| index + 1);
    for index in (0..packet.lines.len()).rev() {
        let (to, from) = packet.lines[index];
        if place(packet, to, from, behind).is_some() {
            packet.lines.remove(index);
            packet.placed.push(to);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{HexagonIsa, HexagonRegisters, Options, form};
    use super::*;

    /// Record the only packet of a program.
    fn packet(words: &[u32]) -> Packet {
        let mut fetch = |pc| {
            let mut packet = [None; 4];
            for (to, &word) in packet.iter_mut().zip(words) {
                *to = Some(word);
            }
            (pc == 0x1000).then_some(packet)
        };
        let registers = HexagonRegisters::default();
        let options = Options::default();
        let nodes = form::form(HexagonIsa::V69, 0x1000, &registers, options, &mut fetch);
        let node = nodes.into_iter().next().expect("packet");
        node.packet.expect("native packet")
    }

    #[test]
    fn results_need_a_copy_only_for_readers_of_the_old_register() {
        for (words, copies) in [
            // { v1 = vmem(r0+#0) }
            (&[0x2800_c001][..], 0),
            // { v6 = valign(v1,v0,#2) ; v4.h = vadd(v0.h,v1.h):sat }
            (&[0x1e20_6146, 0x1c41_c064], 0),
            // { v1.w = vadd(v1.w,v2.w) }
            (&[0x1c42_c101], 0),
            // { q0 = vcmp.gt(v7.h,v4.h) ; v10.w = vadd(v10.w,v6.w) }
            (&[0x1f84_4714, 0x1c46_ca0a], 0),
            // { v1.w = vadd(v1.w,v2.w) ; vmem(r0+#0) = v1.new }
            (&[0x1c42_4101, 0x2820_c022], 0),
            // The store writes the old register.
            // { v1.w = vadd(v1.w,v2.w) ; vmem(r0+#0) = v1 }
            (&[0x1c42_4101, 0x2820_c001], 1),
            // { v1 = v2 ; v2 = v1 }
            (&[0x1e03_62e1, 0x1e03_e1e2], 1),
            // { v2.w = vadd(v1.w,v2.w) ; v1 = v2 }
            (&[0x1c42_4102, 0x1e03_e2e1], 1),
            // The second block of the result reads the first one of V2.
            // { v2 = vlalign(v2,v3,#2) }
            (&[0x1e63_e242], 1),
            // A shift by a register works on a copy of both.
            // { v3 = vlalign(v2,v3,r4) }
            (&[0x1b1c_c223], 0),
        ] {
            let packet = packet(words);
            assert_eq!(packet.lines.len(), copies, "{words:#x?}");
        }
    }

    /// The register stays unchanged while a store of the packet can miss its
    /// page.
    #[test]
    fn no_exit_follows_a_result_in_its_register() {
        // { v1 = vmem(r0+#0) ; memw(r1+#0) = r2 }
        let packet = packet(&[0x2800_4001, 0xa181_c200]);
        let last_exit = packet.steps.iter().rposition(can_exit).expect("exit");
        for step in &packet.steps[..last_exit] {
            let mut cells = Cells::default();
            assert!(cells.add(step));
            assert!(!overlaps(&cells.written, &REGISTERS), "{step:?}");
        }
    }
}
