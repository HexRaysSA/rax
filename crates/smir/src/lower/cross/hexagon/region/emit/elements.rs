//! Loops over the elements of a gather or a scatter. One turn handles the two
//! words or four halfwords of a 64-bit chunk. Every element has its own entry
//! in the translation table, and no memory changes before all of them have
//! one.
use super::super::values::Elements;
use super::super::{ELEMENTS, PageAccess, Purpose, SERVED, SERVED_LINE, VECTOR_CELLS};
use super::*;

impl Elements {
    fn probe(&self, access: PageAccess) -> Probe {
        Probe {
            access,
            bytes: self.bytes,
            aligned: self.add,
            purpose: Purpose::Element,
            slot: 0,
        }
    }
}

const CHUNK: u64 = VECTOR_CELLS as u64 - 1;
/// Bit of the host address of an element that a scatter changes in part. It
/// is clear in all addresses of a user process.
const PARTIAL: u8 = 63;

/// Elements in a chunk.
fn count(bytes: u32) -> u32 {
    8 / bytes
}

impl<M: Machine> Emission<'_, M> {
    /// Take registers that no value uses until the end of this step.
    fn scratch<const N: usize>(&mut self) -> Option<[Phys; N]> {
        let mut registers = [0; N];
        for register in &mut registers {
            *register = self.take(false)?;
            self.locked |= 1 << *register;
        }
        Some(registers)
    }

    /// Emit `body` for every chunk, with its number in `index`.
    fn chunks(&mut self, index: Phys, body: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        let top = self.machine.label();
        self.machine.constant(index, 0);
        self.machine.bind(top);
        body(self)?;
        let one = Operand::Constant(1);
        self.machine.binary(Add, W64, index, index, one);
        let end = Operand::Constant(VECTOR_CELLS as u64);
        let more = Test::Compare(Condition::Ne, W64, index, end);
        self.machine.jump_if(more, true, top);
        Some(())
    }

    /// Jump if no byte of the element is enabled.
    fn skip_disabled(
        &mut self,
        elements: &Elements,
        element: u32,
        [index, enabled]: [Phys; 2],
        skip: Label,
    ) {
        let bits = 8 * elements.bytes;
        let lsb = (element * bits) as u8;
        self.machine.row(enabled, elements.mask, CHUNK, index);
        self.machine.field(enabled, enabled, lsb, bits as u8, false);
        self.machine.jump_if(Test::NotZero(enabled), false, skip);
    }

    /// Host address of an enabled element. The guest address stays in its
    /// register for the exit.
    fn locate_element(
        &mut self,
        elements: &Elements,
        element: u32,
        access: PageAccess,
        [index, address, host]: [Phys; 3],
    ) {
        let line = elements.addresses[element as usize / 2];
        let lsb = 32 * (element % 2) as u8;
        self.machine.row(address, line, CHUNK, index);
        self.machine.field(address, address, lsb, 32, false);
        let distance = self.page(host, address, elements.probe(access), None);
        self.machine.host_address(host, address, distance);
    }

    /// Leave the packet if the vCPU does not know its elements yet. The
    /// address of this exit has no meaning.
    fn expect_elements(&mut self, elements: &Elements, access: PageAccess, scratch: Phys) {
        self.machine.load_cell(scratch, SERVED);
        let miss = self.machine.label();
        let expected = Operand::Constant(EXPECTED);
        let expected = Test::Compare(Condition::Eq, W64, scratch, expected);
        self.machine.jump_if(expected, true, miss);
        self.miss(miss, scratch, Need::Page(elements.probe(access)));
    }

    /// Jump if the vCPU transfers the elements.
    fn skip_served(&mut self, elements: &Elements, scratch: Phys) -> Option<Label> {
        elements.served.then(|| {
            let served = self.machine.label();
            self.machine.load_cell(scratch, SERVED);
            self.machine.jump_if(Test::NotZero(scratch), true, served);
            served
        })
    }

    pub(super) fn gather(&mut self, elements: &Elements, to: usize) -> Option<()> {
        let [index, value, address, host] = self.scratch()?;
        let served = self.skip_served(elements, index);
        self.machine.begin_elements(false);
        self.chunks(index, |this| {
            this.machine.constant(value, 0);
            for element in 0..count(elements.bytes) {
                let skip = this.machine.label();
                this.skip_disabled(elements, element, [index, address], skip);
                let registers = [index, address, host];
                this.locate_element(elements, element, PageAccess::Read, registers);
                this.machine.fetch_element(host, host, elements.bytes);
                let shift = Operand::Constant(u64::from(8 * elements.bytes * element));
                this.machine.binary(Shl, W64, host, host, shift);
                this.machine
                    .binary(Or, W64, value, value, Operand::Register(host));
                this.machine.bind(skip);
            }
            // The enables of an element can differ between its bytes.
            this.machine.row(address, elements.mask, CHUNK, index);
            this.machine
                .binary(And, W64, value, value, Operand::Register(address));
            this.machine.store_row(to, CHUNK, index, value);
            Some(())
        })?;
        self.machine.end_elements(false);
        if let Some(served) = served {
            let done = self.machine.label();
            self.machine.jump(done);
            self.machine.bind(served);
            self.expect_elements(elements, PageAccess::Read, index);
            self.machine.copy_line(to, SERVED_LINE);
            self.machine.bind(done);
        }
        Some(())
    }

    /// Find the host addresses of all enabled elements of a scatter.
    pub(super) fn locate(&mut self, elements: &Elements) -> Option<()> {
        let [index, address, host, enabled] = self.scratch()?;
        let served = self.skip_served(elements, index);
        let all = Operand::Constant(u64::from(u32::MAX) >> (32 - 8 * elements.bytes));
        self.chunks(index, |this| {
            for element in 0..count(elements.bytes) {
                let skip = this.machine.label();
                this.machine.constant(host, 0);
                this.skip_disabled(elements, element, [index, enabled], skip);
                let registers = [index, address, host];
                this.locate_element(elements, element, PageAccess::Write, registers);
                if !elements.add {
                    let whole = Test::Compare(Condition::Eq, W32, enabled, all);
                    this.machine.jump_if(whole, true, skip);
                    this.machine.constant(enabled, 1 << PARTIAL);
                    this.machine
                        .binary(Or, W64, host, host, Operand::Register(enabled));
                }
                this.machine.bind(skip);
                let line = ELEMENTS + element as usize * VECTOR_CELLS;
                this.machine.store_row(line, CHUNK, index, host);
            }
            Some(())
        })?;
        if let Some(served) = served {
            let done = self.machine.label();
            self.machine.jump(done);
            self.machine.bind(served);
            self.expect_elements(elements, PageAccess::Write, index);
            self.machine.bind(done);
        }
        Some(())
    }

    /// Store the elements of a line at the addresses that `locate` left. A
    /// later element replaces or adds to an earlier one at the same address.
    pub(super) fn scatter(&mut self, elements: &Elements, from: usize) -> Option<()> {
        let [index, host, value, enabled] = self.scratch()?;
        let bytes = elements.bytes;
        let mut partial = Vec::new();
        let served = self.skip_served(elements, index);
        self.machine.begin_elements(true);
        self.chunks(index, |this| {
            for element in 0..count(bytes) {
                let skip = this.machine.label();
                let line = ELEMENTS + element as usize * VECTOR_CELLS;
                this.machine.row(host, line, CHUNK, index);
                this.machine.jump_if(Test::NotZero(host), false, skip);
                let bits = 8 * bytes;
                this.machine.row(value, from, CHUNK, index);
                this.machine
                    .field(value, value, (element * bits) as u8, bits as u8, false);
                if elements.add {
                    this.machine.add_element(host, value, bytes);
                } else {
                    let label = this.machine.label();
                    this.machine.jump_if(Test::Bit(host, PARTIAL), true, label);
                    this.machine.store_element(host, value, bytes);
                    partial.push((label, element, skip));
                }
                this.machine.bind(skip);
            }
            Some(())
        })?;
        if !partial.is_empty() {
            let done = self.machine.label();
            self.machine.jump(done);
            for (label, element, next) in partial {
                self.machine.bind(label);
                self.store_enabled(elements, element, [index, host, value, enabled]);
                self.machine.jump(next);
            }
            self.machine.bind(done);
        }
        self.machine.end_elements(true);
        if let Some(served) = served {
            // Another result of the packet can replace the source behind this.
            let done = self.machine.label();
            self.machine.jump(done);
            self.machine.bind(served);
            self.machine.copy_line(SERVED_LINE, from);
            self.machine.bind(done);
        }
        Some(())
    }

    /// Store the enabled bytes of an element.
    fn store_enabled(
        &mut self,
        elements: &Elements,
        element: u32,
        [index, host, value, enabled]: [Phys; 4],
    ) {
        self.machine.field(host, host, 0, PARTIAL, false);
        self.machine.row(enabled, elements.mask, CHUNK, index);
        for byte in 0..elements.bytes {
            if byte != 0 {
                let one = Operand::Constant(1);
                self.machine.binary(Add, W64, host, host, one);
                let bits = Operand::Constant(8);
                self.machine.binary(Shr, W64, value, value, bits);
            }
            let next = self.machine.label();
            let bit = 8 * (element * elements.bytes + byte);
            self.machine
                .jump_if(Test::Bit(enabled, bit as u8), false, next);
            self.machine.store_element(host, value, 1);
            self.machine.bind(next);
        }
    }
}
