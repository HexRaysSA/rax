//! One bounds check for several accesses.
//!
//! Compiled code reaches the fields of an object through one pointer. The
//! loads and stores of a block at constant distances from one register value
//! share a check of all bytes from the first field to the last one, and use
//! the host address that it finds. When the check fails, every access is
//! checked on its own, so faults and stores to code stay exact.

use super::*;
use crate::abi::ebpf::LOCATION_SLOTS;

/// Longest object that is checked at once. The distance of a field from its
/// start then fits the memory operands of both hosts.
const MAX_OBJECT_BYTES: i64 = 4096;

/// A register value as an unknown value plus a distance.
#[derive(Clone, Copy)]
struct Symbol {
    origin: u32,
    distance: i64,
}

/// A load or store that needs a check.
struct Field {
    /// Index of the operation.
    operation: usize,
    /// Distances of the first byte and of the end from the origin.
    start: i64,
    end: i64,
}

/// Accesses that share a check.
struct Object {
    origin: u32,
    fields: Vec<Field>,
    start: i64,
    end: i64,
    /// Whether any access is a store.
    store: bool,
}

impl Object {
    /// The object extended by `field`, unless it gets too long.
    fn extended(&self, field: &Field) -> Option<(i64, i64)> {
        let start = self.start.min(field.start);
        let end = self.end.max(field.end);
        (end - start <= MAX_OBJECT_BYTES).then_some((start, end))
    }

    fn first(&self) -> usize {
        self.fields[0].operation
    }

    fn last(&self) -> usize {
        self.fields[self.fields.len() - 1].operation
    }
}

/// The values of the guest registers at one point of a block.
pub(super) struct Symbols {
    registers: [Symbol; 11],
    origins: u32,
}

impl Symbols {
    /// Unknown values, as at the start of a block.
    pub fn new() -> Self {
        let unknown = Symbol {
            origin: 0,
            distance: 0,
        };
        let mut symbols = Self {
            registers: [unknown; 11],
            origins: 0,
        };
        symbols.forget_all();
        symbols
    }

    /// Number of the unknown value that `register` has a constant distance to.
    pub fn origin(&self, register: u8) -> u32 {
        self.registers[usize::from(register)].origin
    }

    fn forget(&mut self, register: u8) {
        self.registers[usize::from(register)] = Symbol {
            origin: self.origins,
            distance: 0,
        };
        self.origins += 1;
    }

    fn forget_all(&mut self) {
        (0..11).for_each(|register| self.forget(register));
    }

    /// Give `register` the value of `source` plus `value`.
    fn derive(&mut self, register: u8, source: u8, value: i64) {
        let source = self.registers[usize::from(source)];
        // Distances stay far from the ends of the type.
        let distance = source.distance.checked_add(value);
        match distance.filter(|distance| i32::try_from(*distance).is_ok()) {
            Some(distance) => {
                self.registers[usize::from(register)] = Symbol { distance, ..source };
            }
            None => self.forget(register),
        }
    }

    /// Follow the writes of `operation`.
    pub fn update(&mut self, operation: &Operation) {
        match *operation {
            Operation::Move {
                dst: Place::Register(dst),
                src: Value::Register(src),
                width: Width::W64,
            } => self.derive(dst, src, 0),
            Operation::Binary {
                op: Binary::Add,
                dst: Place::Register(dst),
                a: Value::Register(a),
                b: Value::Constant(value),
                width: Width::W64,
            } => self.derive(dst, a, value as i64),
            Operation::Binary {
                op: Binary::Subtract,
                dst: Place::Register(dst),
                a: Value::Register(a),
                b: Value::Constant(value),
                width: Width::W64,
            } => self.derive(dst, a, (value as i64).wrapping_neg()),
            Operation::Helper { .. } => self.forget_all(),
            _ => {
                for place in operation.destinations().into_iter().flatten() {
                    if let Place::Register(register) = place {
                        self.forget(register);
                    }
                }
            }
        }
    }
}

/// The address and size of a load or store, and whether it is a store.
fn plain_access(operation: &mut Operation) -> Option<(&mut Address, u32, bool)> {
    match operation {
        Operation::Load {
            address, access, ..
        } => Some((address, access.bytes, false)),
        Operation::Store {
            address, access, ..
        } => Some((address, access.bytes, true)),
        _ => None,
    }
}

/// Find the accesses outside of the frame window that can share a check, in
/// the order of their first accesses.
fn find_objects(operations: &mut [Operation], window: Option<EbpfFrameWindow>) -> Vec<Object> {
    let mut symbols = Symbols::new();
    let mut objects: Vec<Object> = Vec::new();
    for (index, operation) in operations.iter_mut().enumerate() {
        if let Some((address, bytes, store)) = plain_access(operation)
            && let Value::Register(base) = address.base
            && address.window_offset(window, bytes).is_none()
        {
            let symbol = symbols.registers[usize::from(base)];
            let start = symbol.distance + address.offset;
            let field = Field {
                operation: index,
                start,
                end: start + i64::from(bytes),
            };
            // Only the latest object of an origin can still grow.
            let open = objects
                .iter_mut()
                .rev()
                .find(|object| object.origin == symbol.origin);
            let extended = open.and_then(|object| Some((object.extended(&field)?, object)));
            if let Some(((start, end), object)) = extended {
                (object.start, object.end) = (start, end);
                object.store |= store;
                object.fields.push(field);
            } else {
                objects.push(Object {
                    origin: symbol.origin,
                    start: field.start,
                    end: field.end,
                    store,
                    fields: vec![field],
                });
            }
        }
        symbols.update(operation);
    }
    objects
}

impl Plan {
    /// Let accesses share a check where at least `least` of them in a block
    /// go to one object.
    pub fn share_checks(&mut self, window: Option<EbpfFrameWindow>, least: usize) {
        let blocks = self
            .functions
            .iter_mut()
            .flat_map(|function| &mut function.blocks);
        for block in blocks {
            let checked = share_checks(&mut block.operations, window, least);
            for (start, _) in &mut block.starts {
                // The check belongs to the instruction of its first access.
                *start += checked.partition_point(|&first| first < *start);
            }
        }
    }
}

/// Returns the former positions of the accesses that got a check in front of
/// them, in ascending order.
fn share_checks(
    operations: &mut Vec<Operation>,
    window: Option<EbpfFrameWindow>,
    least: usize,
) -> Vec<usize> {
    let mut objects = find_objects(operations, window);
    objects.retain(|object| object.fields.len() >= least);

    // Operation after which each slot is free again.
    let mut busy: [Option<usize>; LOCATION_SLOTS] = [None; LOCATION_SLOTS];
    let mut checks = Vec::new();
    for object in objects {
        let first = object.first();
        let is_free = |last: &Option<usize>| last.is_none_or(|last| last < first);
        let Some(slot) = busy.iter().position(is_free) else {
            continue;
        };
        busy[slot] = Some(object.last());
        let slot = slot as u8;
        let mut address = None;
        for field in &object.fields {
            if let Some((field_address, ..)) = plain_access(&mut operations[field.operation]) {
                field_address.located = Some(Located {
                    slot,
                    offset: (field.start - object.start) as i32,
                });
                let start = field_address.offset - (field.start - object.start);
                address.get_or_insert(Address::new(field_address.base, start));
            }
        }
        if let Some(address) = address {
            let check = Operation::Locate {
                slot,
                address,
                bytes: (object.end - object.start) as u32,
                store: object.store,
            };
            checks.push((first, check));
        }
    }
    let checked: Vec<usize> = checks.iter().map(|&(first, _)| first).collect();
    if checked.is_empty() {
        return checked;
    }

    let mut checks = checks.into_iter().peekable();
    let unshared = std::mem::take(operations);
    for (index, operation) in unshared.into_iter().enumerate() {
        if let Some((_, check)) = checks.next_if(|(first, _)| *first == index) {
            operations.push(check);
        }
        operations.push(operation);
    }
    checked
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITE: u32 = 0;

    fn access(bytes: u32) -> Access {
        Access {
            bytes,
            swap: false,
            signed: false,
        }
    }

    fn address(base: u8, offset: i64) -> Address {
        Address::new(Value::Register(base), offset)
    }

    fn load(dst: u8, base: u8, offset: i64, bytes: u32) -> Operation {
        Operation::Load {
            dst: Place::Register(dst),
            address: address(base, offset),
            access: access(bytes),
            site: SITE,
        }
    }

    fn store(base: u8, offset: i64, bytes: u32) -> Operation {
        Operation::Store {
            src: Value::Constant(0),
            address: address(base, offset),
            access: access(bytes),
            site: SITE,
        }
    }

    fn add(dst: u8, a: u8, value: i64) -> Operation {
        Operation::Binary {
            op: Binary::Add,
            dst: Place::Register(dst),
            a: Value::Register(a),
            b: Value::Constant(value as u64),
            width: Width::W64,
        }
    }

    /// The checks, as index, slot, base, offset, length and direction, and
    /// the slot and offset of each access.
    type Shared = (
        Vec<(usize, u8, Value, i64, u32, bool)>,
        Vec<Option<(u8, i32)>>,
    );

    fn share(operations: &[Operation], window: Option<EbpfFrameWindow>) -> Shared {
        let mut operations = operations.to_vec();
        share_checks(&mut operations, window, 2);
        let mut checks = Vec::new();
        let mut accesses = Vec::new();
        for (index, operation) in operations.iter_mut().enumerate() {
            if let Operation::Locate {
                slot,
                address,
                bytes,
                store,
            } = *operation
            {
                checks.push((index, slot, address.base, address.offset, bytes, store));
            } else if let Some((address, ..)) = plain_access(operation) {
                let located = address.located;
                accesses.push(located.map(|located| (located.slot, located.offset)));
            }
        }
        (checks, accesses)
    }

    #[test]
    fn fields_of_one_object_share_a_check() {
        let operations = [load(2, 1, 16, 8), load(3, 1, -4, 2), store(1, 8, 4)];
        let (checks, accesses) = share(&operations, None);
        let base = Value::Register(1);
        assert_eq!(checks, [(0, 0, base, -4, 28, true)]);
        assert_eq!(accesses, [Some((0, 20)), Some((0, 0)), Some((0, 12))]);
    }

    #[test]
    fn copies_and_sums_stay_with_their_object() {
        // r2 = r1 + 8 before and r1 += 100 between the accesses.
        let operations = [
            add(2, 1, 8),
            load(3, 2, 0, 8),
            add(1, 1, 100),
            load(2, 1, -100, 8),
            load(4, 1, -80, 1),
            // r2 is another object now.
            load(4, 2, 0, 8),
        ];
        let (checks, accesses) = share(&operations, None);
        assert_eq!(checks, [(1, 0, Value::Register(2), -8, 21, false)]);
        assert_eq!(accesses, [Some((0, 8)), Some((0, 0)), Some((0, 20)), None]);
    }

    #[test]
    fn unknown_values_and_helpers_end_an_object() {
        let changed = Operation::Binary {
            op: Binary::Add,
            dst: Place::Register(1),
            a: Value::Register(1),
            b: Value::Register(2),
            width: Width::W64,
        };
        let truncated = Operation::Move {
            dst: Place::Register(1),
            src: Value::Register(1),
            width: Width::W32,
        };
        for between in [
            changed,
            truncated,
            Operation::Helper { site: SITE },
            add(1, 1, 1 << 40),
        ] {
            let (checks, _) = share(&[load(3, 1, 0, 8), between, load(3, 1, 8, 8)], None);
            assert_eq!(checks, [], "{between:?}");
        }
        // A load can replace its own base.
        let (checks, _) = share(&[load(1, 1, 0, 8), load(1, 1, 8, 8)], None);
        assert_eq!(checks, []);
    }

    #[test]
    fn long_objects_are_split() {
        let operations = [
            load(3, 1, 0, 8),
            load(3, 1, 4088, 8),
            load(3, 1, 4089, 8),
            load(3, 1, 4100, 8),
        ];
        let (checks, accesses) = share(&operations, None);
        let base = Value::Register(1);
        let expected = [(0, 0, base, 0, 4096, false), (3, 0, base, 4089, 19, false)];
        assert_eq!(checks, expected);
        assert_eq!(
            accesses,
            [Some((0, 0)), Some((0, 4088)), Some((0, 0)), Some((0, 11))]
        );
    }

    #[test]
    fn the_frame_needs_no_check() {
        let window = EbpfFrameWindow {
            bytes: 64,
            host_step: 64,
        };
        let operations = [
            store(10, -8, 8),
            store(10, -16, 8),
            store(10, -72, 8),
            store(10, 0, 8),
        ];
        let (checks, accesses) = share(&operations, Some(window));
        assert_eq!(checks, [(2, 0, Value::Register(10), -72, 80, true)]);
        assert_eq!(accesses, [None, None, Some((0, 0)), Some((0, 72))]);
        let (checks, _) = share(&operations, None);
        assert_eq!(checks, [(0, 0, Value::Register(10), -72, 80, true)]);
    }

    #[test]
    fn slots_are_used_again() {
        // Objects through r1 to r5 overlap; there is no slot for the last.
        let mut operations = Vec::new();
        for offset in [0, 8] {
            operations.extend((1..=5).map(|base| load(0, base, offset, 8)));
        }
        operations.extend([load(0, 6, 0, 8), load(0, 6, 8, 8)]);
        let (checks, accesses) = share(&operations, None);
        let slots: Vec<u8> = checks.iter().map(|check| check.1).collect();
        assert_eq!(slots, [0, 1, 2, 3, 0]);
        let unshared = accesses.iter().filter(|access| access.is_none()).count();
        assert_eq!(unshared, 2);
    }
}
