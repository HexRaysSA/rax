//! Loads behind a store of the same packet.
//!
//! A scalar store in slot 1 takes effect before a scalar load in slot 0 (V68
//! Programmer's Reference Manual, §5.5). Native code stores behind the last
//! exit of the packet, so that a fault of the load leaves the memory as it was.
//! The load therefore gets the bytes that both accesses have in common from the
//! value of the store. No other pair needs this, because a slot 1 store cannot
//! accompany a memory operation, a new-value store or a vector load.
//!
//! Both accesses have their natural alignment, so one of them contains the
//! other one if they have a byte in common.
use super::values::{Id, Issued, Recorder, Step, Value, low_mask};
use super::*;
use OpWidth::W64;

/// How the bytes of a load and of a store in front of it lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Overlap {
    Never,
    /// The load begins this many bytes behind the store.
    Always(i32),
    /// It depends on addresses or predicates.
    Unknown,
}

impl Recorder {
    /// Register part and constant part of an address.
    fn split(&self, address: Id) -> (Option<Id>, u32) {
        let (mut id, mut offset) = (address, 0u32);
        loop {
            id = self.low(id);
            if let Some(value) = self.as_constant(id) {
                return (None, offset.wrapping_add(value as u32));
            }
            let part = match self.as_value(id) {
                Some(Value::Binary(Add, _, a, b)) => self.as_constant(b).map(|value| (a, value)),
                _ => None,
            };
            let Some((rest, value)) = part else {
                return (Some(id), offset);
            };
            id = rest;
            offset = offset.wrapping_add(value as u32);
        }
    }

    fn overlap(&self, load: &Issued, store: &Issued) -> Overlap {
        let ((base, end), (other, start)) = (self.split(load.address), self.split(store.address));
        if base != other {
            return Overlap::Unknown;
        }
        let distance = end.wrapping_sub(start) as i32;
        // Two pages can be the same memory, so that only the place of the bytes
        // in their pages rules out an overlap.
        let page = PAGE as i32;
        let place = distance.rem_euclid(page);
        let nearest = if place > page / 2 {
            place - page
        } else {
            place
        };
        let (bytes, size) = (load.bytes as i32, store.bytes as i32);
        let contains = if bytes <= size {
            nearest >= 0 && nearest + bytes <= size
        } else {
            nearest <= 0 && size - nearest <= bytes
        };
        if !contains {
            Overlap::Never
        } else if nearest == distance && load.enabled.is_none() && store.enabled.is_none() {
            Overlap::Always(distance)
        } else {
            Overlap::Unknown
        }
    }

    /// The bytes that a load gets if it finds `data` in memory and `stored` is
    /// the value of the store in front of it, with its bytes in the order of
    /// memory.
    pub(super) fn forward(&mut self, load: &Issued, store: &Issued, stored: Id, data: Id) -> Id {
        let (bits, size) = (8 * load.bytes, 8 * store.bytes);
        match self.overlap(load, store) {
            Overlap::Never => data,
            Overlap::Always(distance) if load.bytes <= store.bytes => {
                self.field(stored, 8 * distance.unsigned_abs(), bits, false)
            }
            Overlap::Always(distance) => {
                let first = 8 * distance.unsigned_abs();
                let kept = self.constant(low_mask(bits) & !(low_mask(size) << first));
                let kept = self.value(Value::Binary(And, W64, data, kept));
                let (stored, first) = (
                    self.field(stored, 0, size, false),
                    self.constant(first.into()),
                );
                let stored = self.value(Value::Binary(Shl, W64, stored, first));
                self.value(Value::Binary(Or, W64, kept, stored))
            }
            Overlap::Unknown => self.step(
                Step::Forward {
                    data,
                    load: load.host,
                    store: store.host,
                    stored,
                    bytes: load.bytes,
                    size: store.bytes,
                    optional: load.enabled.is_some() && store.enabled.is_some(),
                },
                bits as u8,
            ),
        }
    }
}
