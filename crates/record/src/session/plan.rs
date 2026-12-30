//! What a recording is supposed to contain.

use rax_core::stops::StopRanges;
use std::str::FromStr;
use std::sync::Arc;

/// An address of the guest, or an offset from the start of a module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Address(u64),
    Offset(u64),
}

impl Place {
    /// The address, unless this is an offset and the module is not loaded.
    fn resolve(self, base: Option<u64>) -> Option<u64> {
        match self {
            Self::Address(address) => Some(address),
            Self::Offset(offset) => Some(base?.wrapping_add(offset)),
        }
    }
}

/// Instructions whose first byte is at `start` or after it, and before `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: Place,
    pub end: Place,
}

/// Reads a decimal number, or a hexadecimal one with the prefix `0x`.
pub fn parse_number(text: &str) -> Result<u64, String> {
    let hexadecimal = text.strip_prefix("0x").or(text.strip_prefix("0X"));
    let number = match hexadecimal {
        // `from_str_radix` accepts a sign.
        Some(digits) if !digits.starts_with('+') => u64::from_str_radix(digits, 16),
        _ => text.parse(),
    };
    number.map_err(|_| format!("`{text}` is not a number, such as 4096 or 0x1000"))
}

/// Reads a number of bytes. The suffixes `K`, `M`, `G` and `T` stand for powers
/// of 1024.
pub fn parse_size(text: &str) -> Result<u64, String> {
    let units = [('K', 10), ('M', 20), ('G', 30), ('T', 40)];
    let found = units.into_iter().find_map(|(unit, shift)| {
        Some((text.strip_suffix([unit, unit.to_ascii_lowercase()])?, shift))
    });
    let (digits, shift) = found.unwrap_or((text, 0));
    let number = parse_number(digits)
        .map_err(|_| format!("`{text}` is not a size, such as 65536, 64K or 2G"))?;
    number
        .checked_mul(1 << shift)
        .ok_or_else(|| format!("the size {text} is too large"))
}

/// Reads `START:END`. A plus sign in front of both makes them offsets.
impl FromStr for Range {
    type Err = String;

    fn from_str(text: &str) -> Result<Self, String> {
        let (start, end) = text
            .split_once(':')
            .ok_or("a range has the form START:END, or +START:+END for offsets")?;
        let (relative, start, end) = match (start.strip_prefix('+'), end.strip_prefix('+')) {
            (Some(start), Some(end)) => (true, start, end),
            (None, None) => (false, start, end),
            _ => return Err("a range needs two addresses or two offsets".into()),
        };
        let (start, end) = (parse_number(start)?, parse_number(end)?);
        if start >= end {
            return Err(format!("the range {text} is empty"));
        }
        let place = |value| match relative {
            true => Place::Offset(value),
            false => Place::Address(value),
        };
        Ok(Self {
            start: place(start),
            end: place(end),
        })
    }
}

/// The conditions that begin and end recording windows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    /// Instructions that retire before the first window can begin.
    pub start_after: u64,
    /// A window begins with the instruction at this address.
    pub start: Option<Place>,
    /// A window ends before the instruction at this address. The instruction
    /// that began the window does not end it.
    pub end: Option<Place>,
    /// A window ends when this many recorded instructions have retired.
    pub limit: Option<u64>,
    /// Whether another window can begin after the first one.
    pub repeat: bool,
    pub max_windows: Option<u64>,
    /// Record only instructions in one of these ranges, if there are any.
    pub ranges: Vec<Range>,
}

impl Plan {
    /// Whether the plan depends on where a module is.
    pub fn is_relative(&self) -> bool {
        let ranges = self
            .ranges
            .iter()
            .flat_map(|range| [range.start, range.end]);
        let mut places = self.start.into_iter().chain(self.end).chain(ranges);
        places.any(|place| matches!(place, Place::Offset(_)))
    }

    /// The plan in an address space where the module is at `base`.
    pub fn points(&self, base: Option<u64>) -> Points {
        let point = |place: Option<Place>| match place.map(|place| place.resolve(base)) {
            None => Point::Always,
            Some(None) => Point::Never,
            Some(Some(address)) => Point::At(address),
        };
        let ranges = self.ranges.iter().filter_map(|range| {
            let (start, end) = (range.start.resolve(base)?, range.end.resolve(base)?);
            Some((start, end.wrapping_sub(1)))
        });
        let ranges = (!self.ranges.is_empty()).then(|| StopRanges::new(ranges));
        let (start, end) = (point(self.start), point(self.end));
        let address = |point| match point {
            Point::At(address) => Some((address, address)),
            Point::Always | Point::Never => None,
        };
        let relevant = ranges.as_ref().map(|ranges| {
            let limits = address(start).into_iter().chain(address(end));
            StopRanges::new(ranges.as_slice().iter().copied().chain(limits)).into()
        });
        Points {
            start,
            end,
            ranges,
            starts: StopRanges::new(address(start)).into(),
            relevant,
        }
    }
}

/// A condition on the address of an instruction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Point {
    /// There is no condition.
    #[default]
    Always,
    At(u64),
    /// The module that the condition refers to is not loaded.
    Never,
}

/// A [`Plan`] with addresses instead of offsets.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Points {
    pub(super) start: Point,
    pub(super) end: Point,
    ranges: Option<StopRanges>,
    /// The address that begins a window, if there is one.
    pub(super) starts: Arc<StopRanges>,
    /// All addresses that are recorded or that begin or end a window, unless
    /// every address is.
    pub(super) relevant: Option<Arc<StopRanges>>,
}

impl Points {
    /// Whether the ranges include the instruction at `address`.
    pub(super) fn covers(&self, address: u64) -> bool {
        self.ranges
            .as_ref()
            .is_none_or(|ranges| ranges.contains(address))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_ranges_are_read_strictly() {
        assert_eq!(parse_number("4096"), Ok(4096));
        assert_eq!(parse_number("0x1F"), Ok(0x1f));
        for text in ["", "0x", "-1", "0x+1", "1f", "0x10000000000000000"] {
            assert!(parse_number(text).is_err(), "{text}");
        }
        let range = |text: &str| text.parse::<Range>();
        assert_eq!(
            range("0x10:32"),
            Ok(Range {
                start: Place::Address(16),
                end: Place::Address(32)
            })
        );
        assert_eq!(range("+0:+4").unwrap().end, Place::Offset(4));
        for text in ["5", "+1:4", "1:+4", "4:4", "5:4", "1:2:3"] {
            assert!(range(text).is_err(), "{text}");
        }
    }

    #[test]
    fn offsets_need_a_module() {
        let plan = Plan {
            start: Some(Place::Offset(0x10)),
            end: Some(Place::Address(0x5000)),
            ranges: vec!["+0:+0x100".parse().unwrap(), "0x100:0x200".parse().unwrap()],
            ..Plan::default()
        };
        assert!(plan.is_relative());
        let points = plan.points(None);
        assert_eq!(
            (points.start, points.end),
            (Point::Never, Point::At(0x5000))
        );
        assert!(points.covers(0x1ff) && !points.covers(0) && !points.covers(0x200));
        let points = plan.points(Some(0x4000));
        assert_eq!(points.start, Point::At(0x4010));
        assert!(points.covers(0x4000) && points.covers(0x40ff) && !points.covers(0x4100));
        assert!(Plan::default().points(None).covers(u64::MAX));
    }
}
