//! Forms: a static instruction together with the shape of its effects.
//!
//! Two executions share a form when they run the same bytes at the same
//! address in the same mode and access memory in the same pattern. A form
//! lists the values that every execution produces, and a rule for each.

use crate::page::{Page, PageBuilder, PageKind};
use crate::rule::{Op, Rule, RuleStreams, RuleWriter};
use crate::wire::{Cursor, FormatError, Result, put_signed, put_varint};
use std::collections::HashSet;

/// Longest instruction in bytes.
pub const MAX_INSTRUCTION: usize = 32;
/// Most memory accesses of a form.
pub const MAX_ACCESSES: usize = 8;

/// How an instruction can continue.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Flow {
    /// The recorder did not classify the instruction.
    #[default]
    Unknown = 0,
    Sequential = 1,
    Jump = 2,
    ConditionalJump = 3,
    IndirectJump = 4,
    Call = 5,
    IndirectCall = 6,
    Return = 7,
    /// A system call, hypercall or software interrupt.
    System = 8,
}

impl Flow {
    fn from_code(code: u8) -> Result<Self> {
        Ok(match code {
            0 => Self::Unknown,
            1 => Self::Sequential,
            2 => Self::Jump,
            3 => Self::ConditionalJump,
            4 => Self::IndirectJump,
            5 => Self::Call,
            6 => Self::IndirectCall,
            7 => Self::Return,
            8 => Self::System,
            _ => return Err(FormatError::Invalid("control-flow class")),
        })
    }
}

/// The mode of a site when the source of a recording did not tell it.
pub const UNKNOWN_MODE: u8 = 0xff;

/// A static instruction.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Site {
    pub address: u64,
    /// Execution mode of the architecture, such as Thumb or compatibility mode.
    pub mode: u8,
    pub flow: Flow,
    pub bytes: Vec<u8>,
}

/// One memory access of a form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AccessShape {
    pub write: bool,
    /// At most 64 bytes.
    pub size: u8,
}

impl AccessShape {
    /// Number of 64-bit values that the access carries.
    pub fn lanes(self) -> usize {
        usize::from(self.size).div_ceil(8)
    }

    /// Bytes in the value `lane`.
    pub fn lane_size(self, lane: usize) -> u8 {
        (usize::from(self.size) - 8 * lane).min(8) as u8
    }
}

/// What a value of a form is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// Address of an access.
    Address { access: u8 },
    /// Eight bytes, or the rest, of what an access reads or writes.
    Data { access: u8, lane: u8 },
    /// A register cell after the instruction.
    Cell(u16),
}

/// The effects of a static instruction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Form {
    pub site: Site,
    pub accesses: Vec<AccessShape>,
    /// Register cells that the instruction can change. The order matters: a
    /// rule can use the values before its own.
    pub cells: Vec<u16>,
    /// One rule for every slot.
    pub rules: Vec<Rule>,
}

impl Form {
    /// The values of the form in their order.
    pub fn slots(&self) -> Vec<Slot> {
        slots(&self.accesses, &self.cells)
    }
}

pub fn slots(accesses: &[AccessShape], cells: &[u16]) -> Vec<Slot> {
    let mut slots = Vec::new();
    for (access, shape) in accesses.iter().enumerate() {
        let access = access as u8;
        slots.push(Slot::Address { access });
        for lane in 0..shape.lanes() {
            let lane = lane as u8;
            slots.push(Slot::Data { access, lane });
        }
    }
    slots.extend(cells.iter().copied().map(Slot::Cell));
    slots
}

/// Streams of a code page.
mod stream {
    pub const COUNT: u16 = 1;
    pub const ADDRESSES: u16 = 2;
    pub const SHAPES: u16 = 3;
    pub const BYTES: u16 = 4;
    pub const EFFECTS: u16 = 5;
    pub const RULE_OPS: u16 = 6;
    pub const RULE_OPERANDS: u16 = 7;
    pub const RULE_CONSTANTS: u16 = 8;
}

const WRITE: u8 = 0x80;

/// Builds the page that defines the forms from number `base` on.
pub fn encode(lane: u32, base: u64, forms: &[Form]) -> PageBuilder {
    let mut count = Vec::new();
    put_varint(&mut count, forms.len() as u64);
    let mut addresses = Vec::new();
    let mut shapes = Vec::new();
    let mut bytes = Vec::new();
    let mut effects = Vec::new();
    let mut rules = RuleWriter::default();
    let mut expected = 0u64;
    for form in forms {
        let site = &form.site;
        put_signed(&mut addresses, site.address.wrapping_sub(expected) as i64);
        expected = site.address.wrapping_add(site.bytes.len() as u64);
        shapes.extend([site.bytes.len() as u8, site.mode, site.flow as u8]);
        bytes.extend_from_slice(&site.bytes);
        effects.push(form.accesses.len() as u8);
        for access in &form.accesses {
            effects.push(access.size | if access.write { WRITE } else { 0 });
        }
        put_varint(&mut effects, form.cells.len() as u64);
        for cell in &form.cells {
            put_varint(&mut effects, u64::from(*cell));
        }
        form.rules.iter().for_each(|rule| rules.put(rule));
    }
    let mut page = PageBuilder::new(PageKind::Code, lane, base);
    page.stream(stream::COUNT, count);
    page.stream(stream::ADDRESSES, addresses);
    page.stream(stream::SHAPES, shapes);
    page.stream(stream::BYTES, bytes);
    page.stream(stream::EFFECTS, effects);
    page.stream(stream::RULE_OPS, rules.ops);
    page.stream(stream::RULE_OPERANDS, rules.operands);
    page.stream(stream::RULE_CONSTANTS, rules.constants);
    page
}

/// Reads the forms of a code page for an architecture with `cells` cells.
pub fn decode(page: &Page<'_>, cells: usize) -> Result<Vec<Form>> {
    let count = page.stream(stream::COUNT)?;
    let addresses = page.stream(stream::ADDRESSES)?;
    let shapes = page.stream(stream::SHAPES)?;
    let bytes = page.stream(stream::BYTES)?;
    let effects = page.stream(stream::EFFECTS)?;
    let ops = page.stream(stream::RULE_OPS)?;
    let operands = page.stream(stream::RULE_OPERANDS)?;
    let constants = page.stream(stream::RULE_CONSTANTS)?;

    let mut count = Cursor::new(&count);
    let forms = count.varint()?;
    count.finish()?;
    // Every form has at least one byte of address.
    if forms > addresses.len() as u64 {
        return Err(FormatError::Truncated);
    }
    let mut addresses = Cursor::new(&addresses);
    let mut shapes = Cursor::new(&shapes);
    let mut bytes = Cursor::new(&bytes);
    let mut effects = Cursor::new(&effects);
    let mut rules = RuleStreams {
        ops: Cursor::new(&ops),
        operands: Cursor::new(&operands),
        constants: Cursor::new(&constants),
    };
    let mut expected = 0u64;
    let mut decoded = Vec::with_capacity(forms as usize);
    for _ in 0..forms {
        let address = expected.wrapping_add(addresses.signed()? as u64);
        let length = usize::from(shapes.u8()?);
        if length > MAX_INSTRUCTION {
            return Err(FormatError::Invalid("length of an instruction"));
        }
        let site = Site {
            address,
            mode: shapes.u8()?,
            flow: Flow::from_code(shapes.u8()?)?,
            bytes: bytes.take(length)?.to_vec(),
        };
        expected = address.wrapping_add(length as u64);
        let accesses = (0..effects.below(MAX_ACCESSES + 1, "number of accesses")?)
            .map(|_| {
                let code = effects.u8()?;
                let size = code & !WRITE;
                if !(1..=64).contains(&size) {
                    return Err(FormatError::Invalid("size of a memory access"));
                }
                Ok(AccessShape {
                    write: code & WRITE != 0,
                    size,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let written = (0..effects.count(1)?)
            .map(|_| Ok(effects.below(cells, "register cell")? as u16))
            .collect::<Result<Vec<_>>>()?;
        let mut form = Form {
            site,
            accesses,
            cells: written,
            rules: Vec::new(),
        };
        let distinct: HashSet<u16> = form.cells.iter().copied().collect();
        if distinct.len() != form.cells.len() {
            return Err(FormatError::Invalid("form that changes a cell twice"));
        }
        for (index, slot) in form.slots().iter().enumerate() {
            let rule = rules.take()?;
            check(&rule, cells + index, slot, &form.accesses)?;
            form.rules.push(rule);
        }
        decoded.push(form);
    }
    addresses.finish()?;
    shapes.finish()?;
    bytes.finish()?;
    effects.finish()?;
    rules.finish()?;
    Ok(decoded)
}

fn check(rule: &Rule, operands: usize, slot: &Slot, accesses: &[AccessShape]) -> Result<()> {
    if !rule.reads_below(operands) {
        return Err(FormatError::Invalid("rule that uses a later value"));
    }
    let reads = match slot {
        Slot::Data { access, .. } => !accesses[usize::from(*access)].write,
        _ => false,
    };
    if rule.op == Op::Memory && !reads {
        return Err(FormatError::Invalid("memory rule outside a read"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::page::Compression;

    fn forms() -> Vec<Form> {
        let load = AccessShape {
            write: false,
            size: 8,
        };
        let store = AccessShape {
            write: true,
            size: 20,
        };
        vec![
            Form {
                site: Site {
                    address: 0x40_1000,
                    mode: 1,
                    flow: Flow::Sequential,
                    bytes: vec![0x48, 0x8b, 0x03],
                },
                accesses: vec![load],
                cells: vec![0],
                rules: vec![
                    Rule::copy(3, 0),
                    Rule {
                        op: Op::Memory,
                        ..Rule::default()
                    },
                    Rule::copy(9, 0),
                ],
            },
            Form {
                site: Site {
                    address: 0xffff_ffff_8000_0000,
                    mode: 0,
                    flow: Flow::Return,
                    bytes: vec![0xc3],
                },
                accesses: vec![store],
                cells: vec![],
                rules: vec![Rule::default(); 4],
            },
        ]
    }

    #[test]
    fn code_pages_round_trip() {
        let bytes = encode(2, 40, &forms()).seal(Compression::Balanced).unwrap();
        let page = Page::parse(&bytes).unwrap();
        assert_eq!((page.header.lane, page.header.base), (2, 40));
        assert_eq!(decode(&page, 8).unwrap(), forms());
    }

    #[test]
    fn a_rule_cannot_use_a_value_that_comes_later() {
        let mut forms = forms();
        forms[0].rules[0] = Rule::copy(8, 0);
        let bytes = encode(0, 0, &forms).seal(Compression::None).unwrap();
        assert!(decode(&Page::parse(&bytes).unwrap(), 8).is_err());
    }

    #[test]
    fn a_memory_rule_needs_a_read() {
        let mut forms = forms();
        forms[1].rules[1].op = Op::Memory;
        let bytes = encode(0, 0, &forms).seal(Compression::None).unwrap();
        assert!(decode(&Page::parse(&bytes).unwrap(), 8).is_err());
    }

    #[test]
    fn slots_cover_wide_accesses() {
        let slots = forms()[1].slots();
        let lane = |lane| Slot::Data { access: 0, lane };
        let expected = [Slot::Address { access: 0 }, lane(0), lane(1), lane(2)];
        assert_eq!(slots, expected);
        assert_eq!(forms()[1].accesses[0].lane_size(2), 4);
    }
}
