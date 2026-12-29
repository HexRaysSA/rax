//! Rules in a code page. Fields of one kind share a stream because they
//! compress better together.

use super::{Extend, IMMEDIATE, Op, Rule, Shift, Width};
use crate::wire::{Cursor, FormatError, Result, put_signed, put_varint};

/// Set in the operation byte when `y` is the constant.
const IMMEDIATE_Y: u8 = 0x80;
/// Set in the modifier byte when a second modifier byte pair follows.
const MODIFIED_Y: u8 = 0x80;

/// Appends rules to three streams.
#[derive(Debug, Default)]
pub struct RuleWriter {
    pub ops: Vec<u8>,
    pub operands: Vec<u8>,
    pub constants: Vec<u8>,
}

impl RuleWriter {
    pub fn put(&mut self, rule: &Rule) {
        let shape = rule.op.shape();
        let immediate = shape.y && rule.y == IMMEDIATE;
        self.ops
            .push(rule.op as u8 | if immediate { IMMEDIATE_Y } else { 0 });
        if shape.x {
            let modified = rule.extend_y != Extend::None || rule.shift_y != Shift::default();
            let modified = shape.y && !immediate && modified;
            self.ops.push(
                rule.width as u8
                    | (rule.extend_x as u8) << 3
                    | if modified { MODIFIED_Y } else { 0 },
            );
            put_varint(&mut self.operands, u64::from(rule.x));
            if shape.y && !immediate {
                put_varint(&mut self.operands, u64::from(rule.y));
            }
            if modified {
                self.ops.push(rule.extend_y as u8);
                self.ops.push(rule.shift_y.kind << 6 | rule.shift_y.amount);
            }
        } else if rule.op == Op::Condition {
            self.ops.push(rule.width as u8);
        }
        if shape.z {
            put_varint(&mut self.operands, u64::from(rule.z));
        }
        if has_constant(rule.op) || immediate {
            put_signed(&mut self.constants, rule.constant as i64);
        }
    }
}

/// Whether the constant is stored even when `y` is a cell.
fn has_constant(op: Op) -> bool {
    op.shape().constant || matches!(op, Op::Add | Op::Sub)
}

/// Reads the rules that a [`RuleWriter`] has written.
#[derive(Debug)]
pub struct RuleStreams<'a> {
    pub ops: Cursor<'a>,
    pub operands: Cursor<'a>,
    pub constants: Cursor<'a>,
}

impl RuleStreams<'_> {
    fn index(&mut self) -> Result<u16> {
        Ok(self
            .operands
            .below(usize::from(IMMEDIATE), "operand of a rule")? as u16)
    }

    pub fn take(&mut self) -> Result<Rule> {
        let code = self.ops.u8()?;
        let immediate = code & IMMEDIATE_Y != 0;
        let op = Op::from_code(code & !IMMEDIATE_Y)
            .ok_or_else(|| FormatError::Unsupported("rule operation".into()))?;
        let shape = op.shape();
        if immediate && !shape.y {
            return Err(FormatError::Invalid("constant operand of a rule"));
        }
        let mut rule = Rule {
            op,
            ..Rule::default()
        };
        let mut modified = false;
        if shape.x || op == Op::Condition {
            let modifiers = self.ops.u8()?;
            rule.width = *Width::ALL
                .get(usize::from(modifiers & 7))
                .ok_or(FormatError::Invalid("width of a rule"))?;
            rule.extend_x = Extend::ALL[usize::from(modifiers >> 3 & 7)];
            modified = modifiers & MODIFIED_Y != 0;
            if modifiers & 0x40 != 0 || (modified && (!shape.y || immediate)) {
                return Err(FormatError::Invalid("modifiers of a rule"));
            }
        }
        if shape.x {
            rule.x = self.index()?;
        }
        if immediate {
            rule.y = IMMEDIATE;
        } else if shape.y {
            rule.y = self.index()?;
        }
        if modified {
            let extend = usize::from(self.ops.u8()?);
            rule.extend_y = *Extend::ALL
                .get(extend)
                .ok_or(FormatError::Invalid("extension of a rule"))?;
            let shift = self.ops.u8()?;
            rule.shift_y = Shift {
                kind: shift >> 6,
                amount: shift & 63,
            };
        }
        if shape.z {
            rule.z = self.index()?;
        }
        if has_constant(op) || immediate {
            rule.constant = self.constants.signed()? as u64;
        }
        Ok(rule)
    }

    pub fn finish(self) -> Result<()> {
        self.ops.finish()?;
        self.operands.finish()?;
        self.constants.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::OPS;
    use super::*;

    fn read(writer: &RuleWriter) -> RuleStreams<'_> {
        RuleStreams {
            ops: Cursor::new(&writer.ops),
            operands: Cursor::new(&writer.operands),
            constants: Cursor::new(&writer.constants),
        }
    }

    #[test]
    fn rules_of_every_operation_round_trip() {
        let mut rules = Vec::new();
        for code in 0..OPS {
            let op = Op::from_code(code).unwrap();
            let shape = op.shape();
            for (y, constant) in [(7, 9), (IMMEDIATE, u64::MAX - 5), (300, 0)] {
                let immediate = y == IMMEDIATE;
                let cell = shape.y && !immediate;
                rules.push(Rule {
                    op,
                    width: if shape.x { Width::W16 } else { Width::W64 },
                    x: if shape.x { 260 } else { 0 },
                    extend_x: if shape.x { Extend::Sign8 } else { Extend::None },
                    y: if shape.y { y } else { 0 },
                    extend_y: if cell { Extend::Zero32 } else { Extend::None },
                    shift_y: if cell {
                        Shift {
                            kind: 3,
                            amount: 19,
                        }
                    } else {
                        Shift::default()
                    },
                    z: if shape.z { 11 } else { 0 },
                    constant: if has_constant(op) || (shape.y && immediate) {
                        constant
                    } else {
                        0
                    },
                });
            }
        }
        let mut writer = RuleWriter::default();
        rules.iter().for_each(|rule| writer.put(rule));
        let mut streams = read(&writer);
        for rule in &rules {
            assert_eq!(streams.take().as_ref(), Ok(rule));
        }
        streams.finish().unwrap();
    }

    #[test]
    fn unknown_operations_and_modifiers_are_rejected() {
        for ops in [vec![OPS], vec![Op::Add as u8, 6], vec![Op::Add as u8, 0x40]] {
            let writer = RuleWriter {
                ops,
                operands: vec![0; 4],
                constants: vec![0; 4],
            };
            assert!(read(&writer).take().is_err());
        }
        let constant_operand = RuleWriter {
            ops: vec![Op::Memory as u8 | IMMEDIATE_Y],
            ..RuleWriter::default()
        };
        assert!(read(&constant_operand).take().is_err());
    }
}
