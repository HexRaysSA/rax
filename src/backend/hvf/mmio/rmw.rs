//! Read-modify-write MMIO plans and architectural completion after the device
//! transaction. No device callback or SDK register mutation occurs in planning.
use serde::{Deserialize, Serialize};

use super::PhysicalMemory;
use super::{
    Action, Completion, Context, ExitRecord, Flow, Instruction, Operand, OperandKind, Plan,
    RegisterPart,
};
use crate::devices::bus::{MmioRmwOp, MmioShift};
use crate::isa::x86_64::flags::{self, bits};

#[path = "double_shift.rs"]
mod double_shift;
#[path = "shift.rs"]
mod shift;

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
enum FlagEffect {
    Preserve,
    Add,
    Adc,
    Subtract,
    Sbb,
    Logic,
    Increment,
    Decrement,
    Negate,
    Compare,
    Bit(u8),
    Shift,
    DoubleShift,
    ComparePair,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct RmwInput {
    pub(crate) size: u8,
    pub(crate) operation: MmioRmwOp,
    length: u64,
    flags_before: u64,
    flags: FlagEffect,
    /// A source register receives the old memory operand (XCHG/XADD), or
    /// the accumulator receives it only on a failed comparison (CMPXCHG).
    register: Option<(RegisterPart, u64)>,
}

fn register_pair32(registers: &[u64; 16], low: usize, high: usize) -> u64 {
    u64::from(registers[low] as u32) | (registers[high] << 32)
}

fn register_pair64(registers: &[u64; 16], low: usize, high: usize) -> u128 {
    u128::from(registers[low]) | (u128::from(registers[high]) << 64)
}

impl RmwInput {
    pub(crate) fn validate(&self) -> Result<(), String> {
        self.operation
            .validate(self.size)
            .map_err(|e| e.to_string())?;
        if !(1..=15).contains(&self.length) {
            return Err("invalid RMW instruction length".into());
        }
        if let FlagEffect::Bit(bit) = self.flags {
            if u32::from(bit) >= u32::from(self.size) * 8 {
                return Err("invalid RMW flag bit".into());
            }
        }
        let carry = self.flags_before & bits::CF != 0;
        let compatible = match (self.flags, self.operation) {
            (FlagEffect::Preserve, MmioRmwOp::Exchange(_)) => self.register.is_some(),
            (FlagEffect::Preserve, MmioRmwOp::Not) => self.register.is_none(),
            (FlagEffect::Add, MmioRmwOp::Add { carry: false, .. }) => true,
            (FlagEffect::Adc, MmioRmwOp::Add { carry: actual, .. }) => {
                actual == carry && self.register.is_none()
            }
            (FlagEffect::Subtract, MmioRmwOp::Subtract { borrow: false, .. }) => {
                self.register.is_none()
            }
            (FlagEffect::Sbb, MmioRmwOp::Subtract { borrow, .. }) => {
                borrow == carry && self.register.is_none()
            }
            (FlagEffect::Logic, MmioRmwOp::And(_) | MmioRmwOp::Or(_) | MmioRmwOp::Xor(_)) => {
                self.register.is_none()
            }
            (
                FlagEffect::Increment,
                MmioRmwOp::Add {
                    value: 1,
                    carry: false,
                },
            ) => self.register.is_none(),
            (
                FlagEffect::Decrement,
                MmioRmwOp::Subtract {
                    value: 1,
                    borrow: false,
                },
            ) => self.register.is_none(),
            (FlagEffect::Negate, MmioRmwOp::Negate) => self.register.is_none(),
            (FlagEffect::Compare, MmioRmwOp::CompareExchange { expected, .. }) => {
                self.register.is_some_and(|(part, original)| {
                    part.index == 0
                        && part.shift == 0
                        && expected == original & (u64::MAX >> (64 - u32::from(self.size) * 8))
                })
            }
            (FlagEffect::ComparePair, MmioRmwOp::CompareExchange { .. }) => {
                self.size == 8 && self.register.is_none()
            }
            (FlagEffect::ComparePair, MmioRmwOp::CompareExchange16B { .. }) => {
                self.register.is_none()
            }
            (
                FlagEffect::Bit(expected),
                MmioRmwOp::BitSet(actual)
                | MmioRmwOp::BitReset(actual)
                | MmioRmwOp::BitComplement(actual),
            ) => expected == actual && self.register.is_none(),
            (FlagEffect::Shift, MmioRmwOp::Shift { kind, carry, .. }) => {
                self.register.is_none()
                    && carry
                        == (matches!(
                            kind,
                            MmioShift::RotateCarryLeft | MmioShift::RotateCarryRight
                        ) && self.flags_before & bits::CF != 0)
            }
            (
                FlagEffect::DoubleShift,
                MmioRmwOp::DoubleShiftLeft { .. } | MmioRmwOp::DoubleShiftRight { .. },
            ) => self.register.is_none(),
            _ => false,
        };
        if !compatible {
            return Err("RMW flag effect differs from the device operation".into());
        }
        if let Some((part, _)) = self.register {
            if !part.valid() || part.bits != u32::from(self.size) * 8 {
                return Err("invalid RMW register writeback".into());
            }
        }
        Ok(())
    }

    pub(super) fn matches_cpu(&self, registers: &[u64; 16], flags: u64, code: u32) -> bool {
        if self.flags_before != flags {
            return false;
        }
        if matches!(self.flags, FlagEffect::ComparePair) {
            return match self.operation {
                MmioRmwOp::CompareExchange {
                    expected,
                    replacement,
                } => {
                    expected == register_pair32(registers, 0, 2)
                        && replacement == register_pair32(registers, 3, 1)
                }
                MmioRmwOp::CompareExchange16B {
                    expected,
                    replacement,
                } => {
                    code == 64
                        && expected == register_pair64(registers, 0, 2)
                        && replacement == register_pair64(registers, 3, 1)
                }
                _ => false,
            };
        }
        if self.size == 8 && code != 64 {
            return false;
        }
        match self.register {
            Some((part, original)) => {
                part.has_original(registers, code, original)
                    && match self.operation {
                        MmioRmwOp::Exchange(value) | MmioRmwOp::Add { value, .. } => {
                            value == part.value(registers)
                        }
                        _ => true,
                    }
            }
            None => true,
        }
    }

    pub(crate) fn completion(&self, data: &[u8]) -> Result<Completion, String> {
        self.validate()?;
        if data.len() != usize::from(self.size) {
            return Err("MMIO RMW completion width differs from request".into());
        }
        if matches!(self.flags, FlagEffect::ComparePair) {
            let (matched, low, high) = match self.operation {
                MmioRmwOp::CompareExchange { expected, .. } => {
                    let old =
                        u64::from_le_bytes(data.try_into().map_err(|_| "invalid CMPXCHG8B reply")?);
                    (old == expected, u64::from(old as u32), old >> 32)
                }
                MmioRmwOp::CompareExchange16B { expected, .. } => {
                    let old = u128::from_le_bytes(
                        data.try_into().map_err(|_| "invalid CMPXCHG16B reply")?,
                    );
                    (old == expected, old as u64, (old >> 64) as u64)
                }
                _ => return Err("inconsistent paired CMPXCHG completion".into()),
            };
            let mut rflags = self.flags_before & !bits::ZF;
            let registers = if matched {
                rflags |= bits::ZF;
                [None, None]
            } else {
                [Some((0, low)), Some((2, high))]
            };
            return Ok((registers, Some(rflags), self.length));
        }
        let mut raw = [0; 8];
        raw[..data.len()].copy_from_slice(data);
        let old = u64::from_le_bytes(raw);
        let mut updated = data.to_vec();
        self.operation
            .apply(&mut updated)
            .map_err(|e| e.to_string())?;
        raw.fill(0);
        raw[..updated.len()].copy_from_slice(&updated);
        let result = u64::from_le_bytes(raw);
        let mut rflags = self.flags_before;
        let operand = match self.operation {
            MmioRmwOp::Add { value, .. } | MmioRmwOp::Subtract { value, .. } => value,
            _ => 0,
        };
        match self.flags {
            FlagEffect::Preserve => (),
            FlagEffect::Add | FlagEffect::Increment => {
                flags::update_flags_add(&mut rflags, old, operand, result, self.size);
            }
            FlagEffect::Adc => flags::update_flags_adc(
                &mut rflags,
                old,
                operand,
                self.flags_before & bits::CF != 0,
                result,
                self.size,
            ),
            FlagEffect::Subtract | FlagEffect::Decrement => {
                flags::update_flags_sub(&mut rflags, old, operand, result, self.size);
            }
            FlagEffect::Sbb => flags::update_flags_sbb(
                &mut rflags,
                old,
                operand,
                self.flags_before & bits::CF != 0,
                result,
                self.size,
            ),
            FlagEffect::Logic => flags::update_flags_logic(&mut rflags, result, self.size),
            FlagEffect::Negate => flags::update_flags_sub(&mut rflags, 0, old, result, self.size),
            FlagEffect::Compare => {
                let MmioRmwOp::CompareExchange { expected, .. } = self.operation else {
                    return Err("inconsistent CMPXCHG completion".into());
                };
                flags::update_flags_sub(
                    &mut rflags,
                    expected,
                    old,
                    expected.wrapping_sub(old),
                    self.size,
                );
            }
            FlagEffect::ComparePair => unreachable!("paired completion handled above"),
            FlagEffect::Bit(bit) => {
                rflags = (rflags & !bits::CF) | u64::from(old & (1u64 << bit) != 0);
            }
            FlagEffect::Shift => {
                let MmioRmwOp::Shift { kind, count, .. } = self.operation else {
                    return Err("inconsistent shift completion".into());
                };
                rflags = shift::flags(kind, self.size, count, old, result, self.flags_before);
            }
            FlagEffect::DoubleShift => {
                let (right, count) = match self.operation {
                    MmioRmwOp::DoubleShiftLeft { count, .. } => (false, count),
                    MmioRmwOp::DoubleShiftRight { count, .. } => (true, count),
                    _ => return Err("inconsistent double-shift completion".into()),
                };
                rflags =
                    double_shift::flags(right, self.size, count, old, result, self.flags_before);
            }
        }
        if matches!(self.flags, FlagEffect::Increment | FlagEffect::Decrement) {
            rflags = (rflags & !bits::CF) | (self.flags_before & bits::CF);
        }
        let register = self.register.and_then(|(part, original)| {
            if let MmioRmwOp::CompareExchange { expected, .. } = self.operation {
                let mask = u64::MAX >> (64 - u32::from(self.size) * 8);
                if old == expected & mask {
                    return None;
                }
            }
            Some((part.index, part.merge(original, old)))
        });
        let flags = (!matches!(self.flags, FlagEffect::Preserve)).then_some(rflags);
        Ok(([register, None], flags, self.length))
    }
}

fn source(
    context: &Context,
    operand: &Operand,
    size: u8,
) -> Result<(u64, Option<RegisterPart>), String> {
    match operand.kind {
        OperandKind::Immediate => Ok((operand.value, None)),
        OperandKind::Register => {
            let part =
                RegisterPart::parse(&operand.reg).ok_or("unsupported MMIO RMW source register")?;
            if part.bits != u32::from(size) * 8 || part.bits != operand.width_bits {
                return Err("inconsistent MMIO RMW source width".into());
            }
            Ok((part.value(&context.registers), Some(part)))
        }
        _ => Err("unsupported MMIO RMW source".into()),
    }
}

pub(super) fn prepare<M: PhysicalMemory>(
    context: &Context,
    memory: &mut M,
    record: ExitRecord,
    instruction: &Instruction,
) -> Result<Option<Plan>, String> {
    let mnemonic = instruction.mnemonic.as_str();
    if !matches!(
        mnemonic,
        "add"
            | "adc"
            | "sub"
            | "sbb"
            | "and"
            | "or"
            | "xor"
            | "inc"
            | "dec"
            | "not"
            | "neg"
            | "xchg"
            | "xadd"
            | "cmpxchg"
            | "cmpxchg8b"
            | "cmpxchg16b"
            | "bts"
            | "btr"
            | "btc"
            | "shl"
            | "sal"
            | "shr"
            | "sar"
            | "rol"
            | "ror"
            | "rcl"
            | "rcr"
            | "shld"
            | "shrd"
    ) {
        return Ok(None);
    }
    if !instruction.operands_complete || instruction.flow != Flow::Next {
        return Err("incomplete MMIO RMW instruction effects".into());
    }
    let Some(operand) = instruction.operands.first() else {
        return Err("missing MMIO RMW destination".into());
    };
    if operand.kind != OperandKind::Memory || !operand.read || !operand.write {
        return Ok(None);
    }
    // SDM29.2.1: RMW always sets write; its read bit is implementation-specific.
    if record.qualification & 2 == 0 {
        return Err("MMIO RMW EPT record lacks its required write bit".into());
    }
    let size = match operand.width_bits {
        8 => 1,
        16 => 2,
        32 => 4,
        64 => 8,
        128 if mnemonic == "cmpxchg16b" => 16,
        _ => return Err("unsupported MMIO RMW width".into()),
    };
    let memory_only = matches!(
        mnemonic,
        "inc" | "dec" | "not" | "neg" | "cmpxchg8b" | "cmpxchg16b"
    );
    let shift = matches!(
        mnemonic,
        "shl" | "sal" | "shr" | "sar" | "rol" | "ror" | "rcl" | "rcr"
    );
    let double_shift = matches!(mnemonic, "shld" | "shrd");
    let operands = if memory_only {
        1
    } else if double_shift {
        3
    } else {
        2
    };
    if instruction.operands.len() != operands || instruction.operands.iter().any(|o| o.conditional)
    {
        return Err("unsupported MMIO RMW operand effects".into());
    }
    let (value, part) = if memory_only {
        (0, None)
    } else {
        let other = &instruction.operands[1];
        if !other.read || (other.write && !matches!(mnemonic, "xchg" | "xadd")) {
            return Err("unsupported MMIO RMW source effects".into());
        }
        source(context, other, if shift { 1 } else { size })?
    };
    let carry = context.rflags & bits::CF != 0;
    let mut operand = operand.clone();
    let mut register = None;
    let (operation, flags) = match mnemonic {
        "shld" | "shrd" => {
            part.ok_or("double-shift source must be a register")?;
            let count_operand = &instruction.operands[2];
            if !count_operand.read || count_operand.write {
                return Err("unsupported double-shift count effects".into());
            }
            let (count, count_register) = source(context, count_operand, 1)?;
            if count > 255
                || count_register
                    .is_some_and(|part| part.index != 1 || part.bits != 8 || part.shift != 0)
            {
                return Err("invalid double-shift count".into());
            }
            let operation = if mnemonic == "shld" {
                MmioRmwOp::DoubleShiftLeft {
                    source: value,
                    count: count as u8,
                }
            } else {
                MmioRmwOp::DoubleShiftRight {
                    source: value,
                    count: count as u8,
                }
            };
            (operation, FlagEffect::DoubleShift)
        }
        "shl" | "sal" | "shr" | "sar" | "rol" | "ror" | "rcl" | "rcr" => {
            let kind = match mnemonic {
                "rol" => MmioShift::RotateLeft,
                "ror" => MmioShift::RotateRight,
                "rcl" => MmioShift::RotateCarryLeft,
                "rcr" => MmioShift::RotateCarryRight,
                "shl" | "sal" => MmioShift::Left,
                "shr" => MmioShift::LogicalRight,
                _ => MmioShift::ArithmeticRight,
            };
            if part.is_some_and(|part| part.index != 1 || part.bits != 8 || part.shift != 0)
                || value > 255
            {
                return Err("invalid MMIO shift count".into());
            }
            (
                MmioRmwOp::Shift {
                    kind,
                    count: value as u8,
                    carry: matches!(
                        kind,
                        MmioShift::RotateCarryLeft | MmioShift::RotateCarryRight
                    ) && carry,
                },
                FlagEffect::Shift,
            )
        }
        "add" => (
            MmioRmwOp::Add {
                value,
                carry: false,
            },
            FlagEffect::Add,
        ),
        "adc" => (MmioRmwOp::Add { value, carry }, FlagEffect::Adc),
        "sub" => (
            MmioRmwOp::Subtract {
                value,
                borrow: false,
            },
            FlagEffect::Subtract,
        ),
        "sbb" => (
            MmioRmwOp::Subtract {
                value,
                borrow: carry,
            },
            FlagEffect::Sbb,
        ),
        "and" => (MmioRmwOp::And(value), FlagEffect::Logic),
        "or" => (MmioRmwOp::Or(value), FlagEffect::Logic),
        "xor" => (MmioRmwOp::Xor(value), FlagEffect::Logic),
        "inc" => (
            MmioRmwOp::Add {
                value: 1,
                carry: false,
            },
            FlagEffect::Increment,
        ),
        "dec" => (
            MmioRmwOp::Subtract {
                value: 1,
                borrow: false,
            },
            FlagEffect::Decrement,
        ),
        "not" => (MmioRmwOp::Not, FlagEffect::Preserve),
        "neg" => (MmioRmwOp::Negate, FlagEffect::Negate),
        "xchg" | "xadd" => {
            let part = part.ok_or("MMIO exchange source must be a register")?;
            register = Some((part, context.registers[part.index]));
            if mnemonic == "xchg" {
                (MmioRmwOp::Exchange(value), FlagEffect::Preserve)
            } else {
                (
                    MmioRmwOp::Add {
                        value,
                        carry: false,
                    },
                    FlagEffect::Add,
                )
            }
        }
        "cmpxchg" => {
            part.ok_or("CMPXCHG source must be a register")?;
            let accumulator = RegisterPart {
                index: 0,
                bits: u32::from(size) * 8,
                shift: 0,
            };
            register = Some((accumulator, context.registers[0]));
            (
                MmioRmwOp::CompareExchange {
                    expected: accumulator.value(&context.registers),
                    replacement: value,
                },
                FlagEffect::Compare,
            )
        }
        "cmpxchg8b" => (
            MmioRmwOp::CompareExchange {
                expected: register_pair32(&context.registers, 0, 2),
                replacement: register_pair32(&context.registers, 3, 1),
            },
            FlagEffect::ComparePair,
        ),
        "cmpxchg16b" => {
            if context.code_bits != 64 || size != 16 || record.linear & 15 != 0 {
                return Err("invalid CMPXCHG16B mode, width or alignment".into());
            }
            (
                MmioRmwOp::CompareExchange16B {
                    expected: register_pair64(&context.registers, 0, 2),
                    replacement: register_pair64(&context.registers, 3, 1),
                },
                FlagEffect::ComparePair,
            )
        }
        "bts" | "btr" | "btc" => {
            // Register bit strings adjust the address by a signed word offset.
            // An immediate selects only a bit within the addressed operand.
            if instruction.operands[1].kind == OperandKind::Register {
                let shift = 64 - u32::from(size) * 8;
                let signed = ((value << shift) as i64) >> shift;
                let words = signed.div_euclid(i64::from(size) * 8);
                operand.displacement = operand
                    .displacement
                    .wrapping_add((words * i64::from(size)) as u64);
            }
            let bit = (value & (u64::from(size) * 8 - 1)) as u8;
            let op = match mnemonic {
                "bts" => MmioRmwOp::BitSet(bit),
                "btr" => MmioRmwOp::BitReset(bit),
                _ => MmioRmwOp::BitComplement(bit),
            };
            (op, FlagEffect::Bit(bit))
        }
        _ => return Err("unsupported MMIO RMW operation".into()),
    };
    super::validate_memory(context, memory, record, &operand, size)?;
    let input = RmwInput {
        size,
        operation,
        length: u64::from(instruction.size),
        flags_before: context.rflags,
        flags,
        register,
    };
    input.validate()?;
    Ok(Some(Plan {
        physical: record.physical,
        linear: record.linear,
        length: u64::from(instruction.size),
        action: Action::Rmw(input),
    }))
}
