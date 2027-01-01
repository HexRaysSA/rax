//! The core registers that an operation reads and changes.

use super::op::{Address, Dest, Index, LongAccumulate, Offset, Op, Operand2, PcWrite, Value};
use super::simd::SimdOp;

/// Sets of R0-R14, with the number of the register as the bit position.
pub type Registers = u16;

/// All of R0-R14.
const ALL: Registers = 0x7fff;

fn one(register: u8) -> Registers {
    1 << register
}

fn optional(register: Option<u8>) -> Registers {
    register.map_or(0, one)
}

impl Address {
    /// The base register, if the access writes it back.
    pub fn written_base(&self) -> Option<u8> {
        match (self.base, self.index) {
            (Value::Reg(base), Index::Pre | Index::Post) => Some(base),
            _ => None,
        }
    }

    /// The registers of which the address is a sum.
    fn registers(&self) -> Registers {
        let offset = match self.offset {
            Offset::Const(_) => 0,
            Offset::Reg { rm, .. } => one(rm),
        };
        of_value(self.base) | offset
    }
}

impl SimdOp {
    /// The address of a load or store.
    pub fn address(&self) -> Option<&Address> {
        match self {
            SimdOp::LoadWords { address, .. }
            | SimdOp::StoreWords { address, .. }
            | SimdOp::LoadHalf { address, .. }
            | SimdOp::StoreHalf { address, .. }
            | SimdOp::LoadStructures { address, .. }
            | SimdOp::StoreStructures { address, .. }
            | SimdOp::LoadLane { address, .. }
            | SimdOp::StoreLane { address, .. } => Some(address),
            _ => None,
        }
    }

    fn registers_written(&self) -> Registers {
        match self {
            SimdOp::Helper => ALL,
            SimdOp::WordsToCore { rt, rt2, .. } => one(*rt) | optional(*rt2),
            SimdOp::ExtractLane { rt, .. } | SimdOp::ReadFpscr { rt } => one(*rt),
            op => optional(op.address().and_then(Address::written_base)),
        }
    }

    fn registers_read(&self) -> Registers {
        match self {
            SimdOp::CoreToWords { rt, rt2, .. } => one(*rt) | optional(*rt2),
            SimdOp::CoreToHalf { rt, .. }
            | SimdOp::InsertLane { rt, .. }
            | SimdOp::Duplicate { rt, .. }
            | SimdOp::WriteFpscr { rt } => one(*rt),
            op => op.address().map_or(0, Address::registers),
        }
    }
}

impl Op {
    /// The registers of R0-R14 that the operation can change.
    pub fn registers_written(&self) -> Registers {
        match self {
            Op::Alu { dest, .. } => written_by(*dest),
            Op::Load { dest, address, .. } => written_by(*dest) | optional(address.written_base()),
            Op::Store { address, .. } | Op::StoreDual { address, .. } => {
                optional(address.written_base())
            }
            Op::LoadDual { rt, rt2, address } => {
                one(*rt) | one(*rt2) | optional(address.written_base())
            }
            Op::LoadMultiple { transfer, .. } if transfer.user => {
                transfer.list & ALL & !(one(13) | one(14))
            }
            Op::LoadMultiple { transfer, .. } => {
                transfer.list & ALL | transfer.writeback.map_or(0, |_| one(transfer.rn))
            }
            Op::StoreMultiple { transfer, .. } => {
                transfer.writeback.map_or(0, |_| one(transfer.rn))
            }
            Op::MoveTop { rd, .. }
            | Op::Multiply { rd, .. }
            | Op::Divide { rd, .. }
            | Op::CountLeadingZeros { rd, .. }
            | Op::ReverseBytes { rd, .. }
            | Op::ReverseBytes16 { rd, .. }
            | Op::ReverseBytesSignedHalf { rd, .. }
            | Op::ReverseBits { rd, .. }
            | Op::BitfieldExtract { rd, .. }
            | Op::BitfieldInsert { rd, .. }
            | Op::Extend { rd, .. }
            | Op::PackHalves { rd, .. }
            | Op::Saturate { rd, .. }
            | Op::SaturateHalves { rd, .. }
            | Op::SaturatingAddSub { rd, .. }
            | Op::MultiplyHalf { rd, .. }
            | Op::MultiplyDual { rd, .. }
            | Op::MultiplyHigh { rd, .. }
            | Op::SumAbsoluteDifferences { rd, .. }
            | Op::SelectBytes { rd, .. }
            | Op::Parallel { rd, .. }
            | Op::ReadStatus { rd }
            | Op::ReadSavedStatus { rd, .. }
            | Op::ReadThreadId { rd, .. }
            | Op::ReadSystemControl { rd }
            | Op::StoreExclusive { rd, .. } => one(*rd),
            Op::MultiplyLong { lo, hi, .. }
            | Op::MultiplyHalfLong { lo, hi, .. }
            | Op::MultiplyDualLong { lo, hi, .. } => one(*lo) | one(*hi),
            Op::LoadExclusive(access) => one(access.rt) | optional(access.rt2),
            Op::LoadAcquire { rt, .. } | Op::Swap { rt, .. } => one(*rt),
            Op::Simd(op) => op.registers_written(),
            Op::Branch { link, .. } | Op::BranchRegister { link, .. } => {
                link.map_or(0, |_| one(14))
            }
            Op::BranchLinkSuffix { .. } => one(14),
            Op::ReadAccumulator { lo, hi, .. } => one(*lo) | one(*hi),
            Op::ReadSystemRegister { rd, .. } => optional(*rd),
            // SP and LR become those of the new mode.
            Op::SupervisorCall { .. } => one(13) | one(14),
            Op::System(_) | Op::Raise | Op::Callout(_) => ALL,
            Op::Nop
            | Op::Accumulate { .. }
            | Op::WriteAccumulator { .. }
            | Op::Barrier
            | Op::WriteFlags { .. }
            | Op::WriteStatus { .. }
            | Op::WriteSavedStatus { .. }
            | Op::WriteThreadId { .. }
            | Op::WriteSystemRegister { .. }
            | Op::SelectTranslation { .. }
            | Op::KeepSystemRegister { .. }
            | Op::ClearExclusive
            | Op::StoreRelease { .. }
            | Op::CompareBranch { .. }
            | Op::TableBranch { .. } => 0,
        }
    }

    /// The registers of R0-R14 that the host code of the operation reads. Code in the
    /// runtime does not count.
    pub fn registers_read(&self) -> Registers {
        match self {
            Op::Alu {
                kind, rn, operand2, ..
            } => {
                let first = if kind.is_unary() { 0 } else { of_value(*rn) };
                first | of_operand(*operand2)
            }
            Op::Multiply { rn, rm, ra, .. }
            | Op::MultiplyHalf { rn, rm, ra, .. }
            | Op::MultiplyDual { rn, rm, ra, .. }
            | Op::MultiplyHigh { rn, rm, ra, .. }
            | Op::SumAbsoluteDifferences { rn, rm, ra, .. } => one(*rn) | one(*rm) | optional(*ra),
            Op::MultiplyLong {
                lo,
                hi,
                rn,
                rm,
                accumulate,
                ..
            } => {
                let sum = if *accumulate == LongAccumulate::None {
                    0
                } else {
                    one(*lo) | one(*hi)
                };
                one(*rn) | one(*rm) | sum
            }
            Op::MultiplyHalfLong { lo, hi, rn, rm, .. }
            | Op::MultiplyDualLong { lo, hi, rn, rm, .. } => {
                one(*lo) | one(*hi) | one(*rn) | one(*rm)
            }
            Op::Divide { rn, rm, .. }
            | Op::PackHalves { rn, rm, .. }
            | Op::SaturatingAddSub { rn, rm, .. }
            | Op::SelectBytes { rn, rm, .. }
            | Op::Parallel { rn, rm, .. }
            | Op::Accumulate { rn, rm, .. } => one(*rn) | one(*rm),
            Op::CountLeadingZeros { rm, .. }
            | Op::ReverseBytes { rm, .. }
            | Op::ReverseBytes16 { rm, .. }
            | Op::ReverseBytesSignedHalf { rm, .. }
            | Op::ReverseBits { rm, .. } => one(*rm),
            Op::BitfieldExtract { rn, .. }
            | Op::Saturate { rn, .. }
            | Op::SaturateHalves { rn, .. }
            | Op::CompareBranch { rn, .. }
            | Op::LoadAcquire { rn, .. } => one(*rn),
            Op::MoveTop { rd, .. } => one(*rd),
            Op::BitfieldInsert { rd, rn, .. } => one(*rd) | optional(*rn),
            Op::Extend { rn, rm, .. } => optional(*rn) | one(*rm),
            Op::WriteFlags { source, .. }
            | Op::WriteStatus { source, .. }
            | Op::WriteSavedStatus { source, .. } => of_value(*source),
            Op::WriteThreadId { rt, .. }
            | Op::WriteSystemRegister { rt, .. }
            | Op::SelectTranslation { rt, .. }
            | Op::KeepSystemRegister { rt, .. } => one(*rt),
            Op::WriteAccumulator { lo, hi, .. } => one(*lo) | one(*hi),
            Op::Load { address, .. } | Op::LoadDual { address, .. } => address.registers(),
            Op::Store {
                source, address, ..
            } => of_value(*source) | address.registers(),
            Op::StoreDual {
                rt, rt2, address, ..
            } => one(*rt) | one(*rt2) | address.registers(),
            Op::LoadMultiple { transfer, .. } => one(transfer.rn),
            Op::StoreMultiple { transfer, .. } => transfer.list & ALL | one(transfer.rn),
            Op::LoadExclusive(access) => one(access.rn),
            Op::StoreExclusive { access, .. } => {
                one(access.rt) | optional(access.rt2) | one(access.rn)
            }
            Op::StoreRelease { rt, rn, .. } => one(*rt) | one(*rn),
            Op::Swap { rm, rn, .. } => one(*rm) | one(*rn),
            Op::Simd(op) => op.registers_read(),
            Op::BranchRegister { target, .. } => of_value(*target),
            Op::BranchLinkSuffix { .. } => one(14),
            Op::TableBranch { base, rm, .. } => of_value(*base) | one(*rm),
            Op::Nop
            | Op::Barrier
            | Op::ReadStatus { .. }
            | Op::ReadSavedStatus { .. }
            | Op::ReadThreadId { .. }
            | Op::ReadSystemControl { .. }
            | Op::ReadSystemRegister { .. }
            | Op::ReadAccumulator { .. }
            | Op::ClearExclusive
            | Op::Branch { .. }
            | Op::SupervisorCall { .. }
            | Op::System(_)
            | Op::Raise
            | Op::Callout(_) => 0,
        }
    }
}

fn of_value(value: Value) -> Registers {
    match value {
        Value::Reg(register) => one(register),
        Value::Const(_) => 0,
    }
}

fn of_operand(operand: Operand2) -> Registers {
    match operand {
        Operand2::Const { .. } => 0,
        Operand2::Reg(rm) | Operand2::Shift { rm, .. } | Operand2::Rrx { rm } => one(rm),
        Operand2::ShiftReg { rm, rs, .. } => one(rm) | one(rs),
    }
}

fn written_by(dest: Dest) -> Registers {
    match dest {
        Dest::Reg(rd) => one(rd),
        Dest::Pc(PcWrite::Return) => one(13) | one(14),
        Dest::None | Dest::Pc(_) => 0,
    }
}
