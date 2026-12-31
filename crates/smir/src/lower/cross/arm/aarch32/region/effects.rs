//! The core registers that an operation changes.

use super::op::{Address, Dest, Index, Op, PcWrite, Value};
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
}

fn written_by(dest: Dest) -> Registers {
    match dest {
        Dest::Reg(rd) => one(rd),
        Dest::Pc(PcWrite::Return) => one(13) | one(14),
        Dest::None | Dest::Pc(_) => 0,
    }
}
