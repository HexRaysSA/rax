//! V68 §§3.3.5, 6.1.5 and Table 8-15. Check packet-entry write
//! enables before any slot can issue a device read or an alignment fault.
//! Claims depending on a forwarded predicate or a competing transfer are
//! resolved at issue, when those inputs become available.

use super::super::{decode::scalar_write_predicate, opcode};
use super::*;
use crate::isa::hexagon::memory_access::{address_result, duplicate_write, scalar_memory_access};

fn single(register: u8) -> u32 {
    1u32 << register
}

fn pair(register: u8) -> u32 {
    3u32 << (register & !1)
}

/// One slot claims each distinct destination once. Its implicit writes
/// (e.g. address updates and frame registers) count just like explicit ones.
pub(super) fn destinations(insn: &DecodedInsn) -> u32 {
    use DecodedInsn::*;
    let result = match *insn {
        System(operation) => operation
            .gpr_destinations()
            .fold(0, |mask, r| mask | single(r)),
        SupervisorTransfer(access) if access.writes_gpr() => {
            if access.pair {
                pair(access.gpr)
            } else {
                single(access.gpr)
            }
        }
        GuestTransfer(access) if !access.to_guest => {
            if access.pair {
                pair(access.gpr)
            } else {
                single(access.gpr)
            }
        }
        Add { dst, .. }
        | Sub { dst, .. }
        | And { dst, .. }
        | AndImm { dst, .. }
        | OrImm { dst, .. }
        | Or { dst, .. }
        | Xor { dst, .. }
        | AddImm { dst, .. }
        | SubImmRev { dst, .. }
        | Mov { dst, .. }
        | MovImm { dst, .. }
        | Abs { dst, .. }
        | NegSat { dst, .. }
        | Max { dst, .. }
        | Maxu { dst, .. }
        | Min { dst, .. }
        | Minu { dst, .. }
        | ClearCond { dst, .. }
        | Extend { dst, .. }
        | JumpSet { dst, .. }
        | Mul { dst, .. }
        | ShiftImm { dst, .. }
        | ShiftReg { dst, .. }
        | TfrCrR { dst, .. } => single(dst),
        Combine { dst, .. }
        | TfrCrRPair { dst, .. }
        | Vsplice { dst, .. }
        | Load {
            dst,
            width: MemWidth::Double,
            ..
        }
        | LoadLocked {
            dst,
            width: MemWidth::Double,
            ..
        }
        | LoadAlign { dst_pair: dst, .. }
        | LoadUnpack { dst, count: 4, .. } => pair(dst),
        Load { dst, .. } | LoadLocked { dst, .. } | LoadUnpack { dst, .. } => single(dst),
        AllocFrame { base, .. } => single(base) | single(30),
        DeallocFrame {
            dst, update_lr_fp, ..
        }
        | DeallocReturn {
            dst, update_lr_fp, ..
        } => single(29) | dst.map_or(0, pair) | if update_lr_fp { pair(30) } else { 0 },
        VLoad {
            base,
            post_inc,
            post_inc_mod,
            ..
        }
        | VStore {
            srls: false,
            base,
            post_inc,
            post_inc_mod,
            ..
        } if post_inc.is_some() || post_inc_mod.is_some() => single(base),
        Call { .. } | CallReg { .. } => single(31),
        Unknown(word) => {
            let Some(op) = opcode::decode_word(word) else {
                return 0;
            };
            let field = |table: &[u8]| op.field(table[op.opcode as usize]).map(|v| v.value as u8);
            field(&opcode::SCALAR_RESULT_FIELD).map_or(0, single)
                | field(&opcode::SCALAR_PAIR_RESULT_FIELD).map_or(0, pair)
        }
        _ => 0,
    };
    result
        | scalar_memory_access(insn)
            .and_then(|operand| address_result(operand.address))
            .map_or(0, single)
}

#[derive(Default)]
pub(super) struct PacketClaims {
    mask: u32,
    prior_jump: bool,
    pub(super) conflict: bool,
}

impl PacketClaims {
    pub(super) fn record(&mut self, cpu: &HexagonVcpu, insn: &DecodedInsn) {
        let condition = match insn {
            DecodedInsn::Call { pred, .. } | DecodedInsn::CallReg { pred, .. } => {
                if self.prior_jump {
                    return;
                }
                *pred
            }
            DecodedInsn::JumpCond { .. } | DecodedInsn::CompoundCmpJump { .. } => {
                self.prior_jump = true;
                return;
            }
            _ => scalar_write_predicate(insn),
        };
        if condition.is_some_and(|p| p.pred_new || !cpu.eval_pred(p, &[None; 4])) {
            return;
        }
        let mask = destinations(insn);
        self.conflict |= self.mask & mask != 0 || duplicate_write(insn).is_some();
        self.mask |= mask;
    }
}
