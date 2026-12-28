//! Public operation metadata and the mutable flag accessor.

use super::*;
use crate::ir::flags::FlagSet;

impl OpKind {
    /// The commit also identifies the hardware clocks that progress at
    /// retirement and while a Comet VP is asleep before this packet.
    pub fn hexagon_clock_profile(&self) -> Option<rax_model_hexagon::clocks::Profile> {
        self.effects().clocks
    }

    /// Class eligibility. SmirOp also checks operands, register indices and encoding hints.
    pub fn is_jit_safe(&self) -> bool {
        self.effects().candidate
    }

    /// Get all source registers, including implicit reads.
    pub fn source_vregs(&self) -> Vec<VReg> {
        let mut result = Vec::new();
        self.append_source_vregs(&mut result);
        result
    }

    /// Append ordered reads without clearing previous results.
    pub fn append_source_vregs(&self, result: &mut Vec<VReg>) {
        self.visit_sources(|reg| result.push(reg));
    }

    /// Get all destination registers, including implicit writes.
    pub fn dests(&self) -> Vec<VReg> {
        let mut result = Vec::new();
        self.append_dests(&mut result);
        result
    }

    /// Append ordered writes without clearing previous results.
    pub fn append_dests(&self, result: &mut Vec<VReg>) {
        self.visit_dests(|reg| result.push(reg));
    }

    /// Includes faults, packet state and floating-point exceptions even
    /// when the explicit results are dead.
    pub fn has_side_effects(&self) -> bool {
        self.effects().has_side_effects()
    }

    pub fn flags_read(&self) -> FlagSet {
        self.effects().read
    }

    /// The flags this operation may define.
    pub fn flags_written(&self) -> FlagSet {
        self.effects().written
    }

    /// Defined on every path. Only these flags kill prior definitions.
    pub fn flags_must_write(&self) -> FlagSet {
        self.effects().must_write
    }

    /// Get mutable reference to flag update field
    pub fn flags_written_mut(&mut self) -> Option<&mut FlagUpdate> {
        match self {
            OpKind::Add { flags, .. }
            | OpKind::X86Xadd(crate::ir::ops::X86XaddOp { flags, .. })
            | OpKind::X86Cmpxchg(crate::ir::ops::X86CmpxchgOp { flags, .. })
            | OpKind::Sub { flags, .. }
            | OpKind::Adc { flags, .. }
            | OpKind::Sbb { flags, .. }
            | OpKind::Neg { flags, .. }
            | OpKind::Inc { flags, .. }
            | OpKind::Dec { flags, .. }
            | OpKind::And { flags, .. }
            | OpKind::Or { flags, .. }
            | OpKind::Xor { flags, .. }
            | OpKind::AndNot { flags, .. }
            | OpKind::Shl { flags, .. }
            | OpKind::Shr { flags, .. }
            | OpKind::Sar { flags, .. }
            | OpKind::Shld { flags, .. }
            | OpKind::Shrd { flags, .. }
            | OpKind::X86NddDoubleShift { flags, .. }
            | OpKind::Rol { flags, .. }
            | OpKind::Ror { flags, .. }
            | OpKind::ArmRegShift { flags, .. }
            | OpKind::ArmDpRegShift { flags, .. }
            | OpKind::Rcl { flags, .. }
            | OpKind::Rcr { flags, .. }
            | OpKind::Bsf { flags, .. }
            | OpKind::Bsr { flags, .. }
            | OpKind::X86Count { flags, .. }
            | OpKind::Bextr { flags, .. }
            | OpKind::Bzhi { flags, .. }
            | OpKind::X86Bls { flags, .. }
            | OpKind::X86Tbm { flags, .. }
            | OpKind::X86Adx { flags, .. }
            | OpKind::MulU { flags, .. }
            | OpKind::MulS { flags, .. } => Some(flags),
            _ => None,
        }
    }
}
