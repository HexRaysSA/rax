//! SMIR operation definitions.
//!
//! This module defines all IR operations (`OpKind`) with their operands and semantics.

use crate::ir::flags::FlagUpdate;
use crate::ir::types::*;

mod arm_host;
mod arm_host_access;
mod arm_pauth;
mod arm_runtime;
mod arm_sequence;
mod arm_simd_resize;
mod arm_simd_saturating;
pub(crate) mod contract;
mod effects;
mod fp_side_effects;
mod hexagon_claims;
mod hexagon_packets;
mod hexagon_supervisor;
mod hexagon_system;
mod hvx_indexed;
mod hvx_memory;
mod hvx_products;
mod kind;
mod metadata;
mod scalar_metadata;
mod sources;
mod vector_sources;
mod x86_cache_types;
mod x86_crypto_types;
mod x86_encoding_types;
mod x86_feature_guards;
mod x86_fp_types;
mod x86_opmask_types;
mod x86_packed_string_types;
mod x86_sat_convert_types;
mod x86_system_types;
mod x86_xop_types;

pub use arm_host::ArmHostOp;
pub(crate) use arm_host_access::GeneralUse;
pub use arm_host_access::{ARM_ZERO_BLOCK_BYTES, ArmHostAccess, ArmWriteback};
pub use arm_pauth::ArmPauthOp;
pub(crate) use arm_pauth::architectural_state as arm_boundary_state;
pub use arm_runtime::{ArmCpuField, ArmRuntimeOp};
pub use arm_sequence::{
    ARM_SEQUENCE_ADDRESS, ARM_SEQUENCE_TEMPORARIES, ArmElementAccess, ArmSequence,
    ArmSequenceAccess, ArmStep,
};
pub use arm_simd_resize::ARM_FPSR_QC;
pub use arm_simd_resize::{
    ArmSimdLongKind, ArmSimdLongOp, ArmSimdNarrowKind, ArmSimdNarrowMode, ArmSimdNarrowOp,
    ArmSimdPart,
};
pub use arm_simd_saturating::{ArmSimdSaturatingForm, ArmSimdSaturatingKind, ArmSimdSaturatingOp};
pub use hexagon_claims::HexagonVectorClaim;
pub use hexagon_supervisor::HexagonSupervisorOp;
pub use hexagon_system::SystemOperationValidation;
pub use hvx_indexed::{HvxIndexedAccess, HvxIndexedOp, HvxOffsets};
pub use hvx_memory::{HvxAccess, HvxMemoryOp};
pub use hvx_products::v6mpy_terms;
pub use kind::OpKind;
pub use rax_model_hexagon::fp::{
    HexDfOp, HexFpOp, HexFpRecipKind, HvxArithmeticOp, HvxBinary, HvxConvertOp, HvxQFloat,
    HvxQInputs,
};
pub use x86_cache_types::{X86CacheControlKind, X86CacheMaintenanceKind};
pub use x86_crypto_types::*;
pub use x86_encoding_types::*;
pub use x86_fp_types::*;
pub use x86_opmask_types::*;
pub use x86_packed_string_types::*;
pub use x86_sat_convert_types::X86SatFpFormat;
pub use x86_sat_convert_types::{x86_sat_fp_to_int_controls, x86_sat_fp_to_int_widths};
pub use x86_system_types::*;
pub use x86_xop_types::*;

/// A single SMIR operation
#[derive(Clone, Debug)]
pub struct SmirOp {
    /// Unique operation ID within the block
    pub id: OpId,
    /// Guest PC this operation corresponds to
    pub guest_pc: GuestAddr,
    /// The operation kind and operands
    pub kind: OpKind,
    /// x86-specific encoding hints
    pub x86_hint: Option<X86OpHint>,
}

impl SmirOp {
    /// Create a new operation
    pub fn new(id: OpId, guest_pc: GuestAddr, kind: OpKind) -> Self {
        SmirOp {
            id,
            guest_pc,
            kind,
            x86_hint: None,
        }
    }

    /// Create a new operation with x86 hint
    pub fn with_hint(id: OpId, guest_pc: GuestAddr, kind: OpKind, hint: X86OpHint) -> Self {
        SmirOp {
            id,
            guest_pc,
            kind,
            x86_hint: Some(hint),
        }
    }

    /// Fail-safe native-JIT eligibility for an operation, including encoding
    /// hints that affect lowering semantics.
    pub fn is_jit_safe(&self) -> bool {
        let admission = self.kind.admission();
        admission.candidate
            && admission.valid
            && !matches!(self.x86_hint, Some(X86OpHint::ShiftGroup6))
            && !(self.x86_hint.is_some() && self.kind.x86_x87_state_jit_shape_valid())
            && crate::ir::validate::check_registers(&self.kind, None, &mut Vec::new()).is_ok()
    }
}

/// Architectural XSAVE-family save form. The form determines standard versus
/// compacted layout and which init/modified optimizations may be applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86XSaveKind {
    XSave,
    XSaveOpt,
    XSaveC,
    XSaveS,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86StringKind {
    Movs,
    Stos,
    Lods,
    Scas,
    Cmps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86RepMode {
    None,
    Rep,
    Repe,
    Repne,
}

/// x86 scalar bit-count instruction with its architectural status-flag
/// contract. Keeping this distinct from the cross-architecture `Clz`, `Ctz`,
/// and `Popcnt` operations prevents x86-only flag effects from leaking into
/// architectures whose count instructions do not update x86 RFLAGS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86CountKind {
    Popcnt,
    Tzcnt,
    Lzcnt,
}

/// BMI1 lowest-set-bit operation selected by VEX/EVEX.0F38.F3 /1..=/3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86BlsKind {
    /// Reset the lowest set bit: `src & (src - 1)`.
    Blsr,
    /// Create a mask through the lowest set bit: `src ^ (src - 1)`.
    Blsmsk,
    /// Isolate the lowest set bit: `src & -src`.
    Blsi,
}

/// AMD TBM scalar bit-manipulation operation selected by XOP map 9.
///
/// These operations derive CF from an internal increment/decrement and derive
/// OF/SF/ZF from the final logical result. PF and AF are architecturally
/// undefined and are preserved by RAX's deterministic undefined-flag policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86TbmKind {
    /// Fill through the lowest clear bit: `src & (src + 1)`.
    Blcfill,
    /// Isolate the lowest clear bit and complement the remainder:
    /// `src | !(src + 1)`.
    Blci,
    /// Isolate the lowest clear bit: `!src & (src + 1)`.
    Blcic,
    /// Create a mask through the lowest clear bit: `src ^ (src + 1)`.
    Blcmsk,
    /// Set the lowest clear bit: `src | (src + 1)`.
    Blcs,
    /// Fill through the lowest set bit: `src | (src - 1)`.
    Blsfill,
    /// Clear the lowest set bit and complement the remainder:
    /// `!src | (src - 1)`.
    Blsic,
    /// Inverse mask from trailing ones: `!src | (src + 1)`.
    T1mskc,
    /// Mask from trailing zeros: `!src & (src - 1)`.
    Tzmsk,
}

/// ADX carry-chain selected by the ADCX/ADOX mandatory prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86AdxKind {
    /// Read and write CF.
    Adcx,
    /// Read and write OF.
    Adox,
}

/// AMD SSE4A low-qword bitfield operation selected by EXTRQ or INSERTQ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum X86Sse4aBitfieldKind {
    Extract,
    Insert,
}

// ============================================================================
// OpKind Enum
// ============================================================================

/// Scalar and CSR SMIR operands used to bridge one opaque RISC-V Vector
/// instruction to the shared RVV execution engine.
#[derive(Clone, Debug)]
pub struct RvVectorState {
    pub x_srcs: [VReg; 32],
    pub x_dsts: [VReg; 32],
    pub f_srcs: [VReg; 32],
    pub f_dsts: [VReg; 32],
    pub fcsr_src: VReg,
    pub fcsr_dst: VReg,
    pub vl_src: VReg,
    pub vl_dst: VReg,
    pub vtype_src: VReg,
    pub vtype_dst: VReg,
    pub vstart_src: VReg,
    pub vstart_dst: VReg,
    pub vcsr_src: VReg,
    pub vcsr_dst: VReg,
}

/// A32 data-processing opcode with a register-specified shifter operand.
///
/// The discriminants match the architectural four-bit opcode field.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ArmDpRegShiftKind {
    And = 0b0000,
    Eor = 0b0001,
    Sub = 0b0010,
    Rsb = 0b0011,
    Add = 0b0100,
    Adc = 0b0101,
    Sbc = 0b0110,
    Rsc = 0b0111,
    Tst = 0b1000,
    Teq = 0b1001,
    Cmp = 0b1010,
    Cmn = 0b1011,
    Orr = 0b1100,
    Mov = 0b1101,
    Bic = 0b1110,
    Mvn = 0b1111,
}

impl ArmDpRegShiftKind {
    pub fn from_opcode(opcode: u8) -> Option<Self> {
        Some(match opcode {
            0b0000 => Self::And,
            0b0001 => Self::Eor,
            0b0010 => Self::Sub,
            0b0011 => Self::Rsb,
            0b0100 => Self::Add,
            0b0101 => Self::Adc,
            0b0110 => Self::Sbc,
            0b0111 => Self::Rsc,
            0b1000 => Self::Tst,
            0b1001 => Self::Teq,
            0b1010 => Self::Cmp,
            0b1011 => Self::Cmn,
            0b1100 => Self::Orr,
            0b1101 => Self::Mov,
            0b1110 => Self::Bic,
            0b1111 => Self::Mvn,
            _ => return None,
        })
    }

    pub fn is_logical(self) -> bool {
        matches!(
            self,
            Self::And
                | Self::Eor
                | Self::Tst
                | Self::Teq
                | Self::Orr
                | Self::Mov
                | Self::Bic
                | Self::Mvn
        )
    }

    pub fn reads_carry(self) -> bool {
        matches!(self, Self::Adc | Self::Sbc | Self::Rsc)
    }

    pub fn uses_rn(self) -> bool {
        !matches!(self, Self::Mov | Self::Mvn)
    }

    pub fn writes_result(self) -> bool {
        !matches!(self, Self::Tst | Self::Teq | Self::Cmp | Self::Cmn)
    }
}

#[cfg(test)]
mod tests;
