//! Exact operand-free x86 feature guards used by native admission and emission.

use super::{OpKind, SmirOp};

impl SmirOp {
    /// An APX guard has no instruction encoding hint.
    pub fn is_x86_apx_guard(&self) -> bool {
        matches!(self.kind, OpKind::X86RequireApx) && self.x86_hint.is_none()
    }

    /// A TBM guard has no instruction encoding hint.
    pub fn is_x86_tbm_guard(&self) -> bool {
        matches!(self.kind, OpKind::X86RequireTbm) && self.x86_hint.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ops::X86OpHint;
    use crate::ir::types::OpId;

    #[test]
    fn feature_guards_are_distinct_and_reject_encoding_hints() {
        let mut apx = SmirOp::new(OpId(0), 0x1000, OpKind::X86RequireApx);
        let mut tbm = SmirOp::new(OpId(1), 0x1004, OpKind::X86RequireTbm);

        assert!(apx.is_x86_apx_guard());
        assert!(!apx.is_x86_tbm_guard());
        assert!(tbm.is_x86_tbm_guard());
        assert!(!tbm.is_x86_apx_guard());

        apx.x86_hint = Some(X86OpHint::RexByteReg);
        tbm.x86_hint = Some(X86OpHint::RexByteReg);

        assert!(!apx.is_x86_apx_guard());
        assert!(!tbm.is_x86_tbm_guard());
    }
}
