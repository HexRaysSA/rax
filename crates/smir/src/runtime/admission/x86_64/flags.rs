//! Flags that x86-64 operations use and define, as far as the AArch64 host has
//! to represent them.

pub fn x86_flag_uses(op: &crate::ir::ops::OpKind) -> crate::ir::flags::FlagSet {
    use crate::ir::flags::{FlagSet, FlagState};
    use crate::ir::ops::{OpKind, X86AdxKind};

    match op {
        OpKind::TestCondition { cond, .. }
        | OpKind::SetCC { cond, .. }
        | OpKind::CMove { cond, .. } => FlagState::required_flags(*cond),
        OpKind::Adc { .. } | OpKind::Sbb { .. } | OpKind::Rcl { .. } | OpKind::Rcr { .. } => {
            FlagSet::CF
        }
        OpKind::X86Adx { kind, .. } => match kind {
            X86AdxKind::Adcx => FlagSet::CF,
            X86AdxKind::Adox => FlagSet::OF,
        },
        OpKind::CmcCF => FlagSet::CF,
        _ => FlagSet::EMPTY,
    }
}

pub fn x86_flag_defs(op: &crate::ir::ops::OpKind) -> crate::ir::flags::FlagSet {
    use crate::ir::flags::FlagSet;
    use crate::ir::ops::{OpKind, X86WaitPkgOp};

    match op {
        OpKind::Add { flags, .. }
        | OpKind::Sub { flags, .. }
        | OpKind::Adc { flags, .. }
        | OpKind::Sbb { flags, .. }
        | OpKind::Neg { flags, .. }
        | OpKind::Inc { flags, .. }
        | OpKind::Dec { flags, .. }
        | OpKind::MulU { flags, .. }
        | OpKind::MulS { flags, .. }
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
        | OpKind::Rcl { flags, .. }
        | OpKind::Rcr { flags, .. }
        | OpKind::Bsf { flags, .. }
        | OpKind::Bsr { flags, .. }
        | OpKind::Bextr { flags, .. }
        | OpKind::Bzhi { flags, .. }
        | OpKind::X86Bls { flags, .. }
        | OpKind::X86Tbm { flags, .. }
        | OpKind::X86Adx { flags, .. }
        | OpKind::X86Count { flags, .. } => flags.as_set(),
        OpKind::Cmp { .. }
        | OpKind::Test { .. }
        | OpKind::AtomicCmpXadd { .. }
        | OpKind::X86XTest => FlagSet::ALL_X86,
        OpKind::X86Random { .. } => FlagSet::ALL_X86,
        OpKind::X86WaitPkg(X86WaitPkgOp::Umwait { .. } | X86WaitPkgOp::Tpause { .. }) => {
            FlagSet::ALL_X86
        }
        OpKind::Bt { .. }
        | OpKind::Bts { .. }
        | OpKind::Btr { .. }
        | OpKind::Btc { .. }
        | OpKind::SetCF { .. }
        | OpKind::CmcCF => FlagSet::CF,
        _ => FlagSet::EMPTY,
    }
}
