//! NZCV in host flags.
//!
//! An operation that sets NZCV leaves it in RFLAGS. The next operations test it
//! there as long as they do not change RFLAGS themselves. The slot in the guest
//! state is written before RFLAGS changes, and only if NZCV is still needed and a
//! repeated comparison cannot give it, see [`flag_plan`](super::flag_plan).

use crate::ir::types::{Condition, DispSize, OpWidth, VReg};
use crate::lower::LowerError;
use crate::lower::regalloc::PhysReg;
use crate::lower::x86_64::{BitTestRegOp, X86Cond};

use super::flag_plan::{EdgeStore, KnownFlags};
use super::flag_sources::FlagSource;
use super::region::Fused;
use super::{
    A64_NZCV_OFFSET, ACC, Aarch64X86_64Lowerer, B0, HI, NZCV_C, NZCV_N, NZCV_V, NZCV_Z, RHS, STATE,
};

/// How RFLAGS represents NZCV. N, Z and V are SF, ZF and OF, except after a
/// floating-point comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FlagForm {
    /// CF is C, as after an addition. Logical instructions clear CF and OF, as
    /// their AArch64 counterparts clear C and V.
    Carry,
    /// CF is the complement of C, as after a subtraction.
    Borrow,
    /// The result of `UCOMIS first, second` for a comparison of `first` with
    /// `second`.
    Float,
    /// The result of `UCOMIS second, first` for a comparison of `first` with
    /// `second`.
    FloatSwapped,
}

/// NZCV in RFLAGS.
#[derive(Clone, Copy, Debug)]
pub(super) struct HostNzcv {
    form: FlagForm,
    /// Whether the slot in the guest state also holds this NZCV.
    stored: bool,
}

/// A condition on RFLAGS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum HostCondition {
    Always,
    One(X86Cond),
    Both(X86Cond, X86Cond),
    Either(X86Cond, X86Cond),
}

impl HostCondition {
    /// The condition that holds if this one does not. This one is not `Always`.
    pub(super) fn invert(self) -> Self {
        match self {
            Self::Always => unreachable!("an unconditional test is resolved first"),
            Self::One(cond) => Self::One(cond.invert()),
            Self::Both(a, b) => Self::Either(a.invert(), b.invert()),
            Self::Either(a, b) => Self::Both(a.invert(), b.invert()),
        }
    }
}

/// The x86 condition for `cond` on flags of `form`. `None` means that no single
/// instruction tests it.
pub(super) fn host_condition(cond: Condition, form: FlagForm) -> Option<HostCondition> {
    use HostCondition::{Both, Either, One};
    use X86Cond as X;
    Some(match (form, cond) {
        (_, Condition::Always) => HostCondition::Always,
        (_, Condition::Parity | Condition::NoParity) => return None,

        (FlagForm::Float, Condition::Eq) => Both(X::E, X::Np),
        (FlagForm::Float, Condition::Ne) => Either(X::Ne, X::P),
        (FlagForm::Float, Condition::Sge) => One(X::Ae),
        (FlagForm::Float, Condition::Slt) => One(X::B),
        (FlagForm::Float, Condition::Sgt) => One(X::A),
        (FlagForm::Float, Condition::Sle) => One(X::Be),
        (FlagForm::Float | FlagForm::FloatSwapped, Condition::Overflow) => One(X::P),
        (FlagForm::Float | FlagForm::FloatSwapped, Condition::NoOverflow) => One(X::Np),
        (FlagForm::FloatSwapped, Condition::Eq) => Both(X::E, X::Np),
        (FlagForm::FloatSwapped, Condition::Ne) => Either(X::Ne, X::P),
        (FlagForm::FloatSwapped, Condition::Ugt) => One(X::B),
        (FlagForm::FloatSwapped, Condition::Ule) => One(X::Ae),
        (FlagForm::FloatSwapped, Condition::Uge | Condition::Positive) => One(X::Be),
        (FlagForm::FloatSwapped, Condition::Ult | Condition::Negative) => One(X::A),
        (FlagForm::Float | FlagForm::FloatSwapped, _) => return None,

        (FlagForm::Carry, Condition::Uge) => One(X::B),
        (FlagForm::Carry, Condition::Ult) => One(X::Ae),
        (FlagForm::Carry, Condition::Ugt) => Both(X::B, X::Ne),
        (FlagForm::Carry, Condition::Ule) => Either(X::Ae, X::E),
        (FlagForm::Carry | FlagForm::Borrow, _) => One(X86Cond::from_condition(cond)),
    })
}

/// Whether a floating-point comparison for `cond` has to exchange its operands.
fn prefers_swapped(cond: Condition) -> bool {
    matches!(
        cond,
        Condition::Ugt
            | Condition::Ule
            | Condition::Uge
            | Condition::Ult
            | Condition::Negative
            | Condition::Positive
    )
}

/// Whether `cond` holds for the NZCV value `nzcv`, with N in bit 3.
pub(super) fn condition_holds(cond: Condition, nzcv: u8) -> bool {
    let [v, c, z, n] = [0, 1, 2, 3].map(|bit| nzcv >> bit & 1 != 0);
    match cond {
        Condition::Eq => z,
        Condition::Ne => !z,
        Condition::Uge => c,
        Condition::Ult => !c,
        Condition::Negative => n,
        Condition::Positive => !n,
        Condition::Overflow => v,
        Condition::NoOverflow => !v,
        Condition::Ugt => c && !z,
        Condition::Ule => !c || z,
        Condition::Sge => n == v,
        Condition::Slt => n != v,
        Condition::Sgt => !z && n == v,
        Condition::Sle => z || n != v,
        Condition::Always => true,
        Condition::Parity | Condition::NoParity => false,
    }
}

impl Aarch64X86_64Lowerer {
    /// Record that the instruction just emitted leaves NZCV in RFLAGS.
    pub(super) fn set_host_nzcv(&mut self, form: FlagForm) {
        self.host_nzcv = Some(HostNzcv {
            form,
            stored: false,
        });
    }

    /// NZCV was written to its slot, and RFLAGS does not hold it.
    pub(super) fn set_stored_nzcv(&mut self) {
        self.host_nzcv = None;
    }

    /// Whether RFLAGS holds NZCV.
    pub(super) fn holds_host_nzcv(&self) -> bool {
        self.host_nzcv.is_some()
    }

    /// Let the next instructions change RFLAGS. If NZCV is still needed, it is in
    /// its slot.
    pub(super) fn forget_host_nzcv(&mut self) {
        self.host_nzcv = None;
    }

    pub(super) fn host_nzcv_form(&self) -> Option<FlagForm> {
        self.host_nzcv.map(|flags| flags.form)
    }

    /// Whether NZCV as it is now is needed after the current operation.
    fn nzcv_needed_after(&self) -> bool {
        self.nzcv_needed_before(self.operation + 1)
    }

    /// Whether the slot has to hold NZCV as it is before `operation`, for this
    /// operation or a later one.
    pub(super) fn nzcv_needed_before(&self, operation: usize) -> bool {
        let flags = self.region.flags.blocks.get(&self.block);
        flags.is_none_or(|flags| flags.stored_before(operation))
    }

    /// What gives NZCV in front of the current operation if the slot may lack it.
    fn known_flags(&self) -> Option<&KnownFlags> {
        let flags = self.region.flags.blocks.get(&self.block)?;
        flags.known_before(self.operation)
    }

    /// Whether RFLAGS can be given up before the terminator, which is the current
    /// operation.
    pub(super) fn ends_without_nzcv(&self) -> bool {
        let flags = self.region.flags.blocks.get(&self.block);
        flags.is_some_and(|flags| !flags.is_used_at_end())
    }

    /// Whether the slot may lack NZCV as it is before the current operation.
    pub(super) fn lacks_stored_nzcv(&self) -> bool {
        match self.host_nzcv {
            Some(flags) => !flags.stored,
            None => self.known_flags().is_some(),
        }
    }

    /// Whether code that runs rarely can find NZCV at the current operation although
    /// neither RFLAGS nor the slot has it.
    pub(super) fn can_compare_again(&self) -> bool {
        self.known_flags().is_some()
    }

    /// Repeat the comparison from before the current operation if neither RFLAGS nor the
    /// slot has NZCV. Uses `ACC` and `RHS`.
    fn restore_host_nzcv(&mut self) -> Result<(), LowerError> {
        if self.host_nzcv.is_some() {
            return Ok(());
        }
        let source = match self.known_flags() {
            Some(KnownFlags::Comparison(source)) => source.clone(),
            Some(KnownFlags::Marked(_)) => {
                return Err(LowerError::Internal(
                    "AArch64 operation tests NZCV that a marker stands for".into(),
                ));
            }
            None => return Ok(()),
        };
        let form = self.emit_flag_source(&source)?;
        self.set_host_nzcv(form);
        Ok(())
    }

    /// Write NZCV to its slot unless it is there, also if RFLAGS has lost it. Changes
    /// `ACC`, `RHS` and RFLAGS.
    pub(super) fn complete_stored_nzcv(&mut self) -> Result<(), LowerError> {
        if self.host_nzcv.is_none()
            && let Some(KnownFlags::Marked(sources)) = self.known_flags()
        {
            let sources = sources.clone();
            return self.emit_replace_marker(&sources);
        }
        self.restore_host_nzcv()?;
        self.store_host_nzcv();
        Ok(())
    }

    /// Replace the marker in the slot, if it has one, by NZCV from its comparison, which
    /// is one of `sources`. Changes `ACC`, `RHS` and RFLAGS.
    fn emit_replace_marker(&mut self, sources: &[FlagSource]) -> Result<(), LowerError> {
        let mut ends = Vec::with_capacity(sources.len());
        for (index, source) in sources.iter().enumerate() {
            let other = self.emit_test_marker(index);
            let form = self.emit_flag_source(source)?;
            self.emit_store_host_flags(form);
            ends.push(self.emit_jmp_placeholder());
            self.patch_rel32_to_current(other)?;
        }
        self.patch_all_to_current(&ends)
    }

    /// Store what an edge to another block has to. Changes `ACC`, `RHS` and RFLAGS for
    /// NZCV and nothing for a marker.
    pub(super) fn emit_edge_store(&mut self, store: EdgeStore) -> Result<(), LowerError> {
        match store {
            EdgeStore::Nothing => {}
            EdgeStore::Nzcv => self.complete_stored_nzcv()?,
            EdgeStore::Marker(index) => self.emit_store_marker(index),
        }
        Ok(())
    }

    /// Give the slot the NZCV from before the current operation, whose code publishes
    /// the guest state here. Changes `ACC`, `RHS` and RFLAGS.
    pub(super) fn publish_nzcv_before_exit(&mut self) -> Result<(), LowerError> {
        if !self.nzcv_needed_before(self.operation) && !self.can_compare_again() {
            return Err(LowerError::Internal(
                "AArch64 operation leaves without NZCV".into(),
            ));
        }
        self.complete_stored_nzcv()
    }

    /// Prepare for an operation that changes RFLAGS: store NZCV if it is needed
    /// by this or a later operation. The scratch registers must be free.
    pub(super) fn release_host_flags(&mut self) {
        if self.nzcv_needed_before(self.operation) {
            self.store_host_nzcv();
        }
        self.host_nzcv = None;
    }

    /// Write NZCV to its slot unless it is there. Changes `ACC`, `RHS` and
    /// RFLAGS.
    pub(super) fn store_host_nzcv(&mut self) {
        let Some(HostNzcv {
            form,
            stored: false,
        }) = self.host_nzcv
        else {
            return;
        };
        match form {
            FlagForm::Carry | FlagForm::Borrow if self.host.lahf => {
                self.emit_store_host_flags(form);
            }
            FlagForm::Carry | FlagForm::Borrow => self.emit_store_flags_by_setcc(form),
            FlagForm::Float | FlagForm::FloatSwapped => {
                // The operand of UCOMIS that is greater leaves CF clear.
                let (above, below) = match form {
                    FlagForm::Float => (NZCV_C, NZCV_N),
                    _ => (NZCV_N, NZCV_C),
                };
                let above = self.nzcv_slot_value(above);
                let others = [
                    (X86Cond::B, below),
                    (X86Cond::E, NZCV_Z | NZCV_C),
                    (X86Cond::P, NZCV_C | NZCV_V),
                ]
                .map(|(cond, value)| (cond, self.nzcv_slot_value(value)));
                let mut e = self.asm();
                e.emit_mov_ri(ACC, above, OpWidth::W32);
                for (cond, value) in others {
                    e.emit_mov_ri(RHS, value, OpWidth::W32);
                    e.emit_cmovcc(cond, ACC, RHS, OpWidth::W32);
                }
                e.emit_mov_mr(STATE, A64_NZCV_OFFSET, ACC, OpWidth::W32);
                // Only MOV and CMOV ran, so RFLAGS still holds the comparison.
                self.host_nzcv = Some(HostNzcv { form, stored: true });
                return;
            }
        }
        self.host_nzcv = None;
    }

    /// Store NZCV without LAHF, which the first x86-64 processors lack. The slot
    /// has the architectural form then.
    fn emit_store_flags_by_setcc(&mut self, form: FlagForm) {
        let carry = match form {
            FlagForm::Borrow => X86Cond::Ae,
            _ => X86Cond::B,
        };
        let mut e = self.asm();
        for (cond, register) in [
            (X86Cond::S, ACC),
            (X86Cond::E, RHS),
            (carry, HI),
            (X86Cond::O, B0),
        ] {
            e.emit_setcc(cond, register);
        }
        for (register, bit) in [(ACC, 31), (RHS, 30), (HI, 29), (B0, 28)] {
            e.emit_movzx(register, register, OpWidth::W8, OpWidth::W32);
            e.emit_shl_ri(register, bit, OpWidth::W32);
        }
        for register in [RHS, HI, B0] {
            e.emit_or_rr(ACC, register, OpWidth::W32);
        }
        e.emit_mov_mr(STATE, A64_NZCV_OFFSET, ACC, OpWidth::W32);
    }

    /// Copy the flags to `EAX` so that a cold path can store NZCV after RFLAGS
    /// has changed. Returns the form that [`Self::emit_store_captured_flags`] has
    /// to store. The slot is current otherwise.
    pub(super) fn postpone_nzcv_store(&mut self) -> Option<FlagForm> {
        match self.host_nzcv {
            Some(HostNzcv {
                form: form @ (FlagForm::Carry | FlagForm::Borrow),
                stored: false,
            }) if self.host.lahf => {
                self.emit_capture_flags();
                Some(form)
            }
            _ => {
                self.store_host_nzcv();
                None
            }
        }
    }

    /// Produce a condition on RFLAGS that holds if `cond` holds for NZCV. Uses
    /// `ACC` and `RHS` unless RFLAGS holds NZCV.
    pub(super) fn emit_condition(&mut self, cond: Condition) -> Result<HostCondition, LowerError> {
        if cond == Condition::Always {
            return Ok(HostCondition::Always);
        }
        self.restore_host_nzcv()?;
        if let Some(flags) = self.host_nzcv {
            if let Some(found) = host_condition(cond, flags.form) {
                return Ok(found);
            }
            self.store_host_nzcv();
            self.host_nzcv = None;
        }
        if matches!(cond, Condition::Parity | Condition::NoParity) {
            return Err(LowerError::UnsupportedOp {
                op: format!("AArch64 condition {cond:?}"),
            });
        }
        if let Some(host) = self.emit_test_nzcv_bit(cond) {
            return Ok(HostCondition::One(host));
        }
        if self.captures_nzcv() {
            let form = self.emit_load_host_flags();
            self.host_nzcv = Some(HostNzcv { form, stored: true });
            if let Some(found) = host_condition(cond, form) {
                return Ok(found);
            }
        }
        // One bit for each value of NZCV, selected by NZCV itself.
        let table = (0..16)
            .filter(|&nzcv| condition_holds(cond, nzcv))
            .fold(0, |table, nzcv| table | 1i64 << nzcv);
        let mut e = self.asm();
        e.emit_mov_rm(RHS, STATE, A64_NZCV_OFFSET, OpWidth::W32);
        e.emit_shr_ri(RHS, 28, OpWidth::W32);
        e.emit_mov_ri(ACC, table, OpWidth::W32);
        e.emit_bit_test_rr(BitTestRegOp::Test, ACC, RHS, OpWidth::W32);
        Ok(HostCondition::One(X86Cond::B))
    }

    /// Set `dst` to 1 if `condition` holds and to 0 otherwise. RFLAGS keeps its
    /// value. Uses `RHS` for a compound condition.
    pub(super) fn emit_condition_value(&mut self, condition: HostCondition, dst: PhysReg) {
        let mut e = self.asm();
        match condition {
            HostCondition::Always => e.emit_mov_ri(dst, 1, OpWidth::W32),
            HostCondition::One(cond) => {
                e.emit_setcc(cond, dst);
                e.emit_movzx(dst, dst, OpWidth::W8, OpWidth::W32);
            }
            HostCondition::Both(a, b) => {
                e.emit_mov_ri(RHS, 0, OpWidth::W32);
                e.emit_setcc(a, dst);
                e.emit_movzx(dst, dst, OpWidth::W8, OpWidth::W32);
                e.emit_cmovcc(b.invert(), dst, RHS, OpWidth::W32);
            }
            HostCondition::Either(a, b) => {
                e.emit_mov_ri(RHS, 1, OpWidth::W32);
                e.emit_setcc(a, dst);
                e.emit_movzx(dst, dst, OpWidth::W8, OpWidth::W32);
                e.emit_cmovcc(b, dst, RHS, OpWidth::W32);
            }
        }
    }

    /// Replace `dst` by `src` if any of `conditions` holds. RFLAGS keeps its value.
    pub(super) fn emit_conditional_move(
        &mut self,
        conditions: &[X86Cond],
        dst: PhysReg,
        src: PhysReg,
        width: OpWidth,
    ) {
        for &condition in conditions {
            self.asm().emit_cmovcc(condition, dst, src, width);
        }
    }

    /// The jumps, still without targets, that are taken if `condition` holds.
    pub(super) fn emit_jump_if(
        &mut self,
        condition: HostCondition,
    ) -> Result<Vec<usize>, LowerError> {
        Ok(match condition {
            HostCondition::Always => vec![self.emit_jmp_placeholder()],
            HostCondition::One(cond) => vec![self.emit_jcc_placeholder(cond)],
            HostCondition::Either(a, b) => {
                vec![self.emit_jcc_placeholder(a), self.emit_jcc_placeholder(b)]
            }
            HostCondition::Both(a, b) => {
                let skip = self.emit_jcc_placeholder(a.invert());
                let jump = self.emit_jcc_placeholder(b);
                self.patch_rel32_to_current(skip)?;
                vec![jump]
            }
        })
    }

    /// The jumps that are taken if `condition` does not hold.
    pub(super) fn emit_jump_unless(
        &mut self,
        condition: HostCondition,
    ) -> Result<Vec<usize>, LowerError> {
        if condition == HostCondition::Always {
            return Ok(Vec::new());
        }
        self.emit_jump_if(condition.invert())
    }

    /// Test a register against a mask for a temporary that is only compared with
    /// zero. The condition holds if the temporary is not zero. Changes RFLAGS.
    pub(super) fn emit_bits_test(
        &mut self,
        source: VReg,
        mask: u64,
        width: OpWidth,
    ) -> Result<HostCondition, LowerError> {
        let source = self.read_gpr(source, ACC)?;
        if mask.count_ones() == 1 && mask > u64::from(u8::MAX) {
            let bit = mask.trailing_zeros() as u8;
            let width = if bit < 32 { OpWidth::W32 } else { width };
            self.asm()
                .emit_bit_test_ri(BitTestRegOp::Test, source, bit, width);
            return Ok(HostCondition::One(X86Cond::B));
        }
        if mask == u64::from(u32::MAX) {
            self.asm().emit_test_rr(source, source, OpWidth::W32);
        } else if mask == u64::MAX {
            self.asm().emit_test_rr(source, source, OpWidth::W64);
        } else if mask <= i32::MAX as u64 {
            self.asm().emit_test_ri(source, mask as i64, OpWidth::W32);
        } else {
            self.emit_mov_imm(RHS, mask as i64, OpWidth::W64);
            self.asm().emit_test_rr(source, RHS, OpWidth::W64);
        }
        Ok(HostCondition::One(X86Cond::Ne))
    }

    /// The condition of a `CondBranch` on `cond`.
    pub(super) fn emit_branch_condition(
        &mut self,
        cond: VReg,
    ) -> Result<HostCondition, LowerError> {
        match self.fused_value(cond) {
            Some(Fused::Condition(condition)) => self.emit_condition(condition),
            Some(Fused::Bits {
                source,
                mask,
                width,
            }) => {
                self.release_host_flags();
                self.emit_bits_test(source, mask, width)
            }
            Some(Fused::Difference { source, value }) => {
                self.release_host_flags();
                let source = self.read_gpr(source, ACC)?;
                if i32::try_from(value).is_ok() {
                    self.asm().emit_cmp_ri(source, value, OpWidth::W64);
                } else {
                    self.emit_mov_imm(RHS, value, OpWidth::W64);
                    self.asm().emit_cmp_rr(source, RHS, OpWidth::W64);
                }
                Ok(HostCondition::One(X86Cond::Ne))
            }
            Some(Fused::Constant(_) | Fused::Splat(_)) | None => {
                self.release_host_flags();
                let source = self.read_gpr(cond, ACC)?;
                self.asm().emit_test_rr(source, source, OpWidth::W64);
                Ok(HostCondition::One(X86Cond::Ne))
            }
        }
    }

    pub(super) fn fused_value(&self, vreg: VReg) -> Option<Fused> {
        let VReg::Virtual(id) = vreg else {
            return None;
        };
        self.block_plan()?.fused.get(&id).copied()
    }

    /// Whether a floating-point comparison has to exchange its operands, so that
    /// one x86 condition stands for the one that is tested next.
    pub(super) fn swap_float_comparison(&self) -> bool {
        self.next_condition.is_some_and(prefers_swapped)
    }

    /// Prepare for an operation that adds or subtracts the carry. Unless it
    /// `replaces` NZCV, the slot must hold it afterwards. Changes `ACC` and
    /// `RHS`, so the operands are loaded later.
    pub(super) fn prepare_carry(&mut self, replaces: bool) {
        let usable = matches!(
            self.host_nzcv_form(),
            Some(FlagForm::Carry | FlagForm::Borrow)
        );
        if !usable || (!replaces && self.nzcv_needed_after()) {
            self.store_host_nzcv();
            self.host_nzcv = None;
        }
    }

    /// Set CF to C, or to its complement, after [`Self::prepare_carry`]. Uses no
    /// register.
    pub(super) fn emit_carry_to_host(&mut self, complement: bool) {
        let inverted = match self.host_nzcv_form() {
            Some(form) => form == FlagForm::Borrow,
            None => self.emit_load_carry(),
        };
        if inverted != complement {
            self.asm().emit_cmc();
        }
        self.host_nzcv = None;
    }
}
