//! Data-processing instructions.
//!
//! A32 and A64 define the flags of additions and subtractions alike, so
//! those map directly. A flag-setting logical instruction of A32 keeps V and
//! takes C from the shifter, while ANDS of A64 clears both; the difference
//! is repaired only for flags that are still live.

use super::asm::{
    AddImmediate, Bitfield, LogicalImmediate, Plain, Reg, Shift, Shifted, System, ZR,
    add_immediate, logical_immediate,
};
use super::{Class, Emitter, T0, T1, T2, T3, T4, T5};
use crate::lower::cross::arm::aarch32::region::op::{
    AluKind, Dest, Insn, Op, Operand2, ShiftKind, Value, flags,
};
use rax_model_arm::decoder::Condition;

/// Where a live shifter carry comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Carry {
    /// C is dead.
    Dead,
    Unchanged,
    Const(bool),
    /// Bit `bit` of a 64-bit host register.
    Bit {
        register: Reg,
        bit: u32,
    },
    /// The same, unless `amount` is zero, which leaves C unchanged.
    BitUnlessZero {
        register: Reg,
        bit: u32,
        amount: Reg,
    },
}

impl Carry {
    /// Whether the old value of C can be the new one.
    fn needs_old(self) -> bool {
        matches!(self, Carry::Unchanged | Carry::BitUnlessZero { .. })
    }
}

/// A second source in the form the shifted-register instructions take.
pub(super) struct Source {
    pub register: Reg,
    pub shift: Shift,
    pub amount: u8,
}

impl From<Reg> for Source {
    fn from(register: Reg) -> Self {
        Source {
            register,
            shift: Shift::Lsl,
            amount: 0,
        }
    }
}

impl Emitter {
    pub(super) fn alu(&mut self, insn: &Insn, live: u8) -> Option<Class> {
        match insn.op {
            Op::Alu {
                kind,
                dest,
                rn,
                operand2,
                flags,
            } => self.data_processing(kind, dest, rn, operand2, if flags { live } else { 0 }),
            Op::MoveTop { rd, value } => self.asm.movk_high(rd, value),
            _ => return None,
        }
        Some(Class::Native)
    }

    /// `live` are the flags the instruction has to set.
    pub(super) fn data_processing(
        &mut self,
        kind: AluKind,
        dest: Dest,
        rn: Value,
        operand2: Operand2,
        live: u8,
    ) {
        let rd = match dest {
            Dest::None if live == 0 => return,
            Dest::None => ZR,
            Dest::Reg(rd) => rd,
            Dest::Pc(_) => T1,
        };
        if !kind.is_logical() {
            self.arithmetic(kind, rd, rn, operand2, live != 0);
        } else if live == 0 {
            self.logical(kind, rd, rn, operand2);
        } else {
            self.logical_flags(kind, rd, rn, operand2, live);
        }
        if let Dest::Pc(write) = dest {
            self.leave_to_value(write);
        }
    }

    fn arithmetic(&mut self, kind: AluKind, rd: Reg, rn: Value, operand2: Operand2, sets: bool) {
        let rn = self.read(rn, T5);
        match kind {
            AluKind::Add | AluKind::Sub => {
                let subtract = kind == AluKind::Sub;
                if let Operand2::Const { value, .. } = operand2
                    && self.add_or_subtract_constant(subtract, sets, rd, rn, value)
                {
                    return;
                }
                let op = match (subtract, sets) {
                    (false, false) => Shifted::Add,
                    (false, true) => Shifted::Adds,
                    (true, false) => Shifted::Sub,
                    (true, true) => Shifted::Subs,
                };
                let source = self.shifted_source(operand2, false);
                self.asm
                    .shifted(op, rd, rn, source.register, source.shift, source.amount);
            }
            AluKind::Rsb => {
                let source = self.flexible_operand(operand2);
                let op = if sets { Shifted::Subs } else { Shifted::Sub };
                self.asm.rrr(op, rd, source, rn);
            }
            _ => {
                let source = self.flexible_operand(operand2);
                let (op, first, second) = match (kind, sets) {
                    (AluKind::Adc, false) => (Plain::Adc, rn, source),
                    (AluKind::Adc, true) => (Plain::Adcs, rn, source),
                    (AluKind::Sbc, false) => (Plain::Sbc, rn, source),
                    (AluKind::Sbc, true) => (Plain::Sbcs, rn, source),
                    (_, false) => (Plain::Sbc, source, rn),
                    (_, true) => (Plain::Sbcs, source, rn),
                };
                self.asm.plain(op, rd, first, second);
            }
        }
    }

    /// Uses an immediate form if there is one. Negating the constant keeps
    /// the carry and overflow for every value but 0 and 0x8000_0000, and
    /// neither of those reaches the negated form.
    fn add_or_subtract_constant(
        &mut self,
        subtract: bool,
        sets: bool,
        rd: Reg,
        rn: Reg,
        value: u32,
    ) -> bool {
        let (subtract, field) = if let Some(field) = add_immediate(value) {
            (subtract, field)
        } else if let Some(field) = add_immediate(value.wrapping_neg()) {
            (!subtract, field)
        } else {
            return false;
        };
        let op = match (subtract, sets) {
            (false, false) => AddImmediate::Add,
            (false, true) => AddImmediate::Adds,
            (true, false) => AddImmediate::Sub,
            (true, true) => AddImmediate::Subs,
        };
        self.asm.add_immediate(op, rd, rn, field);
        true
    }

    /// A logical operation that leaves the flags alone.
    fn logical(&mut self, kind: AluKind, rd: Reg, rn: Value, operand2: Operand2) {
        if let Operand2::Const { value, .. } = operand2 {
            match kind {
                AluKind::Mov => return self.asm.constant(rd, value),
                AluKind::Mvn => return self.asm.constant(rd, !value),
                _ => {}
            }
            let (op, value) = match kind {
                AluKind::And => (LogicalImmediate::And, value),
                AluKind::Bic => (LogicalImmediate::And, !value),
                AluKind::Eor => (LogicalImmediate::Eor, value),
                AluKind::Orn => (LogicalImmediate::Orr, !value),
                _ => (LogicalImmediate::Orr, value),
            };
            if let Some(field) = logical_immediate(value) {
                let rn = self.read(rn, T5);
                self.asm.logical_immediate(op, rd, rn, field);
                return;
            }
        }
        if kind == AluKind::Mov {
            self.operand_into(operand2, rd);
            return;
        }
        let rn = if kind == AluKind::Mvn {
            ZR
        } else {
            self.read(rn, T5)
        };
        let op = match kind {
            AluKind::And => Shifted::And,
            AluKind::Bic => Shifted::Bic,
            AluKind::Eor => Shifted::Eor,
            AluKind::Orn | AluKind::Mvn => Shifted::Orn,
            _ => Shifted::Orr,
        };
        let source = self.shifted_source(operand2, true);
        self.asm
            .shifted(op, rd, rn, source.register, source.shift, source.amount);
    }

    /// A logical operation that sets the flags of `live`.
    fn logical_flags(&mut self, kind: AluKind, rd: Reg, rn: Value, operand2: Operand2, live: u8) {
        let (operand2, carry) = self.shifter_carry(rd, operand2, live);
        if live & flags::V != 0 || carry.needs_old() {
            self.asm.mrs(T3, System::Nzcv);
        }
        self.logical_nz(kind, rd, rn, operand2);
        if self.features.flagm {
            self.restore_flags_by_rotation(live, carry);
        } else {
            self.restore_flags_by_merge(live, carry);
        }
    }

    /// Computes the result with N and Z. C and V become 0 or keep their
    /// value from this instruction's ANDS.
    fn logical_nz(&mut self, kind: AluKind, rd: Reg, rn: Value, operand2: Operand2) {
        let direct = match kind {
            AluKind::And => Some(Shifted::Ands),
            AluKind::Bic => Some(Shifted::Bics),
            _ => None,
        };
        if let Some(op) = direct {
            let rn = self.read(rn, T5);
            if let Operand2::Const { value, .. } = operand2 {
                let value = if op == Shifted::Bics { !value } else { value };
                if let Some(field) = logical_immediate(value) {
                    self.asm
                        .logical_immediate(LogicalImmediate::Ands, rd, rn, field);
                    return;
                }
            }
            let source = self.shifted_source(operand2, true);
            self.asm
                .shifted(op, rd, rn, source.register, source.shift, source.amount);
            return;
        }
        if let (AluKind::Mov, Operand2::Reg(rm)) = (kind, operand2) {
            self.asm.rrr(Shifted::Ands, rd, rm, rm);
            return;
        }
        // TEQ has no destination, but the flags need the result.
        let result = if rd == ZR { T5 } else { rd };
        self.logical(kind, result, rn, operand2);
        self.asm.rrr(Shifted::Ands, ZR, result, result);
    }

    /// Finds the shifter carry if it is live. A shift by a register is
    /// computed here, because its carry needs a wider shift; the returned
    /// operand is then its result.
    fn shifter_carry(&mut self, rd: Reg, operand2: Operand2, live: u8) -> (Operand2, Carry) {
        if live & flags::C == 0 {
            return (operand2, Carry::Dead);
        }
        let (rm, bit) = match operand2 {
            Operand2::Const {
                carry: Some(carry), ..
            } => return (operand2, Carry::Const(carry)),
            Operand2::Const { carry: None, .. } | Operand2::Reg(_) => {
                return (operand2, Carry::Unchanged);
            }
            Operand2::ShiftReg { rm, kind, rs } => {
                let carry = self.shift_with_carry(rm, kind, rs);
                return (Operand2::Reg(T2), carry);
            }
            Operand2::Rrx { rm } => (rm, 0),
            Operand2::Shift {
                rm,
                kind: ShiftKind::Lsl,
                amount,
            } => (rm, 32 - u32::from(amount)),
            Operand2::Shift { rm, amount, .. } => (rm, u32::from(amount) - 1),
        };
        // The result can overwrite the source of the carry.
        let register = if rd == rm {
            self.asm.mov(T4, rm);
            T4
        } else {
            rm
        };
        (operand2, Carry::Bit { register, bit })
    }

    /// Shifts by the low byte of `rs` with the result in [`T2`]. The carry is
    /// the bit next to the result in a 64-bit shift that starts with the old
    /// carry there, which is also right for amounts of zero and above 32.
    fn shift_with_carry(&mut self, rm: Reg, kind: ShiftKind, rs: Reg) -> Carry {
        let byte = logical_immediate(0xff).expect("a run of ones");
        self.asm
            .logical_immediate(LogicalImmediate::And, T0, rs, byte);
        if kind == ShiftKind::Ror {
            self.asm.plain(Plain::Rorv, T2, rm, rs);
            return Carry::BitUnlessZero {
                register: T2,
                bit: 31,
                amount: T0,
            };
        }
        // Amounts of 64 and more act like 63.
        self.asm.add_immediate(AddImmediate::Sub, T2, T0, 64);
        self.asm.shifted(Shifted::Orn, T0, T0, T2, Shift::Asr, 31);
        self.asm.cset(T2, Condition::CS);
        if kind == ShiftKind::Lsl {
            self.asm.shifted_x(Shifted::Orr, T4, rm, T2, Shift::Lsl, 32);
            self.asm.plain(Plain::LslvX, T4, T4, T0);
            self.asm.mov(T2, T4);
            return Carry::Bit {
                register: T4,
                bit: 32,
            };
        }
        let (source, op) = if kind == ShiftKind::Asr {
            self.asm.sxtw(T4, rm);
            (T4, Plain::AsrvX)
        } else {
            (rm, Plain::LsrvX)
        };
        self.asm
            .shifted_x(Shifted::Orr, T4, T2, source, Shift::Lsl, 1);
        self.asm.plain(op, T4, T4, T0);
        self.asm.lsr_x(T2, T4, 1);
        Carry::Bit {
            register: T4,
            bit: 0,
        }
    }

    /// Corrects C and V after an ANDS, which cleared them, with FEAT_FlagM.
    fn restore_flags_by_rotation(&mut self, live: u8, carry: Carry) {
        let mut old = live & flags::V;
        if carry.needs_old() {
            old |= flags::C;
        }
        if old != 0 {
            self.asm.rmif(T3, 28, old);
        }
        let set = |bit: u32| (bit.wrapping_sub(1)) & 63;
        match carry {
            Carry::Dead | Carry::Unchanged | Carry::Const(false) => {}
            Carry::Const(true) => self.asm.cfinv(),
            Carry::Bit { register, bit } => self.asm.rmif(register, set(bit), flags::C),
            Carry::BitUnlessZero {
                register,
                bit,
                amount,
            } => {
                let zero = self.asm.new_label();
                self.asm.cbz(amount, zero);
                self.asm.rmif(register, set(bit), flags::C);
                self.asm.bind(zero);
            }
        }
    }

    /// The same without FEAT_FlagM: builds the flags in a register.
    fn restore_flags_by_merge(&mut self, live: u8, carry: Carry) {
        const C_BIT: u32 = 29;
        const V_BIT: u32 = 28;
        if live & flags::V == 0 && matches!(carry, Carry::Dead | Carry::Const(false)) {
            return;
        }
        // The amount of a register shift is in T0.
        const MERGED: Reg = T1;
        self.asm.mrs(MERGED, System::Nzcv);
        if live & flags::V != 0 {
            self.asm.ubfx(T5, T3, V_BIT, 1);
            self.asm.bfi(MERGED, T5, V_BIT, 1);
        }
        if carry.needs_old() {
            self.asm.ubfx(T5, T3, C_BIT, 1);
            self.asm.bfi(MERGED, T5, C_BIT, 1);
        }
        match carry {
            Carry::Dead | Carry::Unchanged | Carry::Const(false) => {}
            Carry::Const(true) => {
                let field = logical_immediate(1 << C_BIT).expect("a single bit");
                self.asm
                    .logical_immediate(LogicalImmediate::Orr, MERGED, MERGED, field);
            }
            Carry::Bit { register, bit } => self.merge_carry(MERGED, register, bit),
            Carry::BitUnlessZero {
                register,
                bit,
                amount,
            } => {
                let zero = self.asm.new_label();
                self.asm.cbz(amount, zero);
                self.merge_carry(MERGED, register, bit);
                self.asm.bind(zero);
            }
        }
        self.asm.msr(System::Nzcv, MERGED);
    }

    fn merge_carry(&mut self, merged: Reg, register: Reg, bit: u32) {
        self.asm
            .bitfield(Bitfield::UnsignedX, T5, register, bit, bit);
        self.asm.bfi(merged, T5, 29, 1);
    }

    /// The operand as a shifted register where the host has the shift.
    pub(super) fn shifted_source(&mut self, operand2: Operand2, rotates: bool) -> Source {
        let Operand2::Shift { rm, kind, amount } = operand2 else {
            return self.flexible_operand(operand2).into();
        };
        let shift = match kind {
            ShiftKind::Lsl => Shift::Lsl,
            ShiftKind::Lsr if amount == 32 => return ZR.into(),
            ShiftKind::Lsr => Shift::Lsr,
            ShiftKind::Asr => Shift::Asr,
            ShiftKind::Ror if !rotates => return self.flexible_operand(operand2).into(),
            ShiftKind::Ror => Shift::Ror,
        };
        Source {
            register: rm,
            shift,
            amount: amount.min(31),
        }
    }

    /// The register that holds the operand; [`T2`] if it has to be computed.
    fn flexible_operand(&mut self, operand2: Operand2) -> Reg {
        match operand2 {
            Operand2::Const { value: 0, .. } => ZR,
            Operand2::Reg(rm) => rm,
            _ => {
                self.operand_into(operand2, T2);
                T2
            }
        }
    }

    /// Computes the operand in `rd` without its carry.
    fn operand_into(&mut self, operand2: Operand2, rd: Reg) {
        match operand2 {
            Operand2::Const { value, .. } => self.asm.constant(rd, value),
            Operand2::Reg(rm) => {
                if rd != rm {
                    self.asm.mov(rd, rm);
                }
            }
            Operand2::Shift { rm, kind, amount } => self.shift_by_constant(rd, rm, kind, amount),
            Operand2::Rrx { rm } => {
                self.asm.cset(T2, Condition::CS);
                self.asm.extr(rd, T2, rm, 1);
            }
            Operand2::ShiftReg { rm, kind, rs } => self.shift_by_register(rd, rm, kind, rs),
        }
    }

    pub(super) fn shift_by_constant(&mut self, rd: Reg, rm: Reg, kind: ShiftKind, amount: u8) {
        let amount = u32::from(amount);
        match kind {
            ShiftKind::Lsl => {
                self.asm
                    .bitfield(Bitfield::Unsigned, rd, rm, (32 - amount) & 31, 31 - amount);
            }
            ShiftKind::Lsr if amount == 32 => self.asm.constant(rd, 0),
            ShiftKind::Lsr => self.asm.bitfield(Bitfield::Unsigned, rd, rm, amount, 31),
            ShiftKind::Asr => {
                self.asm
                    .bitfield(Bitfield::Signed, rd, rm, amount.min(31), 31);
            }
            ShiftKind::Ror => self.asm.extr(rd, rm, rm, amount),
        }
    }

    /// Shifts by the low byte of `rs`. Host shifts use the amount modulo 32.
    fn shift_by_register(&mut self, rd: Reg, rm: Reg, kind: ShiftKind, rs: Reg) {
        if kind == ShiftKind::Ror {
            self.asm.plain(Plain::Rorv, rd, rm, rs);
            return;
        }
        let byte = logical_immediate(0xff).expect("a run of ones");
        self.asm
            .logical_immediate(LogicalImmediate::And, T0, rs, byte);
        // The sign of the difference tells amounts below 32 from the rest.
        self.asm.add_immediate(AddImmediate::Sub, T4, T0, 32);
        if kind == ShiftKind::Asr {
            self.asm.shifted(Shifted::Orn, T0, T0, T4, Shift::Asr, 31);
            self.asm.plain(Plain::Asrv, rd, rm, T0);
            return;
        }
        let op = if kind == ShiftKind::Lsl {
            Plain::Lslv
        } else {
            Plain::Lsrv
        };
        self.asm.plain(op, T0, rm, T0);
        self.asm.shifted(Shifted::And, rd, T0, T4, Shift::Asr, 31);
    }
}
