//! What the region emitter knows about registers and flags at one point of the
//! emitted code.
//!
//! SF, ZF, CF and OF live in PSTATE.NZCV. PF and AF have home registers, but
//! nearly every instruction defines them and nearly none reads them, so the
//! emitter only remembers which registers they follow from. It writes the home
//! registers when one of those registers is about to change, at the head of a
//! block with several predecessors, and in the cold code that leaves a region.

use crate::abi::aarch64::Aarch64GuestRegs;
use crate::abi::aarch64::x86_guest::X86A64ExtState;
use crate::ir::flags::FlagSet;
use crate::ir::types::{ArchReg, BlockId, VReg, VirtualId, X86Reg};
use crate::lower::LowerError;

use super::asm::{Asm, Logic, Shift, ZR, cond, nzcv_bit};
use super::windows::Windows;
use super::{AF_HOME, PF_HOME, REMAINING, RegionEmitter, S2, STATE, TEMPS, unsupported};

/// Offset of the pointer to [`X86A64ExtState`].
pub(super) const EXT_POINTER: usize = Aarch64GuestRegs::X86_EXT_PTR_OFFSET as usize;

pub(super) const CF: u8 = FlagSet::CF.0;
pub(super) const ZF: u8 = FlagSet::ZF.0;
pub(super) const SF: u8 = FlagSet::SF.0;
pub(super) const OF: u8 = FlagSet::OF.0;
pub(super) const PF: u8 = FlagSet::PF.0;
pub(super) const AF: u8 = FlagSet::AF.0;
pub(super) const NZCV: u8 = FlagSet::NZCV.0;
pub(super) const ALL: u8 = FlagSet::ALL_X86.0;

/// The low five bits of an operand of an addition or subtraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Low {
    Reg(u8),
    Imm(u8),
}

impl Low {
    fn is(self, reg: u8) -> bool {
        self == Low::Reg(reg)
    }

    fn temp(self) -> Option<u8> {
        match self {
            Low::Reg(reg) if TEMPS.contains(&reg) => Some(reg),
            _ => None,
        }
    }
}

/// Where the parity flag comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Parity {
    /// The low byte of [`PF_HOME`] has the parity of the result.
    Home,
    /// The low byte of a register has the parity of the result.
    Reg(u8),
    Known(bool),
}

/// Where the auxiliary carry flag comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Auxiliary {
    /// Bit 4 of [`AF_HOME`].
    Home,
    Known(bool),
    /// Bit 4 of `a ^ b ^ r`, the carry into bit 4 of a sum or difference `r`.
    Xor {
        a: Low,
        b: Low,
        r: u8,
    },
    /// `r = a + b` replaced its first operand.
    Add {
        r: u8,
        b: Low,
    },
    /// `r = a - b` replaced its first operand.
    Sub {
        r: u8,
        b: Low,
    },
    /// `r = 0 - src` replaced or outlived its operand.
    Neg {
        r: u8,
    },
}

impl Auxiliary {
    fn depends_on(self, reg: u8) -> bool {
        match self {
            Auxiliary::Home | Auxiliary::Known(_) => false,
            Auxiliary::Xor { a, b, r } => a.is(reg) || b.is(reg) || r == reg,
            Auxiliary::Add { r, b } | Auxiliary::Sub { r, b } => b.is(reg) || r == reg,
            Auxiliary::Neg { r } => r == reg,
        }
    }
}

/// Knowledge that differs from the canonical state at a block head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StaticState {
    /// PSTATE.C holds NOT CF, the host's convention after a subtraction.
    pub carry_inverted: bool,
    pub parity: Parity,
    pub auxiliary: Auxiliary,
    /// Completed guest instructions that [`REMAINING`] still contains.
    pub retired: u32,
    /// [`REMAINING`] lacks what the guard of a page loop has set aside.
    pub has_reserve: bool,
    pub windows: Windows,
}

impl StaticState {
    /// CF in PSTATE.C, PF and AF in their home registers, all completed
    /// instructions subtracted, no reserve and no windows.
    pub const CANONICAL: Self = Self {
        carry_inverted: false,
        parity: Parity::Home,
        auxiliary: Auxiliary::Home,
        retired: 0,
        has_reserve: false,
        windows: Windows::NONE,
    };

    fn depends_on(&self, reg: u8) -> bool {
        self.parity == Parity::Reg(reg) || self.auxiliary.depends_on(reg)
    }
}

/// Host condition for a guest condition over NZCV.
pub(super) enum HostCondition {
    /// A PSTATE condition.
    Flags(u32),
    /// Bit 0 of the scratch register `S2` is set if the condition fails.
    ParityBitClear,
    /// Bit 0 of the scratch register `S2` is set if the condition holds.
    ParityBitSet,
    Always,
}

/// Guest registers with a host register of their own.
pub(super) const MAPPED_GPRS: u8 = 16;

/// Number of a general-purpose guest register. Those from [`MAPPED_GPRS`] on
/// exist with Intel APX. They live in memory, and an instruction that names one
/// holds it in a temporary.
pub(super) fn guest_gpr(vreg: VReg) -> Option<u8> {
    let VReg::Arch(ArchReg::X86(reg)) = vreg else {
        return None;
    };
    reg.gpr_index()
}

/// Copy of an APX register in a host temporary.
#[derive(Clone, Copy, Debug)]
pub(super) struct ExtendedRegister {
    guest: u8,
    temp: u8,
    /// The copy is newer than the register in memory.
    written: bool,
}

impl ExtendedRegister {
    pub(super) fn vreg(self) -> VReg {
        VReg::Arch(ArchReg::X86(X86Reg::gpr(self.guest)))
    }

    /// Whether the instruction still needs the copy after its last read.
    pub(super) fn is_written(self) -> bool {
        self.written
    }

    pub(super) fn temp(self) -> u8 {
        self.temp
    }
}

/// Offset of an APX register in [`X86A64ExtState`].
fn extended_offset(guest: u8) -> usize {
    X86A64ExtState::EGPR_OFFSET as usize + 8 * usize::from(guest - MAPPED_GPRS)
}

impl RegionEmitter<'_> {
    // ---------------------------------------------------------------------
    // Flag state
    // ---------------------------------------------------------------------

    /// Whether an operation that produces `flags` must write any of them.
    pub(super) fn wants(&self, flags: u8) -> bool {
        self.insn.live_after & flags != 0
    }

    /// Forget lazily known flags that nothing reads any more.
    pub(super) fn drop_dead_flags(&mut self, live: u8) {
        if live & PF == 0 {
            self.state.parity = Parity::Home;
        }
        if live & AF == 0 {
            self.state.auxiliary = Auxiliary::Home;
        }
        if live & CF == 0 {
            self.state.carry_inverted = false;
        }
    }

    pub(super) fn define_parity(&mut self, parity: Parity) {
        if self.wants(PF) {
            self.state.parity = parity;
            self.insn.parity_defined = true;
        } else {
            self.state.parity = Parity::Home;
        }
    }

    pub(super) fn define_auxiliary(&mut self, auxiliary: Auxiliary) {
        if self.wants(AF) {
            self.state.auxiliary = auxiliary;
            self.insn.auxiliary_defined = true;
        } else {
            self.state.auxiliary = Auxiliary::Home;
        }
    }

    /// PSTATE.C now holds CF, or its complement if `inverted` is set.
    pub(super) fn define_carry(&mut self, inverted: bool) {
        self.state.carry_inverted = inverted;
    }

    /// Bring PSTATE.C into the wanted form. Leaves the other flags alone.
    pub(super) fn want_carry(&mut self, inverted: bool) {
        if self.state.carry_inverted != inverted {
            self.asm.cfinv(S2);
            self.state.carry_inverted = inverted;
        }
    }

    fn write_parity(asm: &mut Asm, parity: Parity) {
        match parity {
            Parity::Home => {}
            Parity::Reg(reg) => asm.mov(false, PF_HOME, reg),
            Parity::Known(true) => asm.mov(false, PF_HOME, ZR),
            Parity::Known(false) => asm.movi(PF_HOME, 1),
        }
    }

    fn eor_low(asm: &mut Asm, rd: u8, rn: u8, low: Low) {
        match low {
            Low::Reg(reg) => asm.eor(false, rd, rn, reg),
            // Only bit 4 matters.
            Low::Imm(imm) if imm & 0x10 != 0 => {
                let encoded = asm.try_logic_imm(false, Logic::Eor, rd, rn, 0x10);
                debug_assert!(encoded);
            }
            Low::Imm(_) => {
                if rd != rn {
                    asm.mov(false, rd, rn);
                }
            }
        }
    }

    fn write_auxiliary(asm: &mut Asm, auxiliary: Auxiliary) {
        let home = AF_HOME;
        match auxiliary {
            Auxiliary::Home => {}
            Auxiliary::Known(false) => asm.mov(false, home, ZR),
            Auxiliary::Known(true) => asm.movi(home, 0x10),
            Auxiliary::Xor { a, b, r } => {
                Self::eor_low(asm, home, r, a);
                Self::eor_low(asm, home, home, b);
            }
            Auxiliary::Add { r, b } | Auxiliary::Sub { r, b } => {
                let recover_by_sub = matches!(auxiliary, Auxiliary::Add { .. });
                match b {
                    Low::Reg(reg) => asm.addsub(false, recover_by_sub, false, home, r, reg, 0),
                    Low::Imm(imm) => {
                        let imm = u64::from(imm);
                        let encoded =
                            asm.try_addsub_imm(false, recover_by_sub, false, home, r, imm);
                        debug_assert!(encoded);
                    }
                }
                Self::eor_low(asm, home, home, b);
                asm.eor(false, home, home, r);
            }
            Auxiliary::Neg { r } => {
                asm.sub(false, home, ZR, r);
                asm.eor(false, home, home, r);
            }
        }
    }

    pub(super) fn settle_parity(&mut self) {
        Self::write_parity(&mut self.asm, self.state.parity);
        self.state.parity = Parity::Home;
    }

    pub(super) fn settle_auxiliary(&mut self) {
        Self::write_auxiliary(&mut self.asm, self.state.auxiliary);
        self.state.auxiliary = Auxiliary::Home;
    }

    /// Write the flags in `live` to their canonical homes. The others become
    /// unspecified.
    pub(super) fn settle_flags(&mut self, live: u8) {
        self.drop_dead_flags(live);
        self.settle_parity();
        self.settle_auxiliary();
        self.want_carry(false);
    }

    /// Reach the canonical state that every thunk and every other region expects.
    pub(super) fn settle(&mut self, live: u8) {
        self.settle_flags(live);
        self.flush_retired();
    }

    /// Reach the state that the head of `target` expects. It is canonical except
    /// for the count of [`Self::head_count`] and [`Self::needs_reserve`].
    pub(super) fn settle_for(&mut self, target: BlockId) {
        self.settle_flags(self.live_at(target));
        let count = self.head_count(target);
        self.set_retired(count);
        self.set_reserve(self.needs_reserve(target));
    }

    /// Flags that are live at the head of a block.
    pub(super) fn live_at(&self, target: BlockId) -> u8 {
        self.live_in.get(&target).copied().unwrap_or(ALL)
    }

    /// Instructions that have completed at the head of `target` without a change
    /// of [`REMAINING`]. The first edge with code decides, and needs no change.
    pub(super) fn head_count(&mut self, target: BlockId) -> u32 {
        *self.head_counts.entry(target).or_insert(self.state.retired)
    }

    pub(super) fn flush_retired(&mut self) {
        self.set_retired(0);
    }

    /// Change [`REMAINING`] so that `count` completed instructions are left to
    /// subtract from it.
    fn set_retired(&mut self, count: u32) {
        let completed = i64::from(self.state.retired) - i64::from(count);
        if completed != 0 {
            self.asm.add_imm(true, REMAINING, REMAINING, -completed, S2);
            self.state.retired = count;
        }
    }

    /// Whether [`Self::settle_for`] would emit nothing.
    pub(super) fn is_settled_for(&mut self, target: BlockId) -> bool {
        let live = self.live_at(target);
        let count = self.head_count(target);
        let state = &self.state;
        (live & PF == 0 || state.parity == Parity::Home)
            && (live & AF == 0 || state.auxiliary == Auxiliary::Home)
            && (live & CF == 0 || !state.carry_inverted)
            && state.retired == count
            && state.has_reserve == self.needs_reserve(target)
    }

    /// Announce that `reg` is about to receive a new value.
    pub(super) fn touch(&mut self, reg: u8) {
        if self.state.parity == Parity::Reg(reg) {
            self.settle_parity();
        }
        if self.state.auxiliary.depends_on(reg) {
            self.settle_auxiliary();
        }
    }

    /// Make sure that the flags this instruction defined can be rebuilt after
    /// an interpreter call has executed the instruction instead. See
    /// [`Self::rebuild_flags`].
    pub(super) fn make_flags_rebuildable(&mut self) {
        if !self.insn.auxiliary_defined {
            return;
        }
        let rebuildable = match self.state.auxiliary {
            Auxiliary::Home | Auxiliary::Known(_) => true,
            // Equal operands cancel each other whatever they contain.
            Auxiliary::Xor { a, b, .. } if a == b && a.temp().is_some() => false,
            Auxiliary::Xor { a, b, r } => {
                a.temp().is_some()
                    || b.temp().is_some()
                    || (TEMPS.contains(&r) && self.state.parity != Parity::Reg(r))
            }
            Auxiliary::Add { r, .. } | Auxiliary::Sub { r, .. } | Auxiliary::Neg { r } => {
                !TEMPS.contains(&r)
            }
        };
        if !rebuildable {
            self.settle_auxiliary();
        }
    }

    /// Turn the canonical flag state after an interpreter call into `target`,
    /// the state the native path has reached at the end of the instruction.
    ///
    /// Guest registers hold their results, but host temporaries still hold
    /// values from before the call. Flags that the instruction defined get
    /// temporaries from which PF and AF follow as the call reported them. The
    /// call returns 1 or 3 in the parity home, so its low nibble is neither 0
    /// nor 15.
    pub(super) fn rebuild_flags(
        &mut self,
        target: &StaticState,
        parity_defined: bool,
        auxiliary_defined: bool,
    ) {
        let asm = &mut self.asm;
        if let Parity::Reg(reg) = target.parity
            && parity_defined
            && TEMPS.contains(&reg)
        {
            asm.mov(true, reg, PF_HOME);
        }
        if auxiliary_defined {
            match target.auxiliary {
                Auxiliary::Home | Auxiliary::Known(_) | Auxiliary::Neg { .. } => {}
                Auxiliary::Xor { a, b, r } => {
                    if let Some(temp) = a.temp() {
                        Self::eor_low(asm, temp, AF_HOME, b);
                        asm.eor(false, temp, temp, r);
                    } else if let Some(temp) = b.temp() {
                        Self::eor_low(asm, temp, AF_HOME, a);
                        asm.eor(false, temp, temp, r);
                    } else {
                        Self::eor_low(asm, r, AF_HOME, a);
                        Self::eor_low(asm, r, r, b);
                    }
                }
                // A low nibble of 15 in `b` carries, one of 0 does not.
                Auxiliary::Add { b, .. } | Auxiliary::Sub { b, .. } => {
                    if let Some(temp) = b.temp() {
                        asm.sbfx(true, temp, AF_HOME, 4, 1);
                    }
                }
            }
        }
        if target.carry_inverted {
            asm.cfinv(S2);
        }
        self.state = *target;
    }

    // ---------------------------------------------------------------------
    // Flag producers
    // ---------------------------------------------------------------------

    /// Set SF and ZF from the low `bits` bits of `reg` and clear CF and OF.
    pub(super) fn set_nz(&mut self, reg: u8, bits: u32) {
        if bits >= 32 {
            self.asm.tst(bits == 64, reg);
        } else {
            // ADDS of zero and the value in the top bits.
            self.asm.addsub(false, false, true, ZR, ZR, reg, 32 - bits);
        }
        self.define_carry(false);
    }

    /// Copy bit `bit` of `reg` into CF. `reg` must not be `S2`.
    pub(super) fn set_cf(&mut self, reg: u8, bit: u32) {
        self.asm.set_flag(nzcv_bit::C, reg, bit, S2);
        self.define_carry(false);
    }

    /// Copy bit `bit` of `reg` into OF. `reg` must not be `S2`.
    pub(super) fn set_of(&mut self, reg: u8, bit: u32) {
        self.asm.set_flag(nzcv_bit::V, reg, bit, S2);
    }

    /// Copy bit `bit` of `reg` into ZF. `reg` must not be `S2`.
    pub(super) fn set_zf(&mut self, reg: u8, bit: u32) {
        self.asm.set_flag(nzcv_bit::Z, reg, bit, S2);
    }

    /// Write CF, inverted or not as PSTATE.C holds it, to bit 0 of `rd`.
    pub(super) fn save_carry(&mut self, rd: u8) {
        self.asm.cset(rd, cond::CS);
    }

    /// Reverse of [`Self::save_carry`] after an operation that changed C.
    pub(super) fn restore_carry(&mut self, rn: u8) {
        self.asm.set_flag(nzcv_bit::C, rn, 0, S2);
    }

    // ---------------------------------------------------------------------
    // Conditions
    // ---------------------------------------------------------------------

    /// Prepare the evaluation of a guest condition. May change the form of
    /// PSTATE.C and write `S2`.
    pub(super) fn host_condition(
        &mut self,
        condition: crate::ir::types::Condition,
    ) -> HostCondition {
        use crate::ir::types::Condition;
        let inverted = self.state.carry_inverted;
        let flags = match condition {
            Condition::Eq => cond::EQ,
            Condition::Ne => cond::NE,
            Condition::Ult => [cond::CS, cond::CC][usize::from(inverted)],
            Condition::Uge => [cond::CC, cond::CS][usize::from(inverted)],
            Condition::Ule => {
                self.want_carry(true);
                cond::LS
            }
            Condition::Ugt => {
                self.want_carry(true);
                cond::HI
            }
            Condition::Slt => cond::LT,
            Condition::Sge => cond::GE,
            Condition::Sle => cond::LE,
            Condition::Sgt => cond::GT,
            Condition::Negative => cond::MI,
            Condition::Positive => cond::PL,
            Condition::Overflow => cond::VS,
            Condition::NoOverflow => cond::VC,
            Condition::Parity | Condition::NoParity => {
                let reg = match self.state.parity {
                    Parity::Reg(reg) => reg,
                    Parity::Home => PF_HOME,
                    Parity::Known(value) => {
                        self.asm.movi(S2, u64::from(!value));
                        return if condition == Condition::Parity {
                            HostCondition::ParityBitClear
                        } else {
                            HostCondition::ParityBitSet
                        };
                    }
                };
                self.fold_parity(S2, reg);
                return if condition == Condition::Parity {
                    HostCondition::ParityBitClear
                } else {
                    HostCondition::ParityBitSet
                };
            }
            Condition::Always => return HostCondition::Always,
        };
        HostCondition::Flags(flags)
    }

    /// Reduce the low byte of `rn` to one bit that is set for odd parity, in
    /// bit 0 of `rd`. The other bits of `rd` are unspecified.
    fn fold_parity(&mut self, rd: u8, rn: u8) {
        for (index, amount) in [4, 2, 1].into_iter().enumerate() {
            let source = if index == 0 { rn } else { rd };
            let shift = Shift::Lsr;
            self.asm
                .logic(false, Logic::Eor, false, rd, source, source, shift, amount);
        }
    }

    // ---------------------------------------------------------------------
    // Registers
    // ---------------------------------------------------------------------

    /// Take a free host temporary for the rest of the instruction. A window ends
    /// if only its temporary is left.
    pub(super) fn alloc_temp(&mut self) -> Result<u8, LowerError> {
        let state = self.state;
        let free = |used: u32| TEMPS.into_iter().filter(move |t| used & (1 << t) == 0);
        let used = self.insn.temps | state.windows.temps();
        let temp = free(used)
            .find(|temp| !state.depends_on(*temp))
            .or_else(|| free(used).next())
            .or_else(|| free(self.insn.temps).next())
            .ok_or_else(|| unsupported("more live temporaries than free host registers"))?;
        self.state.end_window_in(temp);
        self.touch(temp);
        self.insn.temps |= 1 << temp;
        Ok(temp)
    }

    /// A temporary without a value, which the next few instructions can use without
    /// any other change.
    pub(super) fn idle_temp(&self) -> Option<u8> {
        let used = self.insn.temps | self.state.windows.temps();
        TEMPS
            .into_iter()
            .find(|&temp| used & (1 << temp) == 0 && !self.state.depends_on(temp))
    }

    /// Whether an instruction with many operands still finds enough temporaries
    /// if one more of them holds a window.
    pub(super) fn has_spare_temps(&self) -> bool {
        const NEEDED: u32 = 2;
        let used = self.insn.temps | self.state.windows.temps();
        TEMPS.len() as u32 - used.count_ones() > NEEDED
    }

    /// Take one particular host temporary.
    pub(super) fn reserve_temp(&mut self, temp: u8) -> Result<(), LowerError> {
        if self.insn.temps & (1 << temp) != 0 {
            return Err(unsupported("host temporary is in use"));
        }
        self.state.end_window_in(temp);
        self.touch(temp);
        self.insn.temps |= 1 << temp;
        Ok(())
    }

    pub(super) fn free_temp(&mut self, temp: u8) {
        self.insn.temps &= !(1 << temp);
    }

    /// Host register of a guest register for reading.
    pub(super) fn guest_reg(&mut self, guest: u8) -> Result<u8, LowerError> {
        if guest >= MAPPED_GPRS {
            return self.extended_reg(guest, true);
        }
        let renamed = self.insn.renames.iter().find(|(reg, _)| *reg == guest);
        Ok(renamed.map_or(guest, |(_, temp)| *temp))
    }

    /// Host temporary of an APX register. The first use in an instruction
    /// loads the register if `load` is set.
    fn extended_reg(&mut self, guest: u8, load: bool) -> Result<u8, LowerError> {
        let known = self.insn.extended.iter().find(|reg| reg.guest == guest);
        if let Some(known) = known {
            return Ok(known.temp);
        }
        let register = ExtendedRegister {
            guest,
            temp: self.alloc_temp()?,
            written: false,
        };
        if load {
            self.emit_extended_load(guest, register.temp);
        }
        self.insn.extended.push(register);
        Ok(register.temp)
    }

    /// Load an APX register from the state.
    pub(super) fn emit_extended_load(&mut self, guest: u8, target: u8) {
        self.asm.ldr(3, target, STATE, EXT_POINTER);
        self.asm.ldr(3, target, target, extended_offset(guest));
    }

    /// Load the APX registers in `registers` before the instruction branches.
    pub(super) fn load_extended(
        &mut self,
        registers: impl IntoIterator<Item = VReg>,
    ) -> Result<(), LowerError> {
        for guest in registers.into_iter().filter_map(guest_gpr) {
            if guest >= MAPPED_GPRS {
                self.extended_reg(guest, true)?;
            }
        }
        Ok(())
    }

    /// Store the APX registers that the instruction has written. Nothing may
    /// leave the instruction afterwards.
    pub(super) fn commit_extended(&mut self) {
        let mut pointer = false;
        for register in std::mem::take(&mut self.insn.extended) {
            if register.written {
                if !pointer {
                    self.asm.ldr(3, S2, STATE, EXT_POINTER);
                    pointer = true;
                }
                self.asm
                    .str(3, register.temp, S2, extended_offset(register.guest));
            }
            self.free_temp(register.temp);
        }
    }

    /// Host register that holds `vreg`. An immediate goes to `scratch`.
    pub(super) fn read(&mut self, vreg: VReg, scratch: u8) -> Result<u8, LowerError> {
        match vreg {
            VReg::Imm(0) => Ok(ZR),
            VReg::Imm(value) => {
                self.asm.movi(scratch, value as u64);
                Ok(scratch)
            }
            VReg::Virtual(id) => self.read_virtual(id),
            VReg::Arch(_) => match guest_gpr(vreg) {
                Some(guest) => self.guest_reg(guest),
                None => Err(unsupported(format!("scalar read of {vreg:?}"))),
            },
        }
    }

    pub(super) fn read_virtual(&self, id: VirtualId) -> Result<u8, LowerError> {
        self.insn
            .virtuals
            .get(&id)
            .copied()
            .ok_or_else(|| unsupported(format!("read of undefined {id:?}")))
    }

    /// Whether an operation that can still leave the instruction follows the
    /// current one, so that guest registers must keep their old values.
    pub(super) fn writes_deferred(&self) -> bool {
        self.insn
            .last_exit
            .is_some_and(|last| self.insn.op_index < last)
    }

    fn write_virtual(&mut self, id: VirtualId) -> Result<u8, LowerError> {
        if let Some(reg) = self.insn.virtuals.get(&id).copied() {
            self.touch(reg);
            return Ok(reg);
        }
        let temp = self.alloc_temp()?;
        self.insn.virtuals.insert(id, temp);
        Ok(temp)
    }

    fn write_guest(&mut self, guest: u8, keep_old: bool) -> Result<u8, LowerError> {
        if guest >= MAPPED_GPRS {
            // The register in memory keeps its value until the instruction
            // ends.
            let temp = self.extended_reg(guest, keep_old)?;
            self.touch(temp);
            for register in &mut self.insn.extended {
                register.written |= register.guest == guest;
            }
            return Ok(temp);
        }
        let current = self.guest_reg(guest)?;
        if current != guest || !self.writes_deferred() {
            self.touch(current);
            return Ok(current);
        }
        let temp = self.alloc_temp()?;
        if keep_old {
            self.asm.mov(true, temp, guest);
        }
        self.insn.renames.push((guest, temp));
        Ok(temp)
    }

    /// Host register that receives a complete 64-bit result for `dst`. Its old
    /// value is lost with the next write.
    pub(super) fn write(&mut self, dst: VReg) -> Result<u8, LowerError> {
        match dst {
            VReg::Virtual(id) => self.write_virtual(id),
            VReg::Arch(_) => {
                let guest = guest_gpr(dst)
                    .ok_or_else(|| unsupported(format!("scalar write of {dst:?}")))?;
                self.write_guest(guest, false)
            }
            VReg::Imm(_) => Err(unsupported("write to an immediate")),
        }
    }

    /// Host register of a guest register that keeps some of its bits.
    pub(super) fn write_partial(&mut self, dst: VReg) -> Result<u8, LowerError> {
        let guest =
            guest_gpr(dst).ok_or_else(|| unsupported(format!("scalar write of {dst:?}")))?;
        self.write_guest(guest, true)
    }

    /// Write an 8- or 16-bit result, found at bit `lsb` of `src`. A guest
    /// register keeps its other bits and a virtual register is zero-extended.
    pub(super) fn write_narrow(
        &mut self,
        dst: VReg,
        src: u8,
        lsb: u32,
        bits: u32,
    ) -> Result<u8, LowerError> {
        let VReg::Arch(_) = dst else {
            let reg = self.write(dst)?;
            self.asm.ubfx(true, reg, src, lsb, bits);
            return Ok(reg);
        };
        let reg = self.write_partial(dst)?;
        self.asm.bfxil(true, reg, src, lsb, bits);
        Ok(reg)
    }

    /// Write a result of any width from `src` to `dst`.
    pub(super) fn write_value(&mut self, dst: VReg, src: u8, bits: u32) -> Result<u8, LowerError> {
        if bits < 32 {
            return self.write_narrow(dst, src, 0, bits);
        }
        let reg = self.write(dst)?;
        self.asm.zext(reg, src, bits);
        Ok(reg)
    }

    /// Give guest registers the values of the finished instruction.
    pub(super) fn commit_renames(&mut self) {
        for (guest, temp) in std::mem::take(&mut self.insn.renames) {
            self.touch(guest);
            self.asm.mov(true, guest, temp);
            self.free_temp(temp);
        }
    }
}
