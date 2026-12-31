//! Reading and writing guest and virtual registers.

use super::analysis::{FCSR, Guest, guest_register};
use super::masm::{Alu, Gpr, Masm, Shift, Simd};
use super::{Engine, Place, unsupported, virtual_id};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::types::{ArchReg, ExtendOp, RiscVReg, ShiftOp, SrcOperand, VReg};
use crate::lower::LowerError;

/// Upper 32 bits of a NaN-boxed binary32 value.
pub(super) const BOX_SINGLE: i64 = 0xffff_ffff_0000_0000u64 as i64;

/// Second operand of an integer operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Operand {
    Register(Gpr),
    Immediate(i64),
}

/// Control and status register `n`.
pub(super) fn csr(n: u16) -> VReg {
    VReg::Arch(ArchReg::RiscV(RiscVReg::Csr(n)))
}

/// Offset of an integer-class register in the guest state.
pub(super) fn state_offset(n: usize) -> i32 {
    match n {
        super::analysis::FCSR => Regs::FCSR_OFFSET,
        super::analysis::VL => Regs::VL_OFFSET,
        super::analysis::VTYPE => Regs::VTYPE_OFFSET,
        super::analysis::VSTART => Regs::VSTART_OFFSET,
        super::analysis::VCSR => Regs::VCSR_OFFSET,
        super::analysis::JVT => Regs::JVT_OFFSET,
        n => Regs::X_OFFSET + n as i32 * 8,
    }
}

pub(super) fn float_offset(n: usize) -> i32 {
    Regs::F_OFFSET + n as i32 * 8
}

pub(super) fn vector_offset(n: usize) -> i32 {
    Regs::V_OFFSET + n as i32 * 16
}

impl<'a, M: Masm> Engine<'a, M> {
    /// Value known at compile time.
    pub(super) fn constant(&self, reg: VReg) -> Option<u64> {
        match reg {
            VReg::Imm(value) => Some(value as u64),
            VReg::Virtual(id) => match self.state.places.get(&id) {
                Some(&Place::Constant(value)) => Some(value),
                _ => None,
            },
            VReg::Arch(_) => match guest_register(reg) {
                Some(Guest::Zero) => Some(0),
                Some(Guest::Constant(value)) => Some(value),
                _ => None,
            },
        }
    }

    /// Host register holding all 64 bits of `reg`. The value may be placed in
    /// `scratch`; the result must not be modified otherwise.
    pub(super) fn value(&mut self, reg: VReg, scratch: Gpr) -> Result<Gpr, LowerError> {
        if let Some(value) = self.constant(reg) {
            self.m.imm(scratch, value);
            return Ok(scratch);
        }
        if let VReg::Virtual(id) = reg {
            if let Some(&slot) = self.shared_slots.get(&id) {
                self.m.load(scratch, M::FRAME, slot, 8, false);
                return Ok(scratch);
            }
            return match self.state.places.get(&id) {
                Some(&Place::Register(host)) => Ok(host),
                Some(&Place::Slot(slot)) => {
                    self.m.load(scratch, M::FRAME, slot, 8, false);
                    Ok(scratch)
                }
                _ => unsupported(format_args!("read of undefined {reg:?}")),
            };
        }
        match guest_register(reg) {
            Some(Guest::Int(FCSR)) => Ok(self.read_fcsr(scratch)),
            Some(Guest::Int(n)) => match self.regions.int_pins[n] {
                Some(host) => Ok(host),
                None => {
                    self.m.load(scratch, M::STATE, state_offset(n), 8, false);
                    Ok(scratch)
                }
            },
            Some(Guest::Float(n)) => {
                self.raw_float(n, scratch);
                Ok(scratch)
            }
            _ => unsupported(format_args!("register {reg:?}")),
        }
    }

    /// Copy the 64 raw bits of floating-point register `n` to `dst`.
    pub(super) fn raw_float(&mut self, n: usize, dst: Gpr) {
        match self.regions.float_pins[n] {
            Some(host) if self.state.unboxed & (1 << n) != 0 => {
                self.m.fmov_to_gpr(false, dst, host);
                self.m.alu_imm(Alu::Or, true, dst, dst, BOX_SINGLE);
            }
            Some(host) => self.m.fmov_to_gpr(true, dst, host),
            None => self.m.load(dst, M::STATE, float_offset(n), 8, false),
        }
    }

    /// Low `bits` bits of `reg`; the bits above are unspecified.
    pub(super) fn low_value(&mut self, reg: VReg, scratch: Gpr) -> Result<Gpr, LowerError> {
        if let Some(Guest::Float(n)) = guest_register(reg)
            && let Some(host) = self.regions.float_pins[n]
            && self.state.unboxed & (1 << n) != 0
        {
            self.m.fmov_to_gpr(false, scratch, host);
            return Ok(scratch);
        }
        self.value(reg, scratch)
    }

    pub(super) fn operand(
        &mut self,
        source: &SrcOperand,
        scratch: Gpr,
    ) -> Result<Operand, LowerError> {
        let reg = match *source {
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                return Ok(Operand::Immediate(value));
            }
            SrcOperand::Reg(reg) => {
                if let Some(value) = self.constant(reg) {
                    return Ok(Operand::Immediate(value as i64));
                }
                reg
            }
            SrcOperand::Shifted { reg, shift, amount } => {
                let value = self.value(reg, scratch)?;
                let op = match shift {
                    ShiftOp::Lsl => Shift::Shl,
                    ShiftOp::Lsr => Shift::Shr,
                    ShiftOp::Asr => Shift::Sar,
                    ShiftOp::Ror => Shift::Ror,
                    other => return unsupported(format_args!("operand shift {other:?}")),
                };
                if amount > 63 {
                    return unsupported(format_args!("operand shift by {amount}"));
                }
                self.m
                    .shift_imm(op, true, scratch, value, u32::from(amount));
                return Ok(Operand::Register(scratch));
            }
            SrcOperand::Extended { reg, extend, shift } => {
                let value = self.value(reg, scratch)?;
                let (bits, signed) = match extend {
                    ExtendOp::Uxtb => (8, false),
                    ExtendOp::Uxth => (16, false),
                    ExtendOp::Uxtw => (32, false),
                    ExtendOp::Uxtx => (64, false),
                    ExtendOp::Sxtb => (8, true),
                    ExtendOp::Sxth => (16, true),
                    ExtendOp::Sxtw => (32, true),
                    ExtendOp::Sxtx => (64, true),
                };
                self.m.extend(scratch, value, bits, signed);
                self.m
                    .shift_imm(Shift::Shl, true, scratch, scratch, u32::from(shift));
                return Ok(Operand::Register(scratch));
            }
        };
        Ok(Operand::Register(self.value(reg, scratch)?))
    }

    /// Host register holding an operand.
    pub(super) fn operand_register(
        &mut self,
        source: &SrcOperand,
        scratch: Gpr,
    ) -> Result<Gpr, LowerError> {
        match self.operand(source, scratch)? {
            Operand::Register(host) => Ok(host),
            Operand::Immediate(value) => {
                self.m.imm(scratch, value as u64);
                Ok(scratch)
            }
        }
    }

    /// Host register in which to compute a new value of `reg`. The register is
    /// `scratch` when the value belongs in memory or in a SIMD register. The
    /// computation must read its sources before it writes this register, or
    /// name them in the same host operation.
    pub(super) fn target(&mut self, reg: VReg, scratch: Gpr) -> Gpr {
        match reg {
            VReg::Virtual(id) => {
                if self.shared_slots.contains_key(&id) {
                    return scratch;
                }
                if let Some(&Place::Register(host)) = self.state.places.get(&id) {
                    return host;
                }
                match self.state.free.pop() {
                    Some(host) => {
                        self.state.places.insert(id, Place::Register(host));
                        host
                    }
                    None => scratch,
                }
            }
            VReg::Arch(_) => match guest_register(reg) {
                Some(Guest::Int(n)) if n != FCSR => self.regions.int_pins[n].unwrap_or(scratch),
                _ => scratch,
            },
            VReg::Imm(_) => scratch,
        }
    }

    /// Give `reg` the 64-bit value in `value`.
    pub(super) fn define(&mut self, reg: VReg, value: Gpr) -> Result<(), LowerError> {
        if let Some(id) = virtual_id(reg) {
            let place = match self.shared_slots.get(&id) {
                Some(&slot) => Place::Slot(slot),
                None => match self.state.places.get(&id) {
                    Some(&place @ (Place::Register(_) | Place::Slot(_))) => place,
                    _ => match self.state.free.pop() {
                        Some(host) => Place::Register(host),
                        None => Place::Slot(self.new_slot()),
                    },
                },
            };
            match place {
                Place::Register(host) if host != value => self.m.mov(host, value),
                Place::Slot(slot) => self.m.store(value, M::FRAME, slot, 8),
                _ => {}
            }
            self.state.places.insert(id, place);
            return Ok(());
        }
        match guest_register(reg) {
            Some(Guest::Int(n)) => {
                match self.regions.int_pins[n] {
                    Some(host) => {
                        if host != value {
                            self.m.mov(host, value);
                        }
                        self.state.dirty.g |= 1 << n;
                    }
                    None => self.m.store(value, M::STATE, state_offset(n), 8),
                }
                if n == FCSR {
                    self.note_fcsr_write(self.regions.int_pins[n].unwrap_or(value));
                }
                Ok(())
            }
            Some(Guest::Float(n)) => {
                match self.regions.float_pins[n] {
                    Some(host) => {
                        self.m.fmov_from_gpr(true, host, value);
                        self.note_float(n, false, false);
                    }
                    None => self.m.store(value, M::STATE, float_offset(n), 8),
                }
                Ok(())
            }
            // Writes to x0 and to read-only CSRs have no effect.
            Some(Guest::Zero | Guest::Constant(_)) => Ok(()),
            None if matches!(reg, VReg::Imm(_)) => Ok(()),
            None => unsupported(format_args!("register {reg:?}")),
        }
    }

    pub(super) fn define_constant(&mut self, reg: VReg, value: u64) -> Result<(), LowerError> {
        if let Some(id) = virtual_id(reg)
            && !self.shared_slots.contains_key(&id)
            && !matches!(self.state.places.get(&id), Some(Place::Register(_)))
        {
            self.state.places.insert(id, Place::Constant(value));
            return Ok(());
        }
        let target = self.target(reg, M::T0);
        self.m.imm(target, value);
        self.define(reg, target)
    }

    /// Record a new value of pinned floating-point register `n`.
    pub(super) fn note_float(&mut self, n: usize, single: bool, unboxed: bool) {
        let bit = 1u32 << n;
        self.state.dirty.f |= bit;
        self.state.singles &= !bit;
        self.state.unboxed &= !bit;
        if single {
            self.state.singles |= bit;
        }
        if unboxed {
            self.state.unboxed |= bit;
        }
    }

    /// Set the upper 32 bits of the pinned registers in `set`. Changes `T0`.
    pub(super) fn box_singles(&mut self, set: u32) {
        let pins = &self.regions.float_pins;
        let registers: Vec<(usize, Simd)> = (0..32)
            .filter(|n| set & (1 << n) != 0)
            .filter_map(|n| Some((n, pins[n]?)))
            .collect();
        // The next reader of the value would wait for its way through a
        // general-purpose register and back.
        let has_lanes = self.m.has_vectors();
        if has_lanes && !registers.is_empty() {
            self.m.imm(M::T0, u64::MAX);
        }
        for (n, host) in registers {
            if has_lanes {
                self.m.insert_lane(32, host, 1, M::T0);
            } else {
                self.m.fmov_to_gpr(false, M::T0, host);
                self.m.alu_imm(Alu::Or, true, M::T0, M::T0, BOX_SINGLE);
                self.m.fmov_from_gpr(true, host, M::T0);
            }
            self.state.unboxed &= !(1 << n);
        }
    }

    /// SIMD register holding the raw 64 bits of floating-point register `n`.
    pub(super) fn float_raw_simd(&mut self, n: usize, scratch: Simd) -> Simd {
        match self.regions.float_pins[n] {
            Some(host) => {
                self.box_singles(self.state.unboxed & (1 << n));
                host
            }
            None => {
                self.m.fload(scratch, M::STATE, float_offset(n), 8);
                scratch
            }
        }
    }
}
