//! Vector configuration, register effects and the vector callback.

use rax_model_riscv::vector::{VLENB, VectorMemory, VectorUnit};
use rax_model_riscv::{Insn, Isa, Op, Trap, Xlen, decode};

use super::analysis::{Effects, FCSR, Guest, RegSet, VCSR, VL, VSTART, VTYPE, guest_register};
use super::calls::Argument;
use super::masm::{Alu, Cc, Gpr, Label, Masm, Shift, Simd};
use super::values::{csr, state_offset};
use super::vector_loop::ElementLoop;
use super::{Engine, unsupported, vector_memory, vector_plan};
use crate::abi::riscv::registers::RiscVGuestRegs as Regs;
use crate::ir::ops::{OpKind, RvVectorState};
use crate::ir::types::{ArchReg, RiscVReg, VReg};
use crate::lower::LowerError;

/// Vector configuration known at compile time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Facts {
    /// Value of a legal `vtype`.
    pub vtype: Option<u8>,
    pub vl: Option<u8>,
    pub vstart_zero: bool,
}

impl Facts {
    /// The region entry checks that `vstart` is zero.
    pub const ENTRY: Self = Self {
        vtype: None,
        vl: None,
        vstart_zero: true,
    };
    pub const UNKNOWN: Self = Self {
        vtype: None,
        vl: None,
        vstart_zero: false,
    };

    pub fn meet(&self, other: &Self) -> Self {
        Self {
            vtype: self.vtype.filter(|_| self.vtype == other.vtype),
            vl: self.vl.filter(|_| self.vl == other.vl),
            vstart_zero: self.vstart_zero && other.vstart_zero,
        }
    }

    /// Account for a successfully executed operation.
    pub fn step(&mut self, kind: &OpKind) {
        let OpKind::RvVector { insn, xlen, .. } = kind else {
            for reg in kind.dests() {
                match guest_register(reg) {
                    Some(Guest::Int(VSTART)) => self.vstart_zero = false,
                    Some(Guest::Int(VL)) => self.vl = None,
                    Some(Guest::Int(VTYPE)) => self.vtype = None,
                    _ => {}
                }
            }
            return;
        };
        let insn = decoded(*insn, *xlen);
        self.vstart_zero = true;
        match Configuration::new(&insn) {
            Some(configuration) => {
                self.vtype = Some(configuration.vtype);
                self.vl = match configuration.length {
                    Length::Keep => {
                        let most = maximum_length(configuration.vtype) as u8;
                        self.vl.map(|length| length.min(most))
                    }
                    _ => configuration.constant_length(),
                };
            }
            None if is_configuration(insn.op) => {
                self.vtype = None;
                self.vl = None;
            }
            None if is_fault_only_first(&insn) => self.vl = None,
            None => {}
        }
    }
}

/// A unit-stride load that reduces `vl` instead of faulting after element 0.
pub(super) fn is_fault_only_first(insn: &Insn) -> bool {
    insn.raw & 0x7f == 0x07 && (insn.raw >> 26) & 3 == 0 && (insn.raw >> 20) & 31 == 0b10000
}

pub(super) fn decoded(insn: u32, xlen: u8) -> Insn {
    let xlen = if xlen == 32 { Xlen::Rv32 } else { Xlen::Rv64 };
    // The lifter has checked the extensions of the hart.
    let isa = Isa {
        xthead: true,
        ..Isa::rv64gc()
    };
    decode(insn, xlen, &isa)
}

fn is_configuration(op: Op) -> bool {
    matches!(op, Op::Vsetvli | Op::Vsetivli | Op::Vsetvl)
}

/// Element width in bits of a legal `vtype`.
pub(super) const fn element_bits(vtype: u8) -> u32 {
    8 << ((vtype >> 3) & 7)
}

/// Elements in a register group of a `vtype`, or 0 when it is illegal.
pub(super) const fn maximum_length(vtype: u8) -> u32 {
    let sew = element_bits(vtype);
    if sew > 64 {
        return 0;
    }
    match vtype & 7 {
        shift @ 0..=3 => (128 << shift) / sew,
        shift @ 5..=7 => (128 >> (8 - shift)) / sew,
        _ => 0,
    }
}

/// [`maximum_length`] of every `vtype`.
static MAXIMUM_LENGTHS: [u8; 256] = {
    let mut lengths = [0; 256];
    let mut vtype = 0;
    while vtype < lengths.len() {
        lengths[vtype] = maximum_length(vtype as u8) as u8;
        vtype += 1;
    }
    lengths
};

pub(in crate::lower::cross::riscv) fn is_vector_type(vtype: u8) -> bool {
    maximum_length(vtype) != 0
}

/// Registers in a group; a fractional group occupies one register.
pub(super) fn group_registers(vtype: u8) -> u32 {
    match vtype & 7 {
        shift @ 0..=3 => 1 << shift,
        _ => 1,
    }
}

/// Requested application vector length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Length {
    Keep,
    Maximum,
    Register(u8),
    Constant(u8),
}

/// `vsetvli` or `vsetivli` with a legal type.
#[derive(Clone, Copy, Debug)]
struct Configuration {
    vtype: u8,
    length: Length,
    rd: u8,
}

impl Configuration {
    fn new(insn: &Insn) -> Option<Self> {
        let length = match insn.op {
            Op::Vsetivli => Length::Constant(insn.rs1),
            Op::Vsetvli if insn.rs1 != 0 => Length::Register(insn.rs1),
            Op::Vsetvli if insn.rd == 0 => Length::Keep,
            Op::Vsetvli => Length::Maximum,
            _ => return None,
        };
        let vtype = u8::try_from(insn.imm).ok()?;
        (maximum_length(vtype) != 0).then_some(Self {
            vtype,
            length,
            rd: insn.rd,
        })
    }

    fn constant_length(&self) -> Option<u8> {
        let most = maximum_length(self.vtype) as u8;
        match self.length {
            Length::Maximum => Some(most),
            Length::Constant(length) => Some(length.min(most)),
            Length::Keep | Length::Register(_) => None,
        }
    }

    /// Whether `vl` stays the same because the current length is one of the new
    /// type.
    fn keeps_length(&self, facts: Facts) -> bool {
        let fits = |vtype| maximum_length(vtype) <= maximum_length(self.vtype);
        self.length == Length::Keep && facts.vtype.is_some_and(fits)
    }
}

struct NoMemory;

impl VectorMemory for NoMemory {
    fn load(&mut self, _address: u64, data: &mut [u8]) -> Result<(), Trap> {
        data.fill(0);
        Ok(())
    }

    fn store(&mut self, _address: u64, _data: &[u8]) -> Result<(), Trap> {
        Ok(())
    }
}

/// Whether the instruction is legal for `vtype`. The model checks encodings and
/// register groups before it touches an element, so executing with `vl == 0`
/// has no other effect.
pub(super) fn is_legal(insn: &Insn, xlen: u8, vtype: u8) -> bool {
    let mut memory = NoMemory;
    let mut unit = VectorUnit {
        xlen: if xlen == 32 { Xlen::Rv32 } else { Xlen::Rv64 },
        x: &mut [0; 32],
        f: &mut [0; 32],
        v: &mut [0; 32 * VLENB as usize],
        fcsr: 0,
        vl: 0,
        vtype: u64::from(vtype),
        vstart: 0,
        vxrm: 0,
        vxsat: 0,
        memory: &mut memory,
    };
    unit.execute(insn).is_ok()
}

/// Bit mask of `count` registers starting at `first`.
pub(super) fn register_group(first: u8, count: u32) -> u32 {
    let mask = ((1u64 << count) - 1) << (first & 31);
    mask as u32
}

/// Floating-point registers a vector instruction writes.
pub(super) fn float_definitions(insn: u32, xlen: u8) -> u32 {
    let insn = decoded(insn, xlen);
    if insn.op == Op::VfmvFS {
        1 << (insn.rd & 31)
    } else {
        0
    }
}

fn is_float(insn: &Insn) -> bool {
    insn.raw & 0x7f == 0x57 && matches!((insn.raw >> 12) & 7, 1 | 5)
}

/// Whether the operation may be compiled inline and depends on `frm`. Every
/// floating-point encoding is illegal with a reserved rounding mode.
pub(super) fn needs_environment(kind: &OpKind) -> bool {
    let OpKind::RvVector { insn, xlen, .. } = kind else {
        return false;
    };
    let insn = decoded(*insn, *xlen);
    is_float(&insn) && vector_plan::has_inline_form(&insn)
}

/// Whether a vector operation is compiled inline for host SIMD registers.
pub(super) fn is_inline(kind: &OpKind, facts: Facts) -> bool {
    let OpKind::RvVector { insn, xlen, .. } = kind else {
        return false;
    };
    let insn = decoded(*insn, *xlen);
    vector_plan::Plan::new(&insn, *xlen, facts).is_some()
        || vector_memory::Plan::new(&insn, *xlen, facts).is_some()
}

/// Whether a vector operation needs the runtime at most for a translation.
pub(super) fn is_native(kind: &OpKind, facts: Facts) -> bool {
    let OpKind::RvVector { insn, xlen, .. } = kind else {
        return false;
    };
    is_inline(kind, facts) || ElementLoop::new(&decoded(*insn, *xlen), *xlen, facts, true).is_some()
}

/// Largest register group the operands of an instruction occupy.
fn operand_span(insn: &Insn, facts: Facts) -> u32 {
    let Some(vtype) = facts.vtype else {
        return 8;
    };
    let single = group_registers(vtype);
    let funct6 = insn.raw >> 26;
    match (insn.raw & 0x7f, (insn.raw >> 12) & 7) {
        // Whole-register moves and 16-bit gather indices ignore SEW.
        (0x57, 0) if funct6 == 0b001110 => 8,
        (0x57, 3) if funct6 == 0b100111 => 8,
        (0x57, funct3) => {
            let changes_width = funct6 >= 0b110000
                || (matches!(funct3, 0 | 3 | 4) && (0b101100..=0b101111).contains(&funct6))
                || (funct3 == 1 && funct6 == 0b010010);
            if changes_width {
                (2 * single).min(8)
            } else {
                single
            }
        }
        _ => 8,
    }
}

pub(super) fn effects(insn: u32, xlen: u8, facts: Facts) -> Effects {
    let insn = decoded(insn, xlen);
    let mut uses = RegSet::default();
    let mut defs = RegSet::default();
    let configuration_state = (1 << VL) | (1 << VTYPE) | (1 << VSTART);
    if is_configuration(insn.op) {
        uses.g |= 1 << VL;
        if insn.op != Op::Vsetivli {
            uses.g |= 1 << insn.rs1;
        }
        if insn.op == Op::Vsetvl {
            uses.g |= 1 << insn.rs2;
        }
        defs.g |= configuration_state | (1 << insn.rd);
        if let Some(configuration) = Configuration::new(&insn) {
            if configuration.keeps_length(facts) {
                defs.g &= !(1 << VL);
            }
            if facts.vtype == Some(configuration.vtype) {
                defs.g &= !(1 << VTYPE);
            }
        }
        if facts.vstart_zero {
            defs.g &= !(1 << VSTART);
        }
        uses.g &= !1;
        defs.g &= !1;
        return Effects {
            uses,
            defs,
            partial: RegSet::default(),
            may_exit: true,
        };
    }

    uses.g |= configuration_state | (1 << VCSR);
    defs.g |= 1 << VSTART;
    let span = operand_span(&insn, facts);
    let funct3 = (insn.raw >> 12) & 7;
    let vd = register_group(insn.rd, span);
    let mut vectors = vd | 1;
    match insn.raw & 0x7f {
        0x57 => {
            vectors |= register_group(insn.rs2, span);
            match funct3 {
                0..=2 => vectors |= register_group(insn.rs1, span),
                4 | 6 => uses.g |= 1 << insn.rs1,
                5 => uses.f |= 1 << insn.rs1,
                _ => {}
            }
            match insn.op {
                Op::VmvXS | Op::Vcpop | Op::Vfirst => defs.g |= 1 << insn.rd,
                Op::VfmvFS => defs.f |= 1 << insn.rd,
                _ => defs.v |= vd,
            }
            if is_float(&insn) {
                uses.g |= 1 << FCSR;
                defs.g |= 1 << FCSR;
            } else {
                defs.g |= 1 << VCSR;
            }
        }
        // T-Head dot products. Bit 26 selects a scalar first operand.
        0x0b => {
            vectors |= register_group(insn.rs2, span);
            if insn.raw & (1 << 26) == 0 {
                vectors |= register_group(insn.rs1, span);
            } else {
                uses.g |= 1 << insn.rs1;
            }
            defs.v |= vd;
        }
        major => {
            uses.g |= 1 << insn.rs1;
            match (insn.raw >> 26) & 3 {
                1 | 3 => vectors |= register_group(insn.rs2, 8),
                2 => uses.g |= 1 << insn.rs2,
                _ => {}
            }
            if major == 0x07 {
                defs.v |= vd;
            }
            if is_fault_only_first(&insn) {
                defs.g |= 1 << VL;
            }
        }
    }
    uses.v |= vectors;
    uses.g &= !1;
    defs.g &= !1;
    Effects {
        uses,
        defs,
        partial: RegSet {
            v: defs.v,
            g: defs.g & ((1 << FCSR) | (1 << VCSR)),
            f: 0,
        },
        may_exit: true,
    }
}

impl<'a, M: Masm> Engine<'a, M> {
    pub(super) fn lower_rv_vector(
        &mut self,
        insn: u32,
        xlen: u8,
        state: &'a RvVectorState,
    ) -> Result<(), LowerError> {
        if !matches!(xlen, 32 | 64) {
            return unsupported(format_args!("vector XLEN {xlen}"));
        }
        let decoded = decoded(insn, xlen);
        if let Some(configuration) = Configuration::new(&decoded) {
            return self.lower_configuration(configuration, state);
        }
        if decoded.op == Op::Vsetvl {
            return self.lower_configuration_register(decoded, xlen, state);
        }
        if is_configuration(decoded.op) {
            return self.record_illegal_type(decoded.rd, xlen);
        }
        if let Some(plan) = vector_plan::Plan::new(&decoded, xlen, self.state.facts)
            && self.lower_vector_operation(plan, decoded, xlen, state)?
        {
            return Ok(());
        }
        if self.options.fast_tlb
            && self.m.has_vectors()
            && let Some(plan) = vector_memory::Plan::new(&decoded, xlen, self.state.facts)
        {
            return self.lower_vector_access(plan, decoded, xlen, state);
        }
        if let Some(elements) =
            ElementLoop::new(&decoded, xlen, self.state.facts, self.options.fast_tlb)
        {
            return self.lower_element_loop(elements, decoded, xlen, state);
        }
        self.call_vector(&decoded, xlen, state)
    }

    fn lower_configuration(
        &mut self,
        configuration: Configuration,
        state: &RvVectorState,
    ) -> Result<(), LowerError> {
        let most = maximum_length(configuration.vtype);
        let vl = csr(0xc20);
        let rd = VReg::Arch(ArchReg::RiscV(RiscVReg::X(configuration.rd)));
        match configuration.constant_length() {
            Some(length) => {
                self.define_constant(vl, u64::from(length))?;
                self.define_constant(rd, u64::from(length))?;
            }
            None if configuration.keeps_length(self.state.facts) => {}
            None => {
                let requested = match configuration.length {
                    Length::Register(n) => self.vector_source(state.x_srcs[usize::from(n)], n)?,
                    _ => self.value(vl, M::T0)?,
                };
                self.m.imm(M::T1, u64::from(most));
                self.m.cmp(true, requested, M::T1);
                self.m.select(Cc::Ult, M::T0, requested, M::T1);
                self.define(vl, M::T0)?;
                self.define(rd, M::T0)?;
            }
        }
        if self.state.facts.vtype != Some(configuration.vtype) {
            self.define_constant(csr(0xc21), u64::from(configuration.vtype))?;
        }
        self.finish_vector()
    }

    /// Configuration with a vector type that is not legal: only `vill` is set,
    /// and no element is active.
    fn record_illegal_type(&mut self, rd: u8, xlen: u8) -> Result<(), LowerError> {
        let rd = VReg::Arch(ArchReg::RiscV(RiscVReg::X(rd)));
        self.define_constant(csr(0xc20), 0)?;
        self.define_constant(rd, 0)?;
        self.define_constant(csr(0xc21), 1 << (xlen - 1))?;
        self.finish_vector()
    }

    /// `vsetvl`, which takes the vector type from a register.
    fn lower_configuration_register(
        &mut self,
        insn: Insn,
        xlen: u8,
        state: &'a RvVectorState,
    ) -> Result<(), LowerError> {
        let done = self.m.new_label();
        let illegal = self.cold(move |e| {
            e.record_illegal_type(insn.rd, xlen)?;
            e.m.jump(done);
            Ok(())
        });
        let vl = csr(0xc20);
        let rd = VReg::Arch(ArchReg::RiscV(RiscVReg::X(insn.rd)));
        let vtype = self.vector_source(state.x_srcs[usize::from(insn.rs2)], insn.rs2)?;
        self.m.cmp_imm(true, vtype, MAXIMUM_LENGTHS.len() as i64);
        self.m.jump_if(Cc::Uge, illegal);
        self.m.imm(M::T1, MAXIMUM_LENGTHS.as_ptr() as u64);
        self.m.load_indexed(M::T1, M::T1, vtype, 1, false);
        self.m.cmp_imm(true, M::T1, 0);
        self.m.jump_if(Cc::Eq, illegal);
        self.define(csr(0xc21), vtype)?;
        if insn.rs1 == 0 && insn.rd != 0 {
            self.m.mov(M::T0, M::T1);
        } else {
            let requested = match insn.rs1 {
                0 => self.value(vl, M::T0)?,
                n => self.vector_source(state.x_srcs[usize::from(n)], n)?,
            };
            self.m.cmp(true, requested, M::T1);
            self.m.select(Cc::Ult, M::T0, requested, M::T1);
        }
        self.define(vl, M::T0)?;
        self.define(rd, M::T0)?;
        self.finish_vector()?;
        self.m.bind(done);
        Ok(())
    }

    /// Integer source operand of a vector instruction.
    pub(super) fn vector_source(&mut self, source: VReg, n: u8) -> Result<Gpr, LowerError> {
        self.vector_source_in(source, n, M::T0)
    }

    /// [`Self::vector_source`] with another scratch register.
    pub(super) fn vector_source_in(
        &mut self,
        source: VReg,
        n: u8,
        scratch: Gpr,
    ) -> Result<Gpr, LowerError> {
        let source = match source {
            VReg::Imm(_) if n != 0 => VReg::Arch(ArchReg::RiscV(RiscVReg::X(n))),
            other => other,
        };
        self.value(source, scratch)
    }

    /// Execute one vector instruction in the runtime.
    pub(super) fn call_vector(
        &mut self,
        insn: &Insn,
        xlen: u8,
        state: &RvVectorState,
    ) -> Result<(), LowerError> {
        let effects = effects(insn.raw, xlen, self.state.facts);
        self.publish(effects.uses);
        // A propagated copy replaces the register the instruction names. The
        // register itself then holds the same value or is dead.
        for n in [insn.rs1, insn.rs2] {
            let index = usize::from(n & 31);
            let source = state.x_srcs[index];
            let named = guest_register(source) == Some(Guest::Int(index));
            if effects.uses.g & (1 << index) != 0 && !named && source != VReg::Imm(0) {
                let value = self.value(source, M::T0)?;
                self.m.store(value, M::STATE, state_offset(index), 8);
            }
        }
        self.call(
            Regs::VECTOR_FN_OFFSET,
            &[
                Argument::State,
                Argument::Immediate(u64::from(insn.raw)),
                Argument::Immediate(u64::from(xlen)),
            ],
        )?;
        // A faulting access keeps the elements before the fault and sets
        // `vstart`, so the exit must not overwrite what the callback wrote.
        let written = effects.uses.intersect(effects.defs);
        self.state.dirty = self.state.dirty.minus(written);
        self.trap_unless_one(M::T0)?;
        if insn.raw & 0x7f == 0x27 {
            self.refresh_budget();
        }
        self.reload(effects.defs);
        Ok(())
    }

    /// Take the pinned registers in `set` from the state copy.
    pub(super) fn reload(&mut self, set: RegSet) {
        self.load_pins(set);
        self.state.singles &= !set.f;
        self.state.unboxed &= !set.f;
        // The host environment already contains the flags the callback added
        // because only `frm` and a set inexact flag influence it.
        self.state.dirty = self.state.dirty.minus(set);
    }

    /// Store `vstart` and run the instruction from that element.
    pub(super) fn call_vector_from(
        &mut self,
        element: u32,
        insn: &Insn,
        xlen: u8,
        state: &RvVectorState,
    ) -> Result<(), LowerError> {
        if element != 0 {
            self.define_constant(csr(0x008), u64::from(element))?;
        }
        self.call_vector(insn, xlen, state)
    }

    /// Bits of the elements an instruction writes: `vl` of them, reduced by
    /// `v0` when `masked` is set. `T0` receives the first 64 elements, and `T2`
    /// the others when `most` is 128. Changes `T1`, `T2` and `V2`.
    pub(super) fn active_elements(&mut self, most: u32, masked: bool) -> Result<(), LowerError> {
        let two_words = most > 64;
        match self.state.facts.vl {
            Some(length) => {
                let bits = 1u128
                    .checked_shl(u32::from(length))
                    .map_or(u128::MAX, |bit| bit - 1);
                self.m.imm(M::T0, bits as u64);
                if two_words {
                    self.m.imm(M::T2, (bits >> 64) as u64);
                }
            }
            None => {
                let vl = self.value(csr(0xc20), M::T1)?;
                self.first_elements(vl, most);
            }
        }
        if masked {
            let mask = self.vector_operand(0, M::V2);
            self.m.fmov_to_gpr(true, M::T1, mask);
            self.m.alu(Alu::And, true, M::T0, M::T0, M::T1);
            if two_words {
                self.m.extract_lane(64, M::T1, mask, 1);
                self.m.alu(Alu::And, true, M::T2, M::T2, M::T1);
            }
        }
        Ok(())
    }

    /// [`Self::active_elements`] for code that only uses the bits of the lanes of
    /// `bits` bits in the registers of the result. `T0` may have more bits.
    pub(super) fn active_element_lanes(
        &mut self,
        bits: u32,
        most: u32,
        masked: bool,
    ) -> Result<(), LowerError> {
        if !masked || most > 64 || self.state.facts.vl.is_some() {
            return self.active_elements(most, masked);
        }
        // The mask alone describes the elements of the full length.
        let ready = self.m.new_label();
        let partial = self.cold(move |e| {
            e.active_elements(most, true)?;
            e.m.jump(ready);
            Ok(())
        });
        self.require_full_length(most, partial)?;
        let mask = self.vector_operand(0, M::V2);
        self.m.fmov_to_gpr(true, M::T0, mask);
        if most * bits < 128 {
            // The register has lanes that are no elements.
            self.m
                .alu_imm(Alu::And, true, M::T0, M::T0, (1 << most) - 1);
        }
        self.m.bind(ready);
        Ok(())
    }

    /// Bits of the first `count` of up to `most` elements in the registers of
    /// [`Self::active_elements`]. `count` may be `T1`, which changes.
    pub(super) fn first_elements(&mut self, count: Gpr, most: u32) {
        self.m.imm(M::T0, 1);
        self.m.shift(Shift::Shl, true, M::T0, M::T0, count);
        self.m.alu_imm(Alu::Sub, true, M::T0, M::T0, 1);
        if most < 64 {
            return;
        }
        // The shift amount wrapped when the count is `most`.
        self.m.imm(M::T2, u64::MAX);
        self.m.cmp_imm(true, count, i64::from(most));
        self.m.select(Cc::Eq, M::T0, M::T2, M::T0);
        if most > 64 {
            // The amount modulo 64 describes the word in which the elements end.
            self.m.cmp_imm(true, count, 64);
            self.m.select(Cc::Uge, M::T1, M::T2, M::T0);
            self.m.imm(M::T2, 0);
            self.m.select(Cc::Uge, M::T2, M::T0, M::T2);
            self.m.mov(M::T0, M::T1);
        }
    }

    /// Lane mask of register `i` from the result of [`Self::active_elements`],
    /// or from `v0` if that has all bits. Changes `T1`.
    pub(super) fn active_lanes(&mut self, bits: u32, mask: Simd, i: u32) {
        if self.state.lanes_from_mask {
            return self.mask_operand(bits, i, mask);
        }
        let first = i * (128 / bits);
        let word = if first < 64 { M::T0 } else { M::T2 };
        self.lanes_of_bits(bits, mask, word, first % 64);
    }

    /// Lane mask whose first lane is bit `first` of `word`. Changes `T1`.
    pub(super) fn lanes_of_bits(&mut self, bits: u32, mask: Simd, word: Gpr, first: u32) {
        if first == 0 || first + 128 / bits <= bits {
            self.m.lane_mask_from_gpr(bits, mask, word, first);
        } else {
            self.m.shift_imm(Shift::Shr, true, M::T1, word, first);
            self.m.lane_mask_from_gpr(bits, mask, M::T1, 0);
        }
    }

    /// SIMD register holding vector register `n`.
    pub(super) fn vector_operand(&mut self, n: u8, scratch: Simd) -> Simd {
        let index = usize::from(n & 31);
        match self.regions.vector_pins[index] {
            Some(host) => host,
            None => {
                self.m
                    .fload(scratch, M::STATE, super::values::vector_offset(index), 16);
                scratch
            }
        }
    }

    /// Give vector register `n` the value in `value`.
    pub(super) fn define_vector(&mut self, n: u8, value: Simd) {
        let index = usize::from(n & 31);
        match self.regions.vector_pins[index] {
            Some(host) => {
                if host != value {
                    self.m.vmov(host, value);
                }
                self.state.dirty.v |= 1 << index;
            }
            None => self
                .m
                .fstore(value, M::STATE, super::values::vector_offset(index), 16),
        }
    }

    /// Finish a vector instruction: `vstart` becomes 0.
    pub(super) fn finish_vector(&mut self) -> Result<(), LowerError> {
        if self.state.facts.vstart_zero {
            return Ok(());
        }
        self.define_constant(csr(0x008), 0)
    }

    /// Branch to `other` unless `vl` equals `most`.
    pub(super) fn require_full_length(
        &mut self,
        most: u32,
        other: Label,
    ) -> Result<(), LowerError> {
        if self.state.facts.vl.map(u32::from) == Some(most) {
            return Ok(());
        }
        let vl = self.value(csr(0xc20), M::T0)?;
        self.m.cmp_imm(true, vl, i64::from(most));
        self.m.jump_if(Cc::Ne, other);
        Ok(())
    }
}
