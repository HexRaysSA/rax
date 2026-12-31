//! AVX2 instructions on a host without them.
//!
//! The sequences of the other modules consist of VEX instructions. On a host
//! without AVX2, FMA and F16C, [`Split::op`] replaces each of them by legacy SSE
//! instructions up to SSE4.2 with the same result and the same exceptions.
//!
//! The host registers hold the lower halves of the registers. The upper half of
//! a guest register is in its slot of the state, where the rest of it is as
//! well. The one of a temporary is in [`X86VectorSpill`], which also holds both
//! halves of the temporaries for which no host register is left. Their numbers
//! start at 16. A half is an operand of its own in here: a host register or 16
//! bytes of memory.
//!
//! A legacy instruction overwrites its first source, so that a target takes a
//! copy of it first. It keeps the bits above XMM of the host, which have no
//! meaning on such a host.
//!
//! [`X86VectorSpill`]: rax_smir::abi::x86_64::X86VectorSpill

mod compare;
mod convert;
mod fused;
mod half;
mod permute;
mod shift;
mod table;
mod vex_only;

pub(super) use vex_only::{VexOnly, vex_only};

use super::emit::{Operand, Split, VPAND, VPANDN, VPOR, VPXOR, Vex, slot, vex};
use super::unsupported;
use crate::{LowerError, X86_GUEST_VECTOR_SPILL_OFFSET};

/// Vector registers of the host.
const HOST_REGISTERS: u8 = 16;
/// Registers of the host for the replacement of a single instruction.
const SPARES: usize = 5;
/// First slot for the lower halves of the temporaries without a host register.
/// The slots in front of it hold upper halves.
const LOWER_HALVES: i32 = 32;
/// First slot for values of the replacement of a single instruction.
const SCRATCH: i32 = 48;

const ZERO: Operand = Operand::Constant([0; 32]);

const MOVAPS: Vex = vex(1, 0, 0x28);
const MOVAPS_STORE: Vex = vex(1, 0, 0x29);
const MOVUPS: Vex = vex(1, 0, 0x10);
const MOVUPS_STORE: Vex = vex(1, 0, 0x11);
const PSHUFD: Vex = vex(1, 1, 0x70);
const PSHUFB: Vex = vex(2, 1, 0x00);
const PSUBB: Vex = vex(1, 1, 0xF8);
const PADDB: Vex = vex(1, 1, 0xFC);
const PCMPGTB: Vex = vex(1, 1, 0x64);
const PACKSSWB: Vex = vex(1, 1, 0x63);
const PACKSSDW: Vex = vex(1, 1, 0x6B);
const PMOVMSKB: Vex = vex(1, 1, 0xD7);
const PBLENDW: Vex = vex(3, 1, 0x0E);
const SHUFPS: Vex = vex(1, 0, 0xC6);
const MOVD_LOAD: Vex = vex(1, 1, 0x6E);
const MOVD_STORE: Vex = vex(1, 1, 0x7E);
/// Shifts by an immediate. `ModRM.reg` selects the direction.
const SHIFT_DWORDS: Vex = vex(1, 1, 0x72);
const SHIFT_QWORDS: Vex = vex(1, 1, 0x73);
const RIGHT: u8 = 2;
const RIGHT_ARITHMETIC: u8 = 4;
const LEFT: u8 = 6;
/// Shift of the complete register by bytes, with the opcode of
/// [`SHIFT_QWORDS`].
const RIGHT_BYTES: u8 = 3;

/// Registers of an emission for a host without AVX2.
#[derive(Default)]
pub(super) struct Sse {
    /// Host registers that hold a temporary, with a bit for each.
    temporaries: u32,
    /// Temporaries whose upper half is zero, although its slot does not hold it.
    clear: u32,
    /// Number of temporaries without a host register.
    spilled: u8,
    /// Host registers for the replacement of a single instruction.
    spares: Vec<u8>,
    /// First instruction without a replacement.
    missing: Option<Vex>,
}

/// Whether this host needs the replacements. A part of the extensions does not
/// help, see [`crate::host`].
pub(super) fn is_needed() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !crate::host_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether the result does not depend on the order of the sources.
fn is_commutative(insn: Vex) -> bool {
    match (insn.map, insn.pp, insn.opcode) {
        // PCMPEQ, PADDQ, PMULLW, PMINUB, PAND, PADDUS, PMAXUB, PAVG, PMULH.
        (1, 1, 0x74..=0x76 | 0xD4 | 0xD5 | 0xDA..=0xDE | 0xE0 | 0xE3..=0xE5) => true,
        // PMINSW, POR, PADDS, PMAXSW, PXOR, PMULUDQ, PMADDWD, PSADBW, PADD.
        (1, 1, 0xEA..=0xEF | 0xF4..=0xF6 | 0xFC..=0xFE) => true,
        // PMULHRSW, PMULDQ, PCMPEQQ, PMINSB to PMAXUD, PMULLD.
        (2, 1, 0x0B | 0x28 | 0x29 | 0x38..=0x40) => true,
        _ => false,
    }
}

/// Slot of [`X86VectorSpill`](rax_smir::abi::x86_64::X86VectorSpill).
fn spill(index: i32) -> Operand {
    Operand::State(X86_GUEST_VECTOR_SPILL_OFFSET + 16 * index)
}

/// Immediate for one half of a 256-bit instruction.
fn half_immediate(insn: Vex, immediate: u8, upper: bool) -> u8 {
    let shift = if upper { 1 } else { 0 };
    match (insn.map, insn.opcode) {
        // VBLENDPS has a bit for each doubleword.
        (3, 0x0C) => immediate >> (4 * shift) & 0x0F,
        // VBLENDPD, VSHUFPD have a bit for each quadword.
        (3, 0x0D) => immediate >> (2 * shift) & 3,
        (1, 0xC6) if insn.pp == 1 => immediate >> (2 * shift) & 3,
        // VMPSADBW.
        (3, 0x42) => immediate >> (3 * shift) & 7,
        _ => immediate,
    }
}

impl Split<'_> {
    fn sse(&mut self) -> &mut Sse {
        self.sse.as_mut().expect("the host lacks AVX2")
    }

    /// Error for an instruction that has no replacement.
    pub(super) fn check_replacements(&self) -> Result<(), LowerError> {
        match self.sse.as_ref().and_then(|sse| sse.missing) {
            Some(insn) => Err(unsupported(&format!("no replacement for {insn:02x?}"))),
            None => Ok(()),
        }
    }

    /// Host register or number for a temporary.
    pub(super) fn occupy_half(&mut self) -> Result<u8, LowerError> {
        let free = usize::from(HOST_REGISTERS) - self.occupied.count_ones() as usize;
        let sse = self.sse();
        if free > SPARES - sse.spares.len() {
            let register = self.take_host_register()?;
            self.sse().temporaries |= 1 << register;
            return Ok(register);
        }
        if sse.spilled == HOST_REGISTERS {
            return Err(unsupported("too many temporaries"));
        }
        sse.spilled += 1;
        Ok(HOST_REGISTERS + sse.spilled - 1)
    }

    /// Take a host register, and save the guest value in it.
    fn take_host_register(&mut self) -> Result<u8, LowerError> {
        let (register, has_guest_value) = self.choose_register()?;
        if has_guest_value {
            self.put(Operand::State(slot(register)), register);
            self.borrowed.push(register);
        }
        Ok(register)
    }

    /// Return the value that [`Self::take_host_register`] has saved.
    pub(super) fn return_host_register(&mut self, register: u8) {
        self.get(register, Operand::State(slot(register)));
    }

    /// Register of the host for the replacement of a single instruction. It
    /// keeps no value from one to the next.
    fn spare(&mut self, index: usize) -> u8 {
        debug_assert!(index < SPARES);
        while self.sse().spares.len() <= index {
            // `occupy_half` leaves enough registers.
            let register = self.take_host_register().unwrap_or_default();
            self.sse().spares.push(register);
        }
        self.sse().spares[index]
    }

    /// All registers of [`Self::spare`]. A sequence with a branch needs them in
    /// front of it, so that no path skips the code that saves a guest value.
    pub(super) fn all_spares(&mut self) -> [u8; SPARES] {
        std::array::from_fn(|index| self.spare(index))
    }

    /// Take the registers of [`Self::all_spares`] in front of a branch, on a host
    /// that needs them.
    pub(in super::super) fn prepare_branch(&mut self) {
        if self.sse.is_some() {
            self.all_spares();
        }
    }

    /// One half of a vector operand.
    fn part(&self, operand: Operand, upper: bool) -> Operand {
        let distance = if upper { 16 } else { 0 };
        match operand {
            Operand::Register(register) => self.register_part(register, upper),
            Operand::State(offset) => Operand::State(offset + distance),
            Operand::Stack(offset) => Operand::Stack(offset + distance),
            Operand::Host(offset) => Operand::Host(offset + distance),
            Operand::Constant(bytes) => {
                let mut part = [0; 32];
                for (index, byte) in part.iter_mut().enumerate() {
                    *byte = bytes[distance as usize + index % 16];
                }
                Operand::Constant(part)
            }
        }
    }

    fn register_part(&self, register: u8, upper: bool) -> Operand {
        let sse = self.sse.as_ref().expect("the host lacks AVX2");
        let number = i32::from(register);
        let has = |set: u32| set >> register & 1 != 0;
        if !upper {
            return if register < HOST_REGISTERS {
                Operand::Register(register)
            } else {
                spill(LOWER_HALVES + number - i32::from(HOST_REGISTERS))
            };
        }
        if register < HOST_REGISTERS && !has(sse.temporaries) {
            Operand::State(slot(register) + 16)
        } else if has(sse.clear) {
            ZERO
        } else {
            spill(number)
        }
    }

    /// Emit an SSE instruction.
    fn sse_op(&mut self, insn: Vex, reg: u8, operand: Operand, immediate: Option<u8>) {
        debug_assert!(reg < HOST_REGISTERS);
        let base = match operand {
            Operand::Register(register) => register,
            _ => 0,
        };
        debug_assert!(base < HOST_REGISTERS);
        let code = &mut self.lowerer.code;
        match insn.pp {
            1 => code.emit_u8(0x66),
            2 => code.emit_u8(0xF3),
            3 => code.emit_u8(0xF2),
            _ => {}
        }
        let rex = 0x40 | u8::from(insn.w) << 3 | (reg >> 3) << 2 | base >> 3;
        if rex != 0x40 {
            code.emit_u8(rex);
        }
        code.emit_u8(0x0F);
        match insn.map {
            2 => code.emit_u8(0x38),
            3 => code.emit_u8(0x3A),
            _ => {}
        }
        code.emit_u8(insn.opcode);
        self.operand(reg, operand, immediate);
    }

    /// Emit an SSE instruction with two registers.
    fn sse_registers(&mut self, insn: Vex, reg: u8, operand: u8) {
        self.sse_op(insn, reg, Operand::Register(operand), None);
    }

    /// Shift the elements of `register` by an immediate.
    fn sse_shift(&mut self, insn: Vex, direction: u8, register: u8, distance: u8) {
        self.sse_op(insn, direction, Operand::Register(register), Some(distance));
    }

    /// Whether SSE instructions accept `operand` as their source.
    fn is_aligned(operand: Operand) -> bool {
        match operand {
            Operand::Register(_) | Operand::Constant(_) => true,
            // The state is aligned to 64 bytes.
            Operand::State(offset) => offset % 16 == 0,
            Operand::Stack(_) | Operand::Host(_) => false,
        }
    }

    /// Copy a half to a host register.
    fn get(&mut self, target: u8, source: Operand) {
        match source {
            Operand::Register(register) if register == target => {}
            ZERO => self.sse_registers(VPXOR, target, target),
            _ if Self::is_aligned(source) => self.sse_op(MOVAPS, target, source, None),
            _ => self.sse_op(MOVUPS, target, source, None),
        }
    }

    /// Copy a host register to a half.
    fn put(&mut self, target: Operand, source: u8) {
        match target {
            Operand::Register(register) => self.get(register, Operand::Register(source)),
            _ if Self::is_aligned(target) => self.sse_op(MOVAPS_STORE, source, target, None),
            _ => self.sse_op(MOVUPS_STORE, source, target, None),
        }
    }

    /// `half` as a source of 16 bytes. It may need the register `spare`.
    fn whole(&mut self, half: Operand, spare: usize) -> Operand {
        if Self::is_aligned(half) {
            return half;
        }
        Operand::Register(self.host(half, spare))
    }

    /// Host register with the value of `half`, which may be the register `spare`.
    fn host(&mut self, half: Operand, spare: usize) -> u8 {
        if let Operand::Register(register) = half {
            return register;
        }
        let register = self.spare(spare);
        self.get(register, half);
        register
    }

    /// Copy the lower half of `source` and keep the upper one of `target`.
    pub(super) fn copy_lower(&mut self, target: u8, source: u8) {
        let half = self.register_part(source, false);
        let value = self.host(half, 0);
        self.put_lower(target, value);
    }

    /// Write the lower half of `target`.
    fn put_lower(&mut self, target: u8, value: u8) {
        let half = self.register_part(target, false);
        self.put(half, value);
    }

    /// Write the upper half of `target`.
    fn put_upper(&mut self, target: u8, value: u8) {
        self.sse().clear &= !(1 << target);
        let half = self.register_part(target, true);
        self.put(half, value);
    }

    /// Clear the upper half of `target`. The register 0 of the spares changes.
    fn clear_upper(&mut self, target: u8) {
        self.sse().clear |= 1 << target;
        if self.register_part(target, true) != ZERO {
            let zero = self.spare(0);
            self.get(zero, ZERO);
            self.put_upper(target, zero);
        }
    }

    /// Write `target` from the registers that `body` returns for each half. The
    /// upper half comes first, and the lower one must not depend on it. Without
    /// it, the upper half of the target becomes zero.
    fn write_halves(
        &mut self,
        long: bool,
        target: u8,
        mut body: impl FnMut(&mut Self, bool) -> u8,
    ) {
        if long {
            let value = body(self, true);
            self.put_upper(target, value);
        } else {
            self.clear_upper(target);
        }
        let value = body(self, false);
        self.put_lower(target, value);
    }

    /// Host register for the result of a half: the target itself, unless it holds
    /// `operand`, which is still needed.
    fn room(&mut self, target: u8, upper: bool, operand: Option<Operand>) -> u8 {
        let is_free = operand != Some(Operand::Register(target));
        if upper || target >= HOST_REGISTERS || !is_free {
            self.spare(0)
        } else {
            target
        }
    }

    /// Result of an instruction whose first source is its target. A memory
    /// operand has 16 bytes if it is `whole`. Otherwise it can have any address.
    fn binary_part(
        &mut self,
        insn: Vex,
        (target, upper): (u8, bool),
        [mut first, mut second]: [Operand; 2],
        is_whole: bool,
        immediate: Option<u8>,
    ) -> u8 {
        let own = Operand::Register(target);
        if !upper && second == own && is_commutative(insn) {
            std::mem::swap(&mut first, &mut second);
        }
        let result = self.room(target, upper, (first != second).then_some(second));
        self.get(result, first);
        if first == second {
            second = Operand::Register(result);
        } else if is_whole {
            second = self.whole(second, 1);
        }
        self.sse_op(insn, result, second, immediate);
        result
    }

    fn unary_part(
        &mut self,
        insn: Vex,
        (target, upper): (u8, bool),
        source: Operand,
        immediate: Option<u8>,
    ) -> u8 {
        let result = self.room(target, upper, None);
        let source = self.whole(source, 1);
        self.sse_op(insn, result, source, immediate);
        result
    }

    /// Replace the VEX instruction with these operands.
    pub(super) fn replace(
        &mut self,
        insn: Vex,
        long: bool,
        reg: u8,
        source: u8,
        operand: Operand,
        immediate: Option<u8>,
    ) {
        let first = Operand::Register(source);
        let byte = immediate.unwrap_or(0);
        match (insn.map, insn.pp, insn.opcode) {
            // Copies and loads: MOVUPS, MOVAPS, MOVDQA, MOVDQU, LDDQU, MOVNTDQA.
            (1, 0 | 1, 0x10 | 0x28) | (1, 1 | 2, 0x6F) | (1, 3, 0xF0) | (2, 1, 0x2A) => {
                self.write_halves(long, reg, |split, upper| {
                    let half = split.part(operand, upper);
                    split.host(half, 0)
                });
            }
            (1, 2, 0x7F) => {
                for upper in [false, true] {
                    if upper && !long {
                        break;
                    }
                    let half = self.register_part(reg, upper);
                    let value = self.host(half, 0);
                    let target = self.part(operand, upper);
                    self.put(target, value);
                }
            }
            // LDMXCSR, STMXCSR.
            (1, 0, 0xAE) => self.sse_op(insn, reg, operand, None),

            // MOVD, MOVQ, and MOVSS, MOVSD from memory.
            (1, 1, 0x6E) | (1, 2, 0x7E) | (1, 2 | 3, 0x10)
                if insn.pp == 1 || insn.opcode == 0x7E || !is_register(operand) =>
            {
                let operand = match operand {
                    Operand::Register(_) if insn.pp == 2 => self.part(operand, false),
                    _ => operand,
                };
                self.write_halves(false, reg, |split, upper| {
                    let result = split.room(reg, upper, None);
                    split.sse_op(insn, result, operand, None);
                    result
                });
            }
            // MOVD, MOVQ, MOVLPS, MOVHPS to memory or a general register, and
            // PEXTRB, PEXTRW, PEXTRD, PEXTRQ, EXTRACTPS.
            (1, 1, 0x7E | 0xD6) | (1, 0 | 1, 0x13 | 0x17) | (3, 1, 0x14..=0x17) => {
                let half = self.register_part(reg, false);
                let value = self.host(half, 0);
                self.sse_op(insn, value, operand, immediate);
            }
            // PINSRW, PINSRB, PINSRD, PINSRQ, CVTSI2SS, CVTSI2SD.
            (1, 1, 0xC4) | (3, 1, 0x20 | 0x22) | (1, 2 | 3, 0x2A) => {
                self.write_halves(false, reg, |split, upper| {
                    let result = split.room(reg, upper, None);
                    let half = split.part(first, false);
                    split.get(result, half);
                    split.sse_op(insn, result, operand, immediate);
                    result
                });
            }
            // CVTSS2SI and its relatives, PEXTRW.
            (1, 2 | 3, 0x2C | 0x2D) | (1, 1, 0xC5) => {
                let half = self.part(operand, false);
                self.sse_op(insn, reg, half, immediate);
            }
            // UCOMISS, UCOMISD, COMISS, COMISD.
            (1, 0 | 1, 0x2E | 0x2F) => {
                let half = self.register_part(reg, false);
                let value = self.host(half, 0);
                let half = self.part(operand, false);
                self.sse_op(insn, value, half, None);
            }
            // PTEST.
            (2, 1, 0x17) => {
                let half = self.register_part(reg, false);
                let value = self.host(half, 0);
                let half = self.part(operand, false);
                let second = self.whole(half, 1);
                self.sse_op(insn, value, second, None);
            }
            (1, 0 | 1, 0x50) | (1, 1, 0xD7) => self.sign_mask(insn, long, reg, operand),

            // MOVSS, MOVSD, MOVLPS, MOVHPS and their relatives; SQRT, RSQRT, RCP,
            // ADD, MUL, SUB, MIN, DIV, MAX, conversions and rounding of the lowest
            // element; INSERTPS.
            (1, 2 | 3, 0x10 | 0x51..=0x53 | 0x58..=0x5A | 0x5C..=0x5F)
            | (1, 0 | 1, 0x12 | 0x16)
            | (3, 1, 0x0A | 0x0B | 0x21) => {
                self.write_halves(false, reg, |split, upper| {
                    let halves = [first, operand].map(|source| split.part(source, false));
                    split.binary_part(insn, (reg, upper), halves, false, immediate)
                });
            }
            (1, _, 0xC2) => self.compare_numbers(insn, long, reg, [first, operand], byte),

            // SQRT, RSQRT, RCP, CVTDQ2PS, CVTPS2DQ, CVTTPS2DQ, MOVSLDUP, MOVSHDUP,
            // PSHUFD, PSHUFLW, PSHUFHW, PABS, PHMINPOSUW, AESIMC, ROUND,
            // AESKEYGENASSIST.
            (1, 0 | 1, 0x51)
            | (1, 0, 0x52 | 0x53)
            | (1, 0..=2, 0x5B)
            | (1, 2, 0x12 | 0x16)
            | (1, 1..=3, 0x70)
            | (2, 1, 0x1C..=0x1E | 0x41 | 0xDB)
            | (3, 1, 0x08 | 0x09 | 0xDF) => {
                self.write_halves(long, reg, |split, upper| {
                    let half = split.part(operand, upper);
                    split.unary_part(insn, (reg, upper), half, immediate)
                });
            }
            // MOVDDUP reads eight bytes for every half.
            (1, 3, 0x12) => self.write_halves(long, reg, |split, upper| {
                let half = split.part(operand, upper);
                let result = split.room(reg, upper, None);
                split.sse_op(insn, result, half, None);
                result
            }),

            // Shifts by an immediate, with the target in the second field.
            (1, 1, 0x71..=0x73) => self.write_halves(long, source, |split, upper| {
                let half = split.part(operand, upper);
                let result = split.room(source, upper, None);
                split.get(result, half);
                split.sse_op(insn, reg, Operand::Register(result), immediate);
                result
            }),
            // Shifts by the lowest quadword of the operand.
            (1, 1, 0xD1..=0xD3 | 0xE1 | 0xE2 | 0xF1..=0xF3) => {
                let count = self.part(operand, false);
                self.write_halves(long, reg, |split, upper| {
                    let value = split.part(first, upper);
                    split.binary_part(insn, (reg, upper), [value, count], true, None)
                });
            }

            _ if is_binary(insn) => self.write_halves(long, reg, |split, upper| {
                let halves = [first, operand].map(|source| split.part(source, upper));
                let immediate = immediate.map(|byte| half_immediate(insn, byte, upper));
                split.binary_part(insn, (reg, upper), halves, true, immediate)
            }),

            // VPBLENDD.
            (3, 1, 0x02) => self.write_halves(long, reg, |split, upper| {
                let halves = [first, operand].map(|source| split.part(source, upper));
                let lanes = byte >> if upper { 4 } else { 0 };
                let words = (0..4).fold(0, |words, lane| {
                    words | (lanes >> lane & 1) * 3 << (2 * lane)
                });
                split.binary_part(PBLENDW, (reg, upper), halves, true, Some(words))
            }),
            // VBLENDVPS, VBLENDVPD, VPBLENDVB.
            (3, 1, 0x4A..=0x4C) => {
                let mask = Operand::Register(byte.rotate_left(4));
                self.write_halves(long, reg, |split, upper| {
                    let halves = [first, operand].map(|source| split.part(source, upper));
                    let mask = split.part(mask, upper);
                    split.blend_by_signs(insn, halves, mask)
                });
            }

            (2, 1, 0x45..=0x47) => self.shift_by_elements(insn, long, reg, [first, operand]),
            (2, 1, 0x20..=0x25 | 0x30..=0x35) | (1, 0, 0x5A) | (1, 2, 0xE6) => {
                self.convert_to_wider(insn, long, reg, operand);
            }
            (1, 1, 0x5A) | (1, 1 | 3, 0xE6) => self.convert_to_narrower(insn, long, reg, operand),
            (2, 1, 0x13) => self.convert_from_half(long, reg, operand),
            (3, 1, 0x1D) => self.convert_to_half(long, reg, operand, byte),
            (2, 1, 0x96..=0x9F | 0xA6..=0xAF | 0xB6..=0xBF) => {
                self.fuse(insn, long, reg, first, operand);
            }
            _ => {
                if !self.permute(insn, long, reg, [first, operand], byte) {
                    self.sse().missing.get_or_insert(insn);
                }
            }
        }
    }

    /// Host register with `second` where the elements of `mask` have a sign, and
    /// `first` elsewhere.
    fn blend_by_signs(&mut self, insn: Vex, [first, second]: [Operand; 2], mask: Operand) -> u8 {
        let selected = self.spare(1);
        match insn.opcode {
            0x4C => {
                self.get(selected, ZERO);
                let mask = self.whole(mask, 0);
                self.sse_op(PCMPGTB, selected, mask, None);
            }
            opcode => {
                if opcode == 0x4B {
                    let mask = self.whole(mask, 0);
                    self.sse_op(PSHUFD, selected, mask, Some(0xF5));
                } else {
                    self.get(selected, mask);
                }
                self.sse_shift(SHIFT_DWORDS, RIGHT_ARITHMETIC, selected, 31);
            }
        }
        let result = self.spare(0);
        self.get(result, second);
        self.sse_registers(VPAND, result, selected);
        let first = self.whole(first, 2);
        self.sse_op(VPANDN, selected, first, None);
        self.sse_registers(VPOR, result, selected);
        result
    }

    /// `MOVMSKPS`, `MOVMSKPD`, `PMOVMSKB` to general register `target`.
    fn sign_mask(&mut self, insn: Vex, long: bool, target: u8, operand: Operand) {
        let lower = self.part(operand, false);
        if !long {
            let value = self.host(lower, 0);
            return self.sse_registers(insn, target, value);
        }
        let upper = self.part(operand, true);
        let joined = self.spare(0);
        if insn.opcode == 0xD7 {
            let value = self.host(lower, 0);
            self.sse_registers(PMOVMSKB, target, value);
            self.sse_registers(MOVD_LOAD, joined, target);
            let value = self.host(upper, 1);
            self.sse_registers(PMOVMSKB, target, value);
            let general = Operand::Register(target);
            self.sse_op(vex(1, 1, 0xC4), joined, general, Some(1)); // pinsrw
            self.sse_op(MOVD_STORE, joined, general, None);
            return;
        }
        self.get(joined, lower);
        let upper = self.whole(upper, 1);
        if insn.pp == 1 {
            // The upper doublewords of the quadwords
            self.sse_op(SHUFPS, joined, upper, Some(0xDD));
            self.sse_registers(vex(1, 0, 0x50), target, joined);
        } else {
            // Saturation keeps the signs.
            self.sse_op(PACKSSDW, joined, upper, None);
            self.sse_op(PACKSSWB, joined, ZERO, None);
            self.sse_registers(PMOVMSKB, target, joined);
        }
    }
}

fn is_register(operand: Operand) -> bool {
    matches!(operand, Operand::Register(_))
}

/// Whether SSE has the instruction with a first source that is its target and a
/// second one of 16 bytes.
fn is_binary(insn: Vex) -> bool {
    match (insn.map, insn.pp, insn.opcode) {
        // UNPCKL, UNPCKH, AND, ANDN, OR, XOR, ADD, MUL, SUB, MIN, DIV, MAX, SHUF.
        (1, 0 | 1, 0x14 | 0x15 | 0x54..=0x59 | 0x5C..=0x5F | 0xC6) => true,
        // HADD, HSUB, ADDSUB.
        (1, 1 | 3, 0x7C | 0x7D | 0xD0) => true,
        // PUNPCK, PACK, PCMPGT, PCMPEQ.
        (1, 1, 0x60..=0x6D | 0x74..=0x76) => true,
        // All others from PADDQ to PADDD without the shifts.
        (1, 1, 0xD4 | 0xD5 | 0xD8..=0xE0 | 0xE3..=0xE5 | 0xE8..=0xEF) => true,
        (1, 1, 0xF4..=0xF6 | 0xF8..=0xFE) => true,
        // PSHUFB, PHADD, PMADDUBSW, PHSUB, PSIGN, PMULHRSW.
        (2, 1, 0x00..=0x0B) => true,
        // PMULDQ, PCMPEQQ, PACKUSDW, PCMPGTQ, PMIN, PMAX, PMULLD.
        (2, 1, 0x28 | 0x29 | 0x2B | 0x37..=0x40) => true,
        // AESENC, AESENCLAST, AESDEC, AESDECLAST.
        (2, 1, 0xDC..=0xDF) => true,
        // BLENDPS, BLENDPD, PBLENDW, PALIGNR, DPPS, DPPD, MPSADBW, PCLMULQDQ.
        (3, 1, 0x0C..=0x0F | 0x40..=0x42 | 0x44) => true,
        _ => false,
    }
}
