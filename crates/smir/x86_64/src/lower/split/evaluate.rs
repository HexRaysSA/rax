//! EVEX instructions without an equivalent sequence of VEX instructions.
//!
//! A helper evaluates the canonical SMIR operations of the register form. For
//! a memory operand, native code loads the transfer slot, and the helper passes
//! it in a register that the instruction does not name. Compress instructions
//! with a memory destination leave their result in the slot, and native code
//! stores it.

use super::super::avx10::{HelperResults, X86_STATUS_FLAGS};
use super::X86_64Lowerer;
use super::encoding::Evex;
use super::unsupported;
use crate::{
    LowerError, X86_GUEST_K_OFFSET, X86_GUEST_MXCSR_OFFSET, X86_GUEST_VECTOR_SCRATCH_OFFSET,
    X86_GUEST_ZMM_OFFSET,
};
use rax_smir::ir::memory::FlatMemory;
use rax_smir::ir::ops::{OpKind, SmirOp};
#[cfg(feature = "smir-jit")]
use rax_smir::ir::types::VecElementType;
use rax_smir::ir::types::{ArchReg, VReg, X86Reg};
use rax_smir_interpreter::context::{ArchRegState, SmirContext};
use rax_smir_interpreter::interpret::SmirInterpreter;

/// Role of the operand in `r/m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Role {
    Vector,
    General,
    /// The memory form stores the only result there.
    Stored,
    /// 128-bit source of an instruction for four registers. It has no register
    /// form.
    FourIterations,
}

/// Memory operand of the evaluated register form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Substitute {
    /// Register that stands for the operand.
    register: u8,
    role: Role,
    /// Bytes of the operand.
    bytes: u8,
    /// Whether every element of the vector receives the operand.
    broadcast: bool,
}

/// Operations of one instruction and the registers that they use.
#[derive(Debug)]
pub(super) struct Evaluation {
    operations: Vec<SmirOp>,
    substitute: Option<Substitute>,
    vector_inputs: u32,
    vector_results: u32,
    general_inputs: u32,
    general_results: u32,
    opmask_results: u8,
    /// Whether the instruction sets all status flags.
    writes_flags: bool,
    raises_exceptions: bool,
}

impl Evaluation {
    /// Bytes of the memory operand.
    pub(super) fn memory_bytes(&self) -> u32 {
        self.substitute
            .map_or(0, |substitute| substitute.bytes.into())
    }

    pub(super) fn raises_exceptions(&self) -> bool {
        self.raises_exceptions
    }

    /// Whether the helper leaves the result in the transfer slot.
    pub(super) fn stores(&self) -> bool {
        self.substitute
            .is_some_and(|substitute| substitute.role == Role::Stored)
    }
}

/// Operand in `r/m` of an instruction that the helper evaluates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Source {
    /// Bytes of the memory form. Zero when there is no memory form here.
    bytes: u32,
    role: Role,
    /// Whether MXCSR controls the operation.
    floating_point: bool,
}

/// Operand of the instructions that the helper evaluates.
///
/// The table names every accepted opcode, so that an instruction with another
/// kind of operand or result stays with the interpreter.
fn source(insn: &Evex) -> Option<Source> {
    let vector = insn.vector_bytes();
    let wide = insn.wide_element();
    let broadcast = insn.b && insn.memory;
    // Tuple types: full, half and quarter vectors with embedded broadcast.
    let tuple = |element: u32, divisor: u32| {
        if broadcast { element } else { vector / divisor }
    };
    let full = |element| tuple(element, 1);
    // Quadword results from the element that EVEX.W selects.
    let widened = if insn.w { full(8) } else { tuple(4, 2) };
    let vector_operand = |bytes, floating_point| Source {
        bytes,
        role: Role::Vector,
        floating_point,
    };
    let four_iterations = |floating_point| {
        Some(Source {
            role: Role::FourIterations,
            ..vector_operand(16, floating_point)
        })
    };
    let float = |bytes| Some(vector_operand(bytes, true));
    let integer = |bytes| Some(vector_operand(bytes, false));
    // The scalar forms of these FP16 opcodes have an odd number.
    let half_precision = if insn.opcode & 1 == 0 { full(2) } else { 2 };

    match (insn.map, insn.pp, insn.opcode) {
        // VCVT[T]PS2UDQ, VCVT[T]PD2UDQ.
        (1, 0, 0x78 | 0x79) => float(full(wide)),
        // VCVT[T]PS2UQQ, VCVT[T]PD2UQQ, VCVT[T]PS2QQ, VCVT[T]PD2QQ.
        (1, 1, 0x78..=0x7B) => float(widened),
        // VCVT[T]SS2USI, VCVT[T]SD2USI.
        (1, 2, 0x78 | 0x79) => float(4),
        (1, 3, 0x78 | 0x79) => float(8),
        // VCVTUDQ2PD, VCVTUQQ2PD, VCVTUDQ2PS, VCVTUQQ2PS.
        (1, 2, 0x7A) => float(widened),
        (1, 3, 0x7A) => float(full(wide)),
        // VCVTQQ2PS, VCVTQQ2PD.
        (1, 0, 0x5B) | (1, 2, 0xE6) if insn.w => float(full(8)),
        // VCVTDQ2PD, for the ignored rounding control of the register form.
        (1, 2, 0xE6) => float(tuple(4, 2)),

        // VSCALEF, VGETEXP, VRCP14, VRSQRT14.
        (2, 1, 0x2C | 0x42 | 0x4C | 0x4E) => float(full(wide)),
        (2, 1, 0x2D | 0x43 | 0x4D | 0x4F) => float(wide),
        // VPDPBSSD, VPDPBSUD, VPDPBUUD, VPDPWUSD and their relatives.
        (2, 0 | 2 | 3, 0x50 | 0x51) | (2, 0..=2, 0xD2 | 0xD3) if !insn.w => integer(full(4)),
        // VPDPWSSDS, VDPBF16PS, VCVTNE2PS2BF16, VCVTNEPS2BF16.
        (2, 1, 0x53) | (2, 2, 0x52) | (2, 2 | 3, 0x72) if !insn.w => integer(full(4)),
        // VPCONFLICT, VP2INTERSECT, VPMULTISHIFTQB, VPMADD52LUQ, VPMADD52HUQ.
        (2, 1, 0xC4) | (2, 3, 0x68) => integer(full(wide)),
        (2, 1, 0x83 | 0xB4 | 0xB5) if insn.w => integer(full(8)),
        // VPEXPANDB, VPEXPANDW, VEXPANDPS, VEXPANDPD, VPEXPANDD, VPEXPANDQ.
        (2, 1, 0x62 | 0x88 | 0x89) => integer(vector),
        // VPCOMPRESSB, VPCOMPRESSW, VCOMPRESSPS, VCOMPRESSPD, VPCOMPRESSD/Q.
        (2, 1, 0x63 | 0x8A | 0x8B) => Some(Source {
            role: Role::Stored,
            ..vector_operand(vector, false)
        }),
        // VEXP2, VRCP28, VRSQRT28.
        (2, 1, 0xC8 | 0xCA | 0xCC) => float(full(wide)),
        (2, 1, 0xCB | 0xCD) => float(wide),
        // VP4DPWSSD, VP4DPWSSDS.
        (2, 3, 0x52 | 0x53) if insn.memory && !insn.w => four_iterations(false),
        // V4FMADDPS, V4FMADDSS, V4FNMADDPS, V4FNMADDSS.
        (2, 3, 0x9A | 0x9B | 0xAA | 0xAB) if insn.memory && !insn.w => four_iterations(true),
        // VPSHUFBITQMB, VGF2P8MULB, VAESENC to VAESDECLAST.
        (2, 1, 0x8F | 0xCF | 0xDC..=0xDF) => integer(vector),

        // VRNDSCALE, VGETMANT, VRANGE, VFIXUPIMM, VREDUCE, VFPCLASS.
        (3, 1, 0x08) => float(full(4)),
        (3, 1, 0x09) => float(full(8)),
        (3, 1, 0x0A) => float(4),
        (3, 1, 0x0B) => float(8),
        (3, 1, 0x26 | 0x50 | 0x54 | 0x56) => float(full(wide)),
        (3, 1, 0x27 | 0x51 | 0x55 | 0x57) => float(wide),
        (3, 1, 0x66) => integer(full(wide)),
        (3, 1, 0x67) => integer(wide),
        // The FP16 forms of the same operations and VCMPPH, VCMPSH.
        (3, 0, 0x08 | 0x26 | 0x56 | 0xC2) => float(full(2)),
        (3, 0, 0x0A | 0x27 | 0x57) | (3, 2, 0xC2) => float(2),
        (3, 0, 0x66) => integer(full(2)),
        (3, 0, 0x67) => integer(2),
        // VPCLMULQDQ, VDBPSADBW, VMPSADBW.
        (3, 1, 0x44 | 0x42) | (3, 2, 0x42) => integer(vector),
        // VGF2P8AFFINEQB, VGF2P8AFFINEINVQB.
        (3, 1, 0xCE | 0xCF) if insn.w => integer(full(8)),
        // VMINMAXPS, VMINMAXPD, VMINMAXPH, VMINMAXBF16 and the scalar forms.
        (3, 1, 0x52) => float(full(wide)),
        (3, 1, 0x53) => float(wide),
        (3, 0, 0x52) => float(full(2)),
        (3, 0, 0x53) => float(2),
        (3, 3, 0x52) => integer(full(2)),

        // VSQRTPH, VADDPH, VMULPH, VSUBPH, VMINPH, VDIVPH, VMAXPH.
        (5, 0, 0x51 | 0x58 | 0x59 | 0x5C..=0x5F) => float(full(2)),
        (5, 2, 0x51 | 0x58 | 0x59 | 0x5C..=0x5F) => float(2),
        // VUCOMISH, VCOMISH.
        (5, 0, 0x2E | 0x2F) => float(2),
        // VCVTPH2PD, VCVTPD2PH, VCVTSH2SD, VCVTSD2SH.
        (5, 0, 0x5A) => float(tuple(2, 4)),
        (5, 1, 0x5A) => float(full(8)),
        (5, 2, 0x5A) => float(2),
        (5, 3, 0x5A) => float(8),
        // VCVTDQ2PH, VCVTQQ2PH, VCVTPH2DQ, VCVTTPH2DQ.
        (5, 0, 0x5B) => float(full(wide)),
        (5, 1 | 2, 0x5B) => float(tuple(2, 2)),
        // VCVTPS2PHX, VCVTSS2SH.
        (5, 1, 0x1D) => float(full(4)),
        (5, 0, 0x1D) => float(4),
        // VCVT[T]PH2UDQ, VCVT[T]PH2UQQ, VCVT[T]PH2QQ, VCVT[T]SH2USI.
        (5, 0, 0x78 | 0x79) => float(tuple(2, 2)),
        (5, 1, 0x78..=0x7B) => float(tuple(2, 4)),
        (5, 2, 0x78 | 0x79 | 0x2C | 0x2D) => float(2),
        // VCVTUDQ2PH, VCVTUQQ2PH.
        (5, 3, 0x7A) => float(full(wide)),
        // VCVT[T]PH2UW, VCVT[T]PH2W, VCVTW2PH, VCVTUW2PH.
        (5, 0 | 1, 0x7C) | (5, _, 0x7D) => float(full(2)),
        // VCVTSI2SH, VCVTUSI2SH.
        (5, 2, 0x2A | 0x7B) => Some(Source {
            bytes: wide,
            role: Role::General,
            floating_point: true,
        }),
        // VMOVSH between registers. The memory form has other elements above.
        (5, 2, 0x10 | 0x11) => integer(0),
        // VMOVW.
        (5, 1, 0x6E) => Some(Source {
            bytes: 2,
            role: Role::General,
            floating_point: false,
        }),
        (5, 1, 0x7E) => integer(0),
        // VCVTT[S]PS2DQS, VCVTT[S]PS2QQS and the unsigned and double-precision
        // forms.
        (5, 0, 0x6C | 0x6D) => float(full(wide)),
        (5, 1, 0x6C | 0x6D) => float(widened),
        // VCVTTSS2SIS, VCVTTSD2SIS, VCVTTSS2USIS, VCVTTSD2USIS.
        (5, 2, 0x6C | 0x6D) => float(4),
        (5, 3, 0x6C | 0x6D) => float(8),
        // VCVT[T]PS2IBS, VCVT[T]PH2IBS, VCVT[T]BF162IBS and the unsigned forms.
        (5, 1, 0x68..=0x6B) => float(full(4)),
        (5, 0, 0x68..=0x6B) => float(full(2)),
        (5, 3, 0x68..=0x6B) => integer(full(2)),

        // VCVTPH2PSX, VCVTSH2SS.
        (6, 1, 0x13) => float(tuple(2, 2)),
        (6, 0, 0x13) => float(2),
        // VSCALEFPH, VGETEXPPH, VRCPPH, VRSQRTPH and the scalar forms.
        (6, 1, 0x2C | 0x2D | 0x42 | 0x43 | 0x4C..=0x4F) => float(half_precision),
        // VFMADD, VFMSUB, VFNMADD, VFNMSUB, VFMADDSUB, VFMSUBADD.
        (6, 1, 0x96..=0x98 | 0xA6..=0xA8 | 0xB6..=0xB8) => float(full(2)),
        (6, 1, 0x99..=0x9F | 0xA9..=0xAF | 0xB9..=0xBF) => float(half_precision),
        // VFMADDCPH, VFCMADDCPH, VFMULCPH, VFCMULCPH and the scalar forms.
        (6, 2 | 3, 0x56 | 0xD6) => float(full(4)),
        (6, 2 | 3, 0x57 | 0xD7) => float(4),
        _ => None,
    }
}

/// `insn` with the register `number` as its `r/m` operand.
#[cfg(feature = "smir-jit")]
fn register_form(bytes: &[u8], number: u8) -> [u8; 8] {
    let mut form = [0u8; 8];
    // Prefix, opcode, ModRM and the immediate at the end of the instruction.
    form[..6].copy_from_slice(&bytes[..6]);
    // B and X extend the register and are inverted. U is set.
    let extension = (((!number >> 3) & 1) << 5) | (((!number >> 4) & 1) << 6);
    form[1] = (form[1] & !0x68) | extension;
    form[2] |= 0x04;
    form[3] &= !0x10;
    form[5] = 0xC0 | (form[5] & 0x38) | (number & 7);
    if form[1] & 7 == 3 {
        form[6] = bytes[bytes.len() - 1];
    }
    form
}

/// Evaluation of the instruction at the end of `bytes`, whose EVEX prefix
/// starts the slice and whose fields are `insn`.
#[cfg(feature = "smir-jit")]
pub(super) fn evaluation(
    bytes: &[u8],
    insn: &Evex,
    mode64: bool,
) -> Result<&'static Evaluation, LowerError> {
    let source = source(insn).ok_or_else(|| unsupported("no evaluated form"))?;
    let (form, substitute) = if insn.memory {
        if source.bytes == 0 {
            return Err(unsupported("no evaluated memory form"));
        }
        let is_operand = |number: u8| match source.role {
            Role::General => false,
            // Four registers from an aligned number are sources.
            Role::FourIterations => number == insn.reg || number / 4 == insn.source / 4,
            Role::Vector | Role::Stored => number == insn.reg || number == insn.source,
        };
        let register = (0..8)
            .find(|&number| !is_operand(number))
            .ok_or_else(|| unsupported("no free register"))?;
        let substitute = Substitute {
            register,
            role: source.role,
            bytes: source.bytes as u8,
            broadcast: insn.b,
        };
        let mut form = register_form(bytes, register);
        match source.role {
            // The register is not an operand of the instruction. Zeroing keeps
            // its value out of the result.
            Role::Stored if insn.mask != 0 => form[3] |= 0x80,
            // Memory at the address in RAX.
            Role::FourIterations => {
                form[1] |= 0x60;
                form[5] &= 0x38;
            }
            _ => {}
        }
        (form, Some(substitute))
    } else {
        let mut form = [0u8; 8];
        form.get_mut(..bytes.len())
            .ok_or_else(|| unsupported("instruction length"))?
            .copy_from_slice(bytes);
        (form, None)
    };
    intern(form, substitute, source.floating_point, mode64)
}

/// Evaluation of a legacy instruction for SHA or GF(2^8) arithmetic.
#[cfg(feature = "smir-jit")]
pub(super) fn legacy_evaluation(
    insn: &Evex,
    mode64: bool,
) -> Result<&'static Evaluation, LowerError> {
    match (insn.map, insn.pp, insn.opcode) {
        // SHA1NEXTE, SHA1MSG1, SHA1MSG2, SHA256RNDS2, SHA256MSG1, SHA256MSG2.
        (2, 0, 0xC8..=0xCD) => {}
        // SHA1RNDS4.
        (3, 0, 0xCC) => {}
        // GF2P8MULB, GF2P8AFFINEQB, GF2P8AFFINEINVQB.
        (2, 1, 0xCF) | (3, 1, 0xCE | 0xCF) => {}
        _ => return Err(unsupported("no evaluated form")),
    }
    let escape = if insn.map == 2 { 0x38 } else { 0x3A };
    // XMM0 is an implicit operand of SHA256RNDS2.
    let substitute = insn.memory.then_some(Substitute {
        register: if insn.reg == 1 { 2 } else { 1 },
        role: Role::Vector,
        bytes: 16,
        broadcast: false,
    });
    let rm = substitute.map_or(insn.rm, |substitute| substitute.register);
    let rex = 0x40 | (insn.reg >> 3) << 2 | rm >> 3;
    let modrm = 0xC0 | (insn.reg & 7) << 3 | (rm & 7);
    let (opcode, immediate) = (insn.opcode, insn.immediate);
    let mut form = [0u8; 8];
    let prefixes = [(insn.pp == 1, 0x66), (mode64, rex)];
    let bytes = prefixes
        .into_iter()
        .filter_map(|(present, byte)| present.then_some(byte))
        .chain([0x0F, escape, opcode, modrm, immediate]);
    for (target, byte) in form.iter_mut().zip(bytes) {
        *target = byte;
    }
    intern(form, substitute, false, mode64)
}

/// The evaluation of the register form `form`.
#[cfg(feature = "smir-jit")]
fn intern(
    form: [u8; 8],
    substitute: Option<Substitute>,
    raises_exceptions: bool,
    mode64: bool,
) -> Result<&'static Evaluation, LowerError> {
    use std::collections::HashMap;
    use std::sync::Mutex;

    /// Evaluations live as long as the process, since native code refers to
    /// them. The limit bounds the memory that guest code can claim. Programs
    /// use few distinct encodings, and the interpreter runs any others.
    const LIMIT: usize = 1 << 15;
    type Key = ([u8; 8], Option<Substitute>, bool);
    static EVALUATIONS: Mutex<Option<HashMap<Key, &'static Evaluation>>> = Mutex::new(None);

    let key = (form, substitute, mode64);
    let mut evaluations = EVALUATIONS.lock().unwrap_or_else(|lock| lock.into_inner());
    let evaluations = evaluations.get_or_insert_with(HashMap::new);
    if let Some(&evaluation) = evaluations.get(&key) {
        return Ok(evaluation);
    }
    if evaluations.len() >= LIMIT {
        return Err(unsupported("too many evaluated instructions"));
    }
    let evaluation = Evaluation {
        raises_exceptions,
        ..lift(&form, substitute, mode64)?
    };
    let evaluation: &'static Evaluation = Box::leak(Box::new(evaluation));
    evaluations.insert(key, evaluation);
    Ok(evaluation)
}

#[cfg(not(feature = "smir-jit"))]
pub(super) fn legacy_evaluation(
    _insn: &Evex,
    _mode64: bool,
) -> Result<&'static Evaluation, LowerError> {
    Err(unsupported("no x86-64 lifter"))
}

#[cfg(not(feature = "smir-jit"))]
pub(super) fn evaluation(
    _bytes: &[u8],
    insn: &Evex,
    _mode64: bool,
) -> Result<&'static Evaluation, LowerError> {
    let _ = source(insn);
    Err(unsupported("no x86-64 lifter"))
}

/// Lift the register form and check that its operations only compute.
#[cfg(feature = "smir-jit")]
fn lift(
    form: &[u8; 8],
    substitute: Option<Substitute>,
    mode64: bool,
) -> Result<Evaluation, LowerError> {
    use rax_smir::ir::X86LiftMode;
    use rax_smir::ir::types::SourceArch;
    use rax_smir::lift::x86_64::X86_64Lifter;
    use rax_smir::lift::{ControlFlow, LiftContext, SmirLifter};

    let mut lifter = X86_64Lifter::strict();
    if !mode64 {
        lifter.set_mode(X86LiftMode::Mode32);
    }
    let mut context = LiftContext::new(SourceArch::X86_64);
    let lifted = lifter
        .lift_insn(0, form, &mut context)
        .map_err(|error| unsupported(&format!("evaluated form: {error:?}")))?;
    if !matches!(
        lifted.control_flow,
        ControlFlow::Fallthrough | ControlFlow::NextInsn
    ) {
        return Err(unsupported("evaluated form changes the control flow"));
    }
    let mut operations = lifted.ops;
    // The block has the guard in front of the instruction.
    operations.retain(|op| !op.is_x86_apx_guard());
    // VCVTPH2PSX records a denormal operand only if it comes from a broadcast,
    // which the register form does not show.
    if substitute.is_some_and(|substitute| substitute.broadcast) {
        for op in &mut operations {
            if let OpKind::X86PackedFpConvert {
                from: VecElementType::F16,
                report_fp16_denormal,
                ..
            } = &mut op.kind
            {
                *report_fp16_denormal = true;
            }
        }
    }
    if let Some(substitute) = substitute
        && substitute.role == Role::FourIterations
    {
        operations = vec![without_load(operations, substitute.register)?];
    }
    let mut evaluation = Evaluation {
        operations,
        substitute,
        vector_inputs: 0,
        vector_results: 0,
        general_inputs: 0,
        general_results: 0,
        opmask_results: 0,
        writes_flags: false,
        raises_exceptions: false,
    };
    for op in &evaluation.operations {
        let kind = &op.kind;
        if matches!(kind, OpKind::X86FpCompare { .. }) {
            evaluation.writes_flags = true;
        } else if kind.reads_memory()
            || kind.writes_memory()
            || !kind.flags_written().is_empty()
            || !kind.flags_read().is_empty()
        {
            return Err(unsupported("evaluated form has other effects"));
        }
        for register in kind.source_vregs() {
            match register {
                VReg::Virtual(_) | VReg::Imm(_) => {}
                VReg::Arch(ArchReg::X86(X86Reg::K(_))) => {}
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n))) => {
                    evaluation.vector_inputs |= 1 << n;
                }
                VReg::Arch(ArchReg::X86(register)) => {
                    evaluation.general_inputs |= 1 << general_number(register)?;
                }
                _ => return Err(unsupported("evaluated operand")),
            }
        }
        for register in kind.dests() {
            match register {
                VReg::Virtual(_) => {}
                VReg::Arch(ArchReg::X86(X86Reg::K(n))) => evaluation.opmask_results |= 1 << n,
                VReg::Arch(ArchReg::X86(X86Reg::Xmm(n) | X86Reg::Ymm(n) | X86Reg::Zmm(n))) => {
                    evaluation.vector_results |= 1 << n;
                }
                VReg::Arch(ArchReg::X86(register)) => {
                    evaluation.general_results |= 1 << general_number(register)?;
                }
                _ => return Err(unsupported("evaluated result")),
            }
        }
    }
    if let Some(substitute) = substitute
        && substitute.role == Role::Stored
    {
        // The only result goes to the transfer slot.
        let register = 1 << substitute.register;
        if evaluation.vector_results != register || evaluation.general_results != 0 {
            return Err(unsupported("evaluated form with another result"));
        }
        evaluation.vector_results = 0;
        evaluation.vector_inputs &= !register;
        return Ok(evaluation);
    }
    // A result may keep a part of the old register.
    evaluation.vector_inputs |= evaluation.vector_results;
    evaluation.general_inputs |= evaluation.general_results;
    if let Some(substitute) = substitute {
        let results = if substitute.role == Role::General {
            evaluation.general_results
        } else {
            evaluation.vector_results
        };
        if results >> substitute.register & 1 != 0 {
            return Err(unsupported("evaluated form writes its operand"));
        }
    }
    Ok(evaluation)
}

/// The operation of an instruction for four registers, with `register` instead
/// of its loaded operand. The other operations only load that operand.
#[cfg(feature = "smir-jit")]
fn without_load(mut operations: Vec<SmirOp>, register: u8) -> Result<SmirOp, LowerError> {
    let mut operation = operations
        .pop()
        .ok_or_else(|| unsupported("evaluated form without operations"))?;
    let (OpKind::X86FourFma { mem, .. } | OpKind::X86FourDotProduct { mem, .. }) =
        &mut operation.kind
    else {
        return Err(unsupported("evaluated form with another operation"));
    };
    let loads_operand = |op: &SmirOp| op.kind.dests().into_iter().any(|dst| dst == *mem);
    let only_virtual = |op: &SmirOp| {
        op.kind
            .dests()
            .into_iter()
            .all(|dst| matches!(dst, VReg::Virtual(_)))
    };
    if !operations.last().is_some_and(loads_operand) || !operations.iter().all(only_virtual) {
        return Err(unsupported("evaluated form with another operand"));
    }
    *mem = VReg::Arch(ArchReg::X86(X86Reg::Xmm(register)));
    Ok(operation)
}

#[cfg(feature = "smir-jit")]
fn general_number(register: X86Reg) -> Result<u8, LowerError> {
    (0..32)
        .find(|&number| X86Reg::gpr(number) == register)
        .ok_or_else(|| unsupported("evaluated register"))
}

/// Guest state that the helper reads and writes.
#[derive(Clone, Copy)]
struct GuestState(*mut u8);

impl GuestState {
    /// # Safety
    /// `offset..offset + 8 * N` lies in the state.
    unsafe fn read<const N: usize>(self, offset: i32) -> [u64; N] {
        // SAFETY: the caller guarantees the range, and any bytes are valid.
        unsafe {
            self.0
                .add(offset as usize)
                .cast::<[u64; N]>()
                .read_unaligned()
        }
    }

    /// # Safety
    /// `offset..offset + 8 * N` lies in the state.
    unsafe fn write<const N: usize>(self, offset: i32, value: [u64; N]) {
        // SAFETY: the caller guarantees the range.
        unsafe {
            self.0
                .add(offset as usize)
                .cast::<[u64; N]>()
                .write_unaligned(value);
        }
    }
}

fn members(set: u32) -> impl Iterator<Item = u8> {
    (0..32).filter(move |&number| set >> number & 1 != 0)
}

/// Vector that the memory operand in the transfer slot stands for.
fn operand_vector(slot: [u64; 8], substitute: Substitute) -> [u64; 8] {
    if !substitute.broadcast {
        return slot;
    }
    let element = match substitute.bytes {
        2 => (slot[0] & 0xFFFF) * 0x0001_0001_0001_0001,
        4 => (slot[0] & 0xFFFF_FFFF) * 0x0000_0001_0000_0001,
        _ => slot[0],
    };
    [element; 8]
}

/// Evaluate one instruction on the guest state.
///
/// # Safety
/// `state` points to the live `GuestRegs` of the calling native code, which
/// has stored every register there, and `evaluation` comes from
/// [`evaluation`].
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
unsafe fn evaluate(state: *mut u8, evaluation: *const Evaluation) {
    let state = GuestState(state);
    // SAFETY: evaluations are never freed or changed.
    let evaluation = unsafe { &*evaluation };
    let vector = |number: u8| X86_GUEST_ZMM_OFFSET + i32::from(number) * 64;

    let mut context = SmirContext::new_x86_64();
    let ArchRegState::X86_64(registers) = &mut context.arch_regs else {
        unreachable!("an x86-64 context has x86-64 registers");
    };
    // SAFETY: all offsets are fields of `GuestRegs`, and vector, opmask and
    // general register numbers are below 32, 8 and 32.
    unsafe {
        registers.mxcsr = state
            .0
            .add(X86_GUEST_MXCSR_OFFSET as usize)
            .cast::<u32>()
            .read_unaligned();
        registers.k = state.read(X86_GUEST_K_OFFSET);
        for number in members(evaluation.vector_inputs) {
            let value: [u64; 8] = state.read(vector(number));
            registers.xmm[usize::from(number)][..8].copy_from_slice(&value);
        }
        for number in members(evaluation.general_inputs) {
            let [value] = state.read(i32::from(number) * 8);
            registers.gpr[usize::from(number)] = value;
        }
        if let Some(substitute) = evaluation.substitute
            && substitute.role != Role::Stored
        {
            let slot: [u64; 8] = state.read(X86_GUEST_VECTOR_SCRATCH_OFFSET);
            let register = usize::from(substitute.register);
            if substitute.role == Role::General {
                registers.gpr[register] = slot[0];
            } else {
                registers.xmm[register][..8].copy_from_slice(&operand_vector(slot, substitute));
            }
        }
    }

    let interpreter = SmirInterpreter::new();
    let mut memory = FlatMemory::new(0);
    for op in &evaluation.operations {
        let result = interpreter.execute_op(&mut context, &mut memory, op);
        debug_assert!(result.is_ok() && context.exit_reason.is_none(), "{op:?}");
    }

    let ArchRegState::X86_64(registers) = &context.arch_regs else {
        unreachable!("an x86-64 context has x86-64 registers");
    };
    // SAFETY: as above.
    unsafe {
        state
            .0
            .add(X86_GUEST_MXCSR_OFFSET as usize)
            .cast::<u32>()
            .write_unaligned(registers.mxcsr);
        let result = |number: u8| -> [u64; 8] {
            std::array::from_fn(|n| registers.xmm[usize::from(number)][n])
        };
        for number in members(evaluation.vector_results) {
            state.write(vector(number), result(number));
        }
        if let Some(substitute) = evaluation.substitute
            && substitute.role == Role::Stored
        {
            state.write(X86_GUEST_VECTOR_SCRATCH_OFFSET, result(substitute.register));
        }
        for number in members(evaluation.opmask_results.into()) {
            let offset = X86_GUEST_K_OFFSET + i32::from(number) * 8;
            state.write(offset, [registers.k[usize::from(number)]]);
        }
        for number in members(evaluation.general_results) {
            let value = registers.gpr[usize::from(number)];
            state.write(i32::from(number) * 8, [value]);
        }
    }
    if evaluation.writes_flags {
        context.flags.materialize_all();
        let flags = context.flags.materialized.to_rflags() & u64::from(X86_STATUS_FLAGS);
        // SAFETY: the transfer slot is a field of `GuestRegs`.
        unsafe { state.write(X86_GUEST_VECTOR_SCRATCH_OFFSET, [flags]) };
    }
}

#[cfg(target_arch = "x86_64")]
extern "sysv64" fn rax_x86_evaluate_vector(state: *mut u8, evaluation: *const Evaluation) {
    // SAFETY: only native code from `emit_evaluation` calls this function.
    unsafe { evaluate(state, evaluation) }
}

#[cfg(not(target_arch = "x86_64"))]
extern "C" fn rax_x86_evaluate_vector(state: *mut u8, evaluation: *const Evaluation) {
    // SAFETY: as above.
    unsafe { evaluate(state, evaluation) }
}

impl X86_64Lowerer {
    /// Call the helper for one instruction. A memory operand is in the
    /// transfer slot.
    pub(super) fn emit_evaluation(&mut self, evaluation: &'static Evaluation) {
        self.emit_vector_helper_call(
            rax_x86_evaluate_vector as *const () as u64,
            &[std::ptr::from_ref(evaluation) as u64],
            HelperResults {
                rbp: evaluation.general_results >> 5 & 1 != 0,
                flags: evaluation.writes_flags,
            },
        );
    }
}

#[cfg(all(test, feature = "smir-jit"))]
mod tests {
    use super::super::narrow::Narrow;
    use super::*;
    use rax_smir::ir::X86InstructionBytes;

    #[test]
    fn register_form_replaces_only_the_memory_operand() {
        // vscalefps zmm9{k1}{z}, zmm12, [r13+r14*4+64]
        let packed = [0x62, 0x12, 0x1D, 0xC9, 0x2C, 0x4C, 0xB5, 0x01];
        // The same instruction with zmm3 and zmm18.
        assert_eq!(
            register_form(&packed, 3),
            [0x62, 0x72, 0x1D, 0xC9, 0x2C, 0xCB, 0, 0]
        );
        assert_eq!(
            register_form(&packed, 18),
            [0x62, 0x32, 0x1D, 0xC9, 0x2C, 0xCA, 0, 0]
        );
        // vfixupimmps zmm1, zmm2, dword [rax+0x12345678]{1to16}, 5
        let broadcast = [
            0x62, 0xF3, 0x6D, 0x58, 0x54, 0x88, 0x78, 0x56, 0x34, 0x12, 0x05,
        ];
        assert_eq!(
            register_form(&broadcast, 0),
            [0x62, 0xF3, 0x6D, 0x48, 0x54, 0xC8, 0x05, 0]
        );
    }

    fn legacy(bytes: &[u8]) -> Result<&'static Evaluation, LowerError> {
        let insn = X86InstructionBytes::new(bytes).unwrap();
        legacy_evaluation(&Narrow::parse(&insn, true).unwrap().insn, true)
    }

    #[test]
    fn legacy_evaluations_pass_the_memory_operand_in_a_free_register() {
        // sha256rnds2 xmm1, [rax] also reads xmm0.
        let evaluation = legacy(&[0x0F, 0x38, 0xCB, 0x08]).unwrap();
        assert_eq!(
            evaluation.substitute.map(|operand| operand.register),
            Some(2)
        );
        assert_eq!(evaluation.vector_inputs & 0b11, 0b11);
        assert_eq!(evaluation.vector_results, 1 << 1);
        // sha256rnds2 xmm9, xmm10
        let evaluation = legacy(&[0x45, 0x0F, 0x38, 0xCB, 0xCA]).unwrap();
        assert_eq!(evaluation.substitute, None);
        assert_eq!(evaluation.vector_inputs, 1 | 1 << 9 | 1 << 10);
        assert_eq!(evaluation.vector_results, 1 << 9);
        // pshufb xmm1, xmm2 has no evaluated form.
        assert!(legacy(&[0x66, 0x0F, 0x38, 0x00, 0xCA]).is_err());
    }
}
