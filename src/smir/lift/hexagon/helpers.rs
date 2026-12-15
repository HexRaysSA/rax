//! Register, address, and control-register helpers

use crate::smir::lift::hexagon::*;
use std::collections::HashSet;

use crate::smir::ir::flags::FlagUpdate;
use crate::smir::ir::ops::{HexDfOp, HexFpOp, HexFpRecipKind, OpKind, SmirOp};
use crate::smir::ir::types::*;
use crate::smir::ir::{
    CallTarget, CallingConv, FunctionAttrs, SmirBlock, SmirFunction, Terminator, TrapKind,
};
use crate::smir::lift::{
    ControlFlow, LiftContext, LiftError, LiftResult, MemoryReader, SmirLifter,
};

// Re-use the existing Hexagon decoder types
use crate::isa::hexagon::decode::{
    AddrMode, CmpKind, DecodedInsn, ExtendKind, MemOpKind, MemOpSrc, MemSign,
    MemWidth as HexMemWidth, ShiftKind,
};
// Direct opcode-level decoding for the ~900 scalar ops that decode to
// `DecodedInsn::Unknown` (handled only by the sem layer in cpu.rs). The lifter
// re-decodes such words via `decode_word` and emits SMIR for the regular
// scalar register ops; see `lift_unknown_op`.
use crate::isa::hexagon::opcode::{DecodedOp, Opcode, decode_word};

impl HexagonLifter {
    /// Create a new Hexagon lifter
    pub fn new(isa: crate::config::HexagonIsa) -> Self {
        HexagonLifter {
            isa,
            pending_hist: None,
            packet_producers: Vec::new(),
            prev_word_ended_packet: true,
            packet_start_pc: 0,
            packet_flow: Default::default(),
            packet_predicates: Default::default(),
            packet_registers: Default::default(),
            packet_vectors: Default::default(),
        }
    }

    /// Create a lifter with default ISA (V68)
    pub fn default_isa() -> Self {
        Self::new(crate::config::HexagonIsa::V68)
    }

    /// Convert Hexagon register to VReg
    pub(crate) fn hex_reg(&self, reg: u8) -> VReg {
        VReg::Arch(ArchReg::Hexagon(HexagonReg::R(reg)))
    }

    pub(crate) fn resolve_new_value_src(&self, field: u8) -> Option<u8> {
        crate::isa::hexagon::decode::scalar_new_source(&self.packet_producers, field)
    }

    /// Convert Hexagon predicate register to VReg
    pub(crate) fn hex_pred(&self, pred: u8) -> VReg {
        VReg::Arch(ArchReg::Hexagon(HexagonReg::P(pred)))
    }

    /// Convert an HVX vector register V0..V31 to an SMIR vector VReg.
    pub(crate) fn hex_v(&self, n: u8) -> VReg {
        VReg::Arch(ArchReg::Hexagon(HexagonReg::V(n)))
    }

    /// Convert an HVX vector predicate register Q0..Q3 to an SMIR vector VReg.
    pub(crate) fn hex_q(&self, n: u8) -> VReg {
        VReg::Arch(ArchReg::Hexagon(HexagonReg::Q(n)))
    }

    /// Convert Hexagon memory width to SMIR memory width
    pub(crate) fn hex_mem_width(&self, width: HexMemWidth) -> MemWidth {
        match width {
            HexMemWidth::Byte => MemWidth::B1,
            HexMemWidth::Half => MemWidth::B2,
            HexMemWidth::Word => MemWidth::B4,
            HexMemWidth::Double => MemWidth::B8,
        }
    }

    /// Convert Hexagon sign extension mode
    pub(crate) fn hex_sign(&self, sign: MemSign) -> SignExtend {
        match sign {
            MemSign::Signed => SignExtend::Sign,
            MemSign::Unsigned => SignExtend::Zero,
        }
    }

    /// Convert Hexagon address mode to SMIR address
    pub(crate) fn hex_addr(&self, addr: &AddrMode, ctx: &mut LiftContext) -> Address {
        match addr {
            AddrMode::Offset { base, offset } => {
                let offset = ctx.extend_imm(*offset);
                Address::BaseOffset {
                    base: self.hex_reg(*base),
                    offset: offset as i64,
                    disp_size: DispSize::Auto,
                }
            }
            AddrMode::PostIncImm { base, offset: _ }
            | AddrMode::PostIncReg { base, .. }
            | AddrMode::PostIncBrev { base, .. }
            | AddrMode::PostIncCircImm { base, .. }
            | AddrMode::PostIncCircReg { base, .. } => {
                // Post-increment: use base address, increment handled separately.
                Address::Direct(self.hex_reg(*base))
            }
            AddrMode::GpOffset { offset } => {
                let offset = ctx.extend_imm(*offset);
                Address::GpRel { offset }
            }
            AddrMode::Abs { addr } => Address::Absolute(*addr as u64),
            AddrMode::RegScaled { base, index, shift } => Address::BaseIndexScale {
                base: Some(self.hex_reg(*base)),
                index: self.hex_reg(*index),
                scale: 1u8 << *shift,
                disp: 0,
                disp_size: DispSize::Auto,
            },
            // `memX(Re=##U6)`: the absolute-set forms also write Re; the
            // interpreter handles that side effect (these reach the lifter only
            // via the rejecting `Load` arm below, which never calls `hex_addr`).
            AddrMode::AbsSet { addr, .. } => Address::Absolute(*addr as u64),
            // `memX(Ru<<#u2+##U6)`: scaled index plus an absolute displacement.
            AddrMode::IndexAbs { index, shift, addr } => Address::BaseIndexScale {
                base: None,
                index: self.hex_reg(*index),
                scale: 1u8 << *shift,
                disp: *addr as i32,
                disp_size: DispSize::Auto,
            },
        }
    }

    /// Modifier (`M0`/`M1`) register for `modsel` as a VReg.
    pub(crate) fn hex_mod(&self, modsel: u8) -> VReg {
        VReg::Arch(ArchReg::Hexagon(HexagonReg::M(modsel & 1)))
    }

    /// Circular-start (`CS0`/`CS1`) register for `modsel` as a VReg.
    pub(crate) fn hex_cs(&self, modsel: u8) -> VReg {
        VReg::Arch(ArchReg::Hexagon(HexagonReg::Cs(modsel & 1)))
    }

    /// Scalar value registers. PC uses packet-relative reads, C4 packs four
    /// P bytes, and C5 is opaque storage shared with the C5:4 high word.
    pub(crate) fn hex_creg_value(&self, idx: u8) -> Option<VReg> {
        let reg = match idx {
            0 => HexagonReg::Sa0,
            1 => HexagonReg::Lc0,
            2 => HexagonReg::Sa1,
            3 => HexagonReg::Lc1,
            5 => HexagonReg::C5,
            6 => HexagonReg::M(0),
            7 => HexagonReg::M(1),
            8 => HexagonReg::Usr,
            10 => HexagonReg::Ugp,
            11 => HexagonReg::Gp,
            12 => HexagonReg::Cs(0),
            13 => HexagonReg::Cs(1),
            16 => HexagonReg::FrameLimit,
            17 => HexagonReg::FrameKey,
            18 => HexagonReg::PktCountLo,
            19 => HexagonReg::PktCountHi,
            14 => HexagonReg::UpCycleLo,
            15 => HexagonReg::UpCycleHi,
            30 => HexagonReg::UTimerLo,
            31 => HexagonReg::UTimerHi,
            _ => return None,
        };
        Some(VReg::Arch(ArchReg::Hexagon(reg)))
    }

    /// Convert Hexagon shift kind to SMIR shift op
    pub(crate) fn hex_shift(&self, kind: ShiftKind) -> ShiftOp {
        match kind {
            ShiftKind::Lsl => ShiftOp::Lsl,
            ShiftKind::Lsr => ShiftOp::Lsr,
            ShiftKind::Asr => ShiftOp::Asr,
        }
    }

    /// Return `addr` shifted by `delta` bytes (for the high half of a `memd`
    /// predicated load/store, EA+4). Only the address modes that the predicated
    /// memory forms produce need handling: `Offset` / `RegScaled` (base+#imm,
    /// base+Rt<<sh) and `Abs` (absolute). For the others we fall back to a value
    /// that the high-half access still computes correctly relative to the base.
    pub(crate) fn offset_addr(&self, addr: &Address, delta: i64) -> Address {
        match addr {
            Address::BaseOffset {
                base,
                offset,
                disp_size,
            } => Address::BaseOffset {
                base: *base,
                offset: offset + delta,
                disp_size: *disp_size,
            },
            Address::Direct(r) => Address::BaseOffset {
                base: *r,
                offset: delta,
                disp_size: DispSize::Auto,
            },
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                disp_size,
            } => Address::BaseIndexScale {
                base: *base,
                index: *index,
                scale: *scale,
                disp: disp + delta as i32,
                disp_size: *disp_size,
            },
            Address::GpRel { offset } => Address::GpRel {
                offset: offset + delta as i32,
            },
            Address::Absolute(a) => Address::Absolute((*a as i64 + delta) as u64),
            Address::PcRel {
                offset,
                disp_size,
                base,
            } => Address::PcRel {
                offset: offset + delta,
                disp_size: *disp_size,
                base: *base,
            },
            // Hexagon never produces x86-specific address forms.
            Address::X86Addr16(_) | Address::X86Addr32(_) | Address::SegmentRel { .. } => {
                addr.clone()
            }
        }
    }

    /// Convert Hexagon compare kind to SMIR condition
    pub(crate) fn hex_cmp_to_cond(&self, kind: CmpKind) -> Condition {
        match kind {
            CmpKind::Eq => Condition::Eq,
            CmpKind::Ne => Condition::Ne,
            CmpKind::Gt => Condition::Sgt,
            CmpKind::Gtu => Condition::Ugt,
            CmpKind::Lte => Condition::Sle,
            CmpKind::Lteu => Condition::Ule,
            CmpKind::Gte => Condition::Sge,
        }
    }

    /// V68 section 3.3.2: every instruction in a packet reads the packet-start
    /// PC. Constant extenders change the offset, never the base. Addresses wrap
    /// in the architectural 32-bit address space.
    pub(crate) fn pcrel_target(
        &self,
        ctx: &mut LiftContext,
        _addr: GuestAddr,
        offset: i32,
    ) -> GuestAddr {
        ctx.take_extended_imm();
        let packet_pc = self.packet_start_pc as u32;
        u64::from(packet_pc.wrapping_add(offset as u32) & !0x3)
    }

    /// Probe each imported scalar opcode with its required prefix or
    /// consumer. The returned failures include later-revision encodings and
    /// .new consumers without producers. This checks recognition and lifting.
    pub fn audit_unlifted_scalar() -> Vec<(&'static str, String)> {
        use crate::isa::hexagon::opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC, opcode_name};
        let mut seen: std::collections::HashSet<&'static str> = std::collections::HashSet::new();
        let mut out: Vec<(&'static str, String)> = Vec::new();
        let all = ENCODINGS_BY_ICLASS
            .iter()
            .flat_map(|t| t.iter())
            .chain(ENCODINGS_MISC.iter());
        for enc in all {
            let name = opcode_name(enc.opcode);
            if name.starts_with("V6_") {
                continue;
            }
            if !seen.insert(name) {
                continue;
            }
            let mut lifter = HexagonLifter::default_isa();
            let mut ctx = LiftContext::new(SourceArch::Hexagon);
            // Zero parse bits describe a duplex container, not the ordinary
            // scalar opcode whose operand coverage is being probed here.
            let word = (enc.value & !0xc000) | 0xc000;
            let prefix_required = crate::isa::hexagon::opcode::extension_field(enc.opcode)
                .is_some_and(|(_, required)| required);
            let packet: &[u32] = if prefix_required {
                &[0x0000_4000, word]
            } else if enc.opcode == Opcode::A4_ext {
                &[0x0000_4000, 0x7800_c000] // R0=##0
            } else {
                &[word]
            };
            let result = packet.iter().enumerate().try_for_each(|(index, part)| {
                lifter
                    .lift_insn(0x1000 + 4 * index as u64, &part.to_le_bytes(), &mut ctx)
                    .map(|_| ())
            });
            match result {
                Ok(()) => {}
                Err(LiftError::Unsupported { mnemonic, .. }) => {
                    out.push((name, mnemonic));
                }
                Err(_) => {
                    out.push((name, "lift_error".to_string()));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(b.0));
        out
    }
}
