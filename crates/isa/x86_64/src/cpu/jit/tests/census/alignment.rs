//! Alignment of 128-bit memory operands of SSE instructions without a VEX or
//! EVEX prefix.
//!
//! Intel SDM Vol. 2A, 2.4 "Instruction Exception Specification": a legacy SSE
//! instruction of exception types 1, 2 and 4 raises #GP(0) if its 128-bit memory
//! operand is not aligned to 16 bytes. The instructions for unaligned data, the
//! packed string comparisons and the scalar instructions (types 3 and 5) have no
//! such rule.

use super::machine::{Direct, Machine, Mode};
use rax_smir::ir::ops::OpKind;
use rax_smir::ir::types::SourceArch;
use rax_smir::lift::x86_64::X86_64Lifter;
use rax_smir::lift::{LiftContext, SmirLifter};

const NP: &[u8] = &[];
const P66: &[u8] = &[0x66];
const PF2: &[u8] = &[0xF2];
const PF3: &[u8] = &[0xF3];

const MAP_0F: &[u8] = &[0x0F];
const MAP_0F38: &[u8] = &[0x0F, 0x38];
const MAP_0F3A: &[u8] = &[0x0F, 0x3A];

/// Mandatory prefix, opcode map and first and last opcode of a range.
type Range = (&'static [u8], &'static [u8], u8, u8);

/// Instructions whose operand must be aligned.
const ALIGNED: &[Range] = &[
    // MOVSLDUP and MOVSHDUP.
    (PF3, MAP_0F, 0x12, 0x12),
    (PF3, MAP_0F, 0x16, 0x16),
    // UNPCKLPS to UNPCKHPD.
    (NP, MAP_0F, 0x14, 0x15),
    (P66, MAP_0F, 0x14, 0x15),
    // MOVAPS and MOVAPD.
    (NP, MAP_0F, 0x28, 0x29),
    (P66, MAP_0F, 0x28, 0x29),
    // MOVNTPS and MOVNTPD.
    (NP, MAP_0F, 0x2B, 0x2B),
    (P66, MAP_0F, 0x2B, 0x2B),
    // SQRTPS to MULPS, SQRTPD and ANDPD to MULPD.
    (NP, MAP_0F, 0x51, 0x59),
    (P66, MAP_0F, 0x51, 0x51),
    (P66, MAP_0F, 0x54, 0x59),
    // CVTPD2PS.
    (P66, MAP_0F, 0x5A, 0x5A),
    // CVTDQ2PS, CVTPS2DQ and CVTTPS2DQ.
    (NP, MAP_0F, 0x5B, 0x5B),
    (P66, MAP_0F, 0x5B, 0x5B),
    (PF3, MAP_0F, 0x5B, 0x5B),
    // SUBPS to MAXPD.
    (NP, MAP_0F, 0x5C, 0x5F),
    (P66, MAP_0F, 0x5C, 0x5F),
    // PUNPCKLBW to PUNPCKHQDQ.
    (P66, MAP_0F, 0x60, 0x6D),
    // MOVDQA.
    (P66, MAP_0F, 0x6F, 0x6F),
    (P66, MAP_0F, 0x7F, 0x7F),
    // PSHUFD, PSHUFHW and PSHUFLW.
    (P66, MAP_0F, 0x70, 0x70),
    (PF3, MAP_0F, 0x70, 0x70),
    (PF2, MAP_0F, 0x70, 0x70),
    // PCMPEQB to PCMPEQD.
    (P66, MAP_0F, 0x74, 0x76),
    // HADDPD to HSUBPS.
    (P66, MAP_0F, 0x7C, 0x7D),
    (PF2, MAP_0F, 0x7C, 0x7D),
    // CMPPS, CMPPD, SHUFPS and SHUFPD.
    (NP, MAP_0F, 0xC2, 0xC2),
    (P66, MAP_0F, 0xC2, 0xC2),
    (NP, MAP_0F, 0xC6, 0xC6),
    (P66, MAP_0F, 0xC6, 0xC6),
    // ADDSUBPD and ADDSUBPS.
    (P66, MAP_0F, 0xD0, 0xD0),
    (PF2, MAP_0F, 0xD0, 0xD0),
    // PSRLW to PMULLW, and PSUBUSB to PAVGW.
    (P66, MAP_0F, 0xD1, 0xD5),
    (P66, MAP_0F, 0xD8, 0xE5),
    // CVTTPD2DQ and CVTPD2DQ.
    (P66, MAP_0F, 0xE6, 0xE6),
    (PF2, MAP_0F, 0xE6, 0xE6),
    // MOVNTDQ to PXOR.
    (P66, MAP_0F, 0xE7, 0xEF),
    // PSLLW to PSADBW, and PSUBB to PADDD.
    (P66, MAP_0F, 0xF1, 0xF6),
    (P66, MAP_0F, 0xF8, 0xFE),
    // PSHUFB to PMULHRSW.
    (P66, MAP_0F38, 0x00, 0x0B),
    // PBLENDVB, BLENDVPS, BLENDVPD and PTEST.
    (P66, MAP_0F38, 0x10, 0x10),
    (P66, MAP_0F38, 0x14, 0x15),
    (P66, MAP_0F38, 0x17, 0x17),
    // PABSB to PABSD.
    (P66, MAP_0F38, 0x1C, 0x1E),
    // PMULDQ to PACKUSDW.
    (P66, MAP_0F38, 0x28, 0x2B),
    // PCMPGTQ to PHMINPOSUW.
    (P66, MAP_0F38, 0x37, 0x41),
    // SHA1NEXTE to SHA256MSG2.
    (NP, MAP_0F38, 0xC8, 0xCD),
    // GF2P8MULB.
    (P66, MAP_0F38, 0xCF, 0xCF),
    // AESIMC to AESDECLAST.
    (P66, MAP_0F38, 0xDB, 0xDF),
    // ROUNDPS and ROUNDPD.
    (P66, MAP_0F3A, 0x08, 0x09),
    // BLENDPS to PALIGNR.
    (P66, MAP_0F3A, 0x0C, 0x0F),
    // DPPS to MPSADBW, and PCLMULQDQ.
    (P66, MAP_0F3A, 0x40, 0x42),
    (P66, MAP_0F3A, 0x44, 0x44),
    // SHA1RNDS4.
    (NP, MAP_0F3A, 0xCC, 0xCC),
    // GF2P8AFFINEQB and GF2P8AFFINEINVQB.
    (P66, MAP_0F3A, 0xCE, 0xCF),
    // AESKEYGENASSIST.
    (P66, MAP_0F3A, 0xDF, 0xDF),
];

/// Instructions of the same maps that accept any address.
const UNALIGNED: &[Range] = &[
    // MOVUPS and MOVUPD.
    (NP, MAP_0F, 0x10, 0x11),
    (P66, MAP_0F, 0x10, 0x11),
    // MOVSS and MOVSD.
    (PF3, MAP_0F, 0x10, 0x11),
    (PF2, MAP_0F, 0x10, 0x11),
    // MOVLPS, MOVLPD, MOVDDUP, MOVHPS and MOVHPD.
    (NP, MAP_0F, 0x12, 0x13),
    (P66, MAP_0F, 0x12, 0x13),
    (PF2, MAP_0F, 0x12, 0x12),
    (NP, MAP_0F, 0x16, 0x17),
    (P66, MAP_0F, 0x16, 0x17),
    // UCOMISS to COMISD.
    (NP, MAP_0F, 0x2E, 0x2F),
    (P66, MAP_0F, 0x2E, 0x2F),
    // SQRTSS to RCPSS, ADDSS to CVTSS2SD, SUBSS to MAXSS, and the same for
    // 64-bit elements.
    (PF3, MAP_0F, 0x51, 0x53),
    (PF3, MAP_0F, 0x58, 0x5A),
    (PF3, MAP_0F, 0x5C, 0x5F),
    (PF2, MAP_0F, 0x51, 0x51),
    (PF2, MAP_0F, 0x58, 0x5A),
    (PF2, MAP_0F, 0x5C, 0x5F),
    // CVTPS2PD and CVTDQ2PD.
    (NP, MAP_0F, 0x5A, 0x5A),
    (PF3, MAP_0F, 0xE6, 0xE6),
    // MOVDQU and LDDQU.
    (PF3, MAP_0F, 0x6F, 0x6F),
    (PF3, MAP_0F, 0x7F, 0x7F),
    (PF2, MAP_0F, 0xF0, 0xF0),
    // MOVQ.
    (PF3, MAP_0F, 0x7E, 0x7E),
    (P66, MAP_0F, 0xD6, 0xD6),
    // PMOVSXBW to PMOVZXDQ.
    (P66, MAP_0F38, 0x20, 0x25),
    (P66, MAP_0F38, 0x30, 0x35),
    // ROUNDSS, ROUNDSD, INSERTPS and the packed string comparisons.
    (P66, MAP_0F3A, 0x0A, 0x0B),
    (P66, MAP_0F3A, 0x21, 0x21),
    (P66, MAP_0F3A, 0x60, 0x63),
];

/// `(prefix, map, opcode)` with XMM1 and an operand at `[RBX]`.
fn encodings(ranges: &[Range]) -> impl Iterator<Item = Vec<u8>> + '_ {
    ranges.iter().flat_map(|(prefix, map, first, last)| {
        (*first..=*last).map(|opcode| {
            // The immediate byte is the next instruction if there is none.
            [prefix, map, &[opcode, 0x0B, 0x00][..]].concat()
        })
    })
}

/// Execute an instruction with an operand at a distance to aligned data.
fn execute(machine: &mut Machine, code: &[u8], distance: u64) -> Direct {
    let pc = machine.load(code);
    machine.cpu.regs.rbx += distance;
    machine.step_at(pc)
}

/// Whether the lifted instruction has a check, and nothing that accesses memory
/// in front of it.
fn is_checked(code: &[u8]) -> bool {
    let mut lifter = X86_64Lifter::strict();
    lifter.set_sse_alignment_checks(true);
    let mut context = LiftContext::new(SourceArch::X86_64);
    let ops = lifter
        .lift_insn(0x1000, code, &mut context)
        .unwrap_or_else(|error| panic!("{code:02x?}: {error:?}"))
        .ops;
    let check = ops
        .iter()
        .position(|op| matches!(op.kind, OpKind::X86CheckAlignment { alignment: 16, .. }));
    check.is_some_and(|check| {
        ops[..check]
            .iter()
            .all(|op| !op.kind.reads_memory() && !op.kind.writes_memory())
    })
}

#[test]
fn the_lifter_checks_the_alignment_of_legacy_sse_operands() {
    for (ranges, must_check) in [(ALIGNED, true), (UNALIGNED, false)] {
        for code in encodings(ranges) {
            assert_eq!(is_checked(&code), must_check, "{code:02x?}");
        }
    }
}

#[test]
fn legacy_sse_operands_of_16_bytes_must_be_aligned() {
    let mut machine = Machine::new(Mode::Long);
    let mut failures = Vec::new();
    for (ranges, must_fault) in [(ALIGNED, true), (UNALIGNED, false)] {
        for code in encodings(ranges) {
            let aligned = execute(&mut machine, &code, 0);
            assert!(
                matches!(aligned, Direct::Retired(_)),
                "{code:02x?} {aligned:?}"
            );
            for distance in [1, 8] {
                let outcome = execute(&mut machine, &code, distance);
                if matches!(outcome, Direct::Retired(_)) == must_fault {
                    failures.push(format!("{code:02x?} at +{distance}: {outcome:?}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} {failures:#?}", failures.len());
}
