//! Enumeration of the opcode maps of the direct decoder.
//!
//! Every generator yields an instruction with a register operand (RCX or
//! register 1) and one with a memory operand ([RBX], [BX] in 16-bit code), for
//! each value of the ModR/M `reg` field in maps with opcode groups. Trailing
//! immediate and displacement bytes are 01 00 .. 00. The census drops bytes
//! behind the decoded length, so forms that ignore a field collapse to one.

use super::machine::Mode;

/// Opcode map of a generated encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(in super::super) enum Map {
    OneByte,
    TwoByte,
    ThreeByte38,
    ThreeByte3A,
    /// Memory forms of the one-byte and two-byte maps behind a LOCK prefix.
    Locked,
    X87,
    ThreeDNow,
    Vex,
    Xop,
    Evex,
    Rex2,
    ApxMap4,
}

impl Map {
    /// A new map belongs at the end, so that the random selection of the
    /// operand tests keeps the encodings of the others.
    pub(in super::super) const ALL: [Self; 12] = [
        Self::OneByte,
        Self::TwoByte,
        Self::ThreeByte38,
        Self::ThreeByte3A,
        Self::X87,
        Self::ThreeDNow,
        Self::Vex,
        Self::Xop,
        Self::Evex,
        Self::Rex2,
        Self::ApxMap4,
        Self::Locked,
    ];

    pub(in super::super) fn name(self) -> &'static str {
        match self {
            Self::OneByte => "legacy",
            Self::TwoByte => "0f",
            Self::ThreeByte38 => "0f38",
            Self::ThreeByte3A => "0f3a",
            Self::Locked => "lock",
            Self::X87 => "x87",
            Self::ThreeDNow => "3dnow",
            Self::Vex => "vex",
            Self::Xop => "xop",
            Self::Evex => "evex",
            Self::Rex2 => "rex2",
            Self::ApxMap4 => "apx-map4",
        }
    }

    pub(super) fn exists_in(self, mode: Mode) -> bool {
        match self {
            Self::Rex2 | Self::ApxMap4 => mode == Mode::Long,
            // They raise #UD in real mode and in virtual-8086 mode.
            Self::Vex | Self::Xop | Self::Evex => !mode.is_16_bit(),
            _ => true,
        }
    }
}

/// Operand bytes behind the opcode.
const TAIL: [u8; 8] = [1, 0, 0, 0, 0, 0, 0, 0];

fn memory_rm(mode: Mode) -> u8 {
    if mode.is_16_bit() { 7 } else { 3 }
}

fn push(out: &mut Vec<Vec<u8>>, parts: &[&[u8]]) {
    let mut bytes: Vec<u8> = parts.concat();
    bytes.extend_from_slice(&TAIL);
    bytes.truncate(15);
    out.push(bytes);
}

/// ModR/M bytes for a register and a memory form of each `reg` value.
fn modrm_forms(mode: Mode, regs: std::ops::Range<u8>) -> Vec<Vec<u8>> {
    let mut forms = Vec::new();
    for reg in regs {
        forms.push(vec![0xC1 | (reg << 3)]);
        forms.push(vec![(reg << 3) | memory_rm(mode)]);
    }
    forms
}

/// Base plus vector index, for instructions that require VSIB addressing.
fn vsib_form() -> Vec<u8> {
    vec![0x14, 0x23]
}

fn is_vsib(map: u8, opcode: u8) -> bool {
    map == 2 && matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7)
}

fn legacy_prefixes(mode: Mode) -> Vec<Vec<u8>> {
    let mut prefixes = Vec::new();
    for mandatory in [&[][..], &[0x66], &[0xF3], &[0xF2], &[0x66, 0xF2]] {
        prefixes.push(mandatory.to_vec());
        if mode == Mode::Long {
            let mut wide = mandatory.to_vec();
            wide.push(0x48);
            prefixes.push(wide);
        }
    }
    prefixes
}

/// Displacement of relative branches. They land in the sled behind the
/// instruction, so the target does not depend on neighbouring code.
const BRANCH_DISPLACEMENT: u8 = 2;

fn is_relative_branch(two_byte: bool, opcode: u8) -> bool {
    if two_byte {
        matches!(opcode, 0x80..=0x8F)
    } else {
        matches!(opcode, 0x70..=0x7F | 0xE0..=0xE3 | 0xE8 | 0xE9 | 0xEB)
    }
}

fn legacy_map(mode: Mode, escape: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let operands = modrm_forms(mode, 0..8);
    let displacement = [vec![BRANCH_DISPLACEMENT, 0, 0, 0]];
    // Most register forms of 0F 01 are instructions without operands.
    let group7: Vec<_> = (0xC0..=0xFFu8)
        .map(|modrm| vec![modrm])
        .chain((0..8u8).map(|reg| vec![(reg << 3) | memory_rm(mode)]))
        .collect();
    for prefix in legacy_prefixes(mode) {
        for opcode in 0..=0xFFu8 {
            // Prefixes and escapes are covered by their own maps.
            if escape.is_empty()
                && (matches!(
                    opcode,
                    0x0F | 0x26 | 0x2E | 0x36 | 0x3E | 0x64..=0x67 | 0xD8..=0xDF
                ) || matches!(opcode, 0xF0 | 0xF2 | 0xF3)
                    || (mode == Mode::Long
                        && matches!(opcode, 0x40..=0x4F | 0x62 | 0xC4 | 0xC5 | 0xD5)))
            {
                continue;
            }
            if escape == [0x0F] && matches!(opcode, 0x0F | 0x38 | 0x3A) {
                continue;
            }
            let branch = escape.len() < 2 && is_relative_branch(!escape.is_empty(), opcode);
            let forms = if branch {
                &displacement[..]
            } else if escape == [0x0F] && opcode == 0x01 {
                &group7
            } else {
                &operands
            };
            for form in forms {
                push(&mut out, &[&prefix, escape, &[opcode], form]);
            }
        }
    }
    out
}

/// Position of the opcode behind the prefixes of an encoding of the maps
/// [`Map::OneByte`], [`Map::TwoByte`] and [`Map::Locked`].
fn legacy_opcode(insn: &[u8]) -> usize {
    let start = insn
        .iter()
        .position(|byte| !matches!(byte, 0xF0 | 0x66 | 0xF2 | 0xF3 | 0x48))
        .unwrap_or(insn.len());
    start + usize::from(insn.get(start) == Some(&0x0F))
}

/// Whether `insn` has a relative target, which lies [`BRANCH_DISPLACEMENT`]
/// bytes behind it.
pub(in super::super) fn has_relative_target(insn: &[u8]) -> bool {
    let position = legacy_opcode(insn);
    let two_byte = position > 0 && insn[position - 1] == 0x0F;
    insn.get(position)
        .is_some_and(|&opcode| is_relative_branch(two_byte, opcode))
}

/// Whether `insn` is a gather, a scatter or one of their prefetches. It has no
/// legacy prefix.
pub(in super::super) fn has_vector_index(insn: &[u8]) -> bool {
    match *insn {
        [0xC4, map, _, opcode, ..] => map & 0x1F == 2 && matches!(opcode, 0x90..=0x93),
        [0x62, map, _, _, opcode, ..] => {
            map & 7 == 2 && matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7)
        }
        _ => false,
    }
}

/// Position of ModR/M in an encoding of [`Map::Locked`].
pub(in super::super) fn locked_modrm(insn: &[u8]) -> usize {
    legacy_opcode(insn) + 1
}

fn locked(mode: Mode) -> Vec<Vec<u8>> {
    [legacy_map(mode, &[]), legacy_map(mode, &[0x0F])]
        .concat()
        .into_iter()
        .map(|mut insn| {
            insn.insert(0, 0xF0);
            insn.truncate(15);
            insn
        })
        .filter(|insn| insn[locked_modrm(insn)] >> 6 != 3)
        .collect()
}

fn x87(mode: Mode) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for opcode in 0xD8..=0xDFu8 {
        for reg in 0..8u8 {
            push(&mut out, &[&[opcode, (reg << 3) | memory_rm(mode)]]);
        }
        for modrm in 0xC0..=0xFFu8 {
            push(&mut out, &[&[opcode, modrm]]);
        }
    }
    out
}

fn three_dnow(mode: Mode) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for suffix in 0..=0xFFu8 {
        for modrm in [0xD1, 0x10 | memory_rm(mode)] {
            push(&mut out, &[&[0x0F, 0x0F, modrm, suffix]]);
        }
    }
    out
}

/// Three-byte VEX or XOP prefix without register extensions and with an
/// all-ones `vvvv` field.
fn vex_prefix(lead: u8, map: u8, pp: u8, wide: bool, long: bool) -> [u8; 3] {
    [
        lead,
        0xE0 | map,
        (u8::from(wide) << 7) | 0x78 | (u8::from(long) << 2) | pp,
    ]
}

fn vex_like(mode: Mode, lead: u8, maps: &[u8], prefixes: u8) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for &map in maps {
        for pp in 0..prefixes {
            for (wide, long) in [(false, false), (false, true), (true, false), (true, true)] {
                let prefix = vex_prefix(lead, map, pp, wide, long);
                for opcode in 0..=0xFFu8 {
                    if lead == 0xC4 && is_vsib(map, opcode) {
                        // The mask, index and destination must be distinct.
                        push(&mut out, &[&prefix, &[opcode], &vsib_form()]);
                        continue;
                    }
                    for form in modrm_forms(mode, 0..8) {
                        push(&mut out, &[&prefix, &[opcode], &form]);
                    }
                }
            }
        }
    }
    out
}

/// EVEX prefix without register extensions and with an all-ones `vvvv` field.
fn evex_prefix(map: u8, pp: u8, wide: bool, last: u8) -> [u8; 4] {
    [0x62, 0xF0 | map, (u8::from(wide) << 7) | 0x7C | pp, last]
}

fn evex(mode: Mode) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for map in [1u8, 2, 3, 5, 6] {
        for pp in 0..4u8 {
            for wide in [false, true] {
                for length in 0..4u8 {
                    for broadcast in [0u8, 0x10] {
                        // {rz-sae} has the fourth value of L'L. Without EVEX.b
                        // the value is reserved.
                        if length == 3 && broadcast == 0 {
                            continue;
                        }
                        // No mask, merging with K1, zeroing with K1.
                        for mask in [0u8, 0x01, 0x81] {
                            let last = (length << 5) | broadcast | 0x08 | mask;
                            let prefix = evex_prefix(map, pp, wide, last);
                            for opcode in 0..=0xFFu8 {
                                if is_vsib(map, opcode) {
                                    push(&mut out, &[&prefix, &[opcode], &vsib_form()]);
                                    continue;
                                }
                                let group = map == 1 && matches!(opcode, 0x71..=0x73)
                                    || map == 2 && matches!(opcode, 0xF3 | 0xF7);
                                let regs = if group { 0..8 } else { 2..3 };
                                for form in modrm_forms(mode, regs) {
                                    push(&mut out, &[&prefix, &[opcode], &form]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn rex2() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for escape in [0u8, 0x80] {
        for wide in [0u8, 0x08] {
            for mandatory in [&[][..], &[0x66], &[0xF3], &[0xF2]] {
                for opcode in 0..=0xFFu8 {
                    let forms = if is_relative_branch(escape != 0, opcode) {
                        vec![vec![BRANCH_DISPLACEMENT, 0, 0, 0]]
                    } else {
                        modrm_forms(Mode::Long, 0..8)
                    };
                    for form in forms {
                        // R4 and B4 select R16..R31 for reg and rm.
                        push(
                            &mut out,
                            &[mandatory, &[0xD5, escape | wide | 0x50, opcode], &form],
                        );
                    }
                }
            }
        }
    }
    out
}

fn apx_map4() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for pp in 0..4u8 {
        for wide in [false, true] {
            for new_destination in [0u8, 0x10] {
                for no_flags in [0u8, 0x04] {
                    let last = 0x08 | new_destination | no_flags;
                    let prefix = evex_prefix(4, pp, wide, last);
                    for opcode in 0..=0xFFu8 {
                        for form in modrm_forms(Mode::Long, 0..8) {
                            push(&mut out, &[&prefix, &[opcode], &form]);
                        }
                    }
                }
            }
        }
    }
    out
}

/// All generated encodings of one map in one mode.
pub(in super::super) fn generate(map: Map, mode: Mode) -> Vec<Vec<u8>> {
    if !map.exists_in(mode) {
        return Vec::new();
    }
    match map {
        Map::OneByte => legacy_map(mode, &[]),
        Map::TwoByte => legacy_map(mode, &[0x0F]),
        Map::ThreeByte38 => legacy_map(mode, &[0x0F, 0x38]),
        Map::ThreeByte3A => legacy_map(mode, &[0x0F, 0x3A]),
        Map::Locked => locked(mode),
        Map::X87 => x87(mode),
        Map::ThreeDNow => three_dnow(mode),
        Map::Vex => vex_like(mode, 0xC4, &[1, 2, 3, 5, 7], 4),
        Map::Xop => vex_like(mode, 0x8F, &[8, 9, 10], 1),
        Map::Evex => evex(mode),
        Map::Rex2 => rex2(),
        Map::ApxMap4 => apx_map4(),
    }
}
