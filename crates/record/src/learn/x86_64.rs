//! Operand fields of x86 instructions in 64-bit and compatibility mode.

use super::hints::{ABSENT, Hints};
use crate::arch::x86_64::*;
use crate::form::Site;
use crate::rule::{Extend, Shift, Width};

/// [`Site::mode`] of 64-bit code. Every other mode decodes as 32-bit code.
pub const MODE_64: u8 = 64;

#[derive(Default)]
struct Prefixes {
    operand_size: bool,
    address_size: bool,
    repeat: u8,
    segment: u8,
    rex: u8,
    /// Register of a VEX prefix.
    second: Option<u16>,
    vector: bool,
}

/// Bytes of the immediate operand of an opcode in the one-byte map.
fn immediate_size(opcode: u8, register: u8, prefixes: &Prefixes) -> usize {
    let word = if prefixes.operand_size { 2 } else { 4 };
    match opcode {
        0x04 | 0x0c | 0x14 | 0x1c | 0x24 | 0x2c | 0x34 | 0x3c => 1,
        0x05 | 0x0d | 0x15 | 0x1d | 0x25 | 0x2d | 0x35 | 0x3d => word,
        0x68 | 0x69 | 0x81 | 0xc7 | 0xa9 | 0xe8 | 0xe9 => word,
        0x6a | 0x6b | 0x80 | 0x82 | 0x83 | 0xa8 | 0xc0 | 0xc1 | 0xc6 | 0xcd => 1,
        0x70..=0x7f | 0xb0..=0xb7 | 0xe0..=0xe7 | 0xeb | 0xd4 | 0xd5 => 1,
        0xb8..=0xbf if prefixes.rex & 8 != 0 => 8,
        0xb8..=0xbf => word,
        0xc2 | 0xca => 2,
        0xf6 if register < 2 => 1,
        0xf7 if register < 2 => word,
        _ => 0,
    }
}

/// Whether the operands of an opcode are bytes.
fn is_byte_operation(map: u8, opcode: u8) -> bool {
    match map {
        0 => match opcode {
            0x00..=0x3f => matches!(opcode & 7, 0 | 2 | 4),
            0x80 | 0x82 | 0x84 | 0x86 | 0x88 | 0x8a | 0xa0 | 0xa2 | 0xa4 | 0xa6 | 0xa8 => true,
            0xaa | 0xac | 0xae | 0xb0..=0xb7 | 0xc0 | 0xc6 | 0xd0 | 0xd2 | 0xf6 | 0xfe => true,
            _ => false,
        },
        1 => matches!(opcode, 0x90..=0x9f | 0xb0 | 0xc0),
        _ => false,
    }
}

/// Whether an opcode has 64-bit operands without a prefix that says so.
fn is_wide_by_default(opcode: u8, group: u8) -> bool {
    match opcode {
        0x50..=0x5f | 0x68 | 0x6a | 0x8f | 0x9c | 0x9d | 0xc2 | 0xc3 | 0xc8 | 0xc9 => true,
        0xe8 | 0xe9 | 0xeb => true,
        0xff => matches!(group, 2 | 4 | 6),
        _ => false,
    }
}

/// Registers that an opcode uses without naming them.
fn implied(map: u8, opcode: u8, group: u8) -> &'static [u16] {
    match (map, opcode) {
        (0, 0xc8 | 0xc9) => &[RSP, RBP],
        (0, 0x50..=0x5f | 0x68 | 0x6a | 0x8f | 0x9a | 0x9c | 0x9d) => &[RSP],
        (0, 0xc2 | 0xc3 | 0xca..=0xcf | 0xe8) => &[RSP],
        (0, 0xff) => match group {
            2 | 3 | 6 => &[RSP],
            _ => &[],
        },
        (0, 0x00..=0x3f) if opcode & 7 >= 4 => &[RAX],
        (0, 0x90..=0x97 | 0x9e | 0x9f | 0xa0..=0xa3 | 0xa8 | 0xa9 | 0xe4..=0xe7) => &[RAX],
        (0, 0x98 | 0x99) => &[RAX, RDX],
        (0, 0xa4..=0xa7 | 0xaa..=0xaf | 0x6c..=0x6f) => &[RAX, RCX, RSI, RDI],
        (0, 0xf6 | 0xf7) if group >= 4 => &[RAX, RDX],
        (0, 0xd2 | 0xd3 | 0xe0..=0xe3) => &[RCX],
        (1, 0xa5 | 0xad) => &[RCX],
        (1, 0x05 | 0x34 | 0x35) => &[RAX, RCX, RDX, RSP, R11],
        (1, 0xb0 | 0xb1) => &[RAX],
        (1, 0xc7) => &[RAX, RCX, RDX, RBX],
        (1, 0xa0 | 0xa1 | 0xa8 | 0xa9) => &[RSP],
        (2, 0xf6) => &[RDX],
        _ => &[],
    }
}

fn sign_extend(bytes: &[u8]) -> u64 {
    if bytes.is_empty() {
        return 0;
    }
    let mut word = [0; 8];
    word[..bytes.len()].copy_from_slice(bytes);
    let unused = 64 - 8 * bytes.len() as u32;
    ((u64::from_le_bytes(word) << unused) as i64 >> unused) as u64
}

pub fn hints(site: &Site) -> Hints {
    let bytes = &site.bytes[..];
    let long = site.mode == MODE_64;
    let byte = |at: usize| bytes.get(at).copied().unwrap_or(0);
    let mut prefixes = Prefixes::default();
    let mut at = 0;
    loop {
        match byte(at) {
            0x66 => prefixes.operand_size = true,
            0x67 => prefixes.address_size = true,
            0xf2 | 0xf3 => prefixes.repeat = byte(at),
            0x64 | 0x65 => prefixes.segment = byte(at),
            0x2e | 0x36 | 0x3e | 0x26 | 0xf0 => {}
            _ => break,
        }
        at += 1;
        if at >= bytes.len() {
            break;
        }
    }
    if long && byte(at) & 0xf0 == 0x40 {
        prefixes.rex = byte(at);
        at += 1;
    }
    let mut map = 0;
    let mut opcode = byte(at);
    let vex = long || byte(at + 1) >= 0xc0;
    match opcode {
        0x0f => {
            map = 1;
            opcode = byte(at + 1);
            at += 2;
            if matches!(opcode, 0x38 | 0x3a) {
                map = if opcode == 0x38 { 2 } else { 3 };
                opcode = byte(at);
                at += 1;
            }
        }
        0xc5 if vex => {
            let second = byte(at + 1);
            prefixes.rex = !second >> 5 & 4;
            prefixes.second = Some(u16::from(!second >> 3 & 15));
            prefixes.repeat = second & 7;
            prefixes.vector = true;
            map = 1;
            opcode = byte(at + 2);
            at += 3;
        }
        0xc4 if vex => {
            let (first, second) = (byte(at + 1), byte(at + 2));
            prefixes.rex = !first >> 5 & 7 | second >> 4 & 8;
            prefixes.second = Some(u16::from(!second >> 3 & 15));
            prefixes.repeat = second & 7;
            prefixes.vector = true;
            map = first & 31;
            opcode = byte(at + 3);
            at += 4;
        }
        _ => at += 1,
    }
    let has_operand_byte = match map {
        0 => {
            matches!(opcode, 0x00..=0x3f if opcode & 7 < 4)
                || matches!(
                    opcode,
                    0x62 | 0x63 | 0x69 | 0x6b | 0x80..=0x8f | 0xc0 | 0xc1
                )
                || matches!(opcode, 0xc6 | 0xc7 | 0xd0..=0xd3 | 0xd8..=0xdf | 0xf6 | 0xf7)
                || matches!(opcode, 0xfe | 0xff)
        }
        1 => !matches!(opcode, 0x05 | 0x0b | 0x31 | 0x77 | 0x80..=0x8f | 0xa2 | 0xc8..=0xcf),
        _ => true,
    };
    let extended = |low: u8, bit: u8| u16::from(low & 7 | (prefixes.rex >> bit & 1) << 3);
    let (mut register, mut operand, mut base, mut index) = (ABSENT, ABSENT, ABSENT, ABSENT);
    let mut scale = 0;
    let mut displacement = 0u64;
    let mut group = 0;
    let mut relative = false;
    let mut direct = false;
    if has_operand_byte {
        let fields = byte(at);
        at += 1;
        let mode = fields >> 6;
        group = fields >> 3 & 7;
        register = extended(group, 2);
        if mode == 3 {
            operand = extended(fields, 0);
            direct = true;
        } else {
            let mut size = [0, 1, 4][usize::from(mode)];
            if fields & 7 == 4 {
                let scaled = byte(at);
                at += 1;
                scale = scaled >> 6;
                if extended(scaled >> 3, 1) != 4 {
                    index = extended(scaled >> 3, 1);
                }
                if mode == 0 && scaled & 7 == 5 {
                    size = 4;
                } else {
                    base = extended(scaled, 0);
                }
            } else if mode == 0 && fields & 7 == 5 {
                size = 4;
                relative = long;
            } else {
                base = extended(fields, 0);
            }
            let end = (at + size).min(bytes.len());
            displacement = sign_extend(&bytes[at.min(end)..end]);
            at = end;
        }
    } else if map == 0 && matches!(opcode, 0x40..=0x5f | 0x90..=0x97 | 0xb0..=0xbf) {
        register = extended(opcode, 0);
    } else if map == 1 && opcode >= 0xc8 {
        register = extended(opcode, 0);
    }
    let size = match map {
        0 => immediate_size(opcode, group, &prefixes),
        1 if matches!(opcode, 0x70..=0x73 | 0xa4 | 0xac | 0xba | 0xc2 | 0xc4..=0xc6) => 1,
        3 => 1,
        _ => 0,
    };
    let end = (at + size).min(bytes.len());
    let immediate = sign_extend(&bytes[at.min(end)..end]);
    let next = site.address.wrapping_add(bytes.len() as u64);
    let target = if relative {
        next.wrapping_add(displacement)
    } else {
        displacement
    };
    let zero_extended = immediate & u64::MAX >> (64 - 8 * size.clamp(1, 8));

    let second = prefixes.second.unwrap_or(ABSENT);
    let segment = match prefixes.segment {
        0x64 => FS_BASE,
        0x65 => GS_BASE,
        _ => ABSENT,
    };
    let lanes = |register: u16| {
        (0..4).map(move |lane| match register {
            0..16 => YMM + 4 * register + lane,
            _ => ABSENT,
        })
    };
    let vectors = match map {
        0 => Vec::new(),
        _ => lanes(register)
            .chain(lanes(operand))
            .chain(lanes(second))
            .collect(),
    };
    let is_group = map == 0 && matches!(opcode, 0x80..=0x83 | 0xc0 | 0xc1 | 0xd0..=0xd3 | 0xf6..)
        || map == 1 && matches!(opcode, 0x71..=0x73 | 0xba | 0xae | 0xc7);
    if is_group {
        // The field extends the opcode and names no register.
        register = ABSENT;
    }
    let implied = implied(map, opcode, group);
    let bytes_only = is_byte_operation(map, opcode);
    // Without REX, the byte registers 4 to 7 are AH, CH, DH and BH.
    let high = |register: u16| match register {
        4..8 if prefixes.rex == 0 => register & 3,
        _ => ABSENT,
    };
    let has_high = |register: u16| u64::from(bytes_only && high(register) != ABSENT);
    let opcode_key = [
        u64::from(opcode),
        u64::from(map),
        u64::from(prefixes.rex >> 3 & 1),
        u64::from(prefixes.operand_size),
        u64::from(prefixes.repeat),
        u64::from(direct),
        u64::from(if is_group { group } else { 0 }),
        has_high(register) << 1 | has_high(operand),
        u64::from(prefixes.vector),
    ];
    let wide = prefixes.rex & 8 != 0 || long && map == 0 && is_wide_by_default(opcode, group);
    let widths = if bytes_only {
        vec![Width::W8, Width::W8High, Width::W64]
    } else if wide {
        vec![Width::W64]
    } else if prefixes.operand_size && map < 2 {
        vec![Width::W16, Width::W64]
    } else {
        vec![Width::W32, Width::W64]
    };
    let shifted = |amount| (Extend::None, Shift { kind: 0, amount });
    let half = if long { 8 } else { 4 };
    let mut cells = vec![register, operand, base, index, second, segment];
    cells.extend((0..5).map(|at| implied.get(at).copied().unwrap_or(ABSENT)));
    if bytes_only || map == 1 && matches!(opcode, 0xb6 | 0xbe) {
        cells.extend([high(register), high(operand)]);
    }
    Hints {
        opcode: opcode_key
            .iter()
            .fold(site.mode.into(), |key: u64, part| key.rotate_left(7) ^ part),
        cells,
        vectors,
        constants: vec![
            0,
            immediate,
            zero_extended,
            target,
            next,
            1,
            half,
            half.wrapping_neg(),
            u64::MAX,
            immediate.wrapping_add(half),
            next.wrapping_add(immediate),
        ],
        modifiers: match scale {
            0 => vec![shifted(0)],
            _ => vec![shifted(scale), shifted(0)],
        },
        conditions: vec![opcode & 15],
        fields: Vec::new(),
        comparison: None,
        widths,
        address: match long && !prefixes.address_size {
            true => Width::W64,
            false => Width::W32,
        },
        // RAX and RDX in the list of implied registers.
        dividend: (map == 0 && matches!(opcode, 0xf6 | 0xf7) && group >= 6).then_some((6, 7)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode(bytes: &[u8]) -> Hints {
        hints(&Site {
            address: 0x1000,
            mode: MODE_64,
            bytes: bytes.to_vec(),
            ..Site::default()
        })
    }

    #[test]
    fn operand_fields_reach_their_roles() {
        // mov rax, [rbx+rcx*4+0x10]
        let hints = decode(&[0x48, 0x8b, 0x44, 0x8b, 0x10]);
        assert_eq!(hints.cells[..4], [RAX, ABSENT, RBX, RCX]);
        assert_eq!(hints.constants[3], 0x10);
        assert_eq!(hints.modifiers[0].1.amount, 2);
        // add r9d, 0x7f
        let hints = decode(&[0x41, 0x83, 0xc1, 0x7f]);
        assert_eq!(hints.cells[1], 9);
        assert_eq!(hints.constants[1], 0x7f);
        // lea rdi, [rip+0x100]
        let hints = decode(&[0x48, 0x8d, 0x3d, 0, 1, 0, 0]);
        assert_eq!(hints.cells[0], RDI);
        assert_eq!(hints.constants[3], 0x1107);
        // vaddpd ymm1, ymm2, ymm3
        let hints = decode(&[0xc5, 0xed, 0x58, 0xcb]);
        assert_eq!(hints.vectors[0], YMM + 4);
        assert_eq!(hints.vectors[4], YMM + 12);
        assert_eq!(hints.vectors[8], YMM + 8);
        // movabs r10, imm64
        let hints = decode(&[0x49, 0xba, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(hints.cells[0], 10);
        assert_eq!(hints.constants[1], 0x0807_0605_0403_0201);
    }

    #[test]
    fn implied_registers_and_widths_follow_the_opcode() {
        // push rbx; call rel32; ret
        for bytes in [&[0x53][..], &[0xe8, 0, 0, 0, 0], &[0xc3]] {
            let hints = decode(bytes);
            assert!(hints.cells.contains(&RSP));
            assert_eq!(hints.widths, [Width::W64]);
        }
        // idiv r15d
        let hints = decode(&[0x41, 0xf7, 0xff]);
        let (low, high) = hints.dividend.unwrap();
        assert_eq!(hints.cells[usize::from(low)], RAX);
        assert_eq!(hints.cells[usize::from(high)], RDX);
        assert_eq!(hints.widths[0], Width::W32);
        // mov ah, bl
        let hints = decode(&[0x88, 0xdc]);
        assert!(hints.cells.contains(&RAX));
        assert!(hints.widths.contains(&Width::W8High));
    }

    #[test]
    fn the_same_opcode_has_one_key() {
        let key = |bytes: &[u8]| decode(bytes).opcode;
        assert_eq!(key(&[0x48, 0x01, 0xd8]), key(&[0x48, 0x01, 0xca]));
        assert_ne!(key(&[0x48, 0x01, 0xd8]), key(&[0x01, 0xd8]));
        // add and sub share an opcode byte.
        assert_ne!(key(&[0x83, 0xc1, 1]), key(&[0x83, 0xe9, 1]));
    }

    #[test]
    fn arbitrary_bytes_do_not_panic() {
        let mut state = 5u64;
        for length in 0..=15 {
            for _ in 0..20_000 {
                state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(77);
                let bytes: Vec<u8> = (0..length)
                    .map(|index| (state >> (index * 4)) as u8)
                    .collect();
                decode(&bytes);
            }
        }
    }
}
