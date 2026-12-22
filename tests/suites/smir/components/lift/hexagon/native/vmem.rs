//! Exercise every VMEM and indexed form with independent RAM images,
//! including aliases between input, offset and output lines.
use super::*;

pub(super) fn input(seed: u32, name: &str) -> CpuState {
    let CpuState::Hexagon(mut state) = initial(seed, true) else {
        unreachable!()
    };
    let regs = &mut state.regs;
    regs.r[4] = 0x6000 + seed * 31;
    regs.r[15] = if seed == 0 { 0x6000 } else { 0x7000 };
    regs.r[18] = 0x6000 + seed * 64;
    regs.c[6] = 0x1ff;
    regs.c[7] = 0x101;
    regs.p = [if seed & 1 == 0 { 0xfe } else { 1 }; 4];
    if seed < 2 {
        regs.q = [[0u32.wrapping_sub(seed); 4]; 4];
    }
    if name.starts_with("V6_vgather") || name.starts_with("V6_vscatter") {
        // V11:10 is reversed. Include unaligned, repeated, boundary
        // and out-of-range values and both halves of each offset pair.
        for r in [10, 11] {
            for (i, dst) in regs.v[r].iter_mut().enumerate() {
                let x = (i as u32 * 17 + r as u32 * 3 + seed * 31) % 512;
                *dst = if name.contains("mh") && !name.contains("mhw") {
                    x | ((511 - x) << 16)
                } else if i == 31 {
                    u32::MAX
                } else {
                    x
                };
            }
        }
    }
    CpuState::Hexagon(state)
}

fn encoding(enc: &opcode::Encoding, name: &str, offsets: Option<u32>) -> u32 {
    let mut word = enc.value | 0xc000;
    for field in opcode::decode_word(word).unwrap().fields {
        let value = match field.letter {
            b'd' => 6u32,
            b't' | b'x' => 4,
            b's' if name.contains("_new") => 2,
            b's' => 5,
            b'v' => offsets.unwrap_or(3),
            b'w' if offsets.is_some() => 8,
            b'u' if offsets.is_some() => 0,
            b'i' | b'u' => 1,
            _ => continue,
        };
        for (n, bit) in field.bits.iter().rev().enumerate() {
            word = (word & !(1 << bit)) | (((value >> n) & 1) << bit);
        }
    }
    word
}

fn line_packet(enc: &opcode::Encoding, name: &str) -> Vec<u32> {
    let word = encoding(enc, name, None);
    if name.contains("_new") {
        // V4.w = vadd(V1.w,V2.w), then store the result at distance 1.
        vec![0x1c42_4104, word]
    } else if name.contains("_tmp") || name.contains("_cur") {
        // V24.w = vadd(V6.w,V1.w) consumes the forwarded line.
        vec![0x1c41_4618, word]
    } else {
        vec![word]
    }
}

/// Use the same packet across revisions. Keep offset pairs in even
/// order and supply a VMEM temporary for histograms because register
/// temporary assignments and reversed pairs only exist on V69.
pub(super) fn profile_packet(enc: &opcode::Encoding) -> Vec<u32> {
    let name = opcode::opcode_name(enc.opcode);
    if name.starts_with("V6_vL32") || name.starts_with("V6_vS32") {
        return line_packet(enc, name);
    }
    if name.starts_with("V6_vgather") || name.starts_with("V6_vscatter") {
        let word = encoding(enc, name, Some(10));
        if name.starts_with("V6_vgather") {
            return vec![word & !0x8000, 0x282f_c022];
        }
        return vec![word];
    }
    let word = enc.value | 0xc000;
    if name.starts_with("V6_vhist") || name.starts_with("V6_vwhist") {
        return vec![word & !0x8000, 0x2804_c046]; // V6.tmp=vmem(R4+#0)
    }
    let independent = matches!(name, "V6_vdeal" | "V6_vshuff");
    vector_packet(name, word | (u32::from(independent) << 8))
}

fn lines() -> impl Iterator<Item = (&'static str, Vec<u32>)> {
    use opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC};
    ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .filter_map(|enc| {
            let name = opcode::opcode_name(enc.opcode);
            (name.starts_with("V6_vL32") || name.starts_with("V6_vS32"))
                .then(|| (name, line_packet(enc, name)))
        })
}

#[test]
fn vector_lines_preserve_registers_and_ram_at_every_level() {
    // 114 data transfers and three scatter-release ordering instructions.
    memory::compare_memory(117, lines(), input);
}

#[test]
fn paired_vector_transfers_preserve_registers_and_ram_at_every_level() {
    // V69 HVX Table 4-5. Replace the otherwise empty memory slot in
    // both allowed orders, keeping any non-memory producer in place.
    const LOAD: u32 = 0x9192_4018; // R24=memw(R18)
    const STORE: u32 = 0xa192_5400; // memw(R18)=R20
    const VLOAD: u32 = 0x280f_400e; // V14=vmem(R15)
    const VSTORE: u32 = 0x282f_c006; // vmem(R15)=V6
    let cases = lines().flat_map(|(name, mut words)| {
        let line = words.pop().unwrap();
        let pairs = if name.starts_with("V6_vL32b") {
            vec![(LOAD, line), (line, LOAD), (line, STORE), (line, VSTORE)]
        } else if name.starts_with("V6_vS32b") {
            vec![(LOAD, line), (STORE, line), (VLOAD, line)]
        } else {
            // VMEMU uses both ports.
            Vec::new()
        };
        pairs.into_iter().map(move |(first, last)| {
            let mut packet = words.clone();
            packet.extend([first & !0x8000, last | 0x8000]);
            (name, packet)
        })
    });
    memory::compare_memory(369, cases, input);
}

#[test]
fn indexed_transfers_preserve_registers_and_ram_at_every_level() {
    use opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC};
    let cases = ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .flat_map(|enc| {
            let name = opcode::opcode_name(enc.opcode);
            let mut cases = Vec::new();
            if name.starts_with("V6_vgather") {
                let word = encoding(enc, name, Some(11));
                cases.push((name, vec![word])); // Dropped without a store.
                cases.push((name, vec![word & !0x8000, 0x282f_c022]));
            } else if name.starts_with("V6_vscatter") {
                let word = encoding(enc, name, Some(11));
                cases.push((name, vec![word]));
                for first in [
                    0x9192_4018, // R24 = memw(R18)
                    0xa192_5400, // memw(R18) = R20
                    0x280f_400e, // V14 = vmem(R15)
                    0x280f_4028, // V8.cur = vmem(R15) supplies data
                    0x280f_404b, // V11.tmp = vmem(R15) supplies offsets
                ] {
                    cases.push((name, vec![first, word]));
                }
            }
            cases
        });
    // Six gathers, each paired and unpaired, plus six packets for
    // each of nine scatters (including the three accumulating forms).
    memory::compare_memory(66, cases, input);
}
