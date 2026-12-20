//! Exercise the public CPU path for admitted scalar and HVX encodings. The
//! independent QEMU cases live in the differential tests. This sweep catches
//! native-only discrepancies and accidental loss of native admission.
mod memory;
mod profiles;
mod vmem;

use crate::config::{Endianness, HexagonIsa::V69};
use crate::isa::hexagon::HexagonVcpu;
use crate::smir::optimize::OptLevel;
use crate::vm::vcpu::{CpuState, HexagonRegisters, VCpu};
use rax_model_hexagon::opcode;
use rax_smir::lift::hexagon::audit::{encodings, packet};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

fn initial(seed: u32, vector: bool) -> CpuState {
    let mut regs = HexagonRegisters::default();
    regs.set_pc(0x1000);
    for (i, value) in regs.r.iter_mut().enumerate() {
        *value = (i as u32 + seed)
            .wrapping_mul(0x9e37_79b9)
            .rotate_right(5 * seed);
    }
    regs.p = 0xfdfe_0100u32.rotate_left(3 * seed).to_le_bytes();
    regs.c[8] = 0x0040_0402;
    regs.c[18] = u32::MAX;
    if vector {
        for (i, dst) in regs.v.iter_mut().flatten().enumerate() {
            *dst = match seed {
                0 => 0x7fff_8000,
                1 => 0x8000_0000,
                _ => (i as u32 + seed)
                    .wrapping_mul(0xda0e_d52d)
                    .rotate_right(i as u32 + seed * 7),
            };
        }
        for (i, dst) in regs.q.iter_mut().flatten().enumerate() {
            *dst = (i as u32 + seed * 51)
                .wrapping_mul(0x728a_f479)
                .rotate_right(seed * 3);
        }
    }
    CpuState::hexagon(regs)
}

fn registers(cpu: &HexagonVcpu) -> HexagonRegisters {
    let CpuState::Hexagon(state) = cpu.get_state().unwrap() else {
        unreachable!()
    };
    state.regs
}

fn compare(words: &[u32], level: OptLevel, tag: &str, ram: &Arc<GuestMemoryMmap>) -> bool {
    for (i, word) in words.iter().enumerate() {
        ram.write_obj(word.to_le(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let make = || HexagonVcpu::new(0, ram.clone(), V69, Endianness::Little);
    let mut candidate = make();
    let mut reference = make();
    for (visit, seed) in [0, 1, 7, 15].into_iter().enumerate() {
        let state = initial(seed, tag.starts_with("V6_"));
        candidate.set_state(&state).unwrap();
        let exit = candidate.step_jit(level);
        let native = candidate.jit_stats().native_packets;
        if visit == 0 && native == 0 {
            return false;
        }
        let label = || format!("{tag} {words:08x?} {level:?} seed={seed}");
        assert_eq!(native, visit as u64 + 1, "{}", label());
        reference.set_state(&state).unwrap();
        let direct = reference.step_insn();
        assert_eq!(format!("{exit:?}"), format!("{direct:?}"), "{}", label());
        let a = registers(&candidate);
        let b = registers(&reference);
        assert_eq!(a.r, b.r, "{}", label());
        assert_eq!(a.p, b.p, "{}", label());
        assert_eq!(a.c, b.c, "{}", label());
        assert_eq!(a.v, b.v, "{}", label());
        assert_eq!(a.q, b.q, "{}", label());
        assert_eq!(
            candidate.instruction_count(),
            reference.instruction_count(),
            "{}",
            label()
        );
    }
    true
}

#[test]
fn admitted_scalar_packets_match_direct_execution_at_all_levels() {
    let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0x1000), 4096)]).unwrap());
    let mut admitted = [0usize; 3];
    let mut total = 0;
    for enc in encodings() {
        let name = opcode::opcode_name(enc.opcode);
        let words = packet(enc, V69).unwrap();
        total += 1;
        if memory::single_access(enc, &words) {
            // Differentiate memory in separate, initialized address spaces.
            continue;
        }
        for (i, level) in [OptLevel::O0, OptLevel::O1, OptLevel::O2]
            .into_iter()
            .enumerate()
        {
            if !compare(&words, level, name, &ram) {
                continue;
            }
            admitted[i] += 1;
            // Keep .new sources and required prefixes. Vary five-bit
            // operands on full register forms to break all-zero aliases.
            if enc.opcode == opcode::Opcode::A4_ext {
                continue;
            }
            let mut variant = words.clone();
            let word = variant.last_mut().unwrap();
            let Some(op) = opcode::decode_word(*word) else {
                continue;
            };
            for field in op.fields {
                let value = match field.letter {
                    b'd' | b'x' => 12u32,
                    b's' => 10,
                    b't' => 4,
                    b'u' => 6,
                    _ => continue,
                };
                if field.bits.len() != 5 {
                    continue;
                }
                for (n, bit) in field.bits.iter().rev().enumerate() {
                    *word = (*word & !(1 << bit)) | (((value >> n) & 1) << bit);
                }
            }
            if words != variant {
                assert!(
                    compare(&variant, level, name, &ram),
                    "{name} {variant:08x?} {level:?}"
                );
            }
        }
    }
    assert_eq!(total, 1596);
    eprintln!(
        "[audit] V69 native scalar packets outside the memory sweep O0/O1/O2 {admitted:?} from {total} encodings"
    );
    if std::env::var_os("RAX_NO_JIT").is_some() {
        assert_eq!(admitted, [0; 3]);
    } else {
        assert_eq!(admitted, [1122; 3]);
    }
}

fn vector_packet(name: &str, word: u32) -> Vec<u32> {
    if name.starts_with("V6_vhist") || name.starts_with("V6_vwhist") {
        // V31.tmp = V31. The source also contains live counters.
        vec![0x1e01_5fdf, word]
    } else if matches!(name, "V6_vassign_tmp" | "V6_vcombine_tmp") {
        // Consume the temporary in a word add, reading both halves of a pair.
        let d = word & 31;
        vec![word & !0x8000, 0x1c40_c004 | (d << 8) | ((d ^ 1) << 16)]
    } else {
        vec![word]
    }
}

#[test]
fn admitted_vector_packets_preserve_all_v_and_q_values_at_all_levels() {
    use opcode::{ENCODINGS_BY_ICLASS, ENCODINGS_MISC, EncClass};
    let ram = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0x1000), 4096)]).unwrap());
    let mut admitted = [0usize; 3];
    let mut total = 0;
    for enc in ENCODINGS_BY_ICLASS
        .into_iter()
        .flatten()
        .chain(ENCODINGS_MISC)
        .filter(|enc| enc.class == EncClass::ExtMmvec)
    {
        total += 1;
        let name = opcode::opcode_name(enc.opcode);
        // Memory instructions require a mapped data fixture.
        if ["V6_vL32", "V6_vS32", "V6_vgather", "V6_vscatter"]
            .iter()
            .any(|prefix| name.starts_with(prefix))
        {
            continue;
        }
        // VDEAL and VSHUFF write independent Vy and Vx registers.
        // Vy=Vx=0 would exercise the conflict path instead of arithmetic.
        let word = enc.value
            | 0xc000
            | match name {
                "V6_vdeal" | "V6_vshuff" => 1 << 8,
                _ => 0,
            };
        for (i, level) in [OptLevel::O0, OptLevel::O1, OptLevel::O2]
            .into_iter()
            .enumerate()
        {
            let words = vector_packet(name, word);
            if !compare(&words, level, name, &ram) {
                assert!(
                    std::env::var_os("RAX_NO_JIT").is_some(),
                    "{name} {words:08x?} {level:?}"
                );
                continue;
            }
            admitted[i] += 1;
            // Break the all-zero aliases and exercise both pair orders.
            for reverse in [0u32, 1] {
                let mut varied = word;
                for field in opcode::decode_word(word).unwrap().fields {
                    let value = match (field.letter, field.bits.len()) {
                        (b'd' | b'x', 5) => 30 | reverse,
                        (b'u' | b's', 5) => 6 | reverse,
                        (b'v' | b't', 5) => 20 | reverse,
                        (b'd' | b'x', 2) => 3,
                        (b'u', 2) => 1,
                        (b'v', 2) => 2,
                        _ => continue,
                    };
                    for (n, bit) in field.bits.iter().rev().enumerate() {
                        varied = (varied & !(1 << bit)) | (((value >> n) & 1) << bit);
                    }
                }
                assert!(
                    compare(&vector_packet(name, varied), level, name, &ram),
                    "{name} {varied:08x} {level:?}"
                );
            }
        }
    }
    assert_eq!(total, 597);
    eprintln!(
        "[audit] V69 native canonical HVX packets O0/O1/O2 {admitted:?} from {total} encodings"
    );
    if std::env::var_os("RAX_NO_JIT").is_some() {
        assert_eq!(admitted, [0; 3]);
    } else {
        assert_eq!(admitted, [465; 3]);
    }
}
