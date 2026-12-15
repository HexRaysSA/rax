//! Exercise the actual packet compiler and compare every scalar
//! transfer against the direct CPU in an independent guest address space.
use super::*;
use crate::isa::hexagon::decode::{DecodedInsn, decode};

pub(super) fn single_access(enc: &opcode::Encoding, words: &[u32]) -> bool {
    let ext = opcode::extension_field(enc.opcode).and_then(|(_, mandatory)| mandatory.then_some(0));
    matches!(
        decode(*words.last().unwrap(), ext, V69).insn,
        DecodedInsn::Load { .. }
            | DecodedInsn::LoadAlign { .. }
            | DecodedInsn::LoadUnpack { .. }
            | DecodedInsn::MemOp { .. }
            | DecodedInsn::DcZero { .. }
            | DecodedInsn::Store { .. }
            | DecodedInsn::StoreImm { .. }
            | DecodedInsn::StoreNew { .. }
            | DecodedInsn::LoadLocked { .. }
            | DecodedInsn::StoreCond { .. }
            | DecodedInsn::AllocFrame { .. }
            | DecodedInsn::DeallocFrame { .. }
            | DecodedInsn::DeallocReturn { .. }
    )
}

pub(super) fn operands(words: &mut [u32]) {
    // Separate both halves of each pair from its base and index. Keep
    // new-value distances, predicate indices and extender fields intact.
    let word = words.last_mut().unwrap();
    for field in opcode::decode_word(*word).unwrap().fields {
        if field.bits.len() != 5 {
            continue;
        }
        let value = match field.letter {
            b'd' => 8u32,
            b'x' => 4,
            b's' => 6,
            b't' => 12,
            b'u' => 2,
            b'v' => 1,
            b'e' => 14,
            b'y' => 10,
            _ => continue,
        };
        for (n, bit) in field.bits.iter().rev().enumerate() {
            *word = (*word & !(1 << bit)) | (((value >> n) & 1) << bit);
        }
    }
}

pub(super) fn input(seed: u32, name: &str) -> CpuState {
    let mut regs = HexagonRegisters::default();
    regs.set_pc(0x1000);
    for (i, r) in regs.r.iter_mut().enumerate() {
        *r = 0x2000 + ((i as u32 * 7 + seed * 3) & 63) * 8;
    }
    if name == "Y2_dczeroa" {
        regs.r[6] &= !31;
    }
    if name.ends_with("_pbr") {
        // Reverse the low halfword to form an eight-byte aligned EA.
        regs.r[4] = 0x0800;
    }
    if seed & 2 != 0 {
        regs.r[1] = regs.r[2]; // P0.new = cmp.eq(R1,R2)
    }
    regs.p = [if seed & 1 != 0 { 1 } else { 0xfe }; 4];
    regs.c[6] = 0x100;
    regs.c[11] = 0x3000;
    regs.c[12] = 0x2000;
    regs.c[17] = 0x8be4_213d;
    CpuState::hexagon(regs)
}

#[test]
fn scalar_transfers_preserve_all_registers_and_ram_at_every_level() {
    const SIZE: usize = 0x20000;
    let ram = || Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), SIZE)]).unwrap());
    let left = ram();
    let right = ram();
    let mut bytes: Vec<_> = (0..SIZE as u32)
        .map(|n| n.wrapping_mul(0x9134_00ef).rotate_left(7) as u8)
        .collect();
    let mut a = vec![0u8; SIZE];
    let mut b = a.clone();
    let mut total = 0;
    let mut native = [0; 3];
    let enabled = std::env::var_os("RAX_NO_JIT").is_none();
    for enc in encodings() {
        let mut words = packet(enc, V69).unwrap();
        if !single_access(enc, &words) {
            continue;
        }
        total += 1;
        let name = opcode::opcode_name(enc.opcode);
        operands(&mut words);
        for endian in [Endianness::Little, Endianness::Big] {
            for (i, word) in words.iter().enumerate() {
                let offset = 0x1000 + 4 * i;
                let code = match endian {
                    Endianness::Little => word.to_le_bytes(),
                    Endianness::Big => word.to_be_bytes(),
                };
                bytes[offset..offset + 4].copy_from_slice(&code);
            }
            for (n, level) in [OptLevel::O0, OptLevel::O1, OptLevel::O2]
                .into_iter()
                .enumerate()
            {
                let mut reference = HexagonVcpu::new(0, left.clone(), V69, endian);
                let mut candidate = HexagonVcpu::new(0, right.clone(), V69, endian);
                for seed in 0..4 {
                    let label = || format!("{name} {words:08x?} {level:?} {endian:?} seed={seed}");
                    let state = input(seed, name);
                    left.write_slice(&bytes, GuestAddress(0)).unwrap();
                    right.write_slice(&bytes, GuestAddress(0)).unwrap();
                    reference.set_state(&state).unwrap();
                    candidate.set_state(&state).unwrap();
                    let direct = reference.step_insn();
                    let actual = candidate.step_jit(level);
                    assert!(matches!(direct, Ok(None)), "{} direct {direct:?}", label());
                    assert!(matches!(actual, Ok(None)), "{} JIT {actual:?}", label());
                    let count = candidate.jit_stats().native_packets;
                    assert_eq!(
                        count,
                        if enabled { u64::from(seed) + 1 } else { 0 },
                        "{}",
                        label()
                    );
                    let x = registers(&reference);
                    let y = registers(&candidate);
                    assert_eq!(x.r, y.r, "{}", label());
                    assert_eq!(x.p, y.p, "{}", label());
                    assert_eq!(x.c, y.c, "{}", label());
                    assert_eq!(x.v, y.v, "{}", label());
                    assert_eq!(x.q, y.q, "{}", label());
                    assert_eq!(
                        reference.instruction_count(),
                        candidate.instruction_count(),
                        "{}",
                        label()
                    );
                    left.read_slice(&mut a, GuestAddress(0)).unwrap();
                    right.read_slice(&mut b, GuestAddress(0)).unwrap();
                    if a != b {
                        let address = a.iter().zip(&b).position(|(x, y)| x != y).unwrap();
                        panic!(
                            "{} memory[{address:#x}] direct={:#x} native={:#x}",
                            label(),
                            a[address],
                            b[address]
                        );
                    }
                }
                native[n] += candidate.jit_stats().native_packets;
            }
        }
    }
    eprintln!(
        "[audit] V69 {total} scalar transfer encodings, native invocations O0/O1/O2 {native:?}"
    );
    assert_eq!(total, 471);
    assert_eq!(native, if enabled { [471 * 2 * 4; 3] } else { [0; 3] });
}
