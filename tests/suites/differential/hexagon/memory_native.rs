//! Use the same guest bytes and initial arena as the direct/QEMU
//! comparison. Check actual native entry for every eligible packet,
//! including the non-memory producers used by multi-packet fixtures.
use super::*;
use rax::isa::hexagon::decode::{DecodedInsn, decode, decode_duplex};
use rax::smir::optimize::OptLevel;

fn required(words: &[u32], isa: HexagonIsa) -> bool {
    use DecodedInsn::*;
    let mut prefix = None;
    let mut count = 0;
    let mut observe = |instruction: DecodedInsn| {
        match instruction {
            Load { .. }
            | LoadAlign { .. }
            | LoadUnpack { .. }
            | MemOp { .. }
            | DcZero { .. }
            | Store { .. }
            | StoreNew { .. }
            | StoreImm { .. }
            | StoreCond {
                success_pred: None, ..
            }
            | DeallocFrame { .. }
            | DeallocReturn { .. } => count += 1,
            LoadLocked { .. } | StoreCond { .. } | AllocFrame { .. } => {
                return false;
            }
            _ => {}
        }
        count <= 1
    };
    for &word in words {
        if (word >> 14) & 3 == 0 {
            let (high, low) = decode_duplex(word, isa).unwrap();
            return observe(high.insn) && observe(low.insn);
        }
        let decoded = decode(word, prefix.take(), isa);
        if let ImmExt { value } = decoded.insn {
            prefix = Some(value);
        } else if !observe(decoded.insn) {
            return false;
        }
    }
    true
}

pub(super) fn check(
    isa: HexagonIsa,
    words: &[u32],
    entry: &CpuState,
    initial: &[u8; ARENA],
    base: u32,
    expected: &HexagonRegisters,
    expected_bytes: &[u8; ARENA],
) {
    let enabled = std::env::var_os("RAX_NO_JIT").is_none();
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let memory =
            Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x20_0000)]).unwrap());
        for (i, &word) in words.iter().enumerate() {
            memory
                .write_obj(
                    word.to_le(),
                    GuestAddress(u64::from(CODE_ADDR) + 4 * i as u64),
                )
                .unwrap();
        }
        memory
            .write_slice(initial, GuestAddress(base.into()))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, memory.clone(), isa, Endianness::Little);
        cpu.set_state(entry).unwrap();
        let label = || format!("{isa:?} {level:?} words={words:08x?} entry={entry:?}");
        let mut pc = u64::from(CODE_ADDR);
        for packet in words.split_inclusive(|w| matches!((w >> 14) & 3, 0 | 3)) {
            let before = cpu.jit_stats().native_packets;
            let exit = cpu.step_jit(level);
            assert!(matches!(exit, Ok(None)), "{} {exit:?}", label());
            pc += 4 * packet.len() as u64;
            assert_eq!(cpu.current_pc(), pc, "{}", label());
            if !enabled || required(packet, isa) {
                assert_eq!(
                    cpu.jit_stats().native_packets - before,
                    u64::from(enabled),
                    "{} packet={packet:08x?}",
                    label()
                );
            }
        }
        let CpuState::Hexagon(after) = cpu.get_state().unwrap() else {
            unreachable!()
        };
        assert_eq!(after.regs.r, expected.r, "{}", label());
        assert_eq!(after.regs.p, expected.p, "{}", label());
        assert_eq!(after.regs.usr(), expected.usr(), "{}", label());
        let mut bytes = [0; ARENA];
        memory
            .read_slice(&mut bytes, GuestAddress(base.into()))
            .unwrap();
        assert_eq!(&bytes, expected_bytes, "{}", label());
    }
}
