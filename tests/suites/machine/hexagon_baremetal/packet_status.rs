//! V5x Table 2-6 and V69 Table 2-3. Use independent literal masks so a
//! change in either implementation cannot change the expected bits.
use super::packet_memory::{context, function_at, machine, regs};
use rax::config::{Endianness, HexagonIsa::*};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

#[test]
fn usr_scalar_and_paired_transfers_preserve_hardware_owned_bits() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        let mask: u32 = match isa {
            // The prefetch allocation on V4 follows the V5x layout.
            V4 => 0x000d_e301,
            V5 | V55 => 0x3ecd_e33f,
            _ => 0x3ec1_ff3f,
        };
        for write in [0x6220_c008, 0x6320_c008] {
            // Read old USR, write USR or C9:8, read back C9:8 and USR.
            let words: [u32; 4] = [0x6a08_c006, write, 0x6808_c002, 0x6a08_c007];
            let endian = Endianness::Little;
            let (_, ram, mut before) = machine(words[0], 0xdead_beef, 0x1000, endian);
            for (i, word) in words.iter().enumerate() {
                ram.write_obj(word.to_le(), GuestAddress(0x1000 + i as u64 * 4))
                    .unwrap();
            }
            let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
            let functions = [OptLevel::O0, OptLevel::O1, OptLevel::O2]
                .map(|level| (level, function_at(&words, level, isa, 0x1000)));
            let mut mem = FlatMemory::new(0x100);
            let mut interpreter = SmirInterpreter::new();
            for source in [0, u32::MAX]
                .into_iter()
                .chain((0..32).flat_map(|i| [1u32 << i, !(1u32 << i)]))
            {
                // Invert the initial bits to detect both ignored writes and
                // accidental changes to PFA, even when reserved bits are set.
                let old = !source;
                before.c[8] = old;
                before.r[0] = source;
                let visible = old & (mask | 0x8000_0000);
                let stored = (source & mask) | (old & 0x8000_0000);
                let expected = (visible, stored, 0x1008, stored, stored);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                for _ in 0..4 {
                    assert!(cpu.step_insn().unwrap().is_none());
                }
                let after = regs(&cpu);
                let r = &after.r;
                assert_eq!(
                    (r[6], r[2], r[3], r[7], after.c[8]),
                    expected,
                    "direct {isa:?} {write:08x} {source:08x}"
                );
                assert_eq!(after.pc(), 0x1010);
                for (level, f) in &functions {
                    let mut ctx = context(&before);
                    let result =
                        interpreter.execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
                    assert!(
                        matches!(result, BlockResult::Exit(ExitReason::Halt)),
                        "{result:?}"
                    );
                    assert_eq!(ctx.insn_count, 4);
                    let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                        unreachable!()
                    };
                    let r = &h.r;
                    assert_eq!(
                        (r[6], r[2], r[3], r[7], h.usr),
                        expected,
                        "{level:?} {isa:?} {write:08x} {source:08x}"
                    );
                }
            }
        }
    }
}
