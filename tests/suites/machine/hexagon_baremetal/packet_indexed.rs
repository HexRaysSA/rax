//! Independent, byte-level HVX scatter/gather boundary and alias fixtures.
use super::packet_memory::{context, function, machine, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

const GATHER: u32 = 0x2f04_4001; // vtmp.w=vgather(r4,m0,v1.w).w
const STORE: u32 = 0x2826_c022; // vmem(r6+#0)=vtmp.new
const SCATTER: u32 = 0x2f24_c102; // vscatter(r4,m0,v1.w).w=v2
const ADD: u32 = 0x2f24_c182; // vscatter(r4,m0,v1.w).w+=v2
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

#[test]
fn indexed_element_crossing_the_end_is_dropped_before_memory_access() {
    // V69 HVX Vector Gather/Scatter. M0=7 selects [0x2000,0x2007].
    // Relative offsets 5..=7 point inside, but a word there cannot fit.
    for words in [&[SCATTER][..], &[GATHER, STORE]] {
        for offset in [0u32, 1, 4, 5, 6, 7, 8, u32::MAX] {
            let (mut cpu, mem, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
            mem.write_slice(&STORE.to_le_bytes(), GuestAddress(0x1004))
                .unwrap();
            before.r[4] = 0x2003; // clear low two bits
            before.r[6] = 0x217f;
            before.c[6] = 5; // low two bits forced to ones
            before.v[1].fill(u32::MAX);
            before.v[1][0] = offset;
            before.v[2][0] = 0x8877_6655;
            let input: [u8; 384] =
                std::array::from_fn(|i| (i as u8).wrapping_mul(3).wrapping_add((i / 256) as u8));
            let mut expected = input;
            if offset <= 4 {
                let start = offset as usize;
                if words.len() == 2 {
                    expected[256..260].copy_from_slice(&input[start..start + 4]);
                } else {
                    expected[start..start + 4].copy_from_slice(&[0x55, 0x66, 0x77, 0x88]);
                }
            }
            mem.write_slice(&input, GuestAddress(0x2000)).unwrap();
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            let mut actual = [0; 384];
            mem.read_slice(&mut actual, GuestAddress(0x2000)).unwrap();
            assert_eq!(actual, expected, "direct {words:x?} offset {offset}");
            assert_eq!(regs(&cpu).v, before.v);
            for level in LEVELS {
                let f = function(words, level);
                let mut state = context(&before);
                let mut memory = FlatMemory::with_base(0x2000, 384);
                memory.load(0, &input);
                let result = SmirInterpreter::new().execute_block(
                    &mut state,
                    &mut memory,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                memory.read(0x2000, &mut actual).unwrap();
                assert_eq!(actual, expected, "{level:?} {words:x?} offset {offset}");
            }
        }
    }
}

#[test]
fn unpaired_gather_is_dropped_without_probing_invalid_memory() {
    let word = GATHER | 0x8000;
    let (mut cpu, _, mut before) = machine(word, 0, 0x1000, Endianness::Little);
    before.r[4] = 0xf000_0000;
    before.c[6] = 7;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&cpu).pc(), 0x1004);
    for level in LEVELS {
        let f = function(&[word], level);
        let mut state = context(&before);
        let result = SmirInterpreter::new().execute_block(
            &mut state,
            &mut FlatMemory::new(0),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{result:?}"
        );
        assert_eq!(state.insn_count, 1);
        assert!(
            f.entry_block()
                .unwrap()
                .ops
                .iter()
                .all(|op| !op.kind.reads_memory())
        );
    }
}

#[test]
fn negative_indexed_limit_is_a_precise_vmem_address_error() {
    for words in [&[0x7800_4038, SCATTER][..], &[0x7800_4038, GATHER, STORE]] {
        let (mut cpu, mem, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
        for (i, w) in words.iter().enumerate() {
            mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + i as u64 * 4))
                .unwrap();
        }
        before.r[4] = 0x2000;
        before.r[6] = 0x2100;
        before.c[6] = 0x8000_0000;
        before.r[24] = 0x7777;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(matches!(
            cpu.step_insn().unwrap(),
            Some(VcpuExit::Exception(0x26))
        ));
        assert_eq!(regs(&cpu).pc(), 0x1000);
        assert_eq!(regs(&cpu).r, before.r);
        for level in LEVELS {
            let f = function(words, level);
            let mut state = context(&before);
            let result = SmirInterpreter::new().execute_block(
                &mut state,
                &mut FlatMemory::new(0x4000),
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(
                    result,
                    BlockResult::Exit(ExitReason::Interrupt { vector: 0x26 })
                ),
                "{result:?}"
            );
            assert_eq!((state.pc, state.insn_count), (0x1000, 0));
        }
    }
}

#[test]
fn racing_scatter_adds_preserve_every_contribution_and_wrap_at_element_width() {
    // All lanes of both vCPUs alias one element. The two threads can
    // interleave at every lane, including when a halfword overflows.
    const PACKETS: u32 = 32;
    for (word, width) in [(ADD, 4u32), (0x2f24_c1a2, 2)] {
        for endian in [Endianness::Little, Endianness::Big] {
            let (mut a, mem, mut before) = machine(word, 0, 0x1000, endian);
            let mut b = HexagonVcpu::new(1, mem.clone(), HexagonIsa::V68, endian);
            let opcode = match endian {
                Endianness::Little => word.to_le_bytes(),
                Endianness::Big => word.to_be_bytes(),
            };
            for i in 1..PACKETS {
                mem.write_slice(&opcode, GuestAddress(u64::from(0x1000 + 4 * i)))
                    .unwrap();
            }
            mem.write_slice(&[0xff; 8], GuestAddress(0x2000)).unwrap();
            before.r[4] = 0x2000;
            before.c[6] = width - 1;
            before.v[1].fill(if width == 4 { 3 } else { 0x0001_0001 });
            before.v[2].fill(if width == 4 { 1 } else { 0x0001_0001 });
            let gate = std::sync::Barrier::new(2);
            std::thread::scope(|scope| {
                for cpu in [&mut a, &mut b] {
                    let gate = &gate;
                    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                    scope.spawn(move || {
                        gate.wait();
                        for _ in 0..PACKETS {
                            assert!(cpu.step_insn().unwrap().is_none());
                        }
                    });
                }
            });
            let expected = 2 * PACKETS * (128 / width) - 1;
            let mut data = [0; 8];
            mem.read_slice(&mut data, GuestAddress(0x2000)).unwrap();
            let size = width as usize;
            assert_eq!(data[..size], expected.to_le_bytes()[..size]);
            assert!(data[size..].iter().all(|&b| b == 0xff));

            // Check merging of all aliased lanes within a single SMIR packet.
            for level in LEVELS {
                let f = function(&[word], level);
                let mut state = context(&before);
                let mut memory = FlatMemory::with_base(0x2000, 8);
                memory.load(0, &[0xff; 8]);
                let result = SmirInterpreter::new().execute_block(
                    &mut state,
                    &mut memory,
                    f.entry_block().unwrap(),
                );
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                memory.read(0x2000, &mut data).unwrap();
                assert_eq!(data[..size], (128 / width - 1).to_le_bytes()[..size]);
                assert!(data[size..].iter().all(|&b| b == 0xff));
            }
        }
    }
}

#[test]
fn scatter_add_fault_after_first_lane_cancels_the_entire_packet() {
    use std::sync::Arc;
    use vm_memory::GuestMemoryMmap;

    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x2004)]).unwrap());
    let mut cpu = HexagonVcpu::new(0, mem.clone(), HexagonIsa::V68, Endianness::Little);
    let words = [0x7800_4038, ADD];
    let (_, _, mut before) = machine(ADD, 0, 0x1000, Endianness::Little);
    before.r[24] = 0x88;
    before.r[4] = 0x2000;
    before.c[6] = 7;
    before.v[1][1] = 4;
    before.v[2].fill(5);
    mem.write_slice(&words[0].to_le_bytes(), GuestAddress(0x1000))
        .unwrap();
    mem.write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
        .unwrap();
    mem.write_slice(&[0xcc; 4], GuestAddress(0x2000)).unwrap();
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().is_err());
    let mut result = [0; 4];
    mem.read_slice(&mut result, GuestAddress(0x2000)).unwrap();
    assert_eq!(result, [0xcc; 4]);
    assert_eq!(regs(&cpu).r, before.r);
    assert_eq!(regs(&cpu).pc(), 0x1000);
    for level in LEVELS {
        let f = function(&words, level);
        let mut state = context(&before);
        let mut memory = FlatMemory::with_base(0x2000, 4);
        memory.load(0, &[0xcc; 4]);
        let exit =
            SmirInterpreter::new().execute_block(&mut state, &mut memory, f.entry_block().unwrap());
        assert!(
            matches!(
                exit,
                BlockResult::Exit(ExitReason::MemoryFault { addr: 0x2004, .. })
            ),
            "{exit:?}"
        );
        memory.read(0x2000, &mut result).unwrap();
        assert_eq!(result, [0xcc; 4]);
        assert_eq!((state.pc, state.insn_count), (0x1000, 0));
    }
}

#[test]
fn zero_add_invalidates_a_peer_word_reservation() {
    let (mut owner, mem, mut before) = machine(0x9201_c004, 0x2000, 0x1000, Endianness::Little);
    mem.write_slice(&0xa0a1_c200u32.to_le_bytes(), GuestAddress(0x1004))
        .unwrap();
    mem.write_slice(&ADD.to_le_bytes(), GuestAddress(0x1100))
        .unwrap();
    before.set_pc(0x1100);
    before.r[4] = 0x2000;
    before.c[6] = 3;
    before.v[2].fill(0);
    let mut peer = HexagonVcpu::new(1, mem.clone(), HexagonIsa::V68, Endianness::Little);
    peer.set_state(&CpuState::hexagon(before)).unwrap();
    assert!(owner.step_insn().unwrap().is_none());
    assert!(peer.step_insn().unwrap().is_none());
    assert!(owner.step_insn().unwrap().is_none());
    assert_eq!(regs(&owner).p[0], 0);
    let mut data = [0; 4];
    mem.read_slice(&mut data, GuestAddress(0x2000)).unwrap();
    assert_eq!(data, [0xa5; 4]);
}
