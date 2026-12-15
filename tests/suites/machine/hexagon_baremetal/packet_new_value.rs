//! V68 PRM §§5.6 and 10.10. Nt counts preceding instructions, omitting
//! constant extenders. Post-increment and absolute-set addresses cannot forward.

use super::packet_memory::{lifted, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::ir::types::{ArchReg, HexagonReg};
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

fn store(
    words: &[u32],
    init: &HexagonRegisters,
    expected: &[u32; 32],
    offset: usize,
    width: usize,
    value: u32,
) {
    let (mut cpu, memory, _) = machine(words[0], 0, 0x1000, Endianness::Little);
    for (i, word) in words.iter().enumerate() {
        memory
            .write_slice(&word.to_le_bytes(), GuestAddress(0x1000 + i as u64 * 4))
            .unwrap();
    }
    let mut before = init.clone();
    before.set_pc(0x1000);
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    let mut bytes = [0xa5; 32];
    bytes[offset..offset + width].copy_from_slice(&value.to_le_bytes()[..width]);
    let mut got = [0; 32];
    memory.read_slice(&mut got, GuestAddress(0x2000)).unwrap();
    assert_eq!(got, bytes, "direct {words:08x?}");
    assert_eq!(&regs(&cpu).r, expected, "direct {words:08x?}");
    assert_eq!(cpu.current_pc(), 0x1000 + words.len() as u64 * 4);
    assert_eq!(cpu.instruction_count(), 1);
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let (state, mut memory, result) = lifted(words, &before, level);
        assert!(
            matches!(result, BlockResult::Exit(ExitReason::Halt)),
            "{level:?} {result:?}"
        );
        memory.read(0x2000, &mut got).unwrap();
        assert_eq!(got, bytes, "{level:?} {words:08x?}");
        for (reg, expected) in expected.iter().enumerate() {
            assert_eq!(
                state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(reg as u8))),
                u64::from(*expected),
                "{level:?} R{reg} {words:08x?}"
            );
        }
        assert_eq!(state.insn_count, 1);
    }
}

#[test]
fn postincrement_data_forwards_for_all_930_base_destination_orders() {
    // LLVM V68 { Rd=memw(Rx++#4); memw(r31)=Rd.new }. Rd is bits 4:0,
    // Rx is bits 20:16. R31 is disjoint from all 31 * 30 assignments.
    for base in 0..31 {
        for dst in 0..31 {
            if base == dst {
                continue;
            }
            let mut initial = HexagonRegisters::default();
            initial.r[base] = 0x10;
            initial.r[31] = 0x2000;
            let mut expected = initial.r;
            expected[base] = 0x14;
            expected[dst] = 0x98ba_dcfe;
            let load = 0x9b80_4020 | (base as u32) << 16 | dst as u32;
            store(
                &[load, 0xa1bf_d200],
                &initial,
                &expected,
                0,
                4,
                expected[dst],
            );
        }
    }
}

#[test]
fn new_stores_extract_bytes_from_data_and_ignore_address_writeback() {
    let mut initial = HexagonRegisters::default();
    initial.r[1] = 0x10;
    initial.r[2] = 0x2000;
    let mut expected = initial.r;
    expected[1] = 0x14;
    expected[4] = 0x98ba_dcfe;
    for (word, width) in [(0xa1a2_c200, 1), (0xa1a2_ca00, 2), (0xa1a2_d200, 4)] {
        store(
            &[0x9b81_4024, word],
            &initial,
            &expected,
            0,
            width,
            expected[4],
        );
    }
    initial.r[1] = 0x3450;
    expected[1] = 0x10;
    store(
        &[0x0000_4000, 0x9b81_5404, 0xa1a2_d200],
        &initial,
        &expected,
        0,
        4,
        expected[4],
    );
}

#[test]
fn new_distance_counts_predicate_only_and_canceled_instructions_but_skips_extenders() {
    let mut initial = HexagonRegisters::default();
    initial.r[0] = 126;
    initial.r[1] = 0x2000;
    initial.r[2] = 41;
    let mut expected = initial.r;
    expected[4] = 42;
    for middle in [0x7505_4000, 0x7e00_4045] {
        store(
            &[0xb002_4024, middle, 0xa1a1_d400],
            &initial,
            &expected,
            0,
            4,
            42,
        );
    }
    store(
        &[0xb002_4024, 0x7505_4000, 0x7506_4001, 0xa1a1_d600],
        &initial,
        &expected,
        0,
        4,
        42,
    );
    store(
        &[0xb002_4024, 0x0000_4000, 0xa1a1_d208],
        &initial,
        &expected,
        8,
        4,
        42,
    );
}

#[test]
fn new_value_from_mmio_resume_is_load_data() {
    let port = rax::devices::map::HEXAGON_DEBUG_MMIO_BASE;
    let (mut cpu, memory, mut before) =
        machine(0x9b81_4024, port as u32, 0x1000, Endianness::Little);
    before.r[2] = 0x2000;
    cpu.set_state(&CpuState::hexagon(before)).unwrap();
    memory
        .write_slice(&0xa1a2_d200u32.to_le_bytes(), GuestAddress(0x1004))
        .unwrap();
    assert!(matches!(cpu.step_insn().unwrap(),Some(VcpuExit::MmioRead{addr,size:4}) if addr==port));
    cpu.complete_io_in(&0x1122_3344u32.to_le_bytes());
    assert!(cpu.step_insn().unwrap().is_none());
    let mut got = [0; 4];
    memory.read_slice(&mut got, GuestAddress(0x2000)).unwrap();
    assert_eq!(u32::from_le_bytes(got), 0x1122_3344);
    assert_eq!(regs(&cpu).r[1], port as u32 + 4);
    assert_eq!(cpu.instruction_count(), 1);
}

#[test]
fn invalid_new_distances_and_pair_producers_reject_before_commit() {
    // Undefined encodings are rejected by policy. In particular neither an
    // invalid Nt nor a nonwriter is allowed to fall back to R0.
    for (first, field) in [
        (0x9b81_4024, 0),
        (0x9b81_4024, 3),
        (0x9b81_4024, 4),
        (0x7505_4000, 2),
        (0xf518_5918, 2),
    ] {
        let (mut cpu, memory, mut initial) = machine(first, 0x10, 0x1000, Endianness::Little);
        initial.r[0] = 0xfeed_face;
        initial.r[2] = 0x2000;
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        memory
            .write_slice(
                &(0xa1a2_d000u32 | field << 8).to_le_bytes(),
                GuestAddress(0x1004),
            )
            .unwrap();
        assert!(cpu.step_insn().is_err(), "{first:08x}, Nt={field}");
        assert_eq!(regs(&cpu).r, initial.r);
        assert_eq!(regs(&cpu).p, initial.p);
        assert_eq!(cpu.current_pc(), 0x1000);
        assert_eq!(cpu.instruction_count(), 0);
        let mut bytes = [0; 4];
        memory.read_slice(&mut bytes, GuestAddress(0x2000)).unwrap();
        assert_eq!(bytes, [0xa5; 4]);
    }
}
