//! V68 section 5.1: effective addresses inhabit the 32-bit byte address space.
use super::packet_memory::{LOW_MEMORY, lifted, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::memory::SmirMemory;
use rax::smir::ir::types::{ArchReg, HexagonReg};
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason};
use rax::vm::vcpu::{CpuState, VCpu};
use vm_memory::{Bytes, GuestAddress};

#[derive(Clone, Copy)]
enum Effect {
    Load(usize, bool),
    LoadPair,
    Store(usize, u64),
    Rmw,
}
use Effect::*;

fn contract(word: u32, effect: Effect) {
    for endian in [Endianness::Little, Endianness::Big] {
        let (mut cpu, memory, mut before) = machine(word, 0xfffffff0, 0x1000, endian);
        before.r[4] = 8;
        before.c[11] = 0xffffffc0;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let mut expected_registers = before.r;
        let mut expected_memory = LOW_MEMORY;
        let write = match effect {
            Load(width, signed) => {
                expected_registers[3] = match width {
                    1 => {
                        if signed {
                            LOW_MEMORY[0] as i8 as i32 as u32
                        } else {
                            LOW_MEMORY[0] as u32
                        }
                    }
                    2 => {
                        let bytes = LOW_MEMORY[..2].try_into().unwrap();
                        let value = match endian {
                            Endianness::Little => u16::from_le_bytes(bytes),
                            Endianness::Big => u16::from_be_bytes(bytes),
                        };
                        if signed {
                            value as i16 as i32 as u32
                        } else {
                            value as u32
                        }
                    }
                    4 => match endian {
                        Endianness::Little => {
                            u32::from_le_bytes(LOW_MEMORY[..4].try_into().unwrap())
                        }
                        Endianness::Big => u32::from_be_bytes(LOW_MEMORY[..4].try_into().unwrap()),
                    },
                    _ => unreachable!(),
                };
                None
            }
            LoadPair => {
                let value = match endian {
                    Endianness::Little => u64::from_le_bytes(LOW_MEMORY),
                    Endianness::Big => u64::from_be_bytes(LOW_MEMORY),
                };
                expected_registers[2] = value as u32;
                expected_registers[3] = (value >> 32) as u32;
                None
            }
            Store(width, value) => Some((width, value)),
            Rmw => {
                let value = match endian {
                    Endianness::Little => u32::from_le_bytes(LOW_MEMORY[..4].try_into().unwrap()),
                    Endianness::Big => u32::from_be_bytes(LOW_MEMORY[..4].try_into().unwrap()),
                };
                Some((4, u64::from(value.wrapping_add(1))))
            }
        };
        if let Some((width, value)) = write {
            let bytes = match endian {
                Endianness::Little => value.to_le_bytes(),
                Endianness::Big => value.to_be_bytes(),
            };
            expected_memory[..width].copy_from_slice(match endian {
                Endianness::Little => &bytes[..width],
                Endianness::Big => &bytes[8 - width..],
            });
        }
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r, expected_registers);
        let mut after = [0; 8];
        memory.read_slice(&mut after, GuestAddress(0x10)).unwrap();
        assert_eq!(after, expected_memory);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            if endian != Endianness::Little {
                continue;
            }
            let (state, mut memory, result) = lifted(&[word], &before, level);
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{word:x}, {level:?}: {result:?}"
            );
            for index in 0..32 {
                assert_eq!(
                    state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(index))),
                    expected_registers[index as usize] as u64
                );
            }
            memory.read(0x10, &mut after).unwrap();
            assert_eq!(after, expected_memory);
        }
    }
}

// LLVM 23 V68 encodings. Base+32, base+(8<<2), or GP+80 wraps to 0x10.
macro_rules! case {
    ($name:ident, $word:expr, $effect:expr) => {
        #[test]
        fn $name() {
            contract($word, $effect);
        }
    };
}
case!(byte_load_wraps, 0x9101c403, Load(1, true));
case!(half_load_wraps, 0x9141c203, Load(2, true));
case!(unsigned_half_load_wraps, 0x9161c203, Load(2, false));
case!(word_load_wraps, 0x9181c103, Load(4, false));
case!(double_load_wraps, 0x91c1c082, LoadPair);
case!(half_store_wraps, 0xa141c210, Store(2, 0x3344));
case!(word_store_wraps, 0xa181c208, Store(4, 0x11223344));
case!(double_store_wraps, 0xa1c1c204, Store(8, 0x5566778811223344));
case!(scaled_index_load_wraps, 0x3a81e403, Load(4, false));
case!(scaled_index_store_wraps, 0x3b81e402, Store(4, 0x11223344));
case!(global_pointer_load_wraps, 0x4980c283, Load(4, false));
case!(rmw_wraps, 0x3f41c401, Rmw);

#[test]
fn underflow_faults_name_the_32_bit_address_and_preserve_ram() {
    for (word, write) in [(0x9781ff03, false), (0xa781e2f8, true)] {
        let (mut cpu, _, before) = machine(word, 0x10, 0x1000, Endianness::Little);
        let error = cpu.step_insn().unwrap_err();
        assert!(
            matches!(
                error,
                rax::Error::GuestMemory(vm_memory::GuestMemoryError::InvalidGuestAddress(
                    GuestAddress(0xfffffff0)
                ))
            ),
            "{error:?}"
        );
        assert_eq!(regs(&cpu).r, before.r);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let (state, mut memory, result) = lifted(&[word], &before, level);
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::MemoryFault { addr:0xfffffff0, write:w }) if w==write),
                "{word:x}, {level:?}: {result:?}"
            );
            for index in 0..32 {
                assert_eq!(
                    state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(index))),
                    before.r[index as usize] as u64
                );
            }
            let mut after = [0; 32];
            memory.read(0x2000, &mut after).unwrap();
            assert_eq!(after, [0xa5; 32]);
        }
    }
}

#[test]
fn predicated_accesses_wrap_when_enabled_and_cancel_when_disabled() {
    for word in [0x4181c103, 0x4081c240] {
        for predicate in [0, 0xff] {
            let (mut cpu, memory, mut before) =
                machine(word, 0xfffffff0, 0x1000, Endianness::Little);
            before.p[0] = predicate;
            cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            let expected = regs(&cpu);
            let mut expected_memory = [0; 8];
            memory
                .read_slice(&mut expected_memory, GuestAddress(0x10))
                .unwrap();
            assert_eq!(
                expected.r[3],
                if word == 0x4181c103 && predicate != 0 {
                    0x98badcfe
                } else {
                    before.r[3]
                }
            );
            assert_eq!(
                &expected_memory[..4],
                if word == 0x4081c240 && predicate != 0 {
                    &[0x44, 0x33, 0x22, 0x11]
                } else {
                    &LOW_MEMORY[..4]
                }
            );
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let (state, mut memory, result) = lifted(&[word], &before, level);
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                assert_eq!(
                    state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(3))),
                    expected.r[3] as u64
                );
                let mut after = [0; 8];
                memory.read(0x10, &mut after).unwrap();
                assert_eq!(after, expected_memory);
            }
        }
    }
}

#[test]
fn store_immediate_routes_the_extender_to_data_and_preserves_the_scaled_offset() {
    // PRM V68 Store immediate. Independent LLVM words, full RAM and
    // adjacent sentinel check. The first pair stores the Linux early_param
    // callback address with R1 as the base instead of R29.
    for (words, offset, bytes, p0) in [
        (
            &[0x0c00_4083, 0x3c41_c0ac][..],
            4,
            &[0xec, 0x20, 0x00, 0xc0][..],
            0,
        ),
        (&[0x3c41_e100], 8, &[0x80, 0xff, 0xff, 0xff], 0),
        (&[0x3c21_c1ff], 6, &[0x7f, 0], 0),
        (&[0x3c01_e1df], 3, &[0xdf], 0),
        (&[0x0800_4000, 0x3841_e111], 8, &[0x31, 0, 0, 0x80], 0xff),
        (&[0x0800_4000, 0x3841_e111], 8, &[], 0),
        (
            &[0xf203_4300, 0x0000_4204, 0x3921_e083],
            2,
            &[0x23, 0x81],
            0,
        ),
        (&[0x0000_4003, 0x3881_c383], 7, &[0xc3], 0),
        (&[0x0000_4003, 0x3881_c383], 7, &[], 0xff),
    ] {
        let (mut cpu, ram, mut before) = machine(words[0], 0x2000, 0x1000, Endianness::Little);
        before.p[0] = p0;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        for (i, w) in words.iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        let mut expected = [0xa5; 32];
        expected[offset..offset + bytes.len()].copy_from_slice(bytes);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(cpu.instruction_count(), 1);
        assert_eq!(regs(&cpu).r, before.r);
        let mut data = [0; 32];
        ram.read_slice(&mut data, GuestAddress(0x2000)).unwrap();
        assert_eq!(data, expected, "direct {words:08x?}");
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let (after, mut memory, exit) = lifted(words, &before, level);
            assert!(
                matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                "{exit:?}"
            );
            assert_eq!(after.insn_count, 1);
            memory.read(0x2000, &mut data).unwrap();
            assert_eq!(data, expected, "{level:?} {words:08x?}");
        }
    }
}

#[test]
fn predicated_loads_have_independent_unscaled_extenders() {
    // Linux v6.12 __next_mem_range_rev. The two words of the previous
    // region come from R13-12 and R13-8. Both predicates test old P3.
    let words = [0x0fff_7fff, 0x458d_5e8f, 0x0fff_7fff, 0x458d_df1c];
    for enabled in [true, false] {
        let (mut cpu, ram, mut before) = machine(words[0], 0, 0x1000, Endianness::Little);
        before.p[3] = if enabled { 0xfe } else { 1 };
        before.r[13] = if enabled { 0x1c } else { 0xffff_fff0 };
        before.r[15] = 0xaaaa_aaaa;
        before.r[28] = 0xbbbb_bbbb;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        for (i, w) in words.iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        let mut expected = before.r;
        if enabled {
            expected[15] = 0x98ba_dcfe;
            expected[28] = 0x1032_5476;
        }
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r, expected);
        assert_eq!(cpu.current_pc(), 0x1010);
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let (after, _, exit) = lifted(&words, &before, level);
            assert!(
                matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                "{exit:?}"
            );
            assert_eq!(after.insn_count, 1);
            for (i, value) in expected.iter().enumerate() {
                assert_eq!(
                    after.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(i as u8))),
                    u64::from(*value),
                    "R{i} {level:?}"
                );
            }
        }
    }
}

#[test]
fn a_new_predicate_and_new_store_data_have_independent_issue_dependencies() {
    // The guard comes from the next word. The store reaches back across
    // that comparison (Nt=4) to the guarded add. An inactive store must
    // not check the deliberately misaligned and unmapped address.
    let words = [0xfb06_6704, 0xf201_4200, 0x42a5_d400];
    for enabled in [false, true] {
        let (mut cpu, ram, mut r) = machine(words[0], 5, 0x1000, Endianness::Little);
        r.r[2] = if enabled { 5 } else { 4 };
        r.r[4] = 0x1234;
        r.r[5] = if enabled { 0x2000 } else { 0x5001 };
        r.r[6] = 0xcafe_0000;
        r.r[7] = 0xbabe;
        r.p[0] = if enabled { 0 } else { 0xff };
        for (i, w) in words.iter().enumerate() {
            ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
                .unwrap();
        }
        cpu.set_state(&CpuState::hexagon(r.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let value = if enabled {
            0xcafe_babe_u32
        } else {
            0xa5a5_a5a5
        };
        let r4 = if enabled { value } else { r.r[4] };
        assert_eq!(regs(&cpu).r[4], r4);
        assert_eq!(
            ram.read_obj::<[u8; 4]>(GuestAddress(0x2000)).unwrap(),
            value.to_le_bytes()
        );
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let (after, mut mem, exit) = lifted(&words, &r, level);
            assert!(
                matches!(exit, BlockResult::Exit(ExitReason::Halt)),
                "{exit:?}"
            );
            assert_eq!(
                after.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(4))),
                u64::from(r4)
            );
            let mut bytes = [0u8; 4];
            mem.read(0x2000, &mut bytes).unwrap();
            assert_eq!(bytes, value.to_le_bytes());
        }
    }
}

#[test]
fn data_extender_never_changes_a_store_alignment_fault_address() {
    use rax::error::MemoryAccessKind::Write;
    // The high bit extends the stored immediate, not the base offset.
    for (word, offset, width) in [
        (0x3c41_c080u32, 4, 4), // memw(R1+#4)=##0x80000000
        (0x3821_c0c0, 2, 2),    // if (P2) memh(R1+#2)=##0x80000000
    ] {
        let words = [0x0800_4000, word];
        let (mut cpu, ram, mut before) = machine(words[0], 0x2001, 0x1000, Endianness::Little);
        ram.write_obj(word.to_le(), GuestAddress(0x1004)).unwrap();
        before.p[2] = 1;
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        super::packet_memory::assert_alignment(
            cpu.step_insn().unwrap_err(),
            0x1000,
            0x2001 + offset,
            width,
            Write,
        );
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let (_, _, result) = lifted(&words, &before, level);
            assert!(
                matches!(result,BlockResult::Exit(ExitReason::AlignmentFault {
                pc:0x1000,address,alignment,access:Write
            }) if address==0x2001+offset && alignment==width),
                "{word:08x} {level:?} {result:?}"
            );
        }
    }
}

#[test]
fn raw_control_state_cannot_supply_low_gp_bits_to_reads_or_addresses() {
    // V69 Table 2-8. Preserve bit 6 and ignore bits 5:0 of C11.
    for (word, reg, expected) in [
        (0x6a0b_c000, 0, 0x2000),      // R0=GP
        (0x680a_c000, 1, 0x2000),      // R1:0=C11:10
        (0x4980_c020, 0, 0xa5a5_a5a5), // R0=memw(GP+#4)
    ] {
        let (mut cpu, _, mut entry) = machine(word, 0, 0x1000, Endianness::Little);
        for low in 0..64 {
            entry.c[11] = 0x2000 | low;
            assert_eq!(entry.control(11), 0x2000);
            cpu.set_state(&CpuState::hexagon(entry.clone())).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(regs(&cpu).r[reg], expected);
            for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
                let (state, _, result) = lifted(&[word], &entry, level);
                assert!(
                    matches!(result, BlockResult::Exit(ExitReason::Halt)),
                    "{result:?}"
                );
                assert_eq!(
                    state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(reg as u8))),
                    u64::from(expected)
                );
                assert_eq!(
                    state.read_arch_reg(ArchReg::Hexagon(HexagonReg::Gp)),
                    0x2000
                );
            }
        }
        entry.c[11] = 0x207f;
        assert_eq!(entry.control(11), 0x2040);
    }
}
