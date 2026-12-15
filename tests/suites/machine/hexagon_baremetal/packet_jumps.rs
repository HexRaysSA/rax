//! V68 PRM §8.7 Table 8-12. Words from LLVM 22 for V68, with independent
//! expected destinations, fallthrough and link values for every predicate path.
use super::packet_memory::{context, machine, regs};
use rax::config::Endianness;
use rax::smir::ir::SmirFunction;
use rax::smir::ir::memory::MemoryError;
use rax::smir::ir::types::{ArchReg, BlockId, FunctionId, HexagonReg, SourceArch};
use rax::smir::lift::{LiftContext, MemoryReader, SmirLifter};
use rax::smir::optimize::{OptLevel, optimize_function};
use rax::smir::{BlockResult, FlatMemory, HexagonLifter, SmirInterpreter};
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu};
use vm_memory::{Bytes, GuestAddress};

struct Code<'a>(&'a [u32]);
impl MemoryReader for Code<'_> {
    fn read(&self, addr: u64, size: usize) -> Result<Vec<u8>, MemoryError> {
        assert_eq!(size, 4);
        self.0
            .get((addr.wrapping_sub(0x1000) / 4) as usize)
            .map(|w| w.to_le_bytes().to_vec())
            .ok_or(MemoryError::OutOfBounds { addr })
    }
}

fn entry(p0: u8, p1: u8) -> HexagonRegisters {
    let mut before = HexagonRegisters::default();
    before.set_pc(0x1000);
    before.r[31] = 0x8765_4321;
    before.p = [p0, p1, 0x55, 0xaa];
    before
}

pub(super) fn verify(
    words: &[u32],
    before: &HexagonRegisters,
    expected: &HexagonRegisters,
    pc: u64,
) {
    verify_transfer(words, before, expected, pc, None);
}

pub(super) fn verify_transfer(
    words: &[u32],
    before: &HexagonRegisters,
    expected: &HexagonRegisters,
    pc: u64,
    exception: Option<u8>,
) {
    let (mut cpu, mem, _) = machine(words[0], 0, 0x1000, Endianness::Little);
    for (i, w) in words.iter().enumerate() {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + (4 * i) as u64))
            .unwrap();
    }
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    let exit = cpu.step_insn().unwrap();
    match exception {
        Some(cause) => assert!(
            matches!(exit, Some(rax::vm::vcpu::VcpuExit::Exception(n)) if n == cause),
            "{exit:?}"
        ),
        None => assert!(exit.is_none(), "{exit:?}"),
    }
    assert_eq!(cpu.current_pc(), pc, "direct {words:08x?}");
    assert_eq!(cpu.instruction_count(), 1);
    let out = regs(&cpu);
    assert_eq!(out.r, expected.r, "direct {words:08x?}");
    assert_eq!(out.p, expected.p, "direct {words:08x?}");
    for i in [0, 1, 2, 3, 8] {
        assert_eq!(out.c[i], expected.c[i], "direct C{i}, {words:08x?}");
    }
    let mut ctx = LiftContext::new(SourceArch::Hexagon);
    // Without a module address map, the interpreter resolves external
    // BlockIds as addresses. Supply these IDs to the real block lifter.
    for addr in (0x1004..=0x1018).step_by(4) {
        ctx.block_cache.insert(addr, BlockId(addr as u32));
    }
    let block = HexagonLifter::default_isa()
        .lift_block(0x1000, &Code(words), &mut ctx)
        .unwrap();
    for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
        let mut f = SmirFunction::new(FunctionId(0), block.id, 0x1000);
        f.add_block(block.clone());
        optimize_function(&mut f, level);
        let mut state = context(before);
        let result = SmirInterpreter::new().execute_block(
            &mut state,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert_eq!(state.pc, pc, "{words:08x?} {level:?}");
        match exception {
            Some(cause) => assert!(
                matches!(result,
                BlockResult::Exit(rax::smir::ExitReason::Interrupt { vector }) if vector == cause),
                "{words:08x?} {level:?} {result:?}"
            ),
            None => assert!(
                matches!(result, BlockResult::Continue(x) if x==pc),
                "{words:08x?} {level:?} wanted {pc:x}, got {result:?}"
            ),
        }
        assert_eq!(state.insn_count, 1);
        for (reg, index) in [
            (HexagonReg::Sa0, 0),
            (HexagonReg::Lc0, 1),
            (HexagonReg::Sa1, 2),
            (HexagonReg::Lc1, 3),
            (HexagonReg::Usr, 8),
        ] {
            assert_eq!(
                state.read_arch_reg(ArchReg::Hexagon(reg)),
                u64::from(expected.c[index]),
                "{words:08x?} {level:?} C{index}"
            );
        }
        for (i, value) in expected.r.iter().enumerate() {
            assert_eq!(
                state.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(i as u8))),
                u64::from(*value),
                "{words:08x?} {level:?} R{i}"
            );
        }
        for (i, value) in expected.p.iter().enumerate() {
            assert_eq!(
                state.read_arch_reg(ArchReg::Hexagon(HexagonReg::P(i as u8))),
                u64::from(*value),
                "{words:08x?} {level:?} P{i}"
            );
        }
    }
}

// V69 §8.8 and p.204. A JR hint occupies slot 2 and never redirects
// execution. Only a separate, real branch can change the packet successor.
#[test]
fn hintjr_preserves_the_next_packet_and_link_in_every_register() {
    for src in 0..32 {
        let mut before = entry(0xff, 0);
        before.r[src] = 0xff00_0001 | (src as u32) << 6;
        let word = 0x52a0_c000 | (src as u32) << 16;
        let (mut cpu, _, _) = machine(word, 0, 0x1000, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(cpu.current_pc(), 0x1004);
        assert_eq!(regs(&cpu).r, before.r);

        // A real block must keep lifting past the hint. A following
        // packet with a direct jump establishes an observable terminator.
        let mut ctx = LiftContext::new(SourceArch::Hexagon);
        ctx.block_cache.insert(0x1010, BlockId(0x1010));
        let block = HexagonLifter::default_isa()
            .lift_block(0x1000, &Code(&[word, 0x5800_c006]), &mut ctx)
            .unwrap();
        for level in [OptLevel::O0, OptLevel::O1, OptLevel::O2] {
            let mut f = SmirFunction::new(FunctionId(0), block.id, 0x1000);
            f.add_block(block.clone());
            optimize_function(&mut f, level);
            let mut state = context(&before);
            let result = SmirInterpreter::new().execute_block(
                &mut state,
                &mut FlatMemory::new(0x4000),
                f.entry_block().unwrap(),
            );
            assert!(
                matches!(result, BlockResult::Continue(0x1010)),
                "{result:?}"
            );
            assert_eq!(state.insn_count, 2);
            for (i, &expected) in before.r.iter().enumerate() {
                let reg = ArchReg::Hexagon(HexagonReg::R(i as u8));
                assert_eq!(state.read_arch_reg(reg), u64::from(expected));
            }
        }
    }
    for p0 in [0x00, 0xff] {
        let mut before = entry(p0, 0xaa);
        before.r[5] = 0x1018;
        let target = if p0 == 0 { 0x1008 } else { 0x1010 };
        verify(&[0x52a5_4000, 0x5c00_c008], &before, &before, target);
        verify(&[0x5c00_4008, 0x52a5_c000], &before, &before, target);
        verify(&[0x52a5_4000, 0x5800_c008], &before, &before, 0x1010);
        let mut expected = before.clone();
        if p0 != 0 {
            expected.r[31] = 0x1008;
        }
        verify(&[0x5d00_4008, 0x52a5_c000], &before, &expected, target);
    }
}

#[test]
fn ordered_dual_jumps_and_calls_use_packet_pc_and_conditional_link() {
    for p0 in [0x00, 0x01, 0xfe, 0xff] {
        for p1 in [0x00, 0x01, 0xfe, 0xff] {
            let before = entry(p0, p1);
            let a = p0 & 1 != 0;
            let b = p1 & 1 != 0;
            verify(
                &[0x5c00_4008, 0x5800_c00c],
                &before,
                &before,
                if a { 0x1010 } else { 0x1018 },
            );
            verify(
                &[0x5c20_4008, 0x5c00_c10c],
                &before,
                &before,
                if !a {
                    0x1010
                } else if b {
                    0x1018
                } else {
                    0x1008
                },
            );
            // QEMU 11.0.3 updates LR even on an ignored call. The V68
            // architectural rule explicitly preserves LR on this path.
            for (call, enabled) in [(0x5a00_c00c, true), (0x5d20_c10c, !b)] {
                let mut expected = before.clone();
                if !a && enabled {
                    expected.r[31] = 0x1008;
                }
                verify(
                    &[0x5c00_4008, call],
                    &before,
                    &expected,
                    if a {
                        0x1010
                    } else if enabled {
                        0x1018
                    } else {
                        0x1008
                    },
                );
            }
            let mut expected = before.clone();
            expected.r[4] = 2;
            verify(
                &[0x5c00_4008, 0x5c00_410c, 0x7800_c044],
                &before,
                &expected,
                if a {
                    0x1010
                } else if b {
                    0x1018
                } else {
                    0x100c
                },
            );
            if !a {
                expected.r[31] = 0x100c;
            }
            verify(
                &[0x5c00_4008, 0x5a00_400c, 0x7800_c044],
                &before,
                &expected,
                if a { 0x1010 } else { 0x1018 },
            );
        }
    }
}

#[test]
fn compare_jumps_commit_both_predicate_results_and_choose_first_taken() {
    for r1 in [0, 1] {
        for r2 in [0, 1] {
            let mut before = entry(0x80, 0x81);
            before.r[1] = r1;
            before.r[2] = r2;
            let mut expected = before.clone();
            expected.p[0] = if r1 == 0 { 0xff } else { 0 };
            expected.p[1] = if r2 == 0 { 0xff } else { 0 };
            verify(
                &[0x1001_6008, 0x1202_e00c],
                &before,
                &expected,
                if r1 == 0 {
                    0x1010
                } else if r2 == 0 {
                    0x1018
                } else {
                    0x1008
                },
            );
        }
    }
}

#[test]
fn call_links_to_packet_end_and_indirect_target_reads_old_lr() {
    for p0 in [0, 0xff] {
        let before = entry(p0, 0);
        let mut expected = before.clone();
        expected.r[4] = before.r[31];
        expected.r[31] = 0x1008;
        verify(&[0x5a00_4008, 0x707f_c004], &before, &expected, 0x1010);
        verify(&[0x707f_4004, 0x50bf_c000], &before, &expected, 0x8765_4320);
        if p0 == 0 {
            expected.r[31] = before.r[31];
        }
        verify(
            &[0x707f_4004, 0x511f_c000],
            &before,
            &expected,
            if p0 == 0 { 0x1008 } else { 0x8765_4320 },
        );
    }
}

#[test]
fn illegal_pairs_reject_even_when_predication_cancels_both_transfers() {
    for words in [
        &[0x5800_4008, 0x5800_c00c][..],
        &[0x5a00_4008, 0x5800_c00c],
        &[0x5c00_4008, 0x535f_c000],
        &[0x5c00_4008, 0x511f_c000],
        &[0x5c00_4008, 0x5c00_410c, 0x5800_c008],
        &[0x52a5_4000, 0x52a3_c000],
        &[0x52a5_4000, 0x5283_c000],
        &[0x52a5_4000, 0x5a00_c008],
        &[0x52a5_8000, 0x7800_c021],
        &[0x7800_4021, 0x7800_4042, 0x52a5_c000],
        &[0x52a5_4000, 0x5c00_4008, 0x5800_c008],
        &[0x0000_4000, 0x52a5_c000],
    ] {
        let before = entry(0, 0);
        let (mut cpu, mem, _) = machine(words[0], 0, 0x1000, Endianness::Little);
        for (i, w) in words.iter().enumerate() {
            mem.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + (4 * i) as u64))
                .unwrap();
        }
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        assert!(cpu.step_insn().is_err(), "{words:08x?}");
        assert_eq!(cpu.current_pc(), 0x1000);
        assert_eq!(regs(&cpu).r, before.r);
        assert_eq!(cpu.instruction_count(), 0);
        let mut ctx = LiftContext::new(SourceArch::Hexagon);
        assert!(
            HexagonLifter::default_isa()
                .lift_block(0x1000, &Code(words), &mut ctx)
                .is_err()
        );
    }
}

#[test]
fn compound_compare_and_transfer_map_both_four_bit_register_fields() {
    // PRM V68 Table 10-3. Each operand has its own bank bit. Fill R8..15
    // with values distinguishable from either valid bank. Displacement +12
    // is encoded in the low bits of these LLVM 22 compounds.
    let gprs = [0usize, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23];
    let mut before = entry(0x55, 0xaa);
    for (i, r) in before.r.iter_mut().enumerate() {
        *r = 0x1000 + i as u32;
    }
    for (d, &dst) in gprs.iter().enumerate() {
        let d = d as u32;
        let mut out = before.clone();
        out.r[dst] = 51;
        verify(&[0x1600_f306 | (d << 16)], &before, &out, 0x100c); // jump; Rd=#51
        for (s, &src) in gprs.iter().enumerate() {
            let s = s as u32;
            let mut out = before.clone();
            out.r[dst] = before.r[src];
            verify(&[0x1700_c006 | (s << 16) | (d << 8)], &before, &out, 0x100c);
            // p0=cmp.eq(Rs,Rt); if (!p0.new) jump:nt .+12
            let cmp = 0x1440_c006 | (s << 16) | (d << 8);
            for equal in [false, true] {
                let mut input = before.clone();
                if equal {
                    input.r[dst] = input.r[src];
                }
                let mut out = input.clone();
                let taken = src != dst && !equal;
                out.p[0] = if taken { 0 } else { 0xff };
                verify(&[cmp], &input, &out, if taken { 0x100c } else { 0x1004 });
            }
        }
    }
}

#[test]
fn linux_printk_descriptor_compare_uses_r21_and_keeps_r13_independent() {
    // Linux 6.12 prb_reserve. The expected descriptor ID is in R21 and
    // the value read with memw_locked is in R0. Neither branch is taken.
    let mut input = entry(0, 0);
    input.r[0] = 0x3fff_dfff;
    input.r[21] = input.r[0];
    input.r[13] = 0;
    let mut out = input.clone();
    out.p[0] = 0xff;
    verify(&[0x1440_cd06], &input, &out, 0x1004);
    verify(&[0x1470_cd2a], &input, &out, 0x1004);
}
