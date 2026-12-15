//! V69 PRM §§3.3.5, 6.1.5, Table 8-15, HVX §§4.2, 6.7.
//! The binary negative cases deliberately bypass llvm-mc's packet checker.
use super::issue_slots::check;
use super::packet_memory::{context, function_for_isa, machine, regs};
use rax::config::{Endianness, HexagonIsa::*};
use rax::isa::hexagon::HexagonVcpu;
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel::*;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

fn verify(words: &[u32], predicates: [u8; 4], writes: Option<&[(usize, usize)]>) {
    let (_, ram, mut before) = machine(words[0], 0xf000_0000, 0x1000, Endianness::Little);
    for (i, w) in words.iter().enumerate() {
        ram.write_slice(&w.to_le_bytes(), GuestAddress(0x1000 + 4 * i as u64))
            .unwrap();
    }
    let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
    before.r[4] = 0xf000_0000;
    before.p = predicates;
    before.v = std::array::from_fn(|r| std::array::from_fn(|i| (r as u32) << 16 | i as u32));
    let case = format!("{words:08x?} {predicates:02x?}");
    let mut expected = before.clone();
    for &(d, s) in writes.unwrap_or_default() {
        expected.v[d] = before.v[s];
    }
    let retired = u64::from(writes.is_some());
    let pc = 0x1000 + retired * 4 * words.len() as u64;
    cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
    let exit = cpu.step_insn().unwrap();
    assert!(
        matches!(
            (writes, &exit),
            (Some(_), None) | (None, Some(VcpuExit::Exception(0x1d)))
        ),
        "{case} {exit:?}"
    );
    let after = regs(&cpu);
    assert_eq!(
        (cpu.current_pc(), cpu.instruction_count()),
        (pc, retired),
        "{case}"
    );
    assert_eq!(after.v, expected.v, "{case}");
    assert_eq!(after.q, expected.q, "{case}");
    assert_eq!(after.r, expected.r, "{case}");
    assert_eq!(after.p, expected.p, "{case}");
    let ArchRegState::Hexagon(reference) = context(&expected).arch_regs else {
        unreachable!()
    };
    for level in [O0, O1, O2] {
        let f = function_for_isa(words, level, V69);
        let mut state = context(&before);
        let result = SmirInterpreter::new().execute_block(
            &mut state,
            &mut FlatMemory::new(0x4000),
            f.entry_block().unwrap(),
        );
        assert!(
            matches!(
                (writes, &result),
                (Some(_), BlockResult::Exit(ExitReason::Halt))
                    | (
                        None,
                        BlockResult::Exit(ExitReason::Interrupt { vector: 0x1d })
                    )
            ),
            "{case} {level:?} {result:?}"
        );
        assert_eq!(
            (state.pc, state.insn_count),
            (pc, retired),
            "{case} {level:?}"
        );
        let ArchRegState::Hexagon(actual) = state.arch_regs else {
            unreachable!()
        };
        assert_eq!(actual.v, reference.v, "{case} {level:?}");
        assert_eq!(actual.q, reference.q, "{case} {level:?}");
        assert_eq!(actual.r, reference.r, "{case} {level:?}");
        assert_eq!(actual.p, reference.p, "{case} {level:?}");
    }
}

#[test]
fn same_vector_in_two_slots_or_two_outputs_faults_before_memory() {
    for words in [
        &[0x1e03_61e5, 0x1e03_e1e5][..], // V5=V1 twice
        &[0x1e03_61e5, 0x1e03_e2e5],
        &[0x1e03_61e5, 0x1e03_62e5, 0x9184_c003], // plus MMIO read
        &[0x1e03_61e5, 0x2804_c005],              // normal load
        &[0x1e03_61e5, 0x2804_c025],              // .cur load
        &[0x1e03_61e5, 0x1f46_c7e4],              // V5:4
        &[0x1e03_61e4, 0x1f46_c7e5],              // V4:5
        &[0x19e0_e020],                           // vshuff(V0,V0,R0)
        &[0x19e0_e040],                           // vdeal(V0,V0,R0)
    ] {
        verify(words, [0; 4], None);
    }
    // A temporary feeds packet consumers without claiming a VRF write.
    verify(&[0x1e01_43c5, 0x1e03_e1e5], [0; 4], Some(&[(5, 1)]));
}

#[test]
fn only_executed_vector_writes_claim_destinations() {
    for p0 in [0x80u8, 0x55] {
        for p1 in [0xaa, 0x81] {
            let p = [p0, p1, 0, 0];
            let a = p0 & 1 != 0;
            let b = p1 & 1 != 0;
            let writes: Option<&[(usize, usize)]> = match (a, b) {
                (true, true) => None,
                (true, false) => Some(&[(31, 1)]),
                (false, true) => Some(&[(31, 2)]),
                (false, false) => Some(&[]),
            };
            verify(&[0x1a00_411f, 0x1a00_c23f], p, writes);
            verify(&[0x1a00_423f, 0x1a00_c11f], p, writes);
            verify(
                &[0x1a00_411f, 0x1a20_c21f],
                p,
                Some(&[(31, if a { 1 } else { 2 })]),
            );
            let pair: Option<&[(usize, usize)]> = match (a, b) {
                (true, true) => None,
                (true, false) => Some(&[(5, 1)]),
                (false, true) => Some(&[(4, 6), (5, 7)]),
                (false, false) => Some(&[]),
            };
            verify(&[0x1a00_4105, 0x1a66_c724], p, pair);
            verify(&[0x1a66_4724, 0x1a00_c105], p, pair);
        }
    }
}

#[test]
fn repeated_vector_predicate_destinations_have_no_scalar_auto_and() {
    for isa in [V60, V62, V65, V66, V67, V68, V69] {
        check(isa, &[0x1f81_4000, 0x1f83_c200], false);
        check(isa, &[0x1f81_4000, 0x1f83_c201], true);
    }
    // Both Qx (carry in/out, V62+) and Qe (carry out, V66+) are destinations.
    for (carry, profiles) in [
        (0x1ca2_6103, &[V62, V65, V66, V67, V68, V69][..]),
        (0x1da2_6103, &[V66, V67, V68, V69]),
    ] {
        for &isa in profiles {
            check(isa, &[carry, 0x1f81_c000], false);
            check(isa, &[carry, 0x1f81_c001], true);
        }
    }
}

#[test]
fn temporary_load_cannot_supply_an_accumulator_in_either_half() {
    for isa in [V60, V62, V65, V66, V67, V68, V69] {
        check(isa, &[0x1c26_6185, 0x2801_c045], false);
        // p.81 defines both conditional addition and subtraction as accumulation.
        for accumulate in [0x1e01_6105, 0x1e01_61c5] {
            check(isa, &[accumulate, 0x2801_c045], false);
            check(isa, &[accumulate, 0x2801_c046], true);
        }
        for dst in [4, 5, 6] {
            check(isa, &[0x1c01_6084, 0x2801_c040 | dst], dst == 6);
        }
    }
    // A reversed pair consumes exactly the same accumulator set.
    for dst in [4, 5, 6] {
        check(V69, &[0x1c01_6085, 0x2801_c040 | dst], dst == 6);
    }
    // V6MPY explicitly excludes all temporary accumulator sources,
    // including assignment to either V0 or V1 of the pair.
    for temp in [0x1e01_c3c0, 0x1e01_c3c1, 0x1ea2_c3e0] {
        for op in [0x1f20_e080, 0x1f20_e000] {
            check(V69, &[op & !0x8000, temp], false);
            check(V69, &[temp & !0x8000, op], false);
        }
    }
    check(V69, &[0x1f20_6080, 0x1e01_c3c2], true);
    check(V69, &[0x1c26_6185, 0x1e01_c3c5], true);
}

#[test]
fn cancelled_load_keeps_the_earlier_enabled_copy() {
    // { if (p0) v5=v1; if (!p0) v5[.cur]=vmem(r4+#0) }
    // R4 points at a device. A cancelled load cannot touch it or erase V1.
    for load in [0x2884_c065, 0x2884_c0a5] {
        verify(&[0x1a00_4105, load], [0x81, 0, 0, 0], Some(&[(5, 1)]));
    }
}
