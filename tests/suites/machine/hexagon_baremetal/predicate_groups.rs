//! V5x §6.2.3 and V69 §§6.1.3–4. Unsupported dependencies must be
//! rejected before the first access, independent of old predicate bits.
use super::issue_slots::check;
use rax::config::HexagonIsa::{self, *};

const PROFILES: [HexagonIsa; 10] = [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69];

#[test]
fn dot_new_requires_the_exact_predicate_even_with_an_earlier_device_read() {
    for isa in PROFILES {
        for words in [
            &[0xfb05_e30a][..],          // if (p0.new) r10=add(r5,r3)
            &[0xf201_4201, 0xfb05_e30a], // P1 is no substitute for P0
            &[0x9181_4007, 0x4385_c004], // MMIO before if (p0.new) load
            &[0x4285_c400],              // if (p0.new) memw(r5)=r4
            &[0x5c00_c808],              // if (p0.new) jump #16
            &[0x3a44_3a55],              // complementary new guards in a duplex
            &[0x6225_4004, 0xfb05_e30a], // P3:0
            &[0x6324_4004, 0xfb05_e30a], // C5:4
        ] {
            check(isa, words, false);
        }
        check(isa, &[0xfb05_c30a], true); // ordinary P0
        check(isa, &[0xf201_4200, 0x3a44_3a55], true);
        check(isa, &[0xfb05_630a, 0xf201_c200], true); // compare after reader
        check(isa, &[0x8545_4000, 0xfb05_e30a], true); // P0=R5 can forward
    }
}

#[test]
fn late_predicate_results_cannot_forward_or_auto_and() {
    // All write P0. Keep individually valid encodings as positive controls.
    for op in [
        0xd202_e760, // tlbmatch
        0xc2c4_c608,
        0xc2e4_c602, // add/sub with carry
        0xeae6_c402,
        0xeaa4_c602, // vminub / vacsh
        0x8be4_c006,
        0xebe4_c588, // sfinvsqrta / sfrecipa
        0xc1c2_c4c8, // decbin, implicit P0
        0xa0a1_c600,
        0xa0e1_c600, // memw_locked / memd_locked
    ] {
        check(V69, &[op], true);
        check(V69, &[0xfb05_630a, op], false);
        check(V69, &[0xf201_4700, op], false);
        check(V69, &[0xf201_4701, op], true);
    }
    check(V69, &[0x69a0_4103, 0xf201_c703], false); // sp1loop0 writes P3
    check(V69, &[0x69a0_4103, 0xf201_c702], true);
}

#[test]
fn exclusive_predicate_writes_and_endloop_p3_are_order_independent() {
    for op in [
        0x8545_c000, // P0=R5
        0xc7e3_c460,
        0xd2e4_c620, // single/double compare
    ] {
        check(V69, &[op & !0x8000, 0xf201_c700], false);
        check(V69, &[0xf201_4700, op], false);
        check(V69, &[op & !0x8000, 0xf201_c701], true);
        check(V69, &[op & !0x8000, 0xfb05_e30a], true);
    }
    for isa in PROFILES {
        for op in [0x6225_4004, 0x6324_4004] {
            for p in 0..4 {
                check(isa, &[op, 0xf201_c700 | p], false);
            }
        }
        for (marker0, marker1) in [(0x8000, 0x4000), (0x4000, 0x8000), (0x8000, 0x8000)] {
            let first = 0xf201_0203 | marker0;
            let second = 0xf243_0403 | marker1;
            check(isa, &[first, second, 0x7f00_c000], false);
            check(isa, &[first, second - 1, 0x7f00_c000], true);
            check(isa, &[first - 1, second - 1, 0x7f00_c000], true);
        }
    }
}

#[test]
fn hvm_reports_illegal_predicate_packets_at_the_first_word() {
    use super::packet_memory::{machine, regs};
    use rax::config::Endianness;
    use rax::isa::hexagon::HexagonVcpu;
    use rax::vm::vcpu::{CpuState, VCpu};
    use vm_memory::{Bytes, GuestAddress};
    for packet in [[0x9181_4007, 0x4385_c004], [0x8545_4000, 0xf201_c700]] {
        let (_, ram, mut initial) = machine(0x5480_c008, 0xf000_0000, 0x1000, Endianness::Little);
        initial.r[0] = 0x1800;
        initial.r[7] = 0x5a5a_5a5a;
        for (addr, word) in [
            (0x1004, packet[0]),
            (0x1008, packet[1]),
            (0x1808, 0x5480_c218u32),
        ] {
            ram.write_obj(word.to_le(), GuestAddress(addr)).unwrap();
        }
        let mut cpu = HexagonVcpu::new_hvm(0, ram, V68, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        assert!(cpu.step_insn().unwrap().is_none()); // vmsetvec
        assert!(cpu.step_insn().unwrap().is_none());
        let after = regs(&cpu);
        assert_eq!(after.pc(), 0x1808);
        assert_eq!(after.r[7], initial.r[7]);
        assert_eq!(after.p, initial.p);
        assert_eq!(cpu.instruction_count(), 1);
        assert!(cpu.step_insn().unwrap().is_none()); // vmgetregs
        assert_eq!(&regs(&cpu).r[..4], &[0x1004, 0x15, 0, 0]);
    }
}
