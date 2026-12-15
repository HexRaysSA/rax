//! HVX execution constraints apply to complete encoded packets, before
//! predicates, register changes, memory faults or device accesses.
use super::issue_slots::check;
use rax::config::HexagonIsa::{self, *};

const HVX: [HexagonIsa; 7] = [V60, V62, V65, V66, V67, V68, V69];

#[test]
fn compute_units_must_be_disjoint_in_any_encoded_order() {
    for isa in HVX {
        for words in [
            &[0x1983_4100, 0x1985_c908][..],          // two vasl
            &[0x1963_4120, 0x1965_c928],              // two vror
            &[0x1c22_4180, 0x1c2a_c988],              // two full vmpyi
            &[0x1b14_6360, 0x1b54_eb68],              // two double vshuff
            &[0x1b14_6360, 0x1985_c908],              // shift already used by vshuff
            &[0x1f42_43e0, 0x1b54_6b68, 0x2801_c000], // no free unit for load
            &[0x1965_4928, 0x2801_c0e0],              // unaligned load needs permute
            &[0x1965_4928, 0x2821_c0e8],              // unaligned store needs permute
            &[0xf304_4506, 0x9202_c021],              // vextract is solo
        ] {
            check(isa, words, false);
        }
        for words in [
            &[0x1965_4100, 0x1967_c908][..], // two single multiplies
            &[0x1f42_43e0, 0x1f4a_cbe8],     // two double ALUs
            &[0x1f42_43e0, 0x1b54_eb68],     // force first pair onto both multiplies
            &[0x1c22_4180, 0x1985_4908, 0x1967_d130],
            // Two flexible ALUs before or after a fixed permute and shift.
            &[0x1fa2_41c0, 0x1faa_49c8, 0x1967_5130, 0x198b_d918],
            &[0x1967_5130, 0x198b_5918, 0x1fa2_41c0, 0x1faa_c9c8],
            &[0x9202_c021],
        ] {
            check(isa, words, true);
        }
    }
}

#[test]
fn saturating_pack_and_halfword_multiply_gain_capacity_on_distinct_revisions() {
    for isa in HVX {
        // { v8.h=vasl(v9.h,r5); v0.ub=vsat(v1.h,v2.h) }
        check(isa, &[0x1985_4908, 0x1f62_c140], isa != V60);
        // { v0.h=vmpy(v1.h,r5.h):<<1:sat; v8.h=vmpy(v9.h,r7.h):<<1:sat }
        check(isa, &[0x1945_4120, 0x1947_c928], isa == V69);
    }
}

#[test]
fn vmem_and_scalar_pairing_is_ordered_and_independent_of_predicates() {
    for isa in HVX {
        // Predicated VMEM loads start at V62. Complementary guards
        // still claim the same physical load unit.
        if isa != V60 {
            check(isa, &[0x2881_4040, 0x2881_c061], false);
        }
        for words in [
            &[0x2801_4000, 0x2801_c001][..], // two loads
            &[0x4081_4700, 0x2801_c000],     // scalar store, then vector load
            &[0x9181_4007, 0x2801_c0e0],     // unaligned load with scalar load
            &[0x9181_4007, 0x2821_c0e8],     // unaligned store with scalar load
            &[0xf304_4506, 0xf30a_4b07, 0xf30c_4d08, 0x2801_c0e0],
            &[0xf304_4506, 0xf30a_4b07, 0xf30c_4d08, 0x2821_c0e8],
        ] {
            check(isa, words, false);
        }
        for words in [
            &[0x9183_4002, 0x2801_c000][..], // scalar then vector load
            &[0x2801_4000, 0xa183_c200],     // vector load then scalar store
            &[0x2801_4000, 0x2822_c008],     // aligned VMEM load + store
            &[0x2801_4000, 0x2822_c022],     // .new VMEM store
            &[0xf304_4506, 0xf30a_4b07, 0x2801_c0e0],
            &[0xf304_4506, 0xf30a_4b07, 0x2821_c0e8],
        ] {
            check(isa, words, true);
        }
        check(isa, &[0x2801_4000, 0x9183_c002], matches!(isa, V68 | V69));
    }
}

#[test]
fn gather_must_supply_its_paired_new_store() {
    for isa in [V65, V66, V67, V68, V69] {
        // Os=4 names the earlier v0=v1, not the intervening gather.
        check(isa, &[0x1e03_61e0, 0x2f04_4001, 0x2826_c024], false);
    }
}

#[test]
fn hvm_reports_invalid_memory_pairs_before_any_access_or_register_effect() {
    use super::packet_memory::{machine, regs};
    use rax::config::Endianness;
    use rax::isa::hexagon::HexagonVcpu;
    use rax::vm::vcpu::{CpuState, VCpu};
    use vm_memory::{Bytes, GuestAddress};

    for isa in HVX {
        let (_, ram, mut initial) = machine(0x5480_c008, 0xf000_0000, 0x1000, Endianness::Little);
        initial.r[0] = 0x1800;
        initial.r[4] = 0x1234_5678;
        for (addr, word) in [
            (0x1004, 0x7800_4024u32), // r4=#1
            (0x1008, 0x2801_4000),    // v0=vmem(r1)
            (0x100c, 0x2801_c001),    // v1=vmem(r1)
            (0x1808, 0x5480_c218),    // vmgetregs
        ] {
            ram.write_slice(&word.to_le_bytes(), GuestAddress(addr))
                .unwrap();
        }
        let mut cpu = HexagonVcpu::new_hvm(0, ram, isa, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
        for next in [0x1004, 0x1808, 0x180c] {
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.current_pc(), next);
            assert_eq!(regs(&cpu).r[4], initial.r[4]);
            assert_eq!(regs(&cpu).v, initial.v);
        }
        assert_eq!(&regs(&cpu).r[..2], &[0x1004, 0x15]);
        assert_eq!(cpu.instruction_count(), 2);
    }
}

#[test]
fn three_source_narrowing_requires_unary_alu_and_excludes_permute_in_either_order() {
    // V69 HVX p.259. LLVM 22 accepts even the forbidden pairs.
    for shift in [0x1d03_c002u32, 0x1d03_c022, 0x1d03_c042, 0x1d03_c062] {
        for (other, legal) in [
            (0x1e03_e8e7, true),  // v7=v8
            (0x1e00_c887, true),  // v7=vnot(v8)
            (0x1e00_c847, true),  // v7.w=vabs(v8.w)
            (0x1a00_c807, true),  // if (p0) v7=v8
            (0x1e02_c866, true),  // v7:6.h=vsxt(v8.b)
            (0x1c49_c807, false), // v7.w=vadd(v8.w,v9.w)
            (0x1fa8_c8c7, false), // v7.b=vadd(v8.b,v8.b)
            (0x1f89_c808, false), // q0=vcmp.eq(v8.w,v9.w)
            (0x1e00_c8e7, false), // v7.b=vdeal(v8.b)
            (0x1f49_cae6, false), // v7:6=vcombine(v10,v9)
            (0x1c68_cac6, false), // v7:6.w=vadd(v11:10.w,v9:8.w)
        ] {
            check(V69, &[shift & !0x8000, other], legal);
            check(V69, &[other & !0x8000, shift], legal);
        }
        check(V69, &[0x1944_4827, shift], true); // independent multiply
    }
}

#[test]
fn bad_narrowing_companion_cancels_the_whole_packet_including_a_store() {
    use super::packet_memory::{machine, regs};
    use rax::config::Endianness;
    use rax::isa::hexagon::HexagonVcpu;
    use rax::vm::vcpu::{CpuState, VCpu};
    use vm_memory::{Bytes, GuestAddress};

    // v2.ub=vasr(v1:0.uh,v3.ub):rnd:sat; v7.w=vadd(v8.w,v9.w); vmem(r1)=v8
    let (_, ram, mut initial) = machine(0x1d03_4062, 0, 0x1000, Endianness::Little);
    ram.write_obj(0x1c49_4807u32.to_le(), GuestAddress(0x1004))
        .unwrap();
    ram.write_obj(0x2821_c008u32.to_le(), GuestAddress(0x1008))
        .unwrap();
    initial.r[1] = 0x2000;
    initial.v[8].fill(u32::MAX);
    ram.write_slice(&[0x5a; 128], GuestAddress(0x2000)).unwrap();
    let mut cpu = HexagonVcpu::new(0, ram.clone(), V69, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
    assert!(
        cpu.step_insn()
            .unwrap_err()
            .to_string()
            .contains("invalid Hexagon packet")
    );
    assert_eq!(cpu.instruction_count(), 0);
    assert_eq!(regs(&cpu).v, initial.v);
    assert_eq!(cpu.current_pc(), 0x1000);
    let mut actual = [0; 128];
    ram.read_slice(&mut actual, GuestAddress(0x2000)).unwrap();
    assert_eq!(actual, [0x5a; 128]);
}
