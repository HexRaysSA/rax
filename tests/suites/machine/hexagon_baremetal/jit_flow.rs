//! Native packet exits and all scalar control-register transfer classes.
use super::*;

#[test]
fn jumps_capture_old_lr_and_ordered_packet_priority_even_with_a_later_slot() {
    for level in [O0, O1, O2] {
        for words in [
            &[0x59ff_fffe][..],
            &[0x5c00_4008, 0x5800_c00c],
            &[0x5c00_4008, 0x5a00_c00c],
            &[0x5c00_4008, 0x5d20_c10c],
            &[0x5c00_4008, 0x5a00_400c, 0x7800_c044],
            &[0x1001_6008, 0x1202_e00c],
            &[0x707f_4004, 0x50bf_c000],
            &[0x707f_4004, 0x511f_c000],
            &[0x5a00_4008, 0x707f_c004],
        ] {
            parity(words, level, true);
        }
    }
}

#[test]
fn conditional_transfer_wraps_pc_and_preserves_a_register_link() {
    use std::sync::Arc;
    use vm_memory::GuestMemoryMmap;
    for level in [O0, O1, O2] {
        let ram =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0xffff_f000), 0x1000)]).unwrap());
        // At the last word of the address space, PC + 12 wraps to 8.
        ram.write_obj(0x5c00_c006u32.to_le(), GuestAddress(0xffff_fffc))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, ram, V69, Endianness::Little);
        for p in [0u8, 1, 0x80, 0xff] {
            let mut initial = HexagonRegisters::default();
            initial.set_pc(0xffff_fffc);
            initial.r[31] = 0xaabb_ccdd;
            initial.p[0] = p;
            cpu.set_state(&CpuState::hexagon(initial)).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(regs(&cpu).pc(), if p & 1 != 0 { 8 } else { 0 });
            assert_eq!(regs(&cpu).r[31], 0xaabb_ccdd);
        }
        native(&cpu, 4);
    }
}

#[test]
fn every_control_half_and_pair_uses_the_same_transfer_contract() {
    for level in [O0, O1, O2] {
        for i in (0u32..=19).chain(30..=31) {
            parity(&[0x6a00_c008 | (i << 16)], level, true);
            parity(&[0x6228_c000 | i], level, true);
            if i & 1 == 0 {
                parity(&[0x6800_c008 | (i << 16)], level, true);
                parity(&[0x6328_c000 | i], level, true);
            }
        }
        parity(&[0x57c0_c002], level, true); // isync
    }
}

#[test]
fn cached_counter_transfers_honor_changed_grants_and_retirement_order() {
    for level in [O0, O1, O2] {
        for index in [14u32, 18, 30] {
            let (mut cpu, _, mut initial) =
                machine(0x6800_c008 | (index << 16), 0, 0x1000, Endianness::Little);
            initial.c[index as usize] = 0x1234_5678;
            initial.c[index as usize + 1] = 0xfeed_beef;
            for allow in [true, false, true] {
                cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                cpu.set_user_packet_count_access(Some(allow)).unwrap();
                cpu.set_user_clock_access(Some(allow && index == 14), Some(allow && index == 30))
                    .unwrap();
                assert!(cpu.step_jit(level).unwrap().is_none());
                let expected = if allow {
                    [0x1234_5678, 0xfeed_beef]
                } else {
                    [0, 0]
                };
                assert_eq!(regs(&cpu).r[8..10], expected);
            }
            native(&cpu, 3);
        }
        let (mut cpu, _, mut initial) = machine(0x6223_c012, 0, 0x1000, Endianness::Little);
        initial.c[18] = u32::MAX;
        initial.c[19] = 5;
        initial.r[3] = u32::MAX;
        initial.set_usr(1 << 10);
        for allow in [true, false, true] {
            cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
            cpu.set_user_packet_count_access(Some(allow)).unwrap();
            assert!(cpu.step_jit(level).unwrap().is_none());
            assert_eq!(regs(&cpu).c[18..20], [if allow { u32::MAX } else { 0 }, 6]);
        }
        native(&cpu, 3);
    }
}

#[test]
fn nested_duplex_loop_exit_and_pipeline_writes_are_dynamic() {
    for level in [O0, O1, O2] {
        let (mut direct, ram, mut before) = machine(0x7f00_8000, 0, 0x1000, Endianness::Little);
        ram.write_obj(0x7f00_8000u32.to_le(), GuestAddress(0x1004))
            .unwrap();
        ram.write_obj(0x3111_3122u32.to_le(), GuestAddress(0x1008))
            .unwrap();
        let mut cpu = HexagonVcpu::new(0, ram, V68, Endianness::Little);
        for a in [0, 1, 2, u32::MAX] {
            for b in [0, 1, 2, u32::MAX] {
                for cfg in 0..4 {
                    for p3 in [0x80, 0xff] {
                        before.c[..4].copy_from_slice(&[0x820, a, 0x444, b]);
                        before.p[3] = p3;
                        before.c[4] = 0; // detect accidental updates to the packed backing word
                        before.set_usr(0x00c0_0021 | (cfg << 8));
                        let state = CpuState::hexagon(before.clone());
                        direct.set_state(&state).unwrap();
                        cpu.set_state(&state).unwrap();
                        assert!(direct.step_insn().unwrap().is_none());
                        assert!(cpu.step_jit(level).unwrap().is_none());
                        same(&regs(&direct), &regs(&cpu));
                    }
                }
            }
        }
        native(&cpu, 128);
    }
}
