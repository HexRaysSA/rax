//! V66–V69 SETPRIO targets STID.PRIO using the packet-entry selector.
use super::*;

const SET: u32 = 0x6484_c220; // setprio(P2,R4)
const INIT: u32 = 0x6703_c002; // STID=R3

#[test]
fn priority_write_preserves_id_and_uses_both_old_operands() {
    for isa in [
        HexagonIsa::V66,
        HexagonIsa::V67,
        HexagonIsa::V68,
        HexagonIsa::V69,
    ] {
        for p in 0..4 {
            let mut r = HexagonRegisters::default();
            r.r[3] = 0xff34_ffa5;
            r.r[4] = 0xabcd_12ef;
            r.p = [0xff; 4];
            r.p[p] = 0;
            let set = (SET & !0x300) | ((p as u32) << 8);
            let (after, hw) = traced_revision(
                &[INIT, set & !0x8000, 0x7800_c024, READ | 2 << 16 | 5],
                r.clone(),
                isa,
            );
            assert_eq!(hw.read(2), 0x00ef_00a5);
            assert_eq!(after.r[4], 1);
            assert_eq!(after.r[5], 0x00ef_00a5);
            // High dash fields and low dash fields are ignored. The new
            // predicate is true, but the selector at entry names thread 0.
            let (after, hw) = traced_revision(
                &[INIT, set & !0x8000 | 0x3c1f, 0xf201_c200 | p as u32],
                r.clone(),
                isa,
            );
            assert_eq!(after.p[p], 0xff);
            assert_eq!(hw.read(2), 0x00ef_00a5);
            // No such thread on this board. RAX preserves STID.
            for selector in [1, 2, 4, 0x80, 0xff] {
                r.p[p] = selector;
                let (_, hw) = traced_revision(&[INIT, set], r.clone(), isa);
                assert_eq!(hw.read(2), 0x0034_00a5);
            }
        }
    }
}

#[test]
fn priority_rejects_early_cores_and_non_monitor_access_before_peer_issues() {
    use HexagonIsa::*;
    for (isa, cause) in [
        (V4, 0x15),
        (V5, 0x15),
        (V55, 0x15),
        (V60, 0x15),
        (V62, 0x15),
        (V65, 0x15),
        (V66, 0x1b),
        (V69, 0x1b),
    ] {
        for ssr in [1 << 16, (1 << 16) | (1 << 19)] {
            let ram = image(
                &[0x6701_c006, SET & !0x8000, 0x9182_c004],
                Endianness::Little,
            );
            let mut cpu = HexagonVcpu::new_hardware(0, ram, isa, Endianness::Little);
            let mut r = HexagonRegisters::default();
            r.r[1] = ssr;
            r.r[2] = 0xf000_0000;
            r.r[4] = 252;
            cpu.set_state(&CpuState::hexagon(r)).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert!(cpu.step_insn().unwrap().is_none());
            assert_eq!(cpu.hardware().unwrap().read(6) & 255, cause, "{isa:?}");
            assert_eq!(cpu.hardware().unwrap().read(2), 0);
            assert_eq!(cpu.hardware().unwrap().read(3), 4);
            assert_eq!(cpu.instruction_count(), 1);
        }
    }
}

#[test]
fn priority_waits_for_mmio_read_or_write_and_survives_checkpoint() {
    for input in [true, false] {
        let io = if input { 0x9182_c004 } else { 0xa182_c400 };
        let ram = image(&[INIT, SET & !0x8000, io], Endianness::Little);
        let make =
            || HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V68, Endianness::Little);
        let mut cpu = make();
        let mut r = HexagonRegisters::default();
        r.r[2] = 0xf000_0000;
        r.r[3] = 0x0034_0012;
        r.r[4] = 0x7654_3289;
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        assert!(cpu.step_insn().unwrap().is_none());
        let exit = cpu.step_insn().unwrap().unwrap();
        assert!(matches!(
            (exit, input),
            (VcpuExit::MmioRead { .. }, true) | (VcpuExit::MmioWrite { .. }, false)
        ));
        assert_eq!(cpu.hardware().unwrap().read(2), 0x0034_0012);
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        let mut restored = make();
        restored
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        if input {
            assert!(matches!(
                restored.step_insn(),
                Ok(Some(VcpuExit::MmioRead { .. }))
            ));
            restored.complete_io_in(&0x5555_5555u32.to_le_bytes());
        }
        assert!(restored.step_insn().unwrap().is_none());
        assert_eq!(restored.hardware().unwrap().read(2), 0x0089_0012);
        assert_eq!(restored.current_pc(), 12);
        assert_eq!(
            regs(&restored).r[4],
            if input { 0x5555_5555 } else { 0x7654_3289 }
        );
    }
}
