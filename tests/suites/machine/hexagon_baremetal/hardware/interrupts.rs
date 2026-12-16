//! V69 PRM pp.311, 317, 320-322, 338, 340 and 343. One hardware thread.
use super::*;

const SWI: u32 = 0x6404_c000;
const CSWI: u32 = 0x6404_c020;
const IASSIGNW: u32 = 0x6404_c040;
const CIAD: u32 = 0x6404_c060;
const SIAD: u32 = 0x6484_c060;
const IASSIGNR: u32 = 0x6664_c002;
const GET: u32 = 0x6600_c003; // R3=getimask(R0)
const SET: u32 = 0x6485_c200; // setimask(P2,R5)
const IMASK: u32 = 10;
const IPEND: u32 = 101;
const IAD: u32 = 102;
fn read(s: u32, r: u32) -> u32 {
    READ | (s << 16) | r
}

#[test]
fn software_requests_and_automatic_disable_are_separate_32_bit_maps() {
    let mut r = HexagonRegisters::default();
    r.r[4] = 0xa5ad_0f20;
    r.r[5] = 0x8421_0420;
    let (after, hw) = traced(
        &[
            SWI,
            SIAD,
            read(20, 6),
            CSWI | (1 << 16),
            read(IPEND, 7),
            read(IAD, 8),
            CIAD | (1 << 16),
            read(IAD, 9),
        ],
        r.clone(),
    );
    let left = r.r[4] & !r.r[5];
    assert_eq!(after.r[6], 0x0f20_0f20);
    assert_eq!(after.r[7], left);
    assert_eq!(after.r[8], r.r[4]);
    assert_eq!(after.r[9], left);
    assert_eq!(hw.read(101), left);
    assert_eq!(hw.read(102), left);
}

#[test]
fn full_mask_and_thread_assignment_cover_interrupt_31() {
    for line in 0..32 {
        for set in [0u32, 1] {
            let mut r = HexagonRegisters::default();
            r.r[4] = (line << 16) | 0xaa00 | set;
            r.r[5] = if set == 1 {
                0x8001_1234 & !(1 << line)
            } else {
                0x429a_513c | (1 << line)
            };
            let (after, hw) = traced(&[SET, read(IMASK, 6), IASSIGNW, IASSIGNR, GET], r.clone());
            assert_eq!(after.r[6], r.r[5]);
            assert_eq!(after.r[2], set);
            assert_eq!(after.r[3], r.r[5] ^ (1 << line));
            assert_eq!(hw.read(10), after.r[3]);
        }
    }
}

#[test]
fn interrupt_operations_use_entry_sources_and_only_arithmetic_companions() {
    let mut initial = HexagonRegisters::default();
    initial.r[4] = 0x8123_1110;
    let (after, hw) = traced(&[SWI & !0x8000, 0x7800_c024], initial);
    assert_eq!(after.r[4], 1);
    assert_eq!(hw.read(101), 0x8123_1110);
    for op in [SWI, CSWI, CIAD, SIAD, GET, SET, IASSIGNW, IASSIGNR] {
        for peer in [0x9181_c006, 0xa181_c600, 0x6e80_c006] {
            let mut cpu = HexagonVcpu::new_hardware(
                0,
                image(&[0x6700_c006, op & !0x8000, peer], Endianness::Little),
                HexagonIsa::V68,
                Endianness::Little,
            );
            assert!(cpu.step_insn().unwrap().is_none());
            assert!(cpu.step_insn().unwrap().is_none(), "{op:x} {peer:x}");
            assert_eq!(cpu.hardware().unwrap().read(6), 0x2_0015);
            assert_eq!(cpu.hardware().unwrap().read(3), 4);
            assert_eq!(cpu.current_pc(), 8);
            assert_eq!(cpu.instruction_count(), 1);
        }
    }
}

#[test]
fn pending_request_survives_masked_checkpoint_and_waits_for_mmio_retirement() {
    // The IMASK write and MMIO read share one packet. Until the input
    // completes the interrupt remains pending and the old mask is visible.
    let words = [
        0x6701_c010, // EVB=R1
        0x6702_c012, // SYSCFG=R2
        0x6704_c00a, // IMASK=R4
        0x6703_c006, // SSR=R3
        SWI,
        0x6700_400a,
        0x9187_c00a, // IMASK=R0, R10=memw(R7)
        0x7800_c02a, // R10=#1 is interrupted
    ];
    let ram = image(&words, Endianness::Little);
    let make = || HexagonVcpu::new_hardware(0, ram.clone(), HexagonIsa::V68, Endianness::Little);
    let mut cpu = make();
    let mut r = HexagonRegisters::default();
    r.r[1] = 0x1000;
    r.r[2] = 16;
    r.r[3] = 0x40000;
    r.r[4] = 0x8000_0000;
    r.r[7] = 0xf000_0000;
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    for _ in 0..5 {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert!(matches!(
        cpu.step_insn(),
        Ok(Some(VcpuExit::MmioRead {
            addr: 0xf000_0000,
            size: 4
        }))
    ));
    let state = cpu.get_state().unwrap();
    let saved = cpu.capture_backend_context().unwrap().unwrap();
    let mut next = make();
    next.restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
        .unwrap();
    assert!(matches!(
        next.step_insn(),
        Ok(Some(VcpuExit::MmioRead { .. }))
    ));
    assert_eq!(next.hardware().unwrap().read(101), 0x8000_0000);
    assert_eq!(next.hardware().unwrap().read(10), 0x8000_0000);
    next.complete_io_in(&0x7654_3210u32.to_le_bytes());
    assert!(next.step_insn().unwrap().is_none());
    assert_eq!(next.current_pc(), 28);
    assert_eq!(next.hardware().unwrap().read(10), 0);
    assert!(next.step_insn().unwrap().is_none());
    assert_eq!(next.current_pc(), 0x10bc);
    assert_eq!(next.instruction_count(), 6);
    assert_eq!(regs(&next).r[10], 0x7654_3210);
    let hw = next.hardware().unwrap();
    assert_eq!(hw.read(3), 28);
    assert_eq!(hw.read(6), 0x600df);
    assert_eq!(hw.read(101), 0);
    assert_eq!(hw.read(102), 0x8000_0000);
}

#[test]
fn masked_and_disabled_lines_remain_pending_including_during_exception_entry() {
    for (gie, ssr, mask, disabled) in [
        (0, 0x40000, 0, 0),
        (16, 0, 0, 0),
        (16, 0x60000, 0, 0),
        (16, 0x40000, 32, 0),
        (16, 0x40000, 0, 32),
    ] {
        let mut r = HexagonRegisters::default();
        r.r[1] = gie;
        r.r[2] = ssr;
        r.r[3] = mask;
        r.r[4] = 32;
        r.r[5] = disabled;
        let (after, hw) = traced(
            &[
                0x6701_c012,
                0x6702_c006,
                0x6703_c00a,
                SIAD | (1 << 16),
                SWI,
                read(IPEND, 6),
            ],
            r,
        );
        assert_eq!(after.r[6], 32);
        assert_eq!(hw.read(101), 32);
        assert_eq!(hw.read(102), disabled);
    }
}

#[test]
fn selector_sources_are_old_and_undefined_thread_indices_cannot_change_imask() {
    let mut r = HexagonRegisters::default();
    r.r[0] = 1;
    r.r[4] = 27 << 16;
    r.r[5] = u32::MAX;
    r.r[6] = 0x0800_0042;
    r.p[2] = 0xff;
    let (after, hw) = traced(&[0x6706_c00a, SET, GET, (IASSIGNR & !31) | 4], r);
    assert_eq!(hw.read(10), 0x0800_0042);
    assert_eq!(after.r[3], 0);
    assert_eq!(after.r[4], 1);
}

#[test]
fn software_controls_require_monitor_privilege_across_profiles() {
    use HexagonIsa::*;
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for word in [SWI, CSWI, CIAD, SIAD, GET, SET, IASSIGNW, IASSIGNR] {
                let ram = image(&[word], endian);
                let mut user = HexagonVcpu::new(0, ram.clone(), isa, endian);
                assert!(
                    matches!(user.step_insn(), Ok(Some(VcpuExit::Exception(0x1b)))),
                    "{isa:?} {word:x}"
                );
                assert_eq!(user.instruction_count(), 0);
                assert_eq!(user.current_pc(), 0);
                let mut monitor = HexagonVcpu::new_hardware(0, ram, isa, endian);
                assert!(matches!(monitor.step_insn(), Ok(None)), "{isa:?} {word:x}");
                assert_eq!(monitor.instruction_count(), 1);
                assert_eq!(monitor.current_pc(), 4);
            }
        }
    }
}
