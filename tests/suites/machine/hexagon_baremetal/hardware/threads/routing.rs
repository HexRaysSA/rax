//! V69 PRM pp.317, 320–322, 338–339. An assignment bit is the
//! corresponding interrupt's IMASK bit, including for a stopped thread.
use super::*;
use rax::isa::hexagon::HexagonCore;

const ISA: HexagonIsa = HexagonIsa::V68;
const SET_MASK: u32 = 0x6483_c200; // setimask(p2,r3)
const SET_PRIO: u32 = 0x6484_c220; // setprio(p2,r4)
const ASSIGN: u32 = 0x6401_c040; // iassignw(r1)
const READ: u32 = 0x6661_c001; // r1=iassignr(r1)
const GET: u32 = 0x6602_c002; // r2=getimask(r2)

#[test]
fn all_implemented_masks_include_stopped_peers_and_high_interrupts() {
    for level in engines() {
        for (isa, count) in [(HexagonIsa::V66, 4), (ISA, 2), (ISA, 3), (ISA, 6)] {
            for (line, bits) in [(0, 0x12u32), (15, 0x0d), (16, 0x3f), (31, 0xe7)] {
                let ram = image(&[SET_MASK, SET_PRIO, ASSIGN, READ, GET], Endianness::Little);
                let core = HexagonCore::new(isa, count).unwrap();
                let mut a = core.vcpu(0, ram, Endianness::Little).unwrap();
                let selected = count - 1;
                let mut r = HexagonRegisters::default();
                r.r[1] = (line << 16) | bits;
                r.r[2] = selected.into();
                r.r[3] = 0xbfee_1234;
                r.r[4] = 0x91ab_70ef;
                r.p[2] = selected;
                a.set_state(&CpuState::hexagon(r)).unwrap();
                for _ in 0..5 {
                    assert!(step(&mut a, level).is_none());
                }
                let after = regs(&a);
                assert_eq!(after.r[1], bits & ((1 << count) - 1), "{level:?} {line}");
                for id in 0..count {
                    let old = if id == selected { 0xbfee_1234 } else { 0 };
                    let mask = (old & !(1 << line)) | (((bits >> id) & 1) << line);
                    let hw = core.hardware(id.into()).unwrap();
                    assert_eq!(hw.read(10), mask, "{level:?} {id} {line}");
                    assert_eq!(hw.read(2), if id == selected { 0xef_0000 } else { 0 });
                    if id == selected {
                        assert_eq!(after.r[2], mask);
                    }
                }
            }
        }
    }
}

#[test]
fn suspended_peer_priority_write_changes_only_its_byte_at_retirement() {
    // Primary starts the worker and changes both threads' state while
    // the worker's { setprio(P2,R4); R4=memw(R2) } awaits device input.
    let ram = image(
        &[EVB, 0x646a_c020, 0x6705_c002, SET_MASK, SET_PRIO],
        Endianness::Little,
    );
    for (pc, word) in [(0x100, SET_PRIO & !0x8000), (0x104, 0x9182_c004)] {
        ram.write_slice(&word.to_le_bytes(), GuestAddress(pc))
            .unwrap();
    }
    let core = HexagonCore::new(ISA, 2).unwrap();
    let mut a = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
    let mut b = core.vcpu(1, ram, Endianness::Little).unwrap();
    let mut primary = HexagonRegisters::default();
    primary.r[1] = 0x100;
    primary.r[3] = 0xf000_56a7;
    primary.r[4] = 0x98;
    primary.r[5] = 0x0044_005a;
    primary.r[10] = 2;
    primary.p[2] = 1;
    a.set_state(&CpuState::hexagon(primary)).unwrap();
    let mut worker = HexagonRegisters::default();
    worker.r[2] = 0xf000_0000;
    worker.r[4] = 0x32;
    b.set_state(&CpuState::hexagon(worker)).unwrap();
    for _ in 0..2 {
        assert!(a.step_insn().unwrap().is_none());
    }
    assert!(matches!(
        b.step_insn().unwrap(),
        Some(VcpuExit::MmioRead { size: 4, .. })
    ));
    assert_eq!(a.hardware_snapshot().unwrap().unwrap().read(2), 0);
    for _ in 0..3 {
        assert!(a.step_insn().unwrap().is_none());
    }
    let saved = b.capture_backend_context().unwrap();
    let entry = b.get_state().unwrap();
    b.restore_checkpoint_context(&entry, &EmulatorState::default(), saved.as_ref())
        .unwrap();
    assert_eq!(a.hardware_snapshot().unwrap().unwrap().read(2), 0x0044_005a);
    b.complete_io_in(&0x7654_3210u32.to_le_bytes());
    assert!(b.step_insn().unwrap().is_none());
    assert_eq!(regs(&b).r[4], 0x7654_3210);
    assert_eq!(b.hardware().unwrap().read(2), 0x0098_0000);
    assert_eq!(b.hardware().unwrap().read(10), 0xf000_56a7);
    assert_eq!(a.hardware_snapshot().unwrap().unwrap().read(2), 0x0032_005a);
    assert_eq!(a.hardware_snapshot().unwrap().unwrap().read(10), 0);
}
