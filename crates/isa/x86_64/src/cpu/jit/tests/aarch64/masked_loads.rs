//! Vector loads that an opmask restricts to some of their elements.

use rax_smir::lower::aarch64::host_has_afp;

use super::shared_lookups::{BOUNDARIES, CODE, DATA, SLOT, machines, start};

/// VMOVDQU8 ZMM16, \[RSI\] gives the compared and the preserved elements a value.
const PREFIX: [u8; 6] = [0x62, 0xE1, 0x7F, 0x48, 0x6F, 0x06];

/// Loads from RBX under K2 and the size of their operand.
const LOADS: [(&str, [u8; 6], i64); 5] = [
    (
        "vpcmpeqb k1{k2}, ymm16, [rbx]",
        [0x62, 0xF1, 0x7D, 0x22, 0x74, 0x0B],
        32,
    ),
    (
        "vmovdqu8 zmm1{k2}{z}, [rbx]",
        [0x62, 0xF1, 0x7F, 0xCA, 0x6F, 0x0B],
        64,
    ),
    (
        "vaddps xmm3{k2}, xmm4, [rbx]",
        [0x62, 0xF1, 0x5C, 0x0A, 0x58, 0x1B],
        16,
    ),
    (
        "vpexpandd ymm1{k2}{z}, [rbx]",
        [0x62, 0xF2, 0x7D, 0xAA, 0x89, 0x0B],
        32,
    ),
    (
        "vmovdqu8 xmm1{k2}, [rbx]",
        [0x62, 0xF1, 0x7F, 0x0A, 0x6F, 0x0B],
        16,
    ),
];

/// The first access to a page fills the fast TLB. The instruction still runs in
/// native code, because the whole operand is accessible. Hosts without FEAT_AFP
/// add special numbers in the helper.
#[test]
fn masked_loads_need_no_helper_for_an_accessible_operand() {
    let mut pair = machines();
    pair.native.cpu.jit_host.verify = false;
    pair.native.cpu.jit_start_counting();
    for ((name, load, _), pc) in LOADS.into_iter().zip((CODE..).step_by(SLOT as usize)) {
        pair.load(pc, &[PREFIX, load].concat());
        let earlier_calls = pair.native.cpu.jit_helper_calls();
        for (mask, state) in [u64::MAX, 0x5A, 0].into_iter().zip(0..) {
            for base in [DATA + 0x8100, DATA + 0x9FF8] {
                pair.both(|machine| {
                    start(machine, pc, base, state);
                    machine.cpu.regs.k[2] = mask;
                });
                let stop = pair.assert_agrees(8, &format!("{name}, {mask:#x}, {base:#x}"));
                assert_eq!(stop.reason, "end", "{name}, {mask:#x}, {base:#x}");
            }
        }
        if host_has_afp() || !name.starts_with("vaddps") {
            assert_eq!(pair.native.cpu.jit_helper_calls(), earlier_calls, "{name}");
        }
    }
}

/// Elements that the mask excludes do not fault, and the others do.
#[test]
fn masked_loads_fault_only_for_selected_elements() {
    let mut pair = machines();
    pair.native.cpu.jit_start_counting();
    let (mut ends, mut faults) = (0, 0);
    for ((name, load, size), pc) in LOADS.into_iter().zip((CODE..).step_by(SLOT as usize)) {
        pair.load(pc, &[PREFIX, load].concat());
        for (place, boundary) in BOUNDARIES {
            for (split, state) in (0..=size).step_by(4).zip(0..) {
                for mask in [0, 1, 3, 0xF0, 0xFF, 0xFFFF, !0xFFFF, u64::MAX] {
                    pair.both(|machine| {
                        start(machine, pc, boundary - split as u64, state);
                        machine.cpu.regs.k[2] = mask;
                    });
                    let label = format!("{name}, {place}, {split} bytes in front, {mask:#x}");
                    match pair.assert_agrees(8, &label).reason.as_str() {
                        "end" => ends += 1,
                        _ => faults += 1,
                    }
                }
            }
        }
    }
    let helped = pair.native.cpu.jit_helper_calls();
    assert!(
        ends > 1000 && faults > 200 && helped > 100,
        "{ends} ends, {faults} faults, {helped} helper calls"
    );
}
