//! EVEX `VEXTRACTF` and `VEXTRACTI` with an opmask and a destination in memory.
//! Elements without a mask bit keep their value (Intel SDM Vol. 2C,
//! VEXTRACTI128, "when destination is memory"), and the complete operand must be
//! writable, because exception class E6NF suppresses no fault.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::super::profile::InsnClass;
use super::census::machine::{Machine, Mode};
use super::source_changes::{PAGE_TABLE, map_small_pages};
use super::*;
use vm_memory::{Bytes, GuestAddress};

const HLT: u8 = 0xF4;
const CLC: u8 = 0xF8;
const PAGE: u64 = 0x1000;
/// A writable page in front of one that is not.
const OPERANDS: u64 = 0x18_0000;
const CR0_WP: u64 = 1 << 16;

/// An extraction to `[rbx]` with opmask K1, and the bytes of its operand and of
/// an element.
struct Extraction {
    name: &'static str,
    code: [u8; 7],
    operand: u64,
    element: u64,
}

const EXTRACTIONS: [Extraction; 4] = [
    Extraction {
        name: "vextracti32x4 [rbx]{k1}, zmm2, 3",
        code: [0x62, 0xF3, 0x7D, 0x49, 0x39, 0x13, 3],
        operand: 16,
        element: 4,
    },
    Extraction {
        name: "vextractf64x2 [rbx]{k1}, ymm2, 1",
        code: [0x62, 0xF3, 0xFD, 0x29, 0x19, 0x13, 1],
        operand: 16,
        element: 8,
    },
    Extraction {
        name: "vextractf32x8 [rbx]{k1}, zmm2, 1",
        code: [0x62, 0xF3, 0x7D, 0x49, 0x1B, 0x13, 1],
        operand: 32,
        element: 4,
    },
    Extraction {
        name: "vextracti64x4 [rbx]{k1}, zmm2, 1",
        code: [0x62, 0xF3, 0xFD, 0x49, 0x3B, 0x13, 1],
        operand: 32,
        element: 8,
    },
];

fn state(machine: &mut Machine) -> (String, Vec<u8>) {
    machine.cpu.materialize_flags();
    let mut data = vec![0; 2 * PAGE as usize];
    machine
        .memory
        .read_slice(&mut data, GuestAddress(OPERANDS))
        .unwrap();
    let cpu = &machine.cpu;
    (format!("{:x?} {:x}", cpu.regs, cpu.sregs.cr2), data)
}

/// Two machines whose second operand page is read-only.
fn machines_with_a_read_only_page() -> [Machine; 2] {
    std::array::from_fn(|_| {
        let machine = Machine::new(Mode::Long);
        map_small_pages(&machine, false);
        let entry = GuestAddress(PAGE_TABLE + (OPERANDS / PAGE + 1) * 8);
        let present_and_accessed = (OPERANDS + PAGE) | 0x61;
        machine
            .memory
            .write_obj(present_and_accessed, entry)
            .unwrap();
        machine
    })
}

#[test]
fn masked_extractions_store_the_selected_elements_or_fault_for_the_operand() {
    let [mut native, mut direct] = machines_with_a_read_only_page();
    for extraction in &EXTRACTIONS {
        let mut code = vec![CLC];
        code.extend(extraction.code);
        code.push(HLT);
        let pc = native.load(&code);
        assert_eq!(direct.load(&code), pc);
        let region = native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap();
        // The x86-64 host stores in a helper.
        assert!(
            matches!(
                region.profile.class_at(pc + 1),
                Some(InsnClass::Native | InsnClass::Helper)
            ),
            "{}: not native",
            extraction.name
        );
        let elements = extraction.operand / extraction.element;
        // Within the writable page, at its end, with one element behind it, with
        // one element in front of the end, and within the read-only page.
        for (offset, is_writable) in [
            (0x40, true),
            (PAGE - extraction.operand, true),
            (PAGE - extraction.operand + extraction.element, false),
            (PAGE - extraction.element, false),
            (PAGE + 0x40, false),
        ] {
            for mask in 0..1_u64 << elements {
                // The first run may miss the inline TLB.
                for run in 0..2 {
                    let what = format!(
                        "{} at +{offset:#x}, k1 = {mask:#x}, run {run}",
                        extraction.name
                    );
                    let mut before = Vec::new();
                    for machine in [&mut native, &mut direct] {
                        machine.reset_cpu();
                        machine.cpu.sregs.cr0 |= CR0_WP;
                        machine.cpu.regs.rip = pc;
                        machine.cpu.regs.rbx = OPERANDS + offset;
                        machine.cpu.regs.k[1] = mask | 1 << 63;
                        before = (0..2 * PAGE).map(|n| (n * 7 + run) as u8).collect();
                        let data = GuestAddress(OPERANDS);
                        machine.memory.write_slice(&before, data).unwrap();
                    }
                    native.cpu.jit_run_region_native(&region);
                    assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
                    if is_writable {
                        // The region can contain the HLT.
                        assert!(native.cpu.regs.rip >= pc + 8, "{what}");
                        while direct.cpu.regs.rip != native.cpu.regs.rip {
                            assert!(!direct.cpu.halted, "{what}");
                            direct.cpu.step().unwrap();
                        }
                    } else {
                        assert_eq!(native.cpu.regs.rip, pc + 1, "{what}");
                        let results =
                            [&mut native, &mut direct].map(|m| format!("{:?}", m.cpu.step()));
                        assert_eq!(results[0], results[1], "{what}");
                        assert_ne!(direct.cpu.regs.rip, pc + 8, "{what}: no fault");
                    }
                    let (registers, after) = state(&mut native);
                    assert_eq!((registers, after.clone()), state(&mut direct), "{what}");
                    for (address, (old, new)) in (0..).zip(before.iter().zip(&after)) {
                        let element = (address as u64).wrapping_sub(offset) / extraction.element;
                        let is_selected = element < elements && mask >> element & 1 != 0;
                        if !is_writable || !is_selected {
                            assert_eq!(old, new, "{what}: byte {address:#x}");
                        }
                    }
                }
            }
        }
    }
}

/// Native code used to read the operand, merge it and write all of it back. That
/// lost the store of another CPU to an element in between.
#[test]
fn stores_of_another_cpu_between_the_selected_elements_remain() {
    const COPIES: usize = 8;
    const RUNS: usize = if cfg!(debug_assertions) {
        10_000
    } else {
        40_000
    };
    let mut native = Machine::new(Mode::Long);
    // Verification restores pages, which loses stores of the other CPU.
    #[cfg(target_arch = "aarch64")]
    {
        native.cpu.jit_host.verify = false;
    }
    let data = Mode::Long.data();
    for extraction in &EXTRACTIONS {
        let mut code = extraction.code.repeat(COPIES);
        code.push(HLT);
        let pc = native.load(&code);
        let region = native
            .cpu
            .jit_compile_region_with_options(true, true, None)
            .unwrap()
            .unwrap();
        // The second element belongs to the other CPU.
        native.cpu.regs.rbx = data;
        native.cpu.regs.k[1] = !0b10;
        let memory = native.memory.clone();
        let is_finished = AtomicBool::new(false);
        let lost = std::thread::scope(|scope| {
            let peer = scope.spawn(|| {
                let address = GuestAddress(data + extraction.element);
                let mut lost = 0;
                let mut value = 0_u32;
                while !is_finished.load(Relaxed) {
                    value = value.wrapping_add(1);
                    memory.store(value, address, Relaxed).unwrap();
                    for _ in 0..16 {
                        std::hint::spin_loop();
                    }
                    let found: u32 = memory.load(address, Relaxed).unwrap();
                    lost += u64::from(found != value);
                }
                lost
            });
            for _ in 0..RUNS {
                native.cpu.regs.rip = pc;
                native.cpu.jit_run_region_native(&region);
            }
            is_finished.store(true, Relaxed);
            peer.join().unwrap()
        });
        let end = pc + (extraction.code.len() * COPIES) as u64;
        // The region can contain the HLT.
        let rip = native.cpu.regs.rip;
        assert!(
            rip == end || rip == end + 1,
            "{}: {rip:#x}",
            extraction.name
        );
        assert_eq!(lost, 0, "{}: lost stores", extraction.name);
    }
}
