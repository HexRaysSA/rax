//! Accesses whose bytes are in two pages that are apart in physical memory,
//! against a model of the bytes, in the interpreter and in native regions.

use std::ops::Range;

use super::native::{
    FIRST_LEVEL, RAM_SIZE, READ_ONLY_PAGE, SECOND_LEVEL, SMALL_PAGE, memory, write_tables,
    write_words,
};
use super::*;
use crate::aarch32::jit::RegionJit;
use crate::aarch32::system::cp15::Cpacr;
use rax_core::guest::Aarch32Isa;

/// Two virtual pages and the third, which no access may touch.
const PAGES: [u32; 3] = [0x1_2000, 0x1_3000, 0x1_4000];
const PHYSICAL: [u32; 2] = [0x1_9000, 0x1_6000];
/// The addresses at which the program starts to walk.
const STARTS: u32 = 0x1_0000;
/// Walks over the end of the first page.
const ROUNDS: usize = 40;
const DISTANCE: u32 = 0x40;
const LOOP: u32 = CODE as u32 + 3 * 4;

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    /// The access at r4, and an instruction between it and the core registers.
    words: [u32; 2],
    is_store: bool,
    /// The size of the elements in bytes, each of which has its own order of
    /// bytes, and that of all of them.
    element: usize,
    size: usize,
    /// The distance of consecutive addresses.
    step: u32,
}

const fn load(name: &'static str, words: [u32; 2], sizes: (usize, usize), step: u32) -> Case {
    Case {
        name,
        words,
        is_store: false,
        element: sizes.0,
        size: sizes.1,
        step,
    }
}

const fn store(name: &'static str, words: [u32; 2], sizes: (usize, usize), step: u32) -> Case {
    Case {
        is_store: true,
        ..load(name, words, sizes, step)
    }
}

/// Loads leave the last word that they load in r7. Stores have r3 and r9.
const CASES: [Case; 14] = [
    load("ldr r7, [r4]", [0xe594_7000, NOP], (4, 4), 1),
    load("ldrt r7, [r4], #0", [0xe4b4_7000, NOP], (4, 4), 1),
    load("ldrh r7, [r4]", [0xe1d4_70b0, NOP], (2, 2), 1),
    load("ldm r4, {r0, r7}", [0xe894_0081, NOP], (4, 8), 4),
    // vmov.32 r7, d0[1]
    load("vld1.16 {d0}, [r4]", [0xf424_074f, 0xee30_7b10], (2, 8), 1),
    load("vld1.32 {d0}, [r4]", [0xf424_078f, 0xee30_7b10], (4, 8), 1),
    load("vldm r4, {s0, s1}", [0xec94_0a02, 0xee30_7b10], (4, 8), 4),
    store("str r3, [r4]", [NOP, 0xe584_3000], (4, 4), 1),
    store("strt r3, [r4], #0", [NOP, 0xe4a4_3000], (4, 4), 1),
    store("strh r3, [r4]", [NOP, 0xe1c4_30b0], (2, 2), 1),
    store("stm r4, {r3, r9}", [NOP, 0xe884_0208], (4, 8), 4),
    // vmov d0, r3, r9
    store("vst1.16 {d0}, [r4]", [0xec49_3b10, 0xf404_074f], (2, 8), 1),
    store("vst1.32 {d0}, [r4]", [0xec49_3b10, 0xf404_078f], (4, 8), 1),
    store("vstm r4, {s0, s1}", [0xec49_3b10, 0xec84_0a02], (4, 8), 4),
];

impl Case {
    /// The address of the access.
    fn pc(&self) -> u32 {
        LOOP + if self.is_store { 4 } else { 0 }
    }

    fn program(&self, is_big_endian: bool) -> [u32; 13] {
        [
            0xf101_0000 | u32::from(is_big_endian) << 9, // setend
            0xe495_4004,                                 // ldr r4, [r5], #4
            0xe284_8000 | DISTANCE,                      // add r8, r4, #DISTANCE
            self.words[0],
            self.words[1],
            0xe087_90e9,             // add r9, r7, r9, ror #1
            0xe243_304d,             // sub r3, r3, #77
            0xe284_4000 | self.step, // add r4, r4, #step
            0xe154_0008,             // cmp r4, r8
            0x1aff_fff8,             // bne to words[0]
            0xe256_6001,             // subs r6, r6, #1
            0x1aff_fff4,             // bne to the ldr
            WFI,
        ]
    }
}

/// The physical address of a virtual one, unless it is in the third page.
fn physical(address: u32) -> Option<usize> {
    let page = PAGES[..2]
        .iter()
        .position(|page| *page == address & !0xfff)?;
    Some((PHYSICAL[page] | address & 0xfff) as usize)
}

/// What the program leaves behind.
#[derive(Clone, Debug, PartialEq)]
struct Outcome {
    /// The address of the access that did not complete, and the first byte of
    /// it that is not accessible.
    fault: Option<(u32, u64)>,
    r3: u32,
    r4: u32,
    r7: u32,
    r9: u32,
    memory: Vec<u8>,
}

const R3: u32 = 0x89ab_cdef;
const R7: u32 = 0x1357_9bdf;
const R9: u32 = 0x0246_8ace;

/// Executes the program with single bytes. Also returns where the store that
/// faults has bytes in the page before: it may have written them or not.
fn model(
    case: Case,
    is_big_endian: bool,
    starts: &[u32],
    mut memory: Vec<u8>,
) -> (Outcome, Range<usize>) {
    let (mut r3, mut r7, mut r9) = (R3, R7, R9);
    let addresses = starts
        .iter()
        .flat_map(|start| (*start..start + DISTANCE).step_by(case.step as usize));
    let mut fault = None;
    let mut r4 = 0;
    for address in addresses {
        r4 = address;
        let mut value = [r3.to_le_bytes(), r9.to_le_bytes()].concat();
        for element in (0..case.size).step_by(case.element) {
            let bytes = |index| address + (element + index) as u32;
            let element = element..element + case.element;
            let missing = (0..case.element)
                .map(bytes)
                .find(|address| physical(*address).is_none());
            if let Some(missing) = missing {
                fault = Some((address, u64::from(missing)));
                break;
            }
            let value = &mut value[element];
            if is_big_endian {
                value.reverse();
            }
            for (index, byte) in value.iter_mut().enumerate() {
                let place = &mut memory[physical(bytes(index)).unwrap()];
                if case.is_store {
                    *place = *byte;
                } else {
                    *byte = *place;
                }
            }
            if is_big_endian {
                value.reverse();
            }
        }
        if fault.is_some() {
            break;
        }
        if !case.is_store {
            let last = if case.size == 8 { 4 } else { 0 };
            let word = u32::from_le_bytes(value[last..][..4].try_into().unwrap());
            r7 = if case.size == 2 { word & 0xffff } else { word };
        }
        r9 = r7.wrapping_add(r9.rotate_right(1));
        r3 = r3.wrapping_sub(77);
        r4 = address + case.step;
    }
    let optional = match fault {
        Some((address, _)) if case.is_store => {
            physical(address).unwrap()..physical(PAGES[2] - 1).unwrap() + 1
        }
        _ => 0..0,
    };
    let outcome = Outcome {
        fault: fault.map(|(_, missing)| (case.pc(), missing)),
        r3,
        r4,
        r7,
        r9,
        memory,
    };
    (outcome, optional)
}

fn new_vcpu(case: Case, is_big_endian: bool, starts: &[u32], third: u32) -> Aarch32Vcpu {
    let mem = memory(&case.program(is_big_endian));
    write_tables(&mem);
    let descriptors = [PHYSICAL[0] | SMALL_PAGE, PHYSICAL[1] | SMALL_PAGE, third];
    write_words(&mem, SECOND_LEVEL + (PAGES[0] >> 12) * 4, &descriptors);
    for (index, start) in starts.iter().enumerate() {
        let start = if is_big_endian {
            start.swap_bytes()
        } else {
            *start
        };
        write_words(&mem, STARTS + index as u32 * 4, &[start]);
    }
    let mut number = 0x9e37_79b9_u32;
    for address in (0x1_4000..RAM_SIZE as u32).step_by(4) {
        number = number.wrapping_mul(0x915f_77f5).wrapping_add(1);
        write_words(&mem, address, &[number.rotate_left(11)]);
    }
    let mut vcpu = Aarch32Vcpu::new(0, mem);
    let mut st = state(&vcpu);
    st.sregs.ttbr0 = FIRST_LEVEL;
    st.sregs.dacr = 1;
    st.sregs.sctlr |= 1;
    st.regs.pc = CODE as u32;
    st.regs.r[3] = R3;
    st.regs.r[5] = STARTS;
    st.regs.r[6] = starts.len() as u32;
    st.regs.r[7] = R7;
    st.regs.r[9] = R9;
    vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
    vcpu.cpu.cp15.cpacr = Cpacr::from_bits(0xf << 20);
    vcpu.cpu.vfp.fpexc = 1 << 30;
    vcpu
}

fn guest_memory(vcpu: &Aarch32Vcpu) -> Vec<u8> {
    let mut bytes = vec![0; RAM_SIZE];
    let memory = &vcpu.bridge.mem;
    memory.read_slice(&mut bytes, GuestAddress(0)).unwrap();
    bytes
}

fn run(mut vcpu: Aarch32Vcpu) -> (Outcome, Aarch32Vcpu) {
    let fault = match vcpu.run() {
        Ok(VcpuExit::Hlt) => None,
        Err(Error::GuestAccess(fault)) => Some((vcpu.current_pc() as u32, fault.address)),
        other => panic!("{other:?}"),
    };
    let registers = state(&vcpu).regs.r;
    let outcome = Outcome {
        fault,
        r3: registers[3],
        r4: registers[4],
        r7: registers[7],
        r9: registers[9],
        memory: guest_memory(&vcpu),
    };
    (outcome, vcpu)
}

/// SWP needs an aligned word from ARMv6 on, whatever SCTLR.A is, as the
/// exclusive accesses do. Earlier cores swap the aligned word around the
/// address. None of them writes to the page after it.
#[test]
fn a_swap_does_not_reach_the_next_page() {
    const SWAPS: u32 = 50;
    let program = [
        0xe104_7093, // swp r7, r3, [r4]
        0xe243_304d, // sub r3, r3, #77
        0xe256_6001, // subs r6, r6, #1
        0x1aff_fffb, // bne to the swp
    ];
    let last = PAGES[1] - 4;
    for (isa, offset) in [Aarch32Isa::V5TE, Aarch32Isa::V6K, Aarch32Isa::V7A]
        .into_iter()
        .flat_map(|isa| (0..4).map(move |offset| (isa, offset)))
    {
        let rotates = isa == Aarch32Isa::V5TE;
        for native in [false, true] {
            let mem = memory(&program);
            write_words(&mem, FIRST_LEVEL, &[SECOND_LEVEL | 0b01]);
            // Each subpage of ARMv5 has an AP field of its own.
            let kind = if rotates { 0xff2 } else { SMALL_PAGE };
            write_words(&mem, SECOND_LEVEL + 4, &[CODE as u32 | kind]);
            let descriptors = PHYSICAL.map(|page| page | kind);
            write_words(&mem, SECOND_LEVEL + (PAGES[0] >> 12) * 4, &descriptors);
            let mut vcpu = Aarch32Vcpu::new(0, mem);
            vcpu.configure_isa(isa);
            vcpu.set_jit_enabled(native);
            let mut st = state(&vcpu);
            st.sregs.ttbr0 = FIRST_LEVEL;
            st.sregs.dacr = 1;
            st.sregs.sctlr |= 1;
            st.regs.pc = CODE as u32;
            st.regs.r[3] = R3;
            st.regs.r[4] = last + offset;
            st.regs.r[6] = SWAPS;
            vcpu.set_state(&CpuState::Aarch32(st)).unwrap();
            let mut expected = guest_memory(&vcpu);
            let result = vcpu.step_insns(u64::from(SWAPS) * 4, None, &mut 0);
            let name = format!("{isa:?} +{offset}, native {native}");
            if offset == 0 || rotates {
                assert!(matches!(result, Ok(None)), "{name}: {result:?}");
                // The last value and the one before it.
                let value = |swaps: u32| R3.wrapping_sub(77 * swaps);
                let place = physical(last).unwrap();
                expected[place..place + 4].copy_from_slice(&value(SWAPS - 1).to_le_bytes());
                let old = value(SWAPS - 2).rotate_right(8 * offset);
                assert_eq!(state(&vcpu).regs.r[7], old, "{name}");
            } else {
                assert!(matches!(result, Err(Error::GuestAccess(_))), "{name}");
                assert_eq!(vcpu.current_pc(), CODE, "{name}");
                assert_eq!(state(&vcpu).regs.r[7], 0, "{name}");
            }
            assert!(guest_memory(&vcpu) == expected, "{name}");
        }
    }
}

#[test]
fn both_pages_of_an_access_are_translated() {
    let good = PAGES[1] - DISTANCE / 2;
    let bad = PAGES[2] - DISTANCE / 2;
    let mut with_a_fault = vec![good; ROUNDS];
    with_a_fault.push(bad);
    for (case, is_big_endian) in CASES
        .into_iter()
        .flat_map(|case| [(case, false), (case, true)])
    {
        let read_only = 0x1_c000 | READ_ONLY_PAGE;
        let kinds: &[(&[u32], u32)] = if case.is_store {
            &[
                (&[good; ROUNDS], 0),
                (&with_a_fault, 0),
                (&with_a_fault, read_only),
            ]
        } else {
            &[(&[good; ROUNDS], 0), (&with_a_fault, 0)]
        };
        for &(starts, third) in kinds {
            let name = format!(
                "{}, big-endian {is_big_endian}, {} walks, {third:#x}",
                case.name,
                starts.len()
            );
            let vcpu = new_vcpu(case, is_big_endian, starts, third);
            let (mut expected, optional) = model(case, is_big_endian, starts, guest_memory(&vcpu));
            assert_eq!(expected.fault.is_some(), starts.len() > ROUNDS);
            for native in [false, true] {
                let mut vcpu = new_vcpu(case, is_big_endian, starts, third);
                vcpu.set_jit_enabled(native);
                let (outcome, vcpu) = run(vcpu);
                if !native {
                    let bytes = &outcome.memory[optional.clone()];
                    expected.memory[optional.clone()].copy_from_slice(bytes);
                }
                let registers = |outcome: &Outcome| Outcome {
                    memory: Vec::new(),
                    ..outcome.clone()
                };
                let differs = outcome.memory.iter().zip(&expected.memory);
                let differs = differs.enumerate().find(|(_, (left, right))| left != right);
                assert_eq!(registers(&outcome), registers(&expected), "{name} {native}");
                assert_eq!(differs, None, "{name} {native}");
                let stats = vcpu.native.stats();
                // The interpreter runs these accesses while it is compared.
                let is_verified = stats.verified_instructions != 0;
                if !native || !RegionJit::supported() || is_verified {
                    continue;
                }
                let instructions = vcpu.instruction_count();
                assert!(
                    stats.native_instructions * 10 > instructions * 9,
                    "{name}: {stats:?} of {instructions}"
                );
                // Only a wait at the end of a run is interpreted.
                assert!(stats.callouts <= 1, "{name}: {stats:?}");
                // The code copies the bytes of both pages itself once both have
                // a translation, unless the access has the rights of EL0.
                let crossings = (case.size as u64 - 1) / u64::from(case.step);
                let served = stats.system + stats.callouts;
                if case.name.contains("rt ") {
                    assert!(served > crossings * 30, "{name}: {stats:?}");
                } else {
                    assert!(served <= crossings + 4, "{name}: {stats:?}");
                }
            }
        }
    }
}
