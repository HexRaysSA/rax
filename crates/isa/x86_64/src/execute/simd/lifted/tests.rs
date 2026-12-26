//! Direct execution of vector instructions with every control of MXCSR and with
//! masked memory operands. The expected values follow from IEEE 754 and the
//! Intel SDM, Vol. 1 chapters 11 and 15, not from another implementation.

use super::{evaluations, with_operations};
use crate::cpu::X86_64Vcpu;
use rax_core::error::{Error, Result};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

pub(super) const CODE: u64 = 0x1000;
pub(in crate::execute::simd) const DATA: u64 = 0x4000;
/// End of guest memory. An access above it fails.
const END: u64 = 0x1_0000;

const ALL_MASKED: u32 = 0x1F80;
const INVALID: u32 = 1 << 0;
const DENORMAL: u32 = 1 << 1;
const DIVIDE_BY_ZERO: u32 = 1 << 2;
const UNDERFLOW: u32 = 1 << 4;
const PRECISION: u32 = 1 << 5;
const DENORMALS_ARE_ZERO: u32 = 1 << 6;
const FLUSH_TO_ZERO: u32 = 1 << 15;
const ROUND_DOWN: u32 = 1 << 13;
const ROUND_UP: u32 = 2 << 13;
const TRUNCATE: u32 = 3 << 13;

const CR4_OSFXSR: u64 = 1 << 9;
const CR4_OSXMMEXCPT: u64 = 1 << 10;

const UNDEFINED: u8 = 6;
const SIMD_FLOATING_POINT: u8 = 19;

/// The smallest increment of 1.0.
const STEP: f64 = f64::EPSILON;
const SUBNORMAL: f64 = f64::MIN_POSITIVE / 4.0;

/// A 64-bit CPU in front of `insn`, without an IDT.
pub(in crate::execute::simd) fn cpu(insn: &[u8]) -> (X86_64Vcpu, Arc<GuestMemoryMmap>) {
    let ranges = [(GuestAddress(0), END as usize)];
    let memory = Arc::new(GuestMemoryMmap::<()>::from_ranges(&ranges).unwrap());
    memory.write_slice(insn, GuestAddress(CODE)).unwrap();
    let mut cpu = X86_64Vcpu::new(0, memory.clone());
    cpu.sregs.efer = (1 << 8) | (1 << 10);
    cpu.sregs.cs.l = true;
    cpu.sregs.cs.db = false;
    cpu.sregs.cr0 = 0x21;
    cpu.sregs.cr4 = CR4_OSFXSR | CR4_OSXMMEXCPT;
    cpu.mxcsr = ALL_MASKED;
    cpu.regs.rip = CODE;
    cpu.regs.rsp = 0x7000;
    cpu.regs.rbx = DATA;
    (cpu, memory)
}

pub(super) fn step(cpu: &mut X86_64Vcpu) -> Result<()> {
    cpu.step().map(|exit| assert!(exit.is_none(), "{exit:?}"))
}

/// Whether the CPU attempted to deliver exception `vector`.
pub(in crate::execute::simd) fn raises(result: &Result<()>, vector: u8) -> bool {
    match result {
        Err(Error::InvalidInstruction { .. }) => vector == UNDEFINED,
        Err(error) => error
            .to_string()
            .contains(&format!("IDT entry {vector} not present")),
        Ok(()) => false,
    }
}

fn doubles(values: [f64; 2]) -> [u64; 2] {
    values.map(f64::to_bits)
}

#[test]
fn elements_without_a_mask_bit_do_not_access_memory() {
    // Only the first 8 bytes of the operand exist. `present` selects the
    // elements in them.
    for (name, insn, present) in [
        (
            "vdivps ymm2{k4}{z}, ymm0, [rbx]",
            [0x62, 0xF1, 0x7C, 0xAC, 0x5E, 0x13],
            0x3,
        ),
        (
            "vmovdqu32 zmm1{k4}{z}, [rbx]",
            [0x62, 0xF1, 0x7E, 0xCC, 0x6F, 0x0B],
            0x3,
        ),
        (
            "vmovdqu8 xmm1{k4}, [rbx]",
            [0x62, 0xF1, 0x7F, 0x0C, 0x6F, 0x0B],
            0xFF,
        ),
        (
            "vmovdqu32 [rbx]{k4}, zmm1",
            [0x62, 0xF1, 0x7E, 0x4C, 0x7F, 0x0B],
            0x3,
        ),
        (
            "vpcompressd [rbx]{k4}, zmm1",
            [0x62, 0xF2, 0x7D, 0x4C, 0x8B, 0x0B],
            0x1001,
        ),
        (
            "vpexpandd zmm1{k4}{z}, [rbx]",
            [0x62, 0xF2, 0x7D, 0xCC, 0x89, 0x0B],
            0x8010,
        ),
    ] {
        for (mask, is_present) in [(present, true), (0, true), (u64::MAX, false)] {
            let (mut cpu, _) = cpu(&insn);
            cpu.regs.rbx = END - 8;
            cpu.regs.k[4] = mask;
            let before = evaluations();
            let result = step(&mut cpu);
            assert_eq!(result.is_ok(), is_present, "{name} {mask:#x}: {result:?}");
            let length = if is_present { insn.len() as u64 } else { 0 };
            assert_eq!(cpu.regs.rip, CODE + length, "{name} {mask:#x}");
            assert_eq!(evaluations(), before + 1, "{name} {mask:#x}");
        }
    }
}

#[test]
fn instructions_without_fault_suppression_access_every_element() {
    // Exception type E4NF of the Intel SDM, Vol. 2A table 2-52.
    for (name, insn) in [
        (
            "vpunpckldq xmm1{k4}{z}, xmm0, [rbx]",
            [0x62, 0xF1, 0x7D, 0x8C, 0x62, 0x0B],
        ),
        (
            "vpermd ymm1{k4}{z}, ymm0, [rbx]",
            [0x62, 0xF2, 0x7D, 0xAC, 0x36, 0x0B],
        ),
    ] {
        for mask in [0, 1] {
            let (mut cpu, _) = cpu(&insn);
            cpu.regs.rbx = END - 8;
            cpu.regs.k[4] = mask;
            assert!(step(&mut cpu).is_err(), "{name} {mask:#x}");
            assert_eq!(cpu.regs.rip, CODE, "{name} {mask:#x}");
        }
    }
}

#[test]
fn a_scaled_displacement_wraps_at_the_address_size() {
    // The effective address BASE + 127 * 64 exceeds the address size. The
    // operand is in front of the code at a small address.
    const OFFSET: u64 = 0xFC0;
    const BASE: u64 = 0u64.wrapping_sub(0x1000);
    struct Addressing {
        name: &'static str,
        /// CS.L and CS.D.
        mode: (bool, bool),
        prefixes: &'static [u8],
        /// ModRM.rm.
        rm: u8,
        segment_base: u64,
    }
    let addressings = [
        Addressing {
            name: "[ebx] in 64-bit mode",
            mode: (true, false),
            prefixes: &[0x67],
            rm: 3,
            segment_base: 0,
        },
        Addressing {
            name: "fs:[ebx] in 64-bit mode",
            mode: (true, false),
            prefixes: &[0x64, 0x67],
            rm: 3,
            segment_base: 0x4000,
        },
        Addressing {
            name: "[ebx] in 32-bit code",
            mode: (false, true),
            prefixes: &[],
            rm: 3,
            segment_base: 0,
        },
        Addressing {
            name: "fs:[ebx] in 32-bit code",
            mode: (false, true),
            prefixes: &[0x64],
            rm: 3,
            segment_base: 0x4000,
        },
        // ModRM.rm 4 has no SIB byte.
        Addressing {
            name: "[si] in 16-bit code",
            mode: (false, false),
            prefixes: &[],
            rm: 4,
            segment_base: 0,
        },
        Addressing {
            name: "fs:[bx] in 16-bit code",
            mode: (false, false),
            prefixes: &[0x64],
            rm: 7,
            segment_base: 0x4000,
        },
    ];
    let number = u64::from(1.5f32.to_bits());
    let vector = [number << 32 | number; 2];
    for addressing in addressings {
        for (name, insn, is_store) in [
            ("vmovdqu32 zmm1, m512", [0x7E, 0x48, 0x6F], false),
            ("vmovdqu32 zmm1{k1}, m512", [0x7E, 0x49, 0x6F], false),
            ("vpaddd zmm1, zmm0, m512", [0x7D, 0x48, 0xFE], false),
            ("vaddps zmm1, zmm0, m512", [0x7C, 0x48, 0x58], false),
            ("vmovdqu32 m512, zmm1", [0x7E, 0x48, 0x7F], true),
            ("vmovdqu32 m512{k1}, zmm1", [0x7E, 0x49, 0x7F], true),
        ] {
            let name = format!("{name} {}", addressing.name);
            let mut bytes = addressing.prefixes.to_vec();
            bytes.extend([0x62, 0xF1]);
            bytes.extend(insn);
            bytes.extend([0x48 | addressing.rm, 0x7F]);
            let (mut cpu, memory) = cpu(&bytes);
            (cpu.sregs.cs.l, cpu.sregs.cs.db) = addressing.mode;
            cpu.sregs.fs.base = addressing.segment_base;
            cpu.regs.rbx = BASE;
            cpu.regs.rsi = BASE;
            cpu.regs.k[1] = u64::MAX;
            let operand = GuestAddress(addressing.segment_base + OFFSET);
            if is_store {
                cpu.regs.xmm[1] = vector;
            } else {
                memory.write_obj(vector, operand).unwrap();
            }
            step(&mut cpu).unwrap_or_else(|error| panic!("{name}: {error}"));
            let result = if is_store {
                memory.read_obj(operand).unwrap()
            } else {
                cpu.regs.xmm[1]
            };
            assert_eq!(result, vector, "{name}");
            assert_eq!(cpu.regs.rip, CODE + bytes.len() as u64, "{name}");
        }
    }
}

/// Registers, MXCSR and the memory around [`DATA`] after one step.
fn outcome(cpu: &mut X86_64Vcpu, memory: &GuestMemoryMmap) -> Result<(String, Vec<u8>)> {
    step(cpu)?;
    cpu.materialize_flags();
    let mut bytes = vec![0; 0x4000];
    memory
        .read_slice(&mut bytes, GuestAddress(DATA - 0x2000))
        .unwrap();
    Ok((format!("{:#x} {:x?}", cpu.mxcsr, cpu.regs), bytes))
}

#[test]
fn handlers_of_masked_operands_in_memory_match_the_operations() {
    let mut compared = 0;
    let mut failures = Vec::new();
    for index in 0..4 * 256 * 4 * 2 * 3 * 2 {
        let map = [1, 2, 3, 5][index >> 14 & 3];
        let opcode = (index >> 6) as u8;
        let prefix = (index >> 4 & 3) as u8;
        let wide = (index >> 3 & 1) as u8;
        let length = (index % 8 / 2) as u8;
        let zeroing = (index & 1) as u8;
        if length == 3 {
            continue;
        }
        // Instructions with a vector index take ModRM.rm for SIB.
        if map == 2 && matches!(opcode, 0x90..=0x93 | 0xA0..=0xA3 | 0xC6 | 0xC7) {
            continue;
        }
        // op zmm1{k4}, zmm2, [rbx + N * disp8], imm8
        let displacement = [0, 3, 0xFE][index % 3];
        let modes = if displacement == 0 { 0x0B } else { 0x4B };
        let mut insn = vec![
            0x62,
            0xF0 | map,
            wide << 7 | 0x6C | prefix,
            zeroing << 7 | length << 5 | 0x0C,
            opcode,
            modes,
        ];
        if displacement != 0 {
            insn.push(displacement);
        }
        insn.push(0x01);
        let run = |unused_vvvv: bool| {
            let mut insn = insn.clone();
            if unused_vvvv {
                insn[2] |= 0x78;
            }
            let (mut cpu, memory) = cpu(&insn);
            for offset in 0..0x800 {
                let value = 0x0102_0304_0506_0708 * (offset % 31 + 1) ^ offset << 40;
                let address = GuestAddress(DATA - 0x2000 + offset * 8);
                memory.write_obj(value, address).unwrap();
            }
            for register in 0..3 {
                let value = |word: u64| (register as u64 + 3) * 0x1122_3344_5566_7799 ^ word << 33;
                cpu.regs.xmm[register] = [value(1), value(2)];
                cpu.regs.ymm_high[register] = [value(3), value(4)];
                cpu.regs.zmm_high[register] = [value(5), value(6), value(7), value(8)];
            }
            cpu.regs.k[4] = 0xA5C3_9966_F00F_5A3B;
            outcome(&mut cpu, &memory)
        };
        for unused_vvvv in [false, true] {
            let before = evaluations();
            let Ok(actual) = run(unused_vvvv) else {
                continue;
            };
            if evaluations() != before {
                continue;
            }
            compared += 1;
            let expected = with_operations(|| run(unused_vvvv));
            if expected.is_err() || expected.is_ok_and(|expected| expected != actual) {
                failures.push(format!("{insn:02x?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{} {failures:#?}", failures.len());
    assert!(compared > 500, "{compared}");
}

#[test]
fn a_store_marks_only_written_pages_as_dirty() {
    // vmovdqu32 [rbx]{k4}, zmm1 in front of a page boundary. Only the first
    // two elements are selected, so that the second page stays clean.
    const DIRTY: u64 = 1 << 6;
    const TABLE: u64 = 0xA000;
    let (mut cpu, memory) = cpu(&[0x62, 0xF1, 0x7E, 0x4C, 0x7F, 0x0B]);
    for (level, entry) in [(0x8000u64, 0x9003u64), (0x9000, TABLE | 3), (TABLE, 0xB003)] {
        memory.write_obj(entry, GuestAddress(level)).unwrap();
    }
    for page in 0..16u64 {
        let entry = GuestAddress(0xB000 + page * 8);
        memory.write_obj(page << 12 | 3, entry).unwrap();
    }
    cpu.sregs.cr3 = 0x8000;
    cpu.sregs.cr4 |= 1 << 5;
    cpu.sregs.cr0 |= 1 << 31;
    cpu.regs.rbx = DATA + 0xFF8;
    cpu.regs.k[4] = 0x3;
    cpu.regs.xmm[1] = [u64::MAX; 2];
    step(&mut cpu).unwrap();
    let stored: u64 = memory.read_obj(GuestAddress(DATA + 0xFF8)).unwrap();
    assert_eq!(stored, u64::MAX);
    let entry = |page: u64| -> u64 { memory.read_obj(GuestAddress(0xB000 + page * 8)).unwrap() };
    assert_eq!(entry(4) & DIRTY, DIRTY);
    assert_eq!(entry(5) & DIRTY, 0);
}

#[test]
fn a_faulting_store_leaves_memory_and_registers_unchanged() {
    // vmovdqu32 [rbx]{k4}, zmm1
    let (mut cpu, memory) = cpu(&[0x62, 0xF1, 0x7E, 0x4C, 0x7F, 0x0B]);
    cpu.regs.rbx = END - 8;
    cpu.regs.k[4] = 0x7;
    cpu.regs.xmm[1] = [u64::MAX; 2];
    assert!(step(&mut cpu).is_err());
    let stored: u64 = memory.read_obj(GuestAddress(END - 8)).unwrap();
    assert_eq!(stored, 0);
    assert_eq!(cpu.regs.rip, CODE);
}

#[test]
fn rounding_control_applies_to_arithmetic_and_conversions() {
    let sum = [1.0, 1.0 + STEP, 1.0, 1.0 + STEP];
    let whole = [2, 2, 3, 2];
    for (index, rounding) in [0, ROUND_DOWN, ROUND_UP, TRUNCATE].into_iter().enumerate() {
        // vaddpd ymm2, ymm1, ymm0. The first sum lies below the midpoint of
        // two values, the second one is negative.
        let (mut machine, _) = cpu(&[0xC5, 0xF5, 0x58, 0xD0]);
        machine.mxcsr |= rounding;
        machine.regs.xmm[0] = doubles([STEP / 4.0, -STEP / 4.0]);
        machine.regs.xmm[1] = doubles([1.0, -1.0]);
        step(&mut machine).unwrap();
        let up = if rounding == ROUND_UP { sum[1] } else { sum[0] };
        let down = if rounding == ROUND_DOWN {
            -sum[1]
        } else {
            -sum[0]
        };
        assert_eq!(machine.regs.xmm[2], doubles([up, down]), "{rounding:#x}");
        assert_eq!(machine.mxcsr, ALL_MASKED | rounding | PRECISION);

        // cvtsd2si eax, xmm0
        let (mut machine, _) = cpu(&[0xF2, 0x0F, 0x2D, 0xC0]);
        machine.mxcsr |= rounding;
        machine.regs.xmm[0] = doubles([2.5, 0.0]);
        step(&mut machine).unwrap();
        assert_eq!(machine.regs.rax, whole[index], "{rounding:#x}");
        assert_eq!(machine.mxcsr, ALL_MASKED | rounding | PRECISION);

        // vaddps zmm2, zmm1, zmm0, {ru-sae} takes its rounding mode from the
        // instruction and records no exception.
        let (mut machine, _) = cpu(&[0x62, 0xF1, 0x74, 0x58, 0x58, 0xD0]);
        machine.mxcsr |= rounding;
        let one = u64::from(1f32.to_bits());
        machine.regs.xmm[0] = [u64::from((f32::EPSILON / 4.0).to_bits()), 0];
        machine.regs.xmm[1] = [one, 0];
        step(&mut machine).unwrap();
        assert_eq!(machine.regs.xmm[2], [one + 1, 0], "{rounding:#x}");
        assert_eq!(machine.mxcsr, ALL_MASKED | rounding);
    }
}

#[test]
fn exception_flags_accumulate_in_mxcsr() {
    let quiet = f64::NAN.to_bits();
    let signaling = 0x7FF0_0000_0000_0001;
    for (name, insn, left, right, flags) in [
        // Operands in XMM1 and XMM0.
        (
            "ucomisd xmm1, xmm0",
            &[0x66, 0x0F, 0x2E, 0xC8][..],
            1f64.to_bits(),
            quiet,
            0,
        ),
        (
            "ucomisd xmm1, xmm0",
            &[0x66, 0x0F, 0x2E, 0xC8],
            1f64.to_bits(),
            signaling,
            INVALID,
        ),
        (
            "comisd xmm1, xmm0",
            &[0x66, 0x0F, 0x2F, 0xC8],
            1f64.to_bits(),
            quiet,
            INVALID,
        ),
        (
            "cmpeqsd xmm1, xmm0",
            &[0xF2, 0x0F, 0xC2, 0xC8, 0],
            SUBNORMAL.to_bits(),
            1f64.to_bits(),
            DENORMAL,
        ),
        (
            "vdivpd zmm2, zmm1, zmm0",
            &[0x62, 0xF1, 0xF5, 0x48, 0x5E, 0xD0],
            1f64.to_bits(),
            0,
            DIVIDE_BY_ZERO | INVALID,
        ),
        (
            "vmulsd xmm2, xmm1, xmm0",
            &[0xC5, 0xF3, 0x59, 0xD0],
            f64::MIN_POSITIVE.to_bits(),
            0.3f64.to_bits(),
            UNDERFLOW | PRECISION,
        ),
    ] {
        let (mut cpu, _) = cpu(insn);
        cpu.mxcsr |= PRECISION;
        cpu.regs.xmm[0] = [right, 0];
        cpu.regs.xmm[1] = [left, 0];
        step(&mut cpu).unwrap();
        assert_eq!(cpu.mxcsr, ALL_MASKED | PRECISION | flags, "{name}");
    }
}

#[test]
fn subnormal_values_follow_the_flush_controls() {
    // vmulsd xmm2, xmm1, xmm0
    let insn = [0xC5, 0xF3, 0x59, 0xD0];

    let (mut machine, _) = cpu(&insn);
    machine.mxcsr |= FLUSH_TO_ZERO;
    machine.regs.xmm[0] = doubles([-0.25, 0.0]);
    machine.regs.xmm[1] = doubles([f64::MIN_POSITIVE, 0.0]);
    step(&mut machine).unwrap();
    assert_eq!(machine.regs.xmm[2], doubles([-0.0, 0.0]));
    assert_eq!(
        machine.mxcsr,
        ALL_MASKED | FLUSH_TO_ZERO | UNDERFLOW | PRECISION
    );

    let (mut machine, _) = cpu(&insn);
    machine.mxcsr |= DENORMALS_ARE_ZERO;
    machine.regs.xmm[0] = doubles([1e300, 0.0]);
    machine.regs.xmm[1] = doubles([-SUBNORMAL, 0.0]);
    step(&mut machine).unwrap();
    assert_eq!(machine.regs.xmm[2], doubles([-0.0, 0.0]));
    assert_eq!(machine.mxcsr, ALL_MASKED | DENORMALS_ARE_ZERO);
}

#[test]
fn an_unmasked_exception_precedes_every_result() {
    for (cr4, vector) in [
        (CR4_OSFXSR | CR4_OSXMMEXCPT, SIMD_FLOATING_POINT),
        (CR4_OSFXSR, UNDEFINED),
    ] {
        // vdivpd ymm2, ymm1, ymm0
        let (mut cpu, _) = cpu(&[0xC5, 0xF5, 0x5E, 0xD0]);
        cpu.sregs.cr4 = cr4;
        cpu.mxcsr &= !(DIVIDE_BY_ZERO << 7);
        cpu.regs.xmm[0] = doubles([3.0, 0.0]);
        cpu.regs.xmm[1] = doubles([1.0, 1.0]);
        cpu.regs.xmm[2] = [7, 8];
        let result = step(&mut cpu);
        assert!(raises(&result, vector), "{result:?}");
        assert_eq!(cpu.regs.xmm[2], [7, 8]);
        assert_eq!(cpu.regs.rip, CODE);
        // The upper elements are 0/0. The rounding of the first element is
        // not recorded because the operation did not take place.
        assert_eq!(cpu.mxcsr & 0x3F, DIVIDE_BY_ZERO | INVALID);
    }
}

/// Elements without a mask bit do not take part in the operation, so that
/// signaling NaNs in them have no effect (SDM Vol. 1, 15.6.1).
#[test]
fn elements_without_a_mask_bit_raise_no_exception() {
    // A signaling NaN in every format, and also after a permutation.
    const SIGNALING: u64 = 0x7FF4_7D01_7FA0_7D01;
    const SENTINEL: u64 = 0x0123_4567_89AB_CDEF;
    let mut executed = 0;
    for map in [1, 2, 3, 5, 6] {
        for (prefix, opcode) in (0..4).flat_map(|pp| (0..=255).map(move |opcode| (pp, opcode))) {
            if !super::evex_uses_mxcsr(map, prefix, opcode) {
                continue;
            }
            for (wide, length) in [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)] {
                // op zmm2{k1}, zmm0, zmm1, 0. A comparison writes k2.
                let p1 = wide << 7 | 0x7C | prefix;
                let insn = [0x62, 0xF0 | map, p1, length << 5 | 9, opcode, 0xD1, 0];
                let (mut cpu, _) = cpu(&insn);
                cpu.mxcsr = 0;
                let mut run = || {
                    for register in 0..3 {
                        let word = if register == 2 { SENTINEL } else { SIGNALING };
                        cpu.regs.xmm[register] = [word; 2];
                        cpu.regs.ymm_high[register] = [word; 2];
                        cpu.regs.zmm_high[register] = [word; 4];
                    }
                    cpu.regs.k[1] = 0;
                    cpu.regs.k[2] = 0;
                    cpu.regs.rip = CODE;
                    let result = step(&mut cpu);
                    if raises(&result, UNDEFINED) {
                        return false;
                    }
                    assert!(result.is_ok(), "{insn:02x?}: {result:?}");
                    assert_eq!(cpu.mxcsr, 0, "{insn:02x?}");
                    assert_eq!(cpu.regs.k[2], 0, "{insn:02x?}");
                    assert_eq!(cpu.regs.xmm[2][0] as u16, SENTINEL as u16, "{insn:02x?}");
                    true
                };
                let is_instruction = run();
                assert_eq!(with_operations(&mut run), is_instruction, "{insn:02x?}");
                executed += u32::from(is_instruction);
            }
        }
    }
    assert!(executed > 750, "{executed}");
}

#[test]
fn encodings_without_an_instruction_raise_undefined() {
    for insn in [
        // Unassigned opcodes of maps 1, 2, 3, 5 and 6.
        &[0x62, 0xF1, 0x7C, 0x48, 0x04, 0xC0][..],
        &[0x62, 0xF2, 0x7D, 0x48, 0x01, 0xC0],
        &[0x62, 0xF3, 0x7D, 0x48, 0x60, 0xC0, 0],
        &[0x62, 0xF5, 0x7C, 0x48, 0x01, 0xC0],
        &[0x62, 0xF6, 0x7D, 0x48, 0x01, 0xC0],
        // VBROADCASTF32X4 with a register operand.
        &[0x62, 0xF2, 0x7D, 0x48, 0x1A, 0xC0],
        // LEA with a register operand.
        &[0x48, 0x8D, 0xC0],
    ] {
        let (mut cpu, _) = cpu(insn);
        let result = step(&mut cpu);
        assert!(raises(&result, UNDEFINED), "{insn:02x?}: {result:?}");
        assert_eq!(cpu.regs.rip, CODE, "{insn:02x?}");
    }
}
