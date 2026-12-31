//! MASKMOVQ, MASKMOVDQU and VMASKMOVDQU in every code size.
//!
//! The operand of these instructions is at the offset in rDI. It can lie in two
//! pages, reach behind the end of RAM, or continue at offset 0 in front of the
//! segment base. The stores in front of a fault are complete.

use super::super::profile::InsnClass;
use super::census::differential::{Random, differences};
use super::census::machine::{Machine, Mode};
use vm_memory::{Bytes, GuestAddress};

/// End of the mapped guest memory.
const LIMIT: u64 = 0x40_0000;
const SEED: u64 = 0x6d61_736b;

/// Instructions of every code size: the operands are registers 0 and 1, a
/// register that is data and mask, and two others.
const INSTRUCTIONS: [&[u8]; 6] = [
    &[0x0F, 0xF7, 0xC1],       // maskmovq mm0, mm1
    &[0x0F, 0xF7, 0xDB],       // maskmovq mm3, mm3
    &[0x66, 0x0F, 0xF7, 0xC1], // maskmovdqu xmm0, xmm1
    &[0x66, 0x0F, 0xF7, 0xD6], // maskmovdqu xmm2, xmm6
    &[0xC5, 0xF9, 0xF7, 0xC1], // vmaskmovdqu xmm0, xmm1
    &[0xC5, 0xF9, 0xF7, 0xFF], // vmaskmovdqu xmm7, xmm7
];

/// Instructions with the registers that only 64-bit code has.
const EXTENDED: [&[u8]; 3] = [
    &[0x66, 0x45, 0x0F, 0xF7, 0xD1], // maskmovdqu xmm10, xmm9
    &[0x66, 0x44, 0x0F, 0xF7, 0xD1], // maskmovdqu xmm10, xmm1
    &[0xC4, 0x41, 0x79, 0xF7, 0xD1], // vmaskmovdqu xmm10, xmm9
];

/// An instruction in front that leaves the vector registers in the state of the
/// region, and two that give the region its own.
const LEADS: [&[u8]; 3] = [
    &[0xF8],                   // clc
    &[0x66, 0x0F, 0xEF, 0xED], // pxor xmm5, xmm5
    &[0xC5, 0xD5, 0xFE, 0xED], // vpaddd ymm5, ymm5, ymm5
];

/// Mask bytes, of which only bit 7 counts.
fn masks(random: &mut Random) -> [[u64; 2]; 7] {
    let sparse = [random.next(), random.next()];
    [
        [0x7F7F_7F7F_7F7F_7F7F, 0x7F7F_7F7F_7F7F_7F7F],
        [u64::MAX, u64::MAX],
        [0x0000_0080_8080_8080, 0],
        [0x8080_8080_8080_8080, 0x0000_0000_0000_0080],
        [0x8000_0000_0000_0000, 0x8000_0000_0000_0000],
        sparse,
        [!sparse[0], !sparse[1]],
    ]
}

/// One form of an instruction with its operand.
struct Case {
    mode: Mode,
    lead: &'static [u8],
    insn: Vec<u8>,
    /// Segment override of the operand.
    segment: Option<u8>,
    /// Base of the segment of the operand. The others have a different one.
    base: u64,
    rdi: u64,
    /// Linear addresses of the first byte and, if the offset wraps, of the one at
    /// offset 0.
    operand: [u64; 2],
}

impl Case {
    fn code(&self) -> Vec<u8> {
        [self.lead, &self.insn, &[0xF4]].concat()
    }

    /// Set everything but the code.
    fn prepare(&self, machine: &mut Machine, pc: u64, data: [u64; 2], mask: [u64; 2]) {
        machine.reset_cpu();
        self.set_bases(machine);
        let mut random = Random(pc ^ mask[0]);
        let regs = &mut machine.cpu.regs;
        regs.rip = pc;
        regs.rdi = self.rdi;
        regs.rflags |= random.next() & 0x8D5;
        let [data_register, mask_register] = self.registers();
        for (register, value) in [(data_register, data), (mask_register, mask)] {
            regs.xmm[register] = value;
            if register < 8 {
                regs.mm[register] = value[0];
            }
        }
        for (start, len) in self.windows() {
            let bytes: Vec<u8> = (0..len).map(|_| random.next() as u8).collect();
            machine
                .memory
                .write_slice(&bytes, GuestAddress(start))
                .unwrap();
        }
    }

    fn set_bases(&self, machine: &mut Machine) {
        let sregs = &mut machine.cpu.sregs;
        let other = if self.base == 0 { 0 } else { self.base ^ 0x40 };
        for segment in [
            &mut sregs.ds,
            &mut sregs.es,
            &mut sregs.ss,
            &mut sregs.fs,
            &mut sregs.gs,
        ] {
            segment.base = other;
        }
        let segment = match self.segment {
            None => &mut sregs.ds,
            Some(0x26) => &mut sregs.es,
            Some(0x36) => &mut sregs.ss,
            Some(0x64) => &mut sregs.fs,
            Some(0x65) => &mut sregs.gs,
            Some(prefix) => panic!("segment override {prefix:#x}"),
        };
        segment.base = self.base;
    }

    /// Numbers of the data and mask registers.
    fn registers(&self) -> [usize; 2] {
        let [.., front, 0xF7, modrm] = *self.insn else {
            panic!("not a masked byte store");
        };
        let (mut data, mut mask) = (usize::from(modrm >> 3 & 7), usize::from(modrm & 7));
        match *self.insn {
            [.., rex, 0x0F, 0xF7, _] if rex & 0xF0 == 0x40 => {
                data |= usize::from(rex >> 2 & 1) << 3;
                mask |= usize::from(rex & 1) << 3;
            }
            [.., 0xC4, map, _, 0xF7, _] => {
                data |= usize::from(!map >> 7) << 3;
                mask |= usize::from(!map >> 5 & 1) << 3;
            }
            _ => assert!(matches!(front, 0x0F | 0xF9)),
        }
        [data, mask]
    }

    /// RAM around the two parts of the operand.
    fn windows(&self) -> [(u64, usize); 2] {
        self.operand.map(|address| {
            let start = address.saturating_sub(0x20);
            let end = (address + 0x30).min(LIMIT);
            if start < end {
                (start, (end - start) as usize)
            } else {
                (0x500, 0)
            }
        })
    }
}

/// Bases and offsets for an address size of `bits`. `has_base` says whether the
/// segment of the operand can have a base.
fn operands(mode: Mode, bits: u32, has_base: bool, random: &mut Random) -> Vec<(u64, u64)> {
    let data = mode.data();
    let last = u64::MAX >> (64 - bits);
    // In a page, up to its end, over it, and behind the end of RAM.
    let targets = [
        data + 0x120,
        data + 0xFF0,
        data + 0xFF8,
        data + 0xFFB,
        LIMIT - 16,
        LIMIT - 5,
    ];
    let mut operands = Vec::new();
    for target in targets {
        if has_base {
            let offset = random.next() & 0x7FFF;
            operands.push((target - offset, offset));
        } else if target <= last {
            operands.push((0, target));
        }
    }
    if bits < 64 && has_base {
        // Offset 0 and the end of the offsets are in RAM, or only one of them.
        let wrapped = last - 4;
        operands.push((data + 0x200, wrapped));
        operands.push(((data + 0x200).wrapping_sub(last + 1), wrapped));
    } else if bits < 64 && mode != Mode::Long {
        operands.push((0, last - 4));
    }
    operands
}

fn cases(mode: Mode, random: &mut Random) -> Vec<Case> {
    let is_long = mode == Mode::Long;
    let overrides: &[Option<u8>] = if is_long {
        &[None, Some(0x64), Some(0x65)]
    } else {
        &[None, Some(0x26), Some(0x36), Some(0x64), Some(0x65)]
    };
    let sizes: [u32; 2] = match mode {
        Mode::Long => [64, 32],
        Mode::Protected32 => [32, 16],
        Mode::Real16 | Mode::Virtual8086 => [16, 32],
    };
    let mut instructions = INSTRUCTIONS.to_vec();
    let mut leads = LEADS.to_vec();
    if is_long {
        instructions.extend(EXTENDED);
    }
    if mode.is_16_bit() {
        // Real-address and virtual-8086 mode have no VEX prefix.
        for list in [&mut instructions, &mut leads] {
            list.retain(|insn| insn[0] != 0xC5);
        }
    }
    let mut cases = Vec::new();
    for insn in instructions {
        for &segment in overrides {
            for (is_overridden, bits) in sizes.into_iter().enumerate() {
                let mut prefixes = Vec::from_iter(segment);
                if is_overridden == 1 {
                    prefixes.push(0x67);
                }
                let insn = [&prefixes, insn].concat();
                for has_base in [false, true] {
                    if has_base && is_long && segment.is_none() {
                        continue;
                    }
                    for (base, offset) in operands(mode, bits, has_base, random) {
                        // Bits above the address size do not take part.
                        let junk = if bits == 64 { 0 } else { random.next() << bits };
                        // Registers, bases and linear addresses.
                        let width = if is_long { u64::MAX } else { u32::MAX.into() };
                        let first = base.wrapping_add(offset) & width;
                        let wraps = offset > (u64::MAX >> (64 - bits)) - 15;
                        let last = if wraps { base & width } else { first };
                        cases.push(Case {
                            mode,
                            lead: leads[random.next() as usize % leads.len()],
                            insn: insn.clone(),
                            segment,
                            base: base & width,
                            rdi: (junk | offset) & width,
                            operand: [first, last],
                        });
                    }
                }
            }
        }
    }
    cases
}

/// Run the instruction in native code and in the interpreter. Returns whether
/// native code completed it at least once.
fn compare(native: &mut Machine, direct: &mut Machine, case: &Case, random: &mut Random) -> bool {
    let code = case.code();
    let start = native.load(&code);
    assert_eq!(direct.load(&code), start);
    case.set_bases(native);
    let name = format!(
        "{} {code:02x?} base={:#x} rdi={:#x}",
        case.mode.name(),
        case.base,
        case.rdi
    );
    let region = native
        .cpu
        .jit_compile_region_with_options(true, true, None)
        .unwrap()
        .unwrap_or_else(|| panic!("{name}: region"));
    let pc = start + case.lead.len() as u64;
    if cfg!(target_arch = "x86_64") {
        let class = region.profile.class_at(pc);
        assert_eq!(class, Some(InsnClass::Native), "{name}");
    }

    let next = pc + case.insn.len() as u64;
    let mut completed = false;
    for mask in masks(random) {
        let data = [random.next(), random.next()];
        // The first run can miss in the inline TLB.
        for run in 0..2 {
            let what = format!("{name} mask={mask:x?} run={run}");
            case.prepare(native, start, data, mask);
            case.prepare(direct, start, data, mask);
            let before = native.cpu.insn_count;
            native.cpu.jit_run_region(&region);
            let retired = native.cpu.insn_count - before;
            completed |= native.cpu.regs.rip == next;
            for _ in 0..retired {
                assert!(matches!(direct.cpu.step(), Ok(None)), "{what}");
            }
            // The interpreter executes an instruction that native code refused.
            let mut ends = [String::new(), String::new()];
            if native.cpu.regs.rip == pc {
                for (machine, end) in [&mut *native, &mut *direct].into_iter().zip(&mut ends) {
                    *end = format!("{:?}", machine.cpu.step());
                    machine.cpu.drain_smc();
                }
            }
            assert_eq!(ends[0], ends[1], "{what}");
            let found = differences(native, direct, 0, &case.windows());
            assert!(found.is_empty(), "{what}: {found:#?}");
        }
    }
    completed
}

fn compare_mode(mode: Mode) {
    println!("seed={SEED:#x}");
    let mut random = Random(SEED ^ mode.data());
    let mut native = Machine::new(mode);
    let mut direct = Machine::new(mode);
    let cases = cases(mode, &mut random);
    let mut completed = 0;
    for case in &cases {
        completed += usize::from(compare(&mut native, &mut direct, case, &mut random));
    }
    println!(
        "[masked bytes] {} cases={} completed={completed}",
        mode.name(),
        cases.len()
    );
    // Without a selected byte outside of RAM, every case completes.
    assert_eq!(completed, cases.len());
}

#[test]
fn masked_byte_stores_of_64_bit_code_match_the_interpreter() {
    compare_mode(Mode::Long);
}

#[test]
fn masked_byte_stores_of_32_bit_code_match_the_interpreter() {
    compare_mode(Mode::Protected32);
}

#[test]
fn masked_byte_stores_of_16_bit_code_match_the_interpreter() {
    compare_mode(Mode::Real16);
    compare_mode(Mode::Virtual8086);
}
