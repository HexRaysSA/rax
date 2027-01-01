//! Generated programs in A32 and T32 code below a kernel that changes what they may do,
//! compared with the interpreter.
//!
//! The programs are those of the regions of AArch32 CPUs, with system instructions and
//! `SVC` in random places. The kernel is A64 code. Before it returns to the instruction
//! after the one that took the exception, it maps pages in another way, changes the
//! address space, the code or the traps, or gives the program another state. In some
//! cases EL2 takes a part of the exceptions. A timer interrupts most programs.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::aarch32::jit::tests::Programs;
use crate::aarch64::jit::tests::regions::encodings::setting;
use crate::aarch64::jit::tests::walker::Random;
use rax_model_arm::aarch64::aarch32_state::Aarch32Pstate;
use rax_model_arm::aarch64::control::hcr;
use rax_model_arm::common::cpu::CpuExit;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

/// Programs per run, unless `RAX_A64_JIT_PROGRAMS` is set. Fewer do not meet every kind of
/// exception.
const PROGRAMS: u64 = 240;
/// Calls of the dispatcher for one program.
const CALLS: usize = 120;

/// Where EL1 sees the level 3 table of the first address space.
const TABLES: u64 = UNMAPPED;
/// Kernel code: the changes that the handler of EL1 can make, and what it does then.
const CHANGES: u64 = 0xb000;
const CHANGE_SIZE: u64 = 0x100;
const CHANGE_COUNT: u64 = 8;
const RETURN: u64 = CHANGES + CHANGE_COUNT * CHANGE_SIZE;
/// The vectors of EL2.
const HYPERVISOR: u64 = 0xc000;

/// Where EL1 can write to the two pages of the code.
const CODE_ALIAS: u64 = 0xd000;

/// Roots of the tables of two address spaces with the ASIDs 1 and 2.
const FIRST_TABLES: u64 = 0x1_0000;
const SECOND_TABLES: u64 = 0x6_8000;
const ASID: u32 = 48;
/// A physical page with a program that starts in the first page of the code.
const OTHER_PROGRAM: u64 = 0x6_c000;
/// Physical pages that the kernel maps instead of others.
const OTHER_PAGES: [u64; 2] = [0x6_d000, 0x6_e000];

/// `SCTLR_EL1` bits for AArch32 state at EL0: A, CP15BEN, ITD, SED, nTWI and nTWE.
const PROGRAM_CONTROLS: [u64; 6] = [1 << 1, 1 << 5, 1 << 7, 1 << 8, 1 << 16, 1 << 18];
/// `CPACR_EL1.FPEN`.
const FLOATING_POINT: u64 = 3 << 20;
/// `FPCR`: AHP, DN, FZ, RMode and FZ16. The second element has the trap enables as well.
const FP_CONTROLS: [u64; 2] = [0x07c8_0000, 0x07c8_9f00];
/// `FPSR`: the flags of AArch32 comparisons and the cumulative exceptions.
const FP_STATUS: u64 = 0xf800_009f;
/// `CNTKCTL_EL1`: EL0PCTEN, EL0VCTEN, EL0VTEN and EL0PTEN.
const TIMERS: u64 = 1 << 9 | 1 << 8 | 0b11;
/// `MDSCR_EL1.TDCC`.
const DEBUG_CHANNEL: u64 = 1 << 12;
/// The fields of the saved state that a handler may change: NZCV, Q, GE and E.
const FLAGS: u64 = 0xf80f_0200;
/// The IT state and IL.
const NOT_KEPT: u64 = 0x0610_fc00;

/// Descriptor of a page with Device memory, whose attributes are in `MAIR_EL1[15:8]`.
const DEVICE: u64 = 1 << 2;

const ISB: u32 = 0xd503_3fdf;
const DSB: u32 = 0xd503_3b9f;
/// `MSR` and `MRS` with the encoding of a register.
const MSR: u32 = 0xd500_0000;
const MRS: u32 = 0xd520_0000;
const SCTLR: u32 = 0x18_1000;
const CPACR: u32 = 0x18_1040;
const TTBR0: u32 = 0x18_2000;
const CNTKCTL: u32 = 0x18_e100;
const MDSCR: u32 = 0x10_0240;
const TPIDRRO: u32 = 0x1b_d060;
const TPIDR: u32 = 0x1b_d040;
const TPIDR_EL1: u32 = 0x18_d080;
const FPCR: u32 = 0x1b_4400;
const CNTP_CVAL: u32 = 0x1b_e240;
const CNTPCT: u32 = 0x1b_e020;

/// `ELR_ELx`, `SPSR_ELx` and `ESR_ELx`.
const LINK: [u32; 2] = [0x18_4020, 0x1c_4020];
const SAVED_STATE: [u32; 2] = [0x18_4000, 0x1c_4000];
const SYNDROME: [u32; 2] = [0x18_5200, 0x1c_5200];

/// Loads the constant `value` into `register`.
fn constant(register: u32, value: u64) -> Vec<u32> {
    let halfword = |index: u32| (value >> (16 * index)) as u32 & 0xffff;
    (0..4)
        .map(|index| {
            // MOVZ for the first halfword, MOVK for the others.
            let opcode = if index == 0 { 0xd280_0000 } else { 0xf280_0000 };
            opcode | index << 21 | halfword(index) << 5 | register
        })
        .collect()
}

/// Inverts the bits `mask` of the system register `encoding`.
fn invert(encoding: u32, mask: u64) -> Vec<u32> {
    let mut words = constant(17, mask);
    words.extend([
        MRS | encoding | 15,
        0xca11_01ef, // eor x15, x15, x17
        MSR | encoding | 15,
        ISB,
    ]);
    words
}

/// Stores the doubleword `value` at `address`.
fn store(address: u64, value: u64) -> Vec<u32> {
    let mut words = constant(16, address);
    words.extend(constant(17, value));
    words.push(0xf900_0211); // str x17, [x16]
    words
}

/// A subset of `bits` that has at least one of them.
fn subset(random: &mut Random, bits: &[u64]) -> u64 {
    let first = random.pick(bits);
    let others = bits.iter().filter(|_| random.below(3) == 0);
    others.fold(first, |mask, bit| mask | bit)
}

/// System instructions and hints with all their coprocessor registers. The first list
/// has A32 words for all conditions and the second one those that have only one. T32
/// has the coprocessor instructions of both lists with two halfwords.
const CONDITIONAL_A32: [u32; 32] = [
    0xef00_0000, // svc #0
    0xef00_0001, // svc #1
    0xef00_0002, // svc #2
    0xef00_0003, // svc #3
    0xee1d_6f70, // mrc p15, 0, r6, c13, c0, 3
    0xee0d_6f70, // mcr p15, 0, r6, c13, c0, 3
    0xee1d_5f50, // mrc p15, 0, r5, c13, c0, 2
    0xee1d_5f90, // mrc p15, 0, r5, c13, c0, 4
    0xec51_0f1e, // mrrc p15, 1, r0, r1, c14
    0xec53_2f0e, // mrrc p15, 0, r2, r3, c14
    0xec47_6f2e, // mcrr p15, 2, r6, r7, c14
    0xee1e_4f10, // mrc p15, 0, r4, c14, c0, 0
    0xee1e_5f32, // mrc p15, 0, r5, c14, c2, 1
    0xee0e_5f33, // mcr p15, 0, r5, c14, c3, 1
    0xee07_0fba, // mcr p15, 0, r0, c7, c10, 5
    0xee07_0f9a, // mcr p15, 0, r0, c7, c10, 4
    0xee07_0f95, // mcr p15, 0, r0, c7, c5, 4
    0xee10_0f10, // mrc p15, 0, r0, c0, c0, 0
    0xee01_0f10, // mcr p15, 0, r0, c1, c0, 0
    0xee19_0f1d, // mrc p15, 0, r0, c9, c13, 0
    0xee10_1e11, // mrc p14, 0, r1, c0, c1, 0
    0xed88_5e00, // stc p14, c5, [r8]
    0xeef1_0a10, // vmrs r0, fpscr
    0xeee1_0a10, // vmsr fpscr, r0
    0xeef8_0a10, // vmrs r0, fpexc
    0xeef7_0a10, // vmrs r0, mvfr0
    0xe7f0_00f0, // udf #0
    0xe320_f003, // wfi
    0xe320_f002, // wfe
    0xe320_f004, // sev
    0xe320_f001, // yield
    0xe160_0070, // smc #0
];
const UNCONDITIONAL_A32: [u32; 12] = [
    0xf57f_f05b, // dmb ish
    0xf57f_f04b, // dsb ish
    0xf57f_f06f, // isb
    0xf57f_f01f, // clrex
    0xf101_0200, // setend be
    0xf101_0000, // setend le
    0xf102_0013, // cps #0x13
    0xf8bd_0a00, // rfeia sp!
    0xf8cd_0510, // srsia sp, #0x10
    0xe120_0070, // bkpt #0
    0xe8d8_0003, // ldmia r8, {r0, r1}^
    0xe109_0091, // swp r0, r1, [r9]
];
const T32: [u32; 23] = [
    0xdf00_bf00, // svc #0; nop
    0xdf01_bf00, // svc #1; nop
    0xdf02_bf00, // svc #2; nop
    0xdf03_bf00, // svc #3; nop
    0xde00_bf00, // udf #0; nop
    0xbe00_bf00, // bkpt #0; nop
    0xbf30_bf00, // wfi; nop
    0xbf20_bf40, // wfe; sev
    0xbf10_bf00, // yield; nop
    0xb650_bf00, // setend le; nop
    0xb658_bf00, // setend be; nop
    0xb672_b662, // cpsid i; cpsie i
    0xbf0a_df00, // itet eq; svceq #0
    0xf3bf_8f5b, // dmb ish
    0xf3bf_8f4b, // dsb ish
    0xf3bf_8f6f, // isb
    0xf3bf_8f2f, // clrex
    0xf3de_8f00, // eret
    0xf7f0_8000, // smc #0
    0xf7e0_8000, // hvc #0
    0xf7f0_a000, // udf.w #0
    0xe8bd_c000, // rfeia sp!
    0xf3ef_8000, // mrs r0, cpsr
];

/// Puts system instructions at a few places of `program`.
fn add_system_instructions(random: &mut Random, program: &mut [u8], thumb: bool) {
    for _ in 0..4 + random.below(8) {
        let step = if thumb { 2 } else { 4 };
        let offset = step * random.below(program.len() as u64 / step - 1);
        let place = &mut program[offset as usize..][..4];
        let is_coprocessor = |word: u32| matches!(word >> 24, 0xec..=0xee);
        let bytes = if thumb {
            let word = if random.below(2) == 0 {
                random.pick(&T32)
            } else {
                let words = CONDITIONAL_A32.into_iter();
                let words: Vec<_> = words.filter(|&word| is_coprocessor(word)).collect();
                random.pick(&words)
            };
            word.rotate_left(16).to_le_bytes()
        } else if random.below(4) == 0 {
            random.pick(&UNCONDITIONAL_A32).to_le_bytes()
        } else {
            let condition = if random.below(4) == 0 {
                random.below(15) as u32
            } else {
                14
            };
            let word = random.pick(&CONDITIONAL_A32);
            (word & 0x0fff_ffff | condition << 28).to_le_bytes()
        };
        place.copy_from_slice(&bytes);
    }
}

/// The virtual page `number` of the program's RAM.
fn page(number: u64) -> u64 {
    u64::from(Programs::RAM.0) + 0x1000 * number
}

/// A page with code or data that all its stores reach, which the kernel can share or
/// keep for itself.
const PRIVATE: u64 = PAGE | NOT_GLOBAL;

struct Case {
    thumb: bool,
    seed: u64,
    /// What each part of the kernel changes.
    changes: Vec<Vec<u32>>,
    program: Vec<u8>,
    other_program: Vec<u8>,
}

impl Case {
    fn new(seed: u64) -> Self {
        let random = &mut Random(seed);
        let programs = &mut Programs::new(seed ^ 0x32);
        let thumb = random.below(2) == 0;
        let [program, other_program] = [(); 2].map(|()| {
            let mut program = programs.program(thumb);
            add_system_instructions(random, &mut program, thumb);
            program.resize(Programs::SPACE.1 as usize, 0);
            program
        });
        let changes = (0..CHANGE_COUNT).map(|_| Self::change(random, thumb));
        Case {
            thumb,
            seed,
            changes: changes.collect(),
            program,
            other_program,
        }
    }

    /// `SPSR_EL1` at the start of the program.
    fn state(&self) -> u64 {
        if self.thumb { super::T32 } else { A32 }
    }

    /// The A64 code for one change.
    fn change(random: &mut Random, thumb: bool) -> Vec<u32> {
        let mut words = match random.below(15) {
            0 | 1 => Vec::new(),
            2 | 3 => Self::mapping(random),
            4 => invert(TTBR0, 1 << ASID | 2 << ASID | FIRST_TABLES ^ SECOND_TABLES),
            5 => invert(SCTLR, subset(random, &PROGRAM_CONTROLS)),
            6 => invert(CPACR, random.pick(&[1 << 20, 1 << 21, FLOATING_POINT])),
            7 => {
                let mut words = invert(CNTKCTL, random.next() & TIMERS);
                words.extend(invert(MDSCR, DEBUG_CHANNEL));
                words
            }
            8 | 9 => Self::new_code(random, thumb),
            10 | 11 => {
                let mut words = invert(SAVED_STATE[0], random.next() & FLAGS);
                if random.below(2) == 0 {
                    words.extend(invert(SAVED_STATE[0], 1 << 20)); // IL
                }
                words
            }
            12 => vec![MRS | CNTPCT | 15, MSR | TPIDRRO | 15, MSR | TPIDR | 17],
            13 => {
                // The kernel may use the register only while it has access to it.
                let mut words = vec![MRS | CPACR | 18];
                words.extend(constant(19, FLOATING_POINT));
                words.extend([MSR | CPACR | 19, ISB]);
                words.extend(invert(FPCR, random.next() & random.pick(&FP_CONTROLS)));
                words.extend([MSR | CPACR | 18, ISB]);
                words
            }
            _ => invert(LINK[0], random.pick(&[2, 4, 1, 8])),
        };
        // B to the common part.
        assert!((words.len() as u64) < CHANGE_SIZE / 4);
        words.push(0);
        words
    }

    /// Maps a page of the program in another way.
    fn mapping(random: &mut Random) -> Vec<u32> {
        let number = random.pick(&[1, 3, 3, 4]);
        let page = page(number);
        let own = PHYSICAL + page;
        let target = random.pick(&[own, own, OTHER_PAGES[0], OTHER_PAGES[1]]);
        let kind = random.pick(&[READ_WRITE, READ_WRITE, READ_ONLY, KERNEL_READ_WRITE]);
        let descriptor = match random.below(6) {
            0 => 0,
            1 => target | PRIVATE | kind | DEVICE,
            _ => target | PRIVATE | kind,
        };
        let mut words = store(TABLES + (page >> 12) * 8, descriptor);
        // Bits 63:48 hold the ASID.
        words.extend(constant(15, 1 << ASID | page >> 12));
        words.extend([
            DSB,
            random.pick(&[
                0xd508_871f, // tlbi vmalle1
                0xd508_831f, // tlbi vmalle1is
                0xd508_872f, // tlbi vae1, x15
                0xd508_836f, // tlbi vaae1is, x15
                0xd508_87af, // tlbi vale1, x15
                0xd508_874f, // tlbi aside1, x15
            ]),
            DSB,
            ISB,
        ]);
        words
    }

    /// Replaces an instruction of the program.
    fn new_code(random: &mut Random, thumb: bool) -> Vec<u32> {
        let (start, size) = Programs::SPACE;
        let offset = u64::from(start) - page(0) + 4 * random.below(u64::from(size) / 4);
        let address = CODE_ALIAS + offset;
        let instruction: u32 = match (random.below(3), thumb) {
            (0, false) => 0xe290_0001, // adds r0, r0, #1
            (1, false) => 0xef00_0002, // svc #2
            (_, false) => 0xe320_f000, // nop
            (0, true) => 0x3101_3001,  // adds r0, #1; adds r1, #1
            (1, true) => 0xdf02_4048,  // eors r0, r1; svc #2
            (_, true) => 0xbf00_bf00,  // nop; nop
        };
        let mut words = constant(16, address);
        words.extend(constant(17, instruction.into()));
        words.extend([
            0xb900_0211, // str w17, [x16]
            0xd50b_7b30, // dc cvau, x16
            DSB,
            random.pick(&[
                0xd50b_7530, // ic ivau, x16
                0xd508_751f, // ic iallu
            ]),
            DSB,
            ISB,
        ]);
        words
    }

    /// What a handler of `level` does in the end. An abort of the instruction itself
    /// starts the program again, and other exceptions but `SVC` skip it.
    fn return_path(&self, level: usize) -> Vec<u32> {
        let [link, state, syndrome] = [LINK, SAVED_STATE, SYNDROME].map(|names| names[level - 1]);
        let mut restart = constant(16, Programs::SPACE.0.into());
        restart.extend(constant(17, self.state()));
        let mut words = vec![
            MRS | syndrome | 15,
            MRS | link | 16,
            MRS | state | 17,
            0xd35a_fdf2, // lsr x18, x15, #26
            0xf100_465f, // cmp x18, #0x11
            0x5400_0000, // b.eq to ERET
            0xd359_65f3, // ubfx x19, x15, #25, #1: IL
            0x8b13_0610, // add x16, x16, x19, lsl #1
            0x9100_0a10, // add x16, x16, #2
            0xd35c_fdf3, // lsr x19, x15, #28
            0xf100_227f, // cmp x19, #8: an abort of the instruction or a wrong PC
        ];
        words.push(0x5400_0001 | (restart.len() as u32 + 1) << 5); // b.ne over the restart
        words.extend(restart);
        words.extend(constant(18, !NOT_KEPT));
        words.extend([
            0x8a12_0231, // and x17, x17, x18
            MSR | link | 16,
            MSR | state | 17,
        ]);
        words[5] |= (words.len() as u32 - 5) << 5;
        words.push(ERET);
        assert!(words.len() <= 32);
        words
    }

    fn write_kernel(&self, cpu: &mut AArch64Cpu, interval: u64) {
        let mut write = |address: u64, words: &[u32]| {
            for (index, word) in words.iter().enumerate() {
                let address = PHYSICAL + address + 4 * index as u64;
                cpu.memory.write_u32(address, *word).unwrap();
            }
        };
        // B to an instruction `distance` bytes away.
        let branch = |distance: u64| 0x1400_0000 | (distance >> 2) as u32 & 0x03ff_ffff;
        let vectors = [
            // The exceptions make the changes in turn.
            MRS | TPIDR_EL1 | 16,
            0x9100_0610, // add x16, x16, #1
            MSR | TPIDR_EL1 | 16,
            0x9240_0a10, // and x16, x16, #7
            0xd280_0011 | (CHANGES as u32) << 5,
            0x8b10_2231, // add x17, x17, x16, lsl #8
            0xd61f_0220, // br x17
        ];
        write(VECTORS + FROM_LOWER, &vectors);
        for (index, change) in self.changes.iter().enumerate() {
            let start = CHANGES + CHANGE_SIZE * index as u64;
            write(start, change);
            let last = start + 4 * (change.len() as u64 - 1);
            write(last, &[branch(RETURN - last)]);
        }
        write(RETURN, &self.return_path(1));
        write(HYPERVISOR + FROM_LOWER, &self.return_path(2));

        let mut next_deadline = constant(16, interval);
        next_deadline.extend([
            MRS | CNTPCT | 15,
            0x8b10_01ef, // add x15, x15, x16
            MSR | CNTP_CVAL | 15,
            ERET,
        ]);
        for table in [VECTORS, HYPERVISOR] {
            write(table + vector_offsets::LOWER_EL_A32_IRQ, &next_deadline);
        }
    }

    fn write_tables(cpu: &mut AArch64Cpu) {
        let memory = cpu.memory.as_mut();
        map_page(memory, TABLES, LEVEL3_TABLE | PAGE | KERNEL_READ_WRITE);
        for address in [CHANGES, HYPERVISOR] {
            map_page(memory, address, (PHYSICAL + address) | PAGE | READ_ONLY);
        }
        for number in 0..2 {
            let alias = CODE_ALIAS + 0x1000 * number;
            let target = PHYSICAL + page(number);
            map_page(memory, alias, target | PAGE | KERNEL_READ_WRITE);
        }
        for number in 0..8 {
            let attributes = match number {
                2 => PAGE | READ_WRITE,
                5 => PRIVATE | READ_WRITE | DEVICE,
                7 => PRIVATE | READ_ONLY,
                _ => PRIVATE | READ_WRITE,
            };
            map_page(memory, page(number), (PHYSICAL + page(number)) | attributes);
        }
        let [level1, level2, level3] = [1, 2, 3].map(|level| SECOND_TABLES + 0x1000 * level);
        for (address, next) in [(SECOND_TABLES, level1), (level1, level2), (level2, level3)] {
            memory.write_u64(address, next | 0b11).unwrap();
        }
        for entry in (0..0x1000).step_by(8) {
            let descriptor = memory.read_u64(LEVEL3_TABLE + entry).unwrap();
            memory.write_u64(level3 + entry, descriptor).unwrap();
        }
        for (number, target) in [(1, OTHER_PROGRAM), (4, OTHER_PAGES[0]), (6, OTHER_PAGES[1])] {
            let entry = level3 + (page(number) >> 12) * 8;
            memory
                .write_u64(entry, target | PRIVATE | READ_WRITE)
                .unwrap();
        }
    }

    fn cpu(&self, jit: bool) -> AArch64Cpu {
        let random = &mut Random(self.seed ^ 0x1e7e1);
        let mut cpu = Setup::at(1).cpu(&[ERET], jit);
        Self::write_tables(&mut cpu);
        let interval = 40 + random.below(400);
        self.write_kernel(&mut cpu, interval * AArch64Cpu::TIMER_TICKS_PER_INSN);
        let (start, _) = Programs::SPACE;
        let start = u64::from(start);
        let second_page = (page(1) - start) as usize;
        let fill: Vec<u8> = (0..0x6000).map(|_| random.next() as u8).collect();
        let memory = &mut cpu.memory;
        memory.write(PHYSICAL + page(2), &fill).unwrap();
        for target in OTHER_PAGES {
            memory.write(target, &fill[0x123..0x1123]).unwrap();
        }
        memory.write(PHYSICAL + start, &self.program).unwrap();
        let rest = &self.other_program[second_page..];
        memory.write(OTHER_PROGRAM, rest).unwrap();

        let registers = &mut cpu.sysregs;
        // The second kind of memory is Device-nGnRE.
        registers.el1.mair = 0x04ff;
        registers.el1.ttbr0 = 1 << ASID | FIRST_TABLES;
        registers.el1.sctlr |= random.pick(&[0, 1 << 5, 1 << 5 | 1 << 16 | 1 << 18]);
        registers.el1.cpacr = random.pick(&[FLOATING_POINT, FLOATING_POINT, 0]);
        registers.cntkctl_el1 = random.next() & TIMERS;
        let el1 = registers.el1.clone();
        registers.el2.sctlr = el1.sctlr;
        registers.el2.ttbr0 = el1.ttbr0;
        registers.el2.tcr = 16 | 5 << 16;
        registers.el2.mair = el1.mair;
        registers.el2.vbar = HYPERVISOR;
        registers.hcr_el2 = hcr::RW;
        if random.below(3) == 0 {
            let traps = [hcr::TWI, hcr::TWE, hcr::TID0, hcr::TID3, hcr::TGE];
            registers.hcr_el2 |= subset(random, &traps);
            registers.write_hstr(random.next() as u32 & random.next() as u32 & 0xa800);
            // CPTR_EL2.TFP, which would also trap the kernel.
            let cptr_el2 = Aarch64SysRegEncoding::new(3, 4, 1, 1, 2);
            let kernel_needs_it = || self.changes.concat().contains(&(MSR | FPCR | 15));
            let trap = match random.below(3) {
                0 if !kernel_needs_it() => 1 << 10,
                _ => 0,
            };
            registers
                .impl_defined
                .insert(cptr_el2.encode(), trap | 0x33ff & !(1 << 10));
        }
        if random.below(2) == 0 {
            // MVFR0_EL1.FPTrap: the CPU has the trap enables.
            let identification = cpu.sysregs.aarch32_fp_ids()[0] | 1 << 12;
            let mvfr0 = Aarch64SysRegEncoding::new(3, 0, 0, 3, 0);
            let registers = &mut cpu.sysregs.impl_defined;
            registers.insert(mvfr0.encode(), identification.into());
        }
        if random.below(2) == 0 {
            cpu.set_fpcr_value((random.next() & random.pick(&FP_CONTROLS)) as u32);
            cpu.set_fpsr_value((random.next() & FP_STATUS) as u32);
            cpu.v[..16].fill_with(|| u128::from(random.next()) << 64 | u128::from(random.next()));
        }
        cpu.config.initial_el = 3;
        // The timer interrupts the CPU without an interrupt controller.
        cpu.gic = None;
        cpu.sysregs.cntp_ctl_el0 = random.pick(&[0, 1, 1, 1]);
        cpu.sysregs.cntp_cval_el0 = random.below(600) * AArch64Cpu::TIMER_TICKS_PER_INSN;
        cpu.sp_el = [STACK + 0x400, STACK + 0x800, 0, 0];
        // The return to the program enables the interrupts.
        cpu.daif = 0xf;
        cpu.sysregs.el1.elr = start;
        cpu.sysregs.el1.spsr = self.state();
        cpu.update_mmu_config();
        cpu.clear_jit_cache();
        cpu
    }
}

/// What the programs have done.
#[derive(Default)]
struct Coverage {
    executed: u64,
    /// Exceptions by their class at EL1 and EL2.
    exceptions: BTreeMap<u64, u64>,
    compat: crate::aarch32::jit::RegionStats,
}

/// Parts of the state that only the debugger of an embedder sees.
const HIDDEN: [&str; 8] = [
    "pc_ring",
    "pc_ring_idx",
    "execution",
    "last_fault_level",
    "tbi_tag",
    "fault_log_budget",
    "last_instruction_size",
    "instruction_guarded",
];

/// The whole state of the CPU. Each level of the structure has an indentation of four
/// spaces.
fn state_text(cpu: &AArch64Cpu) -> String {
    let checkpoint = crate::aarch64::cpu::CoreCheckpoint::capture(cpu).unwrap();
    format!("{checkpoint:#x?}")
}

/// Whether two texts differ only in the parts that are hidden.
fn has_same_state(text: &str, other: &str) -> bool {
    let mut is_hidden = false;
    let has_same_lines = text.lines().zip(other.lines()).all(|(line, other)| {
        let part = line.strip_prefix("    ").unwrap_or(" ");
        if !part.starts_with(' ') {
            is_hidden = part
                .split_once(':')
                .is_some_and(|(name, _)| HIDDEN.contains(&name));
        }
        is_hidden || line == other
    });
    has_same_lines && text.lines().count() == other.lines().count()
}

/// The parts of the state of `cpu`, whose text is `text`, by their names.
fn state(cpu: &AArch64Cpu, text: &str) -> BTreeMap<String, String> {
    let mut state = BTreeMap::new();
    let mut path: Vec<&str> = Vec::new();
    for line in text.lines() {
        let content = line.trim_start();
        path.truncate((line.len() - content.len()) / 4);
        let (name, value) = content.split_once(": ").unwrap_or(("", content));
        path.push(name);
        let value_of_path: &mut String = state.entry(path.join(".")).or_default();
        value_of_path.push_str(value);
    }
    state.retain(|path, _| {
        let part = path.split('.').nth(1);
        part.is_none_or(|part| !HIDDEN.contains(&part))
    });
    if cpu.aarch32_monitor.address.is_none() {
        // The size of a reservation that has ended.
        state.retain(|path, _| !path.starts_with(".monitor"));
    }
    state
}

/// What differs between the two CPUs, or `None` if nothing does.
fn difference(native: &AArch64Cpu, direct: &AArch64Cpu) -> Option<String> {
    let mut parts = Vec::new();
    let [text, other_text] = [native, direct].map(state_text);
    if !has_same_state(&text, &other_text) {
        let [states, others] = [state(native, &text), state(direct, &other_text)];
        for name in states.keys().chain(others.keys()).collect::<BTreeSet<_>>() {
            let [value, other] = [&states, &others].map(|state| state.get(name));
            if value != other {
                parts.push(format!("{name} {value:?} instead of {other:?}"));
            }
        }
    }
    let [memory, other] = [native, direct].map(|cpu| {
        let mut bytes = vec![0; RAM_BYTES];
        cpu.memory.read(0, &mut bytes).unwrap();
        bytes
    });
    if memory != other {
        let offset = (0..RAM_BYTES).find(|&at| memory[at] != other[at]);
        parts.push(format!("memory at {offset:x?}"));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

fn change_registers(cpu: &mut AArch64Cpu, values: &[u32; 15]) {
    for (register, &value) in values.iter().enumerate() {
        let upper = cpu.x[register] & !u64::from(u32::MAX);
        cpu.set_x(register as u8, upper | u64::from(value));
    }
}

impl Coverage {
    fn add_native_code_of(&mut self, cpu: &AArch64Cpu) {
        let stats = cpu.jit.stats.as_ref().unwrap().compat;
        let sum = &mut self.compat;
        sum.native_instructions += stats.native_instructions;
        sum.interpreted_instructions += stats.interpreted_instructions;
        sum.callouts += stats.callouts;
        sum.accesses += stats.accesses;
        sum.system += stats.system;
        sum.exceptions += stats.exceptions;
        sum.compiled += stats.compiled;
        sum.invalidated += stats.invalidated;
        sum.verified_instructions += stats.verified_instructions;
    }
}

/// Another CPU with the state and the memory of `cpu`, as after a checkpoint.
fn restore(cpu: &mut AArch64Cpu, case: &Case, verify: bool) -> AArch64Cpu {
    let checkpoint = crate::aarch64::cpu::CoreCheckpoint::capture(cpu).unwrap();
    let mut restored = case.cpu(true);
    std::mem::swap(&mut restored.memory, &mut cpu.memory);
    checkpoint.install_in_prepared(&mut restored).unwrap();
    restored.jit_configure_compat(1, verify);
    restored
}

/// Run `case` on both sides. Returns what differs.
fn compare_programs(case: &Case, verify: bool, coverage: &mut Coverage) -> Option<String> {
    let [mut native, mut direct] = [true, false].map(|jit| case.cpu(jit));
    native.jit_configure_compat(1, verify);
    let random = &mut Random(case.seed ^ 0xca11);
    let programs = &mut Programs::new(case.seed ^ 0xca12);
    let (start, size) = Programs::SPACE;
    let space = u64::from(start)..u64::from(start + size);
    let mut failure = None;
    let mut idle_calls = 0;
    for call in 0..CALLS {
        if random.below(CALLS as u64 / 2) == 0 {
            coverage.add_native_code_of(&native);
            native = restore(&mut native, case, verify);
        }
        if native.current_el == 0 {
            let thumb = native.aarch32.is_some_and(|state| state.t);
            let is_lost = !space.contains(&native.pc) || thumb != case.thumb;
            idle_calls = if native.wfi { idle_calls + 1 } else { 0 };
            if is_lost || idle_calls > 2 || random.below(12) == 0 {
                for cpu in [&mut native, &mut direct] {
                    cpu.pc = start.into();
                    cpu.aarch32 = Aarch32Pstate::from_spsr(case.state());
                    cpu.wfi = false;
                }
            }
            if call == 0 || random.below(5) == 0 {
                let values = programs.registers();
                change_registers(&mut native, &values);
                change_registers(&mut direct, &values);
            }
            if random.below(16) == 0 {
                // A device writes to the code.
                let address = PHYSICAL + space.start + 4 * random.below(0x40);
                let code = &case.other_program[random.below(0x20) as usize * 4..][..4];
                for cpu in [&mut native, &mut direct] {
                    cpu.memory.write(address, code).unwrap();
                    cpu.discard_native_code_in(address, 4);
                }
            }
        } else if native.aarch32.is_none() {
            compile_here(&mut native);
            native.jit.next_entry = NextEntry::At(native.pc);
        }
        let from = (native.pc, native.current_el, native.aarch32);
        let budget = random.pick(&[1, 2, 5, 17, 64, 300, 1000]);
        let (outcome, attempts) = native.step_system_accelerated(budget);
        assert!((1..=budget).contains(&attempts), "seed {}", case.seed);
        let mut expected = Ok(CpuExit::Continue);
        for _ in 0..attempts {
            let count = direct.insn_count;
            expected = direct.step_system();
            if direct.insn_count == count && direct.current_el != 0 {
                let class = direct.sysregs.bank(direct.current_el).esr >> 26;
                *coverage.exceptions.entry(class).or_default() += 1;
            }
        }
        coverage.executed += attempts;
        let [outcome, expected] = [&outcome, &expected].map(|exit| format!("{exit:?}"));
        let found = difference(&native, &direct)
            .or_else(|| (outcome != expected).then(|| format!("{outcome} instead of {expected}")));
        if let Some(found) = found {
            let instructions = [&native, &direct].map(|cpu| {
                let last = cpu.sysregs.el1.elr & !3;
                let first = last.saturating_sub(0x40);
                let words = (first..=last).step_by(4).map(|address| {
                    let physical = cpu.translate_address(address, false, false).ok()?;
                    cpu.memory.read_u32(physical).ok()
                });
                let words: Vec<_> = words.map(Option::unwrap_or_default).collect();
                format!("{first:#x}: {words:08x?}")
            });
            failure = Some(format!(
                "call {call} from {from:x?} with a budget of {budget}, \
                 {attempts} instructions, returns to {instructions:?}: {found}"
            ));
            break;
        }
        assert!(!outcome.starts_with("Err"), "seed {}: {outcome}", case.seed);
        // A program can also branch to this address at EL0.
        assert!(
            native.current_el == 0 || native.pc != VECTORS + vector_offsets::CURR_EL_SPX_SYNC,
            "seed {}: the kernel fails with {:#x} at {:#x}",
            case.seed,
            native.sysregs.el1.esr,
            native.sysregs.el1.elr
        );
    }
    coverage.add_native_code_of(&native);
    failure
}

/// Replace the instructions of the program that `failure` does not need, and the changes
/// of the kernel.
fn reduce(case: &mut Case, verify: bool, mut failure: String) -> String {
    let fails = |case: &Case| compare_programs(case, verify, &mut Coverage::default());
    let nop: &[u8] = if case.thumb {
        &[0, 0xbf]
    } else {
        &[0, 0xf0, 0x20, 0xe3]
    };
    let mut changed = true;
    while changed {
        changed = false;
        for index in 0..case.changes.len() {
            let change = std::mem::replace(&mut case.changes[index], vec![0]);
            if change.len() == 1 {
                continue;
            }
            match fails(case) {
                Some(smaller) => (failure, changed) = (smaller, true),
                None => case.changes[index] = change,
            }
        }
        for start in (0..case.program.len()).step_by(nop.len()) {
            let place = start..start + nop.len();
            let bytes = case.program[place.clone()].to_vec();
            if bytes == nop {
                continue;
            }
            case.program[place.clone()].copy_from_slice(nop);
            match fails(case) {
                Some(smaller) => (failure, changed) = (smaller, true),
                None => case.program[place].copy_from_slice(&bytes),
            }
        }
    }
    failure
}

fn describe(case: &Case) -> String {
    let size = if case.thumb { 2 } else { 4 };
    let start = u64::from(Programs::SPACE.0);
    let mut lines = Vec::new();
    for (index, bytes) in case.program.chunks(size).enumerate() {
        let mut word = [0; 4];
        word[..size].copy_from_slice(bytes);
        let word = u32::from_le_bytes(word);
        if ![0xbf00, 0xe320_f000].contains(&word) {
            let address = start + (index * size) as u64;
            lines.push(format!("{address:#x}: {word:0width$x}", width = 2 * size));
        }
    }
    for (index, change) in case.changes.iter().enumerate() {
        if change.len() > 1 {
            lines.push(format!("change {index}: {change:08x?}"));
        }
    }
    lines.join("\n")
}

/// Tells the seed of a program if its verification or an assertion fails.
struct CurrentSeed(u64);

impl Drop for CurrentSeed {
    fn drop(&mut self) {
        if std::thread::panicking() {
            println!("seed {}", self.0);
        }
    }
}

fn run(verify: bool, programs: u64, first: u64) -> Coverage {
    let mut coverage = Coverage::default();
    let mut failures = Vec::new();
    for seed in first..first + programs {
        let _current = CurrentSeed(seed);
        let mut case = Case::new(seed);
        if let Some(failure) = compare_programs(&case, verify, &mut coverage) {
            let failure = reduce(&mut case, verify, failure);
            failures.push(format!("seed {seed}: {}\n{failure}", describe(&case)));
        }
        if failures.len() == 5 {
            break;
        }
    }
    println!(
        "{} instructions of {programs} programs, {:?}, exceptions {:#x?}",
        coverage.executed, coverage.compat, coverage.exceptions
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    coverage
}

#[test]
fn programs_in_aarch32_state_match_the_interpreter() {
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS);
    let first = setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let coverage = run(false, programs, first);
    let compat = coverage.compat;
    if programs < PROGRAMS {
        return;
    }
    assert!(compat.native_instructions > 200 * programs, "{compat:?}");
    // The programs of another seed can lack a rare exception.
    if first != 0 {
        return;
    }
    // Unknown, WFI, MCR and MRC, MCRR and MRRC, CP14, FP, illegal state, SVC, aborts of
    // the instruction, wrong PC, data aborts and trapped FP exceptions.
    let classes = [
        0x00, 0x01, 0x03, 0x04, 0x05, 0x07, 0x0e, 0x11, 0x20, 0x22, 0x24, 0x28,
    ];
    for class in classes {
        let is_covered = coverage.exceptions.contains_key(&class);
        assert!(is_covered, "class {class:#x}");
    }
}

#[test]
fn verification_accepts_the_programs() {
    let programs = setting("RAX_A64_JIT_PROGRAMS", PROGRAMS).div_ceil(4);
    let first = 1 << 32 | setting("RAX_A64_JIT_SWEEP_SEED", 0);
    let compat = run(true, programs, first).compat;
    if programs >= PROGRAMS / 4 {
        assert!(compat.verified_instructions > 100 * programs, "{compat:?}");
    }
}
