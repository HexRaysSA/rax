//! What the instructions of a process in AArch32 state do and which exception an
//! AArch64 kernel gets for them. The syndromes are written out after ISS of EC 0x03 to
//! 0x06 and 0x0C of `ESR_ELx` (ARM DDI 0487).

use crate::aarch64::cpu::{AArch64Config, AArch64Cpu};
use rax_model_arm::aarch64::aarch32_state::Aarch32Pstate;
use rax_model_arm::aarch64::control::{sctlr, vector_offsets};
use rax_model_arm::common::cpu::{ArmCpu, CpuExit};
use rax_model_arm::common::memory::FlatMemory;
use rax_model_arm::common::sysreg::Aarch64SysRegEncoding;

const ENTRY: u64 = 0x1000;
const VBAR: u64 = 0x2000;
const COUNT: u64 = 0x12_3456_789a;
const OFFSET: u64 = 0x100;
/// The syndrome of an UNDEFINED instruction.
const UNDEFINED: u64 = 1 << 25;
/// CNTKCTL_EL1: EL0PCTEN, EL0VCTEN, EL0VTEN and EL0PTEN.
const PCTEN: u64 = 1 << 0;
const VCTEN: u64 = 1 << 1;
const VTEN: u64 = 1 << 8;
const PTEN: u64 = 1 << 9;

/// A program at EL0 in the state of `spsr`, whose registers are 0x100, 0x101 and so on.
fn program(bytes: &[u8], spsr: u64) -> AArch64Cpu {
    let config = AArch64Config {
        initial_el: 0,
        gic_config: None,
        ..Default::default()
    };
    let mut cpu = AArch64Cpu::new(config, Box::new(FlatMemory::new(0, 0x8000)));
    cpu.aarch32 = Aarch32Pstate::from_spsr(spsr);
    cpu.pc = ENTRY;
    cpu.x = std::array::from_fn(|index| 0x5_0000_0100 + index as u64);
    cpu.sysregs.el1.vbar = VBAR;
    cpu.sysregs.cntpct_el0 = COUNT;
    cpu.sysregs.cntvoff_el2 = OFFSET;
    cpu.sysregs.cntvct_el0 = COUNT - OFFSET;
    cpu.write_memory(ENTRY, bytes).unwrap();
    cpu
}

fn a32(words: &[u32]) -> AArch64Cpu {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    program(&bytes, 0x10)
}

fn t32(halfwords: &[u16]) -> AArch64Cpu {
    let bytes: Vec<u8> = halfwords
        .iter()
        .flat_map(|half| half.to_le_bytes())
        .collect();
    program(&bytes, 0x30)
}

fn assert_continues(cpu: &mut AArch64Cpu, context: &str) {
    let (pc, count) = (cpu.pc, cpu.insn_count);
    assert_eq!(cpu.step_system(), Ok(CpuExit::Continue), "{context}");
    assert_eq!(cpu.current_el, 0, "{context}: {:#x}", cpu.sysregs.el1.esr);
    assert_ne!(cpu.pc, pc, "{context}");
    assert_eq!(cpu.insn_count, count + 1, "{context}");
}

/// Expects that the next instruction takes an exception with the syndrome `esr` to EL1.
fn assert_exception(cpu: &mut AArch64Cpu, esr: u64, context: &str) {
    let (pc, count, x) = (cpu.pc, cpu.insn_count, cpu.x);
    let spsr = cpu.pstate_bits();
    assert_eq!(cpu.step_system(), Ok(CpuExit::Continue), "{context}");
    let el1 = &cpu.sysregs.el1;
    assert_eq!(el1.esr, esr, "{context}: {:#x}, not {esr:#x}", el1.esr);
    assert_eq!((el1.elr, el1.spsr), (pc, spsr), "{context}");
    assert_eq!(
        cpu.pc,
        VBAR + vector_offsets::LOWER_EL_A32_SYNC,
        "{context}"
    );
    assert_eq!((cpu.insn_count, cpu.x), (count, x), "{context}");
    assert!(cpu.aarch32.is_none(), "{context}");
}

#[test]
fn a_kernel_traps_the_timers_of_a_process() {
    for (name, word, enable, esr) in [
        (
            "mrc p15, 0, r3, c14, c0, 0",
            0xee1e_3f10,
            PCTEN,
            0x0fe0_3861,
        ),
        (
            "mrc p15, 0, r3, c14, c0, 0",
            0xee1e_3f10,
            VCTEN,
            0x0fe0_3861,
        ),
        ("mrrc p15, 0, r2, r3, c14", 0xec53_2f0e, PCTEN, 0x13e0_0c5d),
        ("mrrc p15, 1, r2, r3, c14", 0xec53_2f1e, VCTEN, 0x13e1_0c5d),
        ("mrc p15, 0, r3, c14, c2, 0", 0xee1e_3f12, PTEN, 0x0fe0_3865),
        ("mrc p15, 0, r3, c14, c2, 1", 0xee1e_3f32, PTEN, 0x0fe2_3865),
        ("mcr p15, 0, r3, c14, c3, 1", 0xee0e_3f33, VTEN, 0x0fe2_3866),
        ("mcrr p15, 3, r2, r3, c14", 0xec43_2f3e, VTEN, 0x13e3_0c5c),
        ("mcrreq p15, 3, r2, r3, c14", 0x0c43_2f3e, VTEN, 0x1303_0c5c),
    ] {
        let conditional = word >> 28 == 0;
        for others in [0, PCTEN | VCTEN | VTEN | PTEN] {
            // Either counter lets a process read their frequency.
            let has_other = word == 0xee1e_3f10 && others & !enable & (PCTEN | VCTEN) != 0;
            let mut cpu = a32(&[word]);
            cpu.nzcv = if conditional { 4 } else { 0 };
            cpu.sysregs.cntkctl_el1 = others & !enable;
            if has_other {
                assert_continues(&mut cpu, name);
            } else {
                assert_exception(&mut cpu, esr, name);
            }
            let mut cpu = a32(&[word]);
            cpu.nzcv = if conditional { 4 } else { 0 };
            cpu.sysregs.cntkctl_el1 = enable;
            assert_continues(&mut cpu, name);
        }
        if conditional {
            assert_continues(&mut a32(&[word]), "a condition that fails");
        }
    }
}

#[test]
fn a_process_uses_the_timers_that_the_kernel_gives_it() {
    let mut cpu = a32(&[
        0xec53_2f0e, // mrrc p15, 0, r2, r3, c14
        0xec55_4f1e, // mrrc p15, 1, r4, r5, c14
        0xee1e_6f10, // mrc p15, 0, r6, c14, c0, 0
        0xec47_6f3e, // mcrr p15, 3, r6, r7, c14
        0xee0e_8f33, // mcr p15, 0, r8, c14, c3, 1
        0xee0e_9f12, // mcr p15, 0, r9, c14, c2, 0
    ]);
    cpu.sysregs.cntkctl_el1 = PCTEN | VCTEN | VTEN | PTEN;
    cpu.sysregs.cntfrq_el0 = 24_000_000;
    let counter = cpu.sysregs.cntpct_el0;
    for _ in 0..6 {
        assert_continues(&mut cpu, "timers");
    }
    // Each step adds its time before the instruction.
    let read = |low: usize| u64::from(cpu.x[low] as u32) | cpu.x[low + 1] << 32 & 0xff_ffff_ffff;
    let ticks = (cpu.sysregs.cntpct_el0 - counter) / 6;
    assert_eq!(read(2), counter + ticks);
    assert_eq!(read(4), counter + 2 * ticks - OFFSET);
    assert_eq!(cpu.x[2] >> 32, 5, "upper half");
    assert_eq!(cpu.x[6], 0x5_0000_0000 | 24_000_000);
    assert_eq!(cpu.sysregs.cntv_cval_el0, 0x107 << 32 | 24_000_000);
    assert_eq!(cpu.sysregs.cntv_ctl_el0 & 3, 0x108 & 3);
    assert_eq!(cpu.sysregs.cntp_cval_el0, cpu.sysregs.cntpct_el0 + 0x109);
}

#[test]
fn a_kernel_traps_the_debug_channel_of_a_process() {
    let mdscr = Aarch64SysRegEncoding::new(2, 0, 0, 2, 2);
    for (name, word, esr) in [
        ("mrc p14, 0, r1, c0, c0, 0", 0xee10_1e10, 0x17e0_0021),
        ("mrc p14, 0, r1, c0, c1, 0", 0xee10_1e11, 0x17e0_0023),
        ("mcr p14, 0, r1, c0, c5, 0", 0xee00_1e15, 0x17e0_002a),
        ("mrrc p14, 0, r2, r3, c1", 0xec53_2e01, 0x33e0_0c43),
        ("ldc p14, c5, [r4], #4", 0xecb4_5e01, 0x1be0_1093),
        ("stc p14, c5, [r4, #-8]!", 0xed24_5e02, 0x1be0_2086),
    ] {
        assert_exception(&mut a32(&[word]), UNDEFINED, name);
        let mut cpu = a32(&[word]);
        cpu.sysregs.write(mdscr, 1 << 12, 1);
        assert_exception(&mut cpu, esr, name);
    }
}

#[test]
fn a_trap_in_an_it_block_has_the_condition_of_the_block() {
    // it eq; mrceq p15, 0, r3, c14, c0, 0
    let mut cpu = t32(&[0xbf08, 0xee1e, 0x3f10]);
    cpu.nzcv = 4;
    assert_continues(&mut cpu, "it");
    assert_exception(&mut cpu, 0x0f00_3861, "mrceq");
    let mut cpu = t32(&[0xbf08, 0xee1e, 0x3f10]);
    assert_continues(&mut cpu, "it");
    assert_continues(&mut cpu, "mrceq that is not executed");
}

#[test]
fn traps_go_to_el2_when_it_takes_the_exceptions_of_el0() {
    let mut cpu = a32(&[0xec53_2f1e]);
    let controls = cpu.pauth_controls();
    if !controls.el2_enabled() {
        return;
    }
    cpu.sysregs.hcr_el2 |= 1 << 27 | 1 << 31;
    cpu.sysregs.el2.vbar = 0x3000;
    cpu.sysregs.cntkctl_el1 = VCTEN;
    let host = cpu.pauth_controls().vhe;
    assert_continues(&mut cpu, "CNTKCTL_EL1 without E2H");
    if host {
        let mut cpu = a32(&[0xec53_2f1e]);
        cpu.sysregs.hcr_el2 |= 1 << 27 | 1 << 31 | 1 << 34;
        cpu.sysregs.el2.vbar = 0x3000;
        cpu.sysregs.cntkctl_el1 = VCTEN;
        assert_eq!(cpu.step_system(), Ok(CpuExit::Continue));
        assert_eq!(cpu.current_el, 2);
        assert_eq!(cpu.sysregs.el2.esr, 0x13e1_0c5d, "CNTHCTL_EL2");
    }
}

#[test]
fn registers_of_the_kernel_are_undefined_for_a_process() {
    for (name, word) in [
        ("mrc p15, 0, r0, c0, c0, 0", 0xee10_0f10),
        ("mrc p15, 0, r0, c1, c0, 0", 0xee11_0f10),
        ("mcr p15, 0, r0, c13, c0, 3", 0xee0d_0f70),
        ("mrc p15, 0, r0, c13, c0, 4", 0xee1d_0f90),
        ("mcr p15, 0, r0, c8, c7, 0", 0xee08_0f17),
        ("mrc p15, 0, r0, c9, c13, 0", 0xee19_0f1d),
        ("mrrc p15, 0, r0, r1, c2", 0xec51_0f02),
        ("mcrr p15, 0, r0, r1, c14", 0xec41_0f0e),
        ("mcr p15, 0, r0, c14, c0, 0", 0xee0e_0f10),
        ("mrc p7, 0, r0, c0, c0, 0", 0xee10_0710),
        ("mrc2 p15, 0, r0, c13, c0, 3", 0xfe1d_0f70),
    ] {
        let mut cpu = a32(&[word]);
        cpu.sysregs.cntkctl_el1 = PCTEN | VCTEN | VTEN | PTEN;
        assert_exception(&mut cpu, UNDEFINED, name);
    }
    let mut cpu = a32(&[0xee1d_0f70, 0xee0d_1f50, 0xee1d_2f50]);
    cpu.sysregs.tpidrro_el0 = 0x7_0000_1234;
    for _ in 0..3 {
        assert_continues(&mut cpu, "thread identifiers");
    }
    assert_eq!([cpu.x[0], cpu.x[2]], [0x5_0000_1234, 0x5_0000_0101]);
    assert_eq!(cpu.sysregs.tpidr_el0 as u32, 0x101);
}

#[test]
fn a_kernel_disables_old_instructions_of_a_process() {
    let barriers = [
        0xee07_0fba, // mcr p15, 0, r0, c7, c10, 5
        0xee07_0f9a, // mcr p15, 0, r0, c7, c10, 4
        0xee07_0f95, // mcr p15, 0, r0, c7, c5, 4
    ];
    for word in barriers {
        assert_exception(&mut a32(&[word]), UNDEFINED, "without CP15BEN");
        let mut cpu = a32(&[word]);
        cpu.sysregs.el1.sctlr |= sctlr::CP15BEN;
        assert_continues(&mut cpu, "with CP15BEN");
    }

    let setend = 0xf101_0200;
    let mut cpu = a32(&[setend]);
    assert_continues(&mut cpu, "setend be");
    assert!(cpu.aarch32.unwrap().e);
    let mut cpu = a32(&[setend]);
    cpu.sysregs.el1.sctlr |= sctlr::SED;
    assert_exception(&mut cpu, UNDEFINED, "setend be with SED");
}

#[test]
fn a_kernel_disables_the_it_blocks_that_are_deprecated() {
    // Whether the last instruction of each program is UNDEFINED with ITD.
    let programs: [(&str, &[u16], bool); 9] = [
        ("ite eq", &[0xbf0c], true),
        ("it eq; moveq r0, r1", &[0xbf08, 0x4608], false),
        ("it eq; moveq.w r0, r1", &[0xbf08, 0xea4f, 0x0001], true),
        ("it eq; svceq #0", &[0xbf08, 0xdf00], true),
        ("it eq; pusheq {r0}", &[0xbf08, 0xb401], true),
        ("it eq; addeq r0, pc, #0", &[0xbf08, 0xa000], true),
        ("it eq; ldreq r0, [pc]", &[0xbf08, 0x4800], true),
        ("it eq; bxeq pc", &[0xbf08, 0x4778], true),
        ("it eq; moveq pc, r1", &[0xbf08, 0x468f], true),
    ];
    for (name, halfwords, is_deprecated) in programs {
        let mut cpu = t32(halfwords);
        cpu.nzcv = 4;
        cpu.sysregs.el1.sctlr |= sctlr::ITD;
        if halfwords.len() > 1 {
            assert_continues(&mut cpu, name);
        }
        if is_deprecated {
            assert_exception(&mut cpu, UNDEFINED, name);
        } else {
            assert_continues(&mut cpu, name);
        }
    }
    // The same instruction outside of a block.
    let mut cpu = t32(&[0xb401]);
    cpu.x[13] = 0x4000;
    cpu.sysregs.el1.sctlr |= sctlr::ITD;
    assert_continues(&mut cpu, "push {r0}");
}

#[test]
fn an_address_between_the_a32_instructions_is_a_pc_alignment_fault() {
    let mut cpu = a32(&[0xe1a0_0000; 2]);
    cpu.pc = ENTRY + 2;
    assert_exception(&mut cpu, 0x22 << 26 | 1 << 25, "A32");
    assert_eq!(cpu.sysregs.el1.far, ENTRY + 2);
}

/// The kernel of a debugger puts breakpoints on the instructions of 32-bit processes.
/// Bits 8:5 of DBGBCR select the bytes of the word where they start.
#[test]
fn a_breakpoint_of_the_kernel_stops_a_process() {
    const WORD: u64 = 0xf << 5;
    const LOW_HALF: u64 = 0b0011 << 5;
    const HIGH_HALF: u64 = 0b1100 << 5;
    /// EL0, and enabled.
    const PROCESS: u64 = 2 << 1 | 1;
    const LOWER_LEVEL: u64 = 0x30 << 26 | 1 << 25 | 0x22;
    let nops = [0xbf00; 4];
    let add = 0xe280_0001; // add r0, r0, #1
    for (name, mut cpu, offset, bytes, stops) in [
        ("A32", a32(&[add; 2]), 0, WORD, true),
        ("another A32", a32(&[add; 2]), 4, WORD, false),
        ("the first T32", t32(&nops), 0, LOW_HALF, true),
        ("the second T32", t32(&nops), 0, HIGH_HALF, false),
        ("the third T32", t32(&nops), 4, LOW_HALF, false),
    ] {
        cpu.sysregs.id_aa64pfr0_el1 = 0x1112;
        cpu.sysregs.dbgbvr[1] = ENTRY + offset;
        cpu.sysregs.dbgbcr[1] = bytes | PROCESS;
        assert_continues(&mut cpu, name);
        cpu.pc = ENTRY;
        // MDSCR_EL1.MDE
        cpu.sysregs.mdscr_el1 |= 1 << 15;
        if stops {
            assert_exception(&mut cpu, LOWER_LEVEL, name);
        } else {
            assert_continues(&mut cpu, name);
        }
        if bytes == HIGH_HALF {
            assert_exception(&mut cpu, LOWER_LEVEL, name);
        }
    }
}

#[test]
fn controls_of_aarch64_do_not_change_the_state_of_a_process() {
    // LDR to the PC changes the instruction set, although UCT is at the place of L4.
    let mut cpu = a32(&[0xe59f_f000, 0, 0x0000_1101]);
    cpu.sysregs.el1.sctlr |= 1 << 15 | sctlr::ENDA | sctlr::ENIA;
    assert_continues(&mut cpu, "ldr pc, [pc]");
    assert_eq!(cpu.pc, 0x1100);
    assert!(cpu.aarch32.unwrap().t);
}
