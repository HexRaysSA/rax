//! Interrupt routing of the ARM926 boards, from the device to the handler.
//!
//! Source numbers come from the interrupt tables of the PB926EJ-S (ARM DUI
//! 0224I, Table 4-40) and Integrator/CP (ARM DUI 0159B) user guides. Timer and
//! clock registers follow ARM DDI 0271D and ARM DDI 0224B, Table 3-1 in both.
//! The guest programs are assembled for ARMv5TEJ and start at the reset vector.

use super::*;

const VIC: u32 = 0x1014_0000;
const VIC_RAW_INTR: u32 = VIC + 0x08;
const VIC_INT_ENABLE: u32 = VIC + 0x10;
const SIC: u32 = 0x1000_3000;
const SIC_ENSET: u32 = SIC + 0x08;
const SIC_SOFTINTSET: u32 = SIC + 0x10;
const SIC_SOFTINTCLR: u32 = SIC + 0x14;

/// Steps that take a program through its handler and back to its idle loop.
const PROGRAM_STEPS: u32 = 256;

/// Execute `steps` steps of `program`, which idles after its interrupt handler.
fn run(board: Arm32BoardKind, program: &[u32], steps: u32) -> Arm926BoardVcpu {
    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x1000)]).unwrap());
    let code: Vec<u8> = program.iter().flat_map(|word| word.to_le_bytes()).collect();
    mem.write_slice(&code, GuestAddress(0)).unwrap();
    let mut vcpu = Arm926BoardVcpu::new(0, board, mem, false);
    for _ in 0..steps {
        assert!(vcpu.step_one().unwrap().is_none());
    }
    vcpu
}

#[test]
fn sic_output_drives_vic_source_31() {
    let mut board = VersatilePbDevices::new(false);
    assert!(board.mmio_write(SIC_SOFTINTSET, 1));
    assert_eq!(board.mmio_read(VIC_RAW_INTR), Some(0));

    assert!(board.mmio_write(SIC_ENSET, 1));
    assert_eq!(board.mmio_read(VIC_RAW_INTR), Some(1 << 31));
    assert!(!board.vic.irq_pending());
    assert!(board.mmio_write(VIC_INT_ENABLE, 1 << 31));
    assert!(board.vic.irq_pending());

    assert!(board.mmio_write(SIC_SOFTINTCLR, 1));
    assert_eq!(board.mmio_read(VIC_RAW_INTR), Some(0));
    assert!(!board.vic.irq_pending());
}

#[test]
fn versatile_guest_services_a_sic_interrupt_through_its_vic_vector() {
    let program = [
        0xea00_0008, // 00: b    start
        0xeaff_fffe, // 04: b    .
        0xeaff_fffe, // 08: b    .
        0xeaff_fffe, // 0c: b    .
        0xeaff_fffe, // 10: b    .
        0xeaff_fffe, // 14: b    .
        0xe59f_d000, // 18: ldr  sp, [pc]            IRQ vector
        0xe59d_f030, // 1c: ldr  pc, [sp, #0x30]     VICVECTADDR
        VIC,         // 20:
        SIC,         // 24:
        0xe51f_0010, // 28: ldr  r0, [pc, #-0x10]    start
        0xe51f_1010, // 2c: ldr  r1, [pc, #-0x10]
        0xe28f_202c, // 30: add  r2, pc, #0x2c       isr
        0xe580_2100, // 34: str  r2, [r0, #0x100]    VICVECTADDR0
        0xe3a0_203f, // 38: mov  r2, #0x3f           enable, source 31
        0xe580_2200, // 3c: str  r2, [r0, #0x200]    VICVECTCNTL0
        0xe3a0_2102, // 40: mov  r2, #0x80000000
        0xe580_2010, // 44: str  r2, [r0, #0x10]     VICINTENABLE
        0xe3a0_2001, // 48: mov  r2, #1
        0xe581_2008, // 4c: str  r2, [r1, #0x08]     SIC_ENSET
        0xe581_2010, // 50: str  r2, [r1, #0x10]     SIC_SOFTINTSET
        0xe590_3000, // 54: ldr  r3, [r0]            VICIRQSTATUS
        0xee07_2f90, // 58: mcr  p15, 0, r2, c7, c0, 4
        0xe321_f053, // 5c: msr  cpsr_c, #0x53       enable IRQ
        0xeaff_fffe, // 60: b    .
        0xe591_4000, // 64: ldr  r4, [r1]            isr, SIC_STATUS
        0xe581_2014, // 68: str  r2, [r1, #0x14]     SIC_SOFTINTCLR
        0xe590_5000, // 6c: ldr  r5, [r0]            VICIRQSTATUS
        0xe580_2030, // 70: str  r2, [r0, #0x30]     VICVECTADDR
        0xe286_6001, // 74: add  r6, r6, #1
        0xe25e_f004, // 78: subs pc, lr, #4
    ];
    let vcpu = run(Arm32BoardKind::VersatilePb, &program, PROGRAM_STEPS);
    assert_eq!(vcpu.cpu.regs[3], 1 << 31, "VICIRQSTATUS before the handler");
    assert_eq!(vcpu.cpu.regs[4], 1, "SIC_STATUS");
    assert_eq!(vcpu.cpu.regs[5], 0, "VICIRQSTATUS after SIC_SOFTINTCLR");
    assert_eq!(vcpu.cpu.regs[6], 1, "handled interrupts");
    assert_eq!(vcpu.cpu.regs[15], 0x60);
}

/// The second counter of the first SP804 shares VIC source 4 with the first.
#[test]
fn versatile_guest_wakes_from_wfi_for_an_sp804_interrupt() {
    const TIMER01: u32 = 0x101E_2000;
    const TIMER0_OR_1: u32 = 1 << 4;

    let program = [
        0xea00_0008, // 00: b    start
        0xeaff_fffe, // 04: b    .
        0xeaff_fffe, // 08: b    .
        0xeaff_fffe, // 0c: b    .
        0xeaff_fffe, // 10: b    .
        0xeaff_fffe, // 14: b    .
        0xe59f_d000, // 18: ldr  sp, [pc]            IRQ vector
        0xe59d_f030, // 1c: ldr  pc, [sp, #0x30]     VICVECTADDR
        VIC,         // 20:
        TIMER01,     // 24:
        0xe51f_0010, // 28: ldr  r0, [pc, #-0x10]    start
        0xe51f_1010, // 2c: ldr  r1, [pc, #-0x10]
        0xe28f_2030, // 30: add  r2, pc, #0x30       isr
        0xe580_2100, // 34: str  r2, [r0, #0x100]    VICVECTADDR0
        0xe3a0_2024, // 38: mov  r2, #0x24           enable, source 4
        0xe580_2200, // 3c: str  r2, [r0, #0x200]    VICVECTCNTL0
        0xe3a0_2010, // 40: mov  r2, #0x10
        0xe580_2010, // 44: str  r2, [r0, #0x10]     VICINTENABLE
        0xe3a0_2040, // 48: mov  r2, #64
        0xe581_2020, // 4c: str  r2, [r1, #0x20]     Timer2Load
        0xe3a0_20a3, // 50: mov  r2, #0xa3           enable, IE, 32-bit, one-shot
        0xe581_2028, // 54: str  r2, [r1, #0x28]     Timer2Control
        0xe590_3000, // 58: ldr  r3, [r0]            VICIRQSTATUS
        0xee07_2f90, // 5c: mcr  p15, 0, r2, c7, c0, 4
        0xe321_f053, // 60: msr  cpsr_c, #0x53       enable IRQ
        0xeaff_fffe, // 64: b    .
        0xe590_4000, // 68: ldr  r4, [r0]            isr, VICIRQSTATUS
        0xe591_5034, // 6c: ldr  r5, [r1, #0x34]     Timer2MIS
        0xe581_202c, // 70: str  r2, [r1, #0x2c]     Timer2IntClr
        0xe590_7000, // 74: ldr  r7, [r0]            VICIRQSTATUS
        0xe580_2030, // 78: str  r2, [r0, #0x30]     VICVECTADDR
        0xe286_6001, // 7c: add  r6, r6, #1
        0xe25e_f004, // 80: subs pc, lr, #4
    ];
    let vcpu = run(Arm32BoardKind::VersatilePb, &program, PROGRAM_STEPS);
    assert_eq!(vcpu.cpu.regs[3], 0, "VICIRQSTATUS before the timeout");
    assert_eq!(vcpu.cpu.regs[4], TIMER0_OR_1, "VICIRQSTATUS in the handler");
    assert_eq!(vcpu.cpu.regs[5], 1, "Timer2MIS");
    assert_eq!(vcpu.cpu.regs[7], 0, "VICIRQSTATUS after Timer2IntClr");
    assert_eq!(vcpu.cpu.regs[6], 1, "handled interrupts");
    assert_eq!(vcpu.cpu.regs[15], 0x64);
}

#[test]
fn versatile_guest_wakes_from_wfi_for_a_pl031_match_interrupt() {
    const RTC: u32 = 0x101E_8000;
    const RTC_SOURCE: u32 = 1 << 10;

    let program = [
        0xea00_0008, // 00: b    start
        0xeaff_fffe, // 04: b    .
        0xeaff_fffe, // 08: b    .
        0xeaff_fffe, // 0c: b    .
        0xeaff_fffe, // 10: b    .
        0xeaff_fffe, // 14: b    .
        0xe59f_d000, // 18: ldr  sp, [pc]            IRQ vector
        0xe59d_f030, // 1c: ldr  pc, [sp, #0x30]     VICVECTADDR
        VIC,         // 20:
        RTC,         // 24:
        0xe51f_0010, // 28: ldr  r0, [pc, #-0x10]    start
        0xe51f_1010, // 2c: ldr  r1, [pc, #-0x10]
        0xe28f_203c, // 30: add  r2, pc, #0x3c       isr
        0xe580_2100, // 34: str  r2, [r0, #0x100]    VICVECTADDR0
        0xe3a0_202a, // 38: mov  r2, #0x2a           enable, source 10
        0xe580_2200, // 3c: str  r2, [r0, #0x200]    VICVECTCNTL0
        0xe3a0_2b01, // 40: mov  r2, #0x400
        0xe580_2010, // 44: str  r2, [r0, #0x10]     VICINTENABLE
        0xe3a0_2065, // 48: mov  r2, #101
        0xe581_2004, // 4c: str  r2, [r1, #0x04]     RTCMR
        0xe3a0_2064, // 50: mov  r2, #100
        0xe581_2008, // 54: str  r2, [r1, #0x08]     RTCLR
        0xe3a0_2001, // 58: mov  r2, #1
        0xe581_2010, // 5c: str  r2, [r1, #0x10]     RTCIMSC
        0xe581_200c, // 60: str  r2, [r1, #0x0c]     RTCCR
        0xe590_3000, // 64: ldr  r3, [r0]            VICIRQSTATUS
        0xee07_2f90, // 68: mcr  p15, 0, r2, c7, c0, 4
        0xe321_f053, // 6c: msr  cpsr_c, #0x53       enable IRQ
        0xeaff_fffe, // 70: b    .
        0xe590_4000, // 74: ldr  r4, [r0]            isr, VICIRQSTATUS
        0xe591_5000, // 78: ldr  r5, [r1]            RTCDR
        0xe581_201c, // 7c: str  r2, [r1, #0x1c]     RTCICR
        0xe590_7000, // 80: ldr  r7, [r0]            VICIRQSTATUS
        0xe580_2030, // 84: str  r2, [r0, #0x30]     VICVECTADDR
        0xe286_6001, // 88: add  r6, r6, #1
        0xe25e_f004, // 8c: subs pc, lr, #4
    ];
    // Every step of the sleeping core advances the clocks by at least 64 ticks.
    let steps = Pl031Rtc::CYCLES_PER_SEC / 64 + PROGRAM_STEPS;
    let vcpu = run(Arm32BoardKind::VersatilePb, &program, steps);
    assert_eq!(vcpu.cpu.regs[3], 0, "VICIRQSTATUS before the match");
    assert_eq!(vcpu.cpu.regs[4], RTC_SOURCE, "VICIRQSTATUS in the handler");
    assert_eq!(vcpu.cpu.regs[5], 101, "RTCDR");
    assert_eq!(vcpu.cpu.regs[7], 0, "VICIRQSTATUS after RTCICR");
    assert_eq!(vcpu.cpu.regs[6], 1, "handled interrupts");
    assert_eq!(vcpu.cpu.regs[15], 0x70);
}

#[test]
fn integrator_guest_wakes_from_wfi_for_a_pic_timer_interrupt() {
    const PIC: u32 = 0x1400_0000;
    const TIMER0: u32 = 0x1300_0000;
    const TIMERINT0: u32 = 1 << 5;

    let program = [
        0xea00_0008, // 00: b    start
        0xeaff_fffe, // 04: b    .
        0xeaff_fffe, // 08: b    .
        0xeaff_fffe, // 0c: b    .
        0xeaff_fffe, // 10: b    .
        0xeaff_fffe, // 14: b    .
        0xea00_000e, // 18: b    irq                 IRQ vector
        0xeaff_fffe, // 1c: b    .
        PIC,         // 20:
        TIMER0,      // 24:
        0xe51f_0010, // 28: ldr  r0, [pc, #-0x10]    start
        0xe51f_1010, // 2c: ldr  r1, [pc, #-0x10]
        0xe3a0_2020, // 30: mov  r2, #0x20           TIMERINT0
        0xe580_2008, // 34: str  r2, [r0, #0x08]     PIC_IRQ_ENABLESET
        0xe3a0_3040, // 38: mov  r3, #64
        0xe581_3000, // 3c: str  r3, [r1]            Timer0Load
        0xe3a0_30e2, // 40: mov  r3, #0xe2           enable, periodic, IE, 32-bit
        0xe581_3008, // 44: str  r3, [r1, #0x08]     Timer0Control
        0xe590_3000, // 48: ldr  r3, [r0]            PIC_IRQ_STATUS
        0xee07_2f90, // 4c: mcr  p15, 0, r2, c7, c0, 4
        0xe321_f053, // 50: msr  cpsr_c, #0x53       enable IRQ
        0xeaff_fffe, // 54: b    .
        0xe590_4000, // 58: ldr  r4, [r0]            irq, PIC_IRQ_STATUS
        0xe581_200c, // 5c: str  r2, [r1, #0x0c]     Timer0IntClr
        0xe590_5000, // 60: ldr  r5, [r0]            PIC_IRQ_STATUS
        0xe580_200c, // 64: str  r2, [r0, #0x0c]     PIC_IRQ_ENABLECLR
        0xe286_6001, // 68: add  r6, r6, #1
        0xe25e_f004, // 6c: subs pc, lr, #4
    ];
    let vcpu = run(Arm32BoardKind::IntegratorCp, &program, PROGRAM_STEPS);
    assert_eq!(vcpu.cpu.regs[3], 0, "PIC_IRQ_STATUS before the timeout");
    assert_eq!(vcpu.cpu.regs[4], TIMERINT0, "PIC_IRQ_STATUS in the handler");
    assert_eq!(vcpu.cpu.regs[5], 0, "PIC_IRQ_STATUS after Timer0IntClr");
    assert_eq!(vcpu.cpu.regs[6], 1, "handled interrupts");
    assert_eq!(vcpu.cpu.regs[15], 0x54);
}
