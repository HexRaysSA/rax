//! Full-system ARM926EJ-S integration, checkpoint/restore, boot-protocol (`ELF`, `zImage`,
//! `ATAGs`, `FDT`), and live `qemu-system-arm` differential tests for **RealView Versatile/PB**
//! (`versatilepb`, `MACH_TYPE = 387`) and **ARM Integrator/CP + CM926EJ-S** (`integratorcp`,
//! `MACH_TYPE = 275`).

use std::path::PathBuf;
mod handset;
mod platform;
mod storage;
use std::process::Command;
use std::sync::Arc;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use rax::config::{ArchKind, Arm32BoardKind, BackendKind, CliConfig, VmConfig};
use rax::machine::arm926_boot::{
    ARM_ZIMAGE_MAGIC, MACH_TYPE_INTEGRATOR_CP, MACH_TYPE_VERSATILE_PB, build_integratorcp_dtb,
    build_versatilepb_dtb,
};
use rax::machine::atags::{ATAG_CMDLINE, ATAG_CORE, ATAG_INITRD2, ATAG_MEM, ATAGS_RAM_OFFSET};
use rax::machine::integratorcp::IntegratorCpMachine;
use rax::machine::versatilepb::{
    ARM926_POWEROFF_BASE, ARM926_POWEROFF_MAGIC, Arm926BoardVcpu, VersatilePbMachine,
};
use rax::machine::{BootInfo, Machine};
use rax::vm::snapshot::{INTEGRATORCP_CONTEXT, PreparedResources, VERSATILEPB_CONTEXT};
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};

fn compile_arm926_elf(tag_name: &str, c_src: &str) -> PathBuf {
    let dir = std::env::temp_dir();
    let tag = format!("rax_arm926_board_{}_{}", tag_name, std::process::id());
    let c_path = dir.join(format!("{tag}.c"));
    let ld_path = dir.join(format!("{tag}.ld"));
    let elf_path = dir.join(format!("{tag}.elf"));

    // Explicit linker script with LMA == VMA at 0x0001_0000 so both QEMU `-kernel`
    // and rax's ELF loader place `.text`/`.rodata`/`.data`/`.bss` identically.
    let ld_script = r#"
        ENTRY(_start)
        SECTIONS {
            . = 0x00010000;
            .text : { *(.text.entry) *(.text*) *(.rodata*) }
            .data : { *(.data*) }
            .bss  : { *(.bss*) *(COMMON) }
        }
    "#;
    std::fs::write(&c_path, c_src).unwrap();
    std::fs::write(&ld_path, ld_script).unwrap();

    let out = Command::new("arm-none-eabi-gcc")
        .args(["-mcpu=arm926ej-s", "-O2", "-nostdlib", "-fno-builtin"])
        .arg("-T")
        .arg(&ld_path)
        .arg(&c_path)
        .arg("-o")
        .arg(&elf_path)
        .output()
        .expect("arm-none-eabi-gcc must be installed");
    let _ = std::fs::remove_file(&c_path);
    let _ = std::fs::remove_file(&ld_path);
    assert!(
        out.status.success(),
        "arm-none-eabi-gcc failed for {tag_name}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    elf_path
}

fn make_board_config(
    board: Arm32BoardKind,
    kernel: PathBuf,
    initrd: Option<PathBuf>,
    cmdline: Option<&str>,
) -> VmConfig {
    VmConfig::from_sources(
        CliConfig {
            arch: Some(ArchKind::Armv5tej),
            backend: Some(BackendKind::Emulator),
            arm_board: Some(board),
            kernel: Some(kernel),
            initrd,
            cmdline: cmdline.map(str::to_string),
            ..CliConfig::default()
        },
        None,
    )
    .unwrap()
}

fn run_elf_on_rax(board: Arm32BoardKind, elf_path: &PathBuf) -> String {
    let mem =
        Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 64 * 1024 * 1024)]).unwrap());
    let cfg = make_board_config(board, elf_path.clone(), None, None);

    let machine: Box<dyn Machine> = match board {
        Arm32BoardKind::IntegratorCp => Box::new(IntegratorCpMachine::new()),
        _ => Box::new(VersatilePbMachine::new()),
    };
    let boot = machine.load_kernel(&mem, &cfg).unwrap();
    let init_state = machine.initial_cpu_state(&mem, &boot).unwrap();

    let mut vcpu = Arm926BoardVcpu::new(0, board, mem, false);
    vcpu.set_state(&init_state).unwrap();

    let mut batches = 0;
    loop {
        match vcpu.run().unwrap() {
            VcpuExit::Shutdown => break,
            VcpuExit::Hlt => {
                batches += 1;
                assert!(
                    batches < 200,
                    "ARM926 board guest exceeded step budget at pc={:#x}, state={:?}, uart={:?}",
                    vcpu.current_pc(),
                    vcpu.get_state().unwrap(),
                    String::from_utf8_lossy(&vcpu.uart0_output()),
                );
            }
            other => panic!("unexpected board exit: {other:?}"),
        }
    }
    String::from_utf8(vcpu.uart0_output()).unwrap()
}

fn run_elf_on_qemu(qemu_machine: &str, elf_path: &PathBuf) -> String {
    let out = Command::new("timeout")
        .args([
            "10s",
            "qemu-system-arm",
            "-M",
            qemu_machine,
            "-cpu",
            "arm926",
            "-m",
            "64M",
            "-nographic",
            "-no-reboot",
            "-kernel",
        ])
        .arg(elf_path)
        .output()
        .expect("qemu-system-arm must be installed");
    assert!(
        out.status.success(),
        "qemu-system-arm -M {qemu_machine} failed:\nstderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

// =============================================================================
// 1. Versatile/PB (`MACH_TYPE = 387`) Live Differential Test vs `qemu-system-arm`
// =============================================================================

#[test]
fn versatilepb_mmu_pl190_vic_sp804_wfi_irq_and_abort_match_qemu_system_arm() {
    let c_src = r#"
        typedef unsigned int u32;
        typedef volatile unsigned int vu32;

        static void uart_putc(char c) {
            *(vu32 *)0x101F1000 = (unsigned char)c;
        }
        static void uart_puts(const char *s) {
            while (*s) uart_putc(*s++);
        }
        static void uart_hex(u32 v) {
            const char *h = "0123456789ABCDEF";
            for (int i = 28; i >= 0; i -= 4) {
                uart_putc(h[(v >> i) & 0xF]);
            }
        }

        volatile u32 irq_fired = 0;
        volatile u32 abt_dfsr = 0;
        volatile u32 abt_dfar = 0;

        void c_irq_handler(void) {
            vu32 *vic = (vu32 *)0x10140000;
            vu32 *t0  = (vu32 *)0x101E2000;
            u32 vec = vic[0x030 / 4]; /* Acknowledge VICVECTADDR */
            if (vec == 0xCAFE1234u) {
                irq_fired += 1;
            }
            t0[0x0C / 4] = 1;         /* Timer1IntClr */
            vic[0x030 / 4] = 0;       /* EOI write to VICVECTADDR */
        }

        void c_dabort_handler(void) {
            u32 dfsr, dfar;
            __asm__ volatile("mrc p15, 0, %0, c5, c0, 0" : "=r"(dfsr));
            __asm__ volatile("mrc p15, 0, %0, c6, c0, 0" : "=r"(dfar));
            abt_dfsr = dfsr & 0xFF;
            abt_dfar = dfar;
        }

        __attribute__((naked, section(".text.entry")))
        void _start(void) {
            __asm__ volatile(
                /* Install exception vector table at 0x0000_0000 using LDR PC, [PC, #0x18] */
                "mov r0, #0\n"
                "ldr r1, =0xE59FF018\n"
                "str r1, [r0, #0x10]\n" /* Data Abort vector 0x10 -> [0x30] */
                "str r1, [r0, #0x18]\n" /* IRQ vector 0x18 -> [0x38] */
                "ldr r1, =dabort_tramp\n"
                "str r1, [r0, #0x30]\n"
                "ldr r1, =irq_tramp\n"
                "str r1, [r0, #0x38]\n"

                /* Set up IRQ, Abort, and SVC stacks */
                "msr cpsr_c, #0xD2\n"   /* IRQ mode */
                "mov sp, #0x00090000\n"
                "msr cpsr_c, #0xD7\n"   /* Abort mode */
                "mov sp, #0x00098000\n"
                "msr cpsr_c, #0xD3\n"   /* Supervisor mode */
                "mov sp, #0x00080000\n"
                "bl board_main\n"
                "1: b 1b\n"

                "dabort_tramp:\n"
                "stmfd sp!, {r0-r3, r12, lr}\n"
                "bl c_dabort_handler\n"
                "ldmfd sp!, {r0-r3, r12, lr}\n"
                "subs pc, lr, #4\n"     /* Skip the faulting store instruction! */

                "irq_tramp:\n"
                "sub lr, lr, #4\n"
                "stmfd sp!, {r0-r3, r12, lr}\n"
                "bl c_irq_handler\n"
                "ldmfd sp!, {r0-r3, r12, pc}^\n"
            );
        }

        static u32 read_pcell_id(u32 base) {
            vu32 *p = (vu32 *)(base + 0xFE0);
            return (p[0] & 0xFF) | ((p[1] & 0xFF) << 8) | ((p[2] & 0xFF) << 16) | ((p[3] & 0xFF) << 24);
        }

        void board_main(void) {
            u32 midr;
            __asm__ volatile("mrc p15, 0, %0, c0, c0, 0" : "=r"(midr));
            uart_puts("MIDR="); uart_hex(midr); uart_putc('\n');
            uart_puts("SYSID="); uart_hex(*(vu32 *)0x10000000); uart_putc('\n');
            uart_puts("VIC="); uart_hex(read_pcell_id(0x10140000)); uart_putc('\n');
            uart_puts("TMR="); uart_hex(read_pcell_id(0x101E2000)); uart_putc('\n');
            uart_puts("RTC="); uart_hex(read_pcell_id(0x101E8000)); uart_putc('\n');

            /* Build VMSAv5 L1 Section Page Table at 0x0010_0000 (16 KiB aligned): */
            vu32 *l1 = (vu32 *)0x00100000;
            for (u32 i = 0; i < 4096; i++) l1[i] = 0;
            /* Identity map 0..64 MiB SDRAM + 0x100..0x102 MiB MMIO with AP=0b11 (RW): */
            for (u32 i = 0; i < 64; i++) {
                l1[i] = (i << 20) | (3u << 10) | (0u << 5) | 0x12u;
            }
            for (u32 i = 0x100; i <= 0x102; i++) {
                l1[i] = (i << 20) | (3u << 10) | (0u << 5) | 0x12u;
            }
            /* Map virtual alias 0xC000_0000 -> physical 0x0020_0000 (RW AP=0b11): */
            *(vu32 *)0x00200000 = 0x55AA33CCu;
            l1[0xC00] = 0x00200000u | (3u << 10) | 0x12u;
            /* Map virtual 0xD000_0000 -> physical 0x0030_0000 with AP=0b00 (No Access -> Section Permission Fault 0x0D!): */
            l1[0xD00] = 0x00300000u | (0u << 10) | 0x12u;

            u32 ttbr = 0x00100000u;
            u32 dacr = 0x00000001u; /* Domain 0 = Client (check permissions!) */
            __asm__ volatile("mcr p15, 0, %0, c2, c0, 0" : : "r"(ttbr));
            __asm__ volatile("mcr p15, 0, %0, c3, c0, 0" : : "r"(dacr));
            u32 sctlr;
            __asm__ volatile("mrc p15, 0, %0, c1, c0, 0" : "=r"(sctlr));
            sctlr &= ~((1u << 8) | (1u << 9)); /* S=0, R=0 */
            sctlr |= 1u;                       /* M=1 (enable VMSAv5 MMU!) */
            __asm__ volatile("mcr p15, 0, %0, c1, c0, 0" : : "r"(sctlr) : "memory");

            uart_puts("VA="); uart_hex(*(vu32 *)0xC0000000); uart_putc('\n');

            /* Trigger VMSAv5 Section Permission Fault by writing to 0xD000_0044: */
            *(vu32 *)0xD0000044 = 0x12345678u;
            uart_puts("ABT="); uart_hex(abt_dfsr); uart_putc(':'); uart_hex(abt_dfar); uart_putc('\n');

            /* Program PL190 VIC Slot 0 for SP804 Timer 0/1 (IRQ 4) & sleep in WFI: */
            vu32 *vic = (vu32 *)0x10140000;
            vu32 *t0  = (vu32 *)0x101E2000;
            vic[0x100 / 4] = 0xCAFE1234u;      /* VICVECTADDR0 */
            vic[0x200 / 4] = 0x20u | 4u;       /* VICVECTCNTL0: Enable | Source 4 */
            vic[0x010 / 4] = (1u << 4);        /* VICINTENABLE */

            t0[0x00 / 4] = 64;                 /* Timer1Load = 64 ticks */
            t0[0x08 / 4] = 0xE3u;              /* En | Periodic | IntEn | 32-bit | OneShot */

            /*
             * Sleep with IRQ masked. A pending IRQ still ends WFI, and it cannot be
             * handled between the check and the sleep, which would leave no wakeup.
             */
            while (!irq_fired) {
                __asm__ volatile(
                    "mcr p15, 0, %0, c7, c0, 4\n" /* ARMv5 WFI */
                    "msr cpsr_c, #0x53\n"         /* Take the IRQ (CPSR.I = 0) in SVC mode */
                    "nop\n"
                    "msr cpsr_c, #0xD3\n"         /* Mask IRQ */
                    : : "r"(0) : "memory");
            }
            uart_puts("IRQ="); uart_hex(irq_fired); uart_putc('\n');

            /* Clean Versatile/PB hardware reset/shutdown: */
            *(vu32 *)0x10000020 = 0xA05Fu;
            *(vu32 *)0x10000040 = 0x100u;
            *(vu32 *)0x10000040 = 0x104u;
        }
    "#;

    let elf = compile_arm926_elf("vpb_diff", c_src);
    let rax_out = run_elf_on_rax(Arm32BoardKind::VersatilePb, &elf);
    let qemu_out = run_elf_on_qemu("versatilepb", &elf);
    let _ = std::fs::remove_file(&elf);

    assert_eq!(
        rax_out, qemu_out,
        "Versatile/PB output diverged from qemu-system-arm:\nrax:\n{rax_out}\nqemu:\n{qemu_out}"
    );
    assert!(rax_out.contains("MIDR=41069265"));
    assert!(rax_out.contains("SYSID=41007004"));
    assert!(rax_out.contains("VA=55AA33CC"));
    assert!(rax_out.contains("ABT=0000000D:D0000044"));
    assert!(rax_out.contains("IRQ=00000001"));
}

// =============================================================================
// 2. Integrator/CP (`MACH_TYPE = 275`) Live Differential Test vs `qemu-system-arm`
//    + Cold Boot-ROM `CM_CTRL.REMAP` Test
// =============================================================================

#[test]
fn integratorcp_mmu_pic_timer_wfi_irq_matches_qemu_and_cm_remap_switches_boot_rom() {
    let c_src = r#"
        typedef unsigned int u32;
        typedef volatile unsigned int vu32;

        static void uart_putc(char c) {
            *(vu32 *)0x16000000 = (unsigned char)c;
        }
        static void uart_puts(const char *s) {
            while (*s) uart_putc(*s++);
        }
        static void uart_hex(u32 v) {
            const char *h = "0123456789ABCDEF";
            for (int i = 28; i >= 0; i -= 4) {
                uart_putc(h[(v >> i) & 0xF]);
            }
        }

        volatile u32 icp_irq_count = 0;

        void c_irq_handler(void) {
            vu32 *pic = (vu32 *)0x14000000;
            vu32 *t0  = (vu32 *)0x13000000;
            if (pic[0] & (1u << 5)) {
                icp_irq_count += 1;
                t0[0x08 / 4] = 0; /* Stop timer after first IRQ so count is deterministic */
                t0[0x0C / 4] = 1; /* Timer0 IntClr */
            }
        }

        __attribute__((naked, section(".text.entry")))
        void _start(void) {
            __asm__ volatile(
                /* Enable CM_CTRL.REMAP (bit 2) so 0x0000_0000 maps SDRAM on Integrator/CP! */
                "mov r0, #0x10000000\n"
                "mov r1, #4\n"
                "str r1, [r0, #0x0C]\n"
                "mov r0, #0\n"
                "ldr r1, =0xE59FF018\n"
                "str r1, [r0, #0x18]\n"
                "ldr r1, =irq_tramp\n"
                "str r1, [r0, #0x38]\n"
                "msr cpsr_c, #0xD2\n"
                "mov sp, #0x00090000\n"
                "msr cpsr_c, #0xD3\n"
                "mov sp, #0x00080000\n"
                "bl icp_main\n"
                "1: b 1b\n"

                "irq_tramp:\n"
                "sub lr, lr, #4\n"
                "stmfd sp!, {r0-r3, r12, lr}\n"
                "bl c_irq_handler\n"
                "ldmfd sp!, {r0-r3, r12, pc}^\n"
            );
        }

        void icp_main(void) {
            u32 midr;
            __asm__ volatile("mrc p15, 0, %0, c0, c0, 0" : "=r"(midr));
            uart_puts("ICP_MIDR="); uart_hex(midr); uart_putc('\n');

            /* VMSAv5 L1 page table at 0x0010_0000 mapping SDRAM + 0x1000_0000..0x1700_0000 MMIO: */
            vu32 *l1 = (vu32 *)0x00100000;
            for (u32 i = 0; i < 4096; i++) l1[i] = 0;
            for (u32 i = 0; i < 64; i++) l1[i] = (i << 20) | (3u << 10) | 0x12u;
            for (u32 i = 0x100; i <= 0x170; i++) l1[i] = (i << 20) | (3u << 10) | 0x12u;
            *(vu32 *)0x00200000 = 0xA5A5F00Du;
            l1[0xB00] = 0x00200000u | (3u << 10) | 0x12u;

            __asm__ volatile("mcr p15, 0, %0, c2, c0, 0" : : "r"(0x00100000u));
            __asm__ volatile("mcr p15, 0, %0, c3, c0, 0" : : "r"(0x00000001u));
            u32 sctlr;
            __asm__ volatile("mrc p15, 0, %0, c1, c0, 0" : "=r"(sctlr));
            sctlr |= 1u;
            __asm__ volatile("mcr p15, 0, %0, c1, c0, 0" : : "r"(sctlr) : "memory");

            uart_puts("ICP_VA="); uart_hex(*(vu32 *)0xB0000000); uart_putc('\n');

            /* Enable PIC IRQ 5 (Timer 0 at 0x1300_0000) and sleep in WFI: */
            vu32 *pic = (vu32 *)0x14000000;
            vu32 *t0  = (vu32 *)0x13000000;
            pic[0x08 / 4] = (1u << 5);   /* IRQ_ENABLESET */
            t0[0x00 / 4] = 64;
            t0[0x08 / 4] = 0xE2u;        /* En | Periodic | IntEn | 32-bit */

            /* Sleep with IRQ masked so the handler cannot run between the check and WFI: */
            while (!icp_irq_count) {
                __asm__ volatile(
                    "mcr p15, 0, %0, c7, c0, 4\n"
                    "msr cpsr_c, #0x53\n"
                    "nop\n"
                    "msr cpsr_c, #0xD3\n"
                    : : "r"(0) : "memory");
            }
            uart_puts("ICP_IRQ="); uart_hex(icp_irq_count); uart_putc('\n');

            /* Clean Integrator/CP CM_CTRL reset: */
            *(vu32 *)0x10000014 = 0xA05Fu;
            *(vu32 *)0x1000000C |= (1u << 3);
        }
    "#;

    let elf = compile_arm926_elf("icp_diff", c_src);
    let rax_out = run_elf_on_rax(Arm32BoardKind::IntegratorCp, &elf);
    let qemu_out = run_elf_on_qemu("integratorcp", &elf);
    let _ = std::fs::remove_file(&elf);

    assert_eq!(
        rax_out, qemu_out,
        "Integrator/CP output diverged from qemu-system-arm:\nrax:\n{rax_out}\nqemu:\n{qemu_out}"
    );
    assert!(rax_out.contains("ICP_MIDR=41069265"));
    assert!(rax_out.contains("ICP_VA=A5A5F00D"));
    assert!(rax_out.contains("ICP_IRQ=00000001"));

    // Verify cold Boot-ROM execution at 0x0000_0000 (`CM_CTRL.REMAP == 0`), SDRAM population
    // via 0x8000_0000 alias, and dynamic switch to SDRAM on setting `CM_CTRL.REMAP = 1`:
    let mem =
        Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 16 * 1024 * 1024)]).unwrap());
    // Write sentinel into SDRAM at physical 0x0000_0020 (visible via 0x8000_0020 even before REMAP,
    // and at 0x0000_0020 ONLY after REMAP = 1!):
    mem.write_obj(0x7788_99AAu32.to_le_bytes(), GuestAddress(0x0020))
        .unwrap();

    // Boot ROM at 0x0000_0000 (`REMAP = 0`):
    //   0x00: LDR r2, [pc, #24]    ; reads [0x20] from BOOT ROM (= 0x1122_3344)
    //   0x04: MOV r0, #0x10000000  ; CM_BASE
    //   0x08: MOV r1, #4           ; CM_CTRL_REMAP (bit 2)
    //   0x0C: STR r1, [r0, #0x0C]  ; enable REMAP!
    //   0x10: MOV r4, #0x20
    //   0x14: LDR r3, [r4]         ; now reads [0x20] from SDRAM (= 0x7788_99AA)!
    //   0x18: LDR r0, [pc, #4]     ; 0x1000_E000 (POWEROFF_BASE)
    //   0x1C: LDR r1, [pc, #4]     ; 0xDEAD_0FF0 (POWEROFF_MAGIC)
    //   0x20: 0x1122_3344          ; boot ROM sentinel at 0x20! (wait: put STR at 0x24!)
    let rom_words: [u32; 11] = [
        0xE59F_2018, // 0x00: ldr r2, [pc, #24] -> [0x20] = 0x1122_3344
        0xE3A0_0201, // 0x04: mov r0, #0x10000000
        0xE3A0_1004, // 0x08: mov r1, #4 (CM_CTRL_REMAP)
        0xE580_100C, // 0x0C: str r1, [r0, #0x0C]
        0xE3A0_4020, // 0x10: mov r4, #0x20
        0xE594_3000, // 0x14: ldr r3, [r4] -> SDRAM[0x20] = 0x7788_99AA!
        0xEA00_0000, // 0x18: b 0x20? No, b 0x24 (+4 -> 0xEA00_0001)!
        0x0000_0000, // 0x1C: pad
        0x1122_3344, // 0x20: Boot-ROM sentinel (overwritten in SDRAM by 0x7788_99AA!)
        0xE59F_0004, // 0x24: ldr r0, [pc, #4] -> [0x30]
        0xE59F_1004, // 0x28: ldr r1, [pc, #4] -> [0x34]
    ];
    let mut rom_bytes = Vec::new();
    for w in rom_words {
        rom_bytes.extend_from_slice(&w.to_le_bytes());
    }
    rom_bytes.extend_from_slice(&0xE580_1000u32.to_le_bytes()); // 0x2C: str r1, [r0]
    rom_bytes.extend_from_slice(&ARM926_POWEROFF_BASE.to_le_bytes()); // 0x30
    rom_bytes.extend_from_slice(&ARM926_POWEROFF_MAGIC.to_le_bytes()); // 0x34
    // Copy instructions 0x10..0x38 into SDRAM so fetch immediately after REMAP=1 at 0x0C continues seamlessly!
    mem.write_slice(&rom_bytes[0x10..], GuestAddress(0x10))
        .unwrap();
    mem.write_obj(0x7788_99AAu32.to_le_bytes(), GuestAddress(0x0020))
        .unwrap();
    // Fix branch at 0x18 in both ROM and SDRAM to jump to 0x24 (`PC+8 = 0x20`, offset `+4` -> `imm24 = 1` = `0xEA00_0001`):
    rom_bytes[0x18..0x1C].copy_from_slice(&0xEA00_0001u32.to_le_bytes());
    mem.write_obj(0xEA00_0001u32.to_le_bytes(), GuestAddress(0x18))
        .unwrap();

    let mut icp_vcpu = Arm926BoardVcpu::new(0, Arm32BoardKind::IntegratorCp, mem, false);
    icp_vcpu.load_integrator_boot_rom(&rom_bytes, true);
    icp_vcpu.set_current_pc(0).unwrap();
    let exit = icp_vcpu.run().unwrap();
    assert!(matches!(exit, VcpuExit::Shutdown));
    let CpuState::Aarch32(st) = icp_vcpu.get_state().unwrap() else {
        unreachable!()
    };
    assert_eq!(st.regs.r[2], 0x1122_3344); // Read before REMAP from Boot ROM!
    assert_eq!(st.regs.r[3], 0x7788_99AA); // Read after REMAP from SDRAM!
}

// =============================================================================
// 3. ARM926EJ-S TCM + Jazelle DBX + VFP9-S + Board Checkpoint/Restore & zImage/ATAGs/FDT
// =============================================================================

#[test]
fn arm926_boards_checkpoint_restore_tcm_jazelle_vfp9s_and_zimage_atags_fdt_boot() {
    // 1. Verify zImage (`0x016F_2818`) + initrd + cmdline ATAGs & FDT generation on both boards:
    let dir = std::env::temp_dir();
    let zimg_path = dir.join(format!("rax_test_zimg_{}.bin", std::process::id()));
    let initrd_path = dir.join(format!("rax_test_initrd_{}.bin", std::process::id()));
    let mut zimg = vec![0u8; 256];
    zimg[0..4].copy_from_slice(&0xE1A0_0000u32.to_le_bytes()); // NOP
    zimg[0x24..0x28].copy_from_slice(&ARM_ZIMAGE_MAGIC.to_le_bytes());
    std::fs::write(&zimg_path, &zimg).unwrap();
    std::fs::write(&initrd_path, b"INITRD_PAYLOAD_ARM926").unwrap();

    for (board, mach, exp_type) in [
        (
            Arm32BoardKind::VersatilePb,
            Box::new(VersatilePbMachine::new()) as Box<dyn Machine>,
            MACH_TYPE_VERSATILE_PB,
        ),
        (
            Arm32BoardKind::IntegratorCp,
            Box::new(IntegratorCpMachine::new()) as Box<dyn Machine>,
            MACH_TYPE_INTEGRATOR_CP,
        ),
    ] {
        let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 32 * 1024 * 1024)]).unwrap();
        let cfg = make_board_config(
            board,
            zimg_path.clone(),
            Some(initrd_path.clone()),
            Some("console=ttyAMA0,115200 root=/dev/ram0"),
        );

        let boot = mach.load_kernel(&mem, &cfg).unwrap();
        let BootInfo::Arm(ref info) = boot else {
            unreachable!()
        };
        assert_eq!(info.entry_point, 0x0001_0000);
        assert_eq!(info.dtb_addr, Some(ATAGS_RAM_OFFSET));

        let CpuState::Aarch32(init) = mach.initial_cpu_state(&mem, &boot).unwrap() else {
            unreachable!()
        };
        assert_eq!(init.regs.r[0], 0);
        assert_eq!(init.regs.r[1], exp_type);
        assert_eq!(init.regs.r[2], ATAGS_RAM_OFFSET as u32);
        assert_eq!(init.regs.sp, (32 << 20) - 16);

        // Parse ATAGs back from guest RAM at 0x100:
        let mut off = ATAGS_RAM_OFFSET;
        let mut saw_core = false;
        let mut saw_mem = false;
        let mut saw_initrd = false;
        let mut saw_cmd = false;
        loop {
            let sz = u32::from_le_bytes(mem.read_obj(GuestAddress(off)).unwrap());
            let tag = u32::from_le_bytes(mem.read_obj(GuestAddress(off + 4)).unwrap());
            if tag == 0 || sz == 0 {
                break;
            }
            match tag {
                ATAG_CORE => saw_core = true,
                ATAG_MEM => {
                    let bytes = u32::from_le_bytes(mem.read_obj(GuestAddress(off + 8)).unwrap());
                    assert_eq!(bytes, 32 << 20);
                    saw_mem = true;
                }
                ATAG_INITRD2 => saw_initrd = true,
                ATAG_CMDLINE => saw_cmd = true,
                _ => {}
            }
            off += u64::from(sz) * 4;
        }
        assert!(saw_core && saw_mem && saw_initrd && saw_cmd);
    }
    let _ = std::fs::remove_file(&zimg_path);
    let _ = std::fs::remove_file(&initrd_path);

    let vpb_dtb = build_versatilepb_dtb(
        64 * 1024 * 1024,
        Some("console=ttyAMA0"),
        Some((0x0200_0000, 128)),
    );
    let icp_dtb = build_integratorcp_dtb(64 * 1024 * 1024, Some("console=ttyAMA0"), None);
    assert_eq!(&vpb_dtb[0..4], &0xD00D_FEEDu32.to_be_bytes());
    assert_eq!(&icp_dtb[0..4], &0xD00D_FEEDu32.to_be_bytes());

    // 2. Execute ARM926EJ-S payload exercising DTCM + VFP9-S + Jazelle DBX + UART0 RX/TX
    //    with mid-execution VCpu checkpoint/restore on BOTH Versatile/PB and Integrator/CP!
    let c_src = r#"
        typedef unsigned int u32;
        typedef volatile unsigned int vu32;

        __attribute__((naked, section(".text.entry")))
        void _start(void) {
            __asm__ volatile(
                ".fpu vfp\n"
                "mov sp, #0x00080000\n"
                /* 1. Enable DTCM at 0x4000_0000 (size code 6 = 16 KiB, En=1 -> 0x4000_0019): */
                "ldr r0, =0x40000019\n"
                "mcr p15, 0, r0, c9, c1, 0\n"
                "mov r1, #0x40000000\n"
                "ldr r2, =0x13572468\n"
                "str r2, [r1]\n"

                /* 2. Enable VFP9-S (FPEXC.EN = 1 << 30) and compute D0 = 12.5 + 29.5 = 42.0: */
                "mov r0, #0x40000000\n"
                "fmxr fpexc, r0\n"
                "adr r3, fp_consts\n"
                "fldd d1, [r3, #0]\n"
                "fldd d2, [r3, #8]\n"
                "faddd d0, d1, d2\n"
                "ftosizd s0, d0\n"
                "fmrs r9, s0\n"          /* r9 = 42 */

                /* 3. Enable Jazelle DBX (JOSCR.CV, JMCR.JE) and execute JVM `bipush 58; bipush 42; iadd; ireturn`: */
                "mov r0, #2\n"
                "mcr p14, 7, r0, c1, c0, 0\n"
                "mov r0, #1\n"
                "mcr p14, 7, r0, c2, c0, 0\n"
                "mov r4, #0\n"
                "mov r5, #0x00050000\n"  /* Handler table at 0x50000 */
                "adr r0, iret_handler\n"
                "str r0, [r5, #0x2B0]\n" /* 0xAC * 4 = 0x2B0 (ireturn) */
                "mov r6, #0x00060000\n"  /* JSP */
                "mov r7, #0x00068000\n"  /* JVars */
                "adr r8, jvm_bytes\n"
                "bxj r8\n"

                "iret_handler:\n"
                "ldr r10, [r6, #-4]\n"   /* r10 = 100 from Jazelle stack! */
                "mov r1, #0x40000000\n"  /* Reload DTCM base (Jazelle DBX used R0..R3 stack cache!) */
                "ldr r11, [r1]\n"        /* r11 = 0x13572468 from DTCM! */
                "add r10, r10, r9\n"     /* r10 = 142 */

                /* Emit result byte 'K' if r10 == 142 && r11 == 0x13572468, then power off: */
                "ldr r0, =0x13572468\n"
                "cmp r10, #142\n"
                "cmpeq r11, r0\n"
                "moveq r0, #75\n"        /* 'K' */
                "movne r0, #69\n"        /* 'E' */
                "ldr r12, uart_base_slot\n"
                "str r0, [r12]\n"
                "ldr r0, =0x1000E000\n"
                "ldr r1, =0xDEAD0FF0\n"
                "str r1, [r0]\n"
                "1: b 1b\n"

                ".balign 4\n"
                "uart_base_slot: .word UART_ADDR_MACRO\n"
                ".balign 8\n"
                "fp_consts:\n"
                ".quad 0x4029000000000000\n" /* 12.5 */
                ".quad 0x403D800000000000\n" /* 29.5 */
                "jvm_bytes:\n"
                ".byte 0x10, 58, 0x10, 42, 0x60, 0xAC, 0x00, 0x00\n"
            );
        }
    "#;

    for (board, uart_hex, expected_kind) in [
        (
            Arm32BoardKind::VersatilePb,
            "0x101F1000",
            VERSATILEPB_CONTEXT,
        ),
        (
            Arm32BoardKind::IntegratorCp,
            "0x16000000",
            INTEGRATORCP_CONTEXT,
        ),
    ] {
        let src = c_src.replace("UART_ADDR_MACRO", uart_hex);
        let elf = compile_arm926_elf("arm926_combo", &src);

        let mem =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 16 * 1024 * 1024)]).unwrap());
        let cfg = make_board_config(board, elf.clone(), None, None);

        let mach: Box<dyn Machine> = match board {
            Arm32BoardKind::IntegratorCp => Box::new(IntegratorCpMachine::new()),
            _ => Box::new(VersatilePbMachine::new()),
        };
        let boot = mach.load_kernel(&mem, &cfg).unwrap();
        let init = mach.initial_cpu_state(&mem, &boot).unwrap();
        let _ = std::fs::remove_file(&elf);

        let mut vcpu = Arm926BoardVcpu::new(0, board, mem.clone(), false);
        vcpu.set_state(&init).unwrap();
        vcpu.queue_uart0_input(b"RX!");

        // Step 27 instructions (directly inside `CPSR.J = 1` Jazelle DBX with active DTCM & VFP9-S!),
        // capture full board checkpoint, validate & restore into a fresh vCPU!
        for _ in 0..27 {
            assert!(vcpu.step_insn().unwrap().is_none());
        }
        let saved_pub = vcpu.get_state().unwrap();
        assert!(matches!(&saved_pub, CpuState::Aarch32(state) if state.regs.cpsr & (1 << 24) != 0));
        let saved_emu = vcpu.get_emulator_state().unwrap_or_default();
        let saved_ctx = vcpu.capture_backend_context().unwrap().unwrap();
        assert_eq!(saved_ctx.kind, expected_kind);

        let mut target = Arm926BoardVcpu::new(0, board, mem.clone(), false);
        let mut legacy_reset = target.save_board_context().unwrap();
        assert_eq!(legacy_reset[7], b'2');
        legacy_reset[7] = b'1';
        target.restore_board_context(&legacy_reset).unwrap();
        let before = target.save_board_context().unwrap();
        let mut legacy_active = saved_ctx.data.clone();
        legacy_active[7] = b'1';
        assert!(target.restore_board_context(&legacy_active).is_err());
        assert_eq!(target.save_board_context().unwrap(), before);
        assert!(
            target
                .prepare_checkpoint_replacement(
                    &saved_pub,
                    &saved_emu,
                    Some(&saved_ctx),
                    &PreparedResources::default(),
                )
                .unwrap()
                .is_some()
        );
        target
            .restore_checkpoint_context(&saved_pub, &saved_emu, Some(&saved_ctx))
            .unwrap();
        target.set_uart_stdout(false);

        let exit = target.run().unwrap();
        assert!(
            matches!(exit, VcpuExit::Shutdown),
            "expected Shutdown, got {exit:?} at pc={:#x}, uart={:?}, state={:?}",
            target.current_pc(),
            String::from_utf8_lossy(&target.uart0_output()),
            target.get_state().unwrap(),
        );
        assert_eq!(target.uart0_output(), b"K");
    }
}

#[test]
fn arm926_runtime_ram_matches_atags_stack_and_physical_bus() {
    // At 128 MiB an access to the first byte past RAM must take Data Abort
    // through the vector at 0x10. The old padded backing silently accepted it.
    for (size, bytes) in [
        (None, 0x0800_0000u32),
        (Some("128M"), 0x0800_0000),
        (Some("134217729"), 0x0800_1000),
        (Some("256M"), 0x1000_0000),
    ] {
        let kernel = compile_arm926_elf(
            "ram_size",
            &format!(
                r#"
            __asm__(
                ".section .text.entry, \"ax\"\n"
                ".global _start\n"
                "_start:\n"
                "ldr r6, =0x101f1000\n"
                "ldr r3, =275\n"
                "cmp r1, r3\n"
                "moveq r6, #0x16000000\n"
                "ldr r4, [r2, #28]\n"         /* ATAG_MEM.size */
                "ldr r7, ={bytes}\n"
                "cmp r4, r7\n"
                "bne fail\n"
                "sub r3, r4, #16\n"
                "cmp sp, r3\n"
                "bne fail\n"
                "str r4, [r4, #-4]\n"         /* final RAM word */
                "cmp r6, #0x16000000\n"
                "addeq r7, r7, #0x80000000\n" /* Integrator SDRAM alias */
                "ldr r3, [r7, #-4]\n"
                "cmp r3, r4\n"
                "bne fail\n"
                "cmp r4, #0x10000000\n"
                "beq pass\n"                   /* MMIO starts here */
                "mov r1, #0x10\n"
                "ldr r0, =0xe51ff004\n"        /* ldr pc,[pc,#-4] */
                "str r0, [r1]\n"
                "ldr r0, =pass\n"
                "str r0, [r1, #4]\n"
                "str r0, [r7]\n"
                "fail: mov r0, #70\n"
                "b finish\n"
                "pass: mov r0, #80\n"
                "finish: str r0, [r6]\n"
                "mov r0, #10\n"
                "str r0, [r6]\n"
                "ldr r1, =0x1000e000\n"
                "ldr r0, =0xdead0ff0\n"
                "str r0, [r1]\n"
                "b .\n"
            );
        "#
            ),
        );
        for board in ["versatile-pb", "integrator-cp"] {
            let boot = |memory: Option<&str>| {
                let mut cmd = Command::new("timeout");
                cmd.args([
                    "10s",
                    env!("CARGO_BIN_EXE_rax"),
                    "--arch",
                    "armv5tej",
                    "--backend",
                    "emulator",
                    "--arm-board",
                    board,
                    "--kernel",
                ])
                .arg(&kernel);
                if let Some(size) = memory {
                    cmd.args(["--memory", size]);
                }
                cmd.output().unwrap()
            };
            let output = boot(size);
            assert!(
                output.status.success()
                    && String::from_utf8_lossy(&output.stdout)
                        .lines()
                        .any(|line| line == "P"),
                "{board} {size:?}: {output:?}"
            );
            if size.is_none() {
                let bad = boot(Some("257M"));
                assert!(
                    !bad.status.success()
                        && String::from_utf8_lossy(&bad.stderr).contains("256 MiB"),
                    "{bad:?}"
                );
            }
        }
        let _ = std::fs::remove_file(kernel);
    }
}

#[test]
fn arm926_loader_validates_layout_before_writing_and_patches_the_dtb() {
    use rax::config::Address;
    use rax::machine::arm926_boot::load_arm926_board_image;
    let base = std::env::temp_dir().join(format!("rax_arm926_layout_{}", std::process::id()));
    let (kernel, dtb, initrd) = (
        base.with_extension("bin"),
        base.with_extension("dtb"),
        base.with_extension("initrd"),
    );
    std::fs::write(&kernel, [0; 32]).unwrap();
    std::fs::write(&initrd, b"ARM926").unwrap();
    let mem = GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 16 << 20)]).unwrap();
    for (board, build) in [
        (
            Arm32BoardKind::VersatilePb,
            build_versatilepb_dtb as fn(u64, Option<&str>, Option<(u32, u32)>) -> Vec<u8>,
        ),
        (Arm32BoardKind::IntegratorCp, build_integratorcp_dtb),
    ] {
        let mut cfg = make_board_config(board, kernel.clone(), None, None);
        let load = |cfg: &VmConfig| load_arm926_board_image(board, &mem, cfg);
        let sentinel = 0xdead_beefu32;
        mem.write_obj(sentinel, GuestAddress(0x8000)).unwrap();
        for start in [0x00ff_fff0, u64::MAX - 7] {
            cfg.arm_load_addr = Some(Address(start));
            assert!(load(&cfg).is_err());
        }
        cfg.arm_load_addr = None;
        cfg.arm_entry = Some(Address(0x0100_0000));
        cfg.arm_load_addr = Some(Address(0x8000));
        assert!(load(&cfg).is_err());
        cfg.arm_entry = None;
        cfg.arm_dtb = Some(dtb.clone());
        std::fs::write(&dtb, [0xd0, 0x0d, 0xfe, 0xed]).unwrap();
        assert!(load(&cfg).is_err());
        assert_eq!(mem.read_obj::<u32>(GuestAddress(0x8000)).unwrap(), sentinel);

        std::fs::write(&dtb, build(256 << 20, None, None)).unwrap();
        let info = load(&cfg).unwrap();
        let expected = build(16 << 20, None, None);
        let mut actual = vec![0; expected.len()];
        mem.read_slice(&mut actual, GuestAddress(info.dtb_addr.unwrap()))
            .unwrap();
        assert_eq!(actual, expected);
        cfg.initrd = Some(initrd.clone());
        cfg.arm_load_addr = Some(Address(0x00fb_f000)); // page selected for the initrd
        assert!(load(&cfg).is_err());
        cfg.arm_load_addr = Some(Address(0x8000));
        assert!(load(&cfg).is_ok());
    }
    for path in [kernel, dtb, initrd] {
        let _ = std::fs::remove_file(path);
    }
}
