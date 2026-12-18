/* Linker script for the bare-metal ARMv5TEJ (ARM926EJ-S / Versatile/PB) microkernel.
 *
 * The rax VMM ("--arch armv5tej --arm-board versatilepb") loads a flat A32
 * binary at RAM base + TEXT_OFFSET = 0x0000_8000 (=entry), MMU off (VA==PA),
 * 128 MiB of RAM at [0x0000_0000, 0x0800_0000), PL011 UART0 at 0x101F_1000,
 * and a synthetic power-off port at 0x1000_E000 (magic 0xDEAD_0FF0). ATAGs
 * live at 0x0000_0100 below the kernel; stack and heap sit high in RAM. */

ENTRY(_start)

SECTIONS
{
    . = 0x00008000;

    .text : {
        *(.text._start)
        *(.text .text.*)
    }

    .rodata : {
        *(.rodata .rodata.*)
    }

    .data : {
        *(.data .data.*)
    }

    .bss : {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        __bss_end = .;
    }

    /* Stack grows down from 0x0700_0000 within 128 MiB SDRAM. */
    . = 0x07000000;
    __stack_top = .;

    /* 24 MiB heap at [0x0500_0000, 0x0680_0000). */
    . = 0x05000000;
    __heap_start = .;
    . = 0x06800000;
    __heap_end = .;

    /DISCARD/ : {
        *(.comment)
        *(.note*)
        *(.eh_frame*)
        *(.ARM.exidx*)
        *(.ARM.attributes)
    }
}
