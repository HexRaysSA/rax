// EL1 guest of QEMU's virt board. It runs each instruction of `words` and
// prints one character for each: E when it executed, U when it raised an
// Undefined exception (ESR_EL1.EC = 0), X for another exception.
.global _start
_start:
    adr x0, vectors
    msr vbar_el1, x0
    isb
    mov x20, #0x09000000
    adr x21, words
next:
    ldr w22, [x21], #4
    cbz w22, done
    adr x23, slot
    str w22, [x23]
    dc cvau, x23
    dsb ish
    ic ivau, x23
    dsb ish
    isb
    mov w24, #'E'
    mov x0, #0
slot:
    nop
    strb w24, [x20]
    b next
done:
    mov w0, #'\n'
    strb w0, [x20]
    ldr w0, =0x84000008
    hvc #0
    b .

handler:
    mrs x25, esr_el1
    lsr x25, x25, #26
    mov w24, #'U'
    cbz x25, 1f
    mov w24, #'X'
1:
    mrs x25, elr_el1
    add x25, x25, #4
    msr elr_el1, x25
    eret

.balign 2048
vectors:
.rept 16
    b handler
    .balign 128
.endr

.balign 4
words:
    // Controls: ADDG, SUBG and ADD with zero fields, and UDF.
    .word 0x91800000, 0xd1800000, 0x91000000, 0x00000001
    // ADDG and SUBG with op3 = 1, 2 and 3.
    .word 0x91804000, 0x91808000, 0x9180c000
    .word 0xd1804000, 0xd1808000, 0xd180c000
    .word 0
