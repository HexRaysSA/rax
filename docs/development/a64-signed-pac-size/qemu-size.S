// EL1 guest of QEMU's virt board. It runs each instruction of `words` with the
// address of `data` in X0, and prints one character for each: E when it executed,
// U when it raised an Undefined exception (ESR_EL1.EC = 0), X for another
// exception.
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
    adr x0, data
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

.balign 16
data:
    .quad 0, 0

words:
    // Controls: LDRAA and LDRAB X1, [X0], both with writeback, and UDF.
    .word 0xf8200401, 0xf8a00401, 0xf8200c01, 0xf8a00c01, 0x00000001
    // The same loads with size = 0, 1 and 2.
    .word 0x38200401, 0x38a00401, 0x38200c01, 0x38a00c01
    .word 0x78200401, 0x78a00401, 0x78200c01, 0x78a00c01
    .word 0xb8200401, 0xb8a00401, 0xb8200c01, 0xb8a00c01
    .word 0
