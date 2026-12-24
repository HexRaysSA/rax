[← Documentation home](../../../../README.md)

# ARM926EJ-S Hardware Jazelle DBX (`CPSR.J = 1`) Architecture

## 1. Scope

ARMv5TEJ (exemplified by the ARM926EJ-S) introduces the **Jazelle Direct Bytecode Execution (DBX)** extension, adding:

1. A third processor instruction-set state encoded by `(CPSR.J, CPSR.T) = (1, 0)` (8-bit big-endian JVM bytecode stream execution).
2. Coprocessor 14 (`opc1 = 7`) configuration and identification registers (`JIDR`, `JOSCR`, `JMCR`).
3. The `BXJ Rm` (`cccc 0001 0010 1111 1111 1111 0010 mmmm`) instruction for entering Jazelle state or falling back to ARM/Thumb software execution.

`rax` models both the CP14/`BXJ` control plane and direct hardware execution of JVM bytecodes in `CPSR.J = 1` state.

---

## 2. CP14 (`opc1 = 7`) Registers

| Instruction | Tuple `(cp, opc1, CRn, CRm, opc2)` | Name | Privilege | Bit Fields & Reset |
|---|---|---|---|---|
| `MRC p14, 7, Rt, c0, c0, 0` | `(14, 7, 0, 0, 0)` | `JIDR` | Privileged read, User read when `CD = 0` | RAX models identity `0x4101_1010`. Writes are undefined. |
| `MRC/MCR p14, 7, Rt, c1, c0, 0` | `(14, 7, 1, 0, 0)` | `JOSCR` | Privileged read/write | Bit 0 (`CD`) disables User JIDR reads and JMCR writes. Bit 1 (`CV`) marks a valid configuration. Both reset to zero. |
| `MRC/MCR p14, 7, Rt, c2, c0, 0` | `(14, 7, 2, 0, 0)` | `JMCR` | Privileged read/write, User write when `CD = 0` | Bit 0 (`JE`) enables Jazelle and resets to zero. Other bits read as zero and ignore writes. |

The control bits and `BXJ` transition follow ARM DDI 0100I, A2-64 and A4-21.
The register allocation, software vectors and accelerated bytecodes below
describe the RAX implementation of the implementation-defined DBX interface.

On cores without `Aarch32Extensions::JAZELLE` (`ARMv4`, `ARMv4T`, `ARMv5T`, `ARMv5TE`, `XScale`, `iwMMXt`), all CP14 `opc1 = 7` instructions and `BXJ` raise `UndefinedInstruction`, and `CPSR.J` (bit 24) is RAZ/WI.

---

## 3. `BXJ Rm` Transition Rules

For `BXJ Rm` with `Rm != 15`, RAX applies these cases in order.

1. With `JMCR.JE = 0`, execute `BX Rm` regardless of `JOSCR.CV`. Bit 0 of
   the target selects Thumb or ARM state. No configuration vector is read.
2. With `JE = 1` and `JOSCR.CV = 0`, read the ARM handler at `[R5 - 4]`.
   A failed read leaves the configuration and branch state unchanged. On
   success, set `CV`, copy the target to `R14`, clear `J` and `T`, and branch
   to `handler & !3`.
3. With `JE = 1` and `CV = 1`, set `J = 1`, clear `T`, and copy the full
   byte address from `Rm` into `R14` and `PC`.

---

## 4. Jazelle DBX Register Convention (`CPSR.J = 1`)

| ARM Register | Jazelle Role | Semantics |
|---|---|---|
| `R0..R3` | Operand Stack Cache | 4-slot circular top-of-stack register cache holding 32-bit Java stack words (64-bit `long`/`double` occupy two slots: low word pushed/popped consistently with `R6` memory layout). |
| `R4` | Stack Cache State | `bits[1:0]`: `top` index in `0..=3` (next free slot / modular cursor); `bits[4:2]`: `depth` in `0..=4` (number of valid cached words currently in `R0..R3`). |
| `R5` | Handler Table Base | Points to a 256-entry table of 32-bit ARM handler addresses (`[R5 + opcode * 4]` for `opcode in 0x00..=0xFF`). The Configuration Invalid vector is at `[R5 - 4]`. RAX also defines `[R5 - 8]` for NullPointerException (`NPE`) and `[R5 - 12]` for ArrayIndexOutOfBoundsException (`AIOOBE`), but never branches to them. Object and array bytecodes trap to their opcode handlers instead. |
| `R6` | `JSP` (Java Stack Pointer) | Upward-growing pointer to spilled 32-bit Java operand stack words in memory (`*R6++` on cache spill when `depth == 4`; `*--R6` on cache fill when `depth == 0`). |
| `R7` | `JVars` (Java Local Variables) | Base pointer to the current frame's 32-bit local variable array (`local[i]` lives at `[R7 + i * 4]`). |
| `R8..R11` | VM Scratch / Context | Preserved untouched by hardware bytecode execution for the JVM runtime (`self`/`env`/constant-pool cache). |
| `R12`, `R13` | Scratch / ARM `SP` | Preserved untouched by hardware bytecode execution (`R13` remains the active mode's C/ARM stack pointer). |
| `R14` | `JPC` (Java Program Counter) | Byte address of the current/resuming JVM bytecode; updated identically with `R15` on every software trap or exception exit. |
| `R15` | `PC` | Active byte-aligned fetch cursor in `CPSR.J = 1` state. |

### Stack-Cache Spill/Fill & Software Trap Normalization

- Pushing a word `val`:
  - If `depth == 4`: spill oldest cached slot `R[top]` to `[R6]`, advance `R6 += 4`, write `R[top] = val`, advance `top = (top + 1) & 3` (`depth` stays `4`).
  - Else (`depth < 4`): write `R[top] = val`, advance `top = (top + 1) & 3`, `depth += 1`. The oldest cached word is then in slot `(top + 4 - depth) & 3` and the newest (TOS) in slot `(top + 3) & 3`.
- Popping a word:
  - If `depth == 0`: read `val = Mem[R6 - 4]`, `R6 -= 4`, return `val`.
  - Else: `top = (top + 3) & 3`, `depth -= 1`, return `R[top]`.
- **Trap to `[R5 + opcode * 4]`**:
  - Before entering any ARM software bytecode handler, hardware flushes all `depth` cached words from oldest to newest into `[R6]` (`R6 += 4 * depth`, `R4 = 0`) so ARM software handlers always inspect a coherent, contiguous operand stack at `R6` and may re-enter Jazelle cleanly via `BXJ R14` with `R4 = 0`.
- A failed bytecode preserves the faulting register state and leaves all
  staged stores unwritten. System emulation translates and checks each RAM
  or TCM destination before writing. A multiword store that would touch MMIO
  fails before invoking a device. User mode validates the entire writable span.
  This guarantee concerns faults within one instruction. It does not impose
  simultaneous visibility to other CPUs.

### Saved state

Standalone contexts carrying Jazelle controls or saved J bits use `RAXA3208`.
Board contexts use `RAXVPB02` and `RAXICP02`. A context with a nonzero DCC
status or TLB lockdown register uses `RAXA3209`, `RAXVPB03` or `RAXICP03`
instead. ARM926 platform machines always use `RAXSOC01`.

The older tags `RAXA3207`, `RAXVPB01` and `RAXICP01` are readable when both
control registers and every saved J bit are zero. RAX rejects active legacy
Jazelle saves before replacing the running CPU because bit 1 previously had
incompatible meanings.

---

## 5. Hardware-Executed vs Software-Trapped JVM Opcodes

- **Executed directly in hardware (`CPSR.J = 1`)**:
  - Constants: `nop` (`0x00`), `aconst_null` (`0x01`), `iconst_m1..iconst_5` (`0x02..0x08`), `lconst_0..1` (`0x09..0x0A`), `fconst_0..2` (`0x0B..0x0D`), `dconst_0..1` (`0x0E..0x0F`), `bipush` (`0x10`), `sipush` (`0x11`).
  - Locals: `iload`/`fload`/`aload` (`0x15`,`0x17`,`0x19`), `lload`/`dload` (`0x16`,`0x18`), `iload_0..3`..`aload_0..3` (`0x1A..0x2D`), `istore`/`fstore`/`astore` (`0x36`,`0x38`,`0x3A`), `lstore`/`dstore` (`0x37`,`0x39`), `istore_0..3`..`astore_0..3` (`0x3B..0x4E`), `iinc` (`0x84`), and `wide` (`0xC4`) 16-bit index forms.
  - Stack manipulation: `pop` (`0x57`), `pop2` (`0x58`), `dup` (`0x59`), `dup_x1` (`0x5A`), `dup_x2` (`0x5B`), `dup2` (`0x5C`), `dup2_x1` (`0x5D`), `dup2_x2` (`0x5E`), `swap` (`0x5F`).
  - Integer ALU, shifts, bitwise, & conversions: `iadd` (`0x60`), `ladd` (`0x61`), `isub` (`0x64`), `lsub` (`0x65`), `imul` (`0x68`), `ineg` (`0x74`), `lneg` (`0x75`), `ishl` (`0x78`), `lshl` (`0x79`), `ishr` (`0x7A`), `lshr` (`0x7B`), `iushr` (`0x7C`), `lushr` (`0x7D`), `iand` (`0x7E`), `land` (`0x7F`), `ior` (`0x80`), `lor` (`0x81`), `ixor` (`0x82`), `lxor` (`0x83`), `i2l` (`0x85`), `l2i` (`0x88`), `i2b` (`0x91`), `i2c` (`0x92`), `i2s` (`0x93`), `lcmp` (`0x94`).
  - Control flow (big-endian signed 16-bit / 32-bit offsets relative to opcode `JPC`): `ifeq..ifle` (`0x99..0x9E`), `if_icmpeq..if_icmple` (`0x9F..0xA4`), `if_acmpeq..if_acmpne` (`0xA5..0xA6`), `goto` (`0xA7`), `tableswitch` (`0xAA`), `lookupswitch` (`0xAB`), `ifnull` (`0xC6`), `ifnonnull` (`0xC7`), `goto_w` (`0xC8`).
- **Dispatched to `[R5 + opcode * 4]` ARM software handlers**:
  - Every other opcode: division (`idiv`, `ldiv`, `irem`, `lrem`), `lmul`, FP arithmetic, conversions and comparisons, constant pool & object/field/array/method/synchronization/return/throw opcodes (`ldc*`, `*aload`, `*astore`, `arraylength`, `get*`, `put*`, `invoke*`, `*return`, `new*`, `athrow`, `checkcast`, `instanceof`, `monitorenter`/`exit`, `jsr*`, `ret`, `breakpoint`, `impdep1`, `impdep2`, and unassigned `0xCB..0xFD`).
  - Some forms of the direct opcodes: `wide` with a sub-opcode that is not a load, a store or `iinc`, such as `wide ret`; `tableswitch` with `low > high`; and `lookupswitch` with a negative pair count.

---

## 6. Interrupts, Aborts, and Exception Return

- Asynchronous `IRQ`/`FIQ` or synchronous `PrefetchAbort`/`DataAbort` occurring while `CPSR.J == 1`:
  - Saves `SPSR_<mode>` with `J = 1, T = 0`.
  - Clears `CPSR.J = 0`, sets `CPSR.T = SCTLR.TE` (`0` on ARM926EJ-S), sets `R14_usr/svc` (`JPC`) if needed, and writes banked `LR_irq = JPC + 4`, `LR_fiq = JPC + 4`, `LR_abt = JPC + 8` (data abort) or `JPC + 4` (prefetch abort).
  - Standard ARM exception returns (`SUBS pc, lr, #4`, `SUBS pc, lr, #8`, `LDMFD sp!, {..., pc}^`) copy `SPSR_<mode>` back to `CPSR` (restoring `CPSR.J = 1` without word-masking the byte-aligned `JPC`!), seamlessly resuming JVM bytecode execution at the exact interrupted `JPC`.
