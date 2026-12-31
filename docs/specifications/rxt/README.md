# RAX execution recordings (`.rxt`)

Version 0.1, a draft. A reader accepts only the draft version that it was
written for. Version 1.0 will be the first one that later readers must accept.

A recording holds the instructions that a guest executed, in order, and the
register and memory values that they produced. The format has two aims: a small
file, and answers to common questions without reading most of it. A reader needs
neither a disassembler nor an emulator.

[`crates/record`](../../../crates/record/src/lib.rs) is the reference
implementation. Where it and this document disagree, one of them has a defect.
The [vectors](#conformance) decide which files a reader has to accept and what
it has to find in them.

- [Idea](#idea)
- [Terms](#terms)
- [Primitives](#primitives)
- [File](#file)
- [Pages](#pages)
- [Configuration](#configuration-page-kind-1)
- [Lanes](#lane-pages-kinds-2-and-6)
- [Code pages](#code-page-kind-3)
- [Rules](#rules)
- [Chunks](#chunk-page-kind-4)
- [Index](#index-page-kind-5)
- [Contents of memory](#contents-page-kind-8)
- [Directory and recovery](#directory-page-kind-7-and-footer)
- [Conformance](#conformance)
- [Measurements](#measurements)
- [Sources](#sources)

## Idea

A trace of rows stores for every executed instruction what it did. Most of that
follows from the instruction and from values that are already known. A recording
therefore stores three things:

1. **Forms.** A static instruction with the accesses and register changes that it
   makes. Each value of a form has a *rule*, such as "the value of `rbx` plus 8"
   or "what the last write to this address stored".
2. **The path.** Each form lists its followers. Only where a form has more than
   one does the path say which one came next.
3. **Failures.** Values that their rule does not compute, by form and value.

The recorder finds the rules by trying them. It checks every rule against every
execution, so a wrong rule makes the file larger but never makes it wrong.

## Terms

| Term | Meaning |
|---|---|
| Cell | A 64-bit unit of the register file. Wide registers use several cells. |
| Site | Address, bytes, mode and control flow of a static instruction. Changed code makes a new site. |
| Form | A site with a fixed list of accesses and changed cells, and a rule for each value. One site can have several forms. |
| Context | A guest thread or a virtual CPU, with its own registers. |
| Lane | A sequence of instructions with an exact order. A process, a worker thread or a machine records one. |
| Chunk | Consecutive instructions of a lane. It can be read with only the forms before it. |
| Epoch | A number that orders chunks of different lanes. A chunk with a lower epoch ended earlier. |
| Window | One of the periods in which recording was on. |

## Primitives

All fixed-width integers are little-endian.

- **varint**: seven bits per byte, least significant first. Bit 7 is set in every
  byte except the last. The value must fit in 64 bits. A reader accepts longer
  encodings than necessary.
- **signed**: a varint of `(v << 1) ^ (v >> 63)`.
- **ascending list**: every number as a varint of its distance from the previous
  number plus one; the first is stored as it is.
- **count**: a varint that is followed by that many elements. A reader must
  reject a count that the remaining bytes cannot hold.

Where this document says that something is an error, a reader must reject the
page. Bytes that are left over at the end of a stream are an error, and so is a
stream that ends early.

## File

```text
file header | page | page | ... | directory page | footer
```

Pages follow each other without gaps. The recorder only appends: it never
changes a byte that it has written.

The file header has 32 bytes:

| Offset | Size | Field |
|---:|---:|---|
| 0 | 8 | `89 52 58 54 0D 0A 1A 0A` |
| 8 | 2 | Major version, 0 |
| 10 | 2 | Minor version, 1 |
| 12 | 4 | `0x01020304`, to detect a wrong byte order |
| 16 | 8 | Mandatory features. A reader rejects a file with a bit it does not know. |
| 24 | 8 | Optional features. A reader ignores bits it does not know. |

No feature is defined yet.

## Pages

A page has a header of 64 bytes, a table of streams, and the streams.

| Offset | Size | Field |
|---:|---:|---|
| 0 | 4 | `RXTP` |
| 4 | 1 | Kind |
| 5 | 1 | Bit 0: a reader that does not know the kind must reject the file. The other bits are zero. |
| 6 | 2 | Zero |
| 8 | 4 | Lane |
| 12 | 4 | Number of streams |
| 16 | 8 | Bytes after the header |
| 24 | 8 | Base, whose meaning depends on the kind |
| 32 | 32 | SHA-256 of the first 32 bytes of the header and everything after the header |

An entry of the stream table has 12 bytes: identifier (2), packing (1), zero (1),
unpacked length (4), stored length (4). The streams follow in the order of the
table and fill the page. Packing 0 stores the bytes as they are, 1 is one
[zstd](https://www.rfc-editor.org/rfc/rfc8878) frame. An unpacked stream has at
most 2^28 bytes. An identifier occurs at most once. A missing stream is an empty
one, and a reader ignores streams that this document does not define.

Kinds other than those below are errors when bit 0 is set. Otherwise the page is
skipped.

## Configuration page (kind 1)

The first page of every file, and only the first. Lane and base are zero.

**Stream 1, architecture:** instruction set (1 byte), one plus the cell of the
status flags or zero (varint, below 2^15), number of registers (count), and for
each register its name (count and UTF-8 bytes), class (1 byte: 0 scalar, 1 flags,
2 vector) and width in bits (varint, 1 to 4096). A register uses the next
`ceil(width / 64)` cells, least significant first. There are fewer than 2^14
cells.

| Instruction set | Code | Flag layout |
|---|---:|---|
| x86-64 and i386 | 1 | x86 |
| AArch64 | 2 | Arm |
| AArch32 | 3 | Arm |
| RV64 | 4 | none |
| Cortex-M | 5 | Arm |
| Hexagon | 6 | Arm |
| eBPF and SBPF | 7 | none |

The layout applies only when a flags cell exists; without one it is "none".

**Stream 2, capture:** profile (1 byte: 1 coverage, 2 instructions, 3 standard,
4 full), capabilities (varint), instructions of a full chunk (varint, below
2^32). The profile is what was asked for. The capabilities are what the file
contains; a reader must show everything else as unavailable:

| Bit | Capability |
|---:|---|
| 0 | Sites have their bytes. |
| 1, 2, 3 | Every change of scalar registers, flags, vector registers. |
| 4, 5 | Address and contents of every read, every write. |
| 6 | Memory that changes outside the recorded instructions is reported, with the exceptions in [Restoring memory](#restoring-memory). |
| 7 | Addresses of accesses are physical. |
| 8, 9 | The modules and the mappings that each instruction found are reported as [system events](#system-events). |
| 10, 11 | [Events](#system-events) 72 and 73 for calls, 74 and 75 for exceptions. |
| 12 | The lanes ran one after the other, so epochs order them exactly. |
| 13 | Instructions that did not simply retire have an [outcome](#events). |
| 14 | An instruction followed the previous one of its context directly, unless a gap or a window lies between them. |
| 15 | Registers that change outside the recorded instructions are reported. |
| 16 | The privilege and the translation tables of each instruction are reported as [events](#system-events) 65 and 66. |
| 17 | Events 76 and 77 for threads and processes, 78 for CPUs. |
| 18 | The memory is that of a [machine](#memory-of-machines): events 79 tell where the pages of the accesses are, and can tell those of the instructions. Events 80 tell what else changes the memory. |
| 19 | [Checkpoints](#checkpoints): from the start of each window on, events 81 tell what the memory has that no instruction has used. |

RAX sets bits 13 and 14 in every recording, bits 8 to 11 and 17 in those of
programs, and bits 16 and 17 in those of machines. Bit 11 is also set for machines
other than Hexagon. Bits 1 to 6, 15, 18 and 19 depend on the profile and on the CPU
of the guest. Bit 0 is missing if the instruction bytes were left out, as the
`coverage` profile does. RAX never sets bits 7 and 12. Bit 19 comes only with bits
4 to 6. Programs have registers and memory accesses for every CPU. Machines have
both, the accesses with bit 18, except that Hexagon and Cortex-M have neither, and
the GSC board has no accesses. Bit 6 is missing when several threads or processors
run at the same time. A machine can have an event 67 without bit 8: the user has
named this image, and nothing is known about others. Bits 13 and 14 are missing
where a recording was made from another trace that does not tell.

**Stream 3, properties:** pairs of names and values, each a count and UTF-8
bytes. They are for people and do not influence reading.

## Lane pages (kinds 2 and 6)

Kind 2 starts a lane and precedes its other pages. Pages of different lanes may
alternate.

- Stream 1 is empty, or holds the origin of the lane: a lane, an instruction of
  that lane, and a number of forms (varints). The lane then continues where its
  origin was before that instruction, with the same contexts and registers. Its
  first forms are those of the origin. It counts instructions and chunks from
  zero. A process fork makes such a lane.
- Stream 2 is a name in UTF-8.

Kind 6 is the last page of a lane. Its base is the number of instructions. A lane
without it was interrupted, and everything before that point is valid.

- Stream 1: reason (1 byte), forms including those of the origin (varint), chunks
  (varint), and instructions that retired before the end of the recording but were
  not recorded, if that is known (varint).
- Stream 2: details in UTF-8.

| Reason | Meaning |
|---:|---|
| 1 | The recorder was asked to finish. |
| 2, 3, 4, 5 | End address, limit of instructions, size or windows. |
| 6 | Cancelled by the user. |
| 7 | The guest or the process ended. |
| 8 | The recorder failed. |
| 9 | The start condition was never met. |
| 10 | Execution continued in a way that cannot be recorded. |
| 11 | The recording was made from another trace, which does not tell whether a part is missing. |

## Code page (kind 3)

Defines forms of a lane, numbered from the base of the page on. The pages of a
lane define its forms without gaps, before the first chunk that uses them.

| Stream | Contents |
|---:|---|
| 1 | Number of forms (varint) |
| 2 | Addresses, each a signed distance from the end of the previous site; the first from zero. The end of a site is its address plus its number of bytes. |
| 3 | For each form its number of bytes (at most 32), mode, and control flow, one byte each |
| 4 | The bytes of all sites |
| 5 | For each form the number of accesses (varint, at most 8), one byte per access, the number of changed cells (count), and the cells (varints) |
| 6, 7, 8 | Operations, operands and constants of the [rules](#rules) |

An access byte holds the size, 1 to 64, and bit 7 for a write. Larger accesses,
and instructions with more than eight, use [transfer events](#events). A form
changes a cell at most once.

The mode depends on the instruction set. For x86 it is the width of the mode in
bits (16, 32 or 64). For AArch32 it is 0 for A32, 1 for Thumb and 2 for Jazelle,
whose instructions have no bytes. For AArch64 it is 0 for A64, 4 for A32 and 5
for Thumb. Other instruction sets use 0. Mode 255 means that the mode is not
known.

| Flow | Meaning | Flow | Meaning |
|---:|---|---:|---|
| 0 | unknown | 5 | direct call |
| 1 | sequential | 6 | indirect call |
| 2 | direct jump | 7 | return |
| 3 | conditional jump | 8 | system call, hypercall or software interrupt |
| 4 | indirect jump | | |

The **values** of a form are, in this order: for each access its address,
followed by its contents in units of eight bytes, the last of which may be
shorter; then the new contents of each changed cell. Every value has 64 bits.
Unused upper bits of a unit are zero. Each value has one rule.

## Rules

A rule computes a value from **operands**. Operand `n` is the cell `n` before the
instruction, or, for `n` at or above the number of cells, an earlier value of the
same execution. A rule that names its own or a later value is an error.

### Encoding

1. Stream 6: operation, with bit 7 set when `y` is the constant. This bit is an
   error for operations without `y`.
2. When the operation has `x`, or is `Condition`: one byte in stream 6 with the
   width in bits 0 to 2, the extension of `x` in bits 3 to 5, zero in bit 6, and
   in bit 7 whether step 4 follows. Bit 7 is an error unless `y` is an operand.
3. In stream 7, `x` and then `y`, as far as they are operands (varints below
   65535).
4. If announced, two bytes in stream 6: the extension of `y` (0 to 7), and its
   shift with the kind in bits 6 and 7 and the amount in bits 0 to 5.
5. In stream 7, `z` when the operation has it.
6. In stream 8, the constant (signed) when the operation has one, when it is `Add`
   or `Sub`, or when `y` is the constant.

Fields that are not stored are zero.

### Evaluation

`x` is its operand after extension. `y` is the constant without any change, or
its operand after extension and then shift. `z` is its operand.

| Extension | Result | Extension | Result |
|---:|---|---:|---|
| 0 | all bits | 4 | bits 0 to 15, sign-extended |
| 1 | bits 0 to 31 | 5 | bits 0 to 7 |
| 2 | bits 0 to 31, sign-extended | 6 | bits 0 to 7, sign-extended |
| 3 | bits 0 to 15 | 7 | bits 8 to 15 |

| Width | Bits | How the result joins `old` |
|---:|---:|---|
| 0 | 64 | replaces it |
| 1 | 32 | bits 0 to 31, the others zero |
| 2 | 16 | replaces bits 0 to 15 |
| 3 | 8 | replaces bits 0 to 7 |
| 4 | 8 | replaces bits 8 to 15 |
| 5 | 32 | bits 0 to 31, sign-extended |

`old` is the previous contents of the changed cell, and zero for addresses and
contents of memory. A width is *narrow* when it is 1 or 5.

Shift kinds are 0 left, 1 right, 2 right with sign, 3 rotate right. An amount of
zero changes nothing. For narrow widths, kinds 1 to 3 act on bits 0 to 31, take
the amount modulo 32 and clear the upper half. Kind 0 always shifts 64 bits.

The result has 64 bits and joins `old` as its width says. For a unit of memory
that has fewer than eight bytes, its upper bits are then cleared. All arithmetic
wraps.

`count` is `y` modulo 32, or modulo 64 for width 0. `c` is the constant.
"32-bit if narrow" means that the operands are their bits 0 to 31.

| Code | Operation | Operands | Result |
|---:|---|---|---|
| 0 | `Stored` | | none; the chunk stores the value |
| 1 | `Memory` | | what the [shadow](#memory-shadow) holds; only for contents of a read |
| 2 | `Const` | `c` | `c`, regardless of the width |
| 3 | `Add` | `x y` | `x + y`, plus `c` if `y` is an operand |
| 4 | `Sub` | `x y` | `x - y`, plus `c` if `y` is an operand |
| 5 | `SubReverse` | `x y` | `y - x` |
| 6, 7, 8 | `And`, `Or`, `Xor` | `x y` | bitwise |
| 9 | `AndNot` | `x y` | `x & ~y` |
| 10 | `Mul` | `x y` | `x * y` |
| 11, 12 | `MulHigh`, `MulHighSigned` | `x y` | upper half of the unsigned or signed product; 32-bit if narrow |
| 13, 14 | `MulAdd`, `MulSub` | `x y z` | `z + x * y`, `z - x * y` |
| 15, 16, 17 | `ShiftLeft`, `ShiftRight`, `ShiftRightSigned` | `x y` | the 64 bits of `x` shifted by `count` |
| 18 | `RotateLeft` | `x y` | `x` rotated by `count`; 32-bit if narrow |
| 19, 20, 21 | `Field`, `FieldSigned`, `FieldInsert` | `x c` | see below |
| 22 | `Extract` | `x y c` | bits from `c` on of the pair with `x` above `y`: 64-bit halves and `c` modulo 64, or if narrow `(x << 32 \| y[31:0]) >> (c mod 32)` |
| 23, 24 | `Select`, `SelectIncrement` | `x y c` | `x` if condition `c` holds, otherwise `y` or `y + 1` |
| 25 | `Condition` | `c` | 1 if condition `c` holds, otherwise 0 |
| 26, 27 | `AddCarry`, `SubBorrow` | `x y` | `x + y + carry`, `x - y - borrow` |
| 28 | `SwapBytes` | `x` | bytes reversed; 32-bit if narrow |
| 29, 30 | `TrailingZeros`, `LeadingZeros` | `x` | number of zero bits; 32-bit if narrow |
| 31, 32 | `Less`, `Below` | `x y` | 1 if `x < y`, signed or unsigned, otherwise 0 |
| 33 | `Halves` | `x y c` | lower half: half `c[0]` of `x`; upper half: half `c[1]` of `y` |
| 34 | `AddHalves` | `x y` | both 32-bit halves added separately |
| 35 to 38 | `AddDouble`, `SubDouble`, `MulDouble`, `DivDouble` | `x y` | binary64 |
| 39 | `FusedDouble` | `x y z c` | `±x * y ± z` rounded once; `c[0]` negates `x`, `c[1]` negates `z` |
| 40, 41, 42 | `AddSingles`, `SubSingles`, `MulSingles` | `x y` | binary32 in both halves |
| 43 to 56 | flags | | see below |
| 57 | `RotateRight` | `x y` | `x` rotated by `count`; 32-bit if narrow |
| 58, 59 | `Divide`, `DivideSigned` | `x y z c` | see below |
| 60, 61 | `Remainder`, `RemainderSigned` | `x y z c` | see below |

Floating-point operations round to nearest, ties to even, and keep subnormal
numbers. Hosts give different bits to a NaN, so a result that is one always has the
bits `0x7ff8000000000000`, or `0x7fc00000` in a half.

**Fields.** The operand size is 64 bits for width 0 and 32 otherwise, where `x`
has its bits 0 to 31. `first` is `c[5:0]` and `last` is `c[13:8]`. If
`last >= first`, the field is `x[last:first]` and moves to bit 0. Otherwise the
field is `x[last:0]` and moves to bit `(size - min(first, size)) mod 64`. `Field`
clears the other bits, `FieldSigned` extends the sign of the field to bit 63
before the move, and `FieldInsert` keeps the other bits of `old`.

**Divisions.** `x`, `y` and `z` are reduced to the width. The dividend is `x`, or
if `c[0]` is set the pair with `z` above `x`. The quotient is rounded towards
zero and truncated to 64 bits, and the remainder has the sign of the dividend. A
divisor of zero gives zero. The signed forms extend the signs of dividend and
divisor first; the smallest dividend of 128 bits divided by -1 wraps.

### Flags

| Layout | Carry | Zero | Sign | Overflow | Others |
|---|---:|---:|---:|---:|---|
| x86 | 0 | 6 | 7 | 11 | parity 2, half carry 4 |
| Arm | 29 | 30 | 31 | 28 | |

`carry` is the carry flag. `borrow` is the carry flag for x86 and its opposite for
Arm. Both are zero without a layout. `Select`, `Condition`, `AddCarry` and
`SubBorrow` use the flags cell before the instruction. The operations below use
`old`, which is the same cell in all rules that a recorder makes.

Condition `c[3:0]` is the low nibble of the x86 `Jcc` opcodes, or the condition
field of Arm, where 14 and 15 always hold. No condition holds without a layout.

Flag operations reduce `x` and `y` to the width and return `old` with changed
status bits. The width does not affect how their result joins `old`. Without a
layout they change the flags of the x86 layout.

| Code | Operation | Result `r` from which the flags follow |
|---:|---|---|
| 43, 44 | `FlagsAdd`, `FlagsSub` | `x + y`, `x - y` |
| 45 | `FlagsAnd` | `x & y`; carry, overflow and half carry are zero |
| 46, 47 | `FlagsIncrement`, `FlagsDecrement` | `x + 1`, `x - 1`; the x86 layout keeps the carry |
| 48, 49 | `FlagsAddCarry`, `FlagsSubBorrow` | `x + y + carry`, `x - y - borrow`, with the carry flag of `old` |
| 50, 51, 52 | `FlagsShiftLeft`, `FlagsShiftRight`, `FlagsShiftRightSigned` | shifts of `x` |
| 53, 54 | `FlagsRotateLeft`, `FlagsRotateRight` | rotations of `x` |
| 55 | `FlagsMul` | carry and overflow of the x86 layout, also for Arm, are set if the signed product does not fit in the width; the other flags stay |
| 56 | `FlagsConditional` | see below |

- Zero, sign, and for x86 the parity of the lowest byte (1 for an even number of
  ones) follow from `r`. The half carry is bit 4 of `x ^ y ^ r`.
- An addition sets carry when it exceeds the width. A subtraction sets it for x86
  when it borrows and for Arm when it does not. Overflow is that of the signed
  operation.
- Shifts and rotations use the x86 layout. Their count is `y` modulo 32, or
  modulo 64 for 64 bits. A count of zero changes no flag. Carry is the last bit
  that was shifted out, or zero for a left shift by more than the width. After a
  shift the half carry is zero, and overflow is zero unless the count is one:
  then it is `sign(r) ^ carry` for left, the sign of `x` for right, and zero for
  right with sign.
- A rotation takes the count modulo the width for the bits and changes only
  carry, to bit 0 of `r` for left and to its highest bit for right, and for a
  count of one overflow: `sign(r) ^ carry` for left, and the exclusive or of the
  two highest bits for right.
- `FlagsConditional` tests condition `c[3:0]` on the flags before the
  instruction. If it holds, it acts as `FlagsAdd`, or as `FlagsSub` if `c[8]` is
  set, with `c[20:16]` as `y` if `c[9]` is set. Otherwise it puts `c[7:4]` into
  bits 28 to 31 of `old`.

## Chunk page (kind 4)

The base is the number of instructions of the lane before the chunk. A chunk has
fewer than 2^24 instructions, and may have none. An instruction is identified by
its **position** in the chunk.

| Stream | Contents |
|---:|---|
| 1 | Varints: instructions, first form, epoch, window at the start, number of contexts, number of events, and 1 if the chunk has a barrier, otherwise 0 |
| 2 | For each context its number (varint, below 2^63) and its registers |
| 3 | Forms that occur (count and ascending list). Below, **local form** `n` is entry `n` of this list. |
| 4 | Followers of each local form |
| 5 | Choices between them |
| 6, 7, 8 | [Events](#events) |
| 9, 10 | [Columns](#columns) and positions of failures |
| 11 to 16 | Values of the columns |
| 17 | Memory pages of 4096 bytes that the chunk used: ascending varints `distance << 2 \| uses`, with uses 1 for read and 2 for changed |

A chunk has a barrier when memory may have changed that stream 17 does not list.

### Registers

One bit for every cell, least significant bit first, in `ceil(cells / 8)` bytes,
says whether its contents are known. The contents of each known cell follow in 8
bytes. The bits after the last cell are zero.

There is at least one context, and none is listed twice. The first one runs at the
start. The others follow in the order in which they first run, each with its
registers at that time. A cell becomes known here, through register events, and
when a form changes it. A rule that uses an unknown cell finds zero. A recorder
must therefore not use a rule that keeps a part of an unknown cell.

Context 2^63 - 1 stands for contexts that the source of a recording did not tell
apart. Its instructions may come from several threads, processors or processes,
so that one need not follow the other.

### Path

Stream 4 has for each local form the number of its followers (count) and each
follower as a signed distance from the form itself. Zero followers stand for one:
the next local form, which need not exist.

The path starts at the first form. After a form with one follower comes that
follower. Otherwise the next number of stream 5 selects it: one byte below 255, or
255 and a varint with the rest. After the last instruction there is no choice. A
path that leaves the list of local forms is an error.

### Events

Stream 6 has for each event the distance from the previous position (varint).
Stream 7 has its code (varint, below 2^16) and the length of its payload (varint).
Stream 8 has the payloads.

An event at position `p` happens before instruction `p`, or after the last one if
`p` is the number of instructions. Exceptions are the transfers, which are codes
5, 6, 7, 11 and 12, and code 9: they describe instruction `p` itself. Transfers
come after all other events of their position and take effect together with the
instruction.

| Code | Event | Payload | Effect |
|---:|---|---|---|
| 1 | Switch | context | The context continues. Its registers are those that it had, or those of stream 2 if it runs for the first time in the chunk. |
| 2 | Registers | pairs of cell (varint) and contents (8 bytes) | Cells change and become known. |
| 3 | Memory | address, then bytes | The shadow holds the bytes. |
| 4 | Memory unknown | address, length | The shadow forgets the bytes. The range does not wrap: it ends before address 2^64 - 1 at the latest. |
| 5, 6 | Transfer, read and write | address, then bytes | The shadow holds the bytes. |
| 7 | Known transfer | address, length | A read that returned what the shadow holds. |
| 8 | Window | number | Another window begins. The shadow is cleared. |
| 9 | Outcome | 1 faulted, 2 partial, 3 carried out by the system layer, 4 undone | none |
| 10 | Gap | nothing, or a number of instructions | Execution was left out. The shadow is cleared. |
| 11, 12 | Unknown transfer, read and write | address, length | An access, or a part of one, whose contents were not observed. After a write the shadow forgets the bytes, as with code 4. |

Addresses, lengths and numbers are varints. Codes below 64 that are not listed
are errors. Codes from 64 on are [system events](#system-events). They do not
influence how a chunk is read, so a reader may ignore those that it does not know.

An instruction with the outcome "partial" was interrupted after it had changed
registers or memory. The recording has these changes. One that has only faulted
changed nothing.

A recorder may join neighbouring accesses of one instruction into one transfer. It
keeps their order where one of them writes what another one uses. Otherwise the
reads can come before the writes.

With capability 14, an instruction follows the previous one of the same context
and lane directly, unless a gap or the start of a window lies between them. A window also starts
where a chunk begins in another window than the one in which the previous chunk of
the lane ended. A recording can be limited to some contexts. Instructions of the
others are not in the recording and cause no gap.

### Restoring memory

The shadow serves to decode a chunk. It is empty at the start of each one and does
not tell address spaces apart. A reader that wants the memory that an instruction
finds has to keep more, and must observe the following:

- Accesses and the events 3 and 4 belong to the address space that is active, see
  event 64. The memory of the others stays as it is.
- Event 4 with address 0 and length 2^64 - 1 stands for all memory of the active
  address space. A recorder uses it when the memory may have changed while another
  address space was active.
- After a gap, and at the start of a window, nothing is known about any address
  space. In a lane with an origin, nothing is known at its start either, although
  its registers are.
- Without capability 6, a byte is only known for the instruction that accesses it.
- With capability 6, a byte keeps its contents until an access or an event changes
  it. This does not hold for mappings with the access "shared" of event 69: others
  can change them through another mapping or in another process, without an event.
  A private mapping of a file shows changes of the file until the program has
  written to the page, and these are not reported either.

- Event 81 tells contents of memory, but no change: they are the same before its
  position. Everything above applies to it. In particular, a lane with an origin
  has events 81 of its own, which can name contents of the origin.

A read or an event 81 that contradicts what is known by these rules shows an error
of the recorder. `rax-recording verify` looks for them.

### Checkpoints

A checkpoint is a number of events 81 at one position. They tell what the memory
has there, and event 82 has registers of a processor that have no cells. RAX puts
the first checkpoint of a program in front of the first instruction that a window
has of an address space, and that of a machine behind the first instruction of a
window. With `--record-checkpoint`, others follow at the start of later chunks.

The first checkpoint has:

- for a program all memory of the address space that only this process can change.
  It leaves out shared mappings, and pages of files that the process has not used
  yet. When a page of a file is used for the first time, an event 81 at that
  instruction has its contents. Pages that move get new events as well.
- for a machine all memory that does not belong to a device.

New memory of a program has only zeros. RAX tells this with event 81 also in
recordings without bit 19 that have bits 4 to 6.

### Memory of machines

Programs in a machine reach the same memory through different addresses, and other
memory through the same address. With capability 18, a reader keeps the contents
under their physical addresses, once for the whole lane. It finds the physical
address in this way:

- Accesses and the events 3 and 4 have virtual addresses. Those with bytes in
  several pages are split. A page has 4096 bytes here, also where the tables map
  larger blocks.
- Event 79 tells where a virtual page is. It belongs to the tables that are active
  at its position, see event 65: with the kind 0 to those with this root, with 1 to
  those with this upper root, and with 2 to all tables. It holds from there on,
  also in later chunks, whenever such tables are active, and until another event
  for the same page and tables. An event without a physical page only ends this.
- A recording can also tell the pages of the instructions with events 79, so that a
  reader finds what has written them. RAX does so when a processor enters a page.
  An instruction that selects other tables at the same time leaves this to the next
  one. The place is where loads find the page. While RISC-V machine mode loads with
  the tables of another mode, its instructions are somewhere else.
- A processor that translates nothing has events 79 as well. They count as those of
  a root that no tables have.
- If events of several kinds hold for a page, the lowest kind counts.
- If none holds, it is not known where the page is, nor what an access to it reads
  or changes. This is so for an access without contents, for example when the page
  is not mapped.
- Accesses to a page with the flag for devices neither show nor change memory. What
  they read can be anything, also where a machine has memory at this address.

Everything else follows [the rules above](#restoring-memory), except that a machine
has no address spaces and mappings of a program:

- Event 80 changes physical memory without an access of an instruction. Its causes
  are devices, a debugger, stores with which a processor delivers an exception, and
  status bits that a processor sets in its tables. Those for the tables that an
  instruction uses are in front of this instruction. An instruction that lets a
  device store something does not find the new contents, but the next one does.
- The addresses of events 81 are physical.
- Event 4 with address 0 and length 2^64 - 1, a gap and the start of a window also
  end what events 79 have told.
- A processor can use an old entry of its tables until it gives up its translation.
  RAX reports the new place when the processor does that, or earlier.

The shadow and the lists of pages in chunks and indexes know nothing of this. Their
addresses are virtual, so a page there can stand for several physical ones.

### System events

They tell to what the instructions belong and what surrounds them. Numbers are
varints. Bytes and text (UTF-8) follow their count. More fields can be added at the
end of a payload, which a reader skips.

| Code | Event | Payload |
|---:|---|---|
| 64 | Process | process, address space |
| 65 | Space | 0 without translation, or 1, root, upper root, tag |
| 66 | Privilege | level |
| 67 | Loaded | module, base, size, preferred base, flags (bit 0: the program of the process, or the image named for a machine), format, identity (bytes), SHA-256 of the file (no or 32 bytes), path (text) |
| 68 | Unloaded | module |
| 69 | Mapped | address, length, access, 0 or 1 and the position in the file, name (text) |
| 70 | Unmapped | address, length |
| 71 | Protected | address, length, access |
| 72 | Called | context, 0 or 1 and the number, name (text), count and as many arguments |
| 73 | Returned | context, 0 or 1 and the number, flags (bit 0: failed), value |
| 74 | Exception | context, cause, number, detail, 0 or 1 and an address, source, name (text) |
| 75 | Resumed | context |
| 76 | Thread | context, 0 started, or 1 exited or 2 killed and a status |
| 77 | Process ended | process, 1 exited or 2 killed, status |
| 78 | CPU | processor, 1 started, 2 stopped, 3 reset or 4 saved in a snapshot |
| 79 | Translated | virtual address / 4096, flags (bits 0 and 1: the kind of tables, bit 2: the page is mapped, bit 3: something else than memory answers there), and with bit 2 the physical address / 4096 |
| 80 | Stored | physical address, length, contents (that many bytes, or none if they are not known) |
| 81 | Contents | address, length, 0 if there are only zeros, or else one plus a lane and the offset in the [contents](#contents-page-kind-8) of this lane |
| 82 | System registers | context, count, and for each register its name (text) and contents (bytes, least significant first) |

What events 64 to 71 and 79 describe holds until another one changes it: also in
the chunks that follow, and in lanes that separate later. The state that an
instruction finds is thus the result of these events from the start of its lane up
to its own position. A lane with an origin begins with the state that the origin has
after its events at positions before the instruction of the separation, not at it.
Events 79 and 80 are those of the [memory of a machine](#memory-of-machines), and 81
and 82 those of [checkpoints](#checkpoints).

- **Process** (64) also names the address space to which the following
  instructions and events 67 to 71 belong. Each address space of a lane has its own
  number, modules and mappings. They stay valid while another one is active. A
  process that gets another address space has given up the previous one, for
  example because it runs another program. The process is the one that the emulated
  operating system shows to its programs.
- **Space** (65) has the translation tables that a processor uses for the
  instructions that follow, and **privilege** (66) its privilege. They hold for
  every context of the lane, so a lane with several processors has them again
  whenever processors with others take turns. The root is the physical address of
  the first table. The upper root is that of the tables for the other half of the
  addresses, on Arm processors that have two, and otherwise zero. The tag is the
  PCID or ASID that is active. For Hexagon processors whose software fills the
  translation buffer, the root is zero.
  **The tables are not a process.** The guest can use the same tables for several
  processes, use several for one process, and use the memory of old tables for new
  ones, all without an event.
- **Loaded** (67) is an image file whose code is mapped. A module number is used
  once in a lane and its origins, also when the same file is loaded again. The size
  goes from the first to the last byte, and parts in between can belong to something
  else. A program that runs at `address` executes what the linker has placed at
  `address - base + preferred base`. Formats are 1 ELF, 2 Mach-O, 3 PE and 4 dyld
  shared cache; others are unknown. The identity is the GNU build ID of ELF, the
  UUID of Mach-O and shared caches, or for PE the GUID and age of its debug
  information, else its time stamp and size, as they are in the file. It can be
  empty.
- **Mapped** (69) replaces what was in the range. The access has bits for reading
  (1), writing (2), executing (4) and for memory that is shared (8). The name is the
  path of the file or tells the purpose, and can be empty.
- With bit 8 or 9 of the capabilities, the state is that of the moment when the
  instruction ran. Changes that nothing recorded could observe are reported
  together, and only their result.

Events 72 to 78 happen once, between the instructions around their position. They
name their context, which need not be that of these instructions. A recording has
those that follow a recorded instruction of its thread or processor directly, and
the return from each recorded call. In a window without ranges it also has those
that happen to a thread before its first instruction.

- **Called** (72): the last instruction of the context has called something that
  the emulator does itself, without running instructions. For a system call this
  has the number and the name that the operating system gives it. The arguments are
  the registers for them, or as many as the call uses. Negative numbers, which
  Darwin uses for Mach traps, are stored modulo 2^64. A function of a library that
  the emulator provides has no number, and its name is `MODULE.DLL!Function`. The
  name is empty if none is known.
- **Returned** (73): the context goes on after its call, and `value` is the result
  that it finds. The number is that of the call, or missing if it had none or if it
  is not known. The flag means that the value is known to be an error. A process
  that was forked returns from the call of another one, which its own lane does not
  have. A call without a return before the next one of the context did not return,
  or was made again after a signal.
- **Exception** (74): the context was interrupted at `source` and goes on with a
  handler, if there is one. Causes are 1 the last instruction, 2 an interrupt, 3 a
  signal, also one for a fault of the last instruction, and 4 the last call; others
  are unknown. Number and name are those of the system, for example of the signal.
  The detail is the code of a signal, or the first parameter or code of another
  exception. The address is that of the access that failed. A Unix signal without a
  handler is not reported here, but the end that it causes is. Asynchronous
  procedure calls of Windows are signals with the name `APC`.
- **Resumed** (75): the context gets a state back that was saved for it, usually
  by its last exception. A handler can also leave in another way, for example with
  `longjmp`, which is not visible here.
- **Thread** (76) and **process ended** (77): the first thread of a process has no
  start. The end of a process also ends its threads, which then have no event of
  their own. The status is that of the exit, or the number of the signal that
  killed the thread or process.
- **CPU** (78) is something that the machine does with a processor, whose number is
  that of its context. A processor without an event 1 before its first instruction
  was running when the recording began. After a stop it can start again elsewhere,
  and after a reset it goes on in its initial state. A snapshot does not change the
  processor. Other codes are unknown, and a reader ignores the event.
- **System registers** (82) are what a processor has at one position, and nothing
  tells when they change. They describe the machine, for example the addresses of
  its handlers. The names are those of the processor's manual in lower case.

The meaning of privileges and of exceptions depends on the processor. The number of
an exception is that of the processor, its cause is 1 or 2, and the source is the
address to which the handler can return.

| Processor | Privilege | Exceptions |
|---|---|---|
| x86-64 | Current privilege level, 0 in real mode | Vector. The detail is the error code, or 0. A page fault has the address of the access. The source is a linear address. |
| AArch64, also its AArch32 state | Exception level | 0 synchronous, 1 IRQ, 2 FIQ, 3 SError. The detail is the syndrome register. |
| Other 32-bit Arm | Mode bits of the CPSR, for example `0x10` user and `0x13` supervisor | Offset of the vector divided by 4: 1 undefined, 2 call, 3 prefetch abort, 4 data abort, 5 entry to Hyp mode, 6 IRQ, 7 FIQ. The detail is the fault status register, or the syndrome for Hyp mode. |
| Cortex-M | 0 unprivileged and 1 privileged thread, 2 handler | Number of the exception. The detail of a fault is the configurable fault status register. |
| RV64 | 0 user, 1 supervisor, 3 machine | Cause without the bit for interrupts. The detail is the trap value. |
| Hexagon | 0 user, 1 guest, 2 monitor | Not reported. |

A processor changes its privilege also without an exception, as with `SYSCALL` of
x86-64. Calls of the firmware that RAX provides (SBI for RV64, PSCI for Arm) are
answered without an exception, so there is no event for them, apart from the
processors that they start and stop.

### Memory shadow

The shadow maps addresses to bytes. It is empty at the start of a chunk. A value
of a rule `Memory` is found if the shadow holds all its bytes. Every unit that an
instruction reads or writes is put into the shadow as soon as its value is known.
Addresses wrap at 2^64.

### Columns

Stream 9 lists the values that have a column. For this list, the values of all
local forms are numbered one after the other. An entry has the distance of its
number from the previous number plus one (varint), the codec (1 byte), the number
of stored values (varint), their encoded length (varint), and unless the rule is
`Stored` the number of failures (varint, at most the number of values).

Stream 10 has for each column the executions of its form in which the rule fails,
as an ascending list. The first execution in the chunk is number zero.

The encoded values are in stream 11 for addresses, 12 for contents read, 13 for
contents written, and 14, 15 and 16 for cells of scalar, flag and vector
registers, in the order of the entries.

An execution takes the next value of the column when

- the rule is `Stored`,
- the execution is a failure, or
- the rule is `Memory` and the shadow does not hold all bytes. Such an execution
  is not listed as a failure.

After the last instruction every column must be used up.

### Codecs

`n` is the number of values.

| Codec | Name | Encoding |
|---:|---|---|
| 0 | plain | Width in bytes (1 byte, 1 to 8), then every value in that width |
| 1 | dictionary | Number of entries (count); the entries as varints, each the distance from the previous one, the first from zero; then for each value its entry in one byte, or two if there are more than 256 |
| 2 | context | `ceil(n / 8)` bytes with one bit per value, least significant first; then the differences whose bit is clear, encoded as `signed` numbers without the varint step, as a plain column |

The context codec predicts the difference between a value and the previous one
from the two differences before it, called `a` (the last) and `b`. All state
starts at zero. The table has the smallest power of two that is not below `n`, but
at most 4096 entries. The entry for a difference is

```text
h = ((a * 0x9e3779b97f4a7c15) ^ rotate_left(b, 29)) * 0xd6e8feb86659fd93
entry = (h >> 32) mod size
```

A set bit means that the entry holds the difference. Otherwise the difference is
the next stored one and replaces the entry. A set bit after the last value is an
error. A plain column has its width byte
even if it holds no values.

### Replay

For each position in order:

1. Apply its events up to the first transfer. Registers and shadow are now those
   that the instruction finds.
2. Apply its transfers.
3. Determine the values of the form one after the other. Put each unit of memory
   into the shadow.
4. Give the changed cells their values.

The flags that rules use are those before step 4.

## Index page (kind 5)

Follows every 256 chunks of a lane, and the last ones. The base is the number of
its first chunk. An interrupted lane lacks the index of its last chunks, which a
reader can derive from them.

| Stream | Contents |
|---:|---|
| 1 | For each chunk: instructions (varint), epoch and window as signed distances from those of the previous chunk, and the barrier (1 byte) |
| 2, 3, 4 | Forms (ascending list), their executions (varints), and the set of chunks for each |
| 5, 6, 7 | Memory pages (ascending list), and for each the sets of chunks that read and that changed it |
| 8, 9 | Contexts (ascending list), and the set of chunks in which each ran |
| 10 | For each memory page of stream 5, and each chunk that read or changed it: the [bytes](#used-bytes) that it used |

Chunks in a set count from the first one of the page. A set starts with a code:

| Code | Encoding |
|---:|---|
| 0 to 32 | A list with this many chunks, one byte each |
| 33 | One bit per chunk in `ceil(chunks / 8)` bytes |
| 34 | The first chunk and the number of chunks after it, one byte each |
| 35 | All chunks |

### Used bytes

A list of spans says which bytes of a memory page a chunk read or changed, or may
have changed without telling the new contents. A reader that looks for one place in
memory need not restore chunks whose lists do not have it. A list has the number of
spans (varint, at most 4096), and for each of them the distance from the end of the
last one, or from the start of the page, and the number of bytes less one (varints).
A span that goes beyond the page is an error. No spans stand for the whole page.

A list may have bytes that the chunk did not use, but it must not lack any that it
used. RAX lists up to 64 spans as they are. Longer lists belong to pages that are
used all over, such as tables. RAX joins their spans where the distance is shortest,
until at most 4 are left. A reader treats a chunk as using whole pages when stream
10 is missing, as in the first recordings, and when it derives the index.

## Contents page (kind 8)

What checkpoints find is much more than what the instructions of a chunk use, so it
has pages of its own. Bit 0 of byte 5 is not set for them. The contents of a lane
are one sequence of bytes, which its pages continue one after the other. The base is
the number of bytes before the page. Streams 1, 2 and so on have blocks of 65536
bytes. Only the last block of a page can be shorter, and none is empty.

An event 81 names a place in the contents of its own lane or of another one. The
place can be used by any number of events: pages of memory that are equal need to be
stored only once. The recorder writes contents before the chunk whose events name
them. If a file lacks them nevertheless, for example because it was interrupted or
has reached its largest size, this memory is not known.

A page whose base is not above that of the last one of its lane is an error. So is
a page whose base is not the length of the contents before it, which a reader
notices when it uses all of them.

RAX fills up to 16 blocks of a page. It compares pages of memory, 4096 bytes each,
by their digest with everything that the lane and its origins have stored.

## Directory page (kind 7) and footer

The directory lists every page before it. Its base is the number of pages. It has
one stream each for kinds (1 byte, stream 1), lanes (varint, 2), lengths including
the header (varint, 3) and bases (varint, 4). Offsets follow from the lengths.
Stream 5 is the **identity** of the recording: the SHA-256 of the digests of all
listed pages, one after the other.

The footer has 32 bytes: offset of the directory page (8), its length including
the header (8), zero (8), and `52 58 54 44 4F 4E 45 0A`.

The directory is valid if its digest is right, its streams can be read, and its
pages end where it begins. A file without a valid footer and directory counts as
interrupted. A reader then follows the page headers from the start until one is
not valid, its page does not fit in the file, or it is a directory. If digests of
the last pages are wrong, because their contents never reached the disk, these
pages are left out. A page with a wrong digest that intact pages follow stays,
and is an error when it is used. The pages that remain are the recording. A
recording is complete when it has a lane and every lane has its last page with
another reason than 8, 10 or 11, whether or not the directory exists. A recorder
writes the first page of a lane before it runs the first instruction of the lane
that it records. If nothing was recorded, it writes a lane without instructions,
which tells the reason.

The following is an error in both cases:

- a file whose first page is not the configuration, or another configuration or
  directory among its pages;
- a page of a lane before its first page or after its last one, or a second first
  page;
- a chunk whose base is below that of the chunk before it;
- a page whose kind, lane or base differs from the directory.

A reader checks the digest of a page before it uses the page.

## Conformance

[`tests/fixtures/record`](../../../tests/fixtures/record) contains recordings, and
`vectors.txt` lists what a reader must find in them, also after they were cut off
or damaged:

- `whole FILE DIGEST`: the file as it is.
- `cut FILE LENGTH OUTCOME`: the first bytes of the file.
- `flip FILE PAGE OFFSET MASK OUTCOME`: the file after an exclusive or of the mask
  to the byte at an offset of a page, with the digest of the page corrected. Pages
  count from zero, and the one after the last is the directory.
- `state FILE LANE INSTRUCTION ADDRESS LENGTH OUTCOME`: what an instruction of a
  lane finds, [restored](#restoring-memory) from everything before it. The digest is
  that of its context (varint), and then for each cell of its registers, and for each
  byte from the address on, 0 if the recording does not tell it, and otherwise 1 and
  its contents (8 bytes for a cell). Bytes of a shared mapping count as not told.
- `physical FILE LANE INSTRUCTION ADDRESS LENGTH OUTCOME`: the bytes that it finds
  from a physical address on, in the same form.
- `pages FILE LANE INSTRUCTION ADDRESS COUNT OUTCOME`: where the virtual pages from
  an address on are. For each one the digest has 0 if that is not known, and
  otherwise 1, the number of the physical page (8 bytes), and 1 if something else
  than memory answers there or 0.

A digest is the SHA-256 of the **transcript** that a reader writes from what it
has restored. An outcome is its first 16 hexadecimal digits, or `error` if the
reader must reject the recording. In the transcript, numbers are varints unless a
size is given, *data* is a length and bytes, and *optional* is 0, or 1 and the
number.

1. `H`, instruction set, optional cell of the flags, number of registers, and for
   each name (data), class, first cell, bits. Then profile, capabilities,
   instructions of a chunk, number of properties, and names and values (data).
   Then 1 if the directory was used and 0 otherwise, number of pages, end of the
   last page, and the 32 bytes of the identity.
2. For every lane in ascending order:
   1. `L`, number, name (data), and 0, or 1 and the origin (lane, instruction,
      forms). Then the number of forms.
   2. For each form: `F`, address, mode, flow, bytes (data), number of accesses,
      and for each 1 for a write or 0, and its size. Then the number of changed
      cells and the cells.
   3. For each chunk: `C`, base, instructions, epoch, window, barrier. Then its
      instructions as below. Then `P`, number of memory pages, and for each its
      number and uses.
   4. For each block of its contents of memory: `M`, offset, and the block (data).
   5. For each index page: `X`, first chunk, number of chunks, and for each
      instructions, epoch, window, barrier. Then the number of forms, and for
      each its number, executions and chunks. Then the number of memory pages,
      and for each its number, the chunks that read and the chunks that changed
      it, and for each chunk of either set the number of spans with the first
      byte of each and the one after its last. Then the number of contexts, and
      for each its number and chunks. A set of chunks is their number and the
      chunks. A reader derives missing indexes.
   6. `Z`, and 0, or 1 and the end: reason, instructions, forms, chunks, optional
      omitted instructions, details (data).

For each position of a chunk, and once more after the last instruction:

1. For each event at the position: `E`, code, and the fields of the payload in
   their order. A register event has the number of changes first, and contents of
   cells have 8 bytes. Bytes are data. The number of a gap is optional.
2. If the position is a multiple of 64, or after the last instruction: `R`,
   context, window, and for each cell 0, or 1 and 8 bytes. These are the registers
   that the instruction finds.
3. `I`, form, and its values in 8 bytes each. Then for each access, after the
   instruction, the byte that the shadow holds at its address, and the byte at its
   address plus its size (optional).

## Measurements

Taken on 29 December 2026 with the working tree that introduced this format, on a
Core i9-13900KF (four performance cores for size and speed, sixteen threads for
queries) under Linux 7.3 with rustc 1.100.1, `opt-level = 3`, fat LTO and
`target-cpu=native`. The 23 inputs are user-mode programs that RAX ran: eight
AArch64 and fifteen x86-64 ones, among them the start of Python, Perl, SQLite,
OpenSSL, BusyBox and gzip, and small programs for hashing, matrices, regular
expressions and JSON. Each input is the first three million instructions or less,
with all scalar, flag and vector registers and all memory accesses. Chunks have
262,144 instructions. Every input was restored and compared with the capture.
These are observations on one host, not guarantees.

| Measure, geometric mean over the inputs | Balanced (zstd 6) | Archive (zstd 19) |
|---|---:|---:|
| Bits per instruction | 0.568 | 0.535 |
| of which the path, bits | 0.056 | 0.046 |

The largest inputs per instruction are a C++ template program for AArch64 (2.7
bits) and Python (2.2 bits); the smallest is SQLite (0.2 bits). Smaller chunks
make larger files: 0.72 bits with 131,072 instructions, 0.92 with 65,536 and 1.21
with 32,768.

On one core, the median of three runs is 55 million instructions per second for a
replay, 690 million for the path alone, and 7.5 million for encoding.

A file of rows was made for comparison. It has the same chunks compressed with
zstd at level 19, a table of chunks and the registers at the start of each. Times
are in microseconds for the recording and in brackets for the rows. File pages
were in memory.

| Query | SQLite | Python | Dynamic loader | Slowest of all inputs |
|---|---:|---:|---:|---:|
| Bits per instruction | 0.21 (2.56) | 2.30 (11.46) | 1.34 (10.84) | |
| Open the file | 7 | 10 | 9 | 12 |
| Read all forms and indexes | 928 | 24,523 | 11,174 | 24,523 |
| Count executions of an address | 0.27 (14,599) | 0.37 (33,276) | 0.32 (27,841) | 0.37 |
| Find its next execution | 427 (1,180) | 698 (10,464) | 426 (11,702) | 698 |
| All registers at an instruction | 2,642 (1,068) | 4,470 (2,825) | 3,260 (2,371) | 4,470 |
| All values of one register at an address | 55,423 (13,928) | 25,162 (34,143) | 34,708 (29,632) | 55,423 |

Geometric means of the ratios over all inputs, with their range:

| Measure | Recording against rows |
|---|---|
| Size | 13.4 times smaller (2.2 to 107) |
| Count | 35,000 times faster |
| Next execution | 6.6 times faster (2.4 to 27) |
| All registers at an instruction | 1.3 times slower (2.5 times slower to 1.8 times faster) |
| All values of one register | 1.6 times slower (4.0 times slower to 1.4 times faster) |

The last two queries replay chunks from their start, which costs more per
instruction than reading rows. A reader that keeps the restored values of a chunk
answers further queries in that chunk without another replay.

### Profiles

Sizes of the same programs with every profile, in bits per instruction, on 30
December 2026 on the same host with commit `aebf17778`, built with rustc
1.103.0-nightly, the release profile, `target-cpu=native` and the default features.
Another run of a program gives almost the same size. The programs are those of
Ubuntu 26.10 for x86-64 with `LC_ALL=C`. The first four got 24,000 bytes of
`/usr/bin/bash` as input, and the others a loop of 20,000 steps or a JSON document
of 300 objects.

| Program | Instructions | `coverage` | `instructions` | `standard` | `full` |
|---|---:|---:|---:|---:|---:|
| `sha256sum` | 8,435,726 | 0.158 | 0.283 | 1.049 | 3.471 |
| `gzip -9` | 14,610,519 | 0.057 | 0.080 | 0.269 | 0.484 |
| `bzip2` | 20,940,133 | 0.067 | 0.089 | 0.402 | 0.560 |
| `sort` | 4,613,469 | 0.209 | 0.430 | 1.704 | 5.286 |
| `awk` | 14,950,362 | 0.041 | 0.076 | 0.241 | 0.660 |
| `perl` | 18,170,943 | 0.058 | 0.109 | 0.313 | 0.798 |
| `python3` | 65,027,719 | 0.322 | 0.381 | 1.546 | 1.807 |
| Geometric mean | | 0.100 | 0.160 | 0.582 | 1.249 |

Short programs need more bits, because the code and the beginning of each chunk
have the same size for them. With `full`, the checkpoint at the start adds the
memory of the program.

The threads that encode chunks had between 10 and 16 % of the CPU cycles that these
programs needed in user mode with `standard`, and 12.5 % in the geometric mean.
These shares were sampled with the same build, but with the locale `en_US.UTF-8`
for `sort`.

Whole runs with the same build took this many seconds. "Native" and
"interpreted" are without recording, the second with `RAX_NO_JIT=1`. A program had
eight logical performance cores, and each number is the best of three runs during
which everything else on the host used less than 1.5 CPUs. There was no such time
for `python3`, so its runs are missing.

| Program | Native | Interpreted | `coverage` | `instructions` | `standard` | `full` |
|---|---:|---:|---:|---:|---:|---:|
| `sha256sum` | 0.45 | 0.76 | 1.29 | 1.30 | 1.75 | 3.46 |
| `gzip -9` | 0.09 | 1.07 | 1.76 | 1.76 | 2.40 | 5.24 |
| `bzip2` | 0.23 | 1.58 | 2.49 | 2.47 | 3.40 | 7.15 |
| `sort` | 0.37 | 0.42 | 0.70 | 0.71 | 0.96 | 1.78 |
| `awk` | 0.26 | 1.31 | 2.14 | 2.13 | 2.91 | 5.64 |
| `perl` | 0.37 | 1.68 | 3.26 | 3.33 | 4.29 | 7.55 |
| Geometric mean against interpreted | | 1.0 | 1.7 | 1.7 | 2.3 | 4.5 |

Against native code, the geometric mean is 6.6 for `coverage` and `instructions`,
9.0 for `standard` and 18 for `full`. A recorded program always runs in the
interpreter, except outside of the recorded range.

### Recordings without registers

The numbers above are for registers and memory accesses, too. These runs recorded
only the path and the instructions. They were made on the same host on 29 December
2026 with commit `3600c633c`, built with rustc 1.103.0-nightly,
`opt-level = 3`, 16 codegen units, no LTO, `target-cpu=native` and the default
features. Each run had four logical performance cores for itself, but up to four
ran at a time. The Linux guests are 6.19-rc3 kernels with one CPU and 512 MiB of
memory that run until they print the first message of their user space. The
programs are those of Ubuntu 26.10 for x86-64, with the first 24,000 bytes of
`/usr/bin/bash` as input, or a loop of 20,000 additions for `awk`.

The time of programs is the best of three runs, and that of Linux is of one run.
"Interpreted" is without recording and with `RAX_NO_JIT=1`. "Native" is without
both, so that RAX translates hot code.

| Guest | Instructions | Native | Interpreted | `coverage` | `instructions` | Bits per instruction |
|---|---:|---:|---:|---:|---:|---:|
| `sha256sum` | 8,435,809 | 0.82 s | 1.19 s | 2.46 s | 2.70 s | 0.15 / 0.28 |
| `gzip -9` | 14,610,254 | 0.17 s | 1.50 s | 3.63 s | 3.40 s | 0.06 / 0.08 |
| `bzip2` | 20,939,795 | 0.40 s | 2.21 s | 4.80 s | 4.46 s | 0.07 / 0.09 |
| `sort` | 4,614,809 | 0.59 s | 0.62 s | 1.31 s | 1.33 s | 0.20 / 0.42 |
| `awk` | 14,957,365 | 0.42 s | 1.88 s | 4.03 s | 4.05 s | 0.04 / 0.07 |
| Linux, AArch64, `--clock-mode retired` | 150 million | | 76.4 s | 94.7 s | 100.2 s | 0.12 / 0.16 |
| Linux, AArch64 | 319 million | 2.4 s | 60.6 s | | 178.6 s | 0.20 |
| Linux, x86-64 | 616 million | 1.6 s | 45.8 s | | 105.9 s | 0.08 |

The last column is for `coverage` and `instructions`. The number of instructions
of Linux is that of the recording. With the default clock, a slower guest handles
more timer interrupts until the same point, so its runs do not compare the same
work. Most of the time is lost because recorded code is not translated: the
programs take 2.2 times as long as with the interpreter in the geometric mean, but
6.9 times as long as with translated code, and up to 20 times.

Instructions that a recording leaves out run in translated code. This was measured
on 30 December 2026 on the same host and with the same build options, with the
change after commit `25e38dfc6`, while other programs used the host as well. Each
number is the best of three runs with eight logical performance cores: the CPU
time of programs in user mode, and the time that passed for Linux. "Waiting" is
the slowest of three recordings that contain nothing, because of
`--record-start-after`, `--record-start` or `--record-range`.

| Guest | Not recorded | Waiting |
|---|---:|---:|
| `sha256sum` | 0.54 s | 0.58 s |
| `bzip2` | 0.29 s | 0.40 s |
| `sort` | 0.70 s | 0.67 s |
| Linux, AArch64 | 1.99 s | 1.93 s |
| Linux, x86-64 | 1.33 s | 2.08 s |

The threads that encode chunks had 11 % of the CPU cycles for `bzip2` and AArch64
Linux and 14 % for x86-64 Linux, sampled in user mode over at most 40 seconds.

### Machines with registers and memory

The same Linux guests were recorded with `standard` from their first instruction
up to a number of instructions, on 30 December 2026, on the same host and with the
same build options, with the change that added events 79 and 80. Each number is of
one run, while other programs used the host as well. "Encoding" is the CPU time of
the threads that encode chunks.

| Guest | Instructions | Size | Bits per instruction | Time | Encoding |
|---|---:|---:|---:|---:|---:|
| x86-64 | 20 million | 1.2 MB | 0.49 | 7.8 s | 0.8 s |
| x86-64 | 200 million | 12.0 MB | 0.48 | 68.6 s | 9.1 s |
| AArch64 | 20 million | 2.0 MB | 0.82 | 14.6 s | 1.6 s |
| AArch64, four CPUs that take turns | 60 million | 6.4 MB | 0.85 | 47.0 s | 6.3 s |
| AArch64, four CPUs at the same time | 40 million | 4.1 MB | 0.83 | | |

`rax-recording verify` found no contradiction in the first four. The last one does
not have the changes that a CPU does not see, so there is nothing to compare.

### Checkpoints of machines and programs

These recordings with `full` were made on the same day and host, with the same
build options and with the change that added events 81 and 82. Again each number is
of one run, while other programs used the host as well. "Interval" is the number
after `--record-checkpoint`; without it there is one checkpoint. "Contents" is the
part of the size that pages of kind 8 have.

| Guest | Instructions | Interval | Size | Bits per instruction | Contents | Time | Encoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linux, x86-64 | 20 million | | 3.6 MB | 1.43 | 2.4 MB | 14.1 s | 1.0 s |
| Linux, x86-64 | 20 million | 1 million | 3.6 MB | 1.44 | 2.4 MB | 16.8 s | 1.0 s |
| Linux, x86-64 | 200 million | | 14.4 MB | 0.57 | 2.4 MB | 124.0 s | 10.2 s |
| Linux, AArch64 | 20 million | | 18.2 MB | 7.29 | 16.1 MB | 20.8 s | 2.1 s |
| Linux, AArch64 | 20 million | 1 million | 21.0 MB | 8.41 | 19.1 MB | 23.6 s | 2.1 s |
| Python, x86-64 | 78 million | 1 million | 26.2 MB | 2.67 | 16.7 MB | 45.4 s | 8.9 s |

A machine starts with its kernel and its initial file system in memory. The kernel
image of the AArch64 guest has 49 MB, that of the x86-64 guest 1.1 MB and its file
system 2.5 MB. A checkpoint every million instructions made the files of the
machines up to 15 % larger. `rax-recording verify` found no contradiction. Every
byte that an instruction of the machines loaded from memory was known before, and
so were all but 169 of the 136 million bytes that Python loaded. Those are in a
file that it maps as shared memory.

## Sources

The design combines published ideas. The publications are not copied into this
repository because their licences do not allow it.

- X. Zhang and R. Gupta, *Whole Execution Traces and Their Applications*, ACM
  TACO 2(3), 2005: values stored per static instruction, and labels for paths.
- S. Bhansali et al., *Framework for Instruction-level Tracing and Analysis of
  Program Executions*, VEE 2006: reads that return the last known value are left
  out.
- M. Burtscher and N. Sam, *Automatic Generation of High-Performance Trace
  Compressors*, CGO 2005: value prediction with a differential context model.
- A. Afroozeh and P. Boncz, *The FastLanes File Format*, PVLDB 18, 2025: columns
  that are computed from other columns.
- M. Kuschewski et al., *BtrBlocks: Efficient Columnar Compression for Data
  Lakes*, SIGMOD 2023: the encoding of each column is chosen by its size.
- G. E. Pibiri and R. Venturini, *Techniques for Inverted Index Compression*, ACM
  Computing Surveys 53(6), 2020: sets of chunks as lists, bitmaps or runs.
- Zstandard: [RFC 8878](https://www.rfc-editor.org/rfc/rfc8878). SHA-256: FIPS
  180-4.
