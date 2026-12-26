[← Documentation home](../../../README.md)

# RISC-V (`rax::isa::riscv`) — Remaining Work

This is an ISA/privileged-machine roadmap. Current runtime scope is
maintained in [RISC-V architecture](README.md): `rax-user` runs RV64 Linux
programs without a kernel, and the `RAX_MACHINE=riscv-virt` machine profile
boots Linux through OpenSBI. Completeness language below describes the named
instruction corpora, not exhaustive architectural conformance or the Linux
syscall personality.

The RISC-V interpreter lives at `crates/isa/riscv/src/`. The user-mode
instructions listed below are implemented and have a differential corpus against
`qemu-riscv64`. The privileged architecture needed to boot Linux is implemented
too. What remains is a few privileged features, differential coverage of
privileged and edge cases, and additional (mostly optional) extensions.

## Done (for context)

- **RV64GC**: I, M, A (LR/SC + AMO), F + D, C (compressed).
- **FP**: full IEEE-754 incl. **Zfh** (half), all 5 rounding modes, integer-significand
  soft-float in `crates/isa/riscv/model/src/float/` generic over `Fmt = {F16, F32, F64}`.
- **Bit-manip / crypto**: Zba/Zbb/Zbc/Zbs, Zicond, Zfa, Zbkb, Zbkx, Zcb, and full
  **scalar crypto** (Zknh SHA-256/512, Zksh SM3, Zksed SM4, Zkne/Zknd AES-32/AES-64).
- **Zicsr + Zifencei**, user-visible counters (cycle/time/instret read paths).
- **V (RVV 1.0) — the entire data path**: config (`vsetvl*`), all integer/FP
  arithmetic, multiply/divide, integer multiply-add, FMA, reductions (incl. widening), fixed-point
  (sat/avg/scaling/clip with `vxsat`/`vxrm`), mask ops, permutes (slide/gather/
  compress), widening/narrowing, all conversions (`vfcvt`/`vfwcvt`/`vfncvt` incl.
  rtz + round-to-odd), `vfrsqrt7`/`vfrec7`, and **all load/store addressing modes**
  (unit/strided/indexed/mask/whole-register/segment + `vleff`).
- **Vector encoding checks**: [`vector/validation.rs`](../../../crates/isa/riscv/model/src/vector/validation.rs)
  rejects misaligned register groups, EMUL above 8 and reserved overlaps before
  execution.
- **Privileged architecture**: M, S and U modes with the supervisor CSRs, exception
  and interrupt delegation through `medeleg` and `mideleg`, the `mstatus`
  SUM/MXR/SPP/SPIE/TVM/TW/TSR rules, and an `SRET` separate from `MRET`
  ([`exception/`](../../../crates/isa/riscv/src/exception/mod.rs),
  [`execute/csr.rs`](../../../crates/isa/riscv/src/execute/csr.rs)).
- **Sv39**: a three-level [page-table walk](../../../crates/isa/riscv/src/memory/sv39.rs)
  with permission checks, A/D updates and precise page faults, in the
  `RAX_MACHINE=riscv-virt` profile.
- **Interrupt controllers**: a [CLINT and a PLIC](../../development/riscv-clint/README.md)
  on every generic RV64 machine, with timer, software and external interrupts.
- **SBI**: [built-in SBI v2.0 services](../../../crates/backend/emulator/src/riscv/sbi.rs)
  for timers, IPIs, remote fences, hart state and system reset. They answer an
  `ECALL` from S-mode while `mtvec` is zero. OpenSBI can run as guest firmware
  instead.
- **WFI and counter gating**: `WFI` parks the hart in the firmware profile on the
  wall clock, and in every profile on the `RetiredWithIdle` clock. It is a hint
  otherwise. `mcounteren`/`scounteren` gate the user-visible counters.
- **Linux boot**: the `riscv-virt` profile has booted Debian
  [through OpenSBI](README.md#linux-through-opensbi) on two and four harts.
- **Native code**: with `smir-jit`, RISC-V regions compile to native code on x86-64
  and AArch64 hosts. See [SMIR and native execution](README.md#smir-and-native-execution).
- **Verification**: a scalar and a vector differential corpus
  (`tests/suites/differential/riscv/scalar.rs`,
  `tests/suites/differential/riscv/vector.rs`), and the unit tests of
  `rax-model-riscv` and `rax-isa-riscv`. Oracles:
  `tools/differential/isa/riscv/{oracle,voracle}.c` (static RV64 ELF run under qemu-user;
  SIGTRAP handler captures the register/vector frame). With QEMU 11.0.3,
  `diff_vsetvl` and `diff_v_reserved_encoding_validation` fail and the other tests
  pass. In CI all of these comparisons skip. See
  [Native coverage](../../development/repository-migration.md#native-coverage).

---

## Tier 1 — Privileged architecture

These parts are missing:

- **Sv48 and Sv57**: `satp` accepts only Bare mode and Sv39.
- **Translation cache of the interpreter**: each interpreted access under Sv39
  walks the page table. Native code caches translations in its
  [inline TLB](README.md#smir-and-native-execution).
- **Physical memory protection**: the `pmpcfg*` and `pmpaddr*` CSRs do not exist,
  and no memory access is checked against a PMP region. Unmodified OpenSBI v1.8.1
  [runs without PMP](../../development/riscv-clint/README.md#synchronous-traps-in-the-virt-firmware-profile).
  To compare a guest with QEMU, turn PMP off there with `-cpu rv64,h=false,pmp=false`.
- **M-mode counters**: the `mcycle`, `minstret`, `mhpmcounter*`, `mhpmevent*` and
  `mcountinhibit` CSRs do not exist. M-mode can read `cycle` and `instret` instead.
- **Environment configuration**: the `menvcfg` and `senvcfg` CSRs do not exist.
- **SBI console**: the built-in SBI has no console extension. Guests can write to
  the UART, or run OpenSBI.

An access to one of these missing CSRs raises an illegal-instruction exception.
Only the Xsoteria hart of the `RAX_MACHINE=gsc` board accepts them. It stores the
value written and returns it on a read, with no other effect.

**Verification:** the qemu-*user* signal-frame method used for user-mode
instructions does not exist for system mode. Two scripts,
[`riscv_context_oracle.py`](../../../tools/vm/checkpoint/riscv_context_oracle.py) and
[`riscv_hartid_oracle.py`](../../../tools/vm/execution/riscv_hartid_oracle.py),
run purpose-built guests under qemu-*system* and compare the results. The
[CLINT record](../../development/riscv-clint/README.md) lists further comparisons.
There is no randomized per-instruction oracle for privileged state. Options are
(a) a gdbstub register/memory compare against `qemu-system-riscv64 -s -S` stepping
a known ROM, or (b) golden traces.

The end-to-end wiring is in `tests/suites/machine/riscv_virt/boot.rs` (UART @
0x10000000, `ecall` → shutdown).

---

## Tier 2 — ISA fidelity gaps (user-mode edge cases)

The first item affects only unusual encodings. Valid programs can reach the others.
A vector `strlen` near an unmapped page trims `vl`, and a vector load or store
restarted after a page fault begins with `vstart` above 0. RAX implements these two.

- **Disagreements with QEMU on vector encodings** —
  `diff_v_reserved_encoding_validation` compares the encoding checks with QEMU.
  QEMU 11.0.3 rejects four of its control cases that RAX executes: `vwadd.vv` with
  separate registers at SEW 16, LMUL 1/8 and at SEW 32, LMUL 1/4, and
  `vwredsumu.vs` and `vfwredusum.vs` with `vs1` inside the `vs2` register group.
- **Vector instructions without a QEMU comparison** — `vmacc`, `vnmsac`, `vmadd`,
  `vnmsub`, `vfmv.v.f` and `vfmerge.vfm` have unit tests and native-versus-interpreter
  tests, but `riscv_vector` has no cases for them.
- **`vleff` fault-trim path** — the non-fault path is compared with QEMU (identical
  to `vle`). The "trim `vl` on a fault past element 0, suppress the trap" path has a
  native-versus-interpreter test but no QEMU comparison, because the scratch window
  never faults. That needs a fault injection point in the harness.
- **`vstart` resumption** — mid-instruction restart (`vstart > 0`) is handled for
  the simple loop forms but not exhaustively swept; most non-zero `vstart` corner
  cases (esp. for slides/gather/segment) are unverified.

---

## Tier 3 — Additional optional extensions

Recently closed optional slices:

- **Zacas** — atomic compare-and-swap (`amocas.w/d/q`), including RV64
  register-pair `.q`.
- **Zawrs** — wait-on-reservation (`wrs.nto`/`wrs.sto`). Both return at once, and
  give the host thread away in a long wait loop.
- **Zicboz / Zicbom / Zicbop** — cache-block zero/management/prefetch.
- **Zihintpause** (`pause`) and **Zihintntl** (`ntl.*` compressed/uncompressed).
- **Zbkb RV32 bit shuffles** — `zip`/`unzip` decode/disasm/execute as RV32-only
  Zbkb overlays.
- **Zcmp / Zcmt / Zclsd / Zilsd** — compressed push/pop/double-move/table-jump
  and RV32 register-pair load/store forms. Zcmp/Zcmt/Zclsd are disabled by
  default because they overlap baseline compressed encodings; enable their
  `Isa` flags explicitly for those profiles.
- **Privileged/H decode parity slice** — `uret`, legacy `sfence.vm`,
  `sfence.vma`, Svinval (`sinval.vma`, `sfence.w.inval`, `sfence.inval.ir`),
  H fences/invalidation, and H virtual load/store encodings decode/disassemble.
  The interpreter caches no translations. With the JIT, `sfence.vma` and
  `sinval.vma` drop the inline TLB entries of the address or address space that
  they name, `hfence.gvma` and `hinval.gvma` drop all of them, and native code
  checks its physical pages again before it runs. H virtual loads/stores use the
  hart's ordinary memory access without a second translation stage.
- **IDA compatibility `sltw`** — Hex-Rays/IDA decodes the non-standard RV64
  OP-32 `funct7=0, funct3=2` table entry as `sltw`. rax supports it behind the
  opt-in `xida_sltw` flag; it remains disabled in `rv64gc()` because standard
  hardware reserves the encoding.
- **Q decode/disassembly parity** — `flq`/`fsq` and Q-format FP arithmetic,
  conversions, compare, classify, and FMA encodings decode/disassemble behind
  `Isa::q`. Execution intentionally traps until binary128 storage/arithmetic
  exists.
- **XHazard3** — Hazard3/RP2350 `h3.block`/`h3.unblock` power hints and
  `h3.bextm`/`h3.bextmi` bit-extract-multiple custom instructions.
- **XAndesPerf** — Andes GP-relative load/store/add, bit-field, branch,
  load-effective-address, and byte-scan custom instructions.
- **XThead scalar/vendor** — T-Head cache/sync/int hints, address-generation,
  bit-manip, single-bit, conditional-move, MAC, high-word FP move, integer
  indexed/pair memory, and FP indexed memory custom instructions. The custom-0
  priority now matches IDA's Soteria -> Andes -> T-Head -> Hazard3 order.
- **XTheadVdot** — T-Head vector four-byte multiply/add custom instructions.
  `th.vmaqa*` decode/disasm/execute with SEW=32 and byte-granular masks;
  IDA-only undocumented packed forms (`th.vpmaqa*`, `th.vpnclip*`,
  `th.vpwadd*`) decode/disassemble for parity and intentionally trap on
  execution because the upstream XUANTIE-RV spec does not define semantics.

Remaining optional groups:

- **Zimop/Zcmop** — may-be-ops.
  The comparison decoder does not currently decode these; they remain a general
  optional-ISA gap rather than a cross-decoder parity gap. The remaining
  mnemonic-only deltas are simplification aliases such as `rdcycle`, `csrw`,
  `beqz`, and RVV aliases; rax keeps canonical instruction disassembly for those
  encodings.
- **Q execution** — quad-precision floating point execution. rax now has
  decode/disassembly parity for the comparison decoder's Q-format coverage, but
  the FP register file is still 64-bit and `crates/isa/riscv/model/src/float/`
  only implements F16/F32/F64. Real Q support needs 128-bit FP register storage
  plus binary128 soft-float.
- **Vector crypto** (Zvbb, Zvbc, Zvkg, Zvkned, Zvknha/Zvknhb, Zvksed, Zvksh) —
  large family, mirrors the scalar crypto already in `crypto.rs`.
- **BF16** (Zfbfmin scalar, Zvfbfmin/Zvfbfwma vector) — bfloat16 convert + dot.
- **Hypervisor (H)** semantics — VS/VU modes and two-stage translation (only if
  nested virtualization is ever a goal; large). Basic H opcodes are decoded as
  described above.
- **Sstc** (`stimecmp`), **Svnapot/Svpbmt**, **Sscofpmf** — S-mode add-ons that
  pair with Tier 1. Svinval acts at once: `sinval.vma` invalidates like
  `sfence.vma`, and `sfence.w.inval` and `sfence.inval.ir` have nothing left to
  do.

---

## Tier 4 — Infrastructure / testing

- **RV32 oracle** — RV32 dual-width is unit-tested only; there is no
  `riscv32-linux-gnu` multilib in the environment, so `oracle32` can't build. The
  decode/exec already thread `Xlen::Rv32`; a 32-bit oracle would close it.
- **qemu-system differential harness** — extend the existing qemu-system
  comparisons to the state of single privileged instructions (see Tier 1).
- **Control-flow oracle coverage** — `diff_branches` compares the six conditional
  branches with QEMU, and the compressed corpus includes `c.lui`. The 32-bit
  `lui`, `auipc`, `jal` and `jalr` encodings are covered by unit tests only; a
  PC-aware oracle variant could fold them into the differential sweep.
- **Device accesses in native code** — an access to the CLINT, the PLIC or the
  UART leaves the region, and the interpreter repeats the instruction.
- **Vector instructions without generated code** — the
  [architecture page](README.md#smir-and-native-execution) lists the vector
  instructions and configurations that call the interpreter's vector unit.

---

## Suggested order

1. **Privileged instruction oracle** based on qemu-system (see Tier 1).
2. **`mcycle` and `minstret`**, then **Sv48 and Sv57**.
3. Tier-3 extensions opportunistically (each is a self-contained, verifiable unit).
4. Tier-2 fidelity gaps last.
