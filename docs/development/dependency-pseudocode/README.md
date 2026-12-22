[← Documentation home](../../../README.md)

# Third-party code executed by RAX

> **Status, 2026-12-22:** first-party code has replaced these crates. The pages
> describe them as RAX used them at commit
> `4ba4d0313c0f340fb9b73ba596510edc5f0d3c9b`, and "RAX" and its call sites below
> mean that state. Source paths are the files' current ones. The replacements are
> [interrupts](../../../crates/host/src/interrupt/mod.rs),
> [entropy](../../../crates/user/core/src/entropy/mod.rs),
> [ELF files](../../../crates/elf/src/lib.rs),
> [Linux boot images](../../../crates/vm/src/machine/x86_64/pc/bootparam/mod.rs),
> [SHA-256](../../../crates/digest/src/lib.rs) and
> [errors](../../../crates/core/src/error/mod.rs).

These pages describe, as pseudocode, the code that RAX reaches in six
third-party crates. They are written so that a first-party replacement can be
implemented and compared without reopening the crate sources.

| Page | Crate and locked version | Enabled features | What RAX calls |
|---|---|---|---|
| [ctrlc](ctrlc.md) | `ctrlc` 3.5.2 | none | `set_handler` |
| [getrandom](getrandom.md) | `getrandom` 0.4.3 | none for the runtime copy | `fill`, `Error` display |
| [goblin](goblin.md) | `goblin` 0.10.7 | default | `Elf::parse`, `Strtab::get_at`, symbol iteration |
| [linux-loader](linux-loader.md) | `linux-loader` 0.13.2, fork revision `f745b555942c4e840a784bca61e6f3976d101960` | default, `bzimage`, `elf`, `pe` | `Cmdline`, `load_cmdline`, `BzImage::load`, `BootParams`, `LinuxBootConfigurator` |
| [sha2](sha2.md) | `sha2` 0.10.9 | default, `std` | `Sha256` |
| [thiserror](thiserror.md) | `thiserror` 2.0.20 | default, `std` | `#[derive(Error)]` on one enum |

## Scope

- Only the configuration resolved by `Cargo.lock` is described. Code behind
  features that RAX does not enable is named where a reader might expect it, and
  otherwise omitted.
- Helper crates appear where control passes through them: `scroll` for goblin;
  `digest`, `block-buffer` and `cpufeatures` for sha2; `nix`, `dispatch2` and
  `windows-sys` for ctrlc; the vendored `vm-memory` for linux-loader.
- "Unreachable from RAX" means that no current call site can produce the
  condition. It says nothing about the crate's other users.
- The descriptions come from reading source. No crate was executed, compared
  with a replacement, or benchmarked for this work.

## Notation

```text
u8 u16 u32 u64 usize     fixed-width and host-width unsigned integers
LE16(b, o)               little-endian u16 at byte offset o of b; BE32 etc. alike
a +w b                   wrapping addition
a +c b                   checked addition; overflow takes the stated branch
a + b                    source uses the plain operator: panics when the crate is
                         built with overflow checks, wraps otherwise
fail E                   return Err(E)
f(...)?                  propagate an error unchanged
b[i..j]                  bytes i (inclusive) to j (exclusive)
```

## Corrections to the initial inventory

| Inventory statement | What the source shows |
|---|---|
| `ctrlc` is used only in `profiling` builds | It is *called* only there. The `vm` feature enables the dependency, so every non-wasm `vm` build compiles it. |
| goblin supplies ELF headers and `PT_LOAD` segments | The RISC-V loader also reads `.symtab` and its string table to find `tohost`, and one test reads section headers. `Elf::parse` additionally decodes sections, dynamic data and relocations, and a defect in any of them rejects the image. |
| `bootparam.rs` already does most of the linux-loader work | It does so with weaker validation and a 3280-byte zero page instead of 4096 bytes. See [differences](linux-loader.md#differences-from-the-local-non-x86-path). |
| getrandom has three `fill` calls | Two are production calls and one is in a test. |
| sha2 is a small implementation | RAX's feature set selects SHA-NI at run time on x86 hosts, and portable code on every other host, including Apple Silicon. |
| thiserror covers one enum | True for the engine crates. The vendored `vm-memory` also derives with it, so removing it from `rax-core` leaves it in the graph. |

## Choices a replacement must make deliberately

1. **goblin**: whether an image with a valid program header table and damaged
   optional metadata should boot. It is rejected today.
2. **linux-loader**: whether x86 and non-x86 hosts should keep different bzImage
   admission rules.
3. **ctrlc**: what should happen when `rax-host` replaces the SIGINT disposition.
   See [interaction with raw mode](ctrlc.md#interaction-with-raw-mode).
4. **sha2**: whether to keep a hardware path. Dropping SHA-NI is a throughput
   change on x86 hosts that have it; it must be measured.
5. **Error text**: several strings below reach users. The quirks, such as the
   doubled `Kernel Loader:` prefix, are recorded rather than endorsed.

## Assumption register

| ID | Assumption | Basis | Dependent result | Stress test | Falsification probe | Status |
|---|---|---|---|---|---|---|
| A1 | The registry sources match what Cargo compiles | Cargo verifies archive checksums on unpacking; the unpacked trees were not re-hashed | Every page | A locally edited registry checkout | Unpack the `.crate` archives again and compare | retained |
| A2 | The feature sets in the table are the resolved ones | `cargo tree` and `cargo metadata` with `--locked` | Which branches are described | Feature unification from another package in the graph | `cargo tree --locked -e features -i <crate>` | confirmed for the root workspace |
| A3 | Hosts running linux-loader are little-endian | It is used only on x86 and x86-64 hosts | bzImage header field decoding | A big-endian host port | Inspect the `cfg` on the PC machine imports | confirmed |
| A4 | Host `usize` is 64 bits when goblin casts `u64` offsets | RAX's main hosts | goblin offset truncation notes | A wasm32 build loading a 64-bit ELF with offsets above 4 GiB | Parse such an image in a wasm32 build | retained; 32-bit truncation is noted where it occurs |

Repeat the reading when `Cargo.lock` changes any version above.
