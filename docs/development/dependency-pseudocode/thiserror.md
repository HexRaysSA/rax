[← Dependency pseudocode](README.md)

# thiserror 2.0.20

thiserror is a derive macro. RAX executes the code it generates, plus one small
runtime trait. The engine crates derive it once, on `Error` in
`crates/core/src/error/mod.rs`. The separate ASL parser package uses version 1,
and the vendored `vm-memory` uses version 2 for its own errors.

## What the derive generates

`Debug` comes from the standard derive and `Result<T>` is handwritten. For this
enum, thiserror emits exactly three kinds of implementation:

```text
impl core::error::Error for Error:
    source(&self) -> Option<&(dyn Error + 'static)>:
        match self:
            variant with a #[from] field(inner) -> Some(inner)
            every other variant                 -> None

impl Display for Error:
    match self: each variant -> write!(formatter, FORMAT, fields...)

for each #[from] field of type T:
    impl From<T> for Error: from(value) = Variant(value)
```

- No variant is `transparent`, so there is no forwarding of `source` or `Display`.
- No field is a `Backtrace`, so `provide` is not generated.
- A field literally named `source` would become the source automatically. None
  has that name.
- `FaultDelivery.fault` has no attribute, so `source()` returns `None` for it even
  though it holds another `Error`.
- A `cfg` on a variant applies to its arms and its `From` implementation.

### Formatting rules

```text
{field} or {0} with no format specification -> the field's Display
                                               (AsDisplay; Path and PathBuf would use .display())
{field:x}, {field:#x}                       -> LowerHex on the field
fixed text                                  -> copied
```

Everything goes through `write!`, so width, fill and precision given to the
*outer* error are not applied to the result.

## Complete behaviour

| Variant | `Display` | `source()` | `From` |
|---|---|---|---|
| `Io(std::io::Error)` | `I/O error: {0}` | inner | yes |
| `Kvm(kvm_ioctls::Error)` [1] | `KVM error: {0}` | inner | yes |
| `LinuxLoader(linux_loader::loader::Error)` | `Linux loader error: {0}` | inner | yes |
| `LinuxBoot(linux_loader::configurator::Error)` | `Linux boot config error: {0}` | inner | yes |
| `GuestMemory(vm_memory::GuestMemoryError)` | `Guest memory error: {0}` | inner | yes |
| `GuestMemoryCreate(vm_memory::mmap::FromRangesError)` | `Guest memory creation error: {0}` | inner | yes |
| `InvalidConfig(String)` | `Invalid configuration: {0}` | none | no |
| `DeviceOverlap{base: u16, len: u16}` | `Device port range overlaps existing device: base=0x{base:x}, len=0x{len:x}` | none | no |
| `MmioOverlap{base: u64, len: u64}` | `Device MMIO range overlaps existing device: base=0x{base:x}, len=0x{len:x}` | none | no |
| `DeviceNotFound{port: u16, size: u8}` | `No device mapped for port=0x{port:x}, size={size}` | none | no |
| `KernelLoad(String)` | `Kernel load error: {0}` | none | no |
| `GuestAccess(GuestMemoryFault)` | `Emulator error: {0}` | inner | yes |
| `InvalidInstruction{pc: u64, diagnosis: String}` | `invalid instruction at {pc:#x}: {diagnosis}` | none | no |
| `FaultDelivery{fault: Box<Error>, diagnosis: String}` | `Emulator error: {diagnosis}` | none | no |
| `Emulator(String)` | `Emulator error: {0}` | none | no |
| `HexagonMachineCheck{cause: u16, address: u32}` | `Hexagon virtual machine check {cause:#x} at logical address {address:#x}` | none | no |
| `PageFault{vaddr: u64, error_code: u64}` | `Page fault at vaddr {vaddr:#x} (error_code={error_code:#x})` | none | no |
| `AlignmentFault{pc, address: u64, alignment: u32, access}` | `unaligned {access} at {address:#x} (requires {alignment}-byte alignment; pc={pc:#x})` | none | no |
| `GeneralProtection{error_code: u64}` | `General protection fault (error_code={error_code:#x})` | none | no |
| `GuestEvent{vector: u8}` | `guest event vector {vector} reported to the user-mode embedder` | none | no |

[1] Only with the `kvm` feature on Linux x86-64.

An error chain printer that prints both `Display` and `source()` repeats the
inner text, because the format strings already include it.

## Handwritten equivalent

```text
impl Display: one match with one write!(f, FORMAT, ...) arm per row
impl std::error::Error:
    source: match { Io(e) => Some(e), Kvm(e) => Some(e), LinuxLoader(e) => Some(e),
                    LinuxBoot(e) => Some(e), GuestMemory(e) => Some(e),
                    GuestMemoryCreate(e) => Some(e), GuestAccess(e) => Some(e), _ => None }
impl From<T>: seven implementations, the Kvm one under the same cfg
```

The seven `From` implementations carry the `?` conversions across the workspace;
omitting one is a compile error at its uses. Text and `source()` need a test with
one case per variant, since the compiler cannot detect a changed string. If
linux-loader is removed as well, `LinuxLoader` and `LinuxBoot` change type or
disappear, which is a public API change for `rax::error::Error`.
