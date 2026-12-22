[← Dependency pseudocode](README.md)

# linux-loader 0.13.2 (fork)

The fork differs from upstream 0.13.2 in `Cargo.toml` only. It sets
`default-features = false` on `vm-memory`, which stops the `rawfd` feature from
breaking Windows builds. No Rust source is changed.

## Use in RAX

| Host | Items used by `crates/vm/src/machine/x86_64/pc/machine/` |
|---|---|
| x86, x86-64 | `Cmdline`, `load_cmdline`, `BzImage::load`, `KernelLoaderResult`, `BootParams`, `LinuxBootConfigurator::write_bootparams`, `boot_params`, `boot_e820_entry`, `PvhBootCapability::PvhEntryNotPresent` |
| others | `Cmdline` only; the rest comes from `crates/vm/src/machine/x86_64/pc/bootparam/mod.rs` |

`crates/core/src/error/mod.rs` names `loader::Error` and `configurator::Error` in
its public enum on every host. The crate's ELF and PE loaders, PVH configurator
and FDT configurator are compiled but not called; RAX loads ELF kernels through
[goblin](goblin.md).

Order of calls on an x86 host:

```text
command line:  Cmdline::new(4096) -> insert_str(config) -> load_cmdline(0x20000)
               cmdline_size = as_cstring().as_bytes_with_nul().len      // includes the NUL
kernel:        "HdrS" at 0x202 -> BzImage::load(mem, 0x100_0000, file, highmem = 0)
zero page:     fill boot_params -> BootParams::new(params, 0x7000) -> write_bootparams
```

RAX builds the E820 map and sets `type_of_loader`, `loadflags`, the initrd fields
and `screen_info` itself. The crate only supplies the structure and the copy.

## Command line

### State and construction

```text
struct Cmdline { boot_args: String, init_args: String, capacity: usize }

Cmdline::new(capacity):
    if capacity == 0: fail InvalidCapacity
    return { "", "", capacity }                      // capacity includes the final NUL
```

### Insert

```text
insert_str(slug):
    s = slug.trim()                                  // Unicode whitespace, both ends
    if any char of s is outside ' '..='~': fail InvalidAscii
    size = boot_args.len + 1
    if init_args is not empty: size += 4 + init_args.len       // " -- "; unreachable from RAX
    if boot_args is not empty: size +c= 1            // separator
    size +c= s.len
    on overflow or size > capacity: fail TooLarge
    if boot_args is not empty: boot_args += ' '
    boot_args += s
```

With RAX's single insertion, the trimmed text may be at most 4095 bytes. Tabs and
newlines are removed from the ends and rejected inside. Text is not parsed, so
quotes and `--` pass through unchanged. An empty insertion into an empty command
line leaves it empty.

### Read back

```text
as_cstring():
    both parts empty:   ""
    boot_args empty:    fail NoBootArgsInserted      // unreachable from RAX
    init_args empty:    boot_args
    otherwise:          boot_args + " -- " + init_args
    an interior NUL:    fail NullTerminator          // excluded by insert_str
```

### Copy to the guest

```text
load_cmdline(mem, address, cmdline):
    bytes = cmdline.as_cstring() with its NUL;  failure -> InvalidCommandLine
    end = address +c (bytes.len - 1);           overflow -> CommandLineOverflow
    if end > mem.last_addr(): fail CommandLineOverflow
    mem.write_slice(bytes, address);            failure -> CommandLineCopy
```

`last_addr` is the highest address of any region. A gap below it is detected only
by the write, which may already have stored a prefix.

## bzImage

```text
BzImage::load(mem, kernel_offset: Option<addr>, image: Read + Seek, highmem: Option<addr>):
    size = image.seek(End(0))                        else SeekBzImageEnd
    image.seek(Start(0x1F1))                         else SeekBzImageHeader
    hdr = zeroed setup_header (123 bytes)
    image.read_volatile(hdr)                         else ReadBzImageHeader
        // one read; a short read is accepted and leaves zeros

    if hdr.header != 0x5372_6448 ("HdrS"):           fail InvalidBzImage
    if hdr.version < 0x0200:                         fail InvalidBzImage
    if hdr.loadflags & 1 == 0:                       fail InvalidBzImage   // LOADED_HIGH

    sects        = hdr.setup_sects == 0 ? 4 : hdr.setup_sects
    setup_bytes  = (sects + 1) * 512                 // checked: Overflow
    kernel_bytes = size - setup_bytes                // checked: Underflow

    if highmem is Some(h) and hdr.code32_start < h:  fail InvalidKernelStartAddress
        // RAX passes 0, so this cannot happen
    load = kernel_offset or hdr.code32_start         // RAX: always 0x100_0000
    hdr.code32_start = load as u32

    image.seek(Start(setup_bytes))                   else SeekBzImageCompressedKernel
    mem.read_exact_volatile_from(load, image, kernel_bytes)
                                                     else ReadBzImageCompressedKernel
    end = load +c kernel_bytes                       else MemoryOverflow

    return KernelLoaderResult {
        kernel_load:  load,
        kernel_end:   end,                           // one past the last byte
        setup_header: Some(hdr),
        pvh_boot_cap: PvhEntryIgnored                // the default
    }
```

- `syssize`, the CRC and the payload fields are not examined. Everything after
  the setup sectors is copied.
- Header fields are read in host byte order; the hosts concerned are little-endian.
- A failed copy may leave part of the kernel in guest memory.
- `kernel_bytes == 0` succeeds.

RAX then rejects a `kernel_end` that reaches its reserved range, and starts at
`kernel_load + 0x200`, the 64-bit entry point.

## Zero page

```text
BootParams::new(params: &T, address):
    header = byte copy of params                     // 4096 bytes for boot_params
    header_start = address

LinuxBootConfigurator::write_bootparams(params, mem):
    if checked_offset(params.header_start, params.header.len) is None:
        fail Linux(ZeroPagePastRamEnd)
    mem.write_slice(params.header, params.header_start)
        failure -> Linux(ZeroPageSetup)
```

`checked_offset` asks whether `start + 4096`, one byte *past* the page, is
mapped. A page ending exactly at the end of RAM is therefore refused. RAX's
address `0x7000` is far from that boundary.

## Structure layouts

All are packed, little-endian and default to zeros.

### `boot_params`, 4096 bytes

| Offset | Field | Set by RAX |
|---|---|---|
| `0x000` | `screen_info` (64 bytes) | yes, see below |
| `0x040` | `apm_bios_info` | |
| `0x058` | `tboot_addr` | |
| `0x060` | `ist_info` | |
| `0x070` | `acpi_rsdp_addr` | |
| `0x080`, `0x090` | `hd0_info`, `hd1_info` | |
| `0x0a0` | `sys_desc_table` | |
| `0x0b0` | `olpc_ofw_header` | |
| `0x0c0`, `0x0c4`, `0x0c8` | `ext_ramdisk_image`, `ext_ramdisk_size`, `ext_cmd_line_ptr` | |
| `0x13c` | `cc_blob_address` | |
| `0x140` | `edid_info` | |
| `0x1c0` | `efi_info` | |
| `0x1e0`, `0x1e4` | `alt_mem_k`, `scratch` | |
| `0x1e8` | `e820_entries` (u8) | yes |
| `0x1e9`, `0x1ea` | `eddbuf_entries`, `edd_mbr_sig_buf_entries` | |
| `0x1eb`, `0x1ec`, `0x1ef` | `kbd_status`, `secure_boot`, `sentinel` | |
| `0x1f1` | `hdr` (`setup_header`, 123 bytes) | yes |
| `0x290` | `edd_mbr_sig_buffer` | |
| `0x2d0` | `e820_table` (128 entries of 20 bytes) | yes |
| `0xd00` | `eddbuf` | |

`boot_e820_entry` is `addr: u64` at 0, `size: u64` at 8 and `type_: u32` at 16.

`screen_info` fields set by RAX: `orig_video_mode` (u8 at 6) = 3,
`orig_video_cols` (u8 at 7) = 80, `orig_video_lines` (u8 at 14) = 25,
`orig_video_isVGA` (u8 at 15) = 1, `orig_video_points` (u16 at 16) = 16.

### `setup_header`, 123 bytes

Add `0x1f1` for the offset in the file or zero page.

| Offset | Field | Offset | Field |
|---|---|---|---|
| 0 | `setup_sects` u8 | 53 | `ext_loader_ver` u8 |
| 1 | `root_flags` u16 | 54 | `ext_loader_type` u8 |
| 3 | `syssize` u32 | 55 | `cmd_line_ptr` u32 |
| 7 | `ram_size` u16 | 59 | `initrd_addr_max` u32 |
| 9 | `vid_mode` u16 | 63 | `kernel_alignment` u32 |
| 11 | `root_dev` u16 | 67 | `relocatable_kernel` u8 |
| 13 | `boot_flag` u16 | 68 | `min_alignment` u8 |
| 15 | `jump` u16 | 69 | `xloadflags` u16 |
| 17 | `header` u32 | 71 | `cmdline_size` u32 |
| 21 | `version` u16 | 75 | `hardware_subarch` u32 |
| 23 | `realmode_swtch` u32 | 79 | `hardware_subarch_data` u64 |
| 27 | `start_sys_seg` u16 | 87 | `payload_offset` u32 |
| 29 | `kernel_version` u16 | 91 | `payload_length` u32 |
| 31 | `type_of_loader` u8 | 95 | `setup_data` u64 |
| 32 | `loadflags` u8 | 103 | `pref_address` u64 |
| 33 | `setup_move_size` u16 | 111 | `init_size` u32 |
| 35 | `code32_start` u32 | 115 | `handover_offset` u32 |
| 39 | `ramdisk_image` u32 | 119 | `kernel_info_offset` u32 |
| 43 | `ramdisk_size` u32 | | |
| 47 | `bootsect_kludge` u32 | | |
| 51 | `heap_end_ptr` u16 | | |

## Guest memory operations used

These are in the vendored `vm-memory`, which stays when linux-loader goes.

```text
write_slice(buf, address):
    walk the regions covering [address, address + buf.len)
    first byte unmapped: fail with the region lookup error
    copy until the range ends or a gap is met
    copied < buf.len: fail PartialBuffer{expected, completed}  // the prefix stays written

read_exact_volatile_from(address, source, count):
    the same walk, filling each piece from source
    total < count: fail PartialBuffer{expected, completed}

checked_offset(base, n): a = base +c n; Some(a) if a is mapped, else None
last_addr():             maximum last address of all regions; 0 if there are none
```

## Errors

RAX formats `Cmdline` and `BzImage::load` failures into its own strings;
`load_cmdline` and `write_bootparams` failures arrive as `Error::LinuxLoader` and
`Error::LinuxBoot`.

| Type | Variant | Text |
|---|---|---|
| `cmdline::Error` | `InvalidCapacity` | `Invalid cmdline capacity provided.` |
| | `InvalidAscii` | `String contains a non-printable ASCII character.` |
| | `TooLarge` | `Inserting string would make command line too long.` |
| | `NullTerminator` | `Null terminator detected in the command line structure.` |
| | `NoBootArgsInserted` | `Cmdline cannot contain only init args.` |
| `loader::Error`, prefix `Kernel Loader: ` | `Bzimage(e)` | `failed to load bzImage kernel image: {e}` |
| | `InvalidCommandLine` | `invalid command line provided` |
| | `CommandLineCopy` | `failed writing command line to guest memory` |
| | `CommandLineOverflow` | `command line overflowed guest memory` |
| | `InvalidKernelStartAddress` | `invalid kernel start address` |
| | `MemoryOverflow` | `memory to load kernel image is not enough` |
| `bzimage::Error`, prefix `Kernel Loader: ` | `InvalidBzImage` | `Invalid bzImage` |
| | `Overflow` | `Overflow occurred during an arithmetic operation` |
| | `Underflow` | `Underflow occurred during an arithmetic operation` |
| | `ReadBzImageHeader` | `Unable to read bzImage header` |
| | `ReadBzImageCompressedKernel` | `Unable to read bzImage compressed kernel` |
| | `SeekBzImageEnd` | `Unable to seek bzImage end` |
| | `SeekBzImageHeader` | `Unable to seek bzImage header` |
| | `SeekBzImageCompressedKernel` | `Unable to seek bzImage compressed kernel` |
| `configurator::Error`, prefix `Boot Configurator: ` | `Linux(e)` | `failed to configure boot parameter by Linux Boot protocol.` |
| `linux::Error`, prefix `Linux Boot Configurator: ` | `ZeroPagePastRamEnd` | `the zero page extends past the end of guest memory.` |
| | `ZeroPageSetup` | `error writing to the zero page of guest memory.` |

A bad bzImage reads
`Kernel Loader: failed to load bzImage kernel image: Kernel Loader: Invalid bzImage`.
The `Linux(e)` text omits `e`; the detail is available only through `source()`.
The guest-memory cause of any failure is discarded in all these types.

## Differences from the local non-x86 path

| Behaviour | linux-loader, x86 hosts | `bootparam.rs`, other hosts |
|---|---|---|
| Minimum file | Implied by header checks and setup size | 0x250 bytes |
| `HdrS` | Required | Required |
| Protocol version of at least 2.00 | Required | Not checked |
| `LOADED_HIGH` | Required | Not checked |
| `code32_start` in the returned header | Set to the load address | Left as in the file |
| `boot_params` size | 4096 bytes | 3280 bytes; bytes `0xcd0` to `0xfff` of the guest page keep their old contents |
| Zero-page bounds check | `checked_offset` before the write | The write only |
| Command line | One copy including the NUL, after a range check | Text, then the NUL as a second write |
| PVH result | `PvhEntryIgnored` | `PvhEntryNotPresent` |
| Error type | The types above | `KernelLoad` text and `GuestMemory` |

To reuse `bootparam.rs` everywhere without losing behaviour, first add the version
and `LOADED_HIGH` checks, the `code32_start` update and a 4096-byte zero page.

## Remaining work to remove the crate

1. A `Cmdline` with `new`, `insert_str` and `as_cstring` as above.
2. The four `bootparam.rs` changes above.
3. A decision on `Error::LinuxLoader` and `Error::LinuxBoot`. Non-x86 hosts never
   construct them; x86 hosts do through `?`.
4. Replacement structure definitions for the KVM test
   `tests/suites/backend/kvm/memory_layout.rs`, which checks `boot_params` offsets.
5. Removal of the `[patch.crates-io]` entry, the version-cap comment beside
   `vm-memory`, and the same patch in the ASL parser and eBPF verification
   manifests.
