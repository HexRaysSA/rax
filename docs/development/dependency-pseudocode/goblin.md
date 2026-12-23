[← Dependency pseudocode](README.md)

# goblin 0.10.7

RAX calls `goblin::elf::Elf::parse(&[u8])`. Default features are on, but the
Mach-O, PE, TE and archive modules are not reached.

## Use in RAX

| Site | Fields read after a successful parse |
|---|---|
| `crates/vm/src/machine/arm/arm926/boot.rs` | `is_64`, `e_machine`, `entry`, `PT_LOAD` headers |
| `crates/vm/src/machine/arm/virt/mod.rs` | `is_64`, `e_machine`, `entry`, `PT_LOAD` headers |
| `crates/vm/src/machine/hexagon/baremetal/mod.rs` | `is_64`, `little_endian`, `entry`, `PT_LOAD` headers; `e_machine` is not checked |
| `crates/vm/src/machine/riscv/virt/image.rs` | `is_64`, `little_endian`, `e_machine`, `e_type`, `e_version`, `e_ident[EI_VERSION]`, `e_ehsize`, `e_phentsize`, `entry`, all program headers, `syms`, `strtab` |
| `crates/vm/src/machine/x86_64/pc/machine/mod.rs` | `header.e_entry`, `PT_LOAD` headers |
| `crates/isa/arm/src/aarch32/adapter/tests/xscale/compiled_kernel.rs` | test: `entry`, `PT_LOAD` headers |
| `tests/suites/smir/components/lower/validation.rs` | test: `section_headers`, `shdr_strtab` |

The RISC-V loader rejects `PT_INTERP` and `PT_DYNAMIC`, then finds the test
harness address:

```text
for symbol in elf.syms:
    if symbol.st_shndx != 0 and elf.strtab.get_at(symbol.st_name) == Some("tohost"):
        two different st_value results are an error; otherwise remember st_value
```

## The main consequence

`Elf::parse` is eager and strict. All the steps below run for every image, and
an error in any of them fails the whole parse, including steps whose output RAX
never reads. A kernel with intact `PT_LOAD` headers is therefore rejected if, for
example, its section name table contains invalid UTF-8.

## Byte access (`scroll` 0.13.0)

```text
gread(bytes, &mut offset, T):                        // pread is the same on a copied offset
    if offset > bytes.len: fail Scroll(BadOffset(offset))
    rest = bytes[offset..]
    value, size = decode T from rest, or fail
    offset += size

integer of n bytes:
    if rest.len < n: fail Scroll(TooBig{size: n, len: rest.len})
    copy n bytes (any alignment) and swap if the file order differs from the host
struct:          fields in declaration order, each at the running offset
byte slice(n):   rest.len < n -> TooBig{n, rest.len}; otherwise borrow rest[..n]
str Length(n):   the same bound, then UTF-8 check -> BadInput{size: rest.len, "invalid utf8"}
str Delimiter(0): n = number of bytes before the first NUL, or all of rest if there is none;
                 then the UTF-8 check
```

A structure cut off by end of file reports the first field that does not fit,
not the size of the structure.

## Parse sequence

```text
Elf::parse(bytes):
     1  header          = parse_header(bytes)?
     2  is_64, order, entry, is_lib from the header
     3  program_headers = parse_program_headers(...)?
     4  interpreter     = scan PT_INTERP                 // cannot fail
     5  section_headers = parse_section_headers(...)?
     6  shdr_strtab     = get_strtab(e_shstrndx)?
     7  syms, strtab    = last SHT_SYMTAB and its linked strings?
     8  dynamic         = first PT_DYNAMIC?
     9  if dynamic: strings, relocations, symbol count, dynsyms?
    10  relocation sections?
    11  version sections?
    12  is_lib = is_lib and not is_pie
```

### 1. Header

```text
parse_header(b):
    if b.len < 16: fail Malformed("Too small")
    if b[0..4] != 7F 45 4C 46: fail BadMagic(LE64(b, 0))
    class = b[4]                                     // EI_CLASS
    if class not in {1, 2}: fail Malformed("invalid ELF class {class:x}")
    e_ident = b[0..16]
    match b[5]:                                      // EI_DATA
        1 -> little-endian;  2 -> big-endian
        d -> fail Malformed("invalid ELF endianness DATA type {d:x}")
    read the remaining fields in order
```

| Field | ELF32 offset, size | ELF64 offset, size |
|---|---|---|
| `e_type` | 16, 2 | 16, 2 |
| `e_machine` | 18, 2 | 18, 2 |
| `e_version` | 20, 4 | 20, 4 |
| `e_entry` | 24, 4 | 24, 8 |
| `e_phoff` | 28, 4 | 32, 8 |
| `e_shoff` | 32, 4 | 40, 8 |
| `e_flags` | 36, 4 | 48, 4 |
| `e_ehsize` | 40, 2 | 52, 2 |
| `e_phentsize` | 42, 2 | 54, 2 |
| `e_phnum` | 44, 2 | 56, 2 |
| `e_shentsize` | 46, 2 | 58, 2 |
| `e_shnum` | 48, 2 | 60, 2 |
| `e_shstrndx` | 50, 2 | 62, 2 |
| total | 52 | 64 |

ELF32 fields are widened to the 64-bit header type. goblin does **not** check
`EI_VERSION`, `e_version`, `e_type`, `e_machine`, `e_ehsize`, `e_phentsize` or
`e_shentsize`. Table strides are always the native 32/56 and 40/64 bytes, so an
image declaring another entry size is decoded at the wrong stride.

### 2. Derived header values

```text
little_endian = e_ident[5] == 1
is_64         = e_ident[4] == 2
entry         = e_entry as usize as u64              // truncated on 32-bit hosts
is_lib        = e_type == ET_DYN (3)
word          = is_64 ? 8 : 4
is_mips64el   = e_machine == 8 and is_64 and little_endian
```

`header.e_entry`, read by the PC loader, is not truncated; `elf.entry` is.

### 3. Program headers

```text
parse_program_headers(offset = e_phoff as usize, count = e_phnum):
    size = is_64 ? 56 : 32
    if count > bytes.len / size: fail BufferTooShort(count, "program headers")
    repeat count times: push gread(ProgramHeader)?
```

| Field | ELF32 offset, size | ELF64 offset, size |
|---|---|---|
| `p_type` | 0, 4 | 0, 4 |
| `p_flags` | 24, 4 | 4, 4 |
| `p_offset` | 4, 4 | 8, 8 |
| `p_vaddr` | 8, 4 | 16, 8 |
| `p_paddr` | 12, 4 | 24, 8 |
| `p_filesz` | 16, 4 | 32, 8 |
| `p_memsz` | 20, 4 | 40, 8 |
| `p_align` | 28, 4 | 48, 8 |

- The count guard bounds the allocation. It ignores the offset; reading past the
  end fails in `gread`.
- Segment extents, `p_filesz <= p_memsz`, alignment and overlap are not checked.
  Each RAX loader does its own checks.
- `PN_XNUM` (`0xffff`) is taken literally, as a count of 65535.
- `count == 0` succeeds for any offset.

### 4. Interpreter

```text
interpreter = None
for ph where p_type == 3 and p_filesz != 0:
    interpreter = pread(p_offset, str Length(p_filesz - 1)).ok()   // drops the final byte
```

The last such header wins, and a failed read resets the result to `None`.

### 5. Section headers

```text
parse_section_headers(offset = e_shoff as usize, count = e_shnum):
    if offset == 0: return []
    null = gread(SectionHeader)?                     // read even if count is 0
    if count == 0: count = null.sh_size              // extended numbering
    if count > bytes.len / (is_64 ? 64 : 40): fail BufferTooShort(count, "section headers")
    result = [null]
    for i in 1..count: push gread(SectionHeader)?
```

With a nonzero `e_shoff` the result has at least one entry, even when both
counts are 0.

| Field | ELF32 offset, size | ELF64 offset, size |
|---|---|---|
| `sh_name` | 0, 4 | 0, 4 |
| `sh_type` | 4, 4 | 4, 4 |
| `sh_flags` | 8, 4 | 8, 8 |
| `sh_addr` | 12, 4 | 16, 8 |
| `sh_offset` | 16, 4 | 24, 8 |
| `sh_size` | 20, 4 | 32, 8 |
| `sh_link` | 24, 4 | 40, 4 |
| `sh_info` | 28, 4 | 44, 4 |
| `sh_addralign` | 32, 4 | 48, 8 |
| `sh_entsize` | 36, 4 | 56, 8 |

### 6. String tables

```text
get_strtab(index):
    if index == 0xFFFF:                              // SHN_XINDEX
        if section_headers is empty: return empty table
        index = section_headers[0].sh_link
    if index >= section_headers.len: return empty table       // not an error
    s = section_headers[index]
    check_size(s)?
    return Strtab::parse(bytes, s.sh_offset, s.sh_size)

check_size(s):
    if s.sh_type == SHT_NOBITS (8) or s.sh_size == 0: return Ok
    if s.sh_offset + s.sh_size overflows u64 or exceeds bytes.len:
        fail Malformed("Section {sh_name} size ({sh_offset}) + offset ({sh_size})
                        is out of bounds. Overflowed: {bool}")
    if s.sh_addr + s.sh_size overflows u64:
        fail Malformed("Section {sh_name} size ({sh_addr}) + addr ({sh_size})
                        is out of bounds. Overflowed: {bool}")
```

The messages print the offset or address under "size" and the size under the
other label. Section type is not required to be `SHT_STRTAB`. Index 0 selects
the null section, which normally yields an empty table.

```text
Strtab::parse(bytes, offset, len):
    if offset > bytes.len:
        fail Malformed("String table offset ({offset}) is beyond file boundary ({bytes.len})")
    if offset + len overflows usize or exceeds bytes.len:
        fail Malformed("Strtable size ({len}) + offset ({offset}) is out of bounds
                        for {bytes.len} #bytes. Overflowed: {bool}")
    table = bytes[offset .. offset + len]
    strings = []                                     // ordered (start, str) pairs
    i = 0
    while i < table.len:
        s = pread(table, i, str Delimiter(0))?       // every string must be UTF-8
        strings.push((i, s))
        i += s.len + 1
```

A final string without a NUL is accepted. Cost is O(len) time, with one entry
per string.

```text
get_at(offset) -> Option<&str>:                      // O(log strings)
    binary-search strings by start
    exact match:         return that string
    before the first:    return None                 // only when the table is empty
    otherwise, with (start, s) the preceding entry:
        return s.get(offset - start ..)
        // suffix sharing works: "bar" inside "foobar"
        // offset of the terminating NUL: Some("")
        // beyond it, or inside a UTF-8 sequence: None
```

### 7. Symbols

```text
s = last section with sh_type == SHT_SYMTAB (2)
if none: syms and strtab are empty
else:
    count  = s.sh_entsize == 0 ? 0 : s.sh_size / s.sh_entsize
    if count > usize::MAX: fail Malformed("Symbol table count ({count}) from section header
                                           exceeds maximum possible value")   // 32-bit hosts
    syms   = Symtab::parse(bytes, s.sh_offset, count)?
    strtab = get_strtab(s.sh_link)?

Symtab::parse(bytes, offset, count):
    if offset >= bytes.len:
        fail Malformed("Symbol table offset ({offset}) is beyond file boundary ({bytes.len})")
    size = count * (is_64 ? 24 : 16)
        overflow: fail Malformed("Too many ELF symbols (offset {offset:#x}, count {count})")
    if size > bytes.len - offset:
        fail Malformed("Symbol table extends beyond file boundary
                        (requested: {size}, available: {bytes.len - offset})")
    keep bytes[offset .. offset + size]; decode entries during iteration
```

| Field | ELF32 offset, size | ELF64 offset, size |
|---|---|---|
| `st_name` | 0, 4 | 0, 4 |
| `st_info` | 12, 1 | 4, 1 |
| `st_other` | 13, 1 | 5, 1 |
| `st_shndx` | 14, 2 | 6, 2 |
| `st_value` | 4, 4 | 8, 8 |
| `st_size` | 8, 4 | 16, 8 |

`sh_entsize` determines the count but not the stride. Iteration cannot fail
after the bounds check and includes the null symbol. `SHT_SYMTAB` is not checked
with `check_size`, though its linked string table is.

### 8. Dynamic table

RAX reads none of the output of steps 8 to 11. They matter only as causes of
rejection.

```text
ph = first PT_DYNAMIC (2) header; if none, dynamic = None
data = p_filesz > 0 ? bytes[p_offset ..][.. p_filesz] : []
    out of range: fail Malformed("Invalid PT_DYNAMIC size (offset {p_offset:#x},
                                  filesz {p_filesz:#x})")
for i in 0 .. p_filesz / (2 * word):
    read d_tag, d_val as words; push; stop after pushing DT_NULL (0)
then apply each entry in order; a later duplicate wins

vm_to_offset(address):
    for each PT_LOAD where address >= p_vaddr and address - p_vaddr < p_memsz:
        return checked(p_offset + (address - p_vaddr))        // first match decides
    return None
```

The bound is `p_memsz`, not `p_filesz`, so an address in BSS converts to a file
offset beyond the segment's data.

| Tag | Stored value |
|---|---|
| `DT_NEEDED` 1 | `needed_count += 1` |
| `DT_PLTRELSZ` 2, `DT_RELASZ` 8, `DT_STRSZ` 10, `DT_RELSZ` 18 | value |
| `DT_STRTAB` 5, `DT_SYMTAB` 6, `DT_RELA` 7, `DT_REL` 17, `DT_JMPREL` 23 | file offset, or 0 if unmapped |
| `DT_HASH` 4, `DT_GNU_HASH` `0x6ffffef5` | `Some(offset)`, or `None` if unmapped |
| `DT_PLTREL` 20, `DT_SONAME` 14, `DT_FLAGS_1` `0x6ffffffb` | value |

Other recognised tags (`PLTGOT`, `RELAENT`, `SYMENT`, `INIT`, `FINI`, `RELENT`,
`TEXTREL`, `INIT_ARRAY`, `FINI_ARRAY`, their sizes, `FLAGS`, `VERSYM`,
`RELACOUNT`, `RELCOUNT`, `VERDEF`, `VERDEFNUM`, `VERNEED`, `VERNEEDNUM`) are
stored and not used by later steps. `VERDEFNUM`, a count, is wrongly passed
through `vm_to_offset`; nothing in the parse reads it.

### 9. Data reached through the dynamic table

```text
if dynamic:
    is_pie    = DT_FLAGS_1 & 0x0800_0000 != 0
    dynstrtab = Strtab::parse(bytes, strtab, strsz)?
    soname    = soname != 0 ? dynstrtab.get_at(soname) : None
    libraries = get_at of every DT_NEEDED; a miss logs a warning and is skipped
    rpaths    = hits for DT_RPATH (15); runpaths = hits for DT_RUNPATH (29)

    dynrelas  = relocs(rela,   relasz,   with_addend = true)?
    dynrels   = relocs(rel,    relsz,    with_addend = false)?
    pltrelocs = relocs(jmprel, pltrelsz, with_addend = (pltrel == 7))?

    if DT_GNU_HASH mapped:   n = gnu_hash_len(offset)?
    else if DT_HASH mapped:  n = hash_len(offset)?
    else:                    n = 0
    m = largest r_sym in dynrelas, dynrels, pltrelocs
    if m != 0: n = max(n, m + 1)
    dynsyms = Symtab::parse(bytes, symtab, n)?
```

A dynamic table without `DT_SYMTAB` leaves `symtab = 0`, which is in range for
any non-empty file.

```text
relocs(offset, filesz, with_addend):
    data  = filesz == 0 ? [] : bytes[offset ..][.. filesz]     // Scroll error if out of range
    count = filesz / entry_size                                // remainder ignored
    entry_size: ELF32 8 or 12 with addend; ELF64 16 or 24 with addend
    entry:      r_offset word, r_info word, optional signed r_addend word
    ELF32: r_sym = r_info >> 8;   r_type = r_info & 0xFF
    ELF64: r_sym = r_info >> 32;  r_type = r_info & 0xFFFF_FFFF
    is_mips64el first rearranges i = r_info to:
        (i << 32) | ((i >> 8) & 0xFF00_0000) | ((i >> 24) & 0x00FF_0000)
                  | ((i >> 40) & 0x0000_FF00) | ((i >> 56) & 0x0000_00FF)

gnu_hash_len(o):                                     // arithmetic uses plain operators
    buckets = u32(o); min_chain = u32(o + 4); bloom = u32(o + 8)     // each read may fail
    if any is 0: fail Malformed("Invalid DT_GNU_HASH: buckets_num={buckets}
                                 min_chain={min_chain} bloom_size={bloom}")
    table = o + 16 + bloom * word
    last  = maximum over i < buckets of u32(table + 4 * i)
    if last < min_chain: return 0
    p = table + 4 * buckets + 4 * (last - min_chain)
    loop:
        h = u32(p); last += 1; p += 4
        if h & 1: return last

hash_len(o):                                         // nchain
    if is_64 and e_machine in {EM_FAKE_ALPHA 41, EM_S390 22}: return u64(o + 4)
    return u32(o + 4)
```

The 64-bit case reads at `o + 4` although an 8-byte `nbucket` would put `nchain`
at `o + 8`. The GNU hash loops are bounded by the file length, because every read
is checked.

### 10. Relocation sections

```text
for (index, s) where sh_type == SHT_RELA (4) or SHT_REL (9):
    check_size(s)?
    shdr_relocs.push((index, relocs(s.sh_offset, s.sh_size, sh_type == SHT_RELA)?))
```

Only bounds are checked here; entries are decoded on demand.

### 11. Version sections

```text
versym  = first section of type 0x6FFF_FFFF: slice(sh_offset, sh_size)?
verdef  = first section of type 0x6FFF_FFFD: slice(sh_offset, sh_size)?, count = sh_info
verneed = first section of type 0x6FFF_FFFE: slice(sh_offset, sh_size)?, count = sh_info
```

## Errors

```text
Malformed(text)          "Malformed entity: {text}"
BadMagic(m)              "Invalid magic number: 0x{m:x}"
Scroll(e), IO(e)         the inner error's text; source() returns it
BufferTooShort(n, item)  "Buffer is too short for {n} {item}"

scroll TooBig            "type is too big ({size}) for {len}"
scroll BadOffset         "bad offset {offset}"
scroll BadInput          "bad input {msg} ({size})"
```

The loaders shown above prefix the text with `ELF parse error: ` or
`failed to parse ELF: ` inside `Error::KernelLoad`.

## Compared with RAX's own parser

`crates/user/core/src/image/elf/mod.rs` follows Linux `execve` rules and is not a
drop-in replacement for firmware:

| Behaviour | goblin | RAX parser |
|---|---|---|
| Class and byte order | From `e_ident`; invalid values rejected | Supplied by the caller; `parse_self_described` falls back to 64-bit little-endian for undefined values |
| `e_type` | Not checked | Must be `ET_EXEC` or `ET_DYN` |
| `e_phentsize` | Ignored | Must equal the native size |
| Program header table | Any count that fits, including 0 | Nonzero and at most 64 KiB |
| `PT_INTERP` | Never causes failure | First one must be in the file, 2 to 4096 bytes, NUL-terminated |
| Sections, symbols, strings | Parsed; errors are fatal | Not parsed |
| Raw `e_ident[EI_VERSION]` | Exposed | Not exposed |

A shared crate needs the raw header and program header decoder separated from the
Linux admission rules, plus an optional section, symbol and string reader for
`tohost`.

## Minimum replacement

Steps 1 to 3 serve four of the five production loaders. The RISC-V loader also
needs steps 5 to 7. Because `tohost` is optional there, a replacement can choose
to ignore a damaged symbol table, which differs from current behaviour. Regression
cases should include:

- both classes and both byte orders, and every truncation point in each table;
- `e_shoff == 0`, `e_shnum == 0` with extended numbering, and `SHN_XINDEX`;
- a missing `.symtab`, suffix-shared names, and two `.symtab` sections;
- images rejected today only because of steps 6 to 11, with the chosen outcome.
