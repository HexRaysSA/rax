[← Dependency pseudocode](README.md)

# sha2 0.10.9

RAX uses SHA-256 only. The `asm`, `compress` and `force-soft` features are off.

## Use in RAX

| Pattern | Sites |
|---|---|
| One-shot `Sha256::digest(bytes)` | `crates/vm/src/snapshot/pci/mod.rs`, `crates/checkpoint/src/resources/mod.rs` and its `wire/mod.rs`, `crates/backend/emulator/src/arm/boards/s5l8900/context/mod.rs`, `crates/vm/src/machine/arm/gt_b2710/mod.rs`, several identity checks under `crates/user/windows/src/` |
| Streaming `new`, `update`, `finalize` | `crates/devices/src/storage/block/mod.rs`, `crates/vm/src/snapshot/physical_memory/mod.rs`, `crates/user/windows/src/registry/game_config.rs` |
| Both | `crates/config/src/storage.rs` |

Results are converted to `[u8; 32]`, compared as a slice, or printed with
`{:x}`. RAX does not use `reset`, `finalize_into`, `io::Write`, cloning of a
hasher or SHA-224.

`[profile.dev.package.sha2]` in the root `Cargo.toml` keeps `opt-level = 3` with
debug assertions and overflow checks, because checkpoints hash memory on the
order of gigabytes.

## State

The public type is several generic wrappers around this:

```text
struct Sha256:
    state:     [u32; 8]     // H0..H7
    block_len: u64          // whole 64-byte blocks compressed so far
    buffer:    [u8; 64]
    pos:       u8           // valid bytes in buffer, always < 64

new():
    state = 6a09e667 bb67ae85 3c6ef372 a54ff53a 510e527f 9b05688c 1f83d9ab 5be0cd19
    block_len = 0; buffer = zeros; pos = 0
```

## Update

```text
update(data):
    room = 64 - pos
    if data.len < room:
        buffer[pos .. pos + data.len] = data
        pos += data.len
        return
    if pos != 0:
        buffer[pos .. 64] = data[.. room]
        data = data[room ..]
        compress_blocks([buffer])
    n = data.len / 64
    if n > 0: compress_blocks(data[.. 64 * n])       // one call, no copying
    tail = data[64 * n ..]
    buffer[.. tail.len] = tail
    pos = tail.len

compress_blocks(blocks):
    block_len += number of blocks
    compress(state, blocks)
```

Full blocks are compressed as soon as they are complete, so `pos` never stays at
64. Splitting input across calls does not change the result. An empty update
does nothing.

## Finalize

```text
finalize(self) -> [u8; 32]:
    bits = 8 * (pos + 64 * block_len)                // u64
    buffer[pos] = 0x80
    buffer[pos + 1 .. 64] = 0
    if pos > 55:                                     // no room for the 8-byte length
        compress(state, [buffer])
        block = zeros
        block[56 .. 64] = BE64(bits)
        compress(state, [block])
    else:
        buffer[56 .. 64] = BE64(bits)
        compress(state, [buffer])
    return state[0..8], each word big-endian

digest(data): h = new(); h.update(data); return h.finalize()
```

Padding blocks do not change `block_len`. FIPS 180-4 limits messages to fewer
than 2^64 bits; beyond that, the plain multiplication wraps in a release build
and panics under the overflow checks of the development profile. The state is not
zeroized.

## Backend selection

```text
x86, x86_64:     cached CPUID test ? compress_shani : compress_soft
all other hosts: compress_soft                       // AArch64 hardware needs feature "asm"
```

```text
static STORAGE: AtomicU8 = 0xFF                      // 0xFF unknown, 0 no, 1 yes

has_shani():                                         // Relaxed; racing detection is harmless
    if the build enables sha, sse2, ssse3 and sse4.1 at compile time: return true
    if STORAGE == 0xFF:
        l1 = cpuid(1); l7 = cpuid(7, 0)
        STORAGE = l1.edx[26] (SSE2) and l1.ecx[9] (SSSE3)
                  and l1.ecx[19] (SSE4.1) and l7.ebx[29] (SHA)
    return STORAGE == 1
```

The repository's x86-64-v3 baseline does not include SHA, so the run-time test
remains. No XGETBV check is made; only XMM registers are used.

## Compression

This is the FIPS 180-4 function that both backends compute:

```text
for each 64-byte block:
    W[t] = BE32(block, 4 * t)                                       t in 0..16
    W[t] = W[t-16] +w s0(W[t-15]) +w W[t-7] +w s1(W[t-2])           t in 16..64
    (a, b, c, d, e, f, g, h) = state
    for t in 0..64:
        x = h +w S1(e) +w Ch(e, f, g) +w K[t] +w W[t]
        y = S0(a) +w Maj(a, b, c)
        (h, g, f, e, d, c, b, a) = (g, f, e, d +w x, c, b, a, x +w y)
    state[i] = state[i] +w the matching variable

s0(x) = rotr(x, 7)  ^ rotr(x, 18) ^ (x >> 3)
s1(x) = rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
S0(x) = rotr(x, 2)  ^ rotr(x, 13) ^ rotr(x, 22)
S1(x) = rotr(x, 6)  ^ rotr(x, 11) ^ rotr(x, 25)
Ch(e, f, g)  = g ^ (e & (f ^ g))
Maj(a, b, c) = (a & b) ^ (a & c) ^ (b & c)
```

Constants `K[0..64]`, eight per row:

```text
428a2f98 71374491 b5c0fbcf e9b5dba5 3956c25b 59f111f1 923f82a4 ab1c5ed5
d807aa98 12835b01 243185be 550c7dc3 72be5d74 80deb1fe 9bdc06a7 c19bf174
e49b69c1 efbe4786 0fc19dc6 240ca1cc 2de92c6f 4a7484aa 5cb0a9dc 76f988da
983e5152 a831c66d b00327c8 bf597fc7 c6e00bf3 d5a79147 06ca6351 14292967
27b70a85 2e1b2138 4d2c6dfc 53380d13 650a7354 766a0abb 81c2c92e 92722c85
a2bfe8a1 a81a664b c24b8b70 c76c51a3 d192e819 d6990624 f40e3585 106aa070
19a4c116 1e376c08 2748774c 34b0bcb5 391c0cb3 4ed8aa4a 5b9cca4f 682e6ff3
748f82ee 78a5636f 84c87814 8cc70208 90befffa a4506ceb bef9a3f7 c67178f2
```

They were recomputed from the cube roots of the first 64 primes and match the
crate's table.

### Portable backend

The code models the SHA-NI instructions with `[u32; 4]` arrays. Index 0 is the
most significant lane. It keeps a 16-word schedule window, not 64 words.

```text
K4[i] = [K[4i+3], K[4i+2], K[4i+1], K[4i]]

compress_soft(state, blocks):
    s = local copy of state
    for block in blocks:
        b[t] = BE32(block, 4 * t)
        abef = [s0, s1, s4, s5];  cdgh = [s2, s3, s6, s7]
        w0 = [b3, b2, b1, b0];     w1 = [b7, b6, b5, b4]
        w2 = [b11, b10, b9, b8];   w3 = [b15, b14, b13, b12]

        rounds4(w0, 0); rounds4(w1, 1); rounds4(w2, 2); rounds4(w3, 3)
        ring = (w0, w1, w2, w3, w4)
        for i in 4..16:                              // unrolled in the source
            ring[4] = schedule(ring[0], ring[1], ring[2], ring[3])
            rounds4(ring[4], i)
            rotate ring left by one                  // the oldest register is reused next

        [a, b, e, f] = abef;  [c, d, g, h] = cdgh
        s = s +w [a, b, c, d, e, f, g, h]
    state = s

rounds4(w, i):
    t    = w +w K4[i]                                // lane by lane
    cdgh = round_x2(cdgh, abef, t)
    abef = round_x2(abef, cdgh, [t[2], t[3], t[0], t[1]])

round_x2(cdgh, abef, wk):                            // SHA256RNDS2
    [_, _, wk1, wk0] = wk
    do the round step above twice, using wk0 and then wk1 as K + W
    return [a, b, e, f]                              // the old a, b, e, f are the new c, d, g, h

schedule(v0, v1, v2, v3):
    t = msg1(v0, v1) +w [v3[3], v2[0], v2[1], v2[2]]
    return msg2(t, v3)

msg1(v0, v1):                                        // SHA256MSG1
    return v0 +w s0 applied to each lane of [v1[3], v0[0], v0[1], v0[2]]

msg2([x3, x2, x1, x0], [w15, w14, _, _]):            // SHA256MSG2
    w16 = x0 +w s1(w14)
    w17 = x1 +w s1(w15)
    w18 = x2 +w s1(w16)
    w19 = x3 +w s1(w17)
    return [w19, w18, w17, w16]
```

A plain FIPS loop gives the same digest; this shape is an implementation choice.

### SHA-NI backend

```text
compress_shani(state, blocks):                       // sha, sse2, ssse3, sse4.1
    MASK = set_epi64x(0x0C0D0E0F08090A0B, 0x0405060700010203)     // swap bytes in each u32
    dcba = loadu(state + 0);  efgh = loadu(state + 4 words)
    cdab = pshufd(dcba, 0xB1)
    efgh = pshufd(efgh, 0x1B)
    abef = palignr(cdab, efgh, 8)
    cdgh = pblendw(efgh, cdab, 0xF0)

    for block in blocks:
        saved = (abef, cdgh)
        w0..w3 = pshufb(loadu(block + 16 * i), MASK)
        the same 16 groups as the portable code, where
            rounds4(w, i):
                t    = paddd(w, K4[i])
                cdgh = sha256rnds2(cdgh, abef, t)
                abef = sha256rnds2(abef, cdgh, pshufd(t, 0x0E))
            schedule(v0, v1, v2, v3) =
                sha256msg2(paddd(sha256msg1(v0, v1), palignr(v3, v2, 4)), v3)
        abef = paddd(abef, saved.abef);  cdgh = paddd(cdgh, saved.cdgh)

    feba = pshufd(abef, 0x1B);  dchg = pshufd(cdgh, 0xB1)
    storeu(state + 0,       pblendw(feba, dchg, 0xF0))
    storeu(state + 4 words, palignr(dchg, feba, 8))
```

`K4[i]` is loaded with `set_epi32`, whose first argument is the highest lane, so
`K[4i]` is in lane 0. All loads and stores tolerate any alignment.

## Output value

`finalize` and `digest` return `GenericArray<u8, U32>`. RAX relies on:

```text
into [u8; 32]   the same bytes
[..]            slice access and comparison
{:x}            64 lowercase digits, most significant nibble first
                a precision truncates; one above 64 panics
                width, fill and '#' are ignored
```

A replacement returning `[u8; 32]` needs a hex helper, since arrays do not
implement `LowerHex`.

## Checks for a replacement

- FIPS 180-4 vectors for the empty message, `abc` and the 448-bit message, plus
  one million `a` bytes.
- Lengths 0, 1, 55, 56, 57, 63, 64, 65, 119, 120 and 128, each split at every
  position, compared with one-shot hashing.
- Portable and hardware results on the same random input.
- Existing checkpoint and storage fixtures: digests are persisted, so any change
  breaks compatibility.
- Throughput on multi-megabyte input for release and development profiles, on an
  x86 host with SHA-NI, one without, and an AArch64 host. No figures exist yet.
  An AArch64 hardware path would be new behaviour, not parity.
