[← Dependency pseudocode](README.md)

# getrandom 0.4.3

## Use in RAX

| Site | Buffer | Error handling |
|---|---|---|
| `crates/user/core/src/entropy/mod.rs` | caller's slice | `io::Error::other(error)` |
| `crates/user/darwin/src/syscall/bsd/ptrace/registry/mod.rs` | 16 bytes | `io::Error::other(error.to_string())`; an all-zero result is then rejected |
| the registry's `tests.rs` | 8 bytes | test only |

RAX's runtime copy is built without `std`; a second copy with `std` exists only
for a build dependency. On `wasm32`/`wasm64` with `unknown` or `none` as the OS,
RAX omits the crate and returns `ErrorKind::Unsupported` itself.

## Entry point

```text
fill(dest: &mut [u8]) -> Result<(), Error>:
    if dest is empty: return Ok                      // no system call, no backend set-up
    return backend.fill_inner(dest)
```

`Ok` means that all of `dest` was written. After an error its contents are
unspecified: a prefix may have been overwritten.

## Backend selection

This is a compile-time choice; the first match wins. A `getrandom_backend` cfg
overrides it, and RAX sets none.

```text
linux, target_env = ""                                  -> linux_raw
haiku, redox, nto, aix                                  -> use_file
macos, openbsd, vita, emscripten                        -> getentropy
android on aarch64, arm, x86, x86_64                    -> linux_with_fallback
linux on aarch64, arm, powerpc, powerpc64, s390x,
         x86, x86_64                                    -> linux_with_fallback
linux musl on any other arch except riscv32/riscv64     -> linux_with_fallback
other linux/android, dragonfly, freebsd, hurd,
         illumos, cygwin, 3DS                           -> getrandom_libc
solaris, netbsd, fuchsia                                -> dedicated backends
ios, visionos, watchos, tvos                            -> apple_other
wasm32 wasi p1 / other wasi                             -> wasi_p1 / wasi_p2_3
hermit, vxworks, solid_asp3, x86_64 motor, x86_64 sgx   -> dedicated backends
windows with vendor win7                                -> windows_legacy
other windows                                           -> windows
anything else                                           -> compile error
```

The following sections cover the desktop, mobile and WASI backends. The
remaining dedicated backends serve targets that RAX does not list as hosts.

## Shared fill loop

```text
sys_fill_exact(buf, sys_fill):
    while buf is not empty:
        r = sys_fill(buf)                            // ssize_t-returning call
        if r > 0:
            if r > buf.len: fail UNEXPECTED          // kernel claims too many bytes
            buf = buf[r..]
        else if r == -1:
            e = errno
            if e != EINTR: fail from_errno(e)
            // EINTR: retry with the same buffer
        else: fail UNEXPECTED                        // 0, or negative other than -1
    return Ok
```

## Linux and Android with fallback

```text
static GETRANDOM_FN: AtomicPtr = null       // null = not initialized
NOT_AVAILABLE = pointer with value usize::MAX

fill_inner(dest):
    f = GETRANDOM_FN.load(Relaxed)
    if f == null:
        f = init()
        GETRANDOM_FN.store(f, Relaxed)      // racing threads may each run init; harmless
    if f == NOT_AVAILABLE: return use_file.fill_inner(dest)
    return sys_fill_exact(dest, |b| f(b.ptr, b.len, flags = 0))

init():
    if musl: f = libc::getrandom                                   // static reference
    else:    f = dlsym(RTLD_DEFAULT, "getrandom")
    if f == null: return NOT_AVAILABLE
    r = f(dangling_non_null, 0, 0)          // zero-length probe
    if r < 0:
        if errno == ENOSYS:                  return NOT_AVAILABLE  // old kernel
        if target is linux and errno == EPERM: return NOT_AVAILABLE // seccomp filter
    return f                                // other errors are left for the real call
```

With flags 0, `getrandom` draws from the urandom source and blocks only until
the kernel pool is first initialized.

## Device file fallback

```text
static FD: AtomicI32 = -1                   // -1 uninitialized, -2 being opened, >= 0 open

fill_inner(dest):
    fd = FD.load(Acquire)
    if fd == -1 or fd == -2: fd = open_or_wait()?
    return sys_fill_exact(dest, |b| read(fd, b.ptr, b.len))

open_or_wait():
    loop:
        match FD.load(Acquire):
            -1 -> if FD.compare_exchange_weak(-1, -2, AcqRel, Relaxed) succeeded: break
            -2 -> wait()
            fd -> return Ok(fd)
    result = open_fd()
    FD.store(result is Ok(fd) ? fd : -1, Release)   // failure permits a later retry
    if linux or android: futex(&FD, FUTEX_WAKE | FUTEX_PRIVATE_FLAG, INT_MAX)
    return result

open_fd():
    if linux or android: wait_until_rng_ready()?
    return open_readonly("/dev/urandom")

open_readonly(path):
    loop:
        fd = open(path, O_RDONLY | O_CLOEXEC)
        if fd >= 0: return Ok(fd)
        if errno != EINTR: fail from_errno(errno)

wait_until_rng_ready():                     // /dev/urandom never blocks before seeding
    fd = open_readonly("/dev/random")?
    loop:
        r = poll({fd, POLLIN}, 1, timeout = -1)
        if r >= 0: result = Ok; break
        if errno != EINTR: result = Err(from_errno(errno)); break
    close(fd)
    return result

wait():
    linux, android: futex(&FD, FUTEX_WAIT | FUTEX_PRIVATE_FLAG, expected = -2, no timeout)
    otherwise:      nanosleep(1 ms)
```

The `/dev/urandom` descriptor is kept for the life of the process.

## Direct system call (`linux_raw`)

```text
fill_inner(dest):
    loop:
        r = syscall(__NR_getrandom, dest.ptr, dest.len, 0)   // raw return, no errno
        if r == 0: fail UNEXPECTED
        if r > 0:
            if r > dest.len: fail UNEXPECTED
            dest = dest[r..]
            if dest is empty: return Ok
        else if r == -4: continue                            // -EINTR
        else: fail from_neg_error_code(r as i32)             // out of i32 range: UNEXPECTED
```

Call numbers: x86-64 318 (x32 adds `0x4000_0000`), x86 355, arm 384, aarch64,
riscv and loongarch64 278, s390x 349.

## Other hosts

```text
getrandom_libc.fill_inner(dest):
    return sys_fill_exact(dest, |b| libc::getrandom(b.ptr, b.len, 0))

getentropy.fill_inner(dest):                         // macOS
    for chunk in dest split into pieces of at most 256 bytes:
        match getentropy(chunk.ptr, chunk.len):
            0  -> continue
            -1 -> fail from_errno(errno)             // no EINTR retry
            _  -> fail UNEXPECTED
    return Ok

apple_other.fill_inner(dest):                        // iOS family
    if CCRandomGenerateBytes(dest.ptr, dest.len) != kCCSuccess: fail IOS_RANDOM_GEN
    return Ok

windows.fill_inner(dest):                            // raw-dylib import, bcryptprimitives.dll
    if ProcessPrng(dest.ptr, dest.len: usize) != TRUE: fail UNEXPECTED
    return Ok

windows_legacy.fill_inner(dest):                     // win7 vendor, advapi32.dll
    for chunk in dest split into pieces of at most i32::MAX bytes:
        if SystemFunction036(chunk.ptr, chunk.len as u32) is FALSE: fail WINDOWS_RTL_GEN_RANDOM
    return Ok

wasi_p1.fill_inner(dest):                            // wasi_snapshot_preview1
    r = random_get(dest.ptr as i32, dest.len as i32)
    if r == 0: return Ok
    if r <= 0xFFFF: fail from_neg_error_code(-r)     // negative r gives UNEXPECTED
    fail UNEXPECTED

wasi_p2_3.fill_inner(dest):                          // wasi:random/random get-random-u64
    split dest into (unaligned prefix, aligned u64 cells, suffix)
    prefix: if not empty, copy its length from the first bytes of one random u64
    cells:  one random u64 each
    suffix: as prefix
    return Ok                                        // cannot fail
```

## Errors

```text
struct Error(NonZeroI32)
    negative value       OS error; the magnitude is errno
    0x1_0000 + n         internal: 0 UNSUPPORTED, 1 ERRNO_NOT_POSITIVE, 2 UNEXPECTED,
                                   10 IOS_RANDOM_GEN and other platform codes
    0x2_0000 + n         custom; unreachable from RAX

from_errno(e):           e > 0 ? Error(-e) : ERRNO_NOT_POSITIVE
from_neg_error_code(c):  c < 0 ? Error(c)  : UNEXPECTED
raw_os_error():          value < 0 ? Some(-value) : None     // i32::MIN gives None

display, as built for RAX (no std):
    raw_os_error is Some(e)  "OS Error: {e}"          // number only, not strerror text
    UNSUPPORTED              "getrandom: this target is not supported"
    ERRNO_NOT_POSITIVE       "errno: did not return a positive value"
    UNEXPECTED               "unexpected situation"
    IOS_RANDOM_GEN           "SecRandomCopyBytes: iOS Security framework failure"
    WINDOWS_RTL_GEN_RANDOM   "RtlGenRandom: Windows system function failure"
    anything else            "Unknown Error: {value}"
```

`Error` implements `core::error::Error` with no source. Both RAX sites wrap it
in `io::Error::other`, so the errno is available to callers only as text.

## Replacement notes

- `libc::getrandom` on Linux, `getentropy` on macOS, `ProcessPrng` on Windows and
  `random_get` on WASI cover RAX's named hosts.
- The file fallback matters for kernels before 3.17 and for seccomp policies
  that answer `EPERM` or `ENOSYS`. Dropping it changes support for those.
- Keep the short-read loop, the `EINTR` retry and the 256-byte macOS limit.
- Returning `io::Error::from_raw_os_error` would be more informative than today.
  It also changes the error text and `ErrorKind`.
