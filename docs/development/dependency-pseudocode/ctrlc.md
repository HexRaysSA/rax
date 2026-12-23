[← Dependency pseudocode](README.md)

# ctrlc 3.5.2

## Use in RAX

`src/cli/mod.rs` contains the only call. It is compiled with the `profiling`
feature on non-wasm targets, and runs before the `Vmm` is constructed whether or
not `--profile` was given:

```text
ctrlc::set_handler(closure {
    eprintln("\n[profiling] Caught SIGINT, shutting down...")
    observability::profiling::shutdown()
    process::exit(0)
}).expect("Error setting Ctrl+C handler")
```

The `termination` feature is off, so SIGTERM and SIGHUP are not handled. RAX
does not call `try_set_handler`.

## State

```text
static INIT:      AtomicBool = false
static INIT_LOCK: Mutex<()>
static SEMAPHORE: platform semaphore        // one per process, never destroyed on success
```

## Registration, all platforms

```text
set_handler(user_handler: FnMut() + Send + 'static):
    return init_and_set_handler(user_handler, overwrite = true)

init_and_set_handler(user_handler, overwrite):
    if not INIT.load(Acquire):
        guard = INIT_LOCK.lock().unwrap()           // panics if poisoned
        if not INIT.load(Relaxed):
            set_handler_inner(user_handler, overwrite)?
            INIT.store(true, Release)
            return Ok
    fail MultipleHandlers                            // second and later calls

set_handler_inner(user_handler, overwrite):
    platform.init_os_handler(overwrite)?             // converted as under Errors
    spawn thread named "ctrl-c":
        loop forever:
            platform.block_ctrl_c()
                .expect("Critical system error while waiting for Ctrl-C")
            user_handler()
    if spawning failed: fail System(io_error)
    detach the thread
    return Ok
```

- The closure runs on an ordinary thread. It may allocate, lock and print.
- If the OS handler installs but the thread cannot start, the OS handler stays
  installed and `INIT` stays false. Signals are then swallowed.
- A panic in the closure ends the thread. Later signals only raise the semaphore.
- Signals are counted: *n* signals during one closure call cause up to *n* more
  calls. RAX's closure exits the process, so only the first matters.

## Unix

### Install

```text
init_os_handler(overwrite):
    sem_init()
    action.sa_handler = os_handler
    action.sa_flags   = SA_RESTART                   // QNX Neutrino: no flags
    action.sa_mask    = empty
    if sigaction(SIGINT, &action, &old) == -1: fail errno
    if not overwrite and old.handler != SIG_DFL:     // unreachable from RAX
        sigaction(SIGINT, &old, _).unwrap()
        fail EEXIST
    return Ok
```

The previous disposition is discarded. `SA_RESTART` makes the kernel restart
interrupted restartable system calls instead of returning `EINTR`.

### Semaphore, other than Apple

```text
sem_init():         libc::sem_init(&SEMAPHORE, pshared = 0, value = 0)   // result ignored
os_handler(signal): libc::sem_post(&SEMAPHORE)                           // result ignored
block_ctrl_c():     while libc::sem_wait(&SEMAPHORE) == -1 { }           // retries every error
                    return Ok
```

`sem_post` is async-signal-safe, so it is the only work done in signal context.
The wait loop does not look at `errno`; a persistent error would spin.

### Semaphore, Apple

```text
sem_init():         SEMAPHORE = dispatch_semaphore_create(0)             // panics on NULL
os_handler(signal): dispatch_semaphore_signal(SEMAPHORE)
block_ctrl_c():     dispatch_semaphore_wait(SEMAPHORE, DISPATCH_TIME_FOREVER)
                    return Ok
```

## Windows

```text
init_os_handler(_overwrite):                         // argument ignored
    SEMAPHORE = CreateSemaphoreA(security = NULL, initial = 0, maximum = 255, name = NULL)
    if SEMAPHORE == NULL: fail last_os_error()
    if SetConsoleCtrlHandler(os_handler, TRUE) == FALSE:
        error = last_os_error()                      // captured before cleanup
        CloseHandle(SEMAPHORE)
        SEMAPHORE = NULL
        fail error
    return Ok

os_handler(event_type) -> BOOL:                      // runs on a thread made by the system
    ReleaseSemaphore(SEMAPHORE, 1, NULL)             // result ignored
    return TRUE                                      // "handled"; no later handler runs

block_ctrl_c():
    match WaitForSingleObject(SEMAPHORE, INFINITE):
        WAIT_OBJECT_0 -> Ok
        WAIT_FAILED   -> fail last_os_error()
        r             -> fail io::Error(Other,
                           "WaitForSingleObject(), unexpected return value \"{r:x}\"")
```

`event_type` is ignored, so Ctrl-Break, console close, logoff and shutdown
events reach the closure as well as Ctrl-C. Windows terminates the process once
a close, logoff or shutdown handler returns, so the closure then races with
process termination.

## Errors

```text
enum Error { NoSuchSignal(Signal), MultipleHandlers, System(io::Error) }

from(platform_error):
    if not Windows and platform_error == EEXIST: MultipleHandlers
    else: System(io::Error::new(Other, platform_error))
          // the wrapper has no raw_os_error()

display: "Ctrl-C error: " + one of
    NoSuchSignal      "Signal could not be found from the system"
    MultipleHandlers  "Ctrl-C signal handler already registered"
    System            "Unexpected system error"
```

RAX uses `expect`, so a user would see the `Debug` form in a panic message.
From RAX's single call only `System` can occur.

## Interaction with raw mode

`crates/host/src/terminal/mod.rs` calls `signal()` for SIGINT and eight other fatal
signals the first time `RawTty::enable` changes a terminal. That happens in the
run loop, after ctrlc's registration, so it **replaces** ctrlc's disposition:

```text
stdin is a terminal, raw mode active (Unix):
    Ctrl-C key       -> ISIG is off, so the byte 0x03 goes to the guest; no signal
    external SIGINT  -> rax-host restores the terminal, sets SIG_DFL, re-raises
                        profiling::shutdown() does not run
stdin is not a terminal:
    SIGINT           -> ctrlc thread -> profiling::shutdown() -> exit(0)
```

This follows from source order; it was not run. A replacement built on
`rax-host` should decide which owner handles SIGINT.

## Minimum replacement

One registration, one semaphore or self-pipe written from the handler, and one
thread that waits and runs the profiling shutdown. On Windows, a console handler
that returns `TRUE`. Overwrite detection, error classification and repeat
delivery are not observable from RAX's call.
