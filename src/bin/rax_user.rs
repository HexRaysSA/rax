//! `rax-user`: run Linux ELF, macOS Mach-O, or Windows PE programs on RAX's
//! software CPUs.
//!
//! ```text
//! rax-user [OPTIONS] <PROGRAM> [ARGS]...
//! ```
//!
//! The personality follows the executable's format: an ELF file runs under
//! the Linux personality (x86-64, AArch64, RV64, or the partial i386 and ARM
//! EABI compatibility ones, from the ELF header), a Mach-O or fat file under
//! the Darwin personality (x86-64 or arm64; `--arch` picks a fat file's
//! slice), and a PE file under the Windows personality (x86, x64, or ARM64).
//! A `#!` script whose interpreter is a Mach-O program runs that interpreter
//! under the Darwin personality as `execve` would.
//! The exit status is the guest's: its `exit` code; when a signal killed it,
//! death by the same signal, or `128 + N` for a signal whose default action
//! dumps core (so the host records no crash of the emulator) or that the
//! host lacks; 125 for an emulator failure; 126 when the program cannot be
//! executed, including when this build leaves out its personality; and 127
//! when it cannot be found. Asynchronous host signals
//! (terminal interrupts, `kill` from other processes, window changes, ...)
//! are forwarded to Unix guests. Windows hosts preserve all 32 bits of a
//! Windows guest exit code; Unix hosts report its low 8 bits.

#[cfg(any(unix, windows))]
mod cli {
    use std::path::PathBuf;

    use clap::Parser;
    #[cfg(all(unix, feature = "user-linux"))]
    use rax::user::linux::loader::ImageFile;
    #[cfg(all(unix, feature = "user-linux"))]
    use rax::user::linux::{ExitStatus, LinuxConfig, LinuxProcess};
    #[cfg(feature = "user-windows")]
    use rax::user::windows::{WindowsConfig, WindowsProcess};
    use rax_record::cli::Guest;

    #[derive(clap::ValueEnum, Clone, Copy, Debug)]
    enum Personality {
        Auto,
        Linux,
        Windows,
    }

    #[derive(clap::ValueEnum, Clone, Copy, Debug)]
    enum WindowsLibraries {
        Auto,
        Native,
        Builtin,
    }

    #[derive(clap::ValueEnum, Clone, Copy, Debug)]
    pub enum CliThreadingMode {
        Auto,
        Parallel,
        Deterministic,
    }

    impl From<CliThreadingMode> for rax::user::sched::UserThreadingMode {
        fn from(mode: CliThreadingMode) -> Self {
            match mode {
                CliThreadingMode::Auto => Self::Auto,
                CliThreadingMode::Parallel => Self::Parallel,
                CliThreadingMode::Deterministic => Self::Deterministic,
            }
        }
    }

    #[derive(clap::ValueEnum, Clone, Copy, Debug)]
    pub enum CliTsoPolicy {
        Auto,
        Strict,
        Relaxed,
    }

    #[derive(Clone, Copy, Debug)]
    enum ArmCpu {
        Auto,
        Isa(rax_core::guest::Aarch32Isa),
    }

    /// Parses `--arm-cpu`: `"auto"` leaves core selection to `.ARM.attributes`
    /// auto-detection, while any core/ISA name (e.g. `arm926ej-s`, `armv5tej`,
    /// `armv4`, `armv4t`, `xscale`, `iwmmxt2`, `v7-a`) pins that profile.
    fn parse_arm_cpu(s: &str) -> Result<ArmCpu, String> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("auto") {
            return Ok(ArmCpu::Auto);
        }
        rax_core::guest::Aarch32Isa::parse_name(trimmed)
            .map(ArmCpu::Isa)
            .ok_or_else(|| {
                format!(
                    "unknown 32-bit ARM CPU/ISA {s:?} (expected auto, v4/sa1100, v4t/arm7tdmi, v5t/arm922t, v5te/arm946e-s, v5tej/arm926ej-s, xscale, iwmmxt, iwmmxt2, v6, v6k, v6t2, v7-a, or v8-a32)"
                )
            })
    }

    /// Parses a byte size with an optional `K`, `M`, `G`, or `T` suffix
    /// (binary multiples).
    fn parse_size(s: &str) -> Result<u64, String> {
        let s = s.trim();
        let (digits, shift) = match s.char_indices().last() {
            Some((i, c)) if c.is_ascii_alphabetic() => {
                let shift = match c.to_ascii_uppercase() {
                    'K' => 10,
                    'M' => 20,
                    'G' => 30,
                    'T' => 40,
                    _ => return Err(format!("unknown size suffix in {s:?}")),
                };
                (&s[..i], shift)
            }
            _ => (s, 0),
        };
        let n: u64 = digits.parse().map_err(|_| format!("invalid size {s:?}"))?;
        n.checked_shl(shift)
            .filter(|v| v >> shift == n)
            .ok_or_else(|| format!("size {s:?} overflows"))
    }

    #[derive(Parser, Debug)]
    #[command(
        name = "rax-user",
        version,
        about = "Run a Linux ELF, macOS Mach-O, or Windows PE program on RAX's software CPUs",
        long_about = "rax-user selects Linux for ELF, Darwin for Mach-O, and Windows for PE images. \
Windows guests use x86, x64, or ARM64 instructions; Windows hosts select installed system \
DLLs by default, while Unix hosts use built-in DLL services. Linux guests \
load as the kernel's binfmt_elf would (with address-space randomization disabled); ELF32 i386 \
and ARM EABI use partial compatibility syscall tables. \
Linux hosts use their installed interpreter and libraries; --sysroot optionally supplies an overlay. \
Darwin guests map Mach-O images and /usr/lib/dyld as XNU's exec does; dyld maps its shared \
cache through emulated shared-region calls. --sysroot supplies dyld and the cache when needed. \
A #! script with a Mach-O interpreter runs that interpreter as execve would.",
        override_usage = "rax-user [OPTIONS] <PROGRAM> [ARGS]..."
    )]
    pub struct Cli {
        /// OS personality; auto selects from the executable file signature.
        #[arg(long, value_enum, default_value_t = Personality::Auto)]
        os: Personality,
        /// Windows DLL provider: auto uses installed libraries on Windows
        /// and built-in services on Unix; native requires a Windows host.
        #[arg(long, value_enum, default_value_t = WindowsLibraries::Auto)]
        windows_libraries: WindowsLibraries,
        /// Enable the portable GameOS guest memory partition profile.
        #[arg(long)]
        windows_gameos: bool,
        /// Enable the isolated GameOS launch model for offline analysis.
        #[arg(long, requires = "windows_gameos")]
        windows_gameos_analysis: bool,
        /// Map a Windows drive letter to a host directory (repeatable C=/dir).
        #[arg(long, value_name = "LETTER=DIR")]
        drive: Vec<String>,
        /// Additional Windows DLL search directory (repeatable).
        #[arg(long, value_name = "DIR")]
        dll_path: Vec<PathBuf>,
        /// Exact Windows command line, overriding the generated argument string.
        #[arg(long, value_name = "TEXT")]
        command_line: Option<String>,
        /// Guest root overlay: absolute guest paths that exist under DIR
        /// resolve there (QEMU -L semantics).
        #[arg(short = 'L', long, value_name = "DIR")]
        pub sysroot: Option<PathBuf>,
        /// Set an environment variable (repeatable).
        #[arg(short = 'E', long = "env", value_name = "VAR=VALUE")]
        pub set_env: Vec<String>,
        /// Remove an environment variable (repeatable).
        #[arg(short = 'U', long = "unset-env", value_name = "VAR")]
        pub unset_env: Vec<String>,
        /// Start from an empty environment instead of rax-user's own.
        #[arg(long)]
        pub clear_env: bool,
        /// Use NAME as argv[0] instead of PROGRAM.
        #[arg(short = '0', long, value_name = "NAME")]
        argv0: Option<String>,
        /// Guest working directory (default: the current directory).
        #[arg(short = 'C', long, value_name = "DIR")]
        pub cwd: Option<String>,
        /// Log every system call to standard error.
        #[arg(long)]
        pub strace: bool,
        /// Darwin guests: dump each Mach message sent and received (its
        /// header, its descriptors, and at most LIMIT bytes, default 4K,
        /// of its contents, of each out-of-line region, and of its
        /// auxiliary data). Implies --strace.
        #[arg(
            long,
            value_name = "LIMIT",
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "4K",
            value_parser = parse_size
        )]
        pub strace_mach_msg: Option<u64>,
        /// Darwin guests: show the caller's PC (`rip=` on x86-64, `pc=` on
        /// arm64) on each traced call. Implies --strace.
        #[arg(long)]
        pub strace_pc: bool,
        /// Darwin guests: follow each traced call with a frame-pointer
        /// backtrace of its caller, at most DEPTH frames (default 16).
        /// Implies --strace.
        #[arg(
            long,
            value_name = "DEPTH",
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "16"
        )]
        pub strace_stack: Option<usize>,
        /// Write a binary instruction and memory-access trace of an x86-64 or
        /// i386 guest to FILE (inspect with `rax-trace-map FILE`). Other guests
        /// write an empty trace; use --trace for them.
        #[arg(long, value_name = "FILE")]
        pub mem_trace: Option<PathBuf>,
        /// Write every executed guest instruction to FILE.
        #[arg(long, value_name = "FILE")]
        pub trace: Option<PathBuf>,
        #[command(flatten)]
        pub record: rax_record::cli::RecordArgs,
        /// Deterministic seed for AT_RANDOM and getrandom (default: host entropy).
        #[arg(long, value_name = "N")]
        pub seed: Option<u64>,
        /// RLIMIT_STACK soft limit and [stack] mapping size (default 8M).
        #[arg(short = 's', long, value_name = "SIZE", value_parser = parse_size)]
        pub stack_size: Option<u64>,
        /// Guest memory arena size; committed on demand (default 16G).
        #[arg(long, value_name = "SIZE", value_parser = parse_size)]
        pub memory: Option<u64>,
        /// Accepted for compatibility. RISC-V guests use the SMIR JIT by default
        /// where it is available; set RAX_NO_JIT=1 to turn it off.
        #[arg(long)]
        pub riscv_jit: bool,
        /// 32-bit ARM CPU/ISA profile for Linux ELF32 `EM_ARM` guests (`auto`,
        /// `v4`/`sa1100`, `v4t`/`arm7tdmi`, `v5t`, `v5te`/`arm946e-s`,
        /// `v5tej`/`arm926ej-s`, `xscale`, `iwmmxt`, `iwmmxt2`, `v6`, `v7-a`, `v8-a32`).
        #[arg(long, value_name = "CPU", value_parser = parse_arm_cpu)]
        arm_cpu: Option<ArmCpu>,
        /// Kernel release reported by uname (default 6.19.0).
        #[arg(long, value_name = "RELEASE")]
        pub kernel_release: Option<String>,
        /// Instructions per scheduling slice (default 1,048,576). x86 guests of
        /// the Linux and Darwin personalities use it only with
        /// `--threading-mode deterministic`.
        #[arg(long, value_name = "N")]
        pub slice: Option<u64>,
        /// Architecture to run a universal (fat) Mach-O file as:
        /// `x86_64` or `arm64` (default: the host's).
        #[arg(long, value_name = "ARCH")]
        pub arch: Option<String>,
        /// Leave host signals at their host dispositions instead of
        /// forwarding them to the guest, and report every guest killed by a
        /// signal with exit status 128 + N.
        #[arg(long)]
        pub no_signal_forwarding: bool,
        /// Guest-thread host scheduling policy: auto (1:1 OS threads when
        /// multi-threaded), parallel, or deterministic (single-threaded). With
        /// --record, auto means deterministic.
        #[arg(long, value_enum, default_value_t = CliThreadingMode::Auto)]
        threading_mode: CliThreadingMode,
        /// Number of virtual CPUs exposed to the guest (1..=64).
        #[arg(long, value_name = "N")]
        pub cpus: Option<u32>,
        /// Memory ordering of x86 programs on AArch64 hosts. `auto` keeps the
        /// x86 order while threads or forked processes run at the same time.
        #[arg(long, value_enum, default_value_t = CliTsoPolicy::Auto)]
        pub tso_policy: CliTsoPolicy,
        /// Start a GDB Remote Serial Protocol stub on TCP `127.0.0.1:<PORT>`
        /// and pause at entry waiting for a debugger to attach.
        #[arg(long, value_name = "PORT")]
        pub gdb: Option<u16>,
        /// The executable (ELF, Mach-O, or PE), then the arguments passed to
        /// it: everything after PROGRAM is the program's, options included.
        #[arg(value_name = "PROGRAM", required = true, trailing_var_arg = true)]
        command: Vec<String>,
    }

    impl Cli {
        /// The executable.
        pub fn program(&self) -> PathBuf {
            PathBuf::from(&self.command[0])
        }

        /// The arguments passed to the program.
        pub fn args(&self) -> &[String] {
            &self.command[1..]
        }

        /// Whether a recording chooses how threads run.
        pub fn records_in_turns(&self) -> bool {
            self.record.record.is_some() && matches!(self.threading_mode, CliThreadingMode::Auto)
        }

        /// How guest threads run.
        pub fn threading(&self) -> rax::user::sched::UserThreadingMode {
            if self.records_in_turns() {
                return CliThreadingMode::Deterministic.into();
            }
            self.threading_mode.into()
        }
    }

    #[cfg(unix)]
    fn environment(cli: &Cli) -> Vec<Vec<u8>> {
        use std::os::unix::ffi::OsStrExt;
        let mut env: Vec<(Vec<u8>, Vec<u8>)> = if cli.clear_env {
            Vec::new()
        } else {
            std::env::vars_os()
                .map(|(k, v)| (k.as_bytes().to_vec(), v.as_bytes().to_vec()))
                .collect()
        };
        for name in &cli.unset_env {
            env.retain(|(k, _)| k.as_slice() != name.as_bytes());
        }
        for pair in &cli.set_env {
            let (k, v) = pair.split_once('=').unwrap_or((pair.as_str(), ""));
            env.retain(|(ek, _)| ek.as_slice() != k.as_bytes());
            env.push((k.as_bytes().to_vec(), v.as_bytes().to_vec()));
        }
        env.into_iter()
            .map(|(mut k, v)| {
                k.push(b'=');
                k.extend_from_slice(&v);
                k
            })
            .collect()
    }

    /// Reports a program whose personality this build leaves out.
    #[cfg(not(all(
        feature = "user-darwin",
        feature = "user-linux",
        feature = "user-windows"
    )))]
    fn unavailable(program: &str, personality: &str, feature: &str) -> i32 {
        eprintln!(
            "rax-user: {program}: the {personality} personality is not included in this build \
             (enable the {feature} feature)"
        );
        126
    }

    pub fn main() -> i32 {
        let cli = Cli::parse();
        match cli.tso_policy {
            CliTsoPolicy::Auto => {}
            CliTsoPolicy::Strict => {
                // SAFETY: called at process startup before any worker thread is spawned.
                unsafe { std::env::set_var("RAX_TSO_POLICY", "strict") };
            }
            CliTsoPolicy::Relaxed => {
                // SAFETY: called at process startup before any worker thread is spawned.
                unsafe { std::env::set_var("RAX_TSO_POLICY", "relaxed") };
            }
        }
        #[cfg(windows)]
        if matches!(cli.os, Personality::Linux) {
            eprintln!("rax-user: the Linux personality requires a Unix host (Linux or macOS)");
            return 125;
        }
        if let Err(error) = cli.record.settings(Guest::Program) {
            eprintln!("rax-user: {error}");
            return 125;
        }
        if let Some(path) = &cli.mem_trace
            && let Err(error) = rax::observability::memtrace::start(path)
        {
            eprintln!("rax-user: cannot start trace {}: {error}", path.display());
            return 125;
        }
        let program = cli.program().to_string_lossy().into_owned();
        let bytes = match std::fs::read(cli.program()) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("rax-user: {program}: {e}");
                return if e.kind() == std::io::ErrorKind::NotFound {
                    127
                } else {
                    126
                };
            }
        };
        let windows = matches!(cli.os, Personality::Windows)
            || matches!(cli.os, Personality::Auto) && bytes.starts_with(b"MZ");
        #[cfg(not(feature = "user-windows"))]
        if windows {
            return unavailable(&program, "Windows", "user-windows");
        }
        #[cfg(feature = "user-windows")]
        if windows {
            let native_libraries = match cli.windows_libraries {
                WindowsLibraries::Auto => cfg!(windows) && !cli.windows_gameos,
                WindowsLibraries::Builtin => false,
                WindowsLibraries::Native if cfg!(windows) => true,
                WindowsLibraries::Native => {
                    eprintln!("rax-user: installed Windows libraries require a Windows host");
                    return 125;
                }
            };
            let mut config = WindowsConfig::new(cli.program(), cli.args().to_vec());
            config.native_libraries = native_libraries;
            if cli.windows_gameos && native_libraries {
                eprintln!("rax-user: --windows-gameos requires built-in Windows libraries");
                return 126;
            }
            config.gameos = cli.windows_gameos;
            config.gameos_analysis = cli.windows_gameos_analysis;
            #[cfg(windows)]
            {
                // Preserve native drive identities even when the executable
                // and current directory reside on different volumes.
                config.drives = match windows_drives() {
                    Ok(drives) => drives,
                    Err(error) => {
                        eprintln!("rax-user: cannot discover Windows drives: {error}");
                        return 125;
                    }
                };
            }
            config.argv0 = cli.argv0.clone();
            config.command_line = cli.command_line.clone();
            config.cwd = cli.cwd.clone();
            config.dll_paths = cli.dll_path.clone();
            config.trace = cli.strace;
            config.instruction_trace = cli.trace.clone();
            config.seed = cli.seed;
            config.threading_mode = cli.threading();
            config.cpus = cli.cpus;
            if let Some(size) = cli.memory {
                config.arena_bytes = size;
            }
            if let Some(slice) = cli.slice {
                config.slice_insns = slice.max(1);
            }
            if cli.clear_env {
                config.env = Some(Vec::new());
            }
            if !cli.unset_env.is_empty() {
                let arch = rax::user::image::pe::PeImage::parse(bytes.clone())
                    .ok()
                    .and_then(|p| rax::user::windows::WinArch::from_machine(p.headers().machine));
                if let Some(arch) = arch {
                    let mut env = config
                        .env
                        .clone()
                        .unwrap_or_else(|| config.default_environment(arch));
                    env.retain(|(key, _)| {
                        !cli.unset_env
                            .iter()
                            .any(|unset| key.eq_ignore_ascii_case(unset))
                    });
                    config.env = Some(env);
                }
            }
            for pair in &cli.set_env {
                let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
                config
                    .env_overrides
                    .push((name.to_owned(), value.to_owned()));
            }
            for drive in &cli.drive {
                let Some((letter, root)) = drive.split_once('=') else {
                    eprintln!("rax-user: invalid drive mapping {drive:?}: expected LETTER=DIR");
                    return 126;
                };
                let letter = letter.strip_suffix(':').unwrap_or(letter);
                if letter.len() != 1
                    || !letter.as_bytes()[0].is_ascii_alphabetic()
                    || root.is_empty()
                {
                    eprintln!("rax-user: invalid drive mapping {drive:?}");
                    return 126;
                }
                config.drives.set(
                    letter.chars().next().expect("one ASCII letter"),
                    PathBuf::from(root),
                );
            }
            // Format detection above is a preflight. Process creation opens,
            // reads and retains the executable's actual file identity.
            let mut process = match WindowsProcess::spawn(config) {
                Ok(process) => process,
                Err(e) => {
                    eprintln!("rax-user: {program}: {e}");
                    return windows_exit_code(e.exit_code());
                }
            };
            if let Err(error) = crate::observers::start(&cli, &program, &process) {
                eprintln!("rax-user: {error}");
                return 125;
            }
            if let Some(port) = cli.gdb {
                return match rax::user::debug::UserGdbServer::serve_port(port, &mut process) {
                    Ok(code) => code,
                    Err(e) => {
                        eprintln!("rax-user: gdb stub error on port {port}: {e}");
                        125
                    }
                };
            }
            let status = process.run();
            if !matches!(status, rax::user::windows::ExitStatus::Exited(0)) {
                eprintln!("rax-user: {program}: {status}");
            }
            return match status {
                rax::user::windows::ExitStatus::Exited(code) => windows_exit_code(code),
                rax::user::windows::ExitStatus::Internal(_) => 125,
            };
        }
        #[cfg(unix)]
        {
            run_unix(&cli, program, bytes)
        }
        #[cfg(windows)]
        {
            eprintln!("rax-user: {program}: not a supported Windows PE image");
            126
        }
    }

    #[cfg(all(windows, feature = "user-windows"))]
    fn windows_drives() -> std::io::Result<rax::user::windows::filesystem::DriveMap> {
        rax::user::windows::filesystem::DriveMap::from_host()
    }

    #[cfg(feature = "user-windows")]
    fn windows_exit_code(code: u32) -> i32 {
        #[cfg(windows)]
        {
            code as i32
        }
        #[cfg(unix)]
        {
            (code & 0xFF) as i32
        }
    }

    #[cfg(unix)]
    fn run_unix(cli: &Cli, program: String, bytes: Vec<u8>) -> i32 {
        let argv0 = cli.argv0.clone().unwrap_or_else(|| program.clone());
        let argv: Vec<Vec<u8>> = std::iter::once(argv0)
            .chain(cli.args().iter().cloned())
            .map(String::into_bytes)
            .collect();
        if !matches!(cli.os, Personality::Linux) && rax::user::image::macho::is_macho(&bytes) {
            #[cfg(feature = "user-darwin")]
            return crate::darwin::run(cli, &program, argv, environment(cli));
            #[cfg(not(feature = "user-darwin"))]
            return unavailable(&program, "Darwin", "user-darwin");
        }
        // A `#!` script whose interpreter is a Mach-O program runs that
        // interpreter as execve does (exec_shell_imgact): the interpreter
        // line's words, the script's path, then the arguments after
        // argv[0].
        #[cfg(feature = "user-darwin")]
        if !matches!(cli.os, Personality::Linux)
            && let Some(line) = rax::user::darwin::exec::image::shell_imgact(&bytes)
        {
            let Ok(words) = line else {
                eprintln!("rax-user: {program}: malformed interpreter line");
                return 126;
            };
            let interp = String::from_utf8_lossy(&words[0]).into_owned();
            let host = match &cli.sysroot {
                Some(root) if interp.starts_with('/') => root.join(interp.trim_start_matches('/')),
                _ => std::path::PathBuf::from(&interp),
            };
            if std::fs::read(&host).is_ok_and(|b| rax::user::image::macho::is_macho(&b)) {
                let argv = words
                    .into_iter()
                    .chain(std::iter::once(program.clone().into_bytes()))
                    .chain(argv.into_iter().skip(1))
                    .collect();
                return crate::darwin::run(cli, &interp, argv, environment(cli));
            }
        }
        run_linux(cli, program, argv, bytes)
    }

    #[cfg(all(unix, not(feature = "user-linux")))]
    fn run_linux(_cli: &Cli, program: String, _argv: Vec<Vec<u8>>, _bytes: Vec<u8>) -> i32 {
        unavailable(&program, "Linux", "user-linux")
    }

    #[cfg(all(unix, feature = "user-linux"))]
    fn run_linux(cli: &Cli, program: String, argv: Vec<Vec<u8>>, bytes: Vec<u8>) -> i32 {
        let mut config = LinuxConfig::new(program.clone(), argv, environment(cli));
        config.sysroot = cli.sysroot.clone();
        if let Some(cwd) = &cli.cwd {
            config.cwd = cwd.clone();
        }
        config.strace = cli.strace;
        config.instruction_trace = cli.trace.clone();
        config.seed = cli.seed;
        config.threading_mode = cli.threading();
        config.cpus = cli.cpus;
        if let Some(s) = cli.stack_size {
            config.stack_limit = s;
        }
        if let Some(m) = cli.memory {
            config.arena_bytes = m;
        }
        if cli.riscv_jit {
            config.cpu.riscv_jit = true;
        }
        if let Some(arm_isa) = cli.arm_cpu {
            config.cpu.arm_isa = match arm_isa {
                ArmCpu::Auto => None,
                ArmCpu::Isa(isa) => Some(isa),
            };
        }
        if let Some(r) = &cli.kernel_release {
            config.kernel_release = r.clone();
        }
        if let Some(n) = cli.slice {
            config.slice_insns = n.max(1);
        }
        // Guest processes are host processes: fork forks rax-user.
        config.processes = true;
        if !cli.no_signal_forwarding
            && let Err(e) = rax::user::linux::host::forward_host_signals()
        {
            eprintln!("rax-user: cannot forward host signals: {e:?}");
            return 125;
        }
        let mut process = match LinuxProcess::spawn(config, ImageFile::new(bytes, program.clone()))
        {
            Ok(p) => p,
            Err(e) => {
                eprintln!("rax-user: {program}: {e}");
                return 126;
            }
        };
        if let Err(error) = crate::observers::start(cli, &program, &process) {
            eprintln!("rax-user: {error}");
            return 125;
        }
        if let Some(port) = cli.gdb {
            return match rax::user::debug::UserGdbServer::serve_port(port, &mut process) {
                Ok(code) => code,
                Err(e) => {
                    eprintln!("rax-user: gdb stub error on port {port}: {e}");
                    125
                }
            };
        }
        let status = process.run();
        if !matches!(status, ExitStatus::Exited(_)) {
            eprintln!("rax-user: {program}: {status}");
        }
        if let ExitStatus::Signaled { info, core, .. } = &status
            && !cli.no_signal_forwarding
            && !core
        {
            // Die by the guest's signal so the parent sees a signal death.
            // Core-dumping signals are reported as 128 + N instead, so the
            // host records no crash of the emulator.
            crate::observers::finish();
            rax::user::linux::host::die_by_signal(info.signo);
        }
        status.shell_code()
    }
}

/// The Darwin personality's front end.
#[cfg(all(unix, feature = "user-darwin"))]
mod darwin {
    use rax::user::darwin::abi::DarwinAbi;
    use rax::user::darwin::loader::ImageFile;
    use rax::user::darwin::{DarwinConfig, DarwinProcess, ExitStatus};

    pub fn run(
        cli: &super::cli::Cli,
        program: &str,
        argv: Vec<Vec<u8>>,
        envp: Vec<Vec<u8>>,
    ) -> i32 {
        let abi = match cli.arch.as_deref() {
            None => None,
            Some("x86_64") => Some(DarwinAbi::X86_64),
            Some("arm64") | Some("arm64e") | Some("aarch64") => Some(DarwinAbi::Arm64),
            Some(other) => {
                eprintln!("rax-user: unknown --arch {other:?} (x86_64 or arm64)");
                return 125;
            }
        };
        let host = match &cli.sysroot {
            Some(root) if program.starts_with('/') => {
                let under = root.join(program.trim_start_matches('/'));
                if under.exists() {
                    under
                } else {
                    program.into()
                }
            }
            _ => std::path::PathBuf::from(program),
        };
        let vfs = rax::user::darwin::filesystem::Vfs::new(cli.sysroot.clone());
        let image = match ImageFile::read(program, &host, &vfs) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("rax-user: {program}: {e}");
                return 126;
            }
        };
        let mut config = DarwinConfig::new(program, argv, envp);
        config.root = cli.sysroot.clone();
        config.abi = abi;
        if let Some(cwd) = &cli.cwd {
            config.cwd = cwd.clone();
        }
        config.strace_messages = cli
            .strace_mach_msg
            .map(|limit| usize::try_from(limit).unwrap_or(usize::MAX));
        config.strace_pc = cli.strace_pc;
        config.strace_stack = cli.strace_stack.unwrap_or(0);
        config.strace = cli.strace
            || config.strace_messages.is_some()
            || config.strace_pc
            || config.strace_stack != 0;
        config.instruction_trace = cli.trace.clone();
        config.seed = cli.seed;
        config.threading_mode = cli.threading();
        config.cpus = cli.cpus;
        config.stack_limit = cli.stack_size;
        if let Some(m) = cli.memory {
            config.arena_bytes = m;
        }
        if let Some(n) = cli.slice {
            config.slice_insns = n.max(1);
        }
        // What the guest inherits across exec is what this process
        // inherited (before its own handlers go in).
        config.inherited = Some(rax::user::darwin::signal::host::inherited());
        if !cli.no_signal_forwarding {
            // The guest is this process: host signals are its signals, and
            // its stops stop this process.
            if let Err(e) = rax::user::darwin::signal::host::forward() {
                eprintln!("rax-user: cannot forward host signals: {e:?}");
                return 125;
            }
            config.host_job_control = true;
        }
        let traced = config.strace;
        let mut process = match DarwinProcess::spawn(config, image) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("rax-user: {program}: {e}");
                return 126;
            }
        };
        if let Err(error) = crate::observers::start(cli, program, &process) {
            eprintln!("rax-user: {error}");
            return 125;
        }
        if let Some(port) = cli.gdb {
            return match rax::user::debug::UserGdbServer::serve_port(port, &mut process) {
                Ok(code) => code,
                Err(e) => {
                    eprintln!("rax-user: gdb stub error on port {port}: {e}");
                    125
                }
            };
        }
        let status = process.run();
        // A death by a signal whose default action only terminates (a
        // `kill`, a terminal interrupt) is the guest's business; crashes
        // and emulator errors are reported.
        let quiet = matches!(
            status,
            ExitStatus::Exited(_) | ExitStatus::Signaled { core: false, .. }
        ) && !traced
            && std::env::var_os("RAX_DARWIN_WARN").is_none();
        if !quiet {
            eprintln!("rax-user: {program}: {status}");
        }
        if let ExitStatus::Signaled {
            signo, core: false, ..
        } = status
            && !cli.no_signal_forwarding
        {
            // Die by the guest's signal so the parent sees a signal death;
            // core-dumping signals are reported as 128 + N instead, so the
            // host records no crash of the emulator.
            crate::observers::finish();
            rax::user::darwin::signal::die_by_signal(signo);
        }
        status.shell_code()
    }
}

/// The recording and the traces of the guest.
#[cfg(any(unix, windows))]
mod observers {
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::OnceLock;

    use rax::user::debug::UserDebugTarget;
    use rax::user::recording;
    use rax_record::cli::Guest;

    use crate::cli::Cli;

    /// The process that has started the recording, and its file.
    static RECORDING: OnceLock<(u32, PathBuf)> = OnceLock::new();

    /// Starts the recording that the options request. `process` has loaded
    /// `program` but not run it.
    pub fn start(cli: &Cli, program: &str, process: &impl UserDebugTarget) -> Result<(), String> {
        let Some(mut settings) = cli.record.settings(Guest::Program)? else {
            return Ok(());
        };
        let threading = cli.threading();
        if cli.records_in_turns() {
            eprintln!(
                "rax-user: guest threads take turns while they are recorded; with \
                 --threading-mode parallel they run at the same time"
            );
        }
        let version = concat!("rax-user ", env!("CARGO_PKG_VERSION"));
        settings.properties = vec![
            ("recorder".into(), version.into()),
            ("program".into(), program.into()),
            ("threading".into(), format!("{threading:?}").to_lowercase()),
        ];
        let path = settings.path.clone();
        if let Some(advice) = recording::start(settings, process.arch(), threading)? {
            eprintln!("rax-user: {advice}");
        }
        let _ = RECORDING.set((std::process::id(), path));
        Ok(())
    }

    /// Completes everything that this process writes. It has to end afterwards.
    pub fn finish() {
        rax::user::trace::close();
        rax::observability::memtrace::stop();
        let is_first = |(process, _): &&(u32, PathBuf)| *process == std::process::id();
        match recording::detach() {
            None => {}
            Some(Err(error)) => eprintln!("rax-user: the recording failed: {error}"),
            Some(Ok(totals)) => {
                if let Some((_, path)) = RECORDING.get().filter(is_first) {
                    let path = path.display();
                    eprintln!(
                        "rax-user: {path}: {totals}\nrax-user: {path}: {}",
                        totals.usage
                    );
                }
            }
        }
        let _ = std::io::stdout().flush();
        let _ = std::io::stderr().flush();
    }
}

#[cfg(any(unix, windows))]
fn main() {
    let code = cli::main();
    observers::finish();
    std::process::exit(code);
}

#[cfg(not(any(unix, windows)))]
fn main() {
    eprintln!("rax-user: the Linux personality requires a Unix host (Linux or macOS)");
    std::process::exit(125);
}
