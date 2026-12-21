//! Strict and bounded process-open configuration, before any worker is started.
use super::*;
#[cfg(feature = "user-darwin")]
use rax_engine::user::darwin::{DarwinConfig, abi::DarwinAbi};
#[cfg(feature = "user-linux")]
use rax_engine::user::linux::LinuxConfig;
#[cfg(feature = "user-windows")]
use rax_engine::user::windows::WindowsConfig;
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) const MAX_IMAGE: usize = 64 << 20;
pub(super) const MAX_IMAGES: usize = 64;
pub(super) const MAX_TOTAL_IMAGES: usize = 256 << 20;
pub(super) const MAX_OPTIONS: usize = 64 << 10;
pub(super) const MAX_TRANSFER: usize = 16 << 20;
pub(super) const MAX_INFO: usize = 4 << 20;

fn number(v: &Value, key: &str, default: u64, min: u64, max: u64) -> Result<u64> {
    let value = match v.get(key) {
        None => default,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| bad(format!("{key} must be an unsigned integer")))?,
    };
    if !(min..=max).contains(&value) {
        return Err(bad(format!("{key} must be in [{min}, {max}]")));
    }
    Ok(value)
}

fn text(v: &Value, key: &str, default: &str) -> Result<String> {
    let value = match v.get(key) {
        None => default,
        Some(v) => v
            .as_str()
            .ok_or_else(|| bad(format!("{key} must be a string")))?,
    };
    if value.len() > 4096 || value.contains('\0') {
        return Err(bad(format!("invalid {key} string")));
    }
    Ok(value.to_owned())
}

pub(super) struct Config {
    pub(super) backend: Backend,
    pub(super) native_runtime: bool,
}

pub(super) enum Backend {
    #[cfg(feature = "user-windows")]
    Windows(WindowsConfig),
    #[cfg(feature = "user-linux")]
    Linux(LinuxConfig),
    #[cfg(feature = "user-darwin")]
    Darwin(DarwinConfig),
}

impl Config {
    pub(super) fn console(&self) -> rax_engine::user::console::Console {
        match self.backend {
            #[cfg(feature = "user-windows")]
            Backend::Windows(ref config) => config.console.clone(),
            #[cfg(feature = "user-linux")]
            Backend::Linux(ref config) => config.console.clone(),
            #[cfg(feature = "user-darwin")]
            Backend::Darwin(ref config) => config.console.clone(),
        }
    }

    pub(super) fn supply(&mut self, files: BTreeMap<String, Arc<[u8]>>) -> Result<()> {
        let native = self.native_runtime;
        let runtime_error = |error: std::io::Error| {
            Failure(
                if error.kind() == std::io::ErrorKind::Unsupported {
                    RaxStatus::Unsupported
                } else {
                    RaxStatus::Io
                },
                error.to_string(),
            )
        };
        match self.backend {
            #[cfg(feature = "user-windows")]
            Backend::Windows(ref mut c) => c.supplied_dlls = files,
            #[cfg(feature = "user-darwin")]
            Backend::Darwin(ref mut c) => {
                let files = rax_engine::user::supplied_fs::Files::new(files)
                    .map_err(|e| bad(e.to_string()))?;
                if native {
                    c.select_native_runtime(&files).map_err(runtime_error)?;
                } else {
                    c.supplied_files = Some(files);
                }
            }
            #[cfg(feature = "user-linux")]
            Backend::Linux(ref mut c) => {
                let files = rax_engine::user::supplied_fs::Files::new(files)
                    .map_err(|e| bad(e.to_string()))?;
                if native {
                    c.select_native_runtime(&files).map_err(runtime_error)?;
                } else {
                    c.supplied_files = Some(files);
                }
            }
        }
        Ok(())
    }
}

pub(super) fn config(bytes: &[u8]) -> Result<Config> {
    let value: Value = if bytes.is_empty() {
        serde_json::json!({})
    } else {
        serde_json::from_slice(bytes).map_err(|e| bad(format!("invalid process options: {e}")))?
    };
    let object = value
        .as_object()
        .ok_or_else(|| bad("process options must be an object"))?;
    const FIELDS: &[&str] = &[
        "personality",
        "architecture",
        "arm_cpu",
        "guest_path",
        "arguments",
        "command_line",
        "environment",
        "current_directory",
        "memory_bytes",
        "slice_instructions",
        "console_capacity",
        "seed",
        "native_runtime",
        "threading_mode",
        "cpus",
    ];
    for key in object.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(bad(format!("unknown process option {key}")));
        }
    }
    let personality = text(&value, "personality", "windows")?;
    let native_runtime = value.get("native_runtime").map_or(Ok(false), |v| {
        v.as_bool()
            .ok_or_else(|| bad("native_runtime must be a boolean"))
    })?;
    if !matches!(personality.as_str(), "windows" | "linux" | "darwin") {
        return Err(Failure(
            RaxStatus::Unsupported,
            "process personality must be windows, linux, or darwin".into(),
        ));
    }
    let darwin_arch = if object.contains_key("architecture") {
        if personality != "darwin" {
            return Err(bad(
                "architecture selection is only available for Darwin Mach-O images",
            ));
        }
        Some(match text(&value, "architecture", "")?.as_str() {
            "x86_64" => rax_engine::config::ArchKind::X86_64,
            "aarch64" => rax_engine::config::ArchKind::Aarch64,
            _ => return Err(bad("Darwin architecture must be x86_64 or aarch64")),
        })
    } else {
        None
    };
    let linux_arm_isa = if object.contains_key("arm_cpu") {
        if personality != "linux" {
            return Err(bad(
                "arm_cpu selection is only available for Linux ELF images",
            ));
        }
        let raw = text(&value, "arm_cpu", "")?;
        if raw.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(
                rax_engine::config::Aarch32Isa::parse_name(&raw)
                    .ok_or_else(|| bad(format!("unknown Linux 32-bit ARM CPU/ISA {raw:?}")))?,
            )
        }
    } else {
        None
    };
    let command_line = value
        .get("command_line")
        .map(|raw| {
            if personality != "windows" {
                return Err(bad("command_line is only available for Windows PE images"));
            }
            if object.contains_key("arguments") {
                return Err(bad("command_line and arguments are mutually exclusive"));
            }
            let raw = raw
                .as_str()
                .ok_or_else(|| bad("command_line must be a string"))?;
            // CreateProcessW counts the terminating NUL toward its 32767-unit limit.
            if raw.contains('\0') || raw.encode_utf16().count() > 32_766 {
                return Err(bad("invalid command_line string"));
            }
            Ok(raw.to_owned())
        })
        .transpose()?;
    let mut arguments = Vec::new();
    if let Some(array) = value.get("arguments") {
        let array = array
            .as_array()
            .ok_or_else(|| bad("arguments must be an array"))?;
        if array.len() > 256 {
            return Err(bad("at most 256 arguments are accepted"));
        }
        for argument in array {
            let argument = argument
                .as_str()
                .ok_or_else(|| bad("each argument must be a string"))?;
            if argument.len() > 4096 || argument.contains('\0') {
                return Err(bad("invalid argument string"));
            }
            arguments.push(argument.to_owned());
        }
    }
    let capacity = number(&value, "console_capacity", 1 << 20, 0, MAX_TRANSFER as u64)? as usize;
    let guest_path = text(
        &value,
        "guest_path",
        if personality != "windows" {
            "/program"
        } else {
            "C:\\program.exe"
        },
    )?;
    let cwd = text(
        &value,
        "current_directory",
        if personality != "windows" {
            "/"
        } else {
            "C:\\"
        },
    )?;
    let memory = number(&value, "memory_bytes", 128 << 20, 8 << 20, 1 << 30)?;
    if memory % 4096 != 0 {
        return Err(bad("memory_bytes must be a multiple of 4096 bytes"));
    }
    let slice = number(&value, "slice_instructions", 4096, 1, 65_536)?;
    let seed = Some(number(&value, "seed", 0, 0, u64::MAX)?);
    let threading_mode = if object.contains_key("threading_mode") {
        Some(match text(&value, "threading_mode", "")?.as_str() {
            "auto" => rax_engine::user::sched::UserThreadingMode::Auto,
            "parallel" => rax_engine::user::sched::UserThreadingMode::Parallel,
            "deterministic" => rax_engine::user::sched::UserThreadingMode::Deterministic,
            _ => {
                return Err(bad(
                    "threading_mode must be auto, parallel, or deterministic",
                ));
            }
        })
    } else {
        None
    };
    let cpus = if object.contains_key("cpus") {
        Some(number(&value, "cpus", 1, 1, 64)? as u32)
    } else {
        None
    };
    let mut pairs = Vec::new();
    if let Some(environment) = value.get("environment") {
        let environment = environment
            .as_object()
            .ok_or_else(|| bad("environment must be an object of string values"))?;
        if environment.len() > 256 {
            return Err(bad("at most 256 environment variables are accepted"));
        }
        for (key, value) in environment {
            let value = value
                .as_str()
                .ok_or_else(|| bad("environment values must be strings"))?;
            if key.is_empty()
                || key.contains(['\0', '='])
                || value.contains('\0')
                || key.len() > 4096
                || value.len() > 4096
            {
                return Err(bad("invalid environment entry"));
            }
            pairs.push((key.clone(), value.to_owned()));
        }
    }

    // Validate the request before reporting an unavailable personality.
    #[cfg(feature = "user-windows")]
    if personality == "windows" {
        let mut cfg = WindowsConfig::embedded(guest_path, arguments, Vec::new(), capacity)
            .map_err(|e| bad(e.to_string()))?;
        cfg.command_line = command_line;
        cfg.cwd = Some(cwd);
        cfg.arena_bytes = memory;
        cfg.slice_insns = slice;
        cfg.seed = seed;
        cfg.native_libraries = native_runtime;
        if let Some(mode) = threading_mode {
            cfg.threading_mode = mode;
        }
        cfg.cpus = cpus;
        if value.get("environment").is_some() {
            cfg.env = Some(pairs);
        }
        return Ok(Config {
            backend: Backend::Windows(cfg),
            native_runtime,
        });
    }

    #[cfg(any(feature = "user-linux", feature = "user-darwin"))]
    if personality != "windows" {
        let mut argv = vec![guest_path.as_bytes().to_vec()];
        argv.extend(arguments.into_iter().map(String::into_bytes));
        let envp: Vec<_> = pairs
            .into_iter()
            .map(|(k, v)| format!("{k}={v}").into_bytes())
            .collect();
        #[cfg(feature = "user-darwin")]
        if personality == "darwin" {
            let console = rax_engine::user::console::CapturedConsole::new(Vec::new(), capacity)
                .map_err(|e| bad(e.to_string()))?;
            let files = rax_engine::user::supplied_fs::Files::new(BTreeMap::new())
                .map_err(|e| bad(e.to_string()))?;
            let mut cfg = DarwinConfig::embedded(guest_path, argv, envp, files, console);
            cfg.abi = darwin_arch
                .map(|arch| {
                    if arch == rax_engine::config::ArchKind::Aarch64 {
                        DarwinAbi::Arm64
                    } else {
                        DarwinAbi::X86_64
                    }
                })
                .or_else(|| {
                    native_runtime.then_some(if cfg!(target_arch = "aarch64") {
                        DarwinAbi::Arm64
                    } else {
                        DarwinAbi::X86_64
                    })
                });
            cfg.cwd = cwd;
            cfg.arena_bytes = memory;
            cfg.slice_insns = slice;
            cfg.seed = seed;
            if let Some(mode) = threading_mode {
                cfg.threading_mode = mode;
            }
            cfg.cpus = cpus;
            return Ok(Config {
                backend: Backend::Darwin(cfg),
                native_runtime,
            });
        }

        #[cfg(feature = "user-linux")]
        if personality == "linux" {
            let mut cfg = LinuxConfig::embedded(guest_path, argv, envp, Vec::new(), capacity)
                .map_err(|e| bad(e.to_string()))?;
            cfg.cwd = cwd;
            cfg.arena_bytes = memory;
            cfg.slice_insns = slice;
            cfg.seed = seed;
            cfg.cpu.arm_isa = linux_arm_isa;
            if let Some(mode) = threading_mode {
                cfg.threading_mode = mode;
            }
            cfg.cpus = cpus;
            rax_engine::user::linux::embedding::validate(&cfg).map_err(|e| bad(e.to_string()))?;
            return Ok(Config {
                backend: Backend::Linux(cfg),
                native_runtime,
            });
        }
    }

    Err(Failure(
        RaxStatus::Unsupported,
        format!("{personality} process support is disabled in this build"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "user-windows")]
    #[test]
    fn windows_command_line_is_verbatim_and_bounded() {
        let read = |value| {
            let json = serde_json::to_vec(&serde_json::json!({"command_line": value})).unwrap();
            let Backend::Windows(cfg) = config(&json).unwrap().backend else {
                panic!("expected Windows process");
            };
            assert!(cfg.args.is_empty());
            cfg.command_line.unwrap()
        };
        let literal = r#""C:\program files\cmd.exe" /d /c echo "α"  "#;
        assert_eq!(read(literal), literal);
        assert_eq!(read(""), "");
        let boundary = format!("{}🦀", "a".repeat(32_764));
        assert_eq!(read(&boundary), boundary);
    }

    #[test]
    fn invalid_or_ambiguous_windows_command_line_is_rejected() {
        for value in [
            serde_json::json!({"command_line": false}),
            serde_json::json!({"command_line": "a\0b"}),
            serde_json::json!({"command_line": "cmd.exe", "arguments": []}),
            serde_json::json!({"command_line": "cmd.exe", "personality": "linux"}),
            serde_json::json!({"command_line": "cmd.exe", "personality": "darwin"}),
            serde_json::json!({"command_line": format!("{}🦀", "a".repeat(32_765))}),
        ] {
            let error = config(&serde_json::to_vec(&value).unwrap()).err().unwrap();
            assert_eq!(error.0, RaxStatus::Arg);
        }
    }

    #[cfg(feature = "all-personalities")]
    #[test]
    fn threading_mode_and_cpus_are_parsed_and_validated_for_all_personalities() {
        use rax_engine::user::sched::UserThreadingMode;

        for personality in ["linux", "darwin", "windows"] {
            let json = serde_json::to_vec(&serde_json::json!({
                "personality": personality,
                "threading_mode": "parallel",
                "cpus": 4,
            }))
            .unwrap();
            let parsed = config(&json).unwrap();
            match parsed.backend {
                Backend::Linux(c) => {
                    assert_eq!(c.threading_mode, UserThreadingMode::Parallel);
                    assert_eq!(c.cpus, Some(4));
                }
                Backend::Darwin(c) => {
                    assert_eq!(c.threading_mode, UserThreadingMode::Parallel);
                    assert_eq!(c.cpus, Some(4));
                }
                Backend::Windows(c) => {
                    assert_eq!(c.threading_mode, UserThreadingMode::Parallel);
                    assert_eq!(c.cpus, Some(4));
                }
            }
        }

        for bad_val in [
            serde_json::json!({"threading_mode": "turbo"}),
            serde_json::json!({"cpus": 0}),
            serde_json::json!({"cpus": 65}),
        ] {
            let err = config(&serde_json::to_vec(&bad_val).unwrap())
                .err()
                .unwrap();
            assert_eq!(err.0, RaxStatus::Arg);
        }
    }
}
