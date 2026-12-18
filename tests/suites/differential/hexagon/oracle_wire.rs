//! Transport shared by the guest programs in tools/differential/isa/hexagon.
//! A successful process exit alone does not establish that a case executed.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const MAGIC: u32 = 0x3158_4548;
const HEADER: usize = 8;
const STATE: usize = 176;

pub(super) fn which(prog: &str) -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join(prog))
        .find(|path| path.is_file())
}

/// All tests in a binary use the same guest. Serialize rebuilds across test
/// threads and across the separate floating-point and scalar test processes.
pub(super) fn fixture(suffix: &str) -> Option<PathBuf> {
    for tool in ["qemu-hexagon", "llvm-mc", "ld.lld"] {
        which(tool)?;
    }
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/differential/isa/hexagon");
    let bin = dir.join(format!("oracle{suffix}"));
    let build = dir.join(format!("build{suffix}.sh"));
    let generator = dir.join(format!("gen_oracle{suffix}.py"));
    let lock = std::fs::File::open(&build).expect("open oracle build script");
    lock.lock().expect("lock oracle build script");
    let stale = match bin.metadata().and_then(|m| m.modified()) {
        Err(_) => true,
        Ok(time) => [generator, build.clone(), dir.join("oracle.ld")]
            .iter()
            .any(|source| {
                source
                    .metadata()
                    .and_then(|m| m.modified())
                    .expect("stat oracle source")
                    > time
            }),
    };
    if stale {
        let status = Command::new("bash")
            .arg(&build)
            .status()
            .expect("run oracle build");
        assert!(status.success(), "{} exited with {status}", build.display());
    }
    assert!(bin.is_file(), "missing guest {}", bin.display());
    Some(bin)
}

pub(super) fn fixture_symbol(suffix: &str, symbol: &str) -> Option<(PathBuf, u32)> {
    let nm = which("llvm-nm").or_else(|| which("nm"))?;
    let bin = fixture(suffix)?;
    let out = Command::new(nm)
        .arg(&bin)
        .output()
        .expect("inspect guest symbols");
    assert!(out.status.success(), "nm failed for {}", bin.display());
    let addr = String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|line| {
            let mut fields = line.split_whitespace();
            let addr = fields.next()?;
            fields.next()?;
            (fields.next() == Some(symbol)).then(|| u32::from_str_radix(addr, 16).unwrap())
        })
        .unwrap_or_else(|| panic!("missing symbol {symbol} in {}", bin.display()));
    Some((bin, addr))
}

pub(super) fn unavailable(what: &str) {
    assert!(
        std::env::var_os("RAX_HEXAGON_REQUIRE_ORACLE").is_none(),
        "{what} (RAX_HEXAGON_REQUIRE_ORACLE is set)"
    );
    eprintln!("{what} -> skipping");
}

pub(super) fn word_count(words: &[u32], max: usize) -> u32 {
    assert!(
        (1..=max).contains(&words.len()),
        "expected 1..={max} words, got {words:08x?}"
    );
    words.len().try_into().unwrap()
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn check_frame(bytes: &[u8], count: usize, stride: usize) -> Result<(), String> {
    if count == 0 || count > u32::MAX as usize {
        return Err(format!("invalid batch size {count}"));
    }
    let len = count
        .checked_mul(stride)
        .and_then(|n| n.checked_add(HEADER))
        .ok_or("frame too long")?;
    if bytes.len() != len {
        return Err(format!("expected {len} bytes, got {}", bytes.len()));
    }
    if word(bytes, 0) != MAGIC || word(bytes, 4) as usize != count {
        return Err(format!(
            "invalid header {:02x?}, expected {count} cases",
            &bytes[..HEADER]
        ));
    }
    Ok(())
}

pub(super) fn check_reply(bytes: &[u8], count: usize, stride: usize) -> Result<(), String> {
    check_frame(bytes, count, stride)?;
    if stride < STATE + 8 {
        return Err(format!("invalid result stride {stride}"));
    }
    for (i, case) in bytes[HEADER..].chunks_exact(stride).enumerate() {
        let trapped = word(case, STATE);
        let valid = word(case, STATE + 4);
        if (trapped, valid) != (0, 1) {
            return Err(format!("case {i} trapped={trapped} valid={valid}"));
        }
    }
    Ok(())
}

/// QEMU 8.2 lacks V66 and raises FP invalid on unsigned conversion of -0.
/// The September Qualcomm build misses nearest-even subnormal ties in
/// float_round_nearest_even_max. The pinned upstream revision covers all three.
/// Control-register fixtures rely on the separate Linux user-mode model.
pub(super) fn upstream_emulator() -> std::path::PathBuf {
    std::env::var_os("RAX_HEXAGON_UPSTREAM_QEMU")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| "qemu-hexagon".into())
}

pub(super) fn run(
    oracle: &Path,
    cpu: &str,
    payload: Vec<u8>,
    count: usize,
    input_stride: usize,
    output_stride: usize,
) -> Vec<u8> {
    let emulator = if cpu == "v66" {
        upstream_emulator()
    } else {
        "qemu-hexagon".into()
    };
    run_on(
        &emulator,
        oracle,
        cpu,
        payload,
        count,
        input_stride,
        output_stride,
    )
}

pub(super) fn run_on(
    emulator: &Path,
    oracle: &Path,
    cpu: &str,
    payload: Vec<u8>,
    count: usize,
    input_stride: usize,
    output_stride: usize,
) -> Vec<u8> {
    check_frame(&payload, count, input_stride).expect("malformed oracle request");
    let mut child = Command::new(emulator)
        .args(["-cpu", cpu])
        // The guest overwrites testslot on every iteration. Keep the translation
        // block at the packet boundary across writes (QEMU 11 linux-user).
        .env("QEMU_ONE_INSN_PER_TB", "1")
        .arg(oracle)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start qemu-hexagon");
    let mut stdin = child.stdin.take().unwrap();
    // Simultaneously drain stdout/stderr and feed batches larger than a pipe.
    let writer = std::thread::spawn(move || stdin.write_all(&payload));
    let out = child.wait_with_output().expect("wait for qemu-hexagon");
    let written = writer.join().expect("oracle writer panicked");
    assert!(
        out.status.success(),
        "{} -cpu {cpu} ({count} cases) exited with {} after {} output bytes: {}",
        oracle.display(),
        out.status,
        out.stdout.len(),
        String::from_utf8_lossy(&out.stderr)
    );
    written.expect("send full oracle request");
    check_reply(&out.stdout, count, output_stride)
        .unwrap_or_else(|e| panic!("{} -cpu {cpu}: {e}", oracle.display()));
    eprintln!("{} -cpu {cpu}: {count} valid replies", oracle.display());
    out.stdout
}
