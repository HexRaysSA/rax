//! LLVM fixtures shared by the Hexagon packet suites. Assemble each source
//! separately so an extra packet cannot shift subsequent labels.

use std::collections::HashMap;
use std::io::Write;
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};

pub(crate) fn available() -> bool {
    let found = std::env::var_os("PATH")
        .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join("llvm-mc").is_file()));
    assert!(
        found || std::env::var_os("RAX_HEXAGON_REQUIRE_ORACLE").is_none(),
        "required llvm-mc missing"
    );
    found
}

pub(crate) fn assemble(
    sources: &[String],
    options: &'static [&'static str],
) -> Option<Vec<Vec<u32>>> {
    if !available() {
        return None;
    }
    assert!(!sources.is_empty(), "empty Hexagon assembly batch");
    type Key = (&'static [&'static str], String);
    static CACHE: OnceLock<Mutex<HashMap<Key, Vec<u32>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cases = Vec::with_capacity(sources.len());
    for src in sources {
        let key = (options, src.clone());
        if let Some(words) = cache.lock().unwrap().get(&key) {
            cases.push(words.clone());
            continue;
        }
        let mut child = Command::new("llvm-mc")
            .args(["-triple=hexagon", "-show-encoding"])
            .args(options)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start llvm-mc");
        child
            .stdin
            .take()
            .unwrap()
            .write_all(src.as_bytes())
            .expect("write packet");
        let out = child.wait_with_output().expect("wait for llvm-mc");
        assert!(
            out.status.success(),
            "llvm-mc {options:?} rejected {src}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = std::str::from_utf8(&out.stdout).expect("llvm-mc output");
        let mut words = Vec::new();
        for line in text.lines() {
            let Some((_, rest)) = line.split_once("encoding: [") else {
                continue;
            };
            let (encoding, _) = rest.split_once(']').expect("unterminated LLVM encoding");
            let bytes: Vec<_> = encoding
                .split(',')
                .map(|raw| {
                    let t = raw.trim();
                    u8::from_str_radix(t.strip_prefix("0x").unwrap_or(t), 16)
                        .unwrap_or_else(|_| panic!("bad byte {t:?} in {src}"))
                })
                .collect();
            assert!(bytes.len().is_multiple_of(4), "partial word in {line}");
            words.extend(
                bytes
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap())),
            );
        }
        // Some HVX cases intentionally contain a separate predicate setup packet.
        // Each opening brace must have exactly one corresponding packet end.
        let ends = words
            .iter()
            .filter(|&&w| matches!(w >> 14 & 3, 0 | 3))
            .count();
        assert!(
            (1..=4).contains(&words.len())
                && matches!(words.last().unwrap() >> 14 & 3, 0 | 3)
                && ends == src.matches('{').count(),
            "invalid packet stream for {src}: {words:08x?}"
        );
        cache.lock().unwrap().insert(key, words.clone());
        cases.push(words);
    }
    Some(cases)
}
