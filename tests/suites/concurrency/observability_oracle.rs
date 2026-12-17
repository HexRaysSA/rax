//! Concurrent observability (memtrace per-actor CFG edge isolation, user::trace
//! thread-local chunking, profiling/trace when enabled) and parallel batch oracle.

use std::sync::{Arc, Barrier};

use rax::isa::riscv::Xlen;
use rax::observability::memtrace::{self, analysis};
use rax::oracle::batch::{BatchDecodeInput, decode_batch_json};
use rax::oracle::{ArmState, OracleIsa, OracleOptions, RiscVIsaProfile};
use rax::vm::vcpu::{MemAccess, MemRecord};

#[test]
fn parallel_batch_oracle_exact_order_and_multi_isa_equivalence() {
    let mut x86_opts = OracleOptions::default();
    x86_opts.isa = OracleIsa::X86_64;

    let mut a64_opts = OracleOptions::default();
    a64_opts.isa = OracleIsa::Arm;
    a64_opts.arm_state = ArmState::Aarch64;

    let mut rv_opts = OracleOptions::default();
    rv_opts.isa = OracleIsa::RiscV;
    rv_opts.riscv_xlen = Xlen::Rv64;
    rv_opts.riscv_isa = RiscVIsaProfile::Rv64Gc;

    let mut hx_opts = OracleOptions::default();
    hx_opts.isa = OracleIsa::Hexagon;

    let templates: &[(&[u8], OracleOptions)] = &[
        (&[0x48, 0x01, 0xd8], x86_opts.clone()),  // x86 add rax, rbx
        (&[0xc3], x86_opts),                      // x86 ret
        (&[0x00, 0x00, 0x01, 0x8b], a64_opts),    // arm64 add x0, x0, x1
        (&[0x93, 0x00, 0x10, 0x00], rv_opts),     // rv64 addi ra, zero, 1
        (&0x5400_c000u32.to_le_bytes(), hx_opts), // hexagon J2_trap0
    ];

    let inputs: Vec<BatchDecodeInput> = (0..120)
        .map(|i| {
            let (bytes, mut opts) = templates[i % templates.len()].clone();
            opts.pc = 0x1000 + (i as u64) * 4;
            BatchDecodeInput {
                bytes: bytes.to_vec(),
                options: opts,
            }
        })
        .collect();

    let seq = decode_batch_json(&inputs, 1);
    let par4 = decode_batch_json(&inputs, 4);
    let par_auto = decode_batch_json(&inputs, 0);

    assert_eq!(seq.len(), inputs.len());
    assert_eq!(par4.len(), inputs.len());
    assert_eq!(par_auto.len(), inputs.len());

    for i in 0..inputs.len() {
        let a = seq[i].as_ref().expect("seq decode ok");
        let b = par4[i].as_ref().expect("par4 decode ok");
        let c = par_auto[i].as_ref().expect("par_auto decode ok");
        assert_eq!(a, b, "mismatch at index {i} (seq vs par4)");
        assert_eq!(a, c, "mismatch at index {i} (seq vs auto)");
    }
}

#[test]
fn memtrace_concurrent_actors_isolate_per_actor_cfg_edges() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "rax_concurrency_memtrace_{}.bin",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);

    memtrace::start(&path).expect("start memtrace");
    memtrace::record_map(0x10000, 0x20000, 5, "[actor1_code]");
    memtrace::record_map(0x30000, 0x40000, 5, "[actor2_code]");

    // Actor 1 executes strictly inside 0x10000..0x12000;
    // Actor 2 executes strictly inside 0x30000..0x32000.
    // Interleaved writes MUST NOT synthesize false cross-actor edges between
    // 0x10000 and 0x30000!
    let bar = Arc::new(Barrier::new(2));
    std::thread::scope(|s| {
        for (actor_id, base) in [(1u32, 0x10000u64), (2u32, 0x30000u64)] {
            let b = bar.clone();
            s.spawn(move || {
                memtrace::set_current_actor_id(actor_id);
                b.wait();
                for step in 0..200u64 {
                    let rec = [MemRecord {
                        rip: base + (step % 2) * 0x1000,
                        addr: base + (step % 2) * 0x1000,
                        size: 4,
                        value: 0,
                        access: MemAccess::Exec,
                    }];
                    memtrace::record(&rec);
                }
                memtrace::set_current_actor_id(0);
            });
        }
    });

    memtrace::stop();
    let report = analysis::analyze_path(&path).expect("analyze memtrace");
    let _ = std::fs::remove_file(&path);

    assert_eq!(report.totals.execs, 400);
    // Actor 1 alternates between pages 0x10000 and 0x11000 (2 edges, 199 transitions);
    // Actor 2 alternates between pages 0x30000 and 0x31000 (2 edges, 199 transitions).
    // With per-actor CFG edge isolation there must be EXACTLY 398 transitions over 4 edges
    // and ZERO cross-actor edges between 0x1xxxx and 0x3xxxx.
    let rendered = report.render(&analysis::Options::default());
    assert!(
        rendered.contains("DISPATCH EDGES (398 page-to-page transitions over 4 edges"),
        "expected isolated per-actor edges (398 transitions over 4 edges), got:\n{rendered}"
    );
    for line in rendered.lines() {
        if line.contains("0x000000000001") && line.contains("0x000000000003") {
            panic!("cross-actor false CFG edge detected in report: {line}");
        }
    }
}

#[test]
fn user_trace_concurrent_threads_preserve_complete_lines() {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("rax_user_trace_mt_{}.log", std::process::id()));
    let _ = std::fs::remove_file(&path);

    rax::user::trace::init(&path).expect("init user trace");
    let bar = Arc::new(Barrier::new(4));
    std::thread::scope(|s| {
        for tid in 1..=4i32 {
            let b = bar.clone();
            s.spawn(move || {
                rax::user::trace::set_current_tid(Some(tid));
                b.wait();
                for i in 0..200u64 {
                    rax::user::trace::write_insn(
                        "x86_64",
                        0x1000 + (tid as u64) * 0x1000 + i * 4,
                        &[0x90],
                    );
                }
                rax::user::trace::flush_current_thread();
                rax::user::trace::set_current_tid(None);
            });
        }
    });
    rax::user::trace::close();

    let text = std::fs::read_to_string(&path).expect("read user trace");
    let _ = std::fs::remove_file(&path);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines.len(),
        800,
        "expected 800 trace lines without truncation"
    );
    for line in &lines {
        assert!(
            line.contains("x86_64") && line.contains("90"),
            "corrupted interleaved trace line: {line:?}"
        );
    }
}
