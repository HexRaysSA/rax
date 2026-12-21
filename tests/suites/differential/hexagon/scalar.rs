//! Hexagon differential test harness: rax interpreter vs. QEMU linux-user.
//!
//! The rax software interpreter (`crates/isa/hexagon/src/cpu/`) is checked
//! against a hardware-semantics reference produced by executing each instruction
//! packet under `qemu-hexagon` (user mode). The reference harness is
//! `tools/differential/isa/hexagon/oracle.s`, assembled+linked on demand into a static
//! Hexagon ELF.
//!
//! For each `(packet, initial architectural state)` pair we:
//!   1. run it on the oracle (R0..R31, P3:0, USR, M0/M1, GP, CS, SA/LC captured),
//!   2. run it on the rax `HexagonVcpu` from the *identical* initial state,
//! then compare the architectural state. Disagreements require investigation.
//!
//! Test packets are produced by assembling real Hexagon assembly with `llvm-mc`,
//! so the same words reach both execution engines. The corpus targets V68.
//! Audio extension fixtures use the same V68 CPU with +audio enabled.
//! Set RAX_HEXAGON_REQUIRE_ORACLE to make missing tools a test failure.

#![cfg(target_os = "linux")]

mod control_pairs;
mod oracle_wire;
mod oracle_wire_tests;
mod predicated_alu;

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::HexagonVcpu;
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};

// ---------------------------------------------------------------------------
// Wire format -- must match tools/differential/isa/hexagon/gen_oracle.py byte for byte.
// HexState is 44 little-endian u32 (176 bytes).
// ---------------------------------------------------------------------------

const NREG: usize = 32;
// Field indices into the u32 state array.
const I_PRED: usize = 32;
const I_USR: usize = 33;
const I_M0: usize = 34;
const I_M1: usize = 35;
const I_GP: usize = 36;
const I_CS0: usize = 37;
const I_CS1: usize = 38;
const I_SA0: usize = 39;
const I_LC0: usize = 40;
const I_SA1: usize = 41;
const I_LC1: usize = 42;
const I_PC: usize = 43;
const ST_WORDS: usize = 44;

const WIRE_MAGIC: u32 = 0x3158_4548; // 'H','E','X','1'

#[derive(Clone, Copy)]
struct HexState {
    w: [u32; ST_WORDS],
}

impl HexState {
    fn zeroed() -> Self {
        HexState { w: [0; ST_WORDS] }
    }
}

// ---------------------------------------------------------------------------
// Oracle: build on demand, run a whole batch through one qemu invocation.
// ---------------------------------------------------------------------------

fn oracle_path() -> Option<PathBuf> {
    static ORACLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    ORACLE.get_or_init(|| oracle_wire::fixture("")).clone()
}

fn run_oracle(oracle: &PathBuf, cases: &[(Vec<u32>, HexState)]) -> Vec<HexState> {
    run_oracle_on(std::path::Path::new("qemu-hexagon"), oracle, cases)
}

fn run_oracle_on(
    emulator: &std::path::Path,
    oracle: &std::path::Path,
    cases: &[(Vec<u32>, HexState)],
) -> Vec<HexState> {
    let mut payload = Vec::with_capacity(8 + cases.len() * 196);
    payload.extend_from_slice(&WIRE_MAGIC.to_le_bytes());
    payload.extend_from_slice(&(cases.len() as u32).to_le_bytes());
    for (words, st) in cases {
        let nwords = oracle_wire::word_count(words, 4);
        payload.extend_from_slice(&nwords.to_le_bytes());
        for i in 0..4 {
            let w = words.get(i).copied().unwrap_or(0);
            payload.extend_from_slice(&w.to_le_bytes());
        }
        for v in &st.w {
            payload.extend_from_slice(&v.to_le_bytes());
        }
    }

    let count = cases.len();
    let out = oracle_wire::run_on(emulator, oracle, "v68", payload, count, 196, 184);
    let mut res = Vec::with_capacity(count);
    let mut off = 8;
    for _ in 0..count {
        let mut st = HexState::zeroed();
        for k in 0..ST_WORDS {
            st.w[k] = u32::from_le_bytes([
                out[off + 4 * k],
                out[off + 4 * k + 1],
                out[off + 4 * k + 2],
                out[off + 4 * k + 3],
            ]);
        }
        // skip trapped(4) + valid(4)
        off += 176 + 8;
        res.push(st);
    }
    res
}

// ---------------------------------------------------------------------------
// Assembler: assemble Hexagon packets with llvm-mc, split into per-packet words.
// ---------------------------------------------------------------------------

#[path = "../../../support/hexagon_asm.rs"]
mod hexagon_asm;

fn assemble_packets(packets: &[String]) -> Option<Vec<Vec<u32>>> {
    hexagon_asm::assemble(packets, &["-mcpu=hexagonv68", "-mattr=+audio"])
}

fn trap0_word() -> u32 {
    static W: OnceLock<u32> = OnceLock::new();
    *W.get_or_init(|| {
        assemble_packets(&["{ trap0(#0) }".to_string()]).expect("assemble trap0")[0][0]
    })
}

// ---------------------------------------------------------------------------
// rax: run one packet from an identical initial state.
// ---------------------------------------------------------------------------

const CODE_ADDR: u32 = 0x1000;

fn rax_regs_from_state(st: &HexState) -> HexagonRegisters {
    let mut regs = HexagonRegisters::default();
    for i in 0..NREG {
        regs.r[i] = st.w[i];
    }
    for i in 0..4 {
        regs.p[i] = ((st.w[I_PRED] >> (8 * i)) & 0xff) as u8;
    }
    regs.c[8] = st.w[I_USR];
    regs.c[6] = st.w[I_M0];
    regs.c[7] = st.w[I_M1];
    regs.c[11] = st.w[I_GP];
    regs.c[12] = st.w[I_CS0];
    regs.c[13] = st.w[I_CS1];
    regs.c[0] = st.w[I_SA0];
    regs.c[1] = st.w[I_LC0];
    regs.c[2] = st.w[I_SA1];
    regs.c[3] = st.w[I_LC1];
    regs.set_pc(CODE_ADDR);
    regs
}

/// Pack rax's 8-bit predicate registers into the hardware C4 (P3:0) layout.
fn rax_pred_byte(regs: &HexagonRegisters) -> u32 {
    let mut v = 0u32;
    for i in 0..4 {
        v |= (regs.p[i] as u32) << (8 * i);
    }
    v
}

/// Returns `Some(out_state)` if rax executed the packet, `None` if it rejected
/// the encoding or errored.
fn run_rax(words: &[u32], st: &HexState) -> Option<HexState> {
    run_rax_at(words, st, CODE_ADDR)
}

fn run_rax_at(words: &[u32], st: &HexState, pc: u32) -> Option<HexState> {
    let regions = vec![(GuestAddress(u64::from(pc & !0xfff)), 0x2000usize)];
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&regions).ok()?);

    // [test packet words][trap0]
    let mut off = pc;
    for &w in words {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(off as u64))
            .ok()?;
        off += 4;
    }
    mem.write_slice(&trap0_word().to_le_bytes(), GuestAddress(off as u64))
        .ok()?;

    let mut vcpu = HexagonVcpu::new(0, mem.clone(), HexagonIsa::V68, Endianness::Little);
    let mut initial = rax_regs_from_state(st);
    initial.set_pc(pc);
    vcpu.set_state(&CpuState::hexagon(initial)).ok()?;

    let mut iters = 0;
    loop {
        iters += 1;
        if iters > 64 {
            return None;
        }
        match vcpu.run() {
            Ok(VcpuExit::Shutdown) => break,
            Ok(_) => return None, // unexpected MMIO/halt for reg-only tests
            Err(_) => return None,
        }
    }

    let state = vcpu.get_state().ok()?;
    let regs = match state {
        CpuState::Hexagon(s) => s.regs,
        _ => return None,
    };
    let mut out = HexState::zeroed();
    for i in 0..NREG {
        out.w[i] = regs.r[i];
    }
    out.w[I_PRED] = rax_pred_byte(&regs);
    out.w[I_USR] = regs.c[8];
    out.w[I_M0] = regs.c[6];
    out.w[I_M1] = regs.c[7];
    out.w[I_GP] = regs.c[11];
    out.w[I_CS0] = regs.c[12];
    out.w[I_CS1] = regs.c[13];
    out.w[I_SA0] = regs.c[0];
    out.w[I_LC0] = regs.c[1];
    out.w[I_SA1] = regs.c[2];
    out.w[I_LC1] = regs.c[3];
    Some(out)
}

// ---------------------------------------------------------------------------
// Comparison.
// ---------------------------------------------------------------------------

struct Mismatch {
    label: String,
    asm: String,
    detail: String,
}

/// Which architectural fields to compare. Reg-only ALU affects r[], predicates
/// and USR; we ignore PC (run-relative) and modifier/loop regs unless asked.
fn compare_case(
    label: &str,
    asm: &str,
    words: &[u32],
    input: &HexState,
    oracle: &HexState,
    mismatches: &mut Vec<Mismatch>,
) {
    let rax = match run_rax(words, input) {
        Some(s) => s,
        None => {
            mismatches.push(Mismatch {
                label: label.into(),
                asm: asm.into(),
                detail: "hw executed but rax rejected the encoding (unimplemented/err)".into(),
            });
            return;
        }
    };

    let mut diffs = Vec::new();
    for i in 0..NREG {
        if rax.w[i] != oracle.w[i] {
            diffs.push(format!(
                "r{i}: rax={:#010x} hw={:#010x}",
                rax.w[i], oracle.w[i]
            ));
        }
    }
    if rax.w[I_PRED] != oracle.w[I_PRED] {
        diffs.push(format!(
            "P3:0: rax={:#010x} hw={:#010x}",
            rax.w[I_PRED], oracle.w[I_PRED]
        ));
    }
    if rax.w[I_USR] != oracle.w[I_USR] {
        diffs.push(format!(
            "USR: rax={:#010x} hw={:#010x}",
            rax.w[I_USR], oracle.w[I_USR]
        ));
    }

    if !diffs.is_empty() {
        mismatches.push(Mismatch {
            label: label.into(),
            asm: asm.into(),
            detail: diffs.join("  |  "),
        });
    }
}

// ---------------------------------------------------------------------------
// Deterministic pseudo-random input generation.
// ---------------------------------------------------------------------------

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn interesting32(&mut self) -> u32 {
        match self.next() % 8 {
            0 => 0,
            1 => u32::MAX,
            2 => 1,
            3 => 0x8000_0000,
            4 => 0x7fff_ffff,
            5 => (self.next() & 0xff) as u32,
            6 => (self.next() & 0xffff) as u32,
            _ => self.next() as u32,
        }
    }
}

fn gen_input(rng: &mut Rng) -> HexState {
    let mut st = HexState::zeroed();
    for i in 0..NREG {
        st.w[i] = rng.interesting32();
    }
    // Each of P0..P3 is independently 0x00 or 0xff (scalar predicate values).
    let mut pred = 0u32;
    for i in 0..4 {
        if rng.next() & 1 == 1 {
            pred |= 0xffu32 << (8 * i);
        }
    }
    st.w[I_PRED] = pred;
    st.w[I_USR] = 0; // default rounding/saturation state
    st.w[I_PC] = 0;
    st
}

// ---------------------------------------------------------------------------
// Test driver.
// ---------------------------------------------------------------------------

/// Run a family: each (label, asm-packet) assembled, driven with `n_inputs`
/// random states, compared against the oracle. Self-skips if toolchain absent.
fn run_family(name: &str, cases: Vec<(String, String)>, n_inputs: usize, seed: u64) {
    let oracle = match oracle_path() {
        Some(p) => p,
        None => {
            return oracle_wire::unavailable(&format!(
                "[hexagon_diff] {name}: qemu-hexagon/llvm-mc/lld unavailable"
            ));
        }
    };

    let asms: Vec<String> = cases.iter().map(|(_, a)| a.clone()).collect();
    let words_per = assemble_packets(&asms)
        .unwrap_or_else(|| panic!("[hexagon_diff] {name}: llvm-mc assembly failed"));

    let mut rng = Rng::new(seed);
    let mut batch: Vec<(String, String, Vec<u32>, HexState)> = Vec::new();
    for ((label, asm), words) in cases.iter().zip(words_per.iter()) {
        for _ in 0..n_inputs {
            batch.push((
                label.clone(),
                asm.clone(),
                words.clone(),
                gen_input(&mut rng),
            ));
        }
    }

    let ocases: Vec<(Vec<u32>, HexState)> =
        batch.iter().map(|(_, _, w, s)| (w.clone(), *s)).collect();
    let outs = run_oracle(&oracle, &ocases);
    assert_eq!(outs.len(), batch.len());

    let mut mismatches = Vec::new();
    for ((label, asm, words, st), out) in batch.iter().zip(outs.iter()) {
        compare_case(label, asm, words, st, out, &mut mismatches);
    }

    if !mismatches.is_empty() {
        use std::collections::BTreeMap;
        let mut by_label: BTreeMap<String, usize> = BTreeMap::new();
        for m in &mismatches {
            *by_label.entry(m.label.clone()).or_default() += 1;
        }
        eprintln!(
            "\n==== {name}: {} mismatches across {} cases ====",
            mismatches.len(),
            batch.len()
        );
        eprintln!("-- by encoding --");
        for (label, count) in &by_label {
            eprintln!("  {count:5}x  {label}");
        }
        eprintln!("-- first 25 examples --");
        for m in mismatches.iter().take(25) {
            eprintln!("  [{}] {}: {}", m.label, m.asm, m.detail);
        }
        panic!("{name}: {} divergences vs QEMU", mismatches.len());
    }
}

// ---------------------------------------------------------------------------
// Families.
// ---------------------------------------------------------------------------

/// Core 32-bit ALU register-register forms that rax already implements.
fn alu_rr_cases() -> Vec<(String, String)> {
    let mut v = Vec::new();
    for (name, asm) in [
        ("add", "{ r0 = add(r1,r2) }"),
        ("sub", "{ r0 = sub(r1,r2) }"),
        ("and", "{ r0 = and(r1,r2) }"),
        ("or", "{ r0 = or(r1,r2) }"),
        ("xor", "{ r0 = xor(r1,r2) }"),
        ("mpyi", "{ r0 = mpyi(r1,r2) }"),
    ] {
        v.push((name.to_string(), asm.to_string()));
    }
    v
}

#[test]
fn diff_alu_rr() {
    run_family("alu_rr", alu_rr_cases(), 30, 0x1001);
}

#[test]
fn diff_misc_noop() {
    // Sync / cache / memory-ordering hints with no architectural register effect
    // in user mode: they must leave all state identical on rax and the oracle.
    let cases = vec![
        ("barrier".to_string(), "{ barrier }".to_string()),
        ("isync".to_string(), "{ isync }".to_string()),
        ("syncht".to_string(), "{ syncht }".to_string()),
        ("dcfetch".to_string(), "{ dcfetch(r2+#0) }".to_string()),
        ("icinva".to_string(), "{ icinva(r2) }".to_string()),
        ("release_at".to_string(), "{ release(r2):at }".to_string()),
        ("release_st".to_string(), "{ release(r2):st }".to_string()),
    ];
    run_family("misc_noop", cases, 8, 0x1f0a);
}

#[test]
fn diff_duplex_slot_one_extenders() {
    // Ensure the assembler really used an extender followed by a duplex.
    // Ordinary 32-bit instruction pairs would exercise another decode path.
    let cases: Vec<_> = [
        ("set", "{ r1 = ##0x12345678; r2 = #1 }"),
        ("set_old", "{ r1 = ##0x12345678; r2 = r1 }"),
        ("set_negative", "{ r1 = ##0xffffffc0; r2 = #1 }"),
        ("add", "{ r1 = add(r1,##0x92345678); r2 = #1 }"),
        ("add_max", "{ r1 = add(r1,##0x7fffffff); r2 = #1 }"),
        ("add_min", "{ r1 = add(r1,##0x80000000); r2 = #1 }"),
    ]
    .into_iter()
    .map(|(name, asm)| (name.to_owned(), asm.to_owned()))
    .collect();
    if oracle_path().is_none() {
        return oracle_wire::unavailable("[hexagon_diff] duplex extender oracle unavailable");
    }
    let asm: Vec<_> = cases.iter().map(|(_, asm)| asm.clone()).collect();
    let packets = assemble_packets(&asm).expect("duplex assembly");
    assert_eq!(packets.len(), cases.len());
    for words in packets {
        assert_eq!(words.len(), 2);
        assert_eq!(words[0] & 0xf000_c000, 0x4000);
        assert_eq!(words[1] & 0xc000, 0);
    }
    run_family("duplex_ext", cases, 24, 0xd0e0);
}

#[test]
fn diff_duplex_clear() {
    let packets = ["p0", "!p0", "p0.new", "!p0.new"]
        .into_iter()
        .map(|cond| {
            (
                format!("clear_{cond}"),
                format!("{{ p0 = cmp.eq(r2,#2); if ({cond}) r3 = #0 }}"),
            )
        })
        .collect();
    run_family("duplex_clear", packets, 32, 0xc1ea);
}

#[test]
fn diff_sa1_addrx() {
    // SA1_addrx is a duplex A-slot sub-insn (Rx = add(Rx,Rs)); pairing a
    // register-add with a compatible sub-insn makes llvm-mc emit the duplex.
    let cases = vec![
        (
            "addrx_tfr".to_string(),
            "{ r0 = add(r0,r1); r2 = r3 }".to_string(),
        ),
        (
            "addrx_inc".to_string(),
            "{ r4 = add(r4,r5); r6 = add(r6,#1) }".to_string(),
        ),
        (
            "addrx_combzr".to_string(),
            "{ r16 = add(r16,r17); r18 = r19 }".to_string(),
        ),
    ];
    run_family("sa1_addrx", cases, 20, 0x5a1a);
}

#[test]
fn diff_tfr_cpair() {
    // Control-register PAIR transfers: tfrpcp (Cdd=Rss) writes sa0/lc0 from a
    // GPR pair; tfrcpp (Rdd=Css) reads sa0/lc0 into a GPR pair. The scalar
    // run_family compares only GPRs/pred/USR, so verify the control-register
    // halves directly here against the oracle (which loads + captures sa0/lc0).
    let oracle = match oracle_path() {
        Some(p) => p,
        None => return oracle_wire::unavailable("[hexagon_diff] tfr_cpair: toolchain unavailable"),
    };
    let wp = match assemble_packets(&["{ c1:0 = r3:2 }".to_string(), "{ r5:4 = c1:0 }".to_string()])
    {
        Some(w) => w,
        None => {
            panic!("[hexagon_diff] tfr_cpair: assembly failed");
        }
    };
    let (pcp, cpp) = (wp[0].clone(), wp[1].clone());
    let mut rng = Rng::new(0xc0fe);
    let mut mism = 0;
    for _ in 0..40 {
        // tfrpcp: seed r2/r3, check c0(sa0)/c1(lc0) written.
        let mut st = HexState::zeroed();
        for i in 0..NREG {
            st.w[i] = rng.interesting32();
        }
        let hw = run_oracle(&oracle, std::slice::from_ref(&(pcp.clone(), st.clone())))[0];
        let rx = run_rax(&pcp, &st).expect("rax tfrpcp");
        if rx.w[I_SA0] != hw.w[I_SA0] || rx.w[I_LC0] != hw.w[I_LC0] {
            eprintln!(
                "tfrpcp: rax sa0={:#x} lc0={:#x} hw sa0={:#x} lc0={:#x}",
                rx.w[I_SA0], rx.w[I_LC0], hw.w[I_SA0], hw.w[I_LC0]
            );
            mism += 1;
        }
        // tfrcpp: seed sa0/lc0, check r4/r5 read them.
        let mut st2 = HexState::zeroed();
        for i in 0..NREG {
            st2.w[i] = rng.interesting32();
        }
        st2.w[I_SA0] = rng.interesting32();
        st2.w[I_LC0] = rng.interesting32();
        let hw2 = run_oracle(&oracle, std::slice::from_ref(&(cpp.clone(), st2.clone())))[0];
        let rx2 = run_rax(&cpp, &st2).expect("rax tfrcpp");
        if rx2.w[4] != hw2.w[4] || rx2.w[5] != hw2.w[5] {
            eprintln!(
                "tfrcpp: rax r4={:#x} r5={:#x} hw r4={:#x} r5={:#x}",
                rx2.w[4], rx2.w[5], hw2.w[4], hw2.w[5]
            );
            mism += 1;
        }
    }
    assert_eq!(
        mism, 0,
        "tfr_cpair: {mism} control-register-pair divergences vs oracle"
    );
}

#[test]
fn diff_alu_imm() {
    let cases = vec![
        ("addi".to_string(), "{ r0 = add(r1,#10) }".to_string()),
        ("addi_neg".to_string(), "{ r0 = add(r1,#-7) }".to_string()),
        ("andi".to_string(), "{ r0 = and(r1,#255) }".to_string()),
    ];
    run_family("alu_imm", cases, 30, 0x1002);
}

#[test]
fn diff_cmp() {
    let cases = vec![
        ("cmpeq".to_string(), "{ p0 = cmp.eq(r1,r2) }".to_string()),
        ("cmpgt".to_string(), "{ p0 = cmp.gt(r1,r2) }".to_string()),
        ("cmpgtu".to_string(), "{ p0 = cmp.gtu(r1,r2) }".to_string()),
    ];
    run_family("cmp", cases, 30, 0x1003);
}

/// Multi-instruction VLIW packet semantics: parallel register writes (all read
/// the OLD register file), in-packet `.new` predicate forwarding, and
/// conditional (predicated) parallel execution. These exercise the foundational
/// packet commit model, not just individual instructions.
#[test]
fn diff_packets() {
    let cases = vec![
        // Parallel ALU writes commit together.
        (
            "par2".to_string(),
            "{ r0 = add(r2,r3); r1 = sub(r4,r5) }".to_string(),
        ),
        (
            "par3".to_string(),
            "{ r0 = add(r2,r3); r1 = and(r4,r5); r6 = xor(r7,r8) }".to_string(),
        ),
        // Register swap: both transfers read the OLD values.
        ("swap".to_string(), "{ r0 = r1; r1 = r0 }".to_string()),
        // Producer + consumer of the same OLD register (consumer sees old r0).
        (
            "readold".to_string(),
            "{ r0 = add(r2,r3); r1 = add(r0,r4) }".to_string(),
        ),
        // In-packet .new predicate forwarding across the predicated ALU family.
        (
            "dn_add_t".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = add(r4,r5) }".to_string(),
        ),
        (
            "dn_add_f".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (!p0.new) r0 = add(r4,r5) }".to_string(),
        ),
        (
            "dn_addi".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = add(r4,#5) }".to_string(),
        ),
        (
            "dn_sub".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = sub(r4,r5) }".to_string(),
        ),
        (
            "dn_and".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = and(r4,r5) }".to_string(),
        ),
        (
            "dn_or".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (!p0.new) r0 = or(r4,r5) }".to_string(),
        ),
        (
            "dn_xor".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = xor(r4,r5) }".to_string(),
        ),
        (
            "dn_movi".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = #42 }".to_string(),
        ),
        (
            "dn_aslh".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = aslh(r4) }".to_string(),
        ),
        (
            "dn_sxtb".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (!p0.new) r0 = sxtb(r4) }".to_string(),
        ),
        (
            "dn_zxth".to_string(),
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r0 = zxth(r4) }".to_string(),
        ),
        // Conditional parallel execution (exactly one of the two writes r0).
        (
            "cond_both".to_string(),
            "{ if (p0) r0 = r2; if (!p0) r0 = r3 }".to_string(),
        ),
        // Old-predicate condition consumed in the same packet as a compare to a
        // *different* predicate (no forwarding hazard).
        (
            "mixed".to_string(),
            "{ p1 = cmp.eq(r2,r3); r0 = add(r4,r5); r6 = sub(r7,r8) }".to_string(),
        ),
    ];
    run_family("packets", cases, 25, 0x7ac);
}

// ---------------------------------------------------------------------------
// Spec corpus survey: read tools/differential/isa/hexagon/cases.txt (generated from the
// Hexagon spec) and categorise every register-only instruction as
//   ok        -- rax matches the oracle on all inputs,
//   diverged  -- rax executes but disagrees (an interpreter bug),
//   rejected  -- rax rejects the encoding (unimplemented / decode gap).
// Report-only (`#[ignore]`): run with `cargo test --test hexagon_diff survey
// -- --ignored --nocapture` to see the coverage worklist.
// ---------------------------------------------------------------------------

fn read_corpus() -> Vec<(String, String, Vec<u32>)> {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/differential/isa/hexagon/cases.txt");
    let text = std::fs::read_to_string(&path).expect("read Hexagon corpus");
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let fields: Vec<_> = line.split('\t').collect();
        let [tag, asm, raw] = fields.as_slice() else {
            panic!("malformed Hexagon corpus line {}", i + 1);
        };
        assert!(
            !tag.is_empty() && !asm.is_empty(),
            "empty corpus field on line {}",
            i + 1
        );
        let words = raw
            .split(',')
            .map(|w| {
                u32::from_str_radix(w.trim(), 16)
                    .unwrap_or_else(|_| panic!("bad word on corpus line {}", i + 1))
            })
            .collect();
        out.push((tag.to_string(), asm.to_string(), words));
    }
    out
}

#[test]
fn diff_shift_reg() {
    let cases = vec![
        ("asl_r_r".to_string(), "{ r0 = asl(r1,r2) }".to_string()),
        ("asr_r_r".to_string(), "{ r0 = asr(r1,r2) }".to_string()),
        ("lsr_r_r".to_string(), "{ r0 = lsr(r1,r2) }".to_string()),
    ];
    run_family("shift_reg", cases, 40, 0x1004);
}

/// Scalar register-arithmetic forms with the audio extension: M7 complex multiplies, A7
/// clip/vclip/cround (64-bit convergent round), and the C2 conditional `.new`
/// combine. The C4_addipc tests place each packet at the linked oracle's
/// testslot address in both engines, including sums that wrap modulo 2^32.
fn scalar_alu_ext_cases() -> Vec<(String, String)> {
    let mut v = Vec::new();
    for (name, asm) in [
        // M7 dcmpy: 64-bit complex multiply (real/imag, conjugate, +acc).
        ("dcmpyrw", "{ r5:4 = cmpyrw(r1:0,r3:2) }"),
        ("dcmpyrwc", "{ r5:4 = cmpyrw(r1:0,r3:2*) }"),
        ("dcmpyiw", "{ r5:4 = cmpyiw(r1:0,r3:2) }"),
        ("dcmpyiwc", "{ r5:4 = cmpyiw(r1:0,r3:2*) }"),
        ("dcmpyrw_acc", "{ r5:4 += cmpyrw(r1:0,r3:2) }"),
        ("dcmpyrwc_acc", "{ r5:4 += cmpyrw(r1:0,r3:2*) }"),
        ("dcmpyiw_acc", "{ r5:4 += cmpyiw(r1:0,r3:2) }"),
        ("dcmpyiwc_acc", "{ r5:4 += cmpyiw(r1:0,r3:2*) }"),
        // M7 wcmpy: 32-bit saturating complex multiply (:<<1:sat[:rnd]).
        ("wcmpyrw", "{ r4 = cmpyrw(r1:0,r3:2):<<1:sat }"),
        ("wcmpyrwc", "{ r4 = cmpyrw(r1:0,r3:2*):<<1:sat }"),
        ("wcmpyiw", "{ r4 = cmpyiw(r1:0,r3:2):<<1:sat }"),
        ("wcmpyiwc", "{ r4 = cmpyiw(r1:0,r3:2*):<<1:sat }"),
        ("wcmpyrw_rnd", "{ r4 = cmpyrw(r1:0,r3:2):<<1:rnd:sat }"),
        ("wcmpyrwc_rnd", "{ r4 = cmpyrw(r1:0,r3:2*):<<1:rnd:sat }"),
        ("wcmpyiw_rnd", "{ r4 = cmpyiw(r1:0,r3:2):<<1:rnd:sat }"),
        ("wcmpyiwc_rnd", "{ r4 = cmpyiw(r1:0,r3:2*):<<1:rnd:sat }"),
        // A7 clip / vclip (signed (#u+1)-bit clamp).
        ("clip0", "{ r4 = clip(r5,#0) }"),
        ("clip5", "{ r4 = clip(r5,#5) }"),
        ("clip31", "{ r4 = clip(r5,#31) }"),
        ("vclip5", "{ r5:4 = vclip(r7:6,#5) }"),
        ("vclip31", "{ r5:4 = vclip(r7:6,#31) }"),
        // A7 croundd (64-bit convergent round, imm and reg shift counts).
        ("croundd_ri", "{ r5:4 = cround(r7:6,#5) }"),
        ("croundd_ri0", "{ r5:4 = cround(r7:6,#0) }"),
        ("croundd_rr", "{ r5:4 = cround(r7:6,r2) }"),
        // C2 conditional .new combine.
        (
            "ccombinewnewt",
            "{ p0 = cmp.gt(r2,r3); if (p0.new) r5:4 = combine(r6,r7) }",
        ),
        (
            "ccombinewnewf",
            "{ p0 = cmp.gt(r2,r3); if (!p0.new) r5:4 = combine(r6,r7) }",
        ),
    ] {
        v.push((name.to_string(), asm.to_string()));
    }
    v
}

#[test]
fn diff_scalar_alu_ext() {
    run_family("scalar_alu_ext", scalar_alu_ext_cases(), 40, 0x7373);
}

/// A5_ACS (vacsh): read-modify Rxx halfword pair + predicate write Pe.
/// The harness seeds all GPRs randomly, so Rxx=r1:0, Rss=r3:2, Rtt=r5:4 are
/// all exercised. Compares GPRs (Rxx) + predicates (Pe=P0) + USR.
#[test]
fn diff_vacsh() {
    let cases = vec![(
        "vacsh".to_string(),
        "{ r1:0,p0 = vacsh(r3:2,r5:4) }".to_string(),
    )];
    run_family("vacsh", cases, 200, 0xac55);
}

/// S2_cabacdecbin (decbin): Rdd = decbin(Rss,Rtt), also writes P0.
///
/// Fixed V68 encoding shared by the random and exhaustive cases.
const DECBIN_WORD: u32 = 0xc1c2_c4c0; // { r1:0 = decbin(r3:2,r5:4) }

#[test]
fn diff_decbin() {
    let oracle = match oracle_path() {
        Some(p) => p,
        None => return oracle_wire::unavailable("[hexagon_diff] decbin: toolchain unavailable"),
    };
    let words = vec![DECBIN_WORD];
    let mut rng = Rng::new(0xcaba);
    let mut cases: Vec<(Vec<u32>, HexState)> = Vec::new();
    for _ in 0..600 {
        cases.push((words.clone(), gen_input(&mut rng)));
    }
    let outs = run_oracle(&oracle, &cases);
    let mut mism = 0;
    for (i, (w, st)) in cases.iter().enumerate() {
        let rx = run_rax(w, st).expect("rax decbin");
        let hw = &outs[i];
        if rx.w[0] != hw.w[0] || rx.w[1] != hw.w[1] || rx.w[I_PRED] != hw.w[I_PRED] {
            if mism < 25 {
                eprintln!(
                    "decbin: in r2={:#010x} r3={:#010x} r4={:#010x} r5={:#010x} | \
                     rax r0={:#010x} r1={:#010x} P={:#x} | hw r0={:#010x} r1={:#010x} P={:#x}",
                    st.w[2],
                    st.w[3],
                    st.w[4],
                    st.w[5],
                    rx.w[0],
                    rx.w[1],
                    rx.w[I_PRED],
                    hw.w[0],
                    hw.w[1],
                    hw.w[I_PRED]
                );
            }
            mism += 1;
        }
    }
    assert_eq!(mism, 0, "decbin: {mism} divergences vs oracle");
}

/// A4_tlbmatch: Pd = tlbmatch(Rss,Rt) (pure function of the register pair Rss
/// and word Rt; no MMU state involved).
#[test]
fn diff_tlbmatch() {
    let cases = vec![(
        "tlbmatch".to_string(),
        "{ p0 = tlbmatch(r3:2,r4) }".to_string(),
    )];
    run_family("tlbmatch", cases, 200, 0x71b);
}

/// Probe the oracle to recover the three CABAC tables decbin uses.
/// Run with: cargo test --test hexagon_diff recover_decbin_tables -- --ignored --nocapture
#[test]
#[ignore]
fn recover_decbin_tables() {
    let Some(oracle) = oracle_path() else {
        return oracle_wire::unavailable("Hexagon scalar toolchain unavailable");
    };
    let words = vec![DECBIN_WORD];

    // MPS path (offset=0 -> always < rMPS): r0[5:0] = AC_next_state_MPS_64[state].
    // LPS path (offset huge -> >= rMPS): r0[5:0] = AC_next_state_LPS_64[state].
    let mut cases: Vec<(Vec<u32>, HexState)> = Vec::new();
    for state in 0u32..64 {
        for which in 0u32..2 {
            let range = (1u32 << 29) | 0x0010_0000; // bucket 0, bit29 set
            let offset = if which == 0 { 0 } else { 0xffff_ffff };
            let mut st = HexState::zeroed();
            st.w[2] = range;
            st.w[3] = offset;
            st.w[4] = 0;
            st.w[5] = state; // valMPS=0
            cases.push((words.clone(), st));
        }
    }
    let outs = run_oracle(&oracle, &cases);
    let mut mps = [0u8; 64];
    let mut lps = [0u8; 64];
    for state in 0usize..64 {
        mps[state] = (outs[state * 2].w[0] & 0x3f) as u8;
        lps[state] = (outs[state * 2 + 1].w[0] & 0x3f) as u8;
    }
    eprintln!("AC_next_state_MPS_64 = {mps:?}");
    eprintln!("AC_next_state_LPS_64 = {lps:?}");

    // rLPS table: r0[31:23] in the LPS branch encodes rLPS>>23, and
    // rLPS_table[state][bucket] = (rLPS>>23). Probe with offset huge.
    let mut rlps: Vec<[u8; 4]> = vec![[0; 4]; 64];
    let mut rcases: Vec<(Vec<u32>, HexState)> = Vec::new();
    for state in 0u32..64 {
        for bucket in 0u32..4 {
            // (range>>29)&3 reads bits [30:29]; bit31 set so range stays large.
            let range = (1u32 << 31) | (bucket << 29) | 0x0010_0000;
            let mut st = HexState::zeroed();
            st.w[2] = range;
            st.w[3] = 0xffff_ffff; // LPS branch
            st.w[4] = 0;
            st.w[5] = state;
            rcases.push((words.clone(), st));
        }
    }
    let routs = run_oracle(&oracle, &rcases);
    for state in 0usize..64 {
        for bucket in 0usize..4 {
            let r0 = routs[state * 4 + bucket].w[0];
            rlps[state][bucket] = ((r0 >> 23) & 0x1ff) as u8;
        }
    }
    eprintln!("rLPS_table_64x4 =");
    for state in 0..64 {
        eprintln!("  [{}] = {:?}", state, rlps[state]);
    }
}

/// Exhaustive decbin coverage: sweep every CABAC state (0..63), every range
/// bucket ((range>>29)&3), and both the MPS and LPS decision paths, comparing
/// rax against the oracle. This validates every cell of rLPS_table_64x4,
/// AC_next_state_MPS_64, and AC_next_state_LPS_64 (the random `diff_decbin`
/// family does not guarantee full state/bucket coverage).
#[test]
fn diff_decbin_exhaustive() {
    let oracle = match oracle_path() {
        Some(p) => p,
        None => {
            return oracle_wire::unavailable(
                "[hexagon_diff] decbin_exhaustive: toolchain unavailable",
            );
        }
    };
    let words = vec![DECBIN_WORD];

    // Build crafted (state, val_mps, bitpos, range, offset) cases. range is
    // chosen so (range>>29)&3 sweeps all 4 buckets; offset chosen to land in
    // both the MPS region (offset small) and the LPS region (offset large).
    let mut cases: Vec<(Vec<u32>, HexState)> = Vec::new();
    let mut meta: Vec<(u32, u32, u32, u32)> = Vec::new(); // state,bucket,valmps,which
    for state in 0u32..64 {
        for bucket in 0u32..4 {
            for val_mps in 0u32..2 {
                for which in 0u32..2 {
                    // (range>>29)&3 reads bits [30:29] (bitpos=0); bit31 set so
                    // range stays large enough to exercise both regions.
                    let range = (1u32 << 31) | (bucket << 29) | 0x0010_0000;
                    let offset = if which == 0 { 0 } else { 0xffff_ffff };
                    let mut st = HexState::zeroed();
                    // Rss = r3:2 -> r2=range (w0), r3=offset (w1)
                    st.w[2] = range;
                    st.w[3] = offset;
                    // Rtt = r5:4 -> r4=w0 (bitpos[4:0]=0), r5=w1 (state[5:0],valMPS[8])
                    st.w[4] = 0;
                    st.w[5] = state | (val_mps << 8);
                    cases.push((words.clone(), st));
                    meta.push((state, bucket, val_mps, which));
                }
            }
        }
    }

    let outs = run_oracle(&oracle, &cases);

    let mut mism = 0;
    for (i, (w, st)) in cases.iter().enumerate() {
        let rx = run_rax(w, st).expect("rax decbin");
        let hw = &outs[i];
        let (state, bucket, val_mps, which) = meta[i];
        if rx.w[0] != hw.w[0] || rx.w[1] != hw.w[1] || rx.w[I_PRED] != hw.w[I_PRED] {
            if mism < 30 {
                eprintln!(
                    "decbin state={state} bucket={bucket} valMPS={val_mps} which={which}: \
                     rax r0={:#010x} r1={:#010x} P={:#x} | hw r0={:#010x} r1={:#010x} P={:#x}",
                    rx.w[0], rx.w[1], rx.w[I_PRED], hw.w[0], hw.w[1], hw.w[I_PRED]
                );
            }
            mism += 1;
        }
    }
    assert_eq!(mism, 0, "decbin_exhaustive: {mism} divergences vs oracle");
}

/// Per-instruction survey outcome.
#[derive(Default, Clone)]
struct Stat {
    diverged: u32,
    rejected: u32,
    example: String,
}

/// Run the whole spec corpus (N inputs per instruction) through the oracle and
/// rax, classifying each tag. Returns `None` if the toolchain/corpus is absent.
fn corpus_results(n_inputs: usize, seed: u64) -> Option<std::collections::BTreeMap<String, Stat>> {
    use std::collections::BTreeMap;
    let oracle = oracle_path()?;
    let corpus = read_corpus();
    assert!(!corpus.is_empty(), "empty Hexagon corpus");

    let mut rng = Rng::new(seed);
    let mut ocases: Vec<(Vec<u32>, HexState)> = Vec::new();
    let mut meta: Vec<usize> = Vec::new();
    for (idx, (_, _, words)) in corpus.iter().enumerate() {
        for _ in 0..n_inputs {
            let st = gen_input(&mut rng);
            ocases.push((words.clone(), st));
            meta.push(idx);
        }
    }
    let outs = run_oracle_on(&oracle_wire::upstream_emulator(), &oracle, &ocases);

    let mut stats: BTreeMap<String, Stat> = BTreeMap::new();
    for (i, (words, st)) in ocases.iter().enumerate() {
        let (tag, asm, _) = &corpus[meta[i]];
        let entry = stats.entry(tag.clone()).or_default();
        match run_rax(words, st) {
            None => entry.rejected += 1,
            Some(rax) => {
                let mut diffs = Vec::new();
                for r in 0..NREG {
                    if rax.w[r] != outs[i].w[r] {
                        diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.w[r], outs[i].w[r]));
                    }
                }
                if rax.w[I_PRED] != outs[i].w[I_PRED] {
                    diffs.push(format!(
                        "P:rax={:#x},hw={:#x}",
                        rax.w[I_PRED], outs[i].w[I_PRED]
                    ));
                }
                if rax.w[I_USR] != outs[i].w[I_USR] {
                    diffs.push(format!(
                        "USR:rax={:#x},hw={:#x}",
                        rax.w[I_USR], outs[i].w[I_USR]
                    ));
                }
                if !diffs.is_empty() {
                    entry.diverged += 1;
                    if entry.example.is_empty() {
                        entry.example = format!("{asm}  ->  {}", diffs.join(" "));
                    }
                }
            }
        }
    }
    Some(stats)
}

#[test]
#[ignore]
fn survey_spec_corpus() {
    let stats = match corpus_results(5, 0xC0FFEE) {
        Some(s) => s,
        None => {
            return oracle_wire::unavailable("[hexagon_diff] survey: toolchain/corpus unavailable");
        }
    };
    let (mut n_ok, mut n_div, mut n_rej) = (0, 0, 0);
    let mut diverged = Vec::new();
    let mut rejected = Vec::new();
    for (tag, s) in &stats {
        if s.diverged > 0 {
            n_div += 1;
            diverged.push((tag.clone(), s.example.clone()));
        } else if s.rejected > 0 {
            n_rej += 1;
            rejected.push(tag.clone());
        } else {
            n_ok += 1;
        }
    }
    eprintln!(
        "\n==== Hexagon spec-corpus survey ({} instructions) ====",
        stats.len()
    );
    eprintln!("  OK (rax == QEMU):     {n_ok}");
    eprintln!("  DIVERGED:             {n_div}");
    eprintln!("  REJECTED (unimpl):    {n_rej}");
    if !diverged.is_empty() {
        eprintln!("\n-- DIVERGED (implemented but wrong) --");
        for (tag, ex) in diverged.iter().take(60) {
            eprintln!("  {tag:24}  {ex}");
        }
    }
    eprintln!("\n-- REJECTED (unimplemented), first 400 --");
    for tag in rejected.iter().take(400) {
        eprint!("{tag} ");
    }
    eprintln!();
    assert_eq!((n_div, n_rej), (0, 0), "incomplete Hexagon survey");
}

/// Every corpus input must execute and agree with QEMU.
#[test]
fn diff_corpus_no_divergence() {
    let stats = match corpus_results(5, 0xD1FF) {
        Some(s) => s,
        None => {
            return oracle_wire::unavailable(
                "[hexagon_diff] corpus guard: toolchain/corpus unavailable",
            );
        }
    };
    let diverged: Vec<_> = stats
        .iter()
        .filter(|(_, s)| s.diverged > 0 || s.rejected > 0)
        .map(|(t, s)| format!("  {t:24}  rejected={} {}", s.rejected, s.example))
        .collect();
    if !diverged.is_empty() {
        eprintln!(
            "\n==== {} instructions rejected or diverged from QEMU ====",
            diverged.len()
        );
        for line in &diverged {
            eprintln!("{line}");
        }
        panic!(
            "{} Hexagon instructions diverge from the oracle",
            diverged.len()
        );
    }
}

#[test]
fn diff_pair_combine_word_aliases() {
    let mut cases = Vec::new();
    for lo in (0..32).step_by(2) {
        let hi = lo + 1;
        for operands in [
            format!("r{lo},r{hi}"),
            format!("r{lo},r{lo}"),
            format!("r{lo},r12"),
        ] {
            for guard in [
                "",
                "if(p0)",
                "if(!p0)",
                "p0=cmp.eq(r8,#0); if(p0.new)",
                "p0=cmp.eq(r8,#0); if(!p0.new)",
            ] {
                let packet = format!("{{ {guard} r{hi}:{lo}=combine({operands}) }}");
                cases.push((packet.clone(), packet));
            }
        }
        for imm in ["#0", "##0x81234567"] {
            let packet = format!("{{ r{hi}:{lo}=combine(r{lo},{imm}) }}");
            cases.push((packet.clone(), packet));
        }
    }
    run_family("combine_word_aliases", cases, 4, 0x68_23_10);
}
