//! Hexagon memory differential test harness: rax vs. qemu-hexagon, with a memory
//! arena. Verifies load/store semantics (the reg-only `hexagon_diff` harness
//! excludes memory). The oracle is `tools/differential/isa/hexagon/oracle_mem` (built on
//! demand); its `g_arena` symbol gives a fixed guest address that both the
//! oracle and rax use as the load/store base region.
//!
//! For each (packet, initial state, arena) we run it on the oracle and on rax's
//! `HexagonVcpu` from the identical state, then compare all GPRs, predicates,
//! USR, and the 256-byte arena. Self-skips if the toolchain is unavailable.

#![cfg(target_os = "linux")]

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod memory_native;
mod oracle_wire;

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::HexagonVcpu;
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};

const NREG: usize = 32;
const I_PRED: usize = 32;
const I_USR: usize = 33;
const I_M0: usize = 34; // C6 (M0).
const I_M1: usize = 35; // C7 (M1).
const I_GP: usize = 36; // C11 (GP), per the oracle HexState layout.
const I_CS0: usize = 37; // C12 (CS0), paired with M0.
const I_CS1: usize = 38; // C13 (CS1), paired with M1.
const ST_WORDS: usize = 44;
/// Sentinel `base_reg` meaning "the address base is GP (C11)", not a GPR.
const BASE_GP: usize = usize::MAX;
const ARENA: usize = 256;
const WIRE_MAGIC: u32 = 0x3158_4548;
const CODE_ADDR: u32 = 0x1000;
/// Offset added to g_arena for the load/store base register, leaving room for
/// both negative and positive displacements inside the arena.
const BASE_OFF: u32 = 64;

#[derive(Clone)]
struct Case {
    words: Vec<u32>,
    st: [u32; ST_WORDS],
    arena: [u8; ARENA],
}

#[derive(Clone)]
struct Out {
    st: [u32; ST_WORDS],
    arena: [u8; ARENA],
}

fn oracle_mem() -> Option<(PathBuf, u32)> {
    static ORACLE: OnceLock<Option<(PathBuf, u32)>> = OnceLock::new();
    ORACLE
        .get_or_init(|| oracle_wire::fixture_symbol("_mem", "g_arena"))
        .clone()
}

fn run_oracle(bin: &PathBuf, cases: &[Case]) -> Vec<Out> {
    run_oracle_cpu(bin, cases, "v68")
}

fn run_oracle_cpu(bin: &PathBuf, cases: &[Case], cpu: &str) -> Vec<Out> {
    let mut payload = Vec::new();
    payload.extend_from_slice(&WIRE_MAGIC.to_le_bytes());
    payload.extend_from_slice(&(cases.len() as u32).to_le_bytes());
    for c in cases {
        payload.extend_from_slice(&oracle_wire::word_count(&c.words, 4).to_le_bytes());
        for i in 0..4 {
            payload.extend_from_slice(&c.words.get(i).copied().unwrap_or(0).to_le_bytes());
        }
        for v in &c.st {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        payload.extend_from_slice(&c.arena);
    }
    let count = cases.len();
    let out = oracle_wire::run(bin, cpu, payload, count, 196 + ARENA, 184 + ARENA);
    let mut res = Vec::with_capacity(count);
    let mut off = 8;
    for _ in 0..count {
        let mut st = [0u32; ST_WORDS];
        for k in 0..ST_WORDS {
            st[k] = u32::from_le_bytes([
                out[off + 4 * k],
                out[off + 4 * k + 1],
                out[off + 4 * k + 2],
                out[off + 4 * k + 3],
            ]);
        }
        let mut arena = [0u8; ARENA];
        arena.copy_from_slice(&out[off + 184..off + 184 + ARENA]);
        off += 440;
        res.push(Out { st, arena });
    }
    res
}

#[path = "../../../support/hexagon_asm.rs"]
mod hexagon_asm;

fn assemble(packets: &[String]) -> Option<Vec<Vec<u32>>> {
    hexagon_asm::assemble(packets, &["-mcpu=hexagonv68"])
}

fn trap0_word() -> u32 {
    static W: OnceLock<u32> = OnceLock::new();
    *W.get_or_init(|| assemble(&["{ trap0(#0) }".to_string()]).expect("trap0")[0][0])
}

fn run_rax(words: &[u32], c: &Case, arena_addr: u32) -> Option<Out> {
    run_rax_isa(words, c, arena_addr, HexagonIsa::V68)
}

fn run_rax_isa(words: &[u32], c: &Case, arena_addr: u32, isa: HexagonIsa) -> Option<Out> {
    let regions = vec![(GuestAddress(0), 0x20_0000usize)];
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&regions).ok()?);
    let mut off = CODE_ADDR;
    for &w in words {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(off as u64))
            .ok()?;
        off += 4;
    }
    mem.write_slice(&trap0_word().to_le_bytes(), GuestAddress(off as u64))
        .ok()?;
    mem.write_slice(&c.arena, GuestAddress(arena_addr as u64))
        .ok()?;

    let mut regs = HexagonRegisters::default();
    for i in 0..NREG {
        regs.r[i] = c.st[i];
    }
    for i in 0..4 {
        regs.p[i] = ((c.st[I_PRED] >> (8 * i)) & 0xff) as u8;
    }
    regs.c[8] = c.st[I_USR];
    regs.c[6] = c.st[I_M0]; // M0, paired with CS0 for circular addressing
    regs.c[7] = c.st[I_M1]; // M1, paired with CS1 for circular addressing
    regs.c[11] = c.st[I_GP]; // GP, for GP-relative addressing
    regs.c[12] = c.st[I_CS0]; // CS0, circular-buffer base for M0
    regs.c[13] = c.st[I_CS1]; // CS1, circular-buffer base for M1
    regs.set_pc(CODE_ADDR);

    let mut vcpu = HexagonVcpu::new(0, mem.clone(), isa, Endianness::Little);
    let entry = CpuState::hexagon(regs);
    vcpu.set_state(&entry).ok()?;
    let mut iters = 0;
    loop {
        iters += 1;
        if iters > 64 {
            return None;
        }
        match vcpu.run() {
            Ok(VcpuExit::Shutdown) => break,
            Ok(_) => return None,
            Err(_) => return None,
        }
    }
    let regs = match vcpu.get_state().ok()? {
        CpuState::Hexagon(s) => s.regs,
        _ => return None,
    };
    let mut st = [0u32; ST_WORDS];
    for i in 0..NREG {
        st[i] = regs.r[i];
    }
    let mut pred = 0u32;
    for i in 0..4 {
        pred |= (regs.p[i] as u32) << (8 * i);
    }
    st[I_PRED] = pred;
    st[I_USR] = regs.c[8];
    let mut arena = [0u8; ARENA];
    mem.read_slice(&mut arena, GuestAddress(arena_addr as u64))
        .ok()?;
    #[cfg(all(
        feature = "smir-jit",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    memory_native::check(isa, words, &entry, &c.arena, arena_addr, &regs, &arena);
    Some(Out { st, arena })
}

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self {
        Rng(s ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
}

/// Run a memory family: each (label, asm) over `n` random states/arenas.
/// `base_reg` is the GPR the instruction uses as its address base (set to
/// g_arena+BASE_OFF). Asserts no divergence vs the oracle.
fn run_family(name: &str, cases: &[(&str, &str)], base_reg: usize, n: usize, seed: u64) {
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            return oracle_wire::unavailable(&format!(
                "[hexagon_mem_diff] {name}: toolchain unavailable"
            ));
        }
    };
    let asms: Vec<String> = cases.iter().map(|(_, a)| a.to_string()).collect();
    let words_per =
        assemble(&asms).unwrap_or_else(|| panic!("[hexagon_mem_diff] {name}: assembly failed"));
    let base = arena_addr + BASE_OFF;
    let mut rng = Rng::new(seed);
    let mut labels = Vec::new();
    let mut batch = Vec::new();
    for ((label, _), words) in cases.iter().zip(words_per.iter()) {
        for _ in 0..n {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            // Point the address base (a GPR, or GP) into the arena.
            if base_reg == BASE_GP {
                st[I_GP] = base;
            } else {
                st[base_reg] = base;
            }
            st[I_USR] = 0;
            // Each predicate P0..P3 independently 0x00 / 0xff (drives predicated ops).
            let mut pred = 0u32;
            for k in 0..4 {
                if rng.next() & 1 == 1 {
                    pred |= 0xffu32 << (8 * k);
                }
            }
            st[I_PRED] = pred;
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            labels.push(*label);
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    let outs = run_oracle(&bin, &batch);
    let mut mismatches = Vec::new();
    for (i, c) in batch.iter().enumerate() {
        let rax = match run_rax(&c.words, c, arena_addr) {
            Some(r) => r,
            None => {
                mismatches.push(format!("[{}] rax rejected", labels[i]));
                continue;
            }
        };
        let mut diffs = Vec::new();
        for r in 0..NREG {
            if rax.st[r] != outs[i].st[r] {
                diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.st[r], outs[i].st[r]));
            }
        }
        if rax.st[I_USR] != outs[i].st[I_USR] {
            diffs.push(format!(
                "USR:rax={:#x},hw={:#x}",
                rax.st[I_USR], outs[i].st[I_USR]
            ));
        }
        if rax.st[I_PRED] != outs[i].st[I_PRED] {
            diffs.push(format!(
                "P:rax={:#x},hw={:#x}",
                rax.st[I_PRED], outs[i].st[I_PRED]
            ));
        }
        if rax.arena != outs[i].arena {
            let j = (0..ARENA)
                .find(|&j| rax.arena[j] != outs[i].arena[j])
                .unwrap();
            diffs.push(format!(
                "arena[{j}]:rax={:#x},hw={:#x}",
                rax.arena[j], outs[i].arena[j]
            ));
        }
        if !diffs.is_empty() {
            mismatches.push(format!("[{}] {}", labels[i], diffs.join(" ")));
        }
    }
    if !mismatches.is_empty() {
        eprintln!("\n==== {name}: {} mismatches ====", mismatches.len());
        for m in mismatches.iter().take(25) {
            eprintln!("  {m}");
        }
        panic!("{name}: {} memory divergences vs oracle", mismatches.len());
    }
}

// Base register is r4 (field 's' for _io loads/stores); store src is r5.
#[test]
fn diff_mem_load_io() {
    run_family(
        "load_io",
        &[
            ("loadrb", "{ r0 = memb(r4+#1) }"),
            ("loadrub", "{ r0 = memub(r4+#1) }"),
            ("loadrh", "{ r0 = memh(r4+#2) }"),
            ("loadruh", "{ r0 = memuh(r4+#2) }"),
            ("loadri", "{ r0 = memw(r4+#4) }"),
            ("loadrd", "{ r1:0 = memd(r4+#8) }"),
            ("loadrb0", "{ r0 = memb(r4+#0) }"),
            ("loadri0", "{ r0 = memw(r4+#0) }"),
        ],
        4,
        12,
        0x1111,
    );
}

#[test]
fn diff_mem_store_io() {
    run_family(
        "store_io",
        &[
            ("storerb", "{ memb(r4+#1) = r5 }"),
            ("storerh", "{ memh(r4+#2) = r5 }"),
            ("storeri", "{ memw(r4+#4) = r5 }"),
            ("storerd", "{ memd(r4+#8) = r5:4 }"),
            ("storerb0", "{ memb(r4+#0) = r5 }"),
            ("storeri0", "{ memw(r4+#0) = r5 }"),
        ],
        4,
        12,
        0x2222,
    );
}

#[test]
fn diff_mem_pred() {
    // Predicated loads/stores (p0 drives whether the access happens). The store
    // src is r5; predicate p0 comes from the random input state.
    run_family(
        "mem_pred",
        &[
            ("ploadrit", "{ if (p0) r0 = memw(r4+#0) }"),
            ("ploadrif", "{ if (!p0) r0 = memw(r4+#0) }"),
            ("ploadrbt", "{ if (p0) r0 = memb(r4+#0) }"),
            ("pstorerit", "{ if (p0) memw(r4+#0) = r5 }"),
            ("pstorerif", "{ if (!p0) memw(r4+#0) = r5 }"),
            ("pstorerbt", "{ if (p0) memb(r4+#0) = r5 }"),
        ],
        4,
        16,
        0x4444,
    );
}

#[test]
fn diff_mem_absolute() {
    // Absolute addressing: `memX(##addr)` (a GP-form load/store with a constant
    // extender; the extended immediate is the full byte address, GP unused).
    // The address is baked into the asm at the (runtime) arena location.
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            return oracle_wire::unavailable("[hexagon_mem_diff] absolute: toolchain unavailable");
        }
    };
    // Word-aligned target within the arena.
    let waddr = arena_addr + 16;
    let baddr = arena_addr + 5;
    let asms = vec![
        format!("{{ r0 = memw(##0x{waddr:x}) }}"),
        format!("{{ r0 = memb(##0x{baddr:x}) }}"),
        format!("{{ r0 = memub(##0x{baddr:x}) }}"),
        format!("{{ memw(##0x{waddr:x}) = r5 }}"),
        format!("{{ memb(##0x{baddr:x}) = r5 }}"),
    ];
    let labels = ["loadw", "loadb", "loadub", "storew", "storeb"];
    let words_per =
        assemble(&asms).unwrap_or_else(|| panic!("[hexagon_mem_diff] absolute: assembly failed"));
    let mut rng = Rng::new(0x9b9b);
    let mut batch = Vec::new();
    let mut lbl = Vec::new();
    for (i, words) in words_per.iter().enumerate() {
        for _ in 0..12 {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            lbl.push(labels[i]);
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    let outs = run_oracle(&bin, &batch);
    let mut mismatches = Vec::new();
    for (i, c) in batch.iter().enumerate() {
        let rax = match run_rax(&c.words, c, arena_addr) {
            Some(r) => r,
            None => {
                mismatches.push(format!("[{}] rax rejected", lbl[i]));
                continue;
            }
        };
        let mut diffs = Vec::new();
        for r in 0..NREG {
            if rax.st[r] != outs[i].st[r] {
                diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.st[r], outs[i].st[r]));
            }
        }
        if rax.arena != outs[i].arena {
            let j = (0..ARENA)
                .find(|&j| rax.arena[j] != outs[i].arena[j])
                .unwrap();
            diffs.push(format!(
                "arena[{j}]:rax={:#x},hw={:#x}",
                rax.arena[j], outs[i].arena[j]
            ));
        }
        if !diffs.is_empty() {
            mismatches.push(format!("[{}] {}", lbl[i], diffs.join(" ")));
        }
    }
    if !mismatches.is_empty() {
        eprintln!("\n==== absolute: {} mismatches ====", mismatches.len());
        for m in mismatches.iter().take(20) {
            eprintln!("  {m}");
        }
        panic!("absolute: {} divergences vs oracle", mismatches.len());
    }
}

#[test]
fn diff_mem_gp() {
    // GP-relative loads/stores: the address base is the GP control register.
    run_family(
        "mem_gp",
        &[
            ("loadrigp", "{ r0 = memw(gp+#4) }"),
            ("loadrbgp", "{ r0 = memb(gp+#1) }"),
            ("loadrubgp", "{ r0 = memub(gp+#1) }"),
            ("loadrhgp", "{ r0 = memh(gp+#2) }"),
            ("loadrdgp", "{ r1:0 = memd(gp+#8) }"),
            ("storerigp", "{ memw(gp+#4) = r5 }"),
            ("storerbgp", "{ memb(gp+#1) = r5 }"),
            ("storerdgp", "{ memd(gp+#8) = r5:4 }"),
        ],
        BASE_GP,
        12,
        0x6767,
    );
}

#[test]
fn diff_mem_newvalue() {
    // New-value stores: a producer writes r5 in the same packet; the store
    // commits that *new* value (resolved via the Nt8 producer selector). Base r4.
    run_family(
        "mem_newvalue",
        &[
            ("storerbnew", "{ r5 = add(r2,r3); memb(r4+#0) = r5.new }"),
            ("storerhnew", "{ r5 = add(r2,r3); memh(r4+#2) = r5.new }"),
            ("storerinew", "{ r5 = add(r2,r3); memw(r4+#4) = r5.new }"),
            (
                "storerinew_xor",
                "{ r5 = xor(r2,r3); memw(r4+#0) = r5.new }",
            ),
            // Two producers before the store; Nt8 selects the right one (r5).
            (
                "storerinew_2prod",
                "{ r6 = and(r2,r3); r5 = or(r2,r3); memw(r4+#0) = r5.new }",
            ),
        ],
        4,
        16,
        0x5a5a,
    );
}

#[test]
fn diff_mem_new_value_instruction_distance() {
    run_custom(
        "mem_new_distance",
        &[
            ("load_data", "{ r4 = memw(r1++#4); memw(r2) = r4.new }"),
            (
                "predicate_gap",
                "{ r4 = add(r3,#1); p0 = cmp.eq(r5,#0); memw(r2) = r4.new }",
            ),
            (
                "conditional_gap",
                "{ r4 = add(r3,#1); if (p0) r5 = #2; memw(r2) = r4.new }",
            ),
            (
                "max_distance",
                "{ r4 = add(r3,#1); p0 = cmp.eq(r5,#0); p1 = cmp.eq(r6,#0); memw(r2) = r4.new }",
            ),
            ("extender", "{ r4 = add(r3,#1); memw(r2+##8) = r4.new }"),
        ],
        24,
        0xd15a,
        |_, arena, st, _| {
            st[1] = arena;
            st[2] = arena + 16;
        },
    );
}

#[test]
fn diff_mem_memop() {
    // Read-modify-write memops. Base is r4, register source is r5.
    run_family(
        "mem_memop",
        &[
            ("addw", "{ memw(r4+#0) += r5 }"),
            ("subw", "{ memw(r4+#4) -= r5 }"),
            ("andw", "{ memw(r4+#0) &= r5 }"),
            ("orw", "{ memw(r4+#0) |= r5 }"),
            ("addh", "{ memh(r4+#2) += r5 }"),
            ("addb", "{ memb(r4+#1) += r5 }"),
            ("iaddw", "{ memw(r4+#8) += #5 }"),
            ("isubw", "{ memw(r4+#8) -= #5 }"),
            ("setbitw", "{ memw(r4+#0) = setbit(#3) }"),
            ("clrbitw", "{ memw(r4+#0) = clrbit(#17) }"),
            ("setbitb", "{ memb(r4+#0) = setbit(#2) }"),
        ],
        4,
        12,
        0x8989,
    );
}

#[test]
fn diff_mem_load_pi() {
    // post-increment: base in r4 is updated; src/dst register also changes.
    run_family(
        "load_pi",
        &[
            ("loadrb_pi", "{ r0 = memb(r4++#1) }"),
            ("loadri_pi", "{ r0 = memw(r4++#4) }"),
            ("loadrd_pi", "{ r1:0 = memd(r4++#8) }"),
            // Additional immediate post-increment widths and signs.
            ("loadrub_pi", "{ r0 = memub(r4++#1) }"),
            ("loadrh_pi", "{ r0 = memh(r4++#2) }"),
            ("loadruh_pi", "{ r0 = memuh(r4++#2) }"),
            ("loadrb_pin", "{ r0 = memb(r4++#-1) }"),
            ("loadri_pin", "{ r0 = memw(r4++#-4) }"),
        ],
        4,
        12,
        0x3333,
    );
}

#[test]
fn diff_mem_store_pi() {
    // Immediate post-increment stores: base r4 advances; source is r5/r5:4.
    run_family(
        "store_pi",
        &[
            ("storerb_pi", "{ memb(r4++#1) = r5 }"),
            ("storerh_pi", "{ memh(r4++#2) = r5 }"),
            ("storeri_pi", "{ memw(r4++#4) = r5 }"),
            ("storerd_pi", "{ memd(r4++#8) = r5:4 }"),
            ("storerb_pin", "{ memb(r4++#-1) = r5 }"),
            ("storeri_pin", "{ memw(r4++#-8) = r5 }"),
        ],
        4,
        12,
        0x3a3a,
    );
}

/// Fully-specified differential case: `build` populates the entire input
/// HexState (base register, M0/M1, CS0/CS1, etc.) and the arena. Both the
/// oracle and rax run from this exact state, then all GPRs / USR / preds / M /
/// CS / arena are compared. This is needed for circular and bit-reverse
/// addressing, where the base register, the modifier register, and the
/// circular-start register must be set up so the effective address lands
/// inside the 256-byte arena.
fn run_custom<F>(name: &str, cases: &[(&str, &str)], n: usize, seed: u64, build: F)
where
    F: Fn(&mut Rng, u32, &mut [u32; ST_WORDS], &mut [u8; ARENA]),
{
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            return oracle_wire::unavailable(&format!(
                "[hexagon_mem_diff] {name}: toolchain unavailable"
            ));
        }
    };
    let asms: Vec<String> = cases.iter().map(|(_, a)| a.to_string()).collect();
    let words_per =
        assemble(&asms).unwrap_or_else(|| panic!("[hexagon_mem_diff] {name}: assembly failed"));
    let mut rng = Rng::new(seed);
    let mut labels = Vec::new();
    let mut batch = Vec::new();
    for ((label, _), words) in cases.iter().zip(words_per.iter()) {
        for _ in 0..n {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            st[I_USR] = 0;
            // Seed each predicate P0..P3 independently 0x00 / 0xff so predicated
            // (`if (Pv)` / `if (!Pv)`) stores exercise both the store and the
            // cancel path. Non-predicated cases ignore this and are unaffected.
            let mut pred = 0u32;
            for k in 0..4 {
                if rng.next() & 1 == 1 {
                    pred |= 0xffu32 << (8 * k);
                }
            }
            st[I_PRED] = pred;
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            build(&mut rng, arena_addr, &mut st, &mut arena);
            labels.push(*label);
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    let outs = run_oracle(&bin, &batch);
    let mut mismatches = Vec::new();
    for (i, c) in batch.iter().enumerate() {
        let rax = match run_rax(&c.words, c, arena_addr) {
            Some(r) => r,
            None => {
                mismatches.push(format!("[{}] rax rejected", labels[i]));
                continue;
            }
        };
        let mut diffs = Vec::new();
        for r in 0..NREG {
            if rax.st[r] != outs[i].st[r] {
                diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.st[r], outs[i].st[r]));
            }
        }
        if rax.st[I_USR] != outs[i].st[I_USR] {
            diffs.push(format!(
                "USR:rax={:#x},hw={:#x}",
                rax.st[I_USR], outs[i].st[I_USR]
            ));
        }
        if rax.st[I_PRED] != outs[i].st[I_PRED] {
            diffs.push(format!(
                "P:rax={:#x},hw={:#x}",
                rax.st[I_PRED], outs[i].st[I_PRED]
            ));
        }
        if rax.arena != outs[i].arena {
            let j = (0..ARENA)
                .find(|&j| rax.arena[j] != outs[i].arena[j])
                .unwrap();
            diffs.push(format!(
                "arena[{j}]:rax={:#x},hw={:#x}",
                rax.arena[j], outs[i].arena[j]
            ));
        }
        if !diffs.is_empty() {
            mismatches.push(format!("[{}] {}", labels[i], diffs.join(" ")));
        }
    }
    if !mismatches.is_empty() {
        eprintln!("\n==== {name}: {} mismatches ====", mismatches.len());
        for m in mismatches.iter().take(25) {
            eprintln!("  {m}");
        }
        panic!("{name}: {} memory divergences vs oracle", mismatches.len());
    }
}

#[test]
fn diff_mem_load_pr() {
    // `memX(Rx++Mu)` register post-increment. Base r4 starts inside the arena;
    // the M register is a small increment so the access stays mapped.
    let bodies = &[
        ("loadrb_pr", "{ r0 = memb(r4++m0) }"),
        ("loadrub_pr", "{ r0 = memub(r4++m1) }"),
        ("loadrh_pr", "{ r0 = memh(r4++m0) }"),
        ("loadruh_pr", "{ r0 = memuh(r4++m1) }"),
        ("loadri_pr", "{ r0 = memw(r4++m0) }"),
        ("loadrd_pr", "{ r1:0 = memd(r4++m1) }"),
    ];
    run_custom("load_pr", bodies, 12, 0x7001, |rng, arena, st, _| {
        st[4] = arena + BASE_OFF;
        // M0/M1 hold raw byte increments in a small signed range.
        let m0 = (rng.next() % 33) as i32 - 16;
        let m1 = (rng.next() % 33) as i32 - 16;
        st[I_M0] = m0 as u32;
        st[I_M1] = m1 as u32;
    });
}

#[test]
fn diff_mem_store_pr() {
    let bodies = &[
        ("storerb_pr", "{ memb(r4++m0) = r5 }"),
        ("storerh_pr", "{ memh(r4++m1) = r5 }"),
        ("storeri_pr", "{ memw(r4++m0) = r5 }"),
        ("storerd_pr", "{ memd(r4++m1) = r5:4 }"),
    ];
    run_custom("store_pr", bodies, 12, 0x7002, |rng, arena, st, _| {
        st[4] = arena + BASE_OFF;
        st[I_M0] = ((rng.next() % 33) as i32 - 16) as u32;
        st[I_M1] = ((rng.next() % 33) as i32 - 16) as u32;
    });
}

// Use only for instructions with the same specified behavior across all
// ten selectors. QEMU linux-user starts at V66.
fn common_memory_profiles() -> [(&'static str, &'static [HexagonIsa]); 4] {
    use HexagonIsa::*;
    [
        ("v66", &[V4, V5, V55, V60, V62, V65, V66]),
        ("v67", &[V67]),
        ("v68", &[V68]),
        ("v69", &[V69]),
    ]
}

#[test]
fn diff_mem_dczeroa() {
    let Some((bin, base)) = oracle_mem() else {
        return oracle_wire::unavailable("[hexagon_mem_diff] dczeroa requires QEMU");
    };
    // V69 PRM §5.10.5 requires 32-byte alignment. g_arena itself is
    // only guaranteed to be 16-byte aligned. Test every complete line
    // with an independent expectation and packet-old Rs.
    let packets = assemble(&["{ dczeroa(r4) }".into(), "{ r4=#1; dczeroa(r4) }".into()])
        .expect("assemble dczeroa");
    assert_eq!(packets.len(), 2);
    let mut batch = Vec::new();
    for words in packets {
        for address in (base.next_multiple_of(32)..=base + ARENA as u32 - 32).step_by(32) {
            let mut st = [0; ST_WORDS];
            st[4] = address;
            st[I_PRED] = 0xff81_7e00;
            st[I_USR] = 0x21;
            batch.push(Case {
                words: words.clone(),
                st,
                arena: std::array::from_fn(|i| (i as u8).wrapping_mul(37) | 1),
            });
        }
    }
    assert!(batch.len() >= 14);
    for (cpu, revisions) in common_memory_profiles() {
        let replies = run_oracle_cpu(&bin, &batch, cpu);
        for (case, expected) in batch.iter().zip(&replies) {
            let mut bytes = case.arena;
            let start = (case.st[4] - base) as usize;
            bytes[start..start + 32].fill(0);
            let mut st = case.st;
            if case.words.len() == 2 {
                st[4] = 1;
            }
            assert_eq!(expected.arena, bytes);
            assert_eq!(expected.st[..=I_USR], st[..=I_USR]);
            for &isa in revisions {
                let label = format!("{isa:?} vs {cpu}: dczeroa at {:#x}", case.st[4]);
                let direct = run_rax_isa(&case.words, case, base, isa)
                    .unwrap_or_else(|| panic!("rejected {label}"));
                assert_eq!(direct.st[..=I_USR], st[..=I_USR], "{label}");
                assert_eq!(direct.arena, bytes, "{label}");
                memory_extended::check_lifted_isa(case, expected, base, &label, isa);
            }
        }
    }
}

/// Bit-reverse the low 16 bits of `v` (matches `fbrev`/`fEA_BREVR`).
fn brev16(v: u32) -> u32 {
    let low = (v & 0xffff) as u16;
    (v & 0xffff_0000) | (low.reverse_bits() as u32)
}

#[test]
fn diff_mem_load_pbr() {
    // `memX(Rx++Mu:brev)` bit-reverse post-increment. The effective address is
    // brev(Rx); we pick Rx so brev(Rx) lands word-aligned inside the arena.
    let bodies = &[
        ("loadrb_pbr", "{ r0 = memb(r4++m0:brev) }"),
        ("loadrub_pbr", "{ r0 = memub(r4++m1:brev) }"),
        ("loadrh_pbr", "{ r0 = memh(r4++m0:brev) }"),
        ("loadruh_pbr", "{ r0 = memuh(r4++m1:brev) }"),
        ("loadri_pbr", "{ r0 = memw(r4++m0:brev) }"),
        ("loadrd_pbr", "{ r1:0 = memd(r4++m1:brev) }"),
    ];
    run_custom("load_pbr", bodies, 16, 0x7003, |rng, arena, st, _| {
        // Choose a doubleword-aligned target in [arena, arena+248] so that all
        // widths (including memd) stay mapped; then set Rx = brev(target) so
        // brev(Rx) == target. brev is an involution on the low 16 bits as long
        // as the high 16 bits of target match the arena's high half.
        let off = ((rng.next() % 31) * 8) as u32; // 0,8,..,240
        let target = arena + off;
        st[4] = brev16(target);
        st[I_M0] = ((rng.next() % 9) as i32 - 4) as u32;
        st[I_M1] = ((rng.next() % 9) as i32 - 4) as u32;
    });
}

#[test]
fn diff_mem_store_pbr() {
    let bodies = &[
        ("storerb_pbr", "{ memb(r4++m0:brev) = r5 }"),
        ("storerh_pbr", "{ memh(r4++m1:brev) = r5 }"),
        ("storeri_pbr", "{ memw(r4++m0:brev) = r5 }"),
        ("storerd_pbr", "{ memd(r4++m1:brev) = r5:4 }"),
    ];
    run_custom("store_pbr", bodies, 16, 0x7004, |rng, arena, st, _| {
        let off = ((rng.next() % 31) * 8) as u32;
        st[4] = brev16(arena + off);
        st[I_M0] = ((rng.next() % 9) as i32 - 4) as u32;
        st[I_M1] = ((rng.next() % 9) as i32 - 4) as u32;
    });
}

/// Build a modifier register value for circular addressing: K==0 and the buffer
/// `length` in bits 0..16 (the simple, well-defined wrap case).
fn circ_m(length: u32) -> u32 {
    length & 0x0001_ffff
}

#[test]
fn diff_mem_load_pci() {
    // `memX(Rx++#s4:N:circ(Mu))` circular post-increment by immediate.
    // Buffer base = CSx = arena; M holds K=0 + a length that keeps the buffer
    // (and all accessed widths) inside the arena. Rx starts at the base.
    let bodies = &[
        ("loadrb_pci", "{ r0 = memb(r4++#1:circ(m0)) }"),
        ("loadrub_pci", "{ r0 = memub(r4++#1:circ(m1)) }"),
        ("loadrh_pci", "{ r0 = memh(r4++#2:circ(m0)) }"),
        ("loadruh_pci", "{ r0 = memuh(r4++#2:circ(m1)) }"),
        ("loadri_pci", "{ r0 = memw(r4++#4:circ(m0)) }"),
        ("loadrd_pci", "{ r1:0 = memd(r4++#8:circ(m1)) }"),
        ("loadri_pcin", "{ r0 = memw(r4++#-4:circ(m0)) }"),
    ];
    run_custom("load_pci", bodies, 16, 0x7005, |rng, arena, st, _| {
        // Buffer length: multiple of 8 in [16, 128] (>=4, keeps memd in range).
        let length = 16 + ((rng.next() % 15) * 8) as u32;
        let base = arena; // CS0/CS1 base; Rx starts at the base (in-buffer).
        st[4] = base;
        st[I_CS0] = base;
        st[I_CS1] = base;
        st[I_M0] = circ_m(length);
        st[I_M1] = circ_m(length);
    });
}

#[test]
fn diff_mem_store_pci() {
    let bodies = &[
        ("storerb_pci", "{ memb(r4++#1:circ(m0)) = r5 }"),
        ("storerh_pci", "{ memh(r4++#2:circ(m1)) = r5 }"),
        ("storeri_pci", "{ memw(r4++#4:circ(m0)) = r5 }"),
        ("storerd_pci", "{ memd(r4++#8:circ(m1)) = r5:4 }"),
        ("storeri_pcin", "{ memw(r4++#-4:circ(m0)) = r5 }"),
    ];
    run_custom("store_pci", bodies, 16, 0x7006, |rng, arena, st, _| {
        let length = 16 + ((rng.next() % 15) * 8) as u32;
        st[4] = arena;
        st[I_CS0] = arena;
        st[I_CS1] = arena;
        st[I_M0] = circ_m(length);
        st[I_M1] = circ_m(length);
    });
}

#[test]
fn diff_mem_load_pci_midbuffer() {
    // Same, but Rx starts partway into the buffer and the increment can carry
    // it past the end (exercising the wrap), and CS base is offset within the
    // arena so wrap math differs from the access base.
    let bodies = &[
        ("loadri_pci_w", "{ r0 = memw(r4++#4:circ(m0)) }"),
        ("loadrb_pci_w", "{ r0 = memb(r4++#3:circ(m1)) }"),
        ("loadrh_pci_w", "{ r0 = memh(r4++#-2:circ(m0)) }"),
    ];
    run_custom("load_pci_mid", bodies, 24, 0x7007, |rng, arena, st, _| {
        // CS base offset 0..64 within the arena; length keeps buffer in arena.
        let cs_off = ((rng.next() % 9) * 4) as u32; // 0..32
        let length = 16 + ((rng.next() % 13) * 4) as u32; // 16..64, mult of 4
        let base = arena + cs_off;
        // Rx anywhere within [base, base+length-4] (word-aligned, leaves a word).
        let words = (length / 4).max(1);
        let rx_off = (rng.next() % words as u64) as u32 * 4;
        st[4] = base + rx_off;
        st[I_CS0] = base;
        st[I_CS1] = base;
        st[I_M0] = circ_m(length);
        st[I_M1] = circ_m(length);
    });
}

#[test]
fn diff_mem_load_pcr() {
    // `memX(Rx++I:circ(Mu))` circular post-increment by the M register's I
    // field. I is an 11-bit signed value packed in M bits {27..24, 23..17}.
    let bodies = &[
        ("loadrb_pcr", "{ r0 = memb(r4++I:circ(m0)) }"),
        ("loadrh_pcr", "{ r0 = memh(r4++I:circ(m1)) }"),
        ("loadri_pcr", "{ r0 = memw(r4++I:circ(m0)) }"),
        ("loadrd_pcr", "{ r1:0 = memd(r4++I:circ(m1)) }"),
    ];
    run_custom("load_pcr", bodies, 20, 0x7008, |rng, arena, st, _| {
        let length = 32 + ((rng.next() % 13) * 8) as u32; // 32..128, mult of 8
        // I field: small signed element increment in [-2, 2].
        let i_field = ((rng.next() % 5) as i32 - 2) as u32 & 0x7ff;
        let m = circ_m(length) | (((i_field >> 7) & 0xf) << 28) | ((i_field & 0x7f) << 17);
        st[4] = arena;
        st[I_CS0] = arena;
        st[I_CS1] = arena;
        st[I_M0] = m;
        st[I_M1] = m;
    });
}

#[test]
fn diff_mem_store_pcr() {
    let bodies = &[
        ("storerb_pcr", "{ memb(r4++I:circ(m0)) = r5 }"),
        ("storerh_pcr", "{ memh(r4++I:circ(m1)) = r5 }"),
        ("storeri_pcr", "{ memw(r4++I:circ(m0)) = r5 }"),
        ("storerd_pcr", "{ memd(r4++I:circ(m1)) = r5:4 }"),
    ];
    run_custom("store_pcr", bodies, 20, 0x7009, |rng, arena, st, _| {
        let length = 32 + ((rng.next() % 13) * 8) as u32;
        let i_field = ((rng.next() % 5) as i32 - 2) as u32 & 0x7ff;
        let m = circ_m(length) | (((i_field >> 7) & 0xf) << 28) | ((i_field & 0x7f) << 17);
        st[4] = arena;
        st[I_CS0] = arena;
        st[I_CS1] = arena;
        st[I_M0] = m;
        st[I_M1] = m;
    });
}

#[test]
fn diff_mem_newvalue_pi() {
    // New-value stores with immediate / register / circular / brev
    // post-increment. A producer writes r5 in the same packet; the store
    // commits the new value while the base register also advances.
    let bodies = &[
        (
            "storerinew_pi",
            "{ r5 = add(r2,r3); memw(r4++#4) = r5.new }",
        ),
        (
            "storerbnew_pi",
            "{ r5 = add(r2,r3); memb(r4++#1) = r5.new }",
        ),
        (
            "storerhnew_pi",
            "{ r5 = add(r2,r3); memh(r4++#2) = r5.new }",
        ),
    ];
    run_custom("newvalue_pi", bodies, 12, 0x700a, |_, arena, st, _| {
        st[4] = arena + BASE_OFF;
    });
}

#[test]
fn diff_mem_newvalue_pr() {
    let bodies = &[
        (
            "storerinew_pr",
            "{ r5 = add(r2,r3); memw(r4++m0) = r5.new }",
        ),
        ("storerbnew_pr", "{ r5 = or(r2,r3); memb(r4++m1) = r5.new }"),
        (
            "storerhnew_pr",
            "{ r5 = xor(r2,r3); memh(r4++m0) = r5.new }",
        ),
    ];
    run_custom("newvalue_pr", bodies, 12, 0x700b, |rng, arena, st, _| {
        st[4] = arena + BASE_OFF;
        st[I_M0] = ((rng.next() % 17) as i32 - 8) as u32;
        st[I_M1] = ((rng.next() % 17) as i32 - 8) as u32;
    });
}

#[test]
fn diff_mem_newvalue_pci() {
    let bodies = &[
        (
            "storerinew_pci",
            "{ r5 = add(r2,r3); memw(r4++#4:circ(m0)) = r5.new }",
        ),
        (
            "storerbnew_pci",
            "{ r5 = or(r2,r3); memb(r4++#1:circ(m1)) = r5.new }",
        ),
        (
            "storerhnew_pci",
            "{ r5 = xor(r2,r3); memh(r4++#2:circ(m0)) = r5.new }",
        ),
    ];
    run_custom("newvalue_pci", bodies, 12, 0x700c, |rng, arena, st, _| {
        let length = 16 + ((rng.next() % 15) * 8) as u32;
        st[4] = arena;
        st[I_CS0] = arena;
        st[I_CS1] = arena;
        st[I_M0] = circ_m(length);
        st[I_M1] = circ_m(length);
    });
}

#[test]
fn diff_mem_pred_newvalue() {
    // Predicated new-value stores (`if (p0) memX(Rs+#u) = Rt.new`). p0 comes
    // from the random state; the producer writes r5 first.
    run_family(
        "pred_newvalue",
        &[
            (
                "pstorerinewt",
                "{ r5 = add(r2,r3); if (p0) memw(r4+#0) = r5.new }",
            ),
            (
                "pstorerinewf",
                "{ r5 = add(r2,r3); if (!p0) memw(r4+#4) = r5.new }",
            ),
            (
                "pstorerbnewt",
                "{ r5 = add(r2,r3); if (p0) memb(r4+#1) = r5.new }",
            ),
            (
                "pstorerbnewf",
                "{ r5 = or(r2,r3); if (!p0) memb(r4+#1) = r5.new }",
            ),
            (
                "pstorerhnewt",
                "{ r5 = xor(r2,r3); if (p0) memh(r4+#2) = r5.new }",
            ),
            (
                "pstorerhnewf",
                "{ r5 = and(r2,r3); if (!p0) memh(r4+#2) = r5.new }",
            ),
        ],
        4,
        16,
        0x700d,
    );
}

#[test]
fn diff_storeir() {
    // Store-immediate (`S4_storeir<W>[cond]_io`): a sign-extended #s6 is written
    // to mem[Rs+#u]. Unconditional and predicated (t/f/tnew/fnew) forms; the
    // value is exercised across positive, negative, and zero #s6. p0 drives the
    // predicated cases. Producers seed p0.new for the *new* forms.
    run_family(
        "storeir",
        &[
            // Unconditional store-immediate, all widths + signed values.
            ("storeirb", "{ memb(r4+#0) = #5 }"),
            ("storeirb_neg", "{ memb(r4+#1) = #-5 }"),
            ("storeirh", "{ memh(r4+#2) = #17 }"),
            ("storeirh_neg", "{ memh(r4+#2) = #-1 }"),
            ("storeiri", "{ memw(r4+#4) = #31 }"),
            ("storeiri_neg", "{ memw(r4+#8) = #-32 }"),
            // Predicated (plain Pv).
            ("storeirbt", "{ if (p0) memb(r4+#0) = #7 }"),
            ("storeirbf", "{ if (!p0) memb(r4+#1) = #-7 }"),
            ("storeirht", "{ if (p0) memh(r4+#2) = #21 }"),
            ("storeirhf", "{ if (!p0) memh(r4+#2) = #-21 }"),
            ("storeirit", "{ if (p0) memw(r4+#4) = #9 }"),
            ("storeirif", "{ if (!p0) memw(r4+#8) = #-9 }"),
            // Predicated with Pv.new (the producer sets p0 in-packet).
            (
                "storeirbtnew",
                "{ p0 = cmp.eq(r2,r2); if (p0.new) memb(r4+#0) = #3 }",
            ),
            (
                "storeirbfnew",
                "{ p0 = cmp.eq(r2,r3); if (!p0.new) memb(r4+#1) = #-3 }",
            ),
            (
                "storeirhtnew",
                "{ p0 = cmp.gt(r2,r3); if (p0.new) memh(r4+#2) = #13 }",
            ),
            (
                "storeiritnew",
                "{ p0 = cmp.eq(r2,r3); if (p0.new) memw(r4+#4) = #25 }",
            ),
            (
                "storeirifnew",
                "{ p0 = cmp.eq(r2,r2); if (!p0.new) memw(r4+#8) = #-25 }",
            ),
        ],
        4,
        16,
        0x710a,
    );
}

#[test]
fn diff_pred_store_pi() {
    // Predicated immediate post-increment stores (`if (Pv[.new]) memX(Rx++#s4:N)
    // = Rt[.h]`). A not-taken store must perform NO post-increment (full cancel),
    // so r4 must match the oracle whether or not the store happened. Covers all
    // widths, t/f/tnew/fnew, storerf high-half, and new-value forms.
    let bodies = &[
        // Plain predicate (Pv) register-source stores.
        ("pstorerbt_pi", "{ if (p0) memb(r4++#1) = r5 }"),
        ("pstorerbf_pi", "{ if (!p0) memb(r4++#1) = r5 }"),
        ("pstorerht_pi", "{ if (p0) memh(r4++#2) = r5 }"),
        ("pstorerhf_pi", "{ if (!p0) memh(r4++#2) = r5 }"),
        ("pstorerit_pi", "{ if (p0) memw(r4++#4) = r5 }"),
        ("pstorerif_pi", "{ if (!p0) memw(r4++#4) = r5 }"),
        ("pstorerdt_pi", "{ if (p0) memd(r4++#8) = r5:4 }"),
        ("pstorerdf_pi", "{ if (!p0) memd(r4++#8) = r5:4 }"),
        // storerf (high half) post-increment.
        ("pstorerft_pi", "{ if (p0) memh(r4++#2) = r5.h }"),
        ("pstorerff_pi", "{ if (!p0) memh(r4++#2) = r5.h }"),
        // .new predicate (the producer sets p1 in-packet).
        (
            "pstorerbtnew_pi",
            "{ p1 = cmp.eq(r2,r2); if (p1.new) memb(r4++#1) = r5 }",
        ),
        (
            "pstorerbfnew_pi",
            "{ p1 = cmp.eq(r2,r3); if (!p1.new) memb(r4++#1) = r5 }",
        ),
        (
            "pstoreritnew_pi",
            "{ p1 = cmp.eq(r2,r2); if (p1.new) memw(r4++#4) = r5 }",
        ),
        (
            "pstorerftnew_pi",
            "{ p1 = cmp.gt(r2,r3); if (p1.new) memh(r4++#2) = r5.h }",
        ),
        // New-value post-increment, plain + dot-new predicate.
        (
            "pstorerbnewt_pi",
            "{ r5 = add(r2,r3); if (p0) memb(r4++#1) = r5.new }",
        ),
        (
            "pstorerbnewf_pi",
            "{ r5 = or(r2,r3); if (!p0) memb(r4++#1) = r5.new }",
        ),
        (
            "pstorerinewt_pi",
            "{ r5 = add(r2,r3); if (p0) memw(r4++#4) = r5.new }",
        ),
        (
            "pstorerhnewtnew_pi",
            "{ p1 = cmp.eq(r2,r2); r5 = add(r2,r3); if (p1.new) memh(r4++#2) = r5.new }",
        ),
        (
            "pstorerhnewfnew_pi",
            "{ p1 = cmp.eq(r2,r3); r5 = add(r2,r3); if (!p1.new) memh(r4++#2) = r5.new }",
        ),
    ];
    run_custom("pred_store_pi", bodies, 16, 0x710b, |_, arena, st, _| {
        st[4] = arena + BASE_OFF;
    });
}

#[test]
fn diff_pred_store_rr() {
    // Predicated register-offset stores (`if (Pv[.new]) memX(Rs+Ru<<#u2)=Rt[.h]`,
    // S4_pstorer*_rr). Base r4 = arena; index r6 is a small in-range element
    // offset; the shift is the access size. Covers all widths, t/f/tnew/fnew,
    // storerf, and new-value forms.
    let bodies = &[
        ("pstorerbt_rr", "{ if (p0) memb(r4+r6<<#0) = r5 }"),
        ("pstorerbf_rr", "{ if (!p0) memb(r4+r6<<#1) = r5 }"),
        ("pstorerht_rr", "{ if (p0) memh(r4+r6<<#1) = r5 }"),
        ("pstorerhf_rr", "{ if (!p0) memh(r4+r6<<#1) = r5 }"),
        ("pstorerit_rr", "{ if (p0) memw(r4+r6<<#2) = r5 }"),
        ("pstorerif_rr", "{ if (!p0) memw(r4+r6<<#2) = r5 }"),
        ("pstorerdt_rr", "{ if (p0) memd(r4+r6<<#3) = r5:4 }"),
        ("pstorerdf_rr", "{ if (!p0) memd(r4+r6<<#3) = r5:4 }"),
        ("pstorerft_rr", "{ if (p0) memh(r4+r6<<#1) = r5.h }"),
        ("pstorerff_rr", "{ if (!p0) memh(r4+r6<<#1) = r5.h }"),
        (
            "pstorerbtnew_rr",
            "{ p1 = cmp.eq(r2,r2); if (p1.new) memb(r4+r6<<#0) = r5 }",
        ),
        (
            "pstorerifnew_rr",
            "{ p1 = cmp.eq(r2,r3); if (!p1.new) memw(r4+r6<<#2) = r5 }",
        ),
        (
            "pstorerbnewt_rr",
            "{ r5 = add(r2,r3); if (p0) memb(r4+r6<<#0) = r5.new }",
        ),
        (
            "pstorerinewt_rr",
            "{ r5 = add(r2,r3); if (p0) memw(r4+r6<<#2) = r5.new }",
        ),
        (
            "pstorerhnewfnew_rr",
            "{ p1 = cmp.eq(r2,r3); r5 = add(r2,r3); if (!p1.new) memh(r4+r6<<#1) = r5.new }",
        ),
    ];
    run_custom("pred_store_rr", bodies, 16, 0x710c, |rng, arena, st, _| {
        st[4] = arena; // base at arena start
        // Index in [0, 7] elements; with shift<=3 (memd) this stays <= 56 bytes,
        // well inside the 256-byte arena.
        st[6] = (rng.next() % 8) as u32;
    });
}

#[test]
fn diff_pred_store_abs() {
    // Predicated absolute stores (`if (Pv[.new]) memX(##addr)=Rt[.h]`,
    // S4_pstorer*_abs). The address is a constant-extended literal baked to a
    // (width-aligned) arena slot. p0 drives plain forms; producers set p1.new.
    let (bin, arena_addr) = match oracle_mem() {
        Some(x) => x,
        None => {
            return oracle_wire::unavailable(
                "[hexagon_mem_diff] pred_store_abs: toolchain unavailable",
            );
        }
    };
    let a_b = arena_addr + 5;
    let a_h = arena_addr + 10;
    let a_w = arena_addr + 16;
    let a_d = arena_addr + 24;
    let asms = vec![
        format!("{{ if (p0) memb(##0x{a_b:x}) = r5 }}"),
        format!("{{ if (!p0) memb(##0x{a_b:x}) = r5 }}"),
        format!("{{ if (p0) memh(##0x{a_h:x}) = r5 }}"),
        format!("{{ if (!p0) memh(##0x{a_h:x}) = r5 }}"),
        format!("{{ if (p0) memw(##0x{a_w:x}) = r5 }}"),
        format!("{{ if (!p0) memw(##0x{a_w:x}) = r5 }}"),
        format!("{{ if (p0) memd(##0x{a_d:x}) = r5:4 }}"),
        format!("{{ if (!p0) memd(##0x{a_d:x}) = r5:4 }}"),
        format!("{{ if (p0) memh(##0x{a_h:x}) = r5.h }}"),
        format!("{{ if (!p0) memh(##0x{a_h:x}) = r5.h }}"),
        format!("{{ p1 = cmp.eq(r2,r2); if (p1.new) memb(##0x{a_b:x}) = r5 }}"),
        format!("{{ p1 = cmp.eq(r2,r3); if (!p1.new) memw(##0x{a_w:x}) = r5 }}"),
        format!("{{ r5 = add(r2,r3); if (p0) memb(##0x{a_b:x}) = r5.new }}"),
        format!("{{ r5 = add(r2,r3); if (p0) memw(##0x{a_w:x}) = r5.new }}"),
        format!(
            "{{ p1 = cmp.eq(r2,r3); r5 = add(r2,r3); if (!p1.new) memh(##0x{a_h:x}) = r5.new }}"
        ),
    ];
    let labels = [
        "pstorerbt_abs",
        "pstorerbf_abs",
        "pstorerht_abs",
        "pstorerhf_abs",
        "pstorerit_abs",
        "pstorerif_abs",
        "pstorerdt_abs",
        "pstorerdf_abs",
        "pstorerft_abs",
        "pstorerff_abs",
        "pstorerbtnew_abs",
        "pstorerifnew_abs",
        "pstorerbnewt_abs",
        "pstorerinewt_abs",
        "pstorerhnewfnew_abs",
    ];
    let words_per = assemble(&asms)
        .unwrap_or_else(|| panic!("[hexagon_mem_diff] pred_store_abs: assembly failed"));
    let mut rng = Rng::new(0x710d);
    let mut batch = Vec::new();
    let mut lbl = Vec::new();
    for (i, words) in words_per.iter().enumerate() {
        for _ in 0..16 {
            let mut st = [0u32; ST_WORDS];
            for r in 0..NREG {
                st[r] = rng.next() as u32;
            }
            st[I_USR] = 0;
            let mut pred = 0u32;
            for k in 0..4 {
                if rng.next() & 1 == 1 {
                    pred |= 0xffu32 << (8 * k);
                }
            }
            st[I_PRED] = pred;
            let mut arena = [0u8; ARENA];
            for b in arena.iter_mut() {
                *b = rng.next() as u8;
            }
            lbl.push(labels[i]);
            batch.push(Case {
                words: words.clone(),
                st,
                arena,
            });
        }
    }
    let outs = run_oracle(&bin, &batch);
    let mut mismatches = Vec::new();
    for (i, c) in batch.iter().enumerate() {
        let rax = match run_rax(&c.words, c, arena_addr) {
            Some(r) => r,
            None => {
                mismatches.push(format!("[{}] rax rejected", lbl[i]));
                continue;
            }
        };
        let mut diffs = Vec::new();
        for r in 0..NREG {
            if rax.st[r] != outs[i].st[r] {
                diffs.push(format!("r{r}:rax={:#x},hw={:#x}", rax.st[r], outs[i].st[r]));
            }
        }
        if rax.arena != outs[i].arena {
            let j = (0..ARENA)
                .find(|&j| rax.arena[j] != outs[i].arena[j])
                .unwrap();
            diffs.push(format!(
                "arena[{j}]:rax={:#x},hw={:#x}",
                rax.arena[j], outs[i].arena[j]
            ));
        }
        if !diffs.is_empty() {
            mismatches.push(format!("[{}] {}", lbl[i], diffs.join(" ")));
        }
    }
    if !mismatches.is_empty() {
        eprintln!(
            "\n==== pred_store_abs: {} mismatches ====",
            mismatches.len()
        );
        for m in mismatches.iter().take(25) {
            eprintln!("  {m}");
        }
        panic!("pred_store_abs: {} divergences vs oracle", mismatches.len());
    }
}

#[test]
fn diff_pred_store_io_dotnew() {
    // S4 _io predicated stores whose guarding predicate is `.new` (tnew/fnew),
    // plus the storerf high-half _io forms. The producer sets p0 in-packet.
    run_family(
        "pred_store_io_dotnew",
        &[
            // storerf high-half _io (plain Pv): stores Rt[31:16].
            ("pstorerft_io", "{ if (p0) memh(r4+#2) = r5.h }"),
            ("pstorerff_io", "{ if (!p0) memh(r4+#2) = r5.h }"),
            // S4 _io with Pv.new predicate, register source.
            (
                "pstorerbtnew_io",
                "{ p0 = cmp.eq(r2,r2); if (p0.new) memb(r4+#1) = r5 }",
            ),
            (
                "pstorerbfnew_io",
                "{ p0 = cmp.eq(r2,r3); if (!p0.new) memb(r4+#1) = r5 }",
            ),
            (
                "pstorerhtnew_io",
                "{ p0 = cmp.gt(r2,r3); if (p0.new) memh(r4+#2) = r5 }",
            ),
            (
                "pstoreritnew_io",
                "{ p0 = cmp.eq(r2,r2); if (p0.new) memw(r4+#4) = r5 }",
            ),
            (
                "pstorerdtnew_io",
                "{ p0 = cmp.eq(r2,r2); if (p0.new) memd(r4+#8) = r5:4 }",
            ),
            (
                "pstorerftnew_io",
                "{ p0 = cmp.gt(r2,r3); if (p0.new) memh(r4+#2) = r5.h }",
            ),
            (
                "pstorerffnew_io",
                "{ p0 = cmp.eq(r2,r3); if (!p0.new) memh(r4+#2) = r5.h }",
            ),
            // S4 _io new-value with Pv.new predicate.
            (
                "pstorerbnewtnew_io",
                "{ p0 = cmp.eq(r2,r2); r5 = add(r2,r3); if (p0.new) memb(r4+#1) = r5.new }",
            ),
            (
                "pstorerinewtnew_io",
                "{ p0 = cmp.eq(r2,r2); r5 = add(r2,r3); if (p0.new) memw(r4+#4) = r5.new }",
            ),
            (
                "pstorerhnewfnew_io",
                "{ p0 = cmp.eq(r2,r3); r5 = add(r2,r3); if (!p0.new) memh(r4+#2) = r5.new }",
            ),
        ],
        4,
        16,
        0x710e,
    );
}

#[test]
fn diff_mem_circ_kfield_probe() {
    // Exploratory: K != 0 circular addressing. With K != 0 the wrap window is
    // derived from the *masked pointer* (start = reg & ~mask), so we set the
    // pointer to a mask-aligned address inside the arena and a small length so
    // the access + wrap stays mapped. Confirms bit-exactness vs the oracle.
    let bodies = &[
        ("loadri_pci_k", "{ r0 = memw(r4++#4:circ(m0)) }"),
        ("loadrb_pci_k", "{ r0 = memb(r4++#1:circ(m1)) }"),
    ];
    run_custom("circ_kfield", bodies, 24, 0x70f0, |rng, arena, st, _| {
        let k = 1 + (rng.next() % 3) as u32; // K in {1,2,3}
        let mask: u32 = (1u32 << (k + 2)) - 1;
        // length's low (k+2) bits select the in-window end; keep small.
        let length = ((rng.next() % (mask as u64 + 1)) as u32) & mask;
        // Align the base so start = reg & ~mask lands at a fixed arena slot.
        let slot = (rng.next() % 8) as u32 * 32; // 0,32,..,224 (mask<=31 here)
        let base = (arena + slot) & !mask;
        st[4] = base; // mask-aligned pointer
        st[I_CS0] = base;
        st[I_CS1] = base;
        st[I_M0] = (k << 24) | length;
        st[I_M1] = (k << 24) | length;
    });
}

#[test]
fn diff_pred_load() {
    // Predicated loads (`if ([!]Pv[.new]) Rd=memX(...)`). On a FALSE predicate
    // the load CANCELS: Rd is unchanged AND (for post-increment) the base does
    // NOT advance. p0 / p1 come from the random state; the producer sets p1.new.
    // The harness compares all GPRs (incl. the post-inc base r4), so both the
    // load and the full-cancel paths are verified. Base r4 = arena+BASE_OFF.
    let bodies = &[
        // Post-increment (`_pi`), all widths, t/f/tnew/fnew. CANCEL must leave
        // both Rd (r0) and the base (r4) unchanged.
        ("ploadrbt_pi", "{ if (p0) r0 = memb(r4++#1) }"),
        ("ploadrbf_pi", "{ if (!p0) r0 = memb(r4++#1) }"),
        ("ploadrubt_pi", "{ if (p0) r0 = memub(r4++#1) }"),
        ("ploadrubf_pi", "{ if (!p0) r0 = memub(r4++#1) }"),
        ("ploadrht_pi", "{ if (p0) r0 = memh(r4++#2) }"),
        ("ploadrhf_pi", "{ if (!p0) r0 = memh(r4++#2) }"),
        ("ploadruht_pi", "{ if (p0) r0 = memuh(r4++#2) }"),
        ("ploadruhf_pi", "{ if (!p0) r0 = memuh(r4++#2) }"),
        ("ploadrit_pi", "{ if (p0) r0 = memw(r4++#4) }"),
        ("ploadrif_pi", "{ if (!p0) r0 = memw(r4++#4) }"),
        ("ploadrdt_pi", "{ if (p0) r1:0 = memd(r4++#8) }"),
        ("ploadrdf_pi", "{ if (!p0) r1:0 = memd(r4++#8) }"),
        (
            "ploadrbtnew_pi",
            "{ p1 = cmp.eq(r2,r2); if (p1.new) r0 = memb(r4++#1) }",
        ),
        (
            "ploadrbfnew_pi",
            "{ p1 = cmp.eq(r2,r3); if (!p1.new) r0 = memb(r4++#1) }",
        ),
        (
            "ploadritnew_pi",
            "{ p1 = cmp.eq(r2,r2); if (p1.new) r0 = memw(r4++#4) }",
        ),
        (
            "ploadrdfnew_pi",
            "{ p1 = cmp.eq(r2,r3); if (!p1.new) r1:0 = memd(r4++#8) }",
        ),
        // Register-offset (`_rr`): no post-inc, but Rd cancel still matters.
        ("ploadrbt_rr", "{ if (p0) r0 = memb(r4+r6<<#0) }"),
        ("ploadrubf_rr", "{ if (!p0) r0 = memub(r4+r6<<#0) }"),
        ("ploadrht_rr", "{ if (p0) r0 = memh(r4+r6<<#1) }"),
        ("ploadruhf_rr", "{ if (!p0) r0 = memuh(r4+r6<<#1) }"),
        ("ploadrit_rr", "{ if (p0) r0 = memw(r4+r6<<#2) }"),
        ("ploadrdf_rr", "{ if (!p0) r1:0 = memd(r4+r6<<#3) }"),
        (
            "ploadritnew_rr",
            "{ p1 = cmp.eq(r2,r2); if (p1.new) r0 = memw(r4+r6<<#2) }",
        ),
        (
            "ploadrhfnew_rr",
            "{ p1 = cmp.eq(r2,r3); if (!p1.new) r0 = memh(r4+r6<<#1) }",
        ),
    ];
    run_custom("pred_load", bodies, 16, 0x7201, |rng, arena, st, _| {
        st[4] = arena + BASE_OFF;
        // Small in-range element index for the _rr forms (shift<=3 => <=56B).
        st[6] = (rng.next() % 8) as u32;
    });
}

mod frame_memory;
mod memory_extended;
mod memory_pairs;
