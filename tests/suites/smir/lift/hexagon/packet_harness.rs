//! Memory and control-flow packet comparison helpers.

use super::*;

// ============================================================================
// Memory-aware harness path (Step 1).
//
// The plain run_interp / lift_and_run / lift_family path above never seeds guest
// memory nor compares it afterwards, so load/store correctness was untested. The
// `_mem` variants below mirror those functions but (a) seed a DATA region with the
// SAME random bytes on BOTH sides, (b) force the base register to point at DATA so
// every access lands in-region, and (c) read the DATA region back and compare it
// byte-for-byte (in addition to r/p/usr). Loads are caught by the loaded register
// compare; stores by the memory compare.
// ============================================================================

/// Data region used by the `_mem` harness. Well clear of CODE_ADDR (0x1000) + the
/// few code words + the trap, and below the 0x20000 map end. Accesses use offset 0
/// or small positive multiples of the access size so they stay inside the region.
pub(super) const DATA_ADDR: u32 = 0x8000;
const DATA_LEN: usize = 0x400;

#[derive(Clone, Copy)]
enum MemOutcome {
    Retired,
    DuplicateWrite,
}

/// Reference (interp) side of the `_mem` path: like `run_interp`, but seeds the
/// DATA region with `data` before running and returns the DATA region read back
/// out of guest memory alongside the resulting State.
fn run_interp_mem(
    words: &[u32],
    init: &State,
    data: &[u8],
    outcome: MemOutcome,
) -> Option<(State, Vec<u8>)> {
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x20000)]).ok()?);
    let mut off = CODE_ADDR;
    for &w in words {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(off as u64))
            .ok()?;
        off += 4;
    }
    mem.write_slice(&trap_word().to_le_bytes(), GuestAddress(off as u64))
        .ok()?;
    // Seed the DATA region with the random bytes.
    mem.write_slice(data, GuestAddress(DATA_ADDR as u64)).ok()?;
    let mut regs = HexagonRegisters::default();
    regs.r = init.r;
    regs.p = init.p;
    regs.c[8] = init.usr;
    regs.v = init.v;
    regs.q = init.q;
    // Modifier / circular-start / global-pointer registers, mapped to the
    // interp's control registers (see HexagonVcpu::{modifier,circ_start} and the
    // GP read in resolve_addr): M0=C6, M1=C7, CS0=C12, CS1=C13, GP=C11.
    regs.c[6] = init.m[0];
    regs.c[7] = init.m[1];
    regs.c[12] = init.cs[0];
    regs.c[13] = init.cs[1];
    regs.c[11] = init.gp;
    regs.set_pc(CODE_ADDR);
    let mut vcpu = HexagonVcpu::new(0, mem.clone(), ISA, Endianness::Little);
    vcpu.set_state(&CpuState::hexagon(regs)).ok()?;
    match (outcome, vcpu.run().ok()?) {
        (MemOutcome::Retired, VcpuExit::Shutdown) => {}
        (MemOutcome::DuplicateWrite, VcpuExit::Exception(0x1d)) => {
            assert_eq!(vcpu.current_pc(), CODE_ADDR as u64);
            assert_eq!(vcpu.instruction_count(), 0);
        }
        (_, exit) => panic!("unexpected CPU exit for {words:08x?}: {exit:?}"),
    }
    let regs = match vcpu.get_state().ok()? {
        CpuState::Hexagon(s) => s.regs,
        _ => return None,
    };
    let mut out_data = vec![0u8; DATA_LEN];
    mem.read_slice(&mut out_data, GuestAddress(DATA_ADDR as u64))
        .ok()?;
    Some((
        State {
            r: regs.r,
            p: regs.p,
            usr: regs.c[8],
            v: regs.v,
            q: regs.q,
            m: [regs.c[6], regs.c[7]],
            cs: [regs.c[12], regs.c[13]],
            gp: regs.c[11],
        },
        out_data,
    ))
}

/// Lift side of the `_mem` path: like `lift_and_run`, but seeds the FlatMemory
/// DATA region with `data` (base=0 so the DATA offset == DATA_ADDR), runs, then
/// reads the DATA region back out of the FlatMemory via `MemoryReader::read` and
/// returns it alongside the State. `Ok(None)` => the lift is Unsupported.
fn lift_and_run_mem(
    words: &[u32],
    init: &State,
    data: &[u8],
    outcome: MemOutcome,
) -> Result<Option<(State, Vec<u8>)>, String> {
    let mut lifter = HexagonLifter::new(ISA);
    let mut lctx = LiftContext::new(SourceArch::Hexagon);
    let mut ops = Vec::new();
    let mut addr = CODE_ADDR as u64;
    for &w in words {
        let r = lifter.lift_insn(addr, &w.to_le_bytes(), &mut lctx);
        match r {
            Ok(res) => ops.extend(res.ops),
            Err(LiftError::Unsupported { .. }) => return Ok(None),
            Err(e) => return Err(format!("lift error: {e:?}")),
        }
        addr += 4;
    }
    for (i, op) in ops.iter_mut().enumerate() {
        op.id = OpId(i as u16);
    }
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: CODE_ADDR as u64,
        phis: vec![],
        ops,
        terminator: Terminator::Trap {
            kind: TrapKind::Breakpoint,
        },
        extent: None,
        exec_count: 0,
    };
    let mut ctx = SmirContext::new_hexagon();
    for n in 0..NREG {
        ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::R(n as u8)), init.r[n] as u64);
    }
    for n in 0..4 {
        ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::P(n as u8)), init.p[n] as u64);
    }
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Usr), init.usr as u64);
    // Seed M0/M1, CS0/CS1, GP (HexagonRegState m[2]/cs[2]/gp via write_arch_reg).
    for n in 0..2 {
        ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::M(n as u8)), init.m[n] as u64);
        ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Cs(n as u8)), init.cs[n] as u64);
    }
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Gp), init.gp as u64);
    ctx.pc = CODE_ADDR as u64;

    let interp = SmirInterpreter::new();
    let mut mem = rax::smir::FlatMemory::with_base(0, 0x20000);
    // base==0 so the DATA offset is DATA_ADDR itself.
    mem.load(DATA_ADDR as usize, data);
    match (outcome, interp.execute_block(&mut ctx, &mut mem, &block)) {
        (MemOutcome::Retired, BlockResult::Exit(ExitReason::Breakpoint { .. })) => {}
        (MemOutcome::DuplicateWrite, BlockResult::Exit(ExitReason::Interrupt { vector: 0x1d })) => {
            assert_eq!(ctx.pc, CODE_ADDR as u64);
            assert_eq!(ctx.insn_count, 0);
        }
        (_, result) => {
            return Err(format!(
                "unexpected SMIR result for {words:08x?}: {result:?}"
            ));
        }
    }

    let mut out = State::zeroed();
    for n in 0..NREG {
        out.r[n] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(n as u8))) as u32;
    }
    for n in 0..4 {
        let v = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::P(n as u8)));
        out.p[n] = v as u8;
    }
    out.usr = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Usr)) as u32;
    for n in 0..2 {
        out.m[n] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::M(n as u8))) as u32;
        out.cs[n] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Cs(n as u8))) as u32;
    }
    out.gp = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Gp)) as u32;
    // Read the DATA region back out of the FlatMemory.
    let out_data = match rax::smir::MemoryReader::read(&mem, DATA_ADDR as u64, DATA_LEN) {
        Ok(d) => d,
        Err(e) => return Err(format!("flatmem readback: {e}")),
    };
    Ok(Some((out, out_data)))
}

/// Verify a load/store family with memory seeding + memory compare.
///
/// For each (label, asm) over `n` random states: the base register `base_reg` is
/// FORCED to DATA_ADDR (so the asm's `r{base_reg}+#imm` lands in [DATA_ADDR,
/// DATA_ADDR+DATA_LEN)); DATA_LEN random bytes seed BOTH memories identically;
/// both sides run; then r/p/usr AND the DATA region are compared. A divergence in
/// either is reported. The `extra_bases` registers are also forced into the DATA
/// region (for ops with two address bases, e.g. dword stores never need it but
/// some `_rr`/index forms might want the index small — handled per-call).
pub(super) fn lift_mem_family(
    name: &str,
    cases: &[(&str, &str)],
    base_reg: usize,
    n: usize,
    seed: u64,
) {
    lift_mem_family_idx(name, cases, base_reg, &[], n, seed)
}

/// As `lift_mem_family`, but also forces each register in `index_regs` to 0 so
/// scaled-index (`base+Rt<<#sh`) forms keep their effective address == base and
/// thus stay in the DATA region.
pub(super) fn lift_mem_family_idx(
    name: &str,
    cases: &[(&str, &str)],
    base_reg: usize,
    index_regs: &[usize],
    n: usize,
    seed: u64,
) {
    let asms: Vec<String> = cases.iter().map(|(_, a)| a.to_string()).collect();
    let words_per = match assemble(&asms) {
        Some(w) => w,
        None => {
            eprintln!("[hexagon_smir_lift] {name}: llvm-mc unavailable -> skipping");
            return;
        }
    };
    let mut rng = Rng::new(seed);
    let mut mismatches = Vec::new();
    assert!(n > 0 && !cases.is_empty());
    assert_eq!(cases.len(), words_per.len());
    for ((label, _asm), words) in cases.iter().zip(words_per.iter()) {
        for _ in 0..n {
            let mut st = State::zeroed();
            for r in st.r.iter_mut() {
                *r = rng.next() as u32;
            }
            for k in 0..4 {
                // Seed a FULL random predicate byte (exercises per-lane masks);
                // bias toward the common scalar values 0x00/0xff.
                st.p[k] = match rng.next() & 3 {
                    0 => 0x00,
                    1 => 0xff,
                    _ => rng.next() as u8,
                };
            }
            // Force the base register to point at the DATA region. Index/scaled
            // forms keep their (random) index register; the asm uses a 0 or tiny
            // immediate so the whole access stays in-region — when a test uses an
            // index/scaled form it masks the index small via its own asm choice.
            st.r[base_reg] = if label.ends_with("_pbr") {
                // Bit-reverse addressing reverses only the low 16 bits. Invert
                // the transform on an aligned address wholly inside DATA.
                let ea = DATA_ADDR + (st.r[base_reg] & (DATA_LEN as u32 - 8));
                (ea & 0xffff_0000) | u32::from((ea as u16).reverse_bits())
            } else {
                DATA_ADDR
            };
            for &ir in index_regs {
                st.r[ir] = 0;
            }
            // Seed the modifier / circular-start / global-pointer registers so
            // every modifier/circular/bit-reverse/GP-relative access (and its
            // base UPDATE) stays inside [DATA_ADDR, DATA_ADDR+DATA_LEN). See the
            // M-register layout in HexagonVcpu::{hex_circ_add,hex_read_ireg}:
            //   M = 0x0002_0040 ->
            //     length (bits 0..16)  = 0x40   (64-byte circular buffer, a
            //                                     divisor of DATA_LEN=0x400)
            //     K      (bits 24..27) = 0      (so circular start == CS exactly)
            //     I field              = 1      (bit 17 set; the `_pcr` increment
            //                                     is `I << access_shift`)
            // CS0/CS1 = DATA_ADDR: the circular buffer starts at DATA_ADDR so a
            // wrap lands at DATA_ADDR + (length-ish), still in-region. GP =
            // DATA_ADDR (64-byte aligned, low 6 bits zero) so `gp+#u` is in-region
            // and matches the interp's `GP & !0x3f` read with no mask needed.
            //
            // For post-inc-by-register (memX(Rx++Mu)) the base update is `Rx +=
            // raw_M`, so the new base (DATA_ADDR + 0x20040) lands OUTSIDE the
            // region — that is harmless: it is only compared as a register value,
            // never dereferenced (the access uses the OLD base = DATA_ADDR).
            st.m = [0x0002_0040, 0x0002_0040];
            st.cs = [DATA_ADDR, DATA_ADDR];
            st.gp = DATA_ADDR;
            // Seed identical random DATA bytes on both sides.
            let mut data = vec![0u8; DATA_LEN];
            for b in data.iter_mut() {
                *b = rng.next() as u8;
            }
            let (interp, idata) = match run_interp_mem(words, &st, &data, MemOutcome::Retired) {
                Some(x) => x,
                None => panic!("direct interpreter rejected {words:08x?}"),
            };
            match lift_and_run_mem(words, &st, &data, MemOutcome::Retired) {
                Ok(None) => panic!("{name} [{label}] unlifted {words:08x?}"),
                Ok(Some((lift, ldata))) => {
                    let mut diffs = Vec::new();
                    for r in 0..NREG {
                        if interp.r[r] != lift.r[r] {
                            diffs.push(format!("r{r}:i={:#x},l={:#x}", interp.r[r], lift.r[r]));
                        }
                    }
                    for k in 0..4 {
                        if interp.p[k] != lift.p[k] {
                            diffs.push(format!("p{k}:i={:#x},l={:#x}", interp.p[k], lift.p[k]));
                        }
                    }
                    if (interp.usr & 1) != (lift.usr & 1) {
                        diffs.push(format!("usr_ovf:i={},l={}", interp.usr & 1, lift.usr & 1));
                    }
                    // Modifier / circular-start / global-pointer registers. The
                    // post-inc-by-register / circular / bit-reverse base updates
                    // are written to a GPR (caught above); M/CS/GP themselves are
                    // never written by these forms, but compare them so a lift
                    // that clobbers them is caught.
                    for k in 0..2 {
                        if interp.m[k] != lift.m[k] {
                            diffs.push(format!("m{k}:i={:#x},l={:#x}", interp.m[k], lift.m[k]));
                        }
                        if interp.cs[k] != lift.cs[k] {
                            diffs.push(format!("cs{k}:i={:#x},l={:#x}", interp.cs[k], lift.cs[k]));
                        }
                    }
                    if interp.gp != lift.gp {
                        diffs.push(format!("gp:i={:#x},l={:#x}", interp.gp, lift.gp));
                    }
                    // Byte-for-byte memory compare over the DATA region.
                    if idata != ldata {
                        let first = (0..DATA_LEN).find(|&i| idata[i] != ldata[i]).unwrap_or(0);
                        diffs.push(format!(
                            "mem@{:#x}:i={:#04x},l={:#04x}",
                            DATA_ADDR as usize + first,
                            idata[first],
                            ldata[first]
                        ));
                    }
                    if !diffs.is_empty() {
                        mismatches.push(format!("[{label}] {}", diffs.join(" ")));
                    }
                }
                Err(e) => mismatches.push(format!("[{label}] {e}")),
            }
        }
    }
    if !mismatches.is_empty() {
        eprintln!(
            "\n==== {name}: {} mem-lift mismatches ====",
            mismatches.len()
        );
        for m in mismatches.iter().take(20) {
            eprintln!("  {m}");
        }
        panic!(
            "{name}: {} SMIR-lift divergences vs interpreter (mem)",
            mismatches.len()
        );
    }
}

// V69 §§3.3.5, 6.1.5 and Table 8-15 cover both the destination and the
// implicit base write. A canceled conditional load performs neither write.
pub(super) fn assert_postinc_alias(label: &str, word: u32, predicated: bool) {
    for active in [true, false] {
        if !active && !predicated {
            continue;
        }
        let (mut st, data) = postinc_alias_fixture();
        st.p[0] = if active { 0xff } else { 0 };
        let outcome = if active {
            MemOutcome::DuplicateWrite
        } else {
            MemOutcome::Retired
        };
        let direct = run_interp_mem(&[word], &st, &data, outcome)
            .unwrap_or_else(|| panic!("{label}: interpreter rejected raw word"));
        let lifted = lift_and_run_mem(&[word], &st, &data, outcome)
            .unwrap_or_else(|e| panic!("{label}: {e}"))
            .unwrap_or_else(|| panic!("{label}: raw word was not lifted"));
        for (engine, (out, bytes)) in [("CPU", direct), ("SMIR", lifted)] {
            let case = format!("{engine} {label} active={active}");
            assert_eq!(out.r, st.r, "{case}");
            assert_eq!(out.p, st.p, "{case}");
            assert_eq!(out.usr, st.usr, "{case}");
            assert_eq!(out.m, st.m, "{case}");
            assert_eq!(out.cs, st.cs, "{case}");
            assert_eq!(out.gp, st.gp, "{case}");
            assert_eq!(bytes, data, "{case}");
        }
    }
}

fn postinc_alias_fixture() -> (State, Vec<u8>) {
    let mut st = State::zeroed();
    st.r[0] = DATA_ADDR;
    st.r[1] = 0x1122_3344;
    st.m = [4, 4];
    st.cs = [DATA_ADDR, DATA_ADDR];
    st.gp = DATA_ADDR;

    let mut data = vec![0u8; DATA_LEN];
    data[..16].copy_from_slice(&[
        0x78, 0x56, 0x34, 0x12, 0xef, 0xcd, 0xab, 0x90, 0x80, 0x7f, 0xfe, 0x01, 0x22, 0x33, 0x44,
        0x55,
    ]);
    (st, data)
}

// ============================================================================
// Control-flow harness path (Step 1/2).
//
// The plain / mem harnesses run a block to a HARDCODED `Trap{Breakpoint}` and
// never exercise the lifted Terminator, so the J2/J4 branch/call/loop control
// flow was untested. The `_cf` variants below build the REAL terminator from
// `res.control_flow` (exactly as the lifter's `lift_block` does) and compare the
// NEXT-PC the SMIR interpreter resolves against the PC the qemu-verified
// HexagonVcpu lands on, plus the flow-controlling registers (LR for calls,
// LC0/LC1/SA0/SA1 for loop setup, the written predicate for compound jumps, and
// all R/P).
//
// Step one packet in both engines, including when a branch targets itself.
// ============================================================================

/// Map a resolved guest target PC to a `BlockId`. The SMIR interpreter has an
/// EMPTY `block_addrs` map in this harness, so it falls back to `target.0 as
/// u64`; encoding the guest PC into the BlockId makes the resolved address equal
/// the guest target. Guest PCs here are ~0x1000, well within u32.
fn bid(pc: u64) -> BlockId {
    BlockId(pc as u32)
}

/// Build the block Terminator from a lifted `ControlFlow`, faithfully mirroring
/// the lifter's `lift_block` mapping EXCEPT that (a) block targets carry the
/// guest PC (see `bid`) and (b) `CondBranchReg` threads the REAL condition vreg
/// (the `CondBranch` variant in `lift_block` allocates a fresh, unread vreg —
/// our predicate-branch lifts emit `CondBranchReg`, so the cond is honoured).
/// Returns `None` for a `Fallthrough` (a packet with no terminating control flow
/// — its next-PC is simply CODE_ADDR + 4*words).
fn cf_terminator(control_flow: &ControlFlow, fallthrough_pc: u64) -> Option<Terminator> {
    Some(match control_flow {
        ControlFlow::Fallthrough | ControlFlow::NextInsn => return None,
        ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => Terminator::Branch {
            target: bid(*target),
        },
        ControlFlow::CondBranch { .. } => {
            // The lifter no longer emits this for predicate branches (it uses
            // CondBranchReg). If it ever does, we cannot recover the cond vreg —
            // fail loudly rather than silently mis-resolve.
            panic!(
                "cf_terminator: bare CondBranch has no cond vreg; lifter must emit CondBranchReg"
            );
        }
        ControlFlow::CondBranchReg {
            cond,
            taken,
            not_taken,
        } => Terminator::CondBranch {
            cond: *cond,
            true_target: bid(*taken),
            false_target: bid(*not_taken),
        },
        ControlFlow::IndirectBranch { target } => Terminator::IndirectBranch {
            target: *target,
            possible_targets: vec![],
        },
        ControlFlow::IndirectBranchMem { addr } => Terminator::IndirectBranchMem {
            addr: addr.clone(),
            possible_targets: vec![],
        },
        ControlFlow::Call { target } => Terminator::Call {
            target: target.clone(),
            args: vec![],
            continuation: bid(fallthrough_pc),
        },
        ControlFlow::ReturnTo(target) => Terminator::Return {
            values: vec![*target],
        },
        ControlFlow::Return => Terminator::Return { values: vec![] },
        ControlFlow::Trap { kind } | ControlFlow::CondTrap { kind, .. } => {
            Terminator::Trap { kind: *kind }
        }
        ControlFlow::Syscall => Terminator::Trap {
            kind: TrapKind::SystemCall,
        },
    })
}

/// Observe the first committed PC without fetching the branch destination.
pub(super) fn run_interp_cf(words: &[u32], init: &State) -> Option<(u32, State)> {
    let mem = Arc::new(GuestMemoryMmap::<()>::from_ranges(&[(GuestAddress(0), 0x20000)]).ok()?);
    let mut off = CODE_ADDR;
    for &w in words {
        mem.write_slice(&w.to_le_bytes(), GuestAddress(off as u64))
            .ok()?;
        off += 4;
    }
    let mut regs = HexagonRegisters::default();
    regs.r = init.r;
    regs.p = init.p;
    regs.c[8] = init.usr;
    regs.v = init.v;
    regs.q = init.q;
    // Loop registers: SA0=c[0], LC0=c[1], SA1=c[2], LC1=c[3].
    regs.c[0] = init.cs[0]; // reuse cs[] as a generic seed carrier (sa0/sa1)
    regs.c[2] = init.cs[1];
    regs.c[1] = init.m[0]; // reuse m[] as lc0/lc1 seed carrier
    regs.c[3] = init.m[1];
    regs.set_pc(CODE_ADDR);
    let mut vcpu = HexagonVcpu::new(0, mem, ISA, Endianness::Little);
    vcpu.set_state(&CpuState::hexagon(regs)).ok()?;
    if vcpu.step_insn().ok()?.is_some() || vcpu.instruction_count() != 1 {
        return None;
    }
    let regs = match vcpu.get_state().ok()? {
        CpuState::Hexagon(s) => s.regs,
        _ => return None,
    };
    Some((
        regs.pc(),
        State {
            r: regs.r,
            p: regs.p,
            usr: regs.c[8],
            v: regs.v,
            q: regs.q,
            m: [regs.c[1], regs.c[3]],  // lc0, lc1
            cs: [regs.c[0], regs.c[2]], // sa0, sa1
            gp: regs.c[11],
        },
    ))
}

/// Lift side of the `_cf` path. Lifts the packet, builds the REAL terminator from
/// the lifted control flow, runs `execute_block` ONCE, and maps the BlockResult
/// to a next-PC. `Ok(None)` => the lift is Unsupported. The `Err` carries an
/// unexpected exit (e.g. an Undefined trap) so a wrong lift is reported, never
/// silently accepted.
pub(super) fn lift_and_run_cf(words: &[u32], init: &State) -> Result<Option<(u64, State)>, String> {
    let mut lifter = HexagonLifter::new(ISA);
    let mut lctx = LiftContext::new(SourceArch::Hexagon);
    let mut ops = Vec::new();
    let mut control_flow = ControlFlow::Fallthrough;
    let mut addr = CODE_ADDR as u64;
    for &w in words {
        match lifter.lift_insn(addr, &w.to_le_bytes(), &mut lctx) {
            Ok(res) => {
                ops.extend(res.ops);
                control_flow = res.control_flow;
            }
            Err(LiftError::Unsupported { .. }) => return Ok(None),
            Err(e) => return Err(format!("lift error: {e:?}")),
        }
        addr += 4;
    }
    for (i, op) in ops.iter_mut().enumerate() {
        op.id = OpId(i as u16);
    }
    let fallthrough_pc = CODE_ADDR as u64 + 4 * words.len() as u64;
    let terminator = match cf_terminator(&control_flow, fallthrough_pc) {
        Some(t) => t,
        None => Terminator::Branch {
            target: bid(fallthrough_pc),
        },
    };
    let block = SmirBlock {
        id: BlockId(0),
        guest_pc: CODE_ADDR as u64,
        phis: vec![],
        ops,
        terminator,
        extent: None,
        exec_count: 0,
    };
    let mut ctx = SmirContext::new_hexagon();
    for n in 0..NREG {
        ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::R(n as u8)), init.r[n] as u64);
    }
    for n in 0..4 {
        ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::P(n as u8)), init.p[n] as u64);
    }
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Usr), init.usr as u64);
    // Loop / link registers (m[]=LC0/LC1, cs[]=SA0/SA1, LR=r[31] already seeded).
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Lc0), init.m[0] as u64);
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Lc1), init.m[1] as u64);
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Sa0), init.cs[0] as u64);
    ctx.write_arch_reg(ArchReg::Hexagon(HexagonReg::Sa1), init.cs[1] as u64);
    ctx.pc = CODE_ADDR as u64;

    let interp = SmirInterpreter::new();
    let mut mem = rax::smir::FlatMemory::with_base(0, 0x20000);
    let next_pc = match interp.execute_block(&mut ctx, &mut mem, &block) {
        BlockResult::Continue(pc) => pc,
        BlockResult::Exit(ExitReason::Return { to }) => to,
        BlockResult::Exit(other) => {
            return Err(format!("unexpected SMIR exit: {other:?}"));
        }
    };

    let mut out = State::zeroed();
    for n in 0..NREG {
        out.r[n] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::R(n as u8))) as u32;
    }
    for n in 0..4 {
        let v = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::P(n as u8)));
        out.p[n] = v as u8;
    }
    out.usr = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Usr)) as u32;
    out.m[0] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Lc0)) as u32;
    out.m[1] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Lc1)) as u32;
    out.cs[0] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Sa0)) as u32;
    out.cs[1] = ctx.read_arch_reg(ArchReg::Hexagon(HexagonReg::Sa1)) as u32;
    Ok(Some((next_pc, out)))
}

/// Verify a control-flow family: each (label, single-packet asm) over `n` random
/// states. Seeds random R/P plus LC0/LC1/SA0/SA1/LR, runs both sides, and
/// compares the next PC and the flow-controlling registers (R/P, LC/SA).
pub(super) fn lift_cf_family(name: &str, cases: &[(&str, &str)], n: usize, seed: u64) {
    lift_cf_family_inner(name, cases, n, seed, false);
}

/// As `lift_cf_family`, but `invert_check` flips the expected next-PC comparison
/// to PROVE the harness catches a wrong branch (the self-check): with it set, a
/// CORRECT lift must be reported as a (forced) mismatch.
pub(super) fn lift_cf_family_inner(
    name: &str,
    cases: &[(&str, &str)],
    n: usize,
    seed: u64,
    invert_check: bool,
) -> usize {
    let asms: Vec<String> = cases.iter().map(|(_, a)| a.to_string()).collect();
    let words_per = match assemble(&asms) {
        Some(w) => w,
        None => {
            eprintln!("[hexagon_smir_lift] {name}: llvm-mc unavailable -> skipping");
            return 0;
        }
    };
    let mut rng = Rng::new(seed);
    let mut mismatches = Vec::new();
    assert!(n > 0 && !cases.is_empty());
    assert_eq!(cases.len(), words_per.len());
    let mut checked = 0usize;
    for ((label, _asm), words) in cases.iter().zip(words_per.iter()) {
        for _ in 0..n {
            let mut st = State::zeroed();
            // Aligned register targets include self-loops and nearby packets.
            for r in st.r.iter_mut() {
                let off = ((rng.next() as u32) % 0x40) * 4;
                *r = (CODE_ADDR - 0x80).wrapping_add(off);
            }
            // ~50% of the time, alias the common compare operand pairs so the
            // `cmp.eq`/`tstbit` true branch is exercised, not just the false one.
            if rng.next() & 1 == 0 {
                st.r[1] = st.r[0];
                st.r[3] = st.r[2];
            }
            for k in 0..4 {
                // Seed a FULL random predicate byte (exercises per-lane masks);
                // bias toward the common scalar values 0x00/0xff.
                st.p[k] = match rng.next() & 3 {
                    0 => 0x00,
                    1 => 0xff,
                    _ => rng.next() as u8,
                };
            }
            // Loop counts (LC0/LC1 via m[]) and start addresses (SA0/SA1 via cs[]).
            st.m = [rng.next() as u32, rng.next() as u32];
            st.cs = [rng.next() as u32, rng.next() as u32];
            let (ifin, istate) = match run_interp_cf(words, &st) {
                Some(x) => x,
                None => panic!("direct interpreter rejected {words:08x?}"),
            };
            let inext = u64::from(ifin);
            match lift_and_run_cf(words, &st) {
                Ok(None) => panic!("{name} [{label}] unlifted {words:08x?}"),
                Ok(Some((lnext, lstate))) => {
                    checked += 1;
                    let mut diffs = Vec::new();
                    let pc_ok = if invert_check {
                        inext == lnext // forced-wrong: report when they DO match
                    } else {
                        inext != lnext
                    };
                    if pc_ok {
                        diffs.push(format!("next_pc:i={inext:#x},l={lnext:#x}"));
                    }
                    for r in 0..NREG {
                        if istate.r[r] != lstate.r[r] {
                            diffs.push(format!("r{r}:i={:#x},l={:#x}", istate.r[r], lstate.r[r]));
                        }
                    }
                    for k in 0..4 {
                        if istate.p[k] != lstate.p[k] {
                            diffs.push(format!("p{k}:i={:#x},l={:#x}", istate.p[k], lstate.p[k]));
                        }
                    }
                    for k in 0..2 {
                        if istate.m[k] != lstate.m[k] {
                            diffs.push(format!("lc{k}:i={:#x},l={:#x}", istate.m[k], lstate.m[k]));
                        }
                        if istate.cs[k] != lstate.cs[k] {
                            diffs
                                .push(format!("sa{k}:i={:#x},l={:#x}", istate.cs[k], lstate.cs[k]));
                        }
                    }
                    if !diffs.is_empty() {
                        mismatches.push(format!("[{label}] {}", diffs.join(" ")));
                    }
                }
                Err(e) => mismatches.push(format!("[{label}] {e}")),
            }
        }
    }
    if invert_check {
        // Self-check mode: caller asserts on the returned count, do not panic.
        return mismatches.len();
    }
    if !mismatches.is_empty() {
        eprintln!(
            "\n==== {name}: {} CF-lift mismatches ====",
            mismatches.len()
        );
        for m in mismatches.iter().take(20) {
            eprintln!("  {m}");
        }
        panic!(
            "{name}: {} SMIR-lift control-flow divergences vs interpreter",
            mismatches.len()
        );
    }
    assert_eq!(checked, n * cases.len());
    0
}
