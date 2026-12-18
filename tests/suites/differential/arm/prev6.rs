//! Pre-ARMv6 (`ARMv4` SA-1100, `ARMv4T` TI925T, `ARMv5TE` ARM946E-S, `ARMv5TEJ` ARM926EJ-S)
//! differential test suite against `qemu-arm` (`-cpu sa1100`, `ti925t`, `arm946`, `arm926`)
//! using the freestanding ARMv4 oracle `tools/differential/isa/arm/oracle-prev6.c`.

use std::ffi::OsStr;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use rax::config::Aarch32Isa;
use rax::user::cpu::AccessFaultKind;
use rax::user::cpu::arm::{A32Exit, A32UserCpu};
use rax::user::mm::{AddressSpace, Mapping, Perms, SpaceConfig};

use super::{
    A32_MEM_SWEEP, A32_SWEEP, ArmState32, InCase32, Mismatch, OutCase32, Rng, SCRATCH_ADDR,
    SCRATCH_BASE, WIRE_MAGIC, as_bytes, gen_input, read_struct, tool_available,
};

const PREV6_CODE_ARENA: u64 = 0x0010_0000;
const PREV6_CODE_SIZE: u64 = 0x0001_0000;
const PREV6_TEST_SLOT: u64 = PREV6_CODE_ARENA + 0x8000;

fn prev6_oracle_path() -> Option<&'static Path> {
    static ORACLE: OnceLock<Option<PathBuf>> = OnceLock::new();
    ORACLE
        .get_or_init(|| {
            let compiler = std::env::var_os("ARM32_PREV6_CC")
                .or_else(|| {
                    tool_available(OsStr::new("arm-linux-gnueabi-gcc"))
                        .then(|| "arm-linux-gnueabi-gcc".into())
                })
                .unwrap_or_else(|| {
                    std::env::var_os("ARM32_CC").unwrap_or_else(|| "arm-linux-gnueabihf-gcc".into())
                });
            let missing = [OsStr::new("qemu-arm"), compiler.as_os_str()]
                .into_iter()
                .find(|tool| !tool_available(tool));
            if let Some(tool) = missing {
                assert_ne!(
                    std::env::var_os("A32DIFF_REQUIRE").as_deref(),
                    Some(OsStr::new("1")),
                    "required pre-v6 ARM oracle tool {tool:?} is unavailable"
                );
                eprintln!("[arm_diff32/prev6] optional oracle tool {tool:?} is unavailable");
                return None;
            }
            let output_dir = Path::new(env!("CARGO_TARGET_TMPDIR"));
            std::fs::create_dir_all(output_dir).expect("create pre-v6 oracle build directory");
            let binary = output_dir.join(format!("oracle-prev6-{}", std::process::id()));
            let status = Command::new("bash")
                .arg(
                    Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("tools/differential/isa/arm/build-prev6.sh"),
                )
                .arg(&binary)
                .stdout(Stdio::null())
                .status()
                .expect("launch pre-v6 oracle build");
            assert!(status.success(), "pre-v6 oracle build failed: {status}");
            Some(binary)
        })
        .as_deref()
}

fn run_prev6_oracle(
    oracle: &Path,
    qemu_cpu: &str,
    cases: &[(String, u32, u32, ArmState32)],
) -> Vec<OutCase32> {
    let mut payload = Vec::with_capacity(8 + cases.len() * std::mem::size_of::<InCase32>());
    payload.extend_from_slice(&WIRE_MAGIC.to_le_bytes());
    payload.extend_from_slice(&(cases.len() as u32).to_le_bytes());
    for (_, insn, mode, st) in cases {
        let ic = InCase32 {
            insn: *insn,
            mode: *mode,
            st: *st,
        };
        payload.extend_from_slice(as_bytes(&ic));
    }

    let mut child = Command::new("qemu-arm")
        .args(["-cpu", qemu_cpu])
        .arg(oracle)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("launch pre-v6 oracle under QEMU");
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(&payload));
    let output = child.wait_with_output().expect("read pre-v6 oracle output");
    assert!(
        output.status.success(),
        "pre-v6 oracle ({qemu_cpu}) exited with {}",
        output.status
    );
    writer
        .join()
        .expect("pre-v6 oracle writer panicked")
        .expect("write pre-v6 oracle input");

    let out = output.stdout;
    let record_size = std::mem::size_of::<OutCase32>();
    assert_eq!(
        out.len(),
        8 + cases.len() * record_size,
        "pre-v6 oracle output size"
    );
    assert_eq!(
        u32::from_le_bytes(out[..4].try_into().unwrap()),
        WIRE_MAGIC,
        "pre-v6 oracle wire magic"
    );
    out[8..]
        .chunks_exact(record_size)
        .map(|record| read_struct::<OutCase32>(record, 0))
        .collect()
}

/// Linux ARM signal numbers written by oracle-prev6.c. Host libc signal
/// numbers may differ from the guest's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
enum GuestSignal {
    Ill = 4,
    Trap = 5,
    Bus = 7,
    Fpe = 8,
    Segv = 11,
}

fn run_rax_prev6(
    isa: Aarch32Isa,
    insn: u32,
    mode: u32,
    input: &ArmState32,
) -> Result<ArmState32, GuestSignal> {
    const PAGE_SIZE: u64 = 4096;
    let space = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 32,
        arena_bytes: PREV6_CODE_SIZE + 4 * PAGE_SIZE,
        reserved_phys: Vec::new(),
    })
    .expect("allocate pre-v6 test address space");
    let rw = Perms::READ | Perms::WRITE;
    space
        .map(
            PREV6_CODE_ARENA,
            PREV6_CODE_SIZE,
            Mapping::anonymous(rw | Perms::EXEC),
        )
        .expect("map pre-v6 code arena");
    space
        .map(u64::from(SCRATCH_ADDR), PAGE_SIZE, Mapping::anonymous(rw))
        .expect("map pre-v6 scratch page");

    let (code, width) = match mode {
        0 => (insn.to_le_bytes(), 4),
        1 => (insn.to_le_bytes(), 2),
        2 => {
            let hw0 = ((insn >> 16) as u16).to_le_bytes();
            let hw1 = (insn as u16).to_le_bytes();
            ([hw0[0], hw0[1], hw1[0], hw1[1]], 4)
        }
        _ => panic!("unknown pre-v6 oracle mode {mode}"),
    };
    space
        .write(PREV6_TEST_SLOT, &code[..width])
        .expect("install pre-v6 test instruction");
    space
        .write(u64::from(SCRATCH_ADDR), as_bytes(&input.scratch))
        .expect("install pre-v6 scratch data");

    let mut cpu = A32UserCpu::with_isa(&space, isa);
    cpu.set_pc(PREV6_TEST_SLOT);
    {
        let core = cpu.core_mut();
        let profile = core.core_profile();
        let masked_cpsr = input.cpsr & profile.psr_user_writable_mask();
        core.regs[..15].copy_from_slice(&input.r);
        core.cpsr.n = masked_cpsr & (1 << 31) != 0;
        core.cpsr.z = masked_cpsr & (1 << 30) != 0;
        core.cpsr.c = masked_cpsr & (1 << 29) != 0;
        core.cpsr.v = masked_cpsr & (1 << 28) != 0;
        core.cpsr.q = masked_cpsr & (1 << 27) != 0;
        core.cpsr.ge = 0;
        core.cpsr.t = mode != 0;
    }

    let steps = if mode == 2 { 2 } else { 1 };
    for step_idx in 0..steps {
        if step_idx == 1 && cpu.pc() != PREV6_TEST_SLOT + 2 {
            break;
        }
        match cpu.step_instruction() {
            None => (),
            Some(A32Exit::Internal(reason)) => panic!("pre-v6 test CPU failed: {reason}"),
            Some(A32Exit::Undefined { .. }) => return Err(GuestSignal::Ill),
            Some(A32Exit::Bkpt { .. }) => return Err(GuestSignal::Trap),
            Some(A32Exit::FloatingPoint { .. }) => return Err(GuestSignal::Fpe),
            Some(A32Exit::Fault(fault)) => {
                return Err(if fault.kind == AccessFaultKind::Alignment {
                    GuestSignal::Bus
                } else {
                    GuestSignal::Segv
                });
            }
            Some(exit) => panic!("unexpected pre-v6 test exit for {insn:#010x}: {exit:?}"),
        }
    }
    if !cpu.thumb() && (cpu.pc() & 3) != 0 {
        // Next fetch at an unaligned A32 target raises a PC alignment fault (SIGBUS in QEMU).
        return Err(GuestSignal::Bus);
    }

    let core = cpu.core();
    let mut out = ArmState32::zeroed();
    out.r.copy_from_slice(&core.regs[..15]);
    out.pc = (cpu.pc() as u32).wrapping_sub(PREV6_TEST_SLOT as u32);
    out.cpsr = core.cpsr.to_u32();
    let mut scratch = [0; 256];
    space
        .read(u64::from(SCRATCH_ADDR), &mut scratch)
        .expect("capture pre-v6 scratch data");
    for (word, bytes) in out.scratch.iter_mut().zip(scratch.chunks_exact(4)) {
        *word = u32::from_le_bytes(bytes.try_into().unwrap());
    }
    Ok(out)
}

fn cpsr_mask_for(isa: Aarch32Isa) -> u32 {
    let mut mask = 0xF000_0020; // NZCV + T
    if isa.has_edsp() {
        mask |= 1 << 27; // Q
    }
    mask
}

fn run_prev6_batch(
    name: &str,
    isa: Aarch32Isa,
    qemu_cpu: &str,
    batch: Vec<(String, u32, u32, ArmState32)>,
) {
    let Some(oracle) = prev6_oracle_path() else {
        eprintln!("[arm_diff32/prev6] {name}: qemu/cross-toolchain unavailable -> skipping");
        return;
    };

    let outs = run_prev6_oracle(oracle, qemu_cpu, &batch);
    let cpsr_mask = cpsr_mask_for(isa);
    let mut mismatches = Vec::new();

    for ((label, insn, mode, input), oracle_out) in batch.iter().zip(&outs) {
        let rax = run_rax_prev6(isa, *insn, *mode, input);
        let signal = rax.as_ref().err().map_or(0, |sig| *sig as u32);
        if signal != oracle_out.trapped {
            mismatches.push(Mismatch {
                label: label.clone(),
                insn: *insn,
                detail: format!(
                    "signal (0 = retired): RAX ({isa:?}) {signal}, QEMU ({qemu_cpu}) {}",
                    oracle_out.trapped
                ),
            });
            continue;
        }
        let Ok(rax) = rax else { continue };

        let mut diffs = Vec::new();
        for i in 0..15 {
            if rax.r[i] != oracle_out.st.r[i] {
                diffs.push(format!(
                    "r{i}: rax={:#010x} qemu={:#010x}",
                    rax.r[i], oracle_out.st.r[i]
                ));
            }
        }
        let rax_cpsr = rax.cpsr & cpsr_mask;
        let hw_cpsr = oracle_out.st.cpsr & cpsr_mask;
        if rax_cpsr != hw_cpsr {
            diffs.push(format!(
                "cpsr: rax={:#010x} qemu={:#010x}",
                rax_cpsr, hw_cpsr
            ));
        }
        if rax.pc != oracle_out.st.pc {
            diffs.push(format!(
                "pc offset: rax={:#010x} qemu={:#010x}",
                rax.pc, oracle_out.st.pc
            ));
        }
        for i in 0..64 {
            if rax.scratch[i] != oracle_out.st.scratch[i] {
                diffs.push(format!(
                    "scratch[{i}]: rax={:#010x} qemu={:#010x}",
                    rax.scratch[i], oracle_out.st.scratch[i]
                ));
            }
        }
        if !diffs.is_empty() {
            mismatches.push(Mismatch {
                label: label.clone(),
                insn: *insn,
                detail: diffs.join("  |  "),
            });
        }
    }

    if !mismatches.is_empty() {
        eprintln!(
            "\n==== {name} ({isa:?} vs qemu-arm -cpu {qemu_cpu}): {} mismatches / {} cases ====",
            mismatches.len(),
            batch.len()
        );
        for m in mismatches.iter().take(80) {
            eprintln!("  [{:#010x}] {}: {}", m.insn, m.label, m.detail);
        }
        panic!(
            "{name}: {} mismatches against QEMU {qemu_cpu}",
            mismatches.len()
        );
    }
    eprintln!(
        "[arm_diff32/prev6] {name}: {} cases matched QEMU {qemu_cpu} ({isa:?})",
        batch.len()
    );
}

fn build_targeted_prev6_cases(isa: Aarch32Isa) -> Vec<(String, u32, u32, ArmState32)> {
    let mut rng = Rng::new(0x926E_4501);
    let mut cases = Vec::new();
    let slot = PREV6_TEST_SLOT as u32;

    // 1. Interworking, BX, BLX, BXJ, LDR pc, MOV pc across ARM and Thumb targets.
    // Targets at slot + 0x100..0x102 land on 0xE7FFDEFE (valid sentinel for both ARM and %4==0 Thumb,
    // and %4==2 0x108102 raises SIGBUS PC-alignment fault when entering ARM state).
    for target in [slot + 0x100, slot + 0x101, slot + 0x102] {
        let mut st = gen_input(&mut rng, None);
        st.cpsr &= 0xF000_0000;
        st.r[0] = target;
        st.r[1] = SCRATCH_BASE;
        st.scratch[32] = target;

        cases.push((format!("a32_bx_{target:#x}"), 0xE12F_FF10, 0, st));
        cases.push((format!("a32_blx_reg_{target:#x}"), 0xE12F_FF30, 0, st));
        cases.push((format!("a32_bxj_{target:#x}"), 0xE12F_FF20, 0, st));
        cases.push((format!("a32_ldr_pc_{target:#x}"), 0xE591_F000, 0, st));
        cases.push((format!("a32_mov_pc_{target:#x}"), 0xE1A0_F000, 0, st));

        // T16 BX r0 (0x4700), BLX r0 (0x4780)
        cases.push((format!("t16_bx_{target:#x}"), 0x4700, 1, st));
        cases.push((format!("t16_blx_reg_{target:#x}"), 0x4780, 1, st));
    }
    // Halfword-aligned Thumb-only targets in [slot + 0x180 .. slot + 0x184) (0xDEFEDEFE sentinel):
    for target in [slot + 0x180, slot + 0x181, slot + 0x182, slot + 0x183] {
        let mut st = gen_input(&mut rng, None);
        st.cpsr &= 0xF000_0000;
        st.r[0] = target;
        cases.push((format!("t16_mov_pc_{target:#x}"), 0x4687, 1, st));
    }

    // 2. A32 BLX #imm (H=0 -> slot + 0x180, H=1 -> slot + 0x182 in Thumb sentinel pad).
    {
        let mut st = gen_input(&mut rng, None);
        st.cpsr &= 0xF000_0000;
        // PC + 8 + (0x5E << 2) = slot + 8 + 0x178 = slot + 0x180 (+ 2 when H=1).
        cases.push(("a32_blx_imm_h0".into(), 0xFA00_005E, 0, st));
        cases.push(("a32_blx_imm_h1".into(), 0xFB00_005E, 0, st));
    }

    // 3. Thumb-1 split 16-bit BL / BLX: standalone suffixes and positive/negative 23-bit pairs!
    {
        let mut st = gen_input(&mut rng, None);
        st.cpsr &= 0xF000_0000;
        st.r[14] = slot + 0x100;
        // Note: standalone H=10 prefix without an adjacent H=11/H=01 suffix is verified directly in
        // `prev6_tests` because QEMU's `disas_thumb2_insn` always fuses `0xF000..0xF7FF` with the
        // following halfword. Standalone suffixes and +/- sign-extended 23-bit pairs match QEMU:
        cases.push(("t16_bl_suffix_only".into(), 0xF840, 1, st));
        cases.push(("t16_blx_suffix_only".into(), 0xE800, 1, st));
        cases.push(("t16_bl_pair_pos".into(), (0xF000 << 16) | 0xF8C0, 2, st));
        cases.push(("t16_bl_pair_neg".into(), (0xF7FF << 16) | 0xF800, 2, st));
        // QEMU's unified T32 `trans_BLX_i` omits `ARCH(5T)` on the paired `F000 E8xx` form on
        // `ti925t` (while rejecting standalone `E800` above); ARM DDI 0100I §A7.1.18 specifies BLX(1)
        // is ARMv5T+ only, so paired `t16_blx_pair` is compared against QEMU on ARMv5T+ cores.
        if isa.has_blx() {
            cases.push(("t16_blx_pair_pos".into(), (0xF000 << 16) | 0xE880, 2, st));
            cases.push(("t16_blx_pair_neg".into(), (0xF7FF << 16) | 0xE800, 2, st));
        }
    }

    // 4. SWP / SWPB (aligned & unaligned), STR pc, [Rn, +/-Rm, RRX], CLZ, PLD, LDRD/STRD, EDSP.
    for c_flag in [false, true] {
        let mut st = gen_input(&mut rng, None);
        st.cpsr = if c_flag { 1 << 29 } else { 0 };
        st.r[1] = SCRATCH_BASE;
        st.r[2] = 0x18;
        st.r[3] = 2;
        cases.push((format!("a32_ldr_rrx_c{}", c_flag as u8), 0xE791_0062, 0, st));
        cases.push((format!("a32_str_pc_c{}", c_flag as u8), 0xE581_F000, 0, st));
        cases.push((
            format!("a32_add_pc_regshift_c{}", c_flag as u8),
            0xE08F_0312,
            0,
            st,
        ));
        cases.push(("a32_swp_aligned".into(), 0xE101_0092, 0, st));
        cases.push(("a32_swpb".into(), 0xE141_0092, 0, st));
        let mut st_unaligned = st;
        st_unaligned.r[1] = SCRATCH_BASE + 1;
        cases.push((
            "a32_swp_unaligned_sigbus".into(),
            0xE101_0092,
            0,
            st_unaligned,
        ));
        cases.push(("a32_swpb_unaligned".into(), 0xE141_0092, 0, st_unaligned));
        cases.push(("a32_clz".into(), 0xE16F_0F12, 0, st));
        cases.push(("a32_pld".into(), 0xF551_F004, 0, st));
        cases.push(("a32_ldrd".into(), 0xE1C1_40D0, 0, st));
        cases.push(("a32_strd".into(), 0xE1C1_40F8, 0, st));
        cases.push(("a32_qadd".into(), 0xE101_0052, 0, st));
        cases.push(("a32_qdsub".into(), 0xE161_0052, 0, st));
        cases.push(("a32_smlabb".into(), 0xE100_3281, 0, st));
        cases.push(("a32_smlawt".into(), 0xE120_32C1, 0, st));
        cases.push(("a32_smulwb".into(), 0xE120_02A1, 0, st));
        cases.push(("a32_smlaltb".into(), 0xE144_52A1, 0, st));
        cases.push(("a32_smultt".into(), 0xE160_02E1, 0, st));
    }

    cases
}

fn build_prev6_sweep(
    isa: Aarch32Isa,
    include_thumb1: bool,
    seed: u64,
) -> Vec<(String, u32, u32, ArmState32)> {
    let mut rng = Rng::new(seed);
    let mut batch = build_targeted_prev6_cases(isa);
    let user_mask = if isa.has_edsp() {
        0xF800_0000
    } else {
        0xF000_0000
    };

    for (label, insn, mode) in A32_SWEEP.iter() {
        if *mode == 2 || (*mode == 1 && !include_thumb1) {
            continue;
        }
        // Skip hint/WFI/SEV encodings in A32_SWEEP if any differ in QEMU's generic hint decoder.
        for _ in 0..4 {
            let mut st = gen_input(&mut rng, None);
            st.cpsr &= user_mask;
            batch.push((label.to_string(), *insn, *mode as u32, st));
        }
    }

    for (label, insn, mode) in A32_MEM_SWEEP.iter() {
        if *mode == 2 || (*mode == 1 && !include_thumb1) {
            continue;
        }
        for _ in 0..4 {
            let mut st = gen_input(&mut rng, None);
            st.cpsr &= user_mask;
            st.r[1] = SCRATCH_BASE;
            st.r[2] = 8;
            batch.push((label.to_string(), *insn, *mode as u32, st));
        }
    }

    if !include_thumb1 {
        // On ARMv4 (SA-1100), retain only mode == 0 cases.
        batch.retain(|(_, _, mode, _)| *mode == 0);
    }

    batch
}

#[test]
fn diff_prev6_armv4_sa1100() {
    let batch = build_prev6_sweep(Aarch32Isa::V4, false, 0x4401_A11B);
    run_prev6_batch("prev6_armv4_sa1100", Aarch32Isa::V4, "sa1100", batch);
}

#[test]
fn diff_prev6_armv4t_ti925t() {
    let batch = build_prev6_sweep(Aarch32Isa::V4T, true, 0x5402_9252);
    run_prev6_batch("prev6_armv4t_ti925t", Aarch32Isa::V4T, "ti925t", batch);
}

#[test]
fn diff_prev6_armv5te_arm946() {
    let batch = build_prev6_sweep(Aarch32Isa::V5TE, true, 0x4104_9461);
    run_prev6_batch("prev6_armv5te_arm946", Aarch32Isa::V5TE, "arm946", batch);
}

#[test]
fn diff_prev6_armv5tej_arm926ejs() {
    let batch = build_prev6_sweep(Aarch32Isa::V5TEJ, true, 0x4106_9265);
    run_prev6_batch("prev6_armv5tej_arm926", Aarch32Isa::V5TEJ, "arm926", batch);
}
