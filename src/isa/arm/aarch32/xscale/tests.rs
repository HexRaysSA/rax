//! Comprehensive unit, real GNU assembler (`arm-none-eabi-as -mcpu=iwmmxt2`) full-ISA
//! verification, `CPAR` privilege/enable gating, 40-bit `acc0` vs 64-bit `wR` boundary
//! tests, `arm-none-eabi-gcc -mcpu=iwmmxt2 -O2` DSP kernel execution, and `RAXA3207`
//! checkpoint round-trip tests for Intel XScale & Wireless MMX (`iwMMXt` / `iwMMXt2`).

use std::process::{Command, Stdio};
use std::sync::Arc;

use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

use super::*;
use crate::backend::emulator::aarch32::Aarch32Vcpu;
use crate::config::Aarch32Isa;
use crate::isa::arm::ExecutionState;
use crate::isa::arm::aarch32::cpu::{ArmMemory, Armv7Cpu, FlatMemory, ProcessorMode};
use crate::isa::arm::aarch32::instructions::{ExecResult, Executor};
use crate::isa::arm::decoder::Decoder;
use crate::vm::vcpu::VCpu;

#[path = "gnu_words.rs"]
mod gnu_words;

fn has_tool(name: &str) -> bool {
    match Command::new(name).arg("--version").output() {
        Ok(output) => {
            assert!(output.status.success(), "{name} --version failed");
            true
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => panic!("cannot run {name}: {error}"),
    }
}

fn assemble_words(mcpu: &str, reference: &[u32], lines: &[&str]) -> Vec<u32> {
    assert_eq!(lines.len(), reference.len());
    if !has_tool("arm-none-eabi-as") || !has_tool("arm-none-eabi-objcopy") {
        eprintln!("Replaying GNU {mcpu} reference words ({})", lines.len());
        return reference.to_vec();
    }
    let dir = std::env::temp_dir();
    let tag = format!(
        "rax_iw_test_{}_{}_{}",
        std::process::id(),
        mcpu,
        lines.len()
    );
    let obj_path = dir.join(format!("{tag}.o"));
    let bin_path = dir.join(format!("{tag}.bin"));

    let mut src = String::from(".syntax unified\n.text\n");
    for line in lines {
        src.push_str(line);
        src.push('\n');
    }

    let mut child = Command::new("arm-none-eabi-as")
        .arg(format!("-mcpu={mcpu}"))
        .arg("-o")
        .arg(&obj_path)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("arm-none-eabi-as must be installed");
    use std::io::Write;
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(src.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "arm-none-eabi-as -mcpu={mcpu} failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );

    let st = Command::new("arm-none-eabi-objcopy")
        .args(["-O", "binary", "-j", ".text"])
        .arg(&obj_path)
        .arg(&bin_path)
        .status()
        .expect("arm-none-eabi-objcopy must be installed");
    assert!(st.success());

    let bytes = std::fs::read(&bin_path).unwrap();
    let _ = std::fs::remove_file(&obj_path);
    let _ = std::fs::remove_file(&bin_path);
    assert_eq!(bytes.len() % 4, 0);
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(words, reference);
    words
}

fn exec_word(cpu: &mut Armv7Cpu, mem: &mut FlatMemory, raw: u32) -> ExecResult {
    let dec = Decoder::new(ExecutionState::Aarch32);
    let insn = dec
        .decode_for_isa(&raw.to_le_bytes(), cpu.core_profile().isa)
        .expect("valid A32 instruction");
    Executor::new(cpu, mem).execute(&insn)
}

// =============================================================================
// 1. CP15 CPAR Gating & 40-bit XScale `acc0` vs 64-bit `iwMMXt` `wR0`
// =============================================================================

#[test]
fn xscale_cpar_gating_and_40bit_signed_acc0_semantics() {
    let words = assemble_words(
        "xscale",
        gnu_words::XSCALE,
        &[
            "mrc p15, 0, r0, c15, c1, 0", // 0: read CPAR
            "mcr p15, 0, r1, c15, c1, 0", // 1: write CPAR
            "mar acc0, r2, r3",           // 2: MAR
            "mra r4, r5, acc0",           // 3: MRA
            "mia acc0, r2, r3",           // 4: MIA
            "miaph acc0, r2, r3",         // 5: MIAPH
            "miabb acc0, r2, r3",         // 6: MIABB
            "miabt acc0, r2, r3",         // 7: MIABT
            "miatb acc0, r2, r3",         // 8: MIATB
            "miatt acc0, r2, r3",         // 9: MIATT
        ],
    );
    let mut mem = FlatMemory::new(0x4000, 0);

    // Non-XScale pre-v6 cores (e.g. ARM926EJ-S) reject both CPAR and CP0 acc0 instructions.
    let mut arm926 = Armv7Cpu::new();
    arm926.configure_isa(Aarch32Isa::V5TEJ);
    assert!(matches!(
        exec_word(&mut arm926, &mut mem, words[0]),
        ExecResult::Undefined
    ));
    assert!(matches!(
        exec_word(&mut arm926, &mut mem, words[2]),
        ExecResult::Undefined
    ));
    assert!(matches!(
        exec_word(&mut arm926, &mut mem, words[4]),
        ExecResult::Undefined
    ));

    // Plain XScale (PXA255): CPAR resets to 0 -> MAR/MRA/MIA trap as Undefined until CPAR[0]=1!
    let mut pxa255 = Armv7Cpu::new();
    pxa255.configure_isa(Aarch32Isa::Xscale);
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[2]),
        ExecResult::Undefined
    ));

    // Enable CP0 in Supervisor mode (CPAR = 0xFFFF_FFFF -> masked to 0x3FFF); verify User cannot write CPAR.
    pxa255.regs[1] = 0xFFFF_FFFF;
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[1]),
        ExecResult::Continue
    ));
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[0]),
        ExecResult::Continue
    ));
    assert_eq!(pxa255.regs[0], CPAR_MASK);

    pxa255.change_mode(ProcessorMode::User);
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[0]),
        ExecResult::Undefined
    ));

    // Test 40-bit sign-extension & wraparound on MAR + MIA + MRA:
    // Load 0x0000_007F_FFFF_FFFF (+549755813887, max 40-bit signed positive):
    pxa255.regs[2] = 0xFFFF_FFFF;
    pxa255.regs[3] = 0x1234_567F; // top 24 bits [31:8] of RdHi must be discarded & bit 7 (bit 39) sign-extended!
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[2]),
        ExecResult::Continue
    ));
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[3]),
        ExecResult::Continue
    ));
    assert_eq!(pxa255.regs[4], 0xFFFF_FFFF);
    assert_eq!(pxa255.regs[5], 0x0000_007F);

    // Add +1 via `MIA acc0, 1, 1` -> wraps 40-bit signed max into -2^39 (`0xFFFF_FF80_0000_0000`)!
    pxa255.regs[2] = 1;
    pxa255.regs[3] = 1;
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[4]),
        ExecResult::Continue
    ));
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[3]),
        ExecResult::Continue
    ));
    assert_eq!(pxa255.regs[4], 0x0000_0000);
    assert_eq!(pxa255.regs[5], 0xFFFF_FF80);

    // Test MIAPH, MIABB, MIABT, MIATB, MIATT from acc0 = 0:
    pxa255.regs[2] = 0;
    pxa255.regs[3] = 0;
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[2]),
        ExecResult::Continue
    ));
    // Rm = (top: -3, bot: 5), Rs = (top: 7, bot: -11)
    pxa255.regs[2] = ((-3i16 as u16 as u32) << 16) | (5u16 as u32);
    pxa255.regs[3] = ((7u16 as u32) << 16) | (-11i16 as u16 as u32);
    // MIAPH: 5 * (-11) + (-3) * 7 = -55 - 21 = -76
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[5]),
        ExecResult::Continue
    ));
    // MIABB: 5 * (-11) = -55 -> acc = -131
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[6]),
        ExecResult::Continue
    ));
    // MIABT (x=Rm_bot=5, y=Rs_top=7): +35 -> acc = -96
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[7]),
        ExecResult::Continue
    ));
    // MIATB (x=Rm_top=-3, y=Rs_bot=-11): +33 -> acc = -63
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[8]),
        ExecResult::Continue
    ));
    // MIATT (x=Rm_top=-3, y=Rs_top=7): -21 -> acc = -84 (0xFFFF_FFFF_FFFF_FFAC)
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[9]),
        ExecResult::Continue
    ));
    assert!(matches!(
        exec_word(&mut pxa255, &mut mem, words[3]),
        ExecResult::Continue
    ));
    assert_eq!(pxa255.regs[4], (-84i32) as u32);
    assert_eq!(pxa255.regs[5], 0xFFFF_FFFF);
}

// =============================================================================
// 2. Full `iwMMXt` & `iwMMXt2` Assembler + Semantic Reference Verification
// =============================================================================

#[test]
fn iwmmxt_and_iwmmxt2_instructions_match_reference_semantics_and_v1_v2_gates() {
    let words = assemble_words(
        "iwmmxt2",
        gnu_words::WMMX,
        &[
            "tmrc r0, wcid",                // 0
            "tmcrr wr2, r2, r3",            // 1
            "tmcrr wr3, r4, r5",            // 2
            "waddbss wr1, wr2, wr3",        // 3: signed saturating byte add + wCSSF
            "wsubbus wr4, wr2, wr3",        // 4: unsigned saturating byte sub + wCSSF
            "wcmpeqh wr5, wr2, wr3",        // 5: halfword compare eq + wCASF
            "tmrc r15, wcasf",              // 6: transfer top nibble of wCASF to CPSR!
            "wsllw wr6, wr2, #32",          // 7: iwMMXt2 immediate shift by #32!
            "wrorh wr7, wr2, #16",          // 8: iwMMXt2 immediate rotate by #16!
            "tmcr wcgr2, r6",               // 9: write wCGR2 (sets wCon.MUP)
            "wsrahg wr8, wr2, wcgr2",       // 10: shift right arithmetic by wCGR2
            "wpackhus wr9, wr2, wr3",       // 11: pack 16->8 unsigned sat
            "wunpckihb wr10, wr2, wr3",     // 12: interleave high bytes
            "wunpckelsb wr11, wr2",         // 13: sign-extend low bytes -> halfwords
            "waligni wr12, wr2, wr3, #3",   // 14: byte align (wR3:wR2) >> 24
            "wshufh wr13, wr2, #0x1B",      // 15: reverse 4 halfwords (0,1,2,3 -> 3,2,1,0)
            "wmaddsn wr14, wr2, wr3",       // 16: signed 16x16+16x16 -> 32 pair
            "wsadbz wr15, wr2, wr3",        // 17: 8-byte sum of absolute differences
            "wabsh wr1, wr2",               // 18: iwMMXt2 saturating abs (-32768 -> +32767!)
            "wqmulmr wr4, wr2, wr3",        // 19: iwMMXt2 Q15 rounded saturating multiply
            "waddsubhx wr5, wr2, wr3",      // 20: iwMMXt2 crossed saturating add/sub
            "wqmiatt wr14, wr2, wr3",       // 21: iwMMXt2 Q15 saturating MAC
            "torvsch r15",                  // 22: iwMMXt2 OR flags + saturation -> CPSR.V
            "wstrd wr13, [r7, #16]!",       // 23: pre-indexed 64-bit store
            "wldrd wr0, [r7, +r8, lsl #2]", // 24: iwMMXt2 reg-offset 64-bit load
            "tinsrh wr0, r9, #2",           // 25: insert halfword lane 2
            "textrmsh r10, wr0, #2",        // 26: signed extract halfword lane 2
            "tmovmskb r11, wr2",            // 27: 8-bit sign mask
            "tbcsth wr0, r9",               // 28: broadcast halfword
            "tmrrc r0, r1, wr0",            // 29: read 64-bit wR0
        ],
    );

    let mut mem = FlatMemory::new(0x10000, 0);

    // 1. Verify `iwMMXt` v1 reports `WCID_IWMMXT_V1` and rejects `iwMMXt2`-only instructions!
    let mut v1 = Armv7Cpu::new();
    v1.configure_isa(Aarch32Isa::Iwmmxt);
    // Before CPAR = 3, even TMRC wCID faults!
    assert!(matches!(
        exec_word(&mut v1, &mut mem, words[0]),
        ExecResult::Undefined
    ));
    v1.xscale.cpar = CPAR_CP0 | CPAR_CP1;
    assert!(matches!(
        exec_word(&mut v1, &mut mem, words[0]),
        ExecResult::Continue
    ));
    assert_eq!(v1.regs[0], WCID_IWMMXT_V1);
    for &v2_only in &[
        words[7], words[18], words[19], words[20], words[21], words[22], words[24],
    ] {
        assert!(
            matches!(exec_word(&mut v1, &mut mem, v2_only), ExecResult::Undefined),
            "iwMMXt v1 must reject iwMMXt2 encoding {v2_only:#010x}"
        );
    }

    // 2. Verify `iwMMXt2` v2 executes all instructions with exact lane-wise & flag semantics!
    let mut v2 = Armv7Cpu::new();
    v2.configure_isa(Aarch32Isa::Iwmmxt2);
    v2.xscale.cpar = CPAR_CP0 | CPAR_CP1;

    assert!(matches!(
        exec_word(&mut v2, &mut mem, words[0]),
        ExecResult::Continue
    ));
    assert_eq!(v2.regs[0], WCID_IWMMXT_V2);

    // Seed wR2 = 0x8000_7FFF_FF80_007F, wR3 = 0x8000_0001_0080_0010
    let a: u64 = 0x8000_7FFF_FF80_007F;
    let b: u64 = 0x8000_0001_0080_0010;
    v2.regs[2] = a as u32;
    v2.regs[3] = (a >> 32) as u32;
    v2.regs[4] = b as u32;
    v2.regs[5] = (b >> 32) as u32;
    exec_word(&mut v2, &mut mem, words[1]);
    exec_word(&mut v2, &mut mem, words[2]);
    assert_eq!(v2.xscale.wr[2], a);
    assert_eq!(v2.xscale.wr[3], b);
    assert_eq!(v2.xscale.wcon & WCON_CUP, WCON_CUP);

    // 3: waddbss wr1, wr2, wr3:
    // byte 0: 0x7F (127) + 0x10 (16) -> saturates to 0x7F (127), sets wCSSF bit 0!
    // byte 7: 0x80 (-128) + 0x80 (-128) -> saturates to 0x80 (-128), sets wCSSF bit 7!
    exec_word(&mut v2, &mut mem, words[3]);
    assert_eq!(v2.xscale.wr[1] & 0xFF, 0x7F);
    assert_eq!((v2.xscale.wr[1] >> 56) & 0xFF, 0x80);
    assert_ne!(v2.xscale.wcssf & 0x81, 0);

    // 4: wsubbus wr4, wr2, wr3: byte 1: 0x00 - 0x00 = 0; byte 2: 0x80 - 0x80 = 0; byte 3: 0xFF - 0x00 = 0xFF
    exec_word(&mut v2, &mut mem, words[4]);
    assert_eq!((v2.xscale.wr[4] >> 24) & 0xFF, 0xFF);

    // 5 & 6: wcmpeqh wr5, wr2, wr3; tmrc r15, wcasf
    // Halfword 3 (top): 0x8000 == 0x8000 -> 0xFFFF (N=1, Z=0 in top nibble of wCASF!)
    // Halfword 2: 0x7FFF != 0x0001 -> 0x0000
    exec_word(&mut v2, &mut mem, words[5]);
    assert_eq!(v2.xscale.wr[5] >> 48, 0xFFFF);
    assert_eq!((v2.xscale.wr[5] >> 32) & 0xFFFF, 0x0000);
    exec_word(&mut v2, &mut mem, words[6]);
    assert!(v2.cpsr.n && !v2.cpsr.z && !v2.cpsr.c && !v2.cpsr.v);

    // 7 & 8: wsllw wr6, wr2, #32 -> 0; wrorh wr7, wr2, #16 -> identity a!
    exec_word(&mut v2, &mut mem, words[7]);
    assert_eq!(v2.xscale.wr[6], 0);
    exec_word(&mut v2, &mut mem, words[8]);
    assert_eq!(v2.xscale.wr[7], a);

    // 9 & 10: tmcr wcgr2, r6 (=4); wsrahg wr8, wr2, wcgr2
    v2.regs[6] = 4;
    exec_word(&mut v2, &mut mem, words[9]);
    assert_eq!(v2.xscale.wcon & WCON_MUP, WCON_MUP);
    exec_word(&mut v2, &mut mem, words[10]);
    assert_eq!((v2.xscale.wr[8] >> 48) as u16, 0xF800); // (-32768i16 >> 4) == -2048 (0xF800)

    // 11..17: pack, unpack, align, shuffle, madd, sad
    exec_word(&mut v2, &mut mem, words[11]); // wpackhus
    assert_eq!(v2.xscale.wr[9] & 0xFF, 0x7F); // 0x007F -> 0x7F
    assert_eq!((v2.xscale.wr[9] >> 24) & 0xFF, 0x00); // 0x8000 (-32768) -> clamped to 0!
    exec_word(&mut v2, &mut mem, words[12]); // wunpckihb
    exec_word(&mut v2, &mut mem, words[13]); // wunpckelsb: 0x7F, 0x00, 0x80 (-128->0xFF80), 0xFF (-1->0xFFFF)
    assert_eq!(v2.xscale.wr[11], 0xFFFF_FF80_0000_007F);
    exec_word(&mut v2, &mut mem, words[14]); // waligni #3
    assert_eq!(
        v2.xscale.wr[12],
        (((u128::from(b) << 64) | u128::from(a)) >> 24) as u64
    );
    exec_word(&mut v2, &mut mem, words[15]); // wshufh #0x1B (reverse halfwords of a)
    assert_eq!(v2.xscale.wr[13], 0x007F_FF80_7FFF_8000);
    exec_word(&mut v2, &mut mem, words[16]); // wmaddsn
    let exp_madd0 = (0x007Fi32 * 0x0010i32 + (-128i32) * 0x0080i32) as u32;
    let exp_madd1 = (0x7FFFi32 * 1i32 + (-32768i32) * (-32768i32)) as u32;
    assert_eq!(v2.xscale.wr[14] as u32, exp_madd0);
    assert_eq!((v2.xscale.wr[14] >> 32) as u32, exp_madd1);
    exec_word(&mut v2, &mut mem, words[17]); // wsadbz
    let exp_sad: u32 = (0..8)
        .map(|i| (((a >> (i * 8)) & 0xFF) as u32).abs_diff(((b >> (i * 8)) & 0xFF) as u32))
        .sum();
    assert_eq!(v2.xscale.wr[15], u64::from(exp_sad));

    // 18..22: iwMMXt2 WABSH (-32768 -> +32767!), WQMULMR (-32768 * -32768 -> +32767!), WADDSUBHX, WQMIATT, TORVSCH
    v2.xscale.wcssf = 0;
    exec_word(&mut v2, &mut mem, words[18]);
    assert_eq!((v2.xscale.wr[1] >> 48) as u16, 0x7FFF);
    assert_ne!(v2.xscale.wcssf & 0xC0, 0);
    exec_word(&mut v2, &mut mem, words[19]);
    assert_eq!((v2.xscale.wr[4] >> 48) as u16, 0x7FFF); // Q15 (-1.0 * -1.0) saturates to +32767!
    exec_word(&mut v2, &mut mem, words[20]);
    exec_word(&mut v2, &mut mem, words[21]);
    v2.cpsr.v = false;
    exec_word(&mut v2, &mut mem, words[22]); // torvsch r15 -> sees sticky saturation -> CPSR.V = 1!
    assert!(v2.cpsr.v);

    // 23..29: wstrd [r7, #16]!, wldrd [r7, +r8, lsl #2], tinsrh, textrmsh, tmovmskb, tbcsth, tmrrc
    v2.regs[7] = 0x2000;
    v2.regs[8] = 0; // [0x2010 + 0]
    exec_word(&mut v2, &mut mem, words[23]);
    assert_eq!(v2.regs[7], 0x2010);
    exec_word(&mut v2, &mut mem, words[24]);
    assert_eq!(v2.xscale.wr[0], 0x007F_FF80_7FFF_8000);

    v2.regs[9] = 0x0000_CAFE;
    exec_word(&mut v2, &mut mem, words[25]); // tinsrh wr0, r9, #2
    exec_word(&mut v2, &mut mem, words[26]); // textrmsh r10, wr0, #2
    assert_eq!(v2.regs[10], 0xFFFF_CAFE); // sign-extended from 0xCAFE!
    exec_word(&mut v2, &mut mem, words[27]); // tmovmskb r11, wr2 (bytes 7=0x80, 4=0xFF, 3=0xFF, 2=0x80 -> 0b1001_1100 = 0x9C)
    assert_eq!(v2.regs[11], 0x9C);
    exec_word(&mut v2, &mut mem, words[28]); // tbcsth wr0, r9 (0xCAFE)
    exec_word(&mut v2, &mut mem, words[29]); // tmrrc r0, r1, wr0
    assert_eq!(v2.regs[0], 0xCAFE_CAFE);
    assert_eq!(v2.regs[1], 0xCAFE_CAFE);
}

// =============================================================================
// 3. `arm-none-eabi-gcc -mcpu=iwmmxt2 -O2` Compiled C+WMMX2 Kernel & RAXA3207 Snapshot
// =============================================================================

#[test]
fn gcc_compiled_iwmmxt2_dsp_kernel_runs_on_vcpu_and_roundtrips_raxa3207_snapshot() {
    // Compile a real freestanding C + inline WMMX2 assembly kernel with `arm-none-eabi-gcc -mcpu=iwmmxt2 -O2`:
    // Computes 16-tap Q15 / signed-16 dot product + byte SAD over two buffers in RAM, then halts via WFI.
    let c_src = r#"
        typedef unsigned int u32;
        typedef short i16;
        typedef unsigned char u8;

        __attribute__((naked, section(".text.entry")))
        void _start(void) {
            __asm__ volatile(
                "mov sp, #0x18000\n"
                "mov r0, #3\n"
                "mcr p15, 0, r0, c15, c1, 0\n" /* Enable CP0 & CP1 in CPAR */
                "bl wmmx2_kernel\n"
                "mov r4, #0x14000\n"
                "str r0, [r4, #0]\n"
                "str r1, [r4, #4]\n"
                "mcr p15, 0, r0, c7, c0, 4\n"  /* ARMv5 WFI */
            );
        }

        __attribute__((noinline))
        unsigned long long wmmx2_kernel(void) {
            const i16 *x = (const i16 *)0x12000;
            const i16 *y = (const i16 *)0x12100;
            const u8  *p = (const u8  *)0x12200;
            const u8  *q = (const u8  *)0x12300;

            __asm__ volatile("wzero wr0\n wzero wr5\n");
            for (int i = 0; i < 16; i += 4) {
                const i16 *xp = x + i;
                const i16 *yp = y + i;
                __asm__ volatile(
                    "wldrd wr1, [%0]\n"
                    "wldrd wr2, [%1]\n"
                    "wmacs wr0, wr1, wr2\n"
                    :
                    : "r"(xp), "r"(yp)
                    : "memory"
                );
            }
            for (int j = 0; j < 32; j += 8) {
                const u8 *pp = p + j;
                const u8 *qp = q + j;
                __asm__ volatile(
                    "wldrd wr3, [%0]\n"
                    "wldrd wr4, [%1]\n"
                    "wsadb wr5, wr3, wr4\n"
                    :
                    : "r"(pp), "r"(qp)
                    : "memory"
                );
            }
            u32 mac_lo, mac_hi, sad_lo, sad_hi;
            __asm__ volatile(
                "tmrrc %0, %1, wr0\n"
                "tmrrc %2, %3, wr5\n"
                : "=r"(mac_lo), "=r"(mac_hi), "=r"(sad_lo), "=r"(sad_hi)
            );
            u32 combined_lo = mac_lo ^ sad_lo;
            u32 combined_hi = mac_hi + sad_lo;
            return ((unsigned long long)combined_hi << 32) | combined_lo;
        }
    "#;

    let mem = Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), 0x30000)]).unwrap());
    let entry_pc = if has_tool("arm-none-eabi-gcc") {
        let dir = std::env::temp_dir();
        let tag = format!("rax_gcc_iwmmxt2_{}", std::process::id());
        let c_path = dir.join(format!("{tag}.c"));
        let elf_path = dir.join(format!("{tag}.elf"));
        std::fs::write(&c_path, c_src).unwrap();

        let gcc = Command::new("arm-none-eabi-gcc")
            .args([
                "-mcpu=iwmmxt2",
                "-O2",
                "-nostdlib",
                "-Wl,-Ttext=0x1000,-e,_start",
            ])
            .arg(&c_path)
            .arg("-o")
            .arg(&elf_path)
            .output()
            .expect("arm-none-eabi-gcc must be installed");
        assert!(
            gcc.status.success(),
            "arm-none-eabi-gcc -mcpu=iwmmxt2 failed:\n{}",
            String::from_utf8_lossy(&gcc.stderr)
        );

        let elf_bytes = std::fs::read(&elf_path).unwrap();
        let _ = std::fs::remove_file(&c_path);
        let _ = std::fs::remove_file(&elf_path);

        let elf = goblin::elf::Elf::parse(&elf_bytes).unwrap();

        for ph in &elf.program_headers {
            if ph.p_type == goblin::elf::program_header::PT_LOAD && ph.p_filesz > 0 {
                let start = ph.p_offset as usize;
                let end = start + (ph.p_filesz as usize);
                mem.write_slice(&elf_bytes[start..end], GuestAddress(ph.p_vaddr))
                    .unwrap();
            }
        }
        elf.entry
    } else {
        eprintln!("Replaying Arm GCC 15.2.Rel1 iwMMXt2 kernel");
        for (index, word) in gnu_words::KERNEL.iter().enumerate() {
            mem.write_obj(word.to_le_bytes(), GuestAddress(0x1000 + 4 * index as u64))
                .unwrap();
        }
        0x1070
    };

    // Populate deterministic test vectors x[16], y[16], p[32], q[32] and compute Rust reference:
    let mut exp_mac: i64 = 0;
    for i in 0..16i16 {
        let xv: i16 = (i * 317 - 1900) as i16;
        let yv: i16 = (-i * 521 + 1100) as i16;
        mem.write_obj(xv.to_le_bytes(), GuestAddress(0x12000 + (i as u64) * 2))
            .unwrap();
        mem.write_obj(yv.to_le_bytes(), GuestAddress(0x12100 + (i as u64) * 2))
            .unwrap();
        exp_mac += i64::from(xv) * i64::from(yv);
    }
    let mut exp_sad: u32 = 0;
    for j in 0..32u32 {
        let pv: u8 = ((j * 73 + 19) & 0xFF) as u8;
        let qv: u8 = ((j * 131 + 211) & 0xFF) as u8;
        mem.write_obj([pv], GuestAddress(0x12200 + u64::from(j)))
            .unwrap();
        mem.write_obj([qv], GuestAddress(0x12300 + u64::from(j)))
            .unwrap();
        exp_sad += u32::from(pv).abs_diff(u32::from(qv));
    }

    let mut vcpu = Aarch32Vcpu::new(0, mem.clone());
    vcpu.configure_fp_profile(Aarch32Isa::Iwmmxt2);
    vcpu.set_current_pc(entry_pc).unwrap();

    // Step 18 instructions (mid-WMMX2 loop with active wR0..wR5 and CPAR=3!), snapshot via RAXA3207,
    // restore into a fresh vCPU, and run to completion!
    for _ in 0..18 {
        assert!(vcpu.step_insn().unwrap().is_none());
    }
    let snap = vcpu.save_context().unwrap();
    assert!(snap.starts_with(b"RAXA3207"));

    let mut restored = Aarch32Vcpu::new(0, mem.clone());
    restored.configure_fp_profile(Aarch32Isa::Iwmmxt2);
    restored.restore_context(&snap).unwrap();
    let exit = restored.run().unwrap();
    assert!(matches!(exit, crate::vm::vcpu::VcpuExit::Hlt));

    let out_lo = u32::from_le_bytes(mem.read_obj(GuestAddress(0x14000)).unwrap());
    let out_hi = u32::from_le_bytes(mem.read_obj(GuestAddress(0x14004)).unwrap());
    let mac_u64 = exp_mac as u64;
    assert_eq!(out_lo, (mac_u64 as u32) ^ exp_sad);
    assert_eq!(out_hi, ((mac_u64 >> 32) as u32).wrapping_add(exp_sad));
}

#[test]
fn full_185_instruction_gnu_assembler_iwmmxt2_catalog_executes_cleanly() {
    let catalog: &[&str] = &[
        "wand wr1, wr2, wr3",
        "wandn wr1, wr2, wr3",
        "wor wr1, wr2, wr3",
        "wxor wr1, wr2, wr3",
        "wzero wr1",
        "wmov wr1, wr2",
        "waddb wr1, wr2, wr3",
        "waddh wr1, wr2, wr3",
        "waddw wr1, wr2, wr3",
        "waddbss wr1, wr2, wr3",
        "waddhss wr1, wr2, wr3",
        "waddwss wr1, wr2, wr3",
        "waddbus wr1, wr2, wr3",
        "waddhus wr1, wr2, wr3",
        "waddwus wr1, wr2, wr3",
        "wsubb wr1, wr2, wr3",
        "wsubh wr1, wr2, wr3",
        "wsubw wr1, wr2, wr3",
        "wsubbss wr1, wr2, wr3",
        "wsubhss wr1, wr2, wr3",
        "wsubwss wr1, wr2, wr3",
        "wsubbus wr1, wr2, wr3",
        "wsubhus wr1, wr2, wr3",
        "wsubwus wr1, wr2, wr3",
        "wcmpeqb wr1, wr2, wr3",
        "wcmpeqh wr1, wr2, wr3",
        "wcmpeqw wr1, wr2, wr3",
        "wcmpgtub wr1, wr2, wr3",
        "wcmpgtuh wr1, wr2, wr3",
        "wcmpgtuw wr1, wr2, wr3",
        "wcmpgtsb wr1, wr2, wr3",
        "wcmpgtsh wr1, wr2, wr3",
        "wcmpgtsw wr1, wr2, wr3",
        "wmaxub wr1, wr2, wr3",
        "wmaxuh wr1, wr2, wr3",
        "wmaxuw wr1, wr2, wr3",
        "wmaxsb wr1, wr2, wr3",
        "wmaxsh wr1, wr2, wr3",
        "wmaxsw wr1, wr2, wr3",
        "wminub wr1, wr2, wr3",
        "wminuh wr1, wr2, wr3",
        "wminuw wr1, wr2, wr3",
        "wminsb wr1, wr2, wr3",
        "wminsh wr1, wr2, wr3",
        "wminsw wr1, wr2, wr3",
        "wavg2b wr1, wr2, wr3",
        "wavg2h wr1, wr2, wr3",
        "wavg2br wr1, wr2, wr3",
        "wavg2hr wr1, wr2, wr3",
        "wsllh wr1, wr2, wr3",
        "wsllw wr1, wr2, wr3",
        "wslld wr1, wr2, wr3",
        "wsllhg wr1, wr2, wcgr2",
        "wsllwg wr1, wr2, wcgr2",
        "wslldg wr1, wr2, wcgr2",
        "wsrlh wr1, wr2, wr3",
        "wsrlw wr1, wr2, wr3",
        "wsrld wr1, wr2, wr3",
        "wsrlhg wr1, wr2, wcgr2",
        "wsrlwg wr1, wr2, wcgr2",
        "wsrldg wr1, wr2, wcgr2",
        "wsrah wr1, wr2, wr3",
        "wsraw wr1, wr2, wr3",
        "wsrad wr1, wr2, wr3",
        "wsrahg wr1, wr2, wcgr2",
        "wsrawg wr1, wr2, wcgr2",
        "wsradg wr1, wr2, wcgr2",
        "wrorh wr1, wr2, wr3",
        "wrorw wr1, wr2, wr3",
        "wrord wr1, wr2, wr3",
        "wrorhg wr1, wr2, wcgr2",
        "wrorwg wr1, wr2, wcgr2",
        "wrordg wr1, wr2, wcgr2",
        "wsllh wr1, wr2, #5",
        "wsllw wr1, wr2, #32",
        "wslld wr1, wr2, #31",
        "wsrlh wr1, wr2, #5",
        "wsrlw wr1, wr2, #15",
        "wsrld wr1, wr2, #16",
        "wsrah wr1, wr2, #5",
        "wsraw wr1, wr2, #15",
        "wsrad wr1, wr2, #16",
        "wrorh wr1, wr2, #16",
        "wrorw wr1, wr2, #32",
        "wrord wr1, wr2, #15",
        "wpackhss wr1, wr2, wr3",
        "wpackwss wr1, wr2, wr3",
        "wpackdss wr1, wr2, wr3",
        "wpackhus wr1, wr2, wr3",
        "wpackwus wr1, wr2, wr3",
        "wpackdus wr1, wr2, wr3",
        "wunpckihb wr1, wr2, wr3",
        "wunpckihh wr1, wr2, wr3",
        "wunpckihw wr1, wr2, wr3",
        "wunpckilb wr1, wr2, wr3",
        "wunpckilh wr1, wr2, wr3",
        "wunpckilw wr1, wr2, wr3",
        "wunpckehsb wr1, wr2",
        "wunpckehsh wr1, wr2",
        "wunpckehsw wr1, wr2",
        "wunpckehub wr1, wr2",
        "wunpckehuh wr1, wr2",
        "wunpckehuw wr1, wr2",
        "wunpckelsb wr1, wr2",
        "wunpckelsh wr1, wr2",
        "wunpckelsw wr1, wr2",
        "wunpckelub wr1, wr2",
        "wunpckeluh wr1, wr2",
        "wunpckeluw wr1, wr2",
        "waligni wr1, wr2, wr3, #5",
        "walignr0 wr1, wr2, wr3",
        "walignr3 wr1, wr2, wr3",
        "wshufh wr1, wr2, #0xE4",
        "wmulul wr1, wr2, wr3",
        "wmulsl wr1, wr2, wr3",
        "wmulum wr1, wr2, wr3",
        "wmulsm wr1, wr2, wr3",
        "wmaddsn wr1, wr2, wr3",
        "wmaddun wr1, wr2, wr3",
        "wsadb wr1, wr2, wr3",
        "wsadh wr1, wr2, wr3",
        "wsadbz wr1, wr2, wr3",
        "wsadhz wr1, wr2, wr3",
        "waccb wr1, wr2",
        "wacch wr1, wr2",
        "waccw wr1, wr2",
        "wmacs wr1, wr2, wr3",
        "wmacu wr1, wr2, wr3",
        "wmacsz wr1, wr2, wr3",
        "wmacuz wr1, wr2, wr3",
        "wabsb wr1, wr2",
        "wabsh wr1, wr2",
        "wabsw wr1, wr2",
        "waddsubhx wr1, wr2, wr3",
        "wsubaddhx wr1, wr2, wr3",
        "wavg4 wr1, wr2, wr3",
        "wavg4r wr1, wr2, wr3",
        "wmerge wr1, wr2, wr3, #5",
        "wmiabb wr1, wr2, wr3",
        "wmiabt wr1, wr2, wr3",
        "wmiatb wr1, wr2, wr3",
        "wmiatt wr1, wr2, wr3",
        "wmiabbn wr1, wr2, wr3",
        "wmiabtn wr1, wr2, wr3",
        "wmiatbn wr1, wr2, wr3",
        "wmiattn wr1, wr2, wr3",
        "wmiawbb wr1, wr2, wr3",
        "wmiawbt wr1, wr2, wr3",
        "wmiawtb wr1, wr2, wr3",
        "wmiawtt wr1, wr2, wr3",
        "wmiawbbn wr1, wr2, wr3",
        "wmiawbtn wr1, wr2, wr3",
        "wmiawtbn wr1, wr2, wr3",
        "wmiawttn wr1, wr2, wr3",
        "wqmiabb wr1, wr2, wr3",
        "wqmiabt wr1, wr2, wr3",
        "wqmiatb wr1, wr2, wr3",
        "wqmiatt wr1, wr2, wr3",
        "wqmiabbn wr1, wr2, wr3",
        "wqmiabtn wr1, wr2, wr3",
        "wqmiatbn wr1, wr2, wr3",
        "wqmiattn wr1, wr2, wr3",
        "wqmulm wr1, wr2, wr3",
        "wqmulmr wr1, wr2, wr3",
        "wqmulwm wr1, wr2, wr3",
        "wqmulwmr wr1, wr2, wr3",
        "wmulwum wr1, wr2, wr3",
        "wmulwsm wr1, wr2, wr3",
        "wmulwumr wr1, wr2, wr3",
        "wmulwsmr wr1, wr2, wr3",
        "wmulwl wr1, wr2, wr3",
        "wmaddsx wr1, wr2, wr3",
        "wmaddux wr1, wr2, wr3",
        "waddbhusm wr1, wr2, wr3",
        "waddbhusl wr1, wr2, wr3",
        "wldrb wr1, [r2, #7]",
        "wstrb wr1, [r2, #7]",
        "wldrh wr1, [r2, #14]",
        "wstrh wr1, [r2, #14]",
        "wldrw wr1, [r2, #28]",
        "wstrw wr1, [r2, #28]",
        "wldrw wcgr1, [r2, #12]",
        "wstrw wcgr1, [r2, #12]",
        "wldrd wr1, [r2, #32]",
        "wstrd wr1, [r2, #32]",
        "wldrd wr1, [r2, +r3, lsl #2]",
        "wstrd wr1, [r2, +r3, lsl #2]",
        "torcb r15",
        "torch r15",
        "torcw r15",
        "torvscb r15",
        "torvsch r15",
        "torvscw r15",
    ];

    let words = assemble_words("iwmmxt2", gnu_words::CATALOG, catalog);
    assert_eq!(words.len(), catalog.len());

    let mut mem = FlatMemory::new(0x10000, 0);
    let mut cpu = Armv7Cpu::new();
    cpu.configure_isa(Aarch32Isa::Iwmmxt2);
    cpu.xscale.cpar = CPAR_CP0 | CPAR_CP1;
    cpu.regs[2] = 0x2000;
    cpu.regs[3] = 8;

    for (idx, (&asm, &raw)) in catalog.iter().zip(words.iter()).enumerate() {
        let res = exec_word(&mut cpu, &mut mem, raw);
        assert!(
            matches!(res, ExecResult::Continue),
            "catalog[{idx}] `{asm}` ({raw:#010x}) failed with {res:?}"
        );
    }
}
