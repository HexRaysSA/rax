//! Pre-ARMv6 (`ARMv4`, `ARMv4T`, `ARMv5TE`, `ARMv5TEJ`/ARM926EJ-S, `XScale`,
//! `iwMMXt2`) Linux user-mode ABI tests:
//!
//! - `.ARM.attributes` (`SHT_ARM_ATTRIBUTES`) auto-detection;
//! - `AT_PLATFORM` (`"v4l"` / `"v5l"`), `AT_HWCAP`, and `uname.machine`;
//! - pre-v6 `[vectors]` kuser helpers (`__kuser_get_tls` + `[0xffff0ff0]`,
//!   host-atomic `__kuser_cmpxchg` & `__kuser_cmpxchg64`, `__kuser_memory_barrier`,
//!   and `mov pc, lr` on `ARMv4` vs Thumb-interworking `bx lr` on `ARMv4T+`);
//! - `SWP`/`SWPB`, `VFP9-S` user-space VFPv2, and fail-closed `SIGILL` on
//!   post-v5 encodings (`MOVW`, `BX` on `ARMv4`);
//! - `CONFIG_OABI_COMPAT` (`e_flags == 0`, `SWI 0x900000 + nr` and `0x9f0000 + nr`);
//! - live cross-compiled ELF + `qemu-arm -cpu arm926` differential parity.

use std::process::Command;

use super::super::harness::{ARM_EABI5_HARD_FLOAT, CODE, DATA};
use super::super::loader::{Seg, image32};
use crate::config::Aarch32Isa;
use crate::user::console::{CapturedConsole, Console, OutputStream};
use crate::user::image::elf::{EM_ARM, ET_EXEC, ElfClass, PF_R, PF_W, PF_X};
use crate::user::linux::abi::{AARCH32_VECTORS_BASE, LinuxAbi};
use crate::user::linux::arch::arm_prev6::{self, KUSER_TLS_WORD_ADDR, hwcap32};
use crate::user::linux::arch::{CpuEvent, GuestCpu};
use crate::user::linux::loader::ImageFile;
use crate::user::linux::signal::{SIGILL, SIGSEGV, code};
use crate::user::linux::{ExitStatus, LinuxConfig, LinuxProcess};

fn spawn_arm_process(
    arm_isa: Option<Aarch32Isa>,
    oabi: bool,
    code_bytes: &[u8],
    thumb_entry: bool,
) -> (LinuxProcess, CapturedConsole) {
    let segs = [
        Seg::load(CODE, 0, 0x2000, 0x2000, PF_R | PF_X),
        Seg::load(DATA, 0x2000, 0x1000, 0x2000, PF_R | PF_W),
    ];
    let entry = ((CODE + 0x1000) as u32) | u32::from(thumb_entry);
    let mut bytes = image32(EM_ARM, ET_EXEC, entry, &segs);
    let e_flags = if oabi { 0u32 } else { ARM_EABI5_HARD_FLOAT };
    bytes[36..40].copy_from_slice(&e_flags.to_le_bytes());

    let console = CapturedConsole::new(Vec::new(), 1 << 20).unwrap();
    let mut config =
        LinuxConfig::embedded("/prog", vec![b"prog".to_vec()], vec![], vec![], 1 << 20).unwrap();
    config.console = Console::Captured(console.clone());
    config.seed = Some(7);
    config.cpu.arm_isa = arm_isa;

    let proc = LinuxProcess::spawn(config, ImageFile::new(bytes, "/prog")).unwrap();
    proc.state
        .space
        .write_raw(CODE + 0x1000, code_bytes)
        .unwrap();
    (proc, console)
}

fn drain_stdout(console: &CapturedConsole) -> Vec<u8> {
    let mut buf = vec![0u8; 4096];
    let n = console.drain(OutputStream::Stdout, &mut buf).unwrap();
    buf.truncate(n);
    buf
}

fn read_u32(proc: &LinuxProcess, addr: u64) -> u32 {
    let mut b = [0u8; 4];
    proc.state.space.read_raw(addr, &mut b).unwrap();
    u32::from_le_bytes(b)
}

fn read_u64(proc: &LinuxProcess, addr: u64) -> u64 {
    let mut b = [0u8; 8];
    proc.state.space.read_raw(addr, &mut b).unwrap();
    u64::from_le_bytes(b)
}

fn words(ws: &[u32]) -> Vec<u8> {
    ws.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[test]
fn armv4_personality_uses_mov_pc_lr_kuser_helpers_and_rejects_bx() {
    // Program on ARMv4 (SA-1100):
    // 1. SWP r3, r1, [r2]
    // 2. Call __kuser_get_tls (0xffff0fe0) via `mov lr, pc; mov pc, r8`
    // 3. Call __kuser_cmpxchg (0xffff0fc0) — first succeeding, then failing
    // 4. Execute `bx lr` (0xe12f_ff1e) -> must raise SIGILL on ARMv4!
    let prog = words(&[
        0xe59f_2034, // [0]  ldr r2, [pc, #52] -> [15] DATA
        0xe3a0_105a, // [1]  mov r1, #0x5a
        0xe102_3091, // [2]  swp r3, r1, [r2] (r3 = old [DATA], [DATA] = 0x5a)
        0xe582_3004, // [3]  str r3, [r2, #4]
        0xe59f_8028, // [4]  ldr r8, [pc, #40] -> [16] 0xffff0fe0 (__kuser_get_tls)
        0xe1a0_e00f, // [5]  mov lr, pc
        0xe1a0_f008, // [6]  mov pc, r8
        0xe582_0008, // [7]  str r0, [r2, #8] (TLS value)
        0xe59f_801c, // [8]  ldr r8, [pc, #28] -> [17] 0xffff0fc0 (__kuser_cmpxchg)
        0xe3a0_005a, // [9]  mov r0, #0x5a (expected)
        0xe3a0_10a5, // [10] mov r1, #0xa5 (desired)
        0xe1a0_e00f, // [11] mov lr, pc
        0xe1a0_f008, // [12] mov pc, r8 -> succeeds: r0 == 0, C == 1, [DATA] == 0xa5
        0xe582_000c, // [13] str r0, [r2, #12]
        0xe12f_ff1e, // [14] bx lr -> SIGILL on ARMv4!
        DATA as u32, // [15]
        0xffff_0fe0, // [16]
        0xffff_0fc0, // [17]
    ]);

    let (mut proc, _console) = spawn_arm_process(Some(Aarch32Isa::V4), false, &prog, false);
    let caps = proc.threads[0].cpu.caps();
    assert_eq!(caps.platform, Some("v4l"));
    assert_eq!(
        caps.hwcap,
        hwcap32::SWP | hwcap32::HALF | hwcap32::FAST_MULT
    );
    // Verify [vectors] uses `mov pc, lr` (0xe1a0_f00e), NOT `bx lr`!
    assert_eq!(read_u32(&proc, 0xffff_0fe4), 0xe1a0_f00e);
    assert_eq!(read_u32(&proc, 0xffff_0fc4), 0xe1a0_f00e);
    assert_eq!(read_u32(&proc, 0xffff_0ffc), 5);

    proc.state
        .space
        .write_raw(DATA, &0x1122_3344u32.to_le_bytes())
        .unwrap();
    proc.threads[0].cpu.set_thread_pointer(0xdead_beef);
    assert_eq!(read_u32(&proc, KUSER_TLS_WORD_ADDR), 0xdead_beef);

    let status = proc.run();
    match status {
        ExitStatus::Signaled { info, .. } => {
            assert_eq!(info.signo, SIGILL);
            assert_eq!(info.code, code::ILL_ILLOPC);
        }
        other => panic!("expected SIGILL on ARMv4 BX LR, got {other:?}"),
    }
    assert_eq!(read_u32(&proc, DATA), 0xa5);
    assert_eq!(read_u32(&proc, DATA + 4), 0x1122_3344);
    assert_eq!(read_u32(&proc, DATA + 8), 0xdead_beef);
    assert_eq!(read_u32(&proc, DATA + 12), 0);
}

#[test]
fn arm926ejs_kuser_tls_cmpxchg_cmpxchg64_vfp9s_thumb_interwork_and_movw_sigill() {
    // Test:
    // 1. ARM926EJ-S (`V5TEJ`) capabilities (`v5l`, SWP|HALF|THUMB|FAST_MULT|VFP|EDSP|JAVA)
    // 2. Direct `__kuser_cmpxchg` (success + failure + CPSR.C + SIGSEGV on unmapped ptr)
    // 3. Direct `__kuser_cmpxchg64` on both 8-byte aligned AND OABI 4-byte-aligned (`DATA + 4`) targets
    // 4. Thumb-1 caller invoking `0xffff0fe0` (`__kuser_get_tls`) via `bx` and returning to Thumb!
    // 5. VFP9-S `vadd.f32 s0, s1, s2` (`0xee30_0a81`) works in user mode, while ARMv7 `movw` faults with SIGILL!
    let patched = words(&[
        0xe1a0_0000, // [0]  nop
        0xe59f_405c, // [1]  ldr r4, [pc, #92] -> [26] 0x3fc00000 (1.5f)
        0xe59f_505c, // [2]  ldr r5, [pc, #92] -> [27] 0x40100000 (2.25f)
        0xee00_4a90, // [3]  vmov s1, r4
        0xee01_5a10, // [4]  vmov s2, r5
        0xee30_0a81, // [5]  vadd.f32 s0, s1, s2 -> 3.75f (0x40700000)
        0xee10_6a10, // [6]  vmov r6, s0
        0xe59f_704c, // [7]  ldr r7, [pc, #76] -> [28] DATA
        0xe587_6000, // [8]  str r6, [DATA + 0]
        0xe287_0010, // [9]  add r0, r7, #16 (old_ptr)
        0xe287_1018, // [10] add r1, r7, #24 (new_ptr)
        0xe287_2004, // [11] add r2, r7, #4  (target_ptr: 4-byte aligned, & 7 == 4!)
        0xe59f_803c, // [12] ldr r8, [pc, #60] -> [29] 0xffff0f60
        0xe12f_ff38, // [13] blx r8 -> should succeed: r0 = 0, C = 1
        0xe587_0020, // [14] str r0, [DATA + 32]
        0xe287_0010, // [15] add r0, r7, #16
        0xe287_1018, // [16] add r1, r7, #24
        0xe287_2004, // [17] add r2, r7, #4
        0xe12f_ff38, // [18] blx r8 -> should fail: r0 = 0xffff_ffff, C = 0
        0xe587_0024, // [19] str r0, [DATA + 36]
        0xe28f_8005, // [20] add r8, pc, #5 -> byte 92 + 1 ([23] Thumb)
        0xe12f_ff18, // [21] bx r8
        0xe1a0_0000, // [22] nop
        0x62b8_47c8, // [23] Thumb: blx r9 (0x47c8); str r0, [r7, #40] (0x62b8)
        0x46c0_4778, // [24] Thumb: bx pc (0x4778 -> [25] ARM); nop (0x46c0)
        0xe301_0234, // [25] ARMv7 movw r0, #0x1234 -> SIGILL on ARM926EJ-S!
        0x3fc0_0000, // [26]
        0x4010_0000, // [27]
        DATA as u32, // [28]
        0xffff_0f60, // [29]
    ]);

    let (mut proc, _console) = spawn_arm_process(Some(Aarch32Isa::V5TEJ), false, &patched, false);
    let caps = proc.threads[0].cpu.caps();
    assert_eq!(caps.platform, Some("v5l"));
    assert_eq!(
        caps.hwcap,
        hwcap32::SWP
            | hwcap32::HALF
            | hwcap32::THUMB
            | hwcap32::FAST_MULT
            | hwcap32::VFP
            | hwcap32::EDSP
            | hwcap32::JAVA
    );

    // Seed DATA + 4 (64-bit target), DATA + 16 (expected), DATA + 24 (desired), and r9 = 0xffff0fe0.
    let init64 = 0x0123_4567_89ab_cdefu64;
    let next64 = 0xfedc_ba98_7654_3210u64;
    proc.state
        .space
        .write_raw(DATA + 4, &init64.to_le_bytes())
        .unwrap();
    proc.state
        .space
        .write_raw(DATA + 16, &init64.to_le_bytes())
        .unwrap();
    proc.state
        .space
        .write_raw(DATA + 24, &next64.to_le_bytes())
        .unwrap();
    proc.threads[0].cpu.set_thread_pointer(0x55aa_1234);
    if let GuestCpu::Arm(cpu) = &mut proc.threads[0].cpu {
        cpu.core_mut().regs[9] = 0xffff_0fe0;
    }

    let status = proc.run();
    match status {
        ExitStatus::Signaled { info, .. } => {
            assert_eq!(info.signo, SIGILL);
            assert_eq!(info.code, code::ILL_ILLOPC);
        }
        other => panic!("expected SIGILL on ARMv7 MOVW under ARM926EJ-S, got {other:?}"),
    }
    assert_eq!(read_u32(&proc, DATA), 0x4070_0000); // 1.5 + 2.25 = 3.75f
    assert_eq!(read_u64(&proc, DATA + 4), next64);
    assert_eq!(read_u32(&proc, DATA + 32), 0);
    assert_eq!(read_u32(&proc, DATA + 36), 0xffff_ffff);
    assert_eq!(read_u32(&proc, DATA + 40), 0x55aa_1234);
}

#[test]
fn kuser_cmpxchg_faults_with_sigsegv_on_unmapped_pointer() {
    let prog = words(&[
        0xe3a0_0000, // mov r0, #0
        0xe3a0_1001, // mov r1, #1
        0xe3a0_2000, // mov r2, #0 (unmapped NULL pointer)
        0xe59f_3000, // ldr r3, [pc, #0] -> 0xffff0fc0
        0xe12f_ff33, // blx r3
        0xffff_0fc0,
    ]);
    let (mut proc, _) = spawn_arm_process(Some(Aarch32Isa::V5TEJ), false, &prog, false);
    let ev = proc.threads[0].cpu.run(32);
    match ev {
        CpuEvent::Signal(info, _) => {
            assert_eq!(info.signo, SIGSEGV);
            assert_eq!(info.code, code::SEGV_MAPERR);
            assert_eq!(proc.threads[0].cpu.pc(), AARCH32_VECTORS_BASE + 0x0fc0);
        }
        other => panic!("expected SIGSEGV from kuser_cmpxchg(NULL), got {other:?}"),
    }
}

#[test]
fn oabi_elf_admission_and_swi_900000_syscalls_execute_on_prev6() {
    // Default arm64-compat rejects OABI (`e_flags == 0`); pre-v6 admits it.
    assert_eq!(LinuxAbi::from_elf(EM_ARM, Some(ElfClass::Elf32), 0), None);
    assert_eq!(
        LinuxAbi::from_elf_with_arm_isa(EM_ARM, Some(ElfClass::Elf32), 0, Some(Aarch32Isa::V5TEJ)),
        Some(LinuxAbi::Arm)
    );
    // 26-bit legacy OABI (`EF_ARM_APCS_26 = 0x08`) and `EF_ARM_BE8 = 0x0080_0000` stay rejected.
    assert_eq!(
        LinuxAbi::from_elf_with_arm_isa(
            EM_ARM,
            Some(ElfClass::Elf32),
            0x08,
            Some(Aarch32Isa::V5TEJ)
        ),
        None
    );

    // OABI program with `r7 = 0xdeadbeef` (proving syscall number comes from
    // `SWI 0x900000 + nr` immediate, NOT `r7`!):
    // 1. `SWI 0x9f0005` (`ARM_NR_SET_TLS`, r0 = 0x1357_2468)
    // 2. Call `__kuser_get_tls` (`0xffff0fe0`), verify r0 == 0x1357_2468
    // 3. `SWI 0x900004` (`write(1, msg, 8)`)
    // 4. `SWI 0x900001` (`exit(42)`)
    let prog = words(&[
        0xe59f_7034,                   // [0]  ldr r7, [pc, #52] -> [15] 0xdeadbeef
        0xe59f_0034,                   // [1]  ldr r0, [pc, #52] -> [16] 0x13572468
        0xef9f_0005,                   // [2]  swi 0x9f0005 (OABI ARM_NR_SET_TLS)
        0xe59f_3030,                   // [3]  ldr r3, [pc, #48] -> [17] 0xffff0fe0
        0xe12f_ff33,                   // [4]  blx r3
        0xe59f_4024,                   // [5]  ldr r4, [pc, #36] -> [16] 0x13572468
        0xe150_0004,                   // [6]  cmp r0, r4
        0x13a0_0063,                   // [7]  movne r0, #99
        0x1f90_0001,                   // [8]  swine 0x900001 (exit 99 on mismatch)
        0xe3a0_0001,                   // [9]  mov r0, #1 (stdout)
        0xe28f_1018,                   // [10] add r1, pc, #24 -> [18] "OABI-OK\n"
        0xe3a0_2008,                   // [11] mov r2, #8
        0xef90_0004,                   // [12] swi 0x900004 (OABI write)
        0xe3a0_002a,                   // [13] mov r0, #42
        0xef90_0001,                   // [14] swi 0x900001 (OABI exit)
        0xdead_beef,                   // [15]
        0x1357_2468,                   // [16]
        0xffff_0fe0,                   // [17]
        u32::from_le_bytes(*b"OABI"),  // [18]
        u32::from_le_bytes(*b"-OK\n"), // [19]
    ]);

    let (mut proc, console) = spawn_arm_process(Some(Aarch32Isa::V5TEJ), true, &prog, false);
    let status = proc.run();
    assert_eq!(status, ExitStatus::Exited(42));
    assert_eq!(drain_stdout(&console), b"OABI-OK\n");
}

#[test]
fn arm_swi_selects_oabi_pairs_and_stat_layout_per_call() {
    use super::super::harness::Harness;
    use super::{arm, get, put};
    let mut h = Harness::new(LinuxAbi::Arm);
    let fd = h.file("oabi-pairs", 32, b'x', 2);
    let buf = h.scratch + 0x400;
    put(&h, buf, &[0xa5; 256]);
    put(&h, buf, b"ABC");
    let prog = words(&[
        0xe1a0_0008, // mov r0,r8 (fd)
        0xe1a0_1009, // mov r1,r9 (buf)
        0xe3a0_2003, // mov r2,#3
        0xe3a0_3004, // mov r3,#4 (offset lo)
        0xe3a0_4000, // mov r4,#0 (offset hi)
        0xe3a0_50ff, // mov r5,#255 (poison EABI high word)
        0xef90_00b5, // OABI pwrite64
        0xe1a0_0008,
        0xe289_1008,
        0xe3a0_2001,
        0xe3a0_3005,
        0xef90_00b4, // OABI pread64(buf+8, 1, 5) reads B
        0xe1a0_0008,
        0xe3a0_1009,
        0xe3a0_2000,
        0xe3a0_3000,
        0xef90_00c2, // OABI ftruncate64(fd, 9)
        0xe1a0_0008,
        0xe289_1010,
        0xef90_00c5, // OABI fstat64(buf+16)
        0xe1a0_0008,
        0xe289_1080,
        0xe3a0_70c5,
        0xef00_0000, // EABI fstat64(buf+128) in the same process
        0xe3a0_0000,
        0xef90_0001,
    ]);
    put(&h, CODE, &prog);
    let cpu = arm(&mut h);
    cpu.configure_isa(Aarch32Isa::V5TEJ);
    cpu.core_mut().regs[8] = fd as u32;
    cpu.core_mut().regs[9] = buf as u32;
    cpu.set_pc(CODE);
    assert_eq!(h.proc.run(), ExitStatus::Exited(0));
    assert_eq!(get(&h, buf + 8, 1), b"B");
    for (at, offset, size) in [(buf + 16, 44, 96), (buf + 128, 48, 104)] {
        assert_eq!(read_u64(&h.proc, at + offset), 9);
        assert_eq!(get(&h, at + size, 4), [0xa5; 4]);
        assert_eq!(
            read_u32(&h.proc, at + 12),
            read_u64(&h.proc, at + size - 8) as u32
        );
    }
}

#[test]
fn oabi_multiplexers_and_padded_sembuf_are_entry_specific() {
    use super::super::harness::Harness;
    use super::{put, raw, ret};
    use crate::user::linux::abi::errno_table::{EINVAL, ENOSYS};
    let mut h = Harness::new(LinuxAbi::Arm);
    let at = h.scratch;
    for nr in [102, 117] {
        assert_eq!(ret(raw(&mut h, nr, &[0])), -i64::from(ENOSYS));
    }
    h.proc.threads[0].arm_oabi = true;
    assert_eq!(ret(raw(&mut h, 102, &[0])), -i64::from(EINVAL));
    // IPC_PRIVATE semaphore set, two semops with nonzero trailing padding.
    let id = ret(raw(&mut h, 117, &[2, 0, 1, 0o600]));
    assert!(id >= 0);
    put(
        &h,
        at,
        &words(&[0x0001_0000, 0xffff_0000, 0xffff_0000, 0xffff_0800]),
    );
    assert_eq!(ret(raw(&mut h, 117, &[1, id as u64, 2, 0, at])), 0);
}

#[test]
fn oabi_packed_locks_and_epoll_events_do_not_touch_eabi_padding() {
    use super::super::harness::Harness;
    use super::{get, put, raw, ret};
    use crate::user::linux::abi::Sysno;

    let mut h = Harness::new(LinuxAbi::Arm);
    let at = h.scratch + 0x400;
    let fd = h.file("oabi-lock", 64, b'x', 2);
    let ep = h.ok(Sysno::EpollCreate1, &[0]);
    let event = h.ok(Sysno::Eventfd2, &[1, 0]);
    h.proc.threads[0].arm_oabi = true;
    // Indirect OABI syscall(0x900000 + fcntl64, fd, F_GETLK64, lock).
    // APCS-32 puts l_start at byte 4 and l_len at byte 12.
    let mut lock = words(&[0, 0, 1, 16, 0, 0, 0xaaaa_aaaa, 0xbbbb_bbbb]);
    put(&h, at, &lock);
    assert_eq!(ret(raw(&mut h, 113, &[0x90_00dd, fd, 12, at])), 0);
    lock[0] = 2; // F_UNLCK
    assert_eq!(get(&h, at, lock.len()), lock);

    let packed = words(&[1, 0x5566_7788, 0x1122_3344, 0xdead_beef]);
    put(&h, at, &packed);
    assert_eq!(h.call(Sysno::EpollCtl, &[ep, 1, event, at]), 0);
    put(&h, at, &[0xa5; 16]);
    assert_eq!(h.call(Sysno::EpollWait, &[ep, at, 1, 0]), 1);
    assert_eq!(get(&h, at, 12), packed[..12]);
    assert_eq!(get(&h, at + 12, 4), [0xa5; 4]);

    // The same epoll object returns an aligned data field for EABI.
    h.proc.threads[0].arm_oabi = false;
    assert_eq!(h.call(Sysno::EpollWait, &[ep, at, 1, 0]), 1);
    assert_eq!(read_u64(&h.proc, at + 8), 0x1122_3344_5566_7788);
}

fn find_arm_cross_cc() -> Option<&'static str> {
    for cc in [
        "arm-linux-gnueabi-gcc",
        "arm-linux-gnueabihf-gcc",
        "arm-none-eabi-gcc",
    ] {
        if Command::new(cc).arg("--version").output().is_ok() {
            return Some(cc);
        }
    }
    None
}

#[test]
fn arm_attributes_autodetects_prev6_profiles_and_matches_qemu_arm926() {
    let Some(cc) = find_arm_cross_cc() else {
        return;
    };
    let tmp = std::env::temp_dir().join(format!("rax-prev6-user-{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);

    // 1. Verify `.ARM.attributes` auto-detection across V4, V4T, V5TEJ, Iwmmxt2, and V7-A (-> None).
    for (idx, (flag, expected)) in [
        ("-march=armv4", Some(Aarch32Isa::V4)),
        ("-march=armv4t", Some(Aarch32Isa::V4T)),
        ("-mcpu=arm926ej-s", Some(Aarch32Isa::V5TEJ)),
        ("-mcpu=iwmmxt2", Some(Aarch32Isa::Iwmmxt2)),
        ("-march=armv7-a", None),
    ]
    .into_iter()
    .enumerate()
    {
        let exe = tmp.join(format!("attr_{idx}"));
        let st = Command::new(cc)
            .args([
                flag,
                "-mfloat-abi=soft",
                "-nostdlib",
                "-static",
                "-Wl,-Ttext=0x00400000",
                "-x",
                "assembler",
                "-",
                "-o",
            ])
            .arg(&exe)
            .stdin(std::process::Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                use std::io::Write;
                child
                    .stdin
                    .as_mut()
                    .unwrap()
                    .write_all(b".global _start\n_start:\n nop\n")?;
                child.wait()
            })
            .unwrap();
        assert!(st.success(), "failed to assemble with {cc} {flag}");
        let elf = std::fs::read(&exe).unwrap();
        assert_eq!(
            arm_prev6::detect_elf_arm_isa(&elf),
            expected,
            "mismatch for {flag}"
        );
    }

    // 2. Build a real ARM926EJ-S static binary exercising:
    //    - `.ARM.attributes` auto-detection (`arm_isa = None`!)
    //    - `AT_PLATFORM` ("v5l")
    //    - `SWP`, `CLZ`, `QADD`, `SMLABB`
    //    - `ARM_NR_SET_TLS` + `__kuser_get_tls` (`0xffff0fe0`)
    //    - `__kuser_cmpxchg` (`0xffff0fc0`) + `__kuser_memory_barrier` (`0xffff0fa0`)
    //    - Thumb-1 split `BL` + interworking `BX`
    //    and compare output + exit code against `qemu-arm -cpu arm926`!
    let asm_src = r#"
.syntax unified
.arch armv5tej
.arm
.global _start
_start:
    /* 1. Read AT_PLATFORM from initial stack auxv and write 3 bytes ("v5l") */
    ldr r0, [sp]
    add r1, sp, #4
    add r1, r1, r0, lsl #2
    add r1, r1, #4
1:  ldr r2, [r1], #4
    cmp r2, #0
    bne 1b
2:  ldmia r1!, {r3, r4}
    cmp r3, #0
    beq 3f
    cmp r3, #15 /* AT_PLATFORM */
    bne 2b
    mov r0, #1
    mov r1, r4
    mov r2, #3
    mov r7, #4
    svc #0
3:
    /* 2. Set TLS via ARM_NR_SET_TLS (0x0f0005) and read back via __kuser_get_tls */
    ldr r0, =0xCAFEBABE
    ldr r7, =0x000f0005
    svc #0
    ldr r3, =0xffff0fe0
    blx r3
    ldr r4, =0xCAFEBABE
    cmp r0, r4
    bne fail

    /* 3. Exercise SWP, CLZ, QADD, SMLABB, and __kuser_cmpxchg */
    ldr r2, =slot
    mov r1, #0x42
    swp r3, r1, [r2]
    cmp r3, #0x11
    bne fail

    mov r0, #0x42
    mov r1, #0x99
    ldr r3, =0xffff0fc0
    blx r3
    bcc fail
    cmp r0, #0
    bne fail
    ldr r3, [r2]
    cmp r3, #0x99
    bne fail

    ldr r3, =0xffff0fa0
    blx r3

    mov r0, #0x00100000
    clz r0, r0
    cmp r0, #11
    bne fail

    mov r0, #0x70000000
    qadd r0, r0, r0
    cmp r0, #0x7fffffff
    bne fail

    mov r0, #7
    mov r1, #9
    mov r2, #100
    smlabb r0, r0, r1, r2
    cmp r0, #163
    bne fail

    /* 4. Interwork into Thumb-1 helper and back */
    adr r3, thumb_fn + 1
    blx r3
    cmp r0, #55
    bne fail

    mov r0, #1
    adr r1, ok_msg
    mov r2, #4
    mov r7, #4
    svc #0

    mov r0, #0
    mov r7, #1
    svc #0

fail:
    mov r0, #1
    mov r7, #1
    svc #0

.thumb
.thumb_func
thumb_fn:
    push {lr}
    movs r0, #50
    bl thumb_leaf
    pop {r3}
    bx r3
.thumb_func
thumb_leaf:
    adds r0, r0, #5
    bx lr

.arm
.align 2
ok_msg:
    .ascii ":OK\n"

.data
.align 3
slot:
    .word 0x11
"#;

    let arm926_exe = tmp.join("arm926_user_diff");
    let st = Command::new(cc)
        .args([
            "-mcpu=arm926ej-s",
            "-mfloat-abi=soft",
            "-nostdlib",
            "-static",
            "-Wl,-Ttext=0x00400000",
            "-x",
            "assembler",
            "-",
            "-o",
        ])
        .arg(&arm926_exe)
        .stdin(std::process::Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(asm_src.as_bytes())?;
            child.wait()
        })
        .unwrap();
    assert!(st.success(), "failed to build arm926_user_diff");

    let elf_bytes = std::fs::read(&arm926_exe).unwrap();
    // Leave `config.cpu.arm_isa = None` to test full automatic `.ARM.attributes` detection!
    let console = CapturedConsole::new(Vec::new(), 1 << 20).unwrap();
    let mut config = LinuxConfig::embedded(
        "/arm926_user_diff",
        vec![b"arm926_user_diff".to_vec()],
        vec![],
        vec![],
        1 << 20,
    )
    .unwrap();
    config.console = Console::Captured(console.clone());
    let mut proc =
        LinuxProcess::spawn(config, ImageFile::new(elf_bytes, "/arm926_user_diff")).unwrap();
    assert_eq!(
        proc.threads[0].cpu.configured_arm_isa(),
        Some(Aarch32Isa::V5TEJ)
    );
    let rax_status = proc.run();
    assert_eq!(rax_status, ExitStatus::Exited(0));
    let rax_stdout = drain_stdout(&console);
    assert_eq!(rax_stdout, b"v5l:OK\n");

    if Command::new("qemu-arm").arg("--version").output().is_ok() {
        let qemu_out = Command::new("qemu-arm")
            .args(["-cpu", "arm926"])
            .arg(&arm926_exe)
            .output()
            .unwrap();
        assert_eq!(qemu_out.status.code(), Some(0));
        assert_eq!(rax_stdout.as_slice(), qemu_out.stdout.as_slice());
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
