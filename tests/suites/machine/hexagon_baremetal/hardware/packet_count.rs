//! C19:18 counts eligible packets in the entry mode. V69 PRM §2.2.12.
//! Expectations use the published enable-bit positions, independently
//! of the processor's privilege and counting helpers.
use super::*;

const SSR: u32 = 0x6700_c006;
const READ_PAIR: u32 = 0x6812_c008;
const WRITE_LO: u32 = 0x6223_c012;
const NOP: u32 = 0x7f00_c000;
const USER: u32 = 1 << 16;
const GUEST: u32 = USER | 1 << 19;
const EX: u32 = 1 << 17;
const U: u32 = 1 << 10;
const G: u32 = 1 << 11;
const M: u32 = 1 << 12;
const START: u64 = 0x1234_5678_ffff_ffff;

fn pair(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn count(cpu: &HexagonVcpu) -> u64 {
    let r = regs(cpu);
    pair(r.c[18], r.c[19])
}

fn start(ssr: u32, enable: u32, entry: u64) -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[0] = ssr;
    r.r[3] = 0x1234_abcd;
    r.c[8] = enable;
    r.c[18] = entry as u32;
    r.c[19] = (entry >> 32) as u32;
    r
}

#[test]
fn entry_mode_selects_enable_and_access_independently_for_each_half() {
    use HexagonIsa::*;
    let code = [SSR, READ_PAIR, WRITE_LO, READ_PAIR];
    let mem = image(&code, Endianness::Little);
    for isa in [V62, V65, V66, V67, V68, V69] {
        for (ssr, bit) in [(0, M), (GUEST | EX, M), (USER, U), (GUEST, G)] {
            for mask in 0..8 {
                let enable = mask << 10;
                let visible_user = bit == U;
                for grant in [None, Some(false), Some(true)] {
                    let allowed = !visible_user || grant == Some(true);
                    let initial = start(ssr, enable, START);
                    let first = START + u64::from(enable & M != 0);
                    let delta = u64::from(enable & bit != 0);
                    let written = if allowed {
                        ((first + 2 * delta) & 0xffff_ffff_0000_0000) | 0x1234_abcd
                    } else {
                        first + 2 * delta
                    };
                    let values = [first, first + delta, written, written + delta];
                    for level in LEVELS {
                        let mut cpu =
                            HexagonVcpu::new_hardware(0, mem.clone(), isa, Endianness::Little);
                        cpu.set_state(&CpuState::hexagon(initial.clone())).unwrap();
                        cpu.set_user_packet_count_access(grant).unwrap();
                        let mut ctx = context(&initial);
                        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                            unreachable!()
                        };
                        h.hardware = Some(Box::new(HexagonHardware::new(isa)));
                        h.user_packet_count_access = grant;
                        let mut ir = FlatMemory::new(128);
                        for (i, &word) in code.iter().enumerate() {
                            #[cfg(all(
                                feature = "smir-jit",
                                any(target_arch = "x86_64", target_arch = "aarch64")
                            ))]
                            let step = cpu.step_jit(level);
                            #[cfg(not(all(
                                feature = "smir-jit",
                                any(target_arch = "x86_64", target_arch = "aarch64")
                            )))]
                            let step = cpu.step_insn();
                            assert!(matches!(step, Ok(None)), "{step:?}");
                            let r = regs(&cpu);
                            assert_eq!(
                                count(&cpu),
                                values[i],
                                "{isa:?} {ssr:x} {mask} {grant:?} {level:?} packet {i}"
                            );
                            if i == 1 || i == 3 {
                                assert_eq!(
                                    pair(r.r[8], r.r[9]),
                                    if allowed { values[i - 1] } else { 0 },
                                    "read {isa:?} {ssr:x} {mask} {grant:?} {level:?} packet {i}"
                                );
                            }
                            let f = function_at(&[word], level, isa, (i * 4) as u64);
                            let result = SmirInterpreter::new().execute_block(
                                &mut ctx,
                                &mut ir,
                                f.entry_block().unwrap(),
                            );
                            assert!(
                                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                                "{result:?}"
                            );
                            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                                unreachable!()
                            };
                            assert_eq!(h.packet_count, values[i]);
                            assert_eq!(h.r, r.r);
                        }
                        #[cfg(all(
                            feature = "smir-jit",
                            any(target_arch = "x86_64", target_arch = "aarch64")
                        ))]
                        if std::env::var_os("RAX_NO_JIT").is_none() {
                            assert_eq!(cpu.jit_stats().native_packets, 4);
                        }
                    }
                }
            }
        }
    }
}

fn cpu_with(code: &[u32], r: HexagonRegisters) -> (Arc<GuestMemoryMmap>, HexagonVcpu) {
    let mem = image(code, Endianness::Little);
    let mut cpu = HexagonVcpu::new_hardware(0, mem.clone(), HexagonIsa::V68, Endianness::Little);
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    (mem, cpu)
}

#[test]
fn monitor_return_and_guest_virtual_return_charge_only_the_entry_mode() {
    for enable in [U, G, M, U | G | M] {
        // ELR=12, SSR=User|EX, RTE, NOP.
        let mut r = start(USER | EX, enable, u64::MAX);
        r.r[1] = 12;
        let (_, mut cpu) = cpu_with(&[0x6701_c003, SSR, 0x57e0_c000, NOP], r);
        let mut expected = u64::MAX;
        for bit in [M, M, M, U] {
            assert!(cpu.step_insn().unwrap().is_none());
            expected = expected.wrapping_add(u64::from(enable & bit != 0));
            assert_eq!(count(&cpu), expected);
        }
        // CCR.GRE, GSR.UM, GELR=16, SSR=Guest, VMRTE, NOP.
        let mut r = start(GUEST, enable, 0);
        r.r[1] = 1 << 27;
        r.r[2] = 16;
        r.r[3] = 1 << 31;
        let (_, mut cpu) = cpu_with(&[0x6701_c007, 0x6302_c000, SSR, 0x5480_c004, NOP], r);
        let mut expected = 0;
        for bit in [M, M, M, G, U] {
            assert!(cpu.step_insn().unwrap().is_none());
            expected += u64::from(enable & bit != 0);
            assert_eq!(count(&cpu), expected);
        }
    }
}

#[test]
fn hardware_service_without_an_exception_counts_but_event_entry_does_not() {
    for (word, mode, increment) in [
        (0x5487_c010, GUEST, 1),           // VMGETIE
        (0x5487_c010, USER, 0),            // TRAP1
        (0x5400_c008, GUEST, 0),           // TRAP0
        (NOP, USER | 1 << 30, 0),          // Debug exception
        (0x5487_c010, GUEST | 1 << 30, 0), // Debug after VMGETIE
        (0x6e91_c002, GUEST, 0),           // Privilege exception
    ] {
        let mut r = start(mode, U | G, 0);
        r.r[1] = 1 << 27;
        let code = [0x6701_c007, SSR, word];
        let (_, mut cpu) = cpu_with(&code, r.clone());
        for _ in code {
            assert!(cpu.step_insn().unwrap().is_none());
        }
        assert_eq!(count(&cpu), increment, "{mode:x} {word:x}");
        for level in LEVELS {
            let f = function_at(&code, level, HexagonIsa::V68, 0);
            let mut ctx = context(&r);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(HexagonIsa::V68)));
            let result = SmirInterpreter::new().execute_block(
                &mut ctx,
                &mut FlatMemory::new(0x4000),
                f.entry_block().unwrap(),
            );
            assert!(matches!(result, BlockResult::Continue(_)), "{result:?}");
            let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                unreachable!()
            };
            assert_eq!(h.packet_count, increment, "{level:?} {mode:x} {word:x}");
            assert_eq!(h.hardware.as_deref(), cpu.hardware());
            assert_eq!(h.r, regs(&cpu).r);
            assert_eq!(ctx.pc, cpu.current_pc());
        }
    }
}

#[test]
fn suspended_hidden_and_privileged_writes_retain_the_grant_and_carry() {
    for mode in [USER, GUEST] {
        for grant in [None, Some(false), Some(true)] {
            let code = [SSR, WRITE_LO & !0x8000, 0x9184_c006, READ_PAIR];
            let mut initial = start(mode, U | G, START);
            initial.r[4] = 0xf000_0000;
            let (mem, mut cpu) = cpu_with(&code, initial);
            cpu.set_user_packet_count_access(grant).unwrap();
            assert!(cpu.step_insn().unwrap().is_none());
            assert!(matches!(
                cpu.step_insn(),
                Ok(Some(VcpuExit::MmioRead {
                    addr: 0xf000_0000,
                    size: 4
                }))
            ));
            assert_eq!(count(&cpu), START);
            assert!(cpu.set_user_packet_count_access(Some(true)).is_err());
            let state = cpu.get_state().unwrap();
            let saved = cpu.capture_backend_context().unwrap().unwrap();
            let mut resumed =
                HexagonVcpu::new_hardware(0, mem, HexagonIsa::V68, Endianness::Little);
            resumed
                .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
                .unwrap();
            resumed.complete_io_in(&0x7654_3210u32.to_le_bytes());
            assert!(resumed.step_insn().unwrap().is_none());
            let granted = mode == GUEST || grant == Some(true);
            let expected = if granted {
                0x1234_5679_1234_abcd
            } else {
                START + 1
            };
            assert_eq!(count(&resumed), expected);
            assert!(resumed.step_insn().unwrap().is_none());
            let r = regs(&resumed);
            assert_eq!(r.r[6], 0x7654_3210);
            assert_eq!(pair(r.r[8], r.r[9]), if granted { expected } else { 0 });
            assert_eq!(count(&resumed), expected + 1);
        }
    }
}
