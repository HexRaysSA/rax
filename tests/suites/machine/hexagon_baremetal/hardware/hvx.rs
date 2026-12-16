//! Monitor V/Q selection, checked at packet boundaries.
use super::*;
use rax::isa::hexagon::HexagonCore;
use rax::smir::ir::context::HexagonRegState;

const ISA: HexagonIsa = HexagonIsa::V68;
const SSR1: u32 = 0x6701_c006;
const SSR2: u32 = 0x6702_c006;
const SSR3: u32 = 0x6703_c006;
const SPLAT: u32 = 0x19a4_c020; // V0 = vsplat(R4)
const EXTRACT: u32 = 0x9200_c022; // R2 = vextract(V0,R0)
const XE: u32 = 1 << 31;

pub(super) fn check_projection(h: &HexagonRegState, regs: &HexagonRegisters) {
    for (dst, src) in h.v.iter().zip(&regs.v) {
        for (pair, lanes) in dst.iter().zip(src.chunks_exact(2)) {
            assert_eq!(*pair, u64::from(lanes[0]) | (u64::from(lanes[1]) << 32));
        }
    }
    for (dst, src) in h.q.iter().zip(&regs.q) {
        for (pair, lanes) in dst.iter().zip(src.chunks_exact(2)) {
            assert_eq!(*pair, u64::from(lanes[0]) | (u64::from(lanes[1]) << 32));
        }
        assert_eq!(dst[2..], [0; 14]);
    }
}

fn initial() -> HexagonRegisters {
    let mut r = HexagonRegisters::default();
    r.r[1] = XE | (4 << 27);
    r.r[2] = XE | (7 << 27);
    r.r[3] = 4 << 27;
    r.r[4] = 0x7654_3210;
    r.r[5] = 0x7654_3210;
    for (i, v) in r.v.iter_mut().enumerate() {
        *v = std::array::from_fn(|j| 0xf000_0000 | (i as u32) << 16 | j as u32);
    }
    for (i, q) in r.q.iter_mut().enumerate() {
        *q = std::array::from_fn(|j| 0xe000_0000 | (i as u32) << 16 | j as u32);
    }
    r
}

#[test]
fn entry_assignment_owns_the_write_in_a_packet_that_switches_files() {
    // { SSR=R2; V0=vsplat(R4) } must write context zero, then select 3.
    let start = initial();
    let (a, _) = traced(&[SSR1, SSR2 & !0x8000, SPLAT], start.clone());
    assert_eq!(a.v, [[0; 32]; 32]);
    assert_eq!(a.q, [[0; 4]; 4]);
    let (b, _) = traced(&[SSR1, SSR2 & !0x8000, SPLAT, SSR3], start.clone());
    assert_eq!(b.v[0], [start.r[4]; 32]);
    assert_eq!(b.v[1..], start.v[1..]);
    assert_eq!(b.q, start.q);
}

#[test]
fn live_and_inactive_vectors_and_predicates_survive_checkpoint_and_start() {
    let words = [
        SSR2,
        SPLAT,
        0x19a5_c03f,
        0x1f9f_c008,
        0x1f9f_c00b,
        SSR1,
        SSR2,
        SSR3,
    ];
    let start = initial();
    let (after, _) = traced(&words, start.clone());
    assert_eq!(after.v, start.v);
    assert_eq!(after.q, start.q);
    for endian in [Endianness::Little, Endianness::Big] {
        let ram = image(&words, endian);
        let make = || HexagonVcpu::new_hardware(0, ram.clone(), ISA, endian);
        let mut a = make();
        a.set_state(&CpuState::hexagon(start.clone())).unwrap();
        for _ in 0..6 {
            assert!(a.step_insn().unwrap().is_none());
        }
        let mut edit = regs(&a);
        edit.v[31][31] = 0xa5a5_5a5a;
        edit.q[3][3] = 0xfedc_ba98;
        let public = CpuState::hexagon(edit.clone());
        a.update_state(&public).unwrap();
        let saved = a.capture_backend_context().unwrap().unwrap();
        assert_eq!(&saved.data[..8], b"RAXHS011");
        let mut b = make();
        let restore = |cpu: &mut HexagonVcpu, raw: &_| {
            cpu.restore_checkpoint_context(&public, &EmulatorState::default(), Some(raw))
        };
        let mut bad = saved.clone();
        let marker = edit.v[31][31].to_le_bytes();
        let pos = bad.data.windows(4).position(|w| w == marker).unwrap();
        bad.data[pos] ^= 1;
        assert!(restore(&mut b, &bad).is_err());
        assert_eq!(b.current_pc(), 0);
        restore(&mut b, &saved).unwrap();
        assert_eq!(b.hardware(), a.hardware());
        assert!(b.step_insn().unwrap().is_none());
        let file = regs(&b);
        assert_eq!(file.v[0], [start.r[4]; 32]);
        assert_eq!(file.v[31], [start.r[5]; 32]);
        assert_eq!(file.v[1..31], [[0; 32]; 30]);
        assert_eq!(file.q, [[u32::MAX; 4], [0; 4], [0; 4], [u32::MAX; 4]]);
        assert!(b.start_hardware_thread());
        assert_eq!(regs(&b).v, edit.v);
        assert_eq!(regs(&b).q, edit.q);
        assert_eq!(b.hardware().unwrap().read(6), 0);
    }
}

#[test]
fn disabled_even_when_predicated_off_and_before_data_fault() {
    for word in [SPLAT, EXTRACT, 0x2808_c000, 0x2888_c060] {
        let mut start = initial();
        start.r[8] = 0xf000_0000;
        start.p[0] = 0xff; // !P0 is false for the conditional VMEM.
        let ram = image(&[SSR3, word], Endianness::Little);
        for level in LEVELS {
            let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), ISA, Endianness::Little);
            cpu.set_state(&CpuState::hexagon(start.clone())).unwrap();
            let mut ctx = context(&start);
            let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                unreachable!()
            };
            h.hardware = Some(Box::new(HexagonHardware::new(ISA)));
            let mut mem = FlatMemory::new(0x4000);
            for (i, insn) in [SSR3, word].into_iter().enumerate() {
                let f = function_at(&[insn], level, ISA, i as u64 * 4);
                assert!(cpu.step_insn().unwrap().is_none());
                SmirInterpreter::new().execute_block(&mut ctx, &mut mem, f.entry_block().unwrap());
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware());
                check_projection(h, &start);
            }
            assert_eq!(ctx.insn_count, 1);
            assert_eq!(cpu.instruction_count(), 1);
            let hw = cpu.hardware().unwrap();
            assert_eq!(
                (hw.read(3), hw.read(6) & 255, cpu.current_pc()),
                (4, 0x16, 8)
            );
            assert_eq!(regs(&cpu).v, start.v);
            assert_eq!(regs(&cpu).q, start.q);
        }
    }
}

#[test]
fn suspended_packet_publishes_only_its_actual_destinations_including_same_value_writes() {
    // A scalar MMIO continuation may hold an uncommitted HVX result.
    // The splat writes the same value it read at entry. A comparison of
    // old and new bits cannot distinguish it from an untouched register.
    for input in [true, false] {
        for writes in [true, false] {
            for restore in [true, false] {
                let io = if input { 0x9187_c002 } else { 0xa187_c200 };
                let words = if writes {
                    vec![SSR1, SPLAT & !0x8000, io]
                } else {
                    vec![SSR1, io]
                };
                let ram = image(&words, Endianness::Little);
                let core = HexagonCore::new(ISA, 2).unwrap();
                let mut a = core.vcpu(0, ram.clone(), Endianness::Little).unwrap();
                let mut b = core.vcpu(1, ram, Endianness::Little).unwrap();
                let mut start = initial();
                start.r[7] = 0xf000_0000;
                start.v[0] = [start.r[4]; 32];
                a.set_state(&CpuState::hexagon(start.clone())).unwrap();
                assert!(a.step_insn().unwrap().is_none());
                let exit = a.step_insn().unwrap();
                assert!(matches!(
                    (exit, input),
                    (Some(VcpuExit::MmioRead { .. }), true)
                        | (Some(VcpuExit::MmioWrite { .. }), false)
                ));
                let mut peer = regs(&b);
                assert_eq!(peer.v, start.v);
                peer.v[0] = [0x1111_2222; 32];
                peer.v[31] = [0xcafe_cafe; 32];
                peer.q[3] = [0xdead_beef; 4];
                b.update_state(&CpuState::hexagon(peer.clone())).unwrap();
                assert_eq!(regs(&a).v, start.v);
                if restore {
                    let entry = a.get_state().unwrap();
                    let raw = a.capture_backend_context().unwrap().unwrap();
                    assert_eq!(&raw.data[..8], b"RAXHS012");
                    a.restore_checkpoint_context(&entry, &EmulatorState::default(), Some(&raw))
                        .unwrap();
                }
                if input {
                    a.complete_io_in(&123u32.to_le_bytes());
                }
                assert!(a.step_insn().unwrap().is_none());
                let result = regs(&a);
                let mut expected = peer.v;
                if writes {
                    expected[0] = start.v[0];
                }
                for (i, (v, w)) in result.v.iter().zip(&expected).enumerate() {
                    assert_eq!(v, w, "V{i} input={input} writes={writes} restore={restore}");
                }
                assert_eq!(result.q, peer.q);
                if !restore {
                    assert_eq!(regs(&b).v, expected);
                }
            }
        }
    }
}

#[test]
fn replacing_xe_rechecks_the_same_cached_instruction_before_running_it() {
    for level in LEVELS {
        let ram = image(&[SSR1, SPLAT, SSR3], Endianness::Little);
        let mut cpu = HexagonVcpu::new_hardware(0, ram.clone(), ISA, Endianness::Little);
        let mut start = initial();
        start.v = [[0; 32]; 32];
        cpu.set_state(&CpuState::hexagon(start)).unwrap();
        let run = |cpu: &mut HexagonVcpu| {
            #[cfg(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            {
                assert!(cpu.step_jit(level).unwrap().is_none());
            }
            #[cfg(not(all(
                feature = "smir-jit",
                any(target_arch = "x86_64", target_arch = "aarch64")
            )))]
            {
                let _ = level;
                assert!(cpu.step_insn().unwrap().is_none());
            }
        };
        for _ in 0..3 {
            run(&mut cpu);
        }
        let mut next = regs(&cpu);
        next.set_pc(4);
        next.r[4] = 0xdead_beef;
        cpu.update_state(&CpuState::hexagon(next.clone())).unwrap();
        run(&mut cpu);
        assert_eq!(cpu.instruction_count(), 3);
        assert_eq!(cpu.hardware().unwrap().read(6) & 255, 0x16);
        assert_eq!(regs(&cpu).v[0], [0x7654_3210; 32]);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        if std::env::var_os("RAX_NO_JIT").is_none() {
            assert_eq!(cpu.jit_stats().native_packets, 3);
            assert_eq!(cpu.jit_stats().fallbacks, 0);
        }
    }
}

#[test]
fn unavailable_encoding_has_priority_over_xe_even_for_a_newer_lifted_block() {
    // The odd destination pair V6:7 is first available on V69.
    let odd_pair = 0x1c64_c287;
    for (isa, word) in [(HexagonIsa::V55, SPLAT), (HexagonIsa::V68, odd_pair)] {
        for ssr in [SSR1, SSR3] {
            for level in LEVELS {
                let start = initial();
                let mut cpu = HexagonVcpu::new_hardware(
                    0,
                    image(&[ssr, word], Endianness::Little),
                    isa,
                    Endianness::Little,
                );
                cpu.set_state(&CpuState::hexagon(start.clone())).unwrap();
                let mut ctx = context(&start);
                let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
                    unreachable!()
                };
                h.hardware = Some(Box::new(HexagonHardware::new(isa)));
                let mut mem = FlatMemory::new(0x4000);
                for (i, w) in [ssr, word].into_iter().enumerate() {
                    let f = function_at(&[w], level, HexagonIsa::V69, i as u64 * 4);
                    assert!(cpu.step_insn().unwrap().is_none());
                    SmirInterpreter::new().execute_block(
                        &mut ctx,
                        &mut mem,
                        f.entry_block().unwrap(),
                    );
                }
                let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
                    unreachable!()
                };
                assert_eq!(h.hardware.as_deref(), cpu.hardware());
                assert_eq!(cpu.hardware().unwrap().read(6) & 255, 0x15);
                assert_eq!(cpu.instruction_count(), 1);
                assert_eq!(ctx.insn_count, 1);
                check_projection(h, &start);
            }
        }
    }
}
