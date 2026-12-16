//! Table 8-15 debug cause 0x80. The stepped packet has retired before
//! the handler runs. A Monitor return must not step itself.
use super::*;

const ISA: HexagonIsa = HexagonIsa::V68;
const SS: u32 = 1 << 30;
const USER: u32 = 0x1_1200;
const GUEST: u32 = 0x9_1200;
const EVB: u32 = 0x800;
const GEVB: u32 = 0x1000;
const GEE_GRE: u32 = 0x0c00_0000;
const PREFIX: [u32; 4] = [0x6701_c010, 0x6702_c00b, 0x6703_c007, 0x6700_c006];
const PC: u32 = PREFIX.len() as u32 * 4;
const IMM: u32 = 0x7800_c542; // R2=#42
const NOP: u32 = 0x7f00_c000;

fn boot(ssr: u32, ccr: u32, code: &[u32]) -> (Arc<GuestMemoryMmap>, HexagonVcpu) {
    let words: Vec<_> = PREFIX.into_iter().chain(code.iter().copied()).collect();
    let mem = image(&words, Endianness::Little);
    let mut cpu = HexagonVcpu::new_hardware(0, mem.clone(), ISA, Endianness::Little);
    let mut r = HexagonRegisters::default();
    r.r[..5].copy_from_slice(&[ssr, EVB, GEVB, ccr, 0xf000_0000]);
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    for _ in PREFIX {
        assert!(cpu.step_insn().unwrap().is_none());
    }
    assert_eq!(cpu.current_pc(), u64::from(PC));
    (mem, cpu)
}

#[test]
fn monitor_and_guest_returns_restore_stepping_on_the_following_packet() {
    for mode in [USER, GUEST] {
        for (ccr, vector, ret) in [
            (0, EVB + 48, 0x57e0_c000u32),
            (GEE_GRE, GEVB + 48, 0x5480_c004),
        ] {
            let (mem, mut cpu) = boot(mode | SS, ccr, &[IMM, NOP]);
            mem.write_slice(&ret.to_le_bytes(), GuestAddress(vector.into()))
                .unwrap();
            for offset in [4, 8] {
                assert!(cpu.step_insn().unwrap().is_none());
                assert_eq!(cpu.current_pc(), u64::from(vector));
                let hw = cpu.hardware().unwrap();
                assert_eq!(regs(&cpu).r[2], 42);
                if ccr == 0 {
                    assert_eq!(hw.read(6), SS | mode | 0x2_0080);
                    assert_eq!(hw.read(3), PC + offset);
                } else {
                    assert_eq!(hw.read(6), GUEST | 0x80);
                    assert_eq!(hw.read_guest(0), PC + offset);
                    let user = if mode == USER { 1 << 31 } else { 0 };
                    assert_eq!(hw.read_guest(1), user | 0x2000_0080);
                }
                assert!(cpu.step_insn().unwrap().is_none());
                assert_eq!(cpu.current_pc(), u64::from(PC + offset));
                assert_eq!(cpu.hardware().unwrap().read(6), SS | mode | 0x80);
            }
            assert_eq!(cpu.instruction_count(), 8);
        }
    }
}

#[test]
fn smir_block_stops_after_the_first_complete_packet() {
    // { R2=#42; R6=memw(R5) } then R0=#0. R0 must keep its initial value.
    let code = [IMM & !0x8000, 0x9185_c006, 0x7800_c000];
    for level in LEVELS {
        let (_, mut cpu) = boot(USER | SS, 0, &code);
        let mut ctx = context(&regs(&cpu));
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hardware = Some(Box::new(cpu.hardware().unwrap().clone()));
        let mut ir = FlatMemory::new(0x4000);
        use rax::smir::ir::memory::SmirMemory;
        ir.load(0, &PREFIX[0].to_le_bytes());
        let f = function_at(&code, level, ISA, PC.into());
        let result =
            SmirInterpreter::new().execute_block(&mut ctx, &mut ir, f.entry_block().unwrap());
        assert!(
            matches!(result,BlockResult::Continue(addr) if addr==u64::from(EVB+48)),
            "{result:?}"
        );
        assert_eq!(ctx.insn_count, 1);
        #[cfg(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let result = cpu.step_jit(level);
        #[cfg(not(all(
            feature = "smir-jit",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        let result = cpu.step_insn();
        assert!(matches!(result, Ok(None)), "{result:?}");
        let ArchRegState::Hexagon(h) = &ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.hardware.as_deref(), cpu.hardware());
        assert_eq!(h.r, regs(&cpu).r);
        assert_eq!(h.r[0], USER | SS);
        assert_eq!(h.r[2], 42);
        assert_eq!(h.r[6], PREFIX[0]);
        assert_eq!(cpu.hardware().unwrap().read(3), PC + 8);
        assert_eq!(cpu.current_pc(), ctx.pc);
    }
}

#[test]
fn suspended_load_and_store_single_step_exactly_once_after_restore() {
    for (word, load) in [(0x9184_c006, true), (0xa184_c700, false)] {
        let (mem, mut cpu) = boot(GUEST | SS, GEE_GRE, &[word]);
        match cpu.step_insn().unwrap() {
            Some(VcpuExit::MmioRead {
                addr: 0xf000_0000,
                size: 4,
            }) if load => {}
            Some(VcpuExit::MmioWrite {
                addr: 0xf000_0000, ..
            }) if !load => {}
            e => panic!("expected device request, got {e:?}"),
        }
        assert_eq!(cpu.current_pc(), u64::from(PC));
        assert_eq!(cpu.hardware().unwrap().read_guest(1), 0);
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        let mut resumed = HexagonVcpu::new_hardware(0, mem, ISA, Endianness::Little);
        resumed
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        if load {
            resumed.complete_io_in(&0x7654_3210u32.to_le_bytes());
        }
        assert!(resumed.step_insn().unwrap().is_none());
        assert_eq!(resumed.current_pc(), u64::from(GEVB + 48));
        assert_eq!(resumed.instruction_count(), 5);
        let hw = resumed.hardware().unwrap();
        assert_eq!(hw.read_guest(0), PC + 4);
        assert_eq!(hw.read_guest(1), 0x2000_0080);
        if load {
            assert_eq!(regs(&resumed).r[6], 0x7654_3210);
        }
    }
}

#[test]
fn floating_trap_wins_over_the_debug_event() {
    let (_, mut cpu) = boot(USER | SS, GEE_GRE, &[0xeb01_c200]);
    let mut r = regs(&cpu);
    r.r[1] = 0x3f80_0000;
    r.r[2] = 0x3380_0000;
    r.c[8] = 0x20c0_0000;
    cpu.set_state(&CpuState::hexagon(r)).unwrap();
    assert!(cpu.step_insn().unwrap().is_none());
    assert_eq!(regs(&cpu).r[0], 0x3f80_0001);
    assert_eq!(cpu.current_pc(), u64::from(GEVB + 44));
    assert_eq!(cpu.hardware().unwrap().read_guest(0), PC);
    assert_eq!(cpu.hardware().unwrap().read_guest(1), 0xa000_00bf);
}

#[test]
fn suspended_fp_packet_keeps_the_final_word_address_across_checkpoint() {
    // { R0=sfadd(R1,R2); memw(R4)=R7 }. The memory owner can replace
    // both instruction words while the store is suspended.
    for (ccr, vector) in [(0, EVB + 44), (GEE_GRE, GEVB + 44)] {
        let (mem, mut cpu) = boot(USER | SS, ccr, &[0xeb01_4200, 0xa184_c700]);
        let mut r = regs(&cpu);
        r.r[1] = 0x3f80_0000;
        r.r[2] = 0x3380_0000;
        r.c[8] = 0x20c0_0000;
        cpu.set_state(&CpuState::hexagon(r)).unwrap();
        assert!(matches!(
            cpu.step_insn(),
            Ok(Some(VcpuExit::MmioWrite {
                addr: 0xf000_0000,
                ..
            }))
        ));
        assert_eq!(cpu.current_pc(), u64::from(PC));
        let state = cpu.get_state().unwrap();
        let saved = cpu.capture_backend_context().unwrap().unwrap();
        mem.write_slice(&[0; 8], GuestAddress(PC.into())).unwrap();
        let mut resumed = HexagonVcpu::new_hardware(0, mem, ISA, Endianness::Little);
        resumed
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
        assert!(resumed.step_insn().unwrap().is_none());
        assert_eq!(resumed.current_pc(), u64::from(vector));
        assert_eq!(resumed.instruction_count(), 5);
        assert_eq!(regs(&resumed).r[0], 0x3f80_0001);
        let hw = resumed.hardware().unwrap();
        assert_eq!(
            if ccr == 0 {
                hw.read(3)
            } else {
                hw.read_guest(0)
            },
            PC + 4
        );
    }
}
