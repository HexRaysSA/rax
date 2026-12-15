//! V69 p.353. The solo BRKPT hands off to the enabled ISDB.
//! An unattached CPU retires the instruction without changing registers.
use super::packet_memory::{context, function_at, machine, regs};
use rax::config::{
    Endianness,
    HexagonIsa::{self, *},
};
use rax::isa::hexagon::{HexagonVcpu, decode};
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirInterpreter};
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, VCpu, VcpuExit};
use vm_memory::{Bytes, GuestAddress};

const BREAK: u32 = 0x6c20_c000;
const INC: u32 = 0xb000_c020; // r0=add(r0,#1)
const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];

#[test]
fn disabled_isdb_treats_break_as_a_solo_nop_in_all_profiles() {
    for isa in [V4, V5, V55, V60, V62, V65, V66, V67, V68, V69] {
        for endian in [Endianness::Little, Endianness::Big] {
            for word in [BREAK, BREAK | 0x001f_3f1f] {
                let (_, ram, before) = machine(word, 0x2000, 0x1000, endian);
                let mut cpu = HexagonVcpu::new(0, ram, isa, endian);
                cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
                let result = cpu.step_insn();
                assert!(
                    matches!(result, Ok(None)),
                    "{isa:?} {word:#010x} {result:?}"
                );
                let after = regs(&cpu);
                assert_eq!(cpu.instruction_count(), 1);
                assert_eq!(after.pc(), 0x1004);
                assert_eq!(after.r, before.r);
                assert_eq!(after.p, before.p);
                assert_eq!(after.usr(), before.usr());
                for level in LEVELS {
                    let f = function_at(&[word, INC], level, isa, 0x1000);
                    let mut state = context(&before);
                    let result = SmirInterpreter::new().execute_block(
                        &mut state,
                        &mut FlatMemory::new(0x4000),
                        f.entry_block().unwrap(),
                    );
                    assert!(
                        matches!(result, BlockResult::Exit(ExitReason::Halt)),
                        "{result:?}"
                    );
                    assert_eq!(state.insn_count, 2);
                    assert_eq!(state.pc, 0x1008);
                    let ArchRegState::Hexagon(h) = state.arch_regs else {
                        unreachable!()
                    };
                    assert_eq!(h.r[0], 1);
                }
            }
        }
    }
}

#[test]
fn break_never_shares_a_packet_or_allows_prior_mmio() {
    for words in [
        [BREAK & !0x8000, INC],
        [0xa181_4200, BREAK],
        [0x9181_4006, BREAK],
        [0x0002_4d15, BREAK],
    ] {
        let (mut cpu, ram, entry) = machine(words[0], 0xf000_0000, 0x1000, Endianness::Little);
        ram.write_slice(&words[1].to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        let result = cpu.step_insn();
        assert!(
            matches!(&result,Err(error) if error.to_string().contains("invalid Hexagon packet")),
            "{words:08x?} {result:?}"
        );
        assert_eq!(regs(&cpu).r, entry.r);
        assert_eq!(regs(&cpu).pc(), 0x1000);
        assert_eq!(cpu.instruction_count(), 0);
    }
}

#[test]
fn enabled_isdb_stops_after_retirement_before_the_following_packet() {
    for hvm in [false, true] {
        let (_, ram, before) = machine(BREAK, 0, 0x1000, Endianness::Little);
        ram.write_slice(&INC.to_le_bytes(), GuestAddress(0x1004))
            .unwrap();
        let mut cpu = if hvm {
            HexagonVcpu::new_hvm(0, ram, V69, Endianness::Little)
        } else {
            HexagonVcpu::new(0, ram, V69, Endianness::Little)
        };
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        cpu.set_isdb_enabled(true);
        assert!(matches!(cpu.run(), Ok(VcpuExit::Debug)));
        assert_eq!(regs(&cpu).r[0], 0);
        assert_eq!(cpu.current_pc(), 0x1004);
        assert_eq!(cpu.instruction_count(), 1);
        assert!(cpu.step_insn().unwrap().is_none());
        assert_eq!(regs(&cpu).r[0], 1);
        assert_eq!(cpu.current_pc(), 0x1008);
        assert_eq!(cpu.instruction_count(), 2);
    }
    let (_, _, before) = machine(BREAK, 0, 0x1000, Endianness::Little);
    for level in LEVELS {
        let f = function_at(&[BREAK, INC], level, V69, 0x1000);
        let b = f.entry_block().unwrap();
        let op = b
            .ops
            .iter()
            .find(|op| matches!(op.kind, rax::smir::OpKind::HexagonBreak))
            .unwrap();
        assert!(op.kind.has_side_effects());
        assert!(op.kind.dests().is_empty());
        assert!(op.kind.source_vregs().is_empty());
        assert!(!op.is_jit_safe() && !op.kind.is_jit_safe());
        for enabled in [true, false] {
            let mut state = context(&before);
            let ArchRegState::Hexagon(h) = &mut state.arch_regs else {
                unreachable!()
            };
            h.isdb_enabled = enabled;
            let result =
                SmirInterpreter::new().execute_block(&mut state, &mut FlatMemory::new(0x4000), b);
            let ArchRegState::Hexagon(h) = &state.arch_regs else {
                unreachable!()
            };
            if enabled {
                assert!(
                    matches!(
                        result,
                        BlockResult::Exit(ExitReason::Breakpoint { addr: 0x1000 })
                    ),
                    "{result:?}"
                );
                assert_eq!((h.r[0], state.pc, state.insn_count), (0, 0x1004, 1));
            } else {
                assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
                assert_eq!((h.r[0], state.pc, state.insn_count), (1, 0x1008, 2));
            }
        }
    }
}

#[test]
fn isdb_is_owned_by_the_target_and_never_serialized() {
    for source_enabled in [false, true] {
        let (mut source, ram, _) = machine(BREAK, 0, 0x1000, Endianness::Little);
        let off = source.capture_backend_context().unwrap().unwrap();
        source.set_isdb_enabled(source_enabled);
        let image = source.capture_backend_context().unwrap().unwrap();
        assert_eq!(image.data, off.data);
        let mut target = HexagonVcpu::new(0, ram, V68, Endianness::Little);
        target.set_isdb_enabled(!source_enabled);
        target
            .restore_checkpoint_context(
                &source.get_state().unwrap(),
                &EmulatorState::default(),
                Some(&image),
            )
            .unwrap();
        assert_eq!(target.isdb_enabled(), !source_enabled);
        let exit = target.step_insn().unwrap();
        assert!(matches!(
            (source_enabled, exit),
            (true, None) | (false, Some(VcpuExit::Debug))
        ));
        assert_eq!(target.current_pc(), 0x1004);
    }
}

#[test]
fn breakpoint_ignores_only_dash_fields_and_never_aliases_lock_instructions() {
    // PRM p.353 leaves 5+6+5 bits unspecified. Bits [7:5] select a
    // subfunction. The four neighboring locks are distinct instructions.
    for bits in 0..=u16::MAX {
        let v = u32::from(bits);
        let w = BREAK | ((v & 0xf800) << 5) | ((v & 0x07e0) << 3) | (v & 0x1f);
        assert!(
            matches!(
                decode::decode(w, None, V69).insn,
                decode::DecodedInsn::Breakpoint
            ),
            "{w:08x}"
        );
    }
    for sub in 1..8 {
        assert!(!matches!(
            decode::decode(BREAK | (sub << 5), None, V69).insn,
            decode::DecodedInsn::Breakpoint
        ));
    }
}

#[cfg(feature = "debug")]
#[test]
fn host_breakpoints_precede_fetch_and_guest_breaks_advance_the_pc() {
    let (mut cpu, ram, _) = machine(BREAK, 0, 0x1000, Endianness::Little);
    ram.write_slice(&INC.to_le_bytes(), GuestAddress(0x1004))
        .unwrap();
    cpu.set_debugger_active(true);
    assert!(cpu.supports_debug_breakpoints());
    cpu.set_debug_breakpoint(0x1000).unwrap();
    assert!(cpu.set_debug_breakpoint(0x1001).is_err());
    assert!(cpu.set_debug_breakpoint(1 << 32).is_err());
    let saved = cpu.debugger_controls().unwrap();
    let mut bad = saved.clone();
    bad.breakpoints.push(3);
    bad.active = false;
    assert!(cpu.bind_debugger_controls(&bad).is_err());
    assert_eq!(cpu.debugger_controls(), Some(saved));
    assert!(matches!(
        cpu.run(),
        Ok(VcpuExit::GdbBreakpoint { addr: 0x1000 })
    ));
    assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x1000, 0));
    cpu.clear_debug_breakpoint(0x1000).unwrap();
    assert!(matches!(
        cpu.run(),
        Ok(VcpuExit::GdbBreakpoint { addr: 0x1000 })
    ));
    assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x1004, 1));
    cpu.set_single_step(true);
    assert!(matches!(cpu.run(), Ok(VcpuExit::GdbStep)));
    assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x1008, 2));
    assert_eq!(regs(&cpu).r[0], 1);
    let mut code = [0; 4];
    ram.read_slice(&mut code, GuestAddress(0x1000)).unwrap();
    assert_eq!(code, BREAK.to_le_bytes());
}

#[cfg(feature = "debug")]
#[test]
fn debugger_step_cannot_split_a_suspended_mmio_packet() {
    let (mut cpu, _, _) = machine(0x9181_c006, 0xf000_0000, 0x1000, Endianness::Little);
    cpu.set_single_step(true);
    assert!(matches!(cpu.run(), Ok(VcpuExit::MmioRead { .. })));
    cpu.set_debug_breakpoint(0x1000).unwrap();
    assert!(matches!(cpu.run(), Ok(VcpuExit::MmioRead { .. })));
    cpu.complete_io_in(&77u32.to_le_bytes());
    assert!(matches!(cpu.run(), Ok(VcpuExit::GdbStep)));
    assert_eq!((cpu.current_pc(), cpu.instruction_count()), (0x1004, 1));
    assert_eq!(regs(&cpu).r[6], 77);
}
