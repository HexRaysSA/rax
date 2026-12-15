//! HVM 80-NB419-3 Tables 5-1..3 and 7-1..2. Drive the guest ABI with
//! LLVM 22 words. Observe the record through vmgetregs, including after
//! returning from an event and taking a different one.
use super::packet_memory::{context, function_at, regs};
use rax::config::{Endianness, HexagonIsa};
use rax::isa::hexagon::{HexagonHvm, HexagonVcpu};
use rax::smir::ir::context::ArchRegState;
use rax::smir::optimize::OptLevel;
use rax::smir::{BlockResult, ExitReason, FlatMemory, SmirContext, SmirInterpreter};
use rax::vm::snapshot::EmulatorState;
use rax::vm::vcpu::{CpuState, HexagonRegisters, VCpu, VcpuExit};
use std::sync::Arc;
use vm_memory::{Bytes, GuestAddress, GuestMemoryMmap};

const LEVELS: [OptLevel; 3] = [OptLevel::O0, OptLevel::O1, OptLevel::O2];
const SETVEC: u32 = 0x5480_c008;
const SETIE: u32 = 0x5480_c00c;
const GETIE: u32 = 0x5480_c010;
const SETREGS: u32 = 0x5480_c214;
const GETREGS: u32 = 0x5480_c218;
const RTE: u32 = 0x5480_c004;
const NEWMAP: u32 = 0x5480_c10c;
const TRAP: u32 = 0x5400_d414; // trap0(#0xa5)
const ENABLED_USER: u32 = 0xc000_0000;

struct Guest {
    cpu: HexagonVcpu,
    ctx: SmirContext,
    mem: FlatMemory,
    level: OptLevel,
    image: Vec<u8>,
}

impl Guest {
    fn new(level: OptLevel, programs: &[(usize, &[u32])], pde: u32) -> Self {
        let mut image = vec![0; 0x8000];
        image[0x2000..0x2004].copy_from_slice(&pde.to_le_bytes());
        for &(start, words) in programs {
            for (i, word) in words.iter().enumerate() {
                image[start + 4 * i..start + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        let ram =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), image.len())]).unwrap());
        ram.write_slice(&image, GuestAddress(0)).unwrap();
        let mut before = HexagonRegisters::default();
        before.set_pc(0x1000);
        before.r[0] = 0x1800;
        before.r[1] = 1;
        before.r[4] = 0x6000;
        before.r[8] = 0x2000;
        before.r[29] = 0x4000;
        let mut cpu = HexagonVcpu::new_hvm(0, ram, HexagonIsa::V68, Endianness::Little);
        cpu.set_state(&CpuState::hexagon(before.clone())).unwrap();
        let mut ctx = context(&before);
        let ArchRegState::Hexagon(h) = &mut ctx.arch_regs else {
            unreachable!()
        };
        h.hvm = Some(HexagonHvm::default());
        let mut mem = FlatMemory::new(image.len());
        mem.load(0, &image);
        Self {
            cpu,
            ctx,
            mem,
            level,
            image,
        }
    }

    fn args(&mut self, values: &[u32]) {
        let mut r = regs(&self.cpu);
        r.r[..values.len()].copy_from_slice(values);
        self.cpu.update_state(&CpuState::hexagon(r)).unwrap();
        let ArchRegState::Hexagon(h) = &mut self.ctx.arch_regs else {
            unreachable!()
        };
        for (index, value) in values.iter().copied().enumerate() {
            h.set_r(index as u8, value);
        }
    }

    fn restore_cpu(&mut self) {
        let saved = self.cpu.capture_backend_context().unwrap().unwrap();
        let explicit = matches!(&self.ctx.arch_regs, ArchRegState::Hexagon(h) if h.user_packet_count_access.is_some());
        let clocks =
            matches!(&self.ctx.arch_regs, ArchRegState::Hexagon(h) if h.clocks!=Default::default());
        assert_eq!(
            &saved.data[..8],
            if clocks {
                b"RAXHM009"
            } else if explicit {
                b"RAXHM008"
            } else {
                b"RAXHM005"
            }
        );
        let state = self.cpu.get_state().unwrap();
        let ram =
            Arc::new(GuestMemoryMmap::from_ranges(&[(GuestAddress(0), self.image.len())]).unwrap());
        ram.write_slice(&self.image, GuestAddress(0)).unwrap();
        self.cpu = HexagonVcpu::new_hvm(0, ram, HexagonIsa::V68, Endianness::Little);
        self.cpu
            .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
            .unwrap();
    }

    fn step(&mut self, to: u32, retire: bool) -> HexagonRegisters {
        let pc = self.cpu.current_pc();
        assert_eq!(self.ctx.pc, pc);
        let mut words = vec![];
        for chunk in self.image[pc as usize..].chunks_exact(4).take(4) {
            let word = u32::from_le_bytes(chunk.try_into().unwrap());
            words.push(word);
            if matches!(word >> 14 & 3, 0 | 3) {
                break;
            }
        }
        let n = self.ctx.insn_count + u64::from(retire);
        let result = self.cpu.step_insn();
        assert!(
            matches!(result, Ok(None)),
            "direct at {pc:#x} {words:x?} {result:?}"
        );
        assert_eq!(self.cpu.current_pc(), u64::from(to), "direct at {pc:#x}");
        assert_eq!(self.cpu.instruction_count(), n, "direct at {pc:#x}");
        let f = function_at(&words, self.level, HexagonIsa::V68, pc);
        let result = SmirInterpreter::new().execute_block(
            &mut self.ctx,
            &mut self.mem,
            f.entry_block().unwrap(),
        );
        if (words[0] >> 24) == 0x54 || !retire {
            assert!(
                matches!(result,BlockResult::Continue(a) if a==u64::from(to)),
                "{pc:#x} {result:?}"
            );
        } else {
            assert!(
                matches!(result, BlockResult::Exit(ExitReason::Halt)),
                "{pc:#x} {result:?}"
            );
        }
        assert_eq!(self.ctx.pc, u64::from(to), "lifted at {pc:#x}");
        assert_eq!(self.ctx.insn_count, n);
        let r = regs(&self.cpu);
        let ArchRegState::Hexagon(h) = &self.ctx.arch_regs else {
            unreachable!()
        };
        assert_eq!(h.r, r.r, "{pc:#x} {words:x?}");
        assert_eq!(h.sp, r.r[29]);
        assert_eq!(
            h.upcycle,
            u64::from(r.c[14]) | (u64::from(r.c[15]) << 32),
            "UPCYCLE at {pc:x}"
        );
        assert_eq!(
            h.utimer,
            u64::from(r.c[30]) | (u64::from(r.c[31]) << 32),
            "UTIMER at {pc:x}"
        );
        assert_eq!(
            h.packet_count,
            u64::from(r.c[18]) | (u64::from(r.c[19]) << 32),
            "PKTCOUNT at {pc:x}"
        );
        assert_eq!(h.pc, to);
        r
    }

    fn enter_user(level: OptLevel, user: &[u32], general: &[u32], trap: &[u32]) -> Self {
        Self::enter_user_on_map(level, user, general, trap, 0x825)
    }

    fn enter_user_on_map(
        level: OptLevel,
        user: &[u32],
        general: &[u32],
        trap: &[u32],
        pde: u32,
    ) -> Self {
        // Set GEVB, install a 4 MiB user-executable identity map, provide the initial
        // GELR/GSR/GOSP in R0..R2, and use vmrte to enter User mode.
        let mut guest = Self::new(
            level,
            &[
                (
                    0x1000,
                    &[
                        SETVEC,
                        0x7068_c000,
                        NEWMAP,
                        0x780a_c000,
                        0x0c00_4000,
                        0x7800_c001,
                        0x7848_c002,
                        0x7800_c543,
                        SETREGS,
                        RTE,
                    ],
                ),
                (0x1400, user),
                (0x1808, general),
                (0x1814, trap),
            ],
            pde,
        );
        for to in [
            0x1004, 0x1008, 0x100c, 0x1010, 0x1018, 0x101c, 0x1020, 0x1024,
        ] {
            guest.step(to, true);
        }
        assert_eq!(guest.step(0x1400, true).r[29], 0x5000);
        guest
    }
}

#[test]
fn user_trap_retires_then_privileged_instruction_faults_without_retiring() {
    for level in LEVELS {
        let mut g = Guest::enter_user(level, &[TRAP, SETVEC], &[GETREGS, GETIE], &[GETREGS, RTE]);
        assert_eq!(g.step(0x1814, true).r[29], 0x4000);
        let frame = g.step(0x1818, true);
        assert_eq!(&frame.r[..3], &[0x1404, ENABLED_USER | 0xa5, 0x5000]);
        assert_eq!(g.step(0x1404, true).r[29], 0x5000);
        assert_eq!(g.step(0x1808, false).r[29], 0x4000);
        assert_eq!(
            &g.step(0x180c, true).r[..3],
            &[0x1404, ENABLED_USER | 0x1b, 0x5000]
        );
        assert_eq!(g.step(0x1810, true).r[0], 0);
    }
}

#[test]
fn user_data_fault_restores_old_registers_and_guest_stack_at_the_packet_pc() {
    for level in LEVELS {
        // R0=R8 in the packet before a denied load to R3.
        let mut g = Guest::enter_user(level, &[0x7068_4000, 0x9184_c003], &[GETREGS, RTE], &[]);
        for _ in 0..2 {
            let saved = g.step(0x1808, false);
            assert_eq!(saved.r[29], 0x4000);
            assert_ne!(saved.r[0], 0x2000);
            assert_eq!(
                &g.step(0x180c, true).r[..4],
                &[0x1400, ENABLED_USER | 0x22, 0x5000, 0x6000]
            );
            assert_eq!(g.step(0x1400, true).r[29], 0x5000);
        }
    }
}

#[test]
fn nested_guest_trap_replaces_the_record_and_does_not_swap_stacks() {
    for level in LEVELS {
        let mut g = Guest::enter_user(level, &[0x5400_c004], &[], &[GETREGS, TRAP]);
        g.step(0x1814, true);
        assert_eq!(
            &g.step(0x1818, true).r[..3],
            &[0x1404, ENABLED_USER | 1, 0x5000]
        );
        assert_eq!(g.step(0x1814, true).r[29], 0x4000);
        assert_eq!(&g.step(0x1818, true).r[..3], &[0x181c, 0xa5, 0x5000]);
    }
}

#[test]
fn vmsetie_uses_bit_zero_and_failed_vector_replacement_preserves_the_original() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (
                    0x1000,
                    &[
                        SETVEC,
                        0x7800_c060,
                        SETIE,
                        GETIE,
                        0x7800_c040,
                        SETIE,
                        GETIE,
                        0x780c_c020,
                        SETVEC,
                        0x5400_df1c,
                    ],
                ),
                (0x1814, &[GETREGS]),
            ],
            0,
        );
        for (i, v) in [0, 3, 0, 1, 2, 1, 0, 0x1801, u32::MAX]
            .into_iter()
            .enumerate()
        {
            assert_eq!(g.step(0x1004 + 4 * i as u32, true).r[0], v);
        }
        g.step(0x1814, true);
        assert_eq!(&g.step(0x1818, true).r[..2], &[0x1028, 0xff]);
    }
}

#[test]
fn misaligned_user_access_precedes_page_permissions_and_sets_gbadva() {
    for level in LEVELS {
        for (access, cause) in [
            (0x9184_c003, 0x20),
            (0xa184_c000, 0x21),
            (0xa0c4_c000, 0x21),
        ] {
            let mut g = Guest::enter_user(level, &[0x7850_c024, access], &[GETREGS], &[]);
            assert_eq!(g.step(0x1404, true).r[4], 0x6001);
            g.step(0x1808, false);
            assert_eq!(
                &g.step(0x180c, true).r[..4],
                &[0x1404, ENABLED_USER | cause, 0x5000, 0x6001]
            );
        }
    }
}

#[test]
fn invalid_logical_table_uses_the_machine_check_vector() {
    for level in LEVELS {
        // Only segment 1 points to a table outside the assigned RAM.
        // Segment 0 continues to contain executable handler code.
        let mut g = Guest::new(
            level,
            &[
                (
                    0x1000,
                    &[
                        SETVEC,
                        0x7068_c000,
                        NEWMAP,
                        0x0004_4180,
                        0x7800_c004,
                        0x9184_c003,
                    ],
                ),
                (0x1804, &[GETREGS]),
                (0x2004, &[0x10000]),
            ],
            0x805,
        );
        for to in [0x1004, 0x1008, 0x100c, 0x1014] {
            g.step(to, true);
        }
        assert_eq!(g.step(0x1804, false).r[4], 0x0040_6000);
        assert_eq!(&g.step(0x1808, true).r[..2], &[0x1014, 3]);
    }
}

#[test]
fn restoring_both_sides_of_a_user_trap_keeps_the_appropriate_stack() {
    for level in LEVELS {
        let mut g = Guest::enter_user(level, &[TRAP, TRAP], &[], &[GETREGS, RTE]);
        for (to, sp) in [
            (0x1814, 0x4000),
            (0x1818, 0x4000),
            (0x1404, 0x5000),
            (0x1814, 0x4000),
        ] {
            let saved = g.cpu.capture_backend_context().unwrap().unwrap();
            let state = g.cpu.get_state().unwrap();
            let ram = Arc::new(
                GuestMemoryMmap::from_ranges(&[(GuestAddress(0), g.image.len())]).unwrap(),
            );
            ram.write_slice(&g.image, GuestAddress(0)).unwrap();
            g.cpu = HexagonVcpu::new_hvm(0, ram, HexagonIsa::V68, Endianness::Little);
            g.cpu
                .restore_checkpoint_context(&state, &EmulatorState::default(), Some(&saved))
                .unwrap();
            assert_eq!(g.step(to, true).r[29], sp);
        }
        assert_eq!(
            &g.step(0x1818, true).r[..3],
            &[0x1408, ENABLED_USER | 0xa5, 0x5000]
        );
    }
}

#[test]
fn no_instruction_after_vmstop_or_unhandled_software_trap_can_issue() {
    for word in [0x5480_c20c, TRAP] {
        for level in LEVELS {
            let mut g = Guest::new(level, &[(0x1000, &[word, 0x7800_c540])], 0);
            for (pc, insn) in [(0x1000, word), (0x1004, 0x7800_c540)] {
                assert!(matches!(g.cpu.step_insn(), Ok(Some(VcpuExit::Shutdown))));
                assert_eq!(g.cpu.instruction_count(), 1);
                assert_eq!(g.cpu.current_pc(), 0x1004);
                let f = function_at(&[insn], level, HexagonIsa::V68, pc);
                let result = SmirInterpreter::new().execute_block(
                    &mut g.ctx,
                    &mut g.mem,
                    f.entry_block().unwrap(),
                );
                assert!(matches!(result, BlockResult::Exit(ExitReason::Halt)));
                assert_eq!(g.ctx.insn_count, 1);
                assert_eq!(g.ctx.pc, 0x1004);
            }
        }
    }
}

#[test]
fn registration_only_requires_instruction_alignment_and_version_matches_appendix_b() {
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (0x1000, &[0x5480_c000, 0x780c_c080, SETVEC, 0x5400_c000]),
                (0x1818, &[GETREGS]),
            ],
            0,
        );
        assert_eq!(g.step(0x1004, true).r[0], 0x700);
        assert_eq!(g.step(0x1008, true).r[0], 0x1804);
        assert_eq!(g.step(0x100c, true).r[0], 0);
        g.step(0x1818, true);
        assert_eq!(&g.step(0x181c, true).r[..2], &[0x1010, 0]);
    }
}

#[path = "hvm_interrupts.rs"]
mod interrupts;

#[path = "hvm_guest_registers.rs"]
mod guest_registers;

#[path = "supervisor_registers.rs"]
mod supervisor_registers;

#[path = "hvm_time.rs"]
mod time;

#[path = "hvm_processor.rs"]
mod processor;

#[test]
fn frame_overflow_delivers_the_faulting_packet_in_guest_and_user_modes() {
    // FRAMELIMIT = R3, then allocframe(#16). Each new SP is one
    // byte below the limit. The exception must observe the old stack.
    let program = [0x6223_c010u32, 0xa09d_c002];
    for level in LEVELS {
        let mut g = Guest::new(
            level,
            &[
                (0x1000, &[SETVEC, program[0], program[1]]),
                (0x1808, &[GETREGS]),
            ],
            0,
        );
        g.step(0x1004, true);
        g.args(&[0, 0, 0, 0x3fe9]);
        g.step(0x1008, true);
        g.restore_cpu();
        assert_eq!(g.step(0x1808, false).r[29], 0x4000);
        assert_eq!(&g.step(0x180c, true).r[..2], &[0x1008, 0x27]);
        // A missing user write permission takes priority over overflow.
        for (page, cause) in [(0xe25, 0x27), (0x825, 0x23)] {
            let mut u = Guest::enter_user_on_map(level, &program, &[GETREGS], &[], page);
            u.args(&[0, 0, 0, 0x4fe9]);
            u.step(0x1404, true);
            assert_eq!(u.step(0x1808, false).r[29], 0x4000);
            let record = u.step(0x180c, true);
            assert_eq!(&record.r[..3], &[0x1404, ENABLED_USER | cause, 0x5000]);
            if cause == 0x23 {
                assert_eq!(record.r[3], 0x4ff8);
            }
        }
    }
}

#[test]
fn packet_count_selects_the_entry_mode_and_excludes_virtual_traps() {
    const READ: u32 = 0x6812_c008;
    const WRITE: u32 = 0x6220_c012;
    for level in LEVELS {
        for mask in [0u32, 1 << 10, 1 << 11, 1 << 12, 7 << 10] {
            for grant in [None, Some(true), Some(false)] {
                let mut g = Guest::enter_user(
                    level,
                    &[WRITE, READ, TRAP],
                    &[GETREGS],
                    &[READ, GETREGS, RTE],
                );
                let mut r = regs(&g.cpu);
                r.c[8] = mask;
                r.c[18] = 99;
                r.r[0] = 42;
                g.cpu.update_state(&CpuState::hexagon(r)).unwrap();
                g.cpu.set_user_packet_count_access(grant).unwrap();
                let ArchRegState::Hexagon(h) = &mut g.ctx.arch_regs else {
                    unreachable!()
                };
                h.usr = mask;
                h.packet_count = 99;
                h.r[0] = 42;
                h.user_packet_count_access = grant;
                g.restore_cpu();
                let user = u32::from(mask & (1 << 10) != 0);
                let guest = u32::from(mask & (1 << 11) != 0);
                let after_store = if grant == Some(true) { 42 } else { 99 + user };
                assert_eq!(g.step(0x1404, true).c[18], after_store);
                let read = g.step(0x1408, true);
                assert_eq!(read.r[8], if grant == Some(true) { 42 } else { 0 });
                let after_user = after_store + user;
                assert_eq!(read.c[18], after_user);
                assert_eq!(g.step(0x1814, true).c[18], after_user);
                let read = g.step(0x1818, true);
                assert_eq!(read.r[8], after_user);
                assert_eq!(read.c[18], after_user + guest);
                assert_eq!(g.step(0x181c, true).c[18], after_user + guest);
                assert_eq!(g.step(0x140c, true).c[18], after_user + guest);
            }
        }
    }
}

#[test]
fn vector_collision_is_delivered_before_the_companion_load_in_both_modes() {
    // { V5=V1; V5=V2; R3=memw(R4) }. The unmapped companion may
    // neither replace the entry fault nor publish an earlier result.
    let packet = [0x1e03_61e5, 0x1e03_62e5, 0x9184_c003];
    for level in LEVELS {
        let mut guest = Guest::new(
            level,
            &[(0x1000, &[SETVEC]), (0x1004, &packet), (0x1808, &[GETREGS])],
            0,
        );
        guest.step(0x1004, true);
        let user = Guest::enter_user(level, &packet, &[GETREGS], &[]);
        for (mut machine, pc, status) in [(guest, 0x1004, 0), (user, 0x1400, ENABLED_USER)] {
            machine.args(&[0, 0, 0, 42, 0x8000_0000]);
            assert_eq!(machine.step(0x1808, false).r[3], 42);
            assert_eq!(&machine.step(0x180c, true).r[..2], &[pc, status | 0x1d]);
        }
    }
}

#[test]
fn a_load_overlapping_its_address_update_takes_priority_over_translation() {
    for level in LEVELS {
        let packet = [0x9bc5_c024]; // R5:4=memd(R5++#8)
        let mut guest = Guest::new(
            level,
            &[(0x1000, &[SETVEC]), (0x1004, &packet), (0x1808, &[GETREGS])],
            0,
        );
        guest.step(0x1004, true);
        let user = Guest::enter_user(level, &packet, &[GETREGS], &[]);
        for (mut machine, pc, status) in [(guest, 0x1004, 0), (user, 0x1400, ENABLED_USER)] {
            machine.args(&[0, 0, 0, 0, 42, 0x8000_0000]);
            assert_eq!(&machine.step(0x1808, false).r[4..6], &[42, 0x8000_0000]);
            assert_eq!(&machine.step(0x180c, true).r[..2], &[pc, status | 0x1d]);
        }
    }
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn native_frame_limit_preserves_the_original_user_stack_and_access_priority() {
    // Both cases would cross the stack limit. User permission
    // determines whether the stack check can be reached.
    for level in LEVELS {
        for (page, cause) in [(0xe25, 0x27), (0x825, 0x23)] {
            let program = [0x6223_c010u32, 0xa09d_c002];
            let mut u = Guest::enter_user_on_map(level, &program, &[GETREGS], &[], page);
            u.args(&[0, 0, 0, 0x4fe9]);
            u.step(0x1404, true);
            let before = u.cpu.instruction_count();
            let start = u.cpu.jit_stats();
            assert!(u.cpu.step_jit(level).unwrap().is_none());
            assert_eq!(u.cpu.current_pc(), 0x1808);
            assert_eq!(u.cpu.instruction_count(), before);
            assert_eq!(regs(&u.cpu).r[29], 0x4000);
            let end = u.cpu.jit_stats();
            if std::env::var_os("RAX_NO_JIT").is_none() {
                assert_eq!(end.fallbacks, start.fallbacks);
                assert_eq!(end.compilations, start.compilations + 1);
                assert_eq!(
                    end.native_packets - start.native_packets,
                    u64::from(cause == 0x27)
                );
            }
            assert!(u.cpu.step_insn().unwrap().is_none());
            let record = regs(&u.cpu);
            assert_eq!(&record.r[..3], &[0x1404, ENABLED_USER | cause, 0x5000]);
            if cause == 0x23 {
                assert_eq!(record.r[3], 0x4ff8);
            }
        }
    }
}
