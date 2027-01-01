//! CPU adapter contracts. Instruction bytes were produced with `llvm-mc`
//! (`-triple=aarch64 -mattr=+v8.2a`, `-triple=armv7a -mattr=+vfp3`,
//! `-triple=thumbv7a`, `-triple=riscv64 -mattr=+m,+a,+f,+d,+c,+zicsr,
//! +zicntr`, `-triple=x86_64 -x86-asm-syntax=intel`). Expected exception
//! reporting follows the Arm ARM (preferred return addresses of SVC, BRK,
//! BKPT, and synchronous aborts; PL0 access to CP15 and the FP system
//! registers; ARMv8's AArch32 without SWP and, lacking mixed-endian EL0,
//! SETEND), the RISC-V Privileged ISA (ECALL/EBREAK epc, U-mode CSR
//! privilege, MRET privilege), and Linux's EL0/U-mode register
//! configuration.

use super::aarch32::{A32Exit, A32UserCpu};
use super::aarch64::{A64Exit, A64UserCpu};
use super::riscv64::{RvExit, RvUserCpu};
use super::x86_64::{RESERVED_PHYS, X86Exit, X86UserCpu};
use super::{AccessFault, AccessFaultKind};
use rax_core::error::MemoryAccessKind;
use rax_isa_riscv::RiscVConfig;
use rax_model_arm::common::cpu::ArmCpu;
use rax_user_core::mm::{AddressSpace, Mapping, PAGE_SIZE, Perms, SpaceConfig};

#[cfg(all(feature = "smir-jit", target_arch = "aarch64"))]
mod aarch64_jit;
mod address_space;
mod storage_defaults;

const CODE: u64 = 0x10000;
const DATA: u64 = 0x20000;
const RODATA: u64 = 0x30000;
const UNMAPPED: u64 = 0x40000;

fn space(code: &[u8]) -> AddressSpace {
    let s = AddressSpace::new(SpaceConfig {
        va_limit: 1 << 47,
        arena_bytes: 64 * PAGE_SIZE,
        reserved_phys: RESERVED_PHYS.to_vec(),
    })
    .unwrap();
    s.map(
        CODE,
        PAGE_SIZE,
        Mapping::anonymous(Perms::READ | Perms::EXEC),
    )
    .unwrap();
    s.map(
        DATA,
        PAGE_SIZE,
        Mapping::anonymous(Perms::READ | Perms::WRITE),
    )
    .unwrap();
    s.map(RODATA, PAGE_SIZE, Mapping::anonymous(Perms::READ))
        .unwrap();
    s.write_raw(CODE, code).unwrap();
    s
}

fn words(ws: &[u32]) -> Vec<u8> {
    ws.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// ------------------------------------------------------------------ AArch64

#[test]
fn a64_user_lse_updates_share_one_modification_order() {
    use super::aarch64::UserArmMemory;
    use rax_memory::atomic_ram::RamAtomicOp;
    use rax_model_arm::common::memory::ArmMemory;
    use std::sync::{Barrier, atomic::Ordering::AcqRel};

    let space = space(&[]);
    let start = Barrier::new(4);
    std::thread::scope(|scope| {
        for worker in 0..4 {
            let mut view = UserArmMemory::new(space.clone());
            let start = &start;
            scope.spawn(move || {
                start.wait();
                for _ in 0..2000 {
                    if worker % 2 == 0 {
                        view.atomic_rmw_le(DATA, 8, RamAtomicOp::Add, 1, AcqRel)
                            .unwrap();
                    } else {
                        let mut old = 0;
                        loop {
                            let (seen, updated) =
                                view.atomic_cas_le(DATA, 8, old, old + 1, AcqRel).unwrap();
                            if updated {
                                break;
                            }
                            old = seen;
                        }
                    }
                }
            });
        }
    });
    let mut bytes = [0; 8];
    space.read(DATA, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 8000);
}

#[test]
fn a64_user_lse_checks_mapping_and_invalidates_reservations() {
    use super::aarch64::UserArmMemory;
    use rax_model_arm::common::memory::{ArmMemory, MemoryError};
    use std::sync::atomic::Ordering::Release;
    let space = space(&[]);
    let mut view = UserArmMemory::new(space.clone());
    let mut peer = UserArmMemory::new(space);
    for width in [1, 2, 4, 8] {
        assert!(matches!(
            view.atomic_cas_le(RODATA, width, 1, 2, Release),
            Err(MemoryError::Permission { .. })
        ));
        let addr = DATA + width as u64;
        peer.read_exclusive(addr, width).unwrap();
        assert_eq!(
            view.atomic_cas_le(addr, width, 0, 1, Release).unwrap(),
            (0, true)
        );
        assert!(!peer.write_exclusive(addr, &[0; 8][..width]).unwrap());
    }
    // The access leaves its block of 16 bytes.
    assert!(matches!(
        view.atomic_cas_le(DATA + 9, 8, 0, 1, Release),
        Err(MemoryError::Alignment { .. })
    ));
    for size in [4, 8] {
        let addr = DATA + 32 * size as u64;
        assert_eq!(
            view.atomic_cas_pair_le(addr, size, (0, 0), (7, 9), Release)
                .unwrap(),
            ((0, 0), true)
        );
        assert_eq!(
            peer.atomic_cas_pair_le(addr, size, (0, 0), (1, 2), Release)
                .unwrap(),
            ((7, 9), false)
        );
    }
}

const A64_MOV_X8_93: u32 = 0xd280_0ba8;
const A64_SVC_0: u32 = 0xd400_0001;
const A64_BRK_1000: u32 = 0xd420_7d00;
const A64_UDF_0: u32 = 0x0000_0000;
const A64_LDR_X0_X1: u32 = 0xf940_0020;
const A64_STR_X0_X1: u32 = 0xf900_0020;
const A64_MSR_TPIDR_X0: u32 = 0xd51b_d040;
const A64_MRS_X1_TPIDR: u32 = 0xd53b_d041;
const A64_MRS_X0_SCTLR_EL1: u32 = 0xd538_1000;
const A64_MRS_X0_CNTVCT: u32 = 0xd53b_e040;
const A64_LDXR_X0_X1: u32 = 0xc85f_7c20;
const A64_STXR_W2_X0_X1: u32 = 0xc802_7c20;
const A64_HVC_0: u32 = 0xd400_0002;
const A64_WFE: u32 = 0xd503_205f;
const A64_WFI: u32 = 0xd503_207f;
const A64_FMOV_D0_1: u32 = 0x1e6e_1000;
const A64_FADD_D1_D0_D0: u32 = 0x1e60_2801;
const A64_DC_CVAU_X1: u32 = 0xd50b_7b21;
const A64_IC_IVAU_X1: u32 = 0xd50b_7521;
const A64_DSB_ISH: u32 = 0xd503_3b9f;
const A64_ISB: u32 = 0xd503_3fdf;
const A64_MRS_X0_MIDR: u32 = 0xd538_0000;
const A64_HLT_0: u32 = 0xd440_0000;

fn a64(code: &[u32]) -> A64UserCpu {
    let s = space(&words(code));
    let mut cpu = A64UserCpu::new(&s);
    cpu.core_mut().set_pc(CODE);
    cpu.set_sp(DATA + 0x800);
    cpu
}

#[test]
fn a64_starts_at_el0_with_sp_el0() {
    let cpu = a64(&[A64_SVC_0]);
    assert_eq!(cpu.core().current_el(), 0);
    assert_eq!(cpu.sp(), DATA + 0x800);
}

#[test]
fn a64_svc_reports_immediate_with_pc_past_it() {
    let mut cpu = a64(&[A64_MOV_X8_93, A64_SVC_0]);
    assert_eq!(
        cpu.run(100),
        A64Exit::Svc {
            imm: 0,
            pc: CODE + 4
        }
    );
    assert_eq!(
        cpu.pc(),
        CODE + 8,
        "SVC's preferred return address is the next instruction"
    );
    assert_eq!(cpu.core().get_x(8), 93);
}

#[test]
fn a64_brk_and_undefined_leave_pc_at_the_instruction() {
    let mut cpu = a64(&[A64_BRK_1000]);
    assert_eq!(
        cpu.run(10),
        A64Exit::Brk {
            imm: 1000,
            pc: CODE
        }
    );
    assert_eq!(cpu.pc(), CODE);

    for insn in [A64_UDF_0, A64_HVC_0, A64_HLT_0, A64_MRS_X0_SCTLR_EL1] {
        let mut cpu = a64(&[insn]);
        match cpu.run(10) {
            A64Exit::Undefined { pc, .. } => assert_eq!(pc, CODE, "{insn:#010x}"),
            other => panic!("{insn:#010x}: expected UNDEFINED, got {other:?}"),
        }
        assert_eq!(cpu.pc(), CODE, "{insn:#010x}");
    }
}

#[test]
fn a64_memory_faults_are_precise_and_classified() {
    let cases = [
        (
            A64_LDR_X0_X1,
            UNMAPPED + 8,
            MemoryAccessKind::Read,
            AccessFaultKind::Unmapped,
        ),
        (
            A64_STR_X0_X1,
            RODATA + 8,
            MemoryAccessKind::Write,
            AccessFaultKind::Permission,
        ),
    ];
    for (insn, addr, access, kind) in cases {
        let mut cpu = a64(&[insn]);
        cpu.core_mut().set_x(1, addr);
        assert_eq!(
            cpu.run(10),
            A64Exit::Fault(AccessFault {
                addr,
                access,
                kind,
                pc: CODE
            })
        );
        assert_eq!(cpu.pc(), CODE);
    }
    // Instruction fetch requires execute permission.
    let mut cpu = a64(&[A64_SVC_0]);
    cpu.core_mut().set_pc(DATA);
    assert_eq!(
        cpu.run(10),
        A64Exit::Fault(AccessFault {
            addr: DATA,
            access: MemoryAccessKind::Fetch,
            kind: AccessFaultKind::Permission,
            pc: DATA
        })
    );
}

#[test]
fn a64_el0_thread_pointer_registers_are_accessible() {
    let mut cpu = a64(&[A64_MSR_TPIDR_X0, A64_MRS_X1_TPIDR, A64_SVC_0]);
    cpu.core_mut().set_x(0, 0x1234_5678_9abc);
    assert!(matches!(cpu.run(10), A64Exit::Svc { .. }));
    assert_eq!(cpu.core().get_x(1), 0x1234_5678_9abc);
    assert_eq!(cpu.core().tpidr_el0(), 0x1234_5678_9abc);
}

#[test]
fn a64_virtual_counter_follows_host_time() {
    let mut cpu = a64(&[A64_MRS_X0_CNTVCT, A64_SVC_0]);
    assert!(matches!(cpu.run(10), A64Exit::Svc { .. }));
    let first = cpu.core().get_x(0);
    std::thread::sleep(std::time::Duration::from_millis(2));
    cpu.core_mut().set_pc(CODE);
    assert!(matches!(cpu.run(10), A64Exit::Svc { .. }));
    let second = cpu.core().get_x(0);
    // 2 ms at 62.5 MHz is 125000 ticks; allow scheduling slack above.
    assert!(second - first >= 125_000, "{first} -> {second}");
}

#[test]
fn a64_exclusive_monitor_survives_same_thread_budget_yields() {
    // LDXR and STXR are separate host slices of the same guest thread.
    let mut cpu = a64(&[A64_LDXR_X0_X1, A64_STXR_W2_X0_X1, A64_SVC_0]);
    cpu.core_mut().set_x(1, DATA);
    assert_eq!(cpu.run(1), A64Exit::Yield);
    assert_eq!(cpu.run(1), A64Exit::Yield);
    assert_eq!(cpu.core().get_x(2), 0, "STXR succeeds after budget yield");
    assert!(matches!(cpu.run(1), A64Exit::Svc { .. }));
}

#[test]
fn a64_exclusive_monitor_survives_completed_wait_hint() {
    for (hint, name) in [(A64_WFI, "WFI"), (A64_WFE, "WFE")] {
        let mut cpu = a64(&[A64_LDXR_X0_X1, hint, A64_STXR_W2_X0_X1, A64_SVC_0]);
        cpu.core_mut().set_x(1, DATA);
        assert_eq!(cpu.run(1), A64Exit::Yield);
        assert_eq!(cpu.run(1), A64Exit::Yield, "{name}");
        assert_eq!(cpu.run(1), A64Exit::Yield);
        assert_eq!(
            cpu.core().get_x(2),
            0,
            "{name} completion is not an exception"
        );
    }
}

#[test]
fn a64_observation_preserves_budgets_early_wait_yields_and_exclusives() {
    for hint in [A64_WFI, A64_WFE] {
        let mut cpu = a64(&[A64_LDXR_X0_X1, hint, A64_STXR_W2_X0_X1, A64_SVC_0]);
        cpu.core_mut().set_x(1, DATA);
        let mut ordinals = Vec::new();
        assert_eq!(
            cpu.run_observed(0, |i, _| {
                ordinals.push(i);
                Ok(())
            }),
            A64Exit::Yield
        );
        assert!(ordinals.is_empty());
        assert_eq!(cpu.pc(), CODE);
        assert_eq!(
            cpu.run_observed(100, |i, _| {
                ordinals.push(i);
                Ok(())
            }),
            A64Exit::Yield
        );
        assert_eq!(ordinals, [0, 1]);
        assert_eq!(cpu.pc(), CODE + 8, "wait hint must yield immediately");
        ordinals.clear();
        assert_eq!(
            cpu.run_observed(1, |i, _| {
                ordinals.push(i);
                Ok(())
            }),
            A64Exit::Yield
        );
        assert_eq!(ordinals, [0]);
        assert_eq!(
            cpu.core().get_x(2),
            0,
            "observation must preserve the reservation"
        );
        assert!(matches!(cpu.run(1), A64Exit::Svc { .. }));
    }
}

#[test]
fn a64_observation_failure_stops_before_the_selected_instruction() {
    let mut cpu = a64(&[A64_MOV_X8_93, A64_SVC_0]);
    assert_eq!(
        cpu.run_observed(20, |i, _| {
            if i == 1 {
                Err("observation failed".into())
            } else {
                Ok(())
            }
        }),
        A64Exit::Internal("observation failed".into())
    );
    assert_eq!(cpu.pc(), CODE + 4);
    assert_eq!(cpu.core().get_x(8), 93);
    assert!(matches!(cpu.run(1), A64Exit::Svc { .. }));
}

#[test]
fn a64_exclusive_monitor_clears_on_explicit_thread_switch() {
    // The OS scheduler clears the outgoing thread's local monitor on an
    // actual guest TID switch; a host budget yield alone does not do so.
    let mut cpu = a64(&[A64_LDXR_X0_X1, A64_STXR_W2_X0_X1, A64_SVC_0]);
    cpu.core_mut().set_x(1, DATA);
    assert_eq!(cpu.run(1), A64Exit::Yield);
    cpu.core_mut().clear_exclusive_monitor();
    assert_eq!(cpu.run(1), A64Exit::Yield);
    assert_eq!(cpu.core().get_x(2), 1, "STXR fails after a guest switch");
}

#[test]
fn a64_exclusive_monitor_clears_on_synchronous_exit() {
    for exit_insn in [A64_SVC_0, A64_UDF_0] {
        let mut cpu = a64(&[A64_LDXR_X0_X1, exit_insn, A64_STXR_W2_X0_X1]);
        cpu.core_mut().set_x(1, DATA);
        assert_eq!(cpu.run(1), A64Exit::Yield);
        match exit_insn {
            A64_SVC_0 => assert!(matches!(cpu.run(1), A64Exit::Svc { .. })),
            _ => assert!(matches!(cpu.run(1), A64Exit::Undefined { .. })),
        }
        cpu.core_mut().set_pc(CODE + 8);
        assert_eq!(cpu.run(1), A64Exit::Yield);
        assert_eq!(cpu.core().get_x(2), 1, "exit {exit_insn:#010x} must clear");
    }
}

#[test]
fn a64_fp_cache_maintenance_and_wfi_run_at_el0() {
    let mut cpu = a64(&[
        A64_FMOV_D0_1,
        A64_FADD_D1_D0_D0,
        A64_DC_CVAU_X1,
        A64_IC_IVAU_X1,
        A64_DSB_ISH,
        A64_ISB,
        A64_WFI,
        A64_SVC_0,
    ]);
    cpu.core_mut().set_x(1, CODE);
    assert_eq!(cpu.run(100), A64Exit::Yield, "WFI yields the slice");
    assert!(matches!(cpu.run(100), A64Exit::Svc { .. }));
    assert_eq!(
        cpu.core().get_simd(1) as u64,
        2.0f64.to_bits(),
        "FP/SIMD is enabled at EL0"
    );
}

#[test]
fn a64_budget_bounds_a_run() {
    // b . (0x14000000) spins forever.
    let mut cpu = a64(&[0x1400_0000]);
    assert_eq!(cpu.run(1000), A64Exit::Yield);
    assert_eq!(cpu.pc(), CODE);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a64_user_native_slice_stops_at_budget_and_sees_later_changes_of_its_code() {
    let mut cpu = a64(&[
        0x9100_0400, // ADD X0,X0,#1
        0x9100_0421, // ADD X1,X1,#1
        0x17ff_fffe, // B CODE
    ]);
    assert_eq!(cpu.run_linux(1001, true), A64Exit::Yield);
    assert!(cpu.core().bounded_native_runs() > 0);
    // Native code leaves the last two instructions, which are less than a pass.
    assert_eq!((cpu.pc(), cpu.core().instruction_count()), (CODE, 999));
    assert_eq!(cpu.run_linux(2, true), A64Exit::Yield);
    assert_eq!(
        (cpu.pc(), cpu.core().get_x(0), cpu.core().get_x(1)),
        (CODE + 8, 334, 334)
    );
    assert_eq!(cpu.core().instruction_count(), 1001);

    // The address space reports this store.
    let epoch = cpu.space().code_epoch();
    cpu.space()
        .write_raw(CODE + 4, &A64_SVC_0.to_le_bytes())
        .unwrap();
    assert_ne!(cpu.space().code_epoch(), epoch);
    assert_eq!(
        cpu.run_linux(1001, true),
        A64Exit::Svc {
            imm: 0,
            pc: CODE + 4
        }
    );
    assert_eq!(
        (cpu.pc(), cpu.core().get_x(0), cpu.core().get_x(1)),
        (CODE + 8, 335, 334)
    );
    assert_eq!(cpu.core().instruction_count(), 1004);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a64_user_native_slice_reports_memory_fault_after_committed_prefix() {
    let mut cpu = a64(&[
        0x9100_0442, // ADD X2,X2,#1
        A64_LDR_X0_X1,
        0x17ff_fffe, // B CODE
    ]);
    cpu.core_mut().set_x(1, DATA);
    cpu.space().write_raw(DATA, &123u64.to_le_bytes()).unwrap();
    assert_eq!(cpu.run_linux(999, true), A64Exit::Yield);
    assert!(cpu.core().bounded_native_runs() > 0);
    assert_eq!(cpu.pc(), CODE);
    cpu.core_mut().set_x(1, UNMAPPED);
    assert!(matches!(cpu.run_linux(20, true), A64Exit::Fault(fault)
        if fault.pc == CODE + 4 && fault.addr == UNMAPPED && fault.access == MemoryAccessKind::Read));
    assert_eq!(cpu.pc(), CODE + 4);
    assert_eq!(cpu.core().get_x(0), 123);
    assert_eq!(cpu.core().get_x(2), 334);
    assert_eq!(cpu.core().instruction_count(), 1000);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a64_user_run_promotes_natively_and_advances_cycle_count() {
    use rax_model_arm::common::cpu::ArmCpu;

    const MRS_X3_PMCCNTR_EL0: u32 = 0xd53b_9d03;
    let code = [
        0x9100_0400, // ADD X0, X0, #1
        0xf100_0442, // SUBS X2, X2, #1
        0x54ff_ffc1, // B.NE -8 (CODE)
        MRS_X3_PMCCNTR_EL0,
        A64_SVC_0,
    ];
    let mut jit = a64(&code);
    let mut interp = a64(&code);
    interp.core_mut().set_jit_enabled(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.core_mut()
            .bind_el0_cycle_counter(|cycles| cycles * 3 + 7);
        cpu.core_mut().set_x(2, 200);
    }

    let (je, j_retired) = jit.run_retired(2000);
    let (ie, i_retired) = interp.run_retired(2000);
    assert_eq!(je, ie);
    assert!(matches!(je, A64Exit::Svc { imm: 0, pc } if pc == CODE + 16));
    assert_eq!(j_retired, i_retired);
    assert_eq!(jit.core().get_x(0), 200);
    assert_eq!(jit.core().get_x(3), interp.core().get_x(3));
    assert_eq!(jit.core().cycle_count(), interp.core().cycle_count());
    assert_eq!(
        jit.core().instruction_count(),
        interp.core().instruction_count()
    );
    assert!(jit.core().bounded_native_runs() > 0);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a64_user_tbi0_tagged_pointers_match_interpreter_under_jit() {
    let code = [
        0x9100_0400, // ADD X0, X0, #1
        0xf900_0020, // STR X0, [X1]     (X1 is TBI0-tagged)
        0xf940_0024, // LDR X4, [X1]
        0xa900_10a0, // STP X0, X4, [X5] (X5 is TBI0-tagged)
        0xa940_1ca6, // LDP X6, X7, [X5]
        0x8b06_0108, // ADD X8, X8, X6
        0x8b07_0108, // ADD X8, X8, X7
        0xf100_0442, // SUBS X2, X2, #1
        0x54ff_ff01, // B.NE -32 (CODE)
        A64_SVC_0,
    ];
    let mut jit = a64(&code);
    let mut interp = a64(&code);
    interp.core_mut().set_jit_enabled(false);
    let tagged_x1 = (0xABu64 << 56) | DATA;
    let tagged_x5 = (0xCDu64 << 56) | (DATA + 0x20);
    for cpu in [&mut jit, &mut interp] {
        cpu.core_mut().set_el0_top_byte_ignore(true, false);
        cpu.core_mut().set_x(1, tagged_x1);
        cpu.core_mut().set_x(5, tagged_x5);
        cpu.core_mut().set_x(2, 150);
    }

    let je = jit.run(5000);
    let ie = interp.run(5000);
    assert_eq!(je, ie);
    assert!(matches!(je, A64Exit::Svc { imm: 0, pc } if pc == CODE + 36));
    assert_eq!(jit.core().get_x(8), interp.core().get_x(8));
    assert_eq!(jit.core().get_x(8), 2 * (150 * 151 / 2));
    assert!(jit.core().bounded_native_runs() > 0);
}

#[test]
fn a64_clone_thread_copies_register_state() {
    let mut cpu = a64(&[A64_FMOV_D0_1, A64_SVC_0]);
    cpu.core_mut().set_x(19, 0xfeed);
    cpu.core_mut().set_tpidr_el0(0x7000);
    assert!(matches!(cpu.run(10), A64Exit::Svc { .. }));
    let child = cpu.clone_thread();
    assert_eq!(child.core().get_x(19), 0xfeed);
    assert_eq!(child.pc(), cpu.pc());
    assert_eq!(child.sp(), cpu.sp());
    assert_eq!(child.core().tpidr_el0(), 0x7000);
    assert_eq!(child.core().get_simd(0), cpu.core().get_simd(0));
    assert_eq!(child.core().current_el(), 0);
    assert!(child.space().same_space(cpu.space()));
}

#[test]
fn a64_with_config_selects_the_architecture_and_clones_keep_it() {
    use rax_isa_arm::aarch64::cpu::AArch64Config;
    use rax_model_arm::common::features::ArmFeatures;
    // retaa (0xd65f0bff) is FEAT_PAuth: UNDEFINED on the default v8.2 CPU,
    // a return through X30 on a CPU configured with PACA.
    const A64_RETAA: u32 = 0xd65f_0bff;
    let s = space(&words(&[A64_RETAA]));
    let mut plain = A64UserCpu::new(&s);
    plain.core_mut().set_pc(CODE);
    assert!(matches!(plain.run(10), A64Exit::Undefined { .. }));

    let config = AArch64Config {
        features: AArch64Config::v8_2().features | ArmFeatures::PACA,
        ..AArch64Config::v8_2()
    };
    let mut cpu = A64UserCpu::with_config(&s, config);
    cpu.core_mut().set_counter_frequency(24_000_000);
    cpu.core_mut().set_pc(CODE);
    cpu.core_mut().set_x(30, CODE + 4);
    assert!(cpu.core().config().features.contains(ArmFeatures::PACA));
    let child = cpu.clone_thread();
    assert!(child.core().config().features.contains(ArmFeatures::PACA));
    assert_eq!(child.core().counter_frequency(), 24_000_000);
    // The configured CPU executes the return.
    let _ = cpu.run(1);
    assert_eq!(cpu.pc(), CODE + 4);
}

#[test]
fn a64_el0_spsr_records_and_restores_pstate() {
    // cmp x0, x0 sets Z and C; SPSR[31:28] = NZCV, M[4:0] = EL0t (Arm ARM
    // D1.2 "Saved Program Status Registers").
    let mut cpu = a64(&[0xeb00_001f, A64_SVC_0]);
    assert!(matches!(cpu.run(100), A64Exit::Svc { .. }));
    assert_eq!(cpu.core().el0_spsr(), 0x6000_0000);
    // N and V, BTYPE = 0b10, SSBS: loaded as an ERET to EL0t would.
    let spsr = 0x9000_0000 | (0b10 << 10) | (1 << 12);
    assert!(cpu.core_mut().set_el0_spsr(spsr));
    assert_eq!(cpu.core().nzcv_bits(), 0b1001);
    assert_eq!(cpu.core().el0_spsr(), spsr);
    // EL1h and AArch32 images are not EL0t returns and change nothing.
    assert!(!cpu.core_mut().set_el0_spsr(0x3c5));
    assert!(!cpu.core_mut().set_el0_spsr(0x10));
    assert_eq!(cpu.core().el0_spsr(), spsr);
    assert_eq!(cpu.core().current_el(), 0);
}

// ---------------------------------------------------------------- AArch32

const A32_MOV_R7_1: u32 = 0xe3a0_7001;
const A32_SVC_0: u32 = 0xef00_0000;
const A32_BKPT_1234: u32 = 0xe121_2374;
const A32_UDF_0: u32 = 0xe7f0_00f0;
const A32_SWP_R2_R2_R1: u32 = 0xe101_2092;
const A32_SETEND_BE: u32 = 0xf101_0200;
const A32_LDR_R0_R1: u32 = 0xe591_0000;
const A32_STR_R0_R1: u32 = 0xe581_0000;
const A32_MCR_TPIDRURW_R0: u32 = 0xee0d_0f50;
const A32_MRC_R1_TPIDRURW: u32 = 0xee1d_1f50;
const A32_MRC_R2_TPIDRURO: u32 = 0xee1d_2f70;
const A32_MCR_TPIDRURO_R0: u32 = 0xee0d_0f70;
const A32_MCR_CP15DMB_R0: u32 = 0xee07_0fba;
const A32_VMRS_R0_FPSID: u32 = 0xeef0_0a10;
const A32_VMRS_R1_FPSCR: u32 = 0xeef1_1a10;
const A32_LDREX_R0_R1: u32 = 0xe191_0f9f;
const A32_STREX_R2_R0_R1: u32 = 0xe181_2f90;
const A32_ADR_R0_PLUS_1: u32 = 0xe28f_0001;
const A32_BX_R0: u32 = 0xe12f_ff10;
const A32_WFI: u32 = 0xe320_f003;
const A32_B_SELF: u32 = 0xeaff_fffe;

fn a32(code: &[u8]) -> A32UserCpu {
    let s = space(code);
    let mut cpu = A32UserCpu::new(&s);
    cpu.set_pc(CODE);
    cpu.set_sp(DATA + 0x800);
    cpu
}

fn halves(hs: &[u16]) -> Vec<u8> {
    hs.iter().flat_map(|h| h.to_le_bytes()).collect()
}

fn a32_undefined(exit: A32Exit) -> (u64, u32, bool) {
    match exit {
        A32Exit::Undefined {
            pc, insn, thumb, ..
        } => (pc, insn, thumb),
        other => panic!("expected an undefined instruction, got {other:?}"),
    }
}

#[test]
fn a32_starts_in_user_mode_with_fp_enabled() {
    let cpu = a32(&words(&[A32_SVC_0]));
    let core = cpu.core();
    assert_eq!(core.cpsr.to_u32(), 0x10, "User mode, A32, no masks");
    assert!(!core.is_privileged());
    assert_eq!(core.vfp.fpexc, 1 << 30);
    assert!(!core.cp15.sctlr.cp15ben());
    assert_eq!(core.regs[..13], [0; 13]);
}

#[test]
fn a32_svc_reports_with_pc_past_it() {
    let mut cpu = a32(&words(&[A32_MOV_R7_1, A32_SVC_0]));
    assert_eq!(
        cpu.run(10),
        A32Exit::Svc {
            imm: 0,
            pc: CODE + 4
        }
    );
    assert_eq!((cpu.pc(), cpu.core().regs[7]), (CODE + 8, 1));
}

#[test]
fn a32_bkpt_and_undefined_leave_pc_at_the_instruction() {
    let mut cpu = a32(&words(&[A32_BKPT_1234]));
    assert_eq!(
        cpu.run(10),
        A32Exit::Bkpt {
            imm: 0x1234,
            pc: CODE
        }
    );
    assert_eq!(cpu.pc(), CODE);
    // UDF, and SWP and SETEND, which ARMv8 AArch32 EL0 lacks.
    for insn in [A32_UDF_0, A32_SWP_R2_R2_R1, A32_SETEND_BE] {
        let mut cpu = a32(&words(&[insn]));
        cpu.core_mut().regs[1] = DATA as u32;
        assert_eq!(a32_undefined(cpu.run(10)), (CODE, insn, false));
        assert_eq!(cpu.pc(), CODE);
    }
    // T16 SETEND and BKPT.
    let mut cpu = a32(&halves(&[0xb658]));
    cpu.core_mut().cpsr.t = true;
    assert_eq!(a32_undefined(cpu.run(10)), (CODE, 0xb658, true));
    let mut cpu = a32(&halves(&[0xbe12]));
    cpu.core_mut().cpsr.t = true;
    assert_eq!(
        cpu.run(10),
        A32Exit::Bkpt {
            imm: 0x12,
            pc: CODE
        }
    );
}

#[test]
fn a32_memory_faults_are_precise_and_classified() {
    let fault = |addr, access, kind, pc| {
        A32Exit::Fault(AccessFault {
            addr,
            access,
            kind,
            pc,
        })
    };
    let mut cpu = a32(&words(&[A32_LDR_R0_R1]));
    cpu.core_mut().regs[1] = UNMAPPED as u32;
    let unmapped = AccessFaultKind::Unmapped;
    assert_eq!(
        cpu.run(10),
        fault(UNMAPPED, MemoryAccessKind::Read, unmapped, CODE)
    );
    assert_eq!(cpu.pc(), CODE);
    let mut cpu = a32(&words(&[A32_STR_R0_R1]));
    cpu.core_mut().regs[1] = RODATA as u32 + 2;
    let denied = AccessFaultKind::Permission;
    assert_eq!(
        cpu.run(10),
        fault(RODATA + 2, MemoryAccessKind::Write, denied, CODE)
    );
    // Fetching from a page without execute permission.
    let mut cpu = a32(&words(&[A32_SVC_0]));
    cpu.set_pc(DATA);
    assert_eq!(
        cpu.run(10),
        fault(DATA, MemoryAccessKind::Fetch, denied, DATA)
    );
    // The second halfword of a T32 instruction on the next, unmapped page.
    let mut code = vec![0; PAGE_SIZE as usize - 2];
    code.extend(halves(&[0xf8d1]));
    let mut cpu = a32(&code);
    cpu.core_mut().cpsr.t = true;
    let last = CODE + PAGE_SIZE - 2;
    cpu.set_pc(last);
    assert_eq!(
        cpu.run(10),
        fault(CODE + PAGE_SIZE, MemoryAccessKind::Fetch, unmapped, last)
    );
    // A32 execution at a PC that is not word-aligned, after a branch to
    // one: add r0, pc, #2 ; bx r0 (to CODE + 10). A return to the thread
    // aligns the PC instead (a32_pc_keeps_its_low_bits_until_the_thread_runs).
    let mut cpu = a32(&words(&[0xe28f_0002, A32_BX_R0, A32_SVC_0, A32_SVC_0]));
    let align = AccessFaultKind::Alignment;
    assert_eq!(
        cpu.run(10),
        fault(CODE + 10, MemoryAccessKind::Fetch, align, CODE + 10)
    );
}

#[test]
fn a32_pl0_reaches_the_thread_ids_and_fpscr_only() {
    let mut cpu = a32(&words(&[
        A32_MCR_TPIDRURW_R0,
        A32_MRC_R1_TPIDRURW,
        A32_MRC_R2_TPIDRURO,
        A32_VMRS_R1_FPSCR,
        A32_SVC_0,
    ]));
    cpu.core_mut().regs[0] = 0x1234_5678;
    cpu.core_mut().cp15.tpidruro = 0xbeef_0000;
    cpu.core_mut().vfp.fpscr = rax_model_arm::common::vfp::Fpscr::from_bits(0x0300_0000);
    assert!(matches!(cpu.run(10), A32Exit::Svc { .. }));
    assert_eq!(cpu.core().regs[1..3], [0x0300_0000, 0xbeef_0000]);
    assert_eq!(cpu.core().cp15.tpidrurw, 0x1234_5678);
    // TPIDRURO is read-only, the CP15 barriers are disabled, and FPSID is
    // PL1's.
    for insn in [A32_MCR_TPIDRURO_R0, A32_MCR_CP15DMB_R0, A32_VMRS_R0_FPSID] {
        let mut cpu = a32(&words(&[insn]));
        assert_eq!(a32_undefined(cpu.run(10)), (CODE, insn, false));
        assert_eq!(cpu.core().cp15.tpidruro, 0);
    }
}

#[test]
fn a32_exclusive_monitor_is_cleared_between_runs() {
    let code = words(&[A32_LDREX_R0_R1, A32_STREX_R2_R0_R1, A32_SVC_0]);
    let mut cpu = a32(&code);
    cpu.core_mut().regs[1] = DATA as u32;
    assert!(matches!(cpu.run(10), A32Exit::Svc { .. }));
    assert_eq!(cpu.core().regs[2], 0, "STREX succeeds within a run");
    let mut cpu = a32(&code);
    cpu.core_mut().regs[1] = DATA as u32;
    assert_eq!(cpu.run(1), A32Exit::Yield);
    assert!(matches!(cpu.run(10), A32Exit::Svc { .. }));
    assert_eq!(cpu.core().regs[2], 1, "STREX fails after the thread left");
}

#[test]
fn a32_unaligned_exclusives_are_alignment_faults() {
    // ldrex r0, [r1] and strex r2, r0, [r1] at DATA + 2.
    for (insn, access) in [
        (A32_LDREX_R0_R1, MemoryAccessKind::Read),
        (A32_STREX_R2_R0_R1, MemoryAccessKind::Write),
    ] {
        let mut cpu = a32(&words(&[insn]));
        cpu.core_mut().regs[1] = DATA as u32 + 2;
        assert_eq!(
            cpu.run(10),
            A32Exit::Fault(AccessFault {
                addr: DATA + 2,
                access,
                kind: AccessFaultKind::Alignment,
                pc: CODE,
            })
        );
        assert_eq!(cpu.pc(), CODE);
    }
}

#[test]
fn a32_reads_the_virtual_counter_as_an_arm64_kernel_lets_it() {
    // mrc p15, 0, r2, c14, c0, 0 (CNTFRQ); mrrc p15, 1, r0, r1, c14
    // (CNTVCT); svc #0. The frequency is the AArch64 model's, and the count
    // advances with host time between runs.
    let code = words(&[0xEE1E_2F10, 0xEC51_0F1E, 0xEF00_0000]);
    let count =
        |cpu: &A32UserCpu| u64::from(cpu.core().regs[1]) << 32 | u64::from(cpu.core().regs[0]);
    let mut cpu = a32(&code);
    assert!(matches!(cpu.run(10), A32Exit::Svc { .. }));
    assert_eq!(
        u64::from(cpu.core().regs[2]),
        a64(&[]).core().counter_frequency()
    );
    let first = count(&cpu);
    std::thread::sleep(std::time::Duration::from_millis(2));
    cpu.set_pc(CODE);
    assert!(matches!(cpu.run(10), A32Exit::Svc { .. }));
    assert!(count(&cpu) > first, "{first} then {}", count(&cpu));
    // CNTPCT (mrrc p15, 0, r0, r1, c14) is not EL0's.
    let mut cpu = a32(&words(&[0xEC51_0F0E]));
    assert!(matches!(cpu.run(10), A32Exit::Undefined { .. }));
}

#[test]
fn a32_unaligned_multi_word_accesses_are_alignment_faults() {
    // ldm r1, {r2, r3}; stm r1, {r2, r3}; strd r2, r3, [r1]; vstr d0,
    // [r1], at DATA + 2: MemA's alignment faults, the stores as writes.
    for (insn, access) in [
        (0xE891_000C, MemoryAccessKind::Read),
        (0xE881_000C, MemoryAccessKind::Write),
        (0xE1C1_20F0, MemoryAccessKind::Write),
        (0xED81_0B00, MemoryAccessKind::Write),
    ] {
        let mut cpu = a32(&words(&[insn]));
        cpu.core_mut().regs[1] = DATA as u32 + 2;
        assert_eq!(
            cpu.run(10),
            A32Exit::Fault(AccessFault {
                addr: DATA + 2,
                access,
                kind: AccessFaultKind::Alignment,
                pc: CODE,
            }),
            "{insn:#010x}"
        );
        assert_eq!(cpu.pc(), CODE);
    }
}

#[test]
fn a32_interworks_with_thumb_and_it_blocks() {
    // adr r0, . + 9 ; bx r0 ; then T32 at CODE + 8: movs r1, #5 ;
    // cmp r1, #5 ; ite eq ; moveq r2, #1 ; movne r2, #2 ; svc #0x12.
    let mut code = words(&[A32_ADR_R0_PLUS_1, A32_BX_R0]);
    code.extend(halves(&[0x2105, 0x2905, 0xbf0c, 0x2201, 0x2202, 0xdf12]));
    let mut cpu = a32(&code);
    assert_eq!(
        cpu.run(20),
        A32Exit::Svc {
            imm: 0x12,
            pc: CODE + 18
        }
    );
    assert!(cpu.thumb());
    assert_eq!((cpu.pc(), cpu.core().regs[2]), (CODE + 20, 1));
    assert!(!cpu.core().cpsr.in_it_block());
}

#[test]
fn a32_pc_keeps_its_low_bits_until_the_thread_runs() {
    // An odd Thumb PC (an entry or handler address, as the kernel's
    // regs->pc holds it and a tracer reads it) runs from the even address:
    // movs r1, #5 ; svc #0x12.
    let mut cpu = a32(&halves(&[0x2105, 0xdf12]));
    cpu.core_mut().cpsr.t = true;
    cpu.set_pc(CODE | 1);
    assert_eq!(cpu.pc(), CODE | 1);
    assert_eq!(
        cpu.run(10),
        A32Exit::Svc {
            imm: 0x12,
            pc: CODE + 2
        }
    );
    assert_eq!(cpu.core().regs[1], 5);
    // In A32 state the return takes bits 1:0 as zero.
    let mut cpu = a32(&words(&[A32_MOV_R7_1, A32_SVC_0]));
    cpu.set_pc(CODE | 2);
    assert_eq!(cpu.pc(), CODE | 2);
    assert_eq!(
        cpu.run(10),
        A32Exit::Svc {
            imm: 0,
            pc: CODE + 4
        }
    );
}

#[test]
fn a32_wfi_completes_and_the_budget_bounds_a_run() {
    let mut cpu = a32(&words(&[A32_WFI, A32_B_SELF]));
    assert_eq!(cpu.run(10), A32Exit::Yield);
    assert_eq!(cpu.pc(), CODE + 4);
    assert_eq!(cpu.run(1000), A32Exit::Yield);
    assert_eq!(cpu.pc(), CODE + 4);
}

#[test]
fn a32_clone_thread_copies_register_state() {
    let mut code = halves(&[0xdf00]);
    code.extend([0; 2]);
    let mut cpu = a32(&code);
    cpu.core_mut().cpsr.t = true;
    cpu.core_mut().regs[5] = 0xfeed;
    cpu.core_mut().cpsr.ge = 0b0101;
    cpu.core_mut().vfp.dregs[31] = 0x4000_0000_0000_0000;
    cpu.core_mut().cp15.tpidrurw = 0x7000;
    cpu.core_mut().cp15.tpidruro = 0x8000;
    assert!(matches!(cpu.run(10), A32Exit::Svc { .. }));
    let child = cpu.clone_thread();
    let (c, p) = (child.core(), cpu.core());
    assert_eq!(c.regs, p.regs);
    assert_eq!(c.cpsr.to_u32(), p.cpsr.to_u32());
    assert!(child.thumb());
    assert_eq!(c.vfp.dregs[31], 0x4000_0000_0000_0000);
    assert_eq!((c.cp15.tpidrurw, c.cp15.tpidruro), (0x7000, 0x8000));
    assert!(!c.is_privileged());
    assert!(child.space().same_space(cpu.space()));
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a32_user_jit_hot_loop_fast_tlb_cow_and_mprotect_coherence() {
    use rax_user_core::mm::Perms;

    // A32 hot loop at CODE:
    //   0: add  r0, r0, #1     (0xe280_0001)
    //   4: str  r0, [r1]       (0xe581_0000)
    //   8: ldr  r2, [r1]       (0xe591_2000)
    //  12: add  r3, r3, r2     (0xe083_3002)
    //  16: subs r4, r4, #1     (0xe254_4001)
    //  20: bne  0              (0x1aff_fff9)
    //  24: svc  #0             (0xef00_0000)
    let code = words(&[
        0xe280_0001,
        0xe581_0000,
        0xe591_2000,
        0xe083_3002,
        0xe254_4001,
        0x1aff_fff9,
        A32_SVC_0,
    ]);
    let mut jit = a32(&code);
    let mut interp = a32(&code);
    interp.set_jit(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.core_mut().regs[0] = 0;
        cpu.core_mut().regs[1] = DATA as u32;
        cpu.core_mut().regs[3] = 0;
        cpu.core_mut().regs[4] = 200;
    }

    let je = jit.run(5000);
    let ie = interp.run(5000);
    assert_eq!(je, ie);
    assert_eq!(
        je,
        A32Exit::Svc {
            imm: 0,
            pc: CODE + 24
        }
    );
    assert_eq!(jit.core().regs, interp.core().regs);
    assert_eq!(jit.core().cpsr.to_u32(), interp.core().cpsr.to_u32());
    assert_eq!(jit.core().regs[3], 200 * 201 / 2);
    assert!(jit.jit_native_executions() > 0);
    assert!(jit.jit_cache_entries() > 0);

    // Verify COW private-copy tracking across a fresh slice.
    jit.space().track_private_copies(DATA, 4096).unwrap();
    assert_eq!(jit.space().acquired_private_bytes(DATA, 4096), 0);
    jit.set_pc(CODE);
    jit.core_mut().regs[4] = 10;
    assert_eq!(
        jit.run(500),
        A32Exit::Svc {
            imm: 0,
            pc: CODE + 24
        }
    );
    assert_eq!(jit.space().acquired_private_bytes(DATA, 4096), 4096);
    assert_eq!(jit.core().regs[0], 210);

    // Verify mprotect read-only flushes write fast-TLB and reports exact fault PC.
    jit.space().protect(DATA, 4096, Perms::READ).unwrap();
    jit.set_pc(CODE);
    jit.core_mut().regs[4] = 5;
    assert_eq!(
        jit.run(500),
        A32Exit::Fault(AccessFault {
            addr: DATA,
            access: MemoryAccessKind::Write,
            kind: AccessFaultKind::Permission,
            pc: CODE + 4,
        })
    );
    assert_eq!(jit.pc(), CODE + 4);
    assert_eq!(jit.core().regs[0], 211);

    // Verify discard_native_code empties compiled cache cleanly.
    jit.discard_native_code();
    assert_eq!(jit.jit_cache_entries(), 0);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a32_user_jit_thumb2_interworking_and_it_block_coherence() {
    // A32 prologue at CODE (0..12) interworking to Thumb loop at CODE + 12:
    //   0: movw r6, #0x000d (0xe300_600d)
    //   4: movt r6, #0x0001 (0xe340_6001 -> r6 = (CODE + 12) | 1)
    //   8: bx   r6          (0xe12f_ff16 -> enters Thumb at CODE + 12)
    // Thumb loop at CODE + 12:
    //  12: adds r0, #1      (0x3001)
    //  14: str  r0, [r1]    (0x6008)
    //  16: ldr  r2, [r1]    (0x680a)
    //  18: adds r3, r3, r2  (0x189b)
    //  20: subs r4, #1      (0x3c01)
    //  22: bne  CODE + 12   (0xd1f9: PC+4 = 26, 26 - 14 = 12)
    //  24: cmp  r4, #0      (0x2c00)
    //  26: ite  eq          (0xbf0c)
    //  28: moveq r5, #11    (0x250b)
    //  30: movne r5, #22    (0x2516)
    //  32: svc  #0x12       (0xdf12)
    assert_eq!(CODE, 0x1_0000);
    let mut code = words(&[0xe300_600d, 0xe340_6001, 0xe12f_ff16]);
    code.extend(halves(&[
        0x3001, 0x6008, 0x680a, 0x189b, 0x3c01, 0xd1f9, 0x2c00, 0xbf0c, 0x250b, 0x2516, 0xdf12,
    ]));

    let mut jit = a32(&code);
    let mut interp = a32(&code);
    interp.set_jit(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.core_mut().regs[0] = 0;
        cpu.core_mut().regs[1] = DATA as u32;
        cpu.core_mut().regs[3] = 0;
        cpu.core_mut().regs[4] = 150;
    }

    let je = jit.run(5000);
    let ie = interp.run(5000);
    assert_eq!(je, ie);
    assert_eq!(
        je,
        A32Exit::Svc {
            imm: 0x12,
            pc: CODE + 32
        }
    );
    assert!(jit.thumb());
    assert_eq!(jit.core().regs, interp.core().regs);
    assert_eq!(jit.core().cpsr.to_u32(), interp.core().cpsr.to_u32());
    assert_eq!(jit.core().regs[3], 150 * 151 / 2);
    assert_eq!(jit.core().regs[5], 11);
    assert!(
        jit.jit_cache_entries() >= 2,
        "expected both A32 and Thumb regions compiled, got {}",
        jit.jit_cache_entries()
    );
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn a32_user_jit_mid_block_unaligned_strd_faults_precisely() {
    // 0: add  r0, r0, #7       (0xe280_0007)
    // 4: strd r2, r3, [r1]     (0xe1c1_20f0) -> unaligned when r1 = DATA + 2
    // 8: svc  #0               (0xef00_0000)
    let code = words(&[0xe280_0007, 0xe1c1_20f0, A32_SVC_0]);
    let mut jit = a32(&code);
    let mut interp = a32(&code);
    interp.set_jit(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.core_mut().regs[0] = 10;
        cpu.core_mut().regs[1] = DATA as u32 + 2;
        cpu.core_mut().regs[2] = 0x1122_3344;
        cpu.core_mut().regs[3] = 0x5566_7788;
    }

    let je = jit.run(50);
    let ie = interp.run(50);
    assert_eq!(je, ie);
    assert_eq!(
        je,
        A32Exit::Fault(AccessFault {
            addr: DATA + 2,
            access: MemoryAccessKind::Write,
            kind: AccessFaultKind::Alignment,
            pc: CODE + 4,
        })
    );
    assert_eq!(jit.core().regs, interp.core().regs);
    assert_eq!(jit.core().regs[0], 17);
}

// ------------------------------------------------------------------- RV64

fn rv(code: &[u8]) -> RvUserCpu {
    let s = space(code);
    let mut cpu = RvUserCpu::new(&s, RiscVConfig::rv64gc());
    cpu.core_mut().set_pc(CODE);
    cpu.core_mut().set_x(2, DATA + 0x800);
    cpu
}

const RV_LI_A7_93: [u8; 4] = [0x93, 0x08, 0xd0, 0x05];
const RV_ECALL: [u8; 4] = [0x73, 0x00, 0x00, 0x00];
const RV_EBREAK: [u8; 4] = [0x73, 0x00, 0x10, 0x00];
const RV_C_EBREAK: [u8; 2] = [0x02, 0x90];
const RV_UNIMP: [u8; 4] = [0x73, 0x10, 0x00, 0xc0];
const RV_LD_A0_A1: [u8; 4] = [0x03, 0xb5, 0x05, 0x00];
const RV_SD_A0_A1: [u8; 4] = [0x23, 0xb0, 0xa5, 0x00];
const RV_MRET: [u8; 4] = [0x73, 0x00, 0x20, 0x30];
const RV_RDTIME_A0: [u8; 4] = [0x73, 0x25, 0x10, 0xc0];
const RV_RDCYCLE_A0: [u8; 4] = [0x73, 0x25, 0x00, 0xc0];
const RV_CSRR_A0_MSTATUS: [u8; 4] = [0x73, 0x25, 0x00, 0x30];
const RV_LR_D: [u8; 4] = [0x2f, 0xb5, 0x05, 0x10];
const RV_SC_D: [u8; 4] = [0x2f, 0xb6, 0xa5, 0x18];
const RV_FADD_D: [u8; 4] = [0x53, 0xf5, 0xc5, 0x02];
const RV_J_SELF: [u8; 4] = [0x6f, 0x00, 0x00, 0x00];

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

#[test]
fn rv_ecall_reports_pc_of_the_ecall() {
    let mut cpu = rv(&cat(&[&RV_LI_A7_93, &RV_ECALL]));
    assert_eq!(cpu.run(100), RvExit::Ecall { pc: CODE + 4 });
    assert_eq!(cpu.pc(), CODE + 4);
    assert_eq!(cpu.core().x(17), 93);
}

#[test]
fn rv_ebreak_forms_leave_pc_at_the_instruction() {
    let mut cpu = rv(&RV_EBREAK);
    assert_eq!(cpu.run(10), RvExit::Ebreak { pc: CODE });
    let mut cpu = rv(&RV_C_EBREAK);
    assert_eq!(cpu.run(10), RvExit::Ebreak { pc: CODE });
}

#[test]
fn rv_illegal_instructions_restore_user_mode() {
    use rax_isa_riscv::cpu::Priv;
    for code in [&RV_UNIMP, &RV_MRET, &RV_RDCYCLE_A0, &RV_CSRR_A0_MSTATUS] {
        let mut cpu = rv(code);
        match cpu.run(10) {
            RvExit::Illegal { pc, .. } => assert_eq!(pc, CODE, "{code:02x?}"),
            other => panic!("{code:02x?}: expected illegal instruction, got {other:?}"),
        }
        assert_eq!(cpu.pc(), CODE);
        assert_eq!(cpu.core().privilege(), Priv::User, "{code:02x?}");
    }
}

#[test]
fn rv_time_is_readable_and_advances() {
    let mut cpu = rv(&cat(&[&RV_RDTIME_A0, &RV_ECALL]));
    assert!(matches!(cpu.run(10), RvExit::Ecall { .. }));
    let first = cpu.core().x(10);
    std::thread::sleep(std::time::Duration::from_millis(2));
    cpu.core_mut().set_pc(CODE);
    assert!(matches!(cpu.run(10), RvExit::Ecall { .. }));
    // 2 ms at 10 MHz is 20000 ticks.
    assert!(cpu.core().x(10) - first >= 20_000);
}

#[test]
fn rv_memory_faults_are_precise_and_classified() {
    let cases = [
        (
            RV_LD_A0_A1,
            UNMAPPED + 8,
            MemoryAccessKind::Read,
            AccessFaultKind::Unmapped,
        ),
        (
            RV_SD_A0_A1,
            RODATA + 8,
            MemoryAccessKind::Write,
            AccessFaultKind::Permission,
        ),
    ];
    for (insn, addr, access, kind) in cases {
        let mut cpu = rv(&insn);
        cpu.core_mut().set_x(11, addr);
        assert_eq!(
            cpu.run(10),
            RvExit::Fault(AccessFault {
                addr,
                access,
                kind,
                pc: CODE
            })
        );
        assert_eq!(cpu.pc(), CODE);
    }
    // A load straddling into an unmapped page reports the first bad byte.
    let mut cpu = rv(&RV_LD_A0_A1);
    cpu.core_mut().set_x(11, DATA + PAGE_SIZE - 4);
    match cpu.run(10) {
        RvExit::Fault(f) => assert_eq!(f.addr, DATA + PAGE_SIZE),
        other => panic!("expected fault, got {other:?}"),
    }
    // Instruction fetch requires execute permission.
    let mut cpu = rv(&RV_ECALL);
    cpu.core_mut().set_pc(DATA);
    assert_eq!(
        cpu.run(10),
        RvExit::Fault(AccessFault {
            addr: DATA,
            access: MemoryAccessKind::Fetch,
            kind: AccessFaultKind::Permission,
            pc: DATA
        })
    );
}

#[test]
fn rv_reservation_is_cleared_between_runs() {
    let prog = cat(&[&RV_LR_D, &RV_SC_D, &RV_ECALL]);
    let mut cpu = rv(&prog);
    cpu.core_mut().set_x(11, DATA);
    assert!(matches!(cpu.run(10), RvExit::Ecall { .. }));
    assert_eq!(cpu.core().x(12), 0, "SC succeeds with the reservation held");
    let mut cpu = rv(&prog);
    cpu.core_mut().set_x(11, DATA);
    assert_eq!(cpu.run(1), RvExit::Yield);
    assert!(matches!(cpu.run(10), RvExit::Ecall { .. }));
    assert_eq!(cpu.core().x(12), 1, "SC fails after a trap return");
}

#[test]
fn rv_fp_budget_and_clone() {
    let mut cpu = rv(&cat(&[&RV_FADD_D, &RV_J_SELF]));
    cpu.core_mut().set_f(11, 1.5f64.to_bits());
    cpu.core_mut().set_f(12, 2.25f64.to_bits());
    assert_eq!(cpu.run(1000), RvExit::Yield);
    assert_eq!(cpu.pc(), CODE + 4);
    assert_eq!(cpu.core().f(10), 3.75f64.to_bits());
    let child = cpu.clone_thread();
    assert_eq!(child.core().f(10), 3.75f64.to_bits());
    assert_eq!(child.pc(), CODE + 4);
    assert_eq!(child.core().x(2), DATA + 0x800);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn rv_jit_and_interpreter_agree_on_exits() {
    let prog = cat(&[&RV_LI_A7_93, &RV_LD_A0_A1, &RV_ECALL]);
    let mut interp = rv(&prog);
    interp.set_jit(false);
    let mut jit = rv(&prog);
    jit.set_jit(true);
    for cpu in [&mut interp, &mut jit] {
        cpu.core_mut().set_x(11, UNMAPPED);
    }
    assert_eq!(interp.run(100), jit.run(100));
    assert_eq!(interp.core().x(17), jit.core().x(17));
}

/// A forked process drops the native code it inherited (see
/// `GuestCpu::discard_native_code`) and runs on, compiling again.
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn rv_discarding_native_code_empties_the_jit_cache() {
    let prog = cat(&[&RV_LI_A7_93, &RV_ECALL]);
    let mut cpu = rv(&prog);
    cpu.set_jit(true);
    let first = cpu.run(100);
    assert!(cpu.core().jit_stats().cache_entries > 0);
    cpu.discard_native_code();
    assert_eq!(cpu.core().jit_stats().cache_entries, 0);
    cpu.core_mut().set_pc(CODE);
    assert_eq!(cpu.run(100), first);
    assert!(cpu.core().jit_stats().cache_entries > 0, "compiled again");

    // Changes by other threads keep the code whose instructions are the same.
    let compiled = cpu.core().jit_stats().cache_misses;
    cpu.refresh_native_code();
    cpu.core_mut().set_pc(CODE);
    assert_eq!(cpu.run(100), first);
    assert_eq!(cpu.core().jit_stats().cache_misses, compiled);
}

#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
#[test]
fn rv_user_cfg_jit_fast_tlb_loop_and_mprotect_cow_coherence() {
    use rax_user_core::mm::Perms;

    // Hot loop at CODE:
    //   0: addi a0, a0, 1      (0x0015_0513)
    //   4: sd   a0, 0(a1)      (0x00a5_b023)
    //   8: ld   a2, 0(a1)      (0x0005_b603)
    //  12: add  a3, a3, a2     (0x00c6_86b3)
    //  16: addi a4, a4, -1     (0xfff7_0713)
    //  20: bne  a4, zero, -20  (0xfe07_16e3)
    //  24: ecall               (0x0000_0073)
    let code = words(&[
        0x0015_0513,
        0x00a5_b023,
        0x0005_b603,
        0x00c6_86b3,
        0xfff7_0713,
        0xfe07_16e3,
        0x0000_0073,
    ]);
    let mut jit = rv(&code); // default JIT enabled
    let mut interp = rv(&code);
    interp.set_jit(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.core_mut().set_x(10, 0);
        cpu.core_mut().set_x(11, DATA);
        cpu.core_mut().set_x(13, 0);
        cpu.core_mut().set_x(14, 200);
    }

    let je = jit.run(5000);
    let ie = interp.run(5000);
    assert_eq!(je, ie);
    assert_eq!(je, RvExit::Ecall { pc: CODE + 24 });
    assert_eq!(jit.core().x(13), interp.core().x(13));
    assert_eq!(jit.core().x(13), 200 * 201 / 2);
    assert!(jit.core().jit_stats().native_executions > 0);
    assert!(jit.core().jit_stats().cache_entries > 0);

    // Track private copies across a fresh slice to verify COW write + read
    // fast-TLB coherence.
    jit.space().track_private_copies(DATA, 4096).unwrap();
    assert_eq!(jit.space().acquired_private_bytes(DATA, 4096), 0);
    jit.core_mut().set_pc(CODE);
    jit.core_mut().set_x(14, 10);
    assert_eq!(jit.run(500), RvExit::Ecall { pc: CODE + 24 });
    assert_eq!(jit.space().acquired_private_bytes(DATA, 4096), 4096);
    assert_eq!(jit.core().x(10), 210);

    // mprotect DATA read-only: next slice must flush write fast-TLB and report
    // a precise write permission fault at `sd a0, 0(a1)` (CODE + 4).
    jit.space().protect(DATA, 4096, Perms::READ).unwrap();
    jit.core_mut().set_pc(CODE);
    jit.core_mut().set_x(14, 5);
    assert!(matches!(
        jit.run(500),
        RvExit::Fault(fault)
            if fault.pc == CODE + 4
                && fault.addr == DATA
                && fault.access == MemoryAccessKind::Write
    ));
}

// ------------------------------------------------------------------- x86-64

fn x86(code: &[u8]) -> X86UserCpu {
    let s = space(code);
    let mut cpu = X86UserCpu::new(&s);
    cpu.vcpu_mut().user_regs_mut().rip = CODE;
    cpu.vcpu_mut().user_regs_mut().rsp = DATA + 0x800;
    cpu
}

#[test]
fn x86_adapter_reports_syscalls_events_and_faults() {
    use rax_isa_x86_64::X86SyscallInsn;
    // mov eax, 60 ; syscall
    let mut cpu = x86(&[0xB8, 0x3C, 0, 0, 0, 0x0F, 0x05]);
    match cpu.run() {
        X86Exit::Syscall { insn, insn_rip } => {
            assert_eq!((insn, insn_rip), (X86SyscallInsn::Syscall, CODE + 5))
        }
        other => panic!("expected syscall, got {other:?}"),
    }
    // int3
    let mut cpu = x86(&[0xCC]);
    match cpu.run() {
        X86Exit::Event(e) => assert_eq!((e.vector, e.return_rip), (3, CODE + 1)),
        other => panic!("expected #BP, got {other:?}"),
    }
    // mov rax, [rbx] with RBX unmapped.
    let mut cpu = x86(&[0x48, 0x8B, 0x03]);
    cpu.vcpu_mut().user_regs_mut().rbx = UNMAPPED + 16;
    match cpu.run() {
        X86Exit::Fault(f) => assert_eq!(
            f,
            AccessFault {
                addr: UNMAPPED + 16,
                access: MemoryAccessKind::Read,
                kind: AccessFaultKind::Unmapped,
                pc: CODE
            }
        ),
        other => panic!("expected fault, got {other:?}"),
    }
}

#[test]
fn x86_adapter_observes_host_code_writes() {
    // mov eax, 1 ; syscall -- then the host patches the immediate.
    let mut cpu = x86(&[0xB8, 0x01, 0, 0, 0, 0x0F, 0x05]);
    assert!(matches!(cpu.run(), X86Exit::Syscall { .. }));
    assert_eq!(cpu.vcpu().user_regs().rax, 1);
    cpu.space().write_raw(CODE + 1, &[0x02]).unwrap();
    cpu.vcpu_mut().user_regs_mut().rip = CODE;
    assert!(matches!(cpu.run(), X86Exit::Syscall { .. }));
    assert_eq!(cpu.vcpu().user_regs().rax, 2);
}

#[test]
fn x86_clone_thread_copies_register_state() {
    let mut cpu = x86(&[0x0F, 0x05]);
    cpu.vcpu_mut().user_regs_mut().r12 = 0xabc;
    cpu.vcpu_mut().user_regs_mut().xmm[3] = [1, 2];
    cpu.vcpu_mut().set_fs_base(0x7000_0000);
    cpu.vcpu_mut().set_mxcsr(0x9FC0).unwrap();
    let child = cpu.clone_thread();
    assert_eq!(child.vcpu().user_regs().r12, 0xabc);
    assert_eq!(child.vcpu().user_regs().xmm[3], [1, 2]);
    assert_eq!(child.vcpu().fs_base(), 0x7000_0000);
    assert_eq!(child.vcpu().mxcsr(), 0x9FC0);
    assert_eq!(child.pc(), CODE);
    assert!(child.space().same_space(cpu.space()));
}

#[test]
fn x86_user_run_budget_clamps_retirement_and_matches_interpreter() {
    // Hot memory-accessing loop:
    //   loop:
    //     mov rdx, [rdi]       ; 48 8b 17
    //     add rax, rdx         ; 48 01 d0
    //     mov [rdi], rax       ; 48 89 07
    //     sub rcx, 1           ; 48 83 e9 01
    //     jnz loop             ; 75 f2
    //     syscall              ; 0f 05
    let code = [
        0x48, 0x8B, 0x17, // mov rdx, [rdi]
        0x48, 0x01, 0xD0, // add rax, rdx
        0x48, 0x89, 0x07, // mov [rdi], rax
        0x48, 0x83, 0xE9, 0x01, // sub rcx, 1
        0x75, 0xF1, // jnz -15
        0x0F, 0x05, // syscall
    ];
    let mut jit = x86(&code);
    let mut interp = x86(&code);
    interp.vcpu_mut().set_jit_enabled(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.space().write(DATA, &1u64.to_le_bytes()).unwrap();
        let regs = cpu.vcpu_mut().user_regs_mut();
        regs.rax = 1;
        regs.rcx = 200;
        regs.rdi = DATA;
    }

    // Run in bounded slices of 137 instructions until SYSCALL.
    loop {
        let (j_exit, j_ret) = jit.run_budget_retired(137);
        assert!(j_ret <= 137, "JIT overshot budget: {j_ret}");
        let (i_exit, i_ret) = interp.run_budget_retired(j_ret.max(1));
        assert_eq!(i_ret, j_ret);
        assert_eq!(jit.vcpu().user_regs().rax, interp.vcpu().user_regs().rax);
        assert_eq!(jit.vcpu().user_regs().rcx, interp.vcpu().user_regs().rcx);
        assert_eq!(jit.pc(), interp.pc());
        match (j_exit, i_exit) {
            (X86Exit::Yield, X86Exit::Yield) => continue,
            (X86Exit::Syscall { insn_rip: jp, .. }, X86Exit::Syscall { insn_rip: ip, .. }) => {
                assert_eq!(jp, ip);
                break;
            }
            (je, ie) => panic!("exit mismatch: jit={je:?} interp={ie:?}"),
        }
    }
    let mut j_mem = [0u8; 8];
    let mut i_mem = [0u8; 8];
    jit.space().read(DATA, &mut j_mem).unwrap();
    interp.space().read(DATA, &mut i_mem).unwrap();
    assert_eq!(j_mem, i_mem);
}

#[test]
fn x86_user_fast_tlb_observes_mprotect_and_cow_across_slices() {
    // Hot store loop followed by syscall:
    //   loop:
    //     mov [rdi], rax       ; 48 89 07
    //     add rax, 1           ; 48 83 c0 01
    //     sub rcx, 1           ; 48 83 e9 01
    //     jnz loop             ; 75 f3
    //     syscall              ; 0f 05
    let code = [
        0x48, 0x89, 0x07, // mov [rdi], rax
        0x48, 0x83, 0xC0, 0x01, // add rax, 1
        0x48, 0x83, 0xE9, 0x01, // sub rcx, 1
        0x75, 0xF3, // jnz -13
        0x0F, 0x05, // syscall
    ];
    let mut cpu = x86(&code);
    cpu.vcpu_mut().user_regs_mut().rax = 1;
    cpu.vcpu_mut().user_regs_mut().rcx = 200;
    cpu.vcpu_mut().user_regs_mut().rdi = DATA;
    assert!(matches!(cpu.run(), X86Exit::Syscall { .. }));
    let mut word = [0u8; 8];
    cpu.space().read(DATA, &mut word).unwrap();
    assert_eq!(u64::from_le_bytes(word), 200);

    // mprotect DATA to read-only: next slice MUST flush fast-TLB and fault on write.
    cpu.space().protect(DATA, PAGE_SIZE, Perms::READ).unwrap();
    cpu.vcpu_mut().user_regs_mut().rip = CODE;
    cpu.vcpu_mut().user_regs_mut().rcx = 10;
    match cpu.run() {
        X86Exit::Fault(f) => {
            assert_eq!(f.addr, DATA);
            assert_eq!(f.access, MemoryAccessKind::Write);
            assert_eq!(f.kind, AccessFaultKind::Permission);
            assert_eq!(f.pc, CODE);
        }
        other => panic!("expected permission fault after mprotect, got {other:?}"),
    }

    // Restore write permission, enable private-copy tracking, and verify
    // fast-TLB never bypasses PTE_TRACK_PRIVATE or mutates a snapshot parent.
    cpu.space()
        .protect(DATA, PAGE_SIZE, Perms::READ | Perms::WRITE)
        .unwrap();
    cpu.space().track_private_copies(DATA, PAGE_SIZE).unwrap();
    assert_eq!(cpu.space().acquired_private_bytes(DATA, PAGE_SIZE), 0);
    cpu.vcpu_mut().user_regs_mut().rip = CODE;
    cpu.vcpu_mut().user_regs_mut().rax = 0x5000;
    cpu.vcpu_mut().user_regs_mut().rcx = 128;
    assert!(matches!(cpu.run(), X86Exit::Syscall { .. }));
    assert_eq!(
        cpu.space().acquired_private_bytes(DATA, PAGE_SIZE),
        PAGE_SIZE
    );
    let mut word = [0u8; 8];
    cpu.space().read(DATA, &mut word).unwrap();
    assert_eq!(u64::from_le_bytes(word), 0x507f);
}

#[test]
fn x86_user_run_budget_respects_rflags_tf_single_step() {
    // nop ; nop ; syscall
    let code = [0x90, 0x90, 0x0F, 0x05];
    let mut cpu = x86(&code);
    let mut reference = x86(&code);
    for target in [&mut cpu, &mut reference] {
        let flags = target.vcpu().user_rflags();
        target.vcpu_mut().set_user_rflags(flags | (1 << 8)); // TF
    }
    let expected = reference.step();
    let (exit, retired) = cpu.run_budget_retired(100);
    assert!(
        retired <= 1,
        "TF single step must stop after 1 insn, retired={retired}"
    );
    match (exit, expected) {
        (X86Exit::Event(actual), X86Exit::Event(expected)) => {
            assert_eq!(actual, expected);
            assert_eq!(actual.vector, 1);
            assert_eq!(actual.return_rip, CODE + 1);
        }
        (actual, expected) => {
            panic!("expected #DB parity: actual={actual:?} expected={expected:?}")
        }
    }
}

#[test]
fn x86_user_compat_i386_run_budget_matches_interpreter() {
    // 32-bit loop:
    //   loop:
    //     add eax, [edi]       ; 03 07
    //     mov [edi], eax       ; 89 07
    //     dec ecx              ; 49
    //     jnz loop             ; 75 f9
    //     int 0x80             ; cd 80
    let code = [0x03, 0x07, 0x89, 0x07, 0x49, 0x75, 0xF9, 0xCD, 0x80];
    let mut jit = x86(&code);
    let mut interp = x86(&code);
    interp.vcpu_mut().set_jit_enabled(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.set_compat(true);
        cpu.space().write(DATA, &3u32.to_le_bytes()).unwrap();
        let regs = cpu.vcpu_mut().user_regs_mut();
        regs.rax = 1;
        regs.rcx = 150;
        regs.rdi = DATA;
    }
    loop {
        let (je, jr) = jit.run_budget_retired(97);
        assert!(jr <= 97);
        let interp_budget = match &je {
            X86Exit::Yield => jr.max(1),
            _ => 97,
        };
        let (ie, ir) = interp.run_budget_retired(interp_budget);
        assert_eq!(ir, jr);
        assert_eq!(jit.vcpu().user_regs().rax, interp.vcpu().user_regs().rax);
        assert_eq!(jit.vcpu().user_regs().rcx, interp.vcpu().user_regs().rcx);
        match (je, ie) {
            (X86Exit::Yield, X86Exit::Yield) => continue,
            (X86Exit::Event(j), X86Exit::Event(i)) => {
                assert_eq!(j, i);
                assert_eq!(j.vector, 0x80);
                break;
            }
            (je, ie) => panic!("compat exit mismatch: jit={je:?} interp={ie:?}"),
        }
    }
}

#[test]
fn x86_user_cmpxchg_and_xadd_hot_loop_match_interpreter() {
    // Reproduces the lock-free CAS loop from asm_atomic_ops:
    //   loop:
    //     mov rax, [rdi]             ; 48 8b 07
    //     lea rdx, [rax + 1]         ; 48 8d 50 01
    //     lock cmpxchg [rdi], rdx    ; f0 48 0f b1 17
    //     jne fail                   ; 75 0b
    //     sub rcx, 1                 ; 48 83 e9 01
    //     jnz loop                   ; 75 ec
    //     syscall                    ; 0f 05
    //   fail:
    //     int3                       ; cc
    let code = [
        0x48, 0x8B, 0x07, // mov rax, [rdi]
        0x48, 0x8D, 0x50, 0x01, // lea rdx, [rax + 1]
        0xF0, 0x48, 0x0F, 0xB1, 0x17, // lock cmpxchg [rdi], rdx
        0x75, 0x08, // jne +8 (to int3)
        0x48, 0x83, 0xE9, 0x01, // sub rcx, 1
        0x75, 0xEC, // jnz -20 (to loop)
        0x0F, 0x05, // syscall
        0xCC, // int3
    ];
    let mut jit = x86(&code);
    let mut interp = x86(&code);
    interp.vcpu_mut().set_jit_enabled(false);
    for cpu in [&mut jit, &mut interp] {
        cpu.space().write(DATA, &0u64.to_le_bytes()).unwrap();
        let regs = cpu.vcpu_mut().user_regs_mut();
        regs.rdi = DATA;
        regs.rcx = 200;
    }
    let mut run_to_stop = |cpu: &mut X86UserCpu| loop {
        match cpu.run() {
            X86Exit::Yield => continue,
            exit => break exit,
        }
    };
    let ie = run_to_stop(&mut interp);
    assert!(matches!(ie, X86Exit::Syscall { .. }), "interp exit: {ie:?}");
    let je = run_to_stop(&mut jit);
    assert!(matches!(je, X86Exit::Syscall { .. }), "jit exit: {je:?}");
    let mut j_val = [0u8; 8];
    let mut i_val = [0u8; 8];
    jit.space().read(DATA, &mut j_val).unwrap();
    interp.space().read(DATA, &mut i_val).unwrap();
    assert_eq!(u64::from_le_bytes(j_val), 200);
    assert_eq!(u64::from_le_bytes(i_val), 200);
}

#[test]
fn x86_user_pop_rbp_fast_tlb_preserves_live_gprs() {
    // Regression test: `try_lower_jit_pop` for `pop rbp` must NOT emit an
    // unconditional `emit_reload_all` after `emit_jit_mem_op`, because on an
    // inline fast-TLB hit live hardware GPRs were never spilled to GuestRegs
    // and reloading from GuestRegs would clobber RAX/RBX/etc. with stale data.
    #[rustfmt::skip]
    let code: &[u8] = &[
        // loop (offset 0):
        0x48, 0xc7, 0xc3, 0x78, 0x56, 0x34, 0x12, // mov rbx, 0x12345678
        0xe8, 0x0d, 0x00, 0x00, 0x00,             // call callee (offset 25)
        0x49, 0x01, 0xc4,                         // add r12, rax
        0x49, 0x01, 0xdd,                         // add r13, rbx
        0x48, 0xff, 0xc9,                         // dec rcx
        0x75, 0xe9,                               // jnz loop
        0x0f, 0x05,                               // syscall
        // callee (offset 25):
        0x55,                                     // push rbp
        0x48, 0x89, 0xe5,                         // mov rbp, rsp
        0x48, 0x83, 0xec, 0x10,                   // sub rsp, 16
        0x48, 0x89, 0x4d, 0xf8,                   // mov [rbp - 8], rcx
        0xb8, 0x34, 0x12, 0xaa, 0x55,             // mov eax, 0x55aa1234
        0xbb, 0x66, 0x77, 0x88, 0x99,             // mov ebx, 0x99887766
        0x48, 0x83, 0xc4, 0x10,                   // add rsp, 16
        0x5d,                                     // pop rbp
        0xc3,                                     // ret
    ];
    let mut jit = x86(code);
    let mut interp = x86(code);
    interp.vcpu_mut().set_jit_enabled(false);
    let rsp_init = DATA + 0x1000 - 0x80;
    let rbp_init = 0xDEAD_BEEF_CAFE_BABEu64;
    for cpu in [&mut jit, &mut interp] {
        let regs = cpu.vcpu_mut().user_regs_mut();
        regs.rsp = rsp_init;
        regs.rbp = rbp_init;
        regs.rcx = 200;
        regs.r12 = 0;
        regs.r13 = 0;
    }
    let mut run_to_stop = |cpu: &mut X86UserCpu| loop {
        match cpu.run_budget(256) {
            X86Exit::Yield => continue,
            exit => break exit,
        }
    };
    let ie = run_to_stop(&mut interp);
    let je = run_to_stop(&mut jit);
    assert!(matches!(ie, X86Exit::Syscall { .. }), "interp exit: {ie:?}");
    assert!(matches!(je, X86Exit::Syscall { .. }), "jit exit: {je:?}");
    let jr = jit.vcpu().user_regs().clone();
    let ir = interp.vcpu().user_regs().clone();
    assert_eq!(jr.r12, ir.r12);
    assert_eq!(jr.r13, ir.r13);
    assert_eq!(jr.rbp, rbp_init);
    assert_eq!(jr.rsp, rsp_init);
    assert_eq!(jr.r12, 200 * 0x55aa_1234);
    assert_eq!(jr.r13, 200 * 0x9988_7766);
}

#[test]
fn a64_pauth_thread_clone_inherits_keys_controls_and_precise_faults() {
    use rax_isa_arm::aarch64::AArch64Config;
    use rax_model_arm::common::features::ArmFeatures;
    use rax_state::arm::aarch64::pauth::{
        PauthAlgorithm, PauthConfig, PauthKey, PauthKeys, PauthProfile,
    };
    let memory = space(&words(&[0xdac1_0020, 0xdac1_1020, A64_SVC_0]));
    let mut parent = A64UserCpu::with_config(
        &memory,
        AArch64Config {
            features: ArmFeatures::armv8_3_base(),
            ..AArch64Config::default()
        },
    );
    parent.core_mut().configure_pauth(PauthConfig {
        algorithm: PauthAlgorithm::Qarma3,
        profile: PauthProfile::FpacCombine,
    });
    let key = PauthKey {
        lo: u64::MAX,
        hi: 0x0123_4567_89ab_cdef,
    };
    parent.core_mut().set_pauth_keys(PauthKeys {
        ia: key,
        ..PauthKeys::default()
    });
    let mut controls = parent.core().pauth_controls();
    controls.sctlr[1] = 1 << 31;
    controls.tcr[1] = 16 | (16 << 16);
    controls.hcr_el2 = (1 << 40) | (1 << 41);
    controls.scr_el3 = 1 | (1 << 16) | (1 << 17);
    parent.core_mut().set_pauth_controls(controls).unwrap();
    parent.core_mut().set_pc(CODE);
    parent.core_mut().set_x(0, 0x1230);
    parent.core_mut().set_x(1, 0x4567);
    assert_eq!(parent.run(1), A64Exit::Yield);
    let signed = parent.core().get_x(0);
    let mut child = parent.clone_thread();
    assert_eq!(child.core().pauth_keys(), parent.core().pauth_keys());
    assert_eq!(
        child.core().pauth_controls(),
        parent.core().pauth_controls()
    );
    assert_eq!(child.core().config().pauth, parent.core().config().pauth);
    assert_eq!(child.run(1), A64Exit::Yield);
    assert_eq!(child.core().get_x(0), 0x1230);
    child.core_mut().set_pc(CODE + 4);
    child.core_mut().set_x(0, signed ^ (1 << 48));
    assert_eq!(
        child.run(1),
        A64Exit::Exception {
            pc: CODE + 4,
            ec: 0x1c,
            iss: 0
        }
    );
    assert_eq!(child.core().get_x(0), signed ^ (1 << 48));
    assert_eq!(child.pc(), CODE + 4);
}

mod aarch64_pairs;
mod aarch64_reservations;
mod aarch64_threads;
mod jit_differential;
#[cfg(all(
    feature = "smir-jit",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod riscv64_random;
mod riscv64_threads;
mod shootdown;
mod x86_64_mappings;

#[test]
fn a64_el0_id_registers_require_operating_system_emulation() {
    for word in [A64_MRS_X0_MIDR, 0xd538_00a0, 0xd538_0300, 0xd538_0400] {
        let mut cpu = a64(&[word]);
        cpu.core_mut().set_x(0, 123);
        assert!(matches!(cpu.run(1), A64Exit::Undefined { pc: CODE, .. }));
        assert_eq!(
            (
                cpu.pc(),
                cpu.core().get_x(0),
                cpu.core().instruction_count()
            ),
            (CODE, 123, 0)
        );
    }
}
