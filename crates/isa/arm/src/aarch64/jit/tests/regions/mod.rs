//! Native regions under a stage-1 translation regime, compared with the
//! interpreter: stack alignment, access permissions, code changed through a
//! second mapping, and instructions that depend on CPU features.

use std::sync::Arc;

use crate::aarch64::cpu::{AArch64Config, AArch64Cpu, Aarch64ClusterCoherency};
use crate::aarch64::jit::entry::NextEntry;
use crate::aarch64::jit::stats::Aarch64JitStats;
use crate::aarch64::system::TlbInvalidation;
use rax_model_arm::common::ArmFeatures;
use rax_model_arm::common::cpu::ArmCpu;
use rax_model_arm::common::memory::{ArmMemory, FlatMemory};

mod address_spaces;
mod alignment;
mod alternate_floats;
mod byte_order;
mod cached_translations;
mod calls;
mod causes;
mod census;
mod compat;
mod condition_flags;
mod conditions;
mod crowded_registers;
mod device_pages;
mod digests;
mod elements;
mod encodings;
mod entries;
mod exceptions;
mod exclusives;
#[cfg(target_arch = "aarch64")]
mod expected_distances;
mod float_controls;
mod formation;
mod functions;
mod general_accesses;
mod helped;
mod host_addresses;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
mod host_instructions;
mod level_programs;
mod levels;
mod linked_floats;
mod links;
mod listing;
#[cfg(target_arch = "x86_64")]
mod open_granules;
mod page_crossings;
mod page_ends;
mod page_loops;
mod pauth;
mod predictions;
mod programs;
mod recursion;
mod release_consistency;
mod scalars;
mod scattered_accesses;
mod shared_code;
mod shared_tags;
mod stack;
mod streaming;
mod sve;
mod system_functions;
mod system_programs;
mod tags;
mod vectors;
mod verification;
mod wide_vectors;

// Virtual pages. Each maps to `PHYSICAL` plus its own address, except ALIAS.
const CODE: u64 = 0x0000;
/// A writable second mapping of `TARGET`.
const ALIAS: u64 = 0x1000;
const TARGET: u64 = 0x2000;
const USER_DATA: u64 = 0x3000;
const KERNEL_DATA: u64 = 0x4000;
const USER_READ_ONLY: u64 = 0x5000;
const STACK: u64 = 0x6000;
const OTHER_DATA: u64 = 0x7000;
const VECTORS: u64 = 0x8000;
const UNMAPPED: u64 = 0xa000;
const MAPPED_END: u64 = 0x9000;

const PHYSICAL: u64 = 0x5_0000;
const LEVEL3_TABLE: u64 = 0x4_0000;
const RAM_BYTES: usize = 0x8_0000;

// Stage-1 page descriptors: valid, with the access flag, Normal memory.
const PAGE: u64 = 0b11 | (1 << 10) | (3 << 8);
/// The page belongs to the current ASID.
const NOT_GLOBAL: u64 = 1 << 11;
const GUARDED: u64 = 1 << 50;
const KERNEL_READ_WRITE: u64 = 0b00 << 6;
const READ_WRITE: u64 = 0b01 << 6;
const READ_ONLY: u64 = 0b11 << 6;

const SCTLR_M: u64 = 1;
const SCTLR_SA: u64 = 1 << 3;
const SCTLR_SA0: u64 = 1 << 4;
const SCTLR_ENIA: u64 = 1 << 31;

// Exception classes in ESR_EL1[31:26].
const EC_UNKNOWN: u64 = 0x00;
const EC_BRANCH_TARGET: u64 = 0x0d;
/// A trapped access to SME, or an instruction that streaming mode forbids.
const EC_SME: u64 = 0x1d;
const EC_DATA_ABORT_LOWER: u64 = 0x24;
const EC_DATA_ABORT_SAME: u64 = 0x25;
const EC_SP_ALIGNMENT: u64 = 0x26;

const NOP: u32 = 0xd503_201f;
/// `UDF #0`, at which native code always ends.
const UDF: u32 = 0;
const RET: u32 = 0xd65f_03c0;
const BLR_X6: u32 = 0xd63f_00c0;
const ADD_X0_1: u32 = 0x9100_0400;
const ADD_X0_16: u32 = 0x9100_4000;
const LOAD_SP_8: u32 = 0xf940_07e9; // ldr x9, [sp, #8]
const STORE_SP_16: u32 = 0xf900_0be9; // str x9, [sp, #16]

#[derive(Clone, Copy)]
struct Setup {
    el: u8,
    features: ArmFeatures,
    sctlr: u64,
    guarded: bool,
}

impl Setup {
    /// A CPU without optional features whose stack accesses are checked.
    fn at(el: u8) -> Self {
        Self {
            el,
            features: AArch64Config::default().features,
            sctlr: SCTLR_M | SCTLR_SA | SCTLR_SA0,
            guarded: false,
        }
    }

    fn cpu(self, program: &[u32], jit: bool) -> AArch64Cpu {
        let mut memory = FlatMemory::new(0, RAM_BYTES);
        for (address, next) in [(0x1_0000, 0x2_0000), (0x2_0000, 0x3_0000)] {
            memory.write_u64(address, next | 0b11).unwrap();
        }
        memory.write_u64(0x3_0000, LEVEL3_TABLE | 0b11).unwrap();
        let guarded = if self.guarded { GUARDED } else { 0 };
        for (page, target, attributes) in [
            (CODE, CODE, READ_ONLY | guarded),
            (ALIAS, TARGET, READ_WRITE),
            (TARGET, TARGET, READ_ONLY | guarded),
            (USER_DATA, USER_DATA, READ_WRITE),
            (KERNEL_DATA, KERNEL_DATA, KERNEL_READ_WRITE),
            (USER_READ_ONLY, USER_READ_ONLY, READ_ONLY),
            (STACK, STACK, READ_WRITE),
            (OTHER_DATA, OTHER_DATA, READ_WRITE),
            (VECTORS, VECTORS, READ_ONLY),
        ] {
            map_page(&mut memory, page, (PHYSICAL + target) | PAGE | attributes);
        }
        for address in PHYSICAL + USER_DATA..PHYSICAL + VECTORS {
            let byte = (address.wrapping_mul(0x9e37_79b9) >> 11) as u8;
            memory.write_u8(address, byte).unwrap();
        }
        for (index, &word) in program.iter().chain([&UDF]).enumerate() {
            let address = PHYSICAL + CODE + 4 * index as u64;
            memory.write_u32(address, word).unwrap();
        }
        for (index, word) in [ADD_X0_1, RET].into_iter().enumerate() {
            let address = PHYSICAL + TARGET + 4 * index as u64;
            memory.write_u32(address, word).unwrap();
        }

        let config = AArch64Config {
            features: self.features,
            ..AArch64Config::default()
        };
        let mut cpu = AArch64Cpu::new(config, Box::new(memory));
        cpu.sysregs.el1.sctlr = self.sctlr;
        cpu.sysregs.el1.ttbr0 = 0x1_0000;
        cpu.sysregs.el1.tcr = 16 | (16 << 16) | (2 << 30) | (5 << 32);
        cpu.sysregs.el1.mair = 0xff;
        cpu.sysregs.el1.vbar = VECTORS;
        cpu.update_mmu_config();
        cpu.set_jit_enabled(jit);
        cpu.set_jit_mem(jit);
        cpu.current_el = self.el;
        cpu.sp_sel = self.el != 0;
        cpu.jit.stats = Some(Box::new(Aarch64JitStats::new(false)));
        for index in 0..31 {
            cpu.set_x(index, 0x0123_4567_89ab_cdef_u64.rotate_left(index.into()));
        }
        for index in 0..32 {
            cpu.set_simd(index, (0xa5 + u128::from(index)) << 64 | 0x5a);
        }
        cpu.set_x(0, 0);
        cpu.set_current_sp(STACK + 0x800);
        cpu.set_pc(CODE);
        cpu
    }
}

fn map_page(memory: &mut dyn ArmMemory, page: u64, descriptor: u64) {
    memory
        .write_u64(LEVEL3_TABLE + (page >> 12) * 8, descriptor)
        .unwrap();
}

/// Compiles the code at the PC if it has no region yet, without waiting until
/// it is hot.
fn compile_here(cpu: &mut AArch64Cpu) {
    cpu.jit_drain_smc();
    let key = (cpu.get_pc(), cpu.jit_mode_tag());
    if !cpu.jit.multi_cache.contains_key(&key)
        && let Some(region) = cpu.jit_compile_multi_block()
    {
        cpu.jit.multi_cache.insert(key, region);
    }
}

/// Runs until the PC is `stop` or an exception vector.
#[track_caller]
fn run_until(cpu: &mut AArch64Cpu, stop: u64, context: &str) {
    for _ in 0..10_000 {
        let pc = cpu.get_pc();
        if pc == stop || (VECTORS..VECTORS + 0x800).contains(&pc) {
            return;
        }
        if cpu.execution.disabled {
            cpu.step_system().unwrap();
        } else {
            compile_here(cpu);
            cpu.jit.next_entry = NextEntry::At(pc);
            cpu.step_system_accelerated(256).0.unwrap();
        }
    }
    panic!("{context}: no end, PC = {:#x}", cpu.get_pc());
}

fn native_instructions(cpu: &AArch64Cpu) -> u64 {
    cpu.jit.stats.as_ref().unwrap().native_instructions
}

fn exception_class(cpu: &AArch64Cpu) -> u64 {
    (cpu.sysregs.el1.esr >> 26) & 0x3f
}

fn took_exception(cpu: &AArch64Cpu) -> bool {
    (VECTORS..VECTORS + 0x800).contains(&cpu.get_pc())
}

#[track_caller]
fn assert_same_state(native: &AArch64Cpu, direct: &AArch64Cpu, context: &str) {
    let state = |cpu: &AArch64Cpu| {
        (
            (cpu.get_pc(), cpu.current_sp(), cpu.current_el),
            (cpu.pstate_bits(), cpu.instruction_count()),
            (cpu.fpcr, cpu.fpsr),
            (cpu.sysregs.el1.elr, cpu.sysregs.el1.spsr),
            (cpu.sysregs.el1.esr, cpu.sysregs.el1.far),
            cpu.x,
            (cpu.v, cpu.sve_p, cpu.sve_ffr),
            (cpu.z_upper, cpu.svcr, cpu.za),
        )
    };
    assert_eq!(state(native), state(direct), "{context}");
    let memory = |cpu: &AArch64Cpu| {
        let mut bytes = vec![0; MAPPED_END as usize];
        cpu.memory.read(PHYSICAL, &mut bytes).unwrap();
        bytes
    };
    assert!(memory(native) == memory(direct), "{context}: memory");
}

/// Runs `program` with compiled code and in the interpreter. Both must end in
/// the same state, which is returned as the CPU with compiled code.
#[track_caller]
fn compare(
    context: &str,
    setup: Setup,
    program: &[u32],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let stop = CODE + 4 * program.len() as u64;
    let [native, direct] = [true, false].map(|jit| {
        let mut cpu = setup.cpu(program, jit);
        configure(&mut cpu);
        run_until(&mut cpu, stop, context);
        cpu
    });
    assert_same_state(&native, &direct, context);
    native
}

/// Runs the region at the start of `program` once, and as many instructions in
/// the interpreter. Returns the CPU with compiled code.
///
/// Unlike [`compare`], it shows the state that native code leaves in the middle
/// of the program.
#[track_caller]
fn compare_region(
    context: &str,
    setup: Setup,
    program: &[u32],
    configure: impl Fn(&mut AArch64Cpu),
) -> AArch64Cpu {
    let [mut native, mut direct] = [true, false].map(|jit| {
        let mut cpu = setup.cpu(program, jit);
        configure(&mut cpu);
        cpu
    });
    compile_here(&mut native);
    native.jit.next_entry = NextEntry::At(CODE);
    native.step_system_accelerated(256).0.unwrap();
    while direct.instruction_count() < native.instruction_count() {
        direct.step_system().unwrap();
    }
    assert_same_state(&native, &direct, context);
    native
}

#[test]
fn stack_accesses_fault_for_exactly_the_misaligned_stack_pointers() {
    for (word, name) in [
        (LOAD_SP_8, "ldr x9, [sp, #8]"),
        (STORE_SP_16, "str x9, [sp, #16]"),
        (0xa940_2be9, "ldp x9, x10, [sp]"),
        (0xa9bf_2be9, "stp x9, x10, [sp, #-16]!"),
        (0x3dc0_03e1, "ldr q1, [sp]"),
        (0x3d80_0be1, "str q1, [sp, #32]"),
    ] {
        for el in [0, 1] {
            for checked in [true, false] {
                for misalignment in [0, 1, 8, 15] {
                    let context = format!("{name}, EL{el}, checked {checked}, SP + {misalignment}");
                    let mut setup = Setup::at(el);
                    if !checked {
                        // The other level's bit must not matter.
                        setup.sctlr &= !if el == 0 { SCTLR_SA0 } else { SCTLR_SA };
                    }
                    let program = [ADD_X0_1, word, ADD_X0_1];
                    let cpu = compare(&context, setup, &program, |cpu| {
                        cpu.set_current_sp(STACK + 0x800 + misalignment);
                    });
                    if checked && misalignment != 0 {
                        assert!(took_exception(&cpu), "{context}: exception");
                        assert_eq!(exception_class(&cpu), EC_SP_ALIGNMENT, "{context}");
                        assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}: ELR");
                    } else {
                        assert!(!took_exception(&cpu), "{context}: no exception");
                        assert_eq!(native_instructions(&cpu), 3, "{context}: native");
                    }
                }
            }
        }
    }
}

#[test]
fn accesses_through_a_copy_of_a_misaligned_sp_are_not_checked() {
    // mov x29, sp; ldr x9, [x29, #8]: only the base register SP is checked.
    let program = [0x9100_03fd, 0xf940_07a9, ADD_X0_1];
    for el in [0, 1] {
        let context = format!("EL{el}");
        let cpu = compare(&context, Setup::at(el), &program, |cpu| {
            cpu.set_current_sp(STACK + 0x808);
        });
        assert!(!took_exception(&cpu), "{context}");
        assert_eq!(native_instructions(&cpu), 3, "{context}: native");
    }
}

#[test]
fn a_misaligned_sp_does_not_end_a_region_without_stack_accesses() {
    // subs w5, w1, #1; fmulx v31.4s, v20.4s, v31.4s; adds w7, w7, #1: nothing
    // reads the first flags unless native code leaves before the last addition.
    let program = [0x7100_0425, 0x4e3f_de9f, 0x3100_04e7];
    for el in [0, 1] {
        for misalignment in [0, 8] {
            let context = format!("EL{el}, SP + {misalignment}");
            let cpu = compare_region(&context, Setup::at(el), &program, |cpu| {
                cpu.set_current_sp(STACK + 0x800 + misalignment);
                // The CPU multiplies when subnormal numbers are flushed.
                cpu.fpcr = 1 << 24;
            });
            assert_eq!(native_instructions(&cpu), 3, "{context}: native");
        }
    }
}

#[test]
fn accesses_of_fpsr_see_the_exceptions_of_native_code() {
    const INEXACT: u64 = 1 << 4;
    const MRS_X3_FPSR: u32 = 0xd53b_4423;
    const MSR_FPSR_XZR: u32 = 0xd51b_443f;
    for (word, name) in [
        (0x1e63_2841, "fadd d1, d2, d3"),
        (0x4e63_d441, "fadd v1.2d, v2.2d, v3.2d"),
        (0x6e63_dc41, "fmul v1.2d, v2.2d, v3.2d"),
        (0x0ea1_b881, "fcvtzs v1.2s, v4.2s"),
        (0x7ee1_a841, "fcvtpu d1, d2"),
        (0x1e78_0041, "fcvtzs w1, d2"),
        (0x1e62_4041, "fcvt s1, d2"),
    ] {
        let configure = |cpu: &mut AArch64Cpu| {
            cpu.set_simd(2, 1.1f64.to_bits().into());
            cpu.set_simd(3, 1.0e-30f64.to_bits().into());
            cpu.set_simd(4, 1.5f32.to_bits().into());
        };
        let run = |program: &[u32]| compare_region(name, Setup::at(1), program, configure);
        let mut cpu = run(&[word, MRS_X3_FPSR, ADD_X0_1]);
        assert_eq!(cpu.get_x(3), INEXACT, "{name}");
        assert_eq!(cpu.get_fpsr().unwrap(), INEXACT as u32, "{name}");
        assert_eq!(native_instructions(&cpu), 3, "{name}: native");
        // The exceptions from before the write are gone.
        cpu = run(&[word, MSR_FPSR_XZR, MRS_X3_FPSR, ADD_X0_1]);
        assert_eq!(cpu.get_x(3), 0, "{name}");
        assert_eq!(cpu.get_fpsr().unwrap(), 0, "{name}");
        assert_eq!(native_instructions(&cpu), 4, "{name}: native");
        // cmp x2, x2; word; mrs x3, fpsr; cset x4, eq: the comparison may still be
        // in host flags when FPSR is read.
        cpu = run(&[0xeb02_005f, word, MRS_X3_FPSR, 0x9a9f_17e4]);
        assert_eq!(cpu.get_x(3), INEXACT, "{name}");
        assert_eq!(cpu.get_x(4), 1, "{name}");
    }
}

#[test]
fn native_code_keeps_the_aarch32_condition_flags_in_fpsr() {
    // FPSR[31:28] hold the flags of FPSCR for AArch32 software. The FPSR of an
    // AArch64 host without AArch32 has no such bits.
    const FLAGS: u32 = 0xa000_0000;
    // (words, FPSR before, X2, X3, FPSR after, name); `fcvtzs w1, d2` is inexact.
    let cases = [
        (
            &[0x1e78_0041, 0xd53b_4423, ADD_X0_1][..],
            FLAGS,
            0,
            FLAGS | 0x10,
            FLAGS | 0x10,
            "fcvtzs w1, d2; mrs x3, fpsr",
        ),
        (
            &[0xd51b_4422, 0x1e78_0041, 0xd53b_4423, ADD_X0_1],
            FLAGS,
            0xffff_ffff_5800_0001,
            0x5800_0011,
            0x5800_0011,
            "msr fpsr, x2; fcvtzs w1, d2; mrs x3, fpsr",
        ),
        (
            &[0xd53b_4423, 0xd51b_443f, 0x1e78_0041, ADD_X0_1],
            FLAGS,
            0,
            FLAGS,
            0x10,
            "mrs x3, fpsr; msr fpsr, xzr; fcvtzs w1, d2",
        ),
        (
            // The first access of a page calls the runtime, which saves FPSR.
            &[0xd51b_4422, 0xf940_00c5, 0xd53b_4423, ADD_X0_1],
            0,
            u64::from(FLAGS),
            FLAGS,
            FLAGS,
            "msr fpsr, x2; ldr x5, [x6]; mrs x3, fpsr",
        ),
    ];
    for (program, before, x2, x3, after, name) in cases {
        let cpu = compare_region(name, Setup::at(1), program, |cpu| {
            cpu.set_simd(2, 1.1f64.to_bits().into());
            cpu.set_x(2, x2);
            cpu.set_x(6, USER_DATA);
            cpu.fpsr = before;
        });
        assert_eq!(cpu.get_x(3), u64::from(x3), "{name}");
        assert_eq!(cpu.fpsr, after, "{name}");
        assert_eq!(
            native_instructions(&cpu),
            program.len() as u64,
            "{name}: native"
        );
    }
}

#[test]
fn a_change_of_the_streaming_mode_clears_the_vector_registers() {
    let mut setup = Setup::at(1);
    setup.features = ArmFeatures::armv9_2_base();
    for (word, name) in [
        (0xd503_477f, "smstart"),
        (0xd503_437f, "smstart sm"),
        (0xd51b_4242, "msr svcr, x2"),
    ] {
        // fmov d2, x5; word; fmov x1, d2; mrs x3, svcr
        let program = [0x9e67_00a2, word, 0x9e66_0041, 0xd53b_4243, ADD_X0_1];
        let cpu = compare(name, setup, &program, |cpu| {
            encodings::permit_vectors(cpu);
            cpu.set_x(2, 1);
        });
        assert_eq!(cpu.get_x(1), 0, "{name}: V2");
        assert_eq!(cpu.get_x(3) & 1, 1, "{name}: SVCR.SM");
        assert!(native_instructions(&cpu) >= 3, "{name}: native");
    }
}

#[test]
fn later_instructions_use_the_value_of_a_status_register() {
    for (read, value, name) in [
        (0xd53b_4201, 0x6000_0000, "mrs x1, nzcv"),
        (0xd53b_4401, 0x0100_0000, "mrs x1, fpcr"),
        (0xd53b_4421, 0x0800_0001, "mrs x1, fpsr"),
    ] {
        // cmp x2, x2; read; subs x3, x1, #0; ubfx x4, x1, #24, #8; tbnz w1, #0, 1f; 1:
        let program = [
            0xeb02_005f,
            read,
            0xf100_0023,
            0xd358_7c24,
            0x3700_0021,
            ADD_X0_1,
        ];
        let cpu = compare_region(name, Setup::at(1), &program, |cpu| {
            cpu.fpcr = 0x0100_0000;
            cpu.fpsr = 0x0800_0001;
        });
        assert_eq!(cpu.get_x(1), value, "{name}");
        assert_eq!(cpu.get_x(3), value, "{name}");
        assert_eq!(cpu.get_x(4), value >> 24, "{name}");
        assert_eq!(native_instructions(&cpu), 6, "{name}: native");
    }
    // msr nzcv, x1; and x2, x1, #0xf0000000; subs x3, x2, #0: the mask is that of
    // the write.
    let program = [0xd51b_4201, 0x9264_0c22, 0xf100_0043];
    let cpu = compare_region("msr nzcv, x1", Setup::at(1), &program, |cpu| {
        cpu.set_x(1, 0x0123_4567_a9ab_cdef);
    });
    assert_eq!([cpu.get_x(2), cpu.get_x(3)], [0xa000_0000; 2]);
    assert_eq!(native_instructions(&cpu), 3, "msr nzcv, x1: native");
}

#[test]
fn an_unused_read_of_a_status_register_leaves_the_vector_registers_alone() {
    // read; mov x1, #0; ldr x5, [x6]: the first access of a page calls the
    // runtime, which may use the vector registers of the host.
    for (read, name) in [(0xd53b_4401, "mrs x1, fpcr"), (0xd53b_4421, "mrs x1, fpsr")] {
        let program = [read, 0xd280_0001, 0xf940_00c5];
        let cpu = compare_region(name, Setup::at(1), &program, |cpu| {
            cpu.set_x(6, USER_DATA);
            for index in 0..32 {
                cpu.set_simd(index, 0x0123_4567_89ab_cdef << 64 | u128::from(index));
            }
        });
        assert_eq!(native_instructions(&cpu), 3, "{name}: native");
    }
}

#[test]
fn a_branch_on_a_status_register_uses_the_value_that_was_read() {
    // The branch is the only use of X3, which both paths replace, so that native
    // code may test the status register itself:
    //   branch 1f; movz x3, #1; b 2f; 1: movz x3, #2; 2: add x0, x0, #1
    let paths = [0xd280_0023, 0x1400_0002, 0xd280_0043, ADD_X0_1];
    // (words, bit to test, taken, name)
    let cases = [
        // cmp x2, x2; mrs x3, nzcv
        (
            vec![0xeb02_005f, 0xd53b_4203],
            30,
            true,
            "NZCV in host flags",
        ),
        // msr nzcv, xzr; mrs x3, nzcv; cmp x2, x2
        (
            vec![0xd51b_421f, 0xd53b_4203, 0xeb02_005f],
            30,
            false,
            "NZCV before a comparison",
        ),
        // fdiv d1, d2, d3; mrs x3, fpsr
        (
            vec![0x1e63_1841, 0xd53b_4423],
            4,
            true,
            "FPSR after a division",
        ),
        // mrs x3, fpsr; fdiv d1, d2, d3
        (
            vec![0xd53b_4423, 0x1e63_1841],
            4,
            false,
            "FPSR before a division",
        ),
        // mrs x3, fpcr; msr fpcr, x4
        (
            vec![0xd53b_4403, 0xd51b_4404],
            24,
            false,
            "FPCR before a write",
        ),
    ];
    for (start, bit, taken, name) in cases {
        for (branch, branch_name) in [
            (0xb500_0063, "cbnz x3"),
            (0x3500_0063, "cbnz w3"),
            (0x3700_0063 | bit << 19, "tbnz w3"),
        ] {
            let context = format!("{name}, {branch_name}");
            let mut program = start.clone();
            program.push(branch);
            program.extend(paths);
            let cpu = compare_region(&context, Setup::at(1), &program, |cpu| {
                cpu.set_simd(2, 1.0f64.to_bits().into());
                cpu.set_simd(3, 3.0f64.to_bits().into());
                // Another FPCR ends a region on x86-64.
                let changes_fpcr = cfg!(target_arch = "aarch64");
                cpu.set_x(4, u64::from(changes_fpcr) << 24);
            });
            assert_eq!(cpu.get_x(3), 1 + u64::from(taken), "{context}");
        }
    }
}

#[test]
fn every_change_of_sp_is_checked_at_the_next_stack_access() {
    // `(word, name, preserving)`: a preserving change needs no check.
    let changes = [
        (0x9100_007f, "mov sp, x3", false),
        (0x9100_03bf, "mov sp, x29", false),
        (0xd100_23ff, "sub sp, sp, #8", false),
        (0x9100_23ff, "add sp, sp, #8", false),
        (0xcb24_63ff, "sub sp, sp, x4", false),
        (0xf840_87e9, "ldr x9, [sp], #8", false),
        (0xf81f_8fe9, "str x9, [sp, #-8]!", false),
        (0xd100_43ff, "sub sp, sp, #16", true),
        (0x9100_43ff, "add sp, sp, #16", true),
        (0xa8c1_7bfd, "ldp x29, x30, [sp], #16", true),
        (0xa9bf_2be9, "stp x9, x10, [sp, #-16]!", true),
        (0x927c_ec7f, "and sp, x3, #0xfffffffffffffff0", true),
    ];
    for (change, name, preserving) in changes {
        for el in [0, 1] {
            for amount in [0, 8, 16] {
                let context = format!("{name}, EL{el}, amount {amount}");
                let program = [ADD_X0_1, change, LOAD_SP_8, STORE_SP_16, ADD_X0_1];
                let cpu = compare(&context, Setup::at(el), &program, |cpu| {
                    cpu.set_x(3, STACK + 0x400 + amount);
                    cpu.set_x(4, amount);
                    cpu.set_x(29, STACK + 0x400 + amount);
                });
                let faults = took_exception(&cpu);
                if faults {
                    assert_eq!(exception_class(&cpu), EC_SP_ALIGNMENT, "{context}");
                    assert_eq!(cpu.sysregs.el1.elr, CODE + 8, "{context}: ELR");
                }
                let misaligned = !preserving
                    && match change {
                        0x9100_007f | 0x9100_03bf | 0xcb24_63ff => amount == 8,
                        _ => true,
                    };
                assert_eq!(faults, misaligned, "{context}: exception");
                let native = if faults { 2 } else { 5 };
                assert_eq!(native_instructions(&cpu), native, "{context}: native");
                if !faults {
                    assert_eq!(cpu.jit.multi_cache.len(), 1, "{context}: regions");
                }
            }
        }
    }
}

#[test]
fn a_loop_with_a_stack_frame_stays_in_one_region() {
    let program = [
        0xa9bf_2be9, // stp x9, x10, [sp, #-16]!
        LOAD_SP_8,
        0x9100_43ff, // add sp, sp, #16
        0xd100_0694, // sub x20, x20, #1
        0xb5ff_ff94, // cbnz x20, .-16
    ];
    for el in [0, 1] {
        let context = format!("EL{el}");
        let cpu = compare(&context, Setup::at(el), &program, |cpu| cpu.set_x(20, 9));
        assert_eq!(native_instructions(&cpu), 45, "{context}: native");
        assert_eq!(cpu.jit.multi_cache.len(), 1, "{context}: regions");
    }
}

/// An operating system returns from an exception for every timer tick, page
/// fault and system call. Code has to become hot, and stay compiled, across
/// them.
#[test]
fn compiled_code_survives_exception_returns() {
    // The return goes to the next instruction, at the exception level that is
    // in SPSR_EL1. The loop starts again from there.
    let program = [
        ADD_X0_1,
        0xd518_4021, // msr elr_el1, x1
        0xd518_4002, // msr spsr_el1, x2
        0xd69f_03e0, // eret
        0xf100_0463, // subs x3, x3, #1
        0x54ff_ff61, // b.ne .-20
    ];
    const ROUNDS: u64 = 400;
    let [native, direct] = [true, false].map(|jit| {
        let mut cpu = Setup::at(1).cpu(&program, jit);
        cpu.set_x(1, CODE + 0x10);
        cpu.set_x(2, 0x3c5);
        cpu.set_x(3, ROUNDS);
        while cpu.get_pc() != CODE + 4 * program.len() as u64 {
            assert!(!took_exception(&cpu), "PC = {:#x}", cpu.get_pc());
            if jit {
                cpu.step_system_accelerated(256).0.unwrap();
            } else {
                cpu.step_system().unwrap();
            }
        }
        cpu
    });
    assert_same_state(&native, &direct, "after the loop");
    let stats = native.jit.stats.as_ref().unwrap();
    assert_eq!(stats.compiled_regions, 2, "the loop's two native parts");
    // Three instructions per round, once every part of the loop is an entry.
    let native = stats.native_instructions;
    assert!(native > 3 * (ROUNDS - 100), "{native} native instructions");
}

#[test]
fn unprivileged_accesses_use_el0_permissions() {
    for (word, name, store) in [
        (0x3840_0825, "ldtrb w5, [x1]", false),
        (0x3880_0825, "ldtrsb x5, [x1]", false),
        (0x7840_0825, "ldtrh w5, [x1]", false),
        (0xb840_0825, "ldtr w5, [x1]", false),
        (0xb880_0825, "ldtrsw x5, [x1]", false),
        (0xf840_0825, "ldtr x5, [x1]", false),
        (0x3800_0825, "sttrb w5, [x1]", true),
        (0x7800_0825, "sttrh w5, [x1]", true),
        (0xb800_0825, "sttr w5, [x1]", true),
        (0xf800_0825, "sttr x5, [x1]", true),
    ] {
        for el in [0, 1] {
            for (page, permitted) in [
                (USER_DATA, true),
                (USER_READ_ONLY, !store),
                (KERNEL_DATA, false),
            ] {
                let context = format!("{name}, EL{el}, page {page:#x}");
                let program = [ADD_X0_1, word, ADD_X0_1];
                let cpu = compare(&context, Setup::at(el), &program, |cpu| {
                    cpu.set_x(1, page + 0x40);
                });
                assert_eq!(took_exception(&cpu), !permitted, "{context}: exception");
                if !permitted {
                    let class = if el == 0 {
                        EC_DATA_ABORT_LOWER
                    } else {
                        EC_DATA_ABORT_SAME
                    };
                    assert_eq!(exception_class(&cpu), class, "{context}");
                    assert_eq!(cpu.sysregs.el1.elr, CODE + 4, "{context}: ELR");
                    assert_eq!(cpu.sysregs.el1.far, page + 0x40, "{context}: FAR");
                }
            }
        }
        // The one-instruction tier has the same choice to make.
        let mut cpu = Setup::at(1).cpu(&[word], true);
        assert!(cpu.lift_native_instruction(CODE, word).is_none(), "{name}");
        cpu.current_el = 0;
        assert!(cpu.lift_native_instruction(CODE, word).is_some(), "{name}");
    }
}

#[test]
fn unprivileged_pairs_are_undefined_without_their_feature() {
    for (word, name) in [
        (0xe940_2829, "ldtp x9, x10, [x1]"),
        (0xe900_2829, "sttp x9, x10, [x1]"),
        (0xe840_2829, "ldtnp x9, x10, [x1]"),
        (0xe800_2829, "sttnp x9, x10, [x1]"),
    ] {
        for el in [0, 1] {
            let context = format!("{name}, EL{el}");
            let program = [ADD_X0_1, word, ADD_X0_1];
            let cpu = compare(&context, Setup::at(el), &program, |cpu| {
                cpu.set_x(1, USER_DATA);
            });
            assert!(took_exception(&cpu), "{context}: exception");
            assert_eq!(exception_class(&cpu), EC_UNKNOWN, "{context}");
            assert!(cpu.lift_native_instruction(CODE, word).is_none(), "{name}");
        }
    }
}

/// Calls `TARGET`, replaces its first instruction through `ALIAS`, runs
/// `maintenance` and calls it again.
#[track_caller]
fn patch_through_the_alias(context: &str, store: u32, maintenance: &[u32], operand: u64) {
    let mut program = vec![
        0xb908_0109, // str w9, [x8, #0x800]: a data store to the same page
        BLR_X6,
        store,
    ];
    program.extend_from_slice(maintenance);
    program.push(BLR_X6);
    let cpu = compare(context, Setup::at(1), &program, |cpu| {
        cpu.set_x(1, ALIAS);
        cpu.set_x(6, TARGET);
        cpu.set_x(7, operand);
        cpu.set_x(8, ALIAS);
        cpu.set_x(9, ADD_X0_16.into());
        cpu.set_x(11, RET.into());
    });
    // One call adds 1 and the other adds 16.
    assert_eq!(cpu.get_x(0), 17, "{context}: patched instruction");
    let instructions = native_instructions(&cpu);
    assert!(instructions >= 7, "{context}: {instructions} native");
}

#[test]
fn code_patched_through_a_second_mapping_is_compiled_again() {
    let maintenance = [
        0xd503_3b9f, // dsb ish
        0xd50b_7527, // ic ivau, x7
        0xd503_3b9f, // dsb ish
        0xd503_3fdf, // isb
    ];
    for (store, name) in [
        (0xb900_0029, "str w9, [x1]"),
        (0x2900_2c29, "stp w9, w11, [x1]"),
        (0x889f_fc29, "stlr w9, [x1]"),
    ] {
        for (operand, by) in [(ALIAS, "alias"), (TARGET, "target"), (UNMAPPED, "neither")] {
            let context = format!("{name}, IC IVAU by {by}");
            patch_through_the_alias(&context, store, &maintenance, operand);
        }
        // The architecture requires the maintenance; this emulator does not.
        let context = format!("{name}, no maintenance");
        patch_through_the_alias(&context, store, &[NOP], ALIAS);
    }
}

/// Compiles `TARGET`, lets `store` replace its first instruction through
/// `ALIAS`, and checks that its region is gone.
#[track_caller]
fn overwrite_compiled_code(cpu: &mut AArch64Cpu, name: &str, store: impl Fn(&mut AArch64Cpu)) {
    cpu.set_pc(TARGET);
    compile_here(cpu);
    let region = (TARGET, cpu.jit_mode_tag());
    assert!(cpu.jit.multi_cache.contains_key(&region), "{name}");
    store(cpu);
    let word = cpu.memory.read_u32(PHYSICAL + TARGET).unwrap();
    assert_eq!(word, ADD_X0_16, "{name}: stored");
    cpu.jit_drain_smc();
    let stale = cpu.jit.multi_cache.contains_key(&region);
    assert!(!stale, "{name}: stale region");
}

#[test]
fn atomics_discard_the_code_that_they_overwrite() {
    for (atomic, name) in [
        (0xb8e9_8023, "swpal w9, w3, [x1]"),
        (0x88aa_7c29, "cas w10, w9, [x1]"),
    ] {
        let mut setup = Setup::at(1);
        setup.features |= ArmFeatures::LSE;
        // The instruction-sized tier compiles no access while SP is checked.
        setup.sctlr = SCTLR_M;
        let mut cpu = setup.cpu(&[atomic, 0x17ff_ffff], true); // b .-4
        let run_at = |cpu: &mut AArch64Cpu, address: u64| {
            cpu.set_x(1, address);
            cpu.set_x(9, ADD_X0_16.into());
            cpu.set_x(10, ADD_X0_1.into());
            cpu.step_system().unwrap();
        };
        // Runs on a data page make it hot.
        for _ in 0..200 {
            run_at(&mut cpu, USER_DATA);
            cpu.step_system().unwrap();
        }
        let native = |cpu: &AArch64Cpu| cpu.jit.stats.as_ref().unwrap().bounded_instructions;
        let before = native(&cpu);
        overwrite_compiled_code(&mut cpu, name, |cpu| {
            cpu.set_pc(CODE);
            run_at(cpu, ALIAS);
        });
        // On AArch64 hosts the tier leaves atomics to the interpreter.
        let compiled = u64::from(cfg!(target_arch = "x86_64"));
        assert_eq!(native(&cpu), before + compiled, "{name}: native");
    }
}

#[test]
fn aarch32_stores_discard_the_code_that_they_overwrite() {
    const LDREX_R0: u32 = 0xe191_0f9f; // ldrex r0, [r1]
    for (store, name) in [
        (0xe581_3000, "str r3, [r1]"),
        (0xe181_2f93, "strex r2, r3, [r1]"),
    ] {
        let mut cpu = Setup::at(1).cpu(&[LDREX_R0, store], true);
        overwrite_compiled_code(&mut cpu, name, |cpu| {
            cpu.set_x(1, ALIAS);
            cpu.set_x(3, ADD_X0_16.into());
            cpu.apply_pstate_bits(0x1d0).unwrap(); // AArch32 user mode
            cpu.set_pc(CODE);
            for _ in 0..2 {
                cpu.step_system_interpreted(false).unwrap();
            }
            assert_eq!(cpu.get_pc(), CODE + 8, "{name}");
        });
    }
}

#[test]
fn cache_maintenance_discards_only_the_code_of_its_page() {
    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1, RET], true);
    let tag = cpu.jit_mode_tag();
    let compile_both = |cpu: &mut AArch64Cpu| {
        for page in [CODE, TARGET] {
            cpu.set_pc(page);
            compile_here(cpu);
        }
    };
    let compiled = |cpu: &AArch64Cpu| {
        [CODE, TARGET].map(|page| cpu.jit.multi_cache.contains_key(&(page, tag)))
    };
    for (operand, kept) in [
        (Some(ALIAS + 0x40), [true, false]),
        (Some(TARGET), [true, false]),
        (Some(CODE + 0xffc), [false, true]),
        (Some(USER_DATA), [true, true]),
        (Some(UNMAPPED), [false, false]),
        (None, [false, false]),
    ] {
        compile_both(&mut cpu);
        assert_eq!(compiled(&cpu), [true, true], "{operand:x?}: before");
        cpu.jit_maintain_code(operand);
        cpu.jit_drain_smc();
        assert_eq!(compiled(&cpu), kept, "{operand:x?}: after");
    }
}

#[test]
fn a_reported_code_change_discards_only_the_code_of_its_pages() {
    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1, RET], true);
    let tag = cpu.jit_mode_tag();
    let [code, target] = [CODE, TARGET].map(|page| PHYSICAL + page);
    for (start, len, kept) in [
        (code, 1, [false, true]),
        (code + 0xffc, 4, [false, true]),
        (target, 0x1000, [true, false]),
        (PHYSICAL + USER_DATA, 0x1000, [true, true]),
        (code, target - code + 1, [false, false]),
    ] {
        for page in [CODE, TARGET] {
            cpu.set_pc(page);
            compile_here(&mut cpu);
        }
        cpu.discard_native_code_in(start, len);
        cpu.jit_drain_smc();
        let compiled = [CODE, TARGET].map(|page| cpu.jit.multi_cache.contains_key(&(page, tag)));
        assert_eq!(compiled, kept, "{len:#x} bytes at {start:#x}");
    }
}

#[test]
fn compiled_loads_see_a_new_mapping_while_other_cpus_run() {
    let program = [0xf940_0029]; // ldr x9, [x1]
    let mut cpu = Setup::at(1).cpu(&program, true);
    let coherency = Arc::new(Aarch64ClusterCoherency::new(2));
    cpu.bind_cluster_coherency(Arc::clone(&coherency));
    let load = |cpu: &mut AArch64Cpu| {
        cpu.set_pc(CODE);
        cpu.set_x(1, OTHER_DATA + 0x18);
        run_until(cpu, CODE + 4, "load");
        cpu.get_x(9)
    };
    let physical = |cpu: &AArch64Cpu, page: u64| cpu.memory.read_u64(PHYSICAL + page + 0x18);
    let before = physical(&cpu, OTHER_DATA).unwrap();
    let after = physical(&cpu, USER_DATA).unwrap();
    assert_ne!(before, after);
    assert_eq!(load(&mut cpu), before);
    assert_eq!(load(&mut cpu), before);
    // Another CPU changes the entry and invalidates the TLBs of the inner
    // shareable domain. This CPU applies it when it opens its caches again.
    let descriptor = (PHYSICAL + USER_DATA) | PAGE | READ_WRITE;
    map_page(cpu.memory.as_mut(), OTHER_DATA, descriptor);
    coherency.broadcast_tlbi(&Default::default(), TlbInvalidation::All);
    assert_eq!(load(&mut cpu), after);
    assert_eq!(native_instructions(&cpu), 3);
}

#[test]
fn hints_without_their_feature_are_compiled() {
    let program = [
        0xd503_245f, // bti c
        0xd503_233f, // paciasp
        0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
        0xaa1e_03e2, // mov x2, x30: shows whether X30 was signed
        0xa8c1_7bfd, // ldp x29, x30, [sp], #16
        0xd503_23bf, // autiasp
        ADD_X0_1,
    ];
    let link = 0x4567_89ab;
    for el in [0, 1] {
        let mut setup = Setup::at(el);
        setup.sctlr |= SCTLR_ENIA;
        let configure = |cpu: &mut AArch64Cpu| {
            cpu.set_x(30, link);
            // Without the API bits, EL2 and EL3 trap the PAuth instructions.
            cpu.sysregs.hcr_el2 |= 1 << 41;
            cpu.sysregs.scr_el3 |= 1 << 17;
            cpu.sysregs.apiakeylo_el1 = 0x0123_4567_89ab_cdef;
            cpu.sysregs.apiakeyhi_el1 = 0xfedc_ba98_7654_3210;
        };
        let cpu = compare("no features", setup, &program, configure);
        assert_eq!(native_instructions(&cpu), 7, "EL{el}: native");
        assert_eq!(cpu.get_x(2), link, "EL{el}: unsigned link");

        setup.features |= ArmFeatures::PACA | ArmFeatures::BTI;
        let cpu = compare("PAuth and BTI", setup, &program, configure);
        assert_ne!(cpu.get_x(2), link, "EL{el}: signed link");
        assert_eq!(cpu.get_x(30), link, "EL{el}: authenticated link");
    }
}

#[test]
fn branch_targets_in_guarded_pages_are_checked() {
    for (target, name, valid) in [
        (NOP, "nop", false),
        (0xd503_245f, "bti c", true), // BR X6 is not a call: checked as `j`
        (0xd503_249f, "bti j", true),
        (0xd503_24df, "bti jc", true),
    ] {
        for call in [false, true] {
            let mut setup = Setup::at(1);
            setup.features |= ArmFeatures::BTI;
            setup.guarded = true;
            let context = format!("{name}, call {call}");
            let branch = if call { BLR_X6 } else { 0xd61f_00c0 };
            let program = [ADD_X0_1, branch, NOP, target, ADD_X0_1];
            let cpu = compare(&context, setup, &program, |cpu| cpu.set_x(6, CODE + 12));
            // BTYPE is 0b10 after BLR and 0b11 after BR in a guarded page.
            let mismatched = if call { 0xd503_249f } else { 0xd503_245f };
            let valid = valid && target != mismatched;
            assert_eq!(took_exception(&cpu), !valid, "{context}: exception");
            if !valid {
                assert_eq!(exception_class(&cpu), EC_BRANCH_TARGET, "{context}");
                assert_eq!(cpu.sysregs.el1.elr, CODE + 12, "{context}: ELR");
            }
        }
    }
}

#[test]
fn changing_the_pauth_configuration_discards_compiled_code() {
    let mut cpu = Setup::at(1).cpu(&[ADD_X0_1, RET], true);
    let config = cpu.config.pauth;
    let controls = cpu.pauth_controls();
    for change in 0..2 {
        compile_here(&mut cpu);
        assert_eq!(cpu.jit.multi_cache.len(), 1, "change {change}: compiled");
        assert_eq!(cpu.jit.translations.len(), 1, "change {change}: reusable");
        if change == 0 {
            cpu.configure_pauth(config);
        } else {
            cpu.set_pauth_controls(controls).unwrap();
        }
        assert!(cpu.jit.multi_cache.is_empty(), "change {change}");
        assert_eq!(cpu.jit.translations.len(), 0, "change {change}");
    }
}
