//! Vector and register-pair memory access in multi-block native regions,
//! compared with the interpreter for alignment, page, fault, and device cases.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::aarch64::cpu::{AArch64Config, AArch64Cpu};
use rax_model_arm::common::cpu::{ArmCpu, ArmError, CpuExit, WatchpointKind};
use rax_model_arm::common::memory::{ArmMemory, FlatMemory, MemResult, MmioHandler};

/// Leaves room below the program for stores that end inside its page.
const ENTRY: u64 = 0x1100;
const LOAD_PAGE: u64 = 0x4000;
const STORE_PAGE: u64 = 0x6000;
const DEVICE_PAGE: u64 = 0x9000;
const RAM_END: u64 = 0xb000;
const STACK: u64 = 0x5800;
const PAGE_BYTES: u64 = 0x1000;
const ITERATIONS: u64 = 3;

const SUB_X20: u32 = 0xd100_0694; // sub x20, x20, #1
const UDF: u32 = 0; // udf #0, an interpreter frontier

/// Encodings from `llvm-mc -triple=aarch64`. Loads use X1-X3 and stores use
/// X4-X6 as base registers.
const FORMS: &[(u32, &str)] = &[
    (0x2d41_0821, "ldp s1, s2, [x1, #8]"),
    (0x2cff_1023, "ldp s3, s4, [x1], #-8"),
    (0x2dc1_9845, "ldp s5, s6, [x2, #12]!"),
    (0x2c7e_2067, "ldnp s7, s8, [x3, #-16]"),
    (0x6d41_8821, "ldp d1, d2, [x1, #24]"),
    (0x6cc3_1023, "ldp d3, d4, [x1], #48"),
    (0x6dff_1845, "ldp d5, d6, [x2, #-16]!"),
    (0x6c42_2067, "ldnp d7, d8, [x3, #32]"),
    (0xad41_0821, "ldp q1, q2, [x1, #32]"),
    (0xacc2_1023, "ldp q3, q4, [x1], #64"),
    (0xadff_1845, "ldp q5, q6, [x2, #-32]!"),
    (0xac41_a067, "ldnp q7, q8, [x3, #48]"),
    (0x2d01_0881, "stp s1, s2, [x4, #8]"),
    (0x2c81_0c83, "stp s3, s3, [x4], #8"),
    (0x2dbf_18a5, "stp s5, s6, [x5, #-8]!"),
    (0x2c02_20c7, "stnp s7, s8, [x6, #16]"),
    (0x6d02_0881, "stp d1, d2, [x4, #32]"),
    (0x6c81_0c83, "stp d3, d3, [x4], #16"),
    (0x6d83_18a5, "stp d5, d6, [x5, #48]!"),
    (0x6c04_20c7, "stnp d7, d8, [x6, #64]"),
    (0xad02_0881, "stp q1, q2, [x4, #64]"),
    (0xac83_0c83, "stp q3, q3, [x4], #96"),
    (0xadbf_18a5, "stp q5, q6, [x5, #-32]!"),
    (0xac04_20c7, "stnp q7, q8, [x6, #128]"),
    (0xad40_fffe, "ldp q30, q31, [sp, #16]"),
    (0xadbf_7ffe, "stp q30, q31, [sp, #-32]!"),
    (0x3dc0_0429, "ldr q9, [x1, #16]"),
    (0xfc67_784a, "ldr d10, [x2, x7, lsl #3]"),
    (0x3cdf_906b, "ldur q11, [x3, #-7]"),
    (0x3ca8_7889, "str q9, [x4, x8, lsl #4]"),
    (0xfc00_84aa, "str d10, [x5], #8"),
    (0xfc00_30cb, "stur d11, [x6, #3]"),
    (0xa940_a829, "ldp x9, x10, [x1, #8]"),
    (0x28c1_304b, "ldp w11, w12, [x2], #8"),
    (0xa981_7ca9, "stp x9, xzr, [x5, #16]!"),
    (0x2903_30cb, "stp w11, w12, [x6, #24]"),
];

/// One form of every access size: loads from `[x1]`, stores to `[x2]`.
/// `(word, name, bytes, is_store)`.
const PLAIN_FORMS: &[(u32, &str, u64, bool)] = &[
    (0x2d40_0420, "ldp s0, s1, [x1]", 8, false),
    (0x6d40_0420, "ldp d0, d1, [x1]", 16, false),
    (0xad40_0420, "ldp q0, q1, [x1]", 32, false),
    (0x2940_1825, "ldp w5, w6, [x1]", 8, false),
    (0xa940_1825, "ldp x5, x6, [x1]", 16, false),
    (0xfd40_0020, "ldr d0, [x1]", 8, false),
    (0x3dc0_0020, "ldr q0, [x1]", 16, false),
    (0x2d00_0440, "stp s0, s1, [x2]", 8, true),
    (0x6d00_0440, "stp d0, d1, [x2]", 16, true),
    (0xad00_0440, "stp q0, q1, [x2]", 32, true),
    (0x2900_1845, "stp w5, w6, [x2]", 8, true),
    (0xa900_1845, "stp x5, x6, [x2]", 16, true),
    (0xfd00_0040, "str d0, [x2]", 8, true),
    (0x3d80_0040, "str q0, [x2]", 16, true),
];

type AccessLog = Arc<Mutex<Vec<(bool, u64, usize)>>>;

/// Flat RAM with one page of device registers, which logs every access to it.
#[derive(Debug)]
struct GuardedMemory {
    ram: FlatMemory,
    device_accesses: AccessLog,
}

impl GuardedMemory {
    fn log(&self, write: bool, address: u64, length: usize) {
        if (DEVICE_PAGE..DEVICE_PAGE + PAGE_BYTES).contains(&address) {
            self.device_accesses
                .lock()
                .unwrap()
                .push((write, address, length));
        }
    }
}

impl ArmMemory for GuardedMemory {
    fn read(&self, address: u64, bytes: &mut [u8]) -> MemResult<()> {
        self.log(false, address, bytes.len());
        self.ram.read(address, bytes)
    }

    fn write(&mut self, address: u64, bytes: &[u8]) -> MemResult<()> {
        self.log(true, address, bytes.len());
        self.ram.write(address, bytes)
    }

    fn mark_exclusive(&mut self, address: u64, size: u8) {
        self.ram.mark_exclusive(address, size);
    }

    fn check_exclusive(&mut self, address: u64, size: u8) -> bool {
        self.ram.check_exclusive(address, size)
    }

    fn clear_exclusive(&mut self) {
        self.ram.clear_exclusive();
    }

    fn requires_alignment(&self) -> bool {
        false
    }

    fn jit_ram_snapshot(&self, address: u64, bytes: &mut [u8]) -> bool {
        self.ram.jit_ram_snapshot(address, bytes)
    }

    fn jit_ram_page_host_ptr(&self, page: u64, write: bool) -> Option<*mut u8> {
        (page != DEVICE_PAGE)
            .then(|| self.ram.jit_ram_page_host_ptr(page, write))
            .flatten()
    }

    fn register_mmio(&mut self, _base: u64, _size: u64, _handler: Box<dyn MmioHandler>) {}

    fn unregister_mmio(&mut self, _base: u64) {}
}

fn cbnz_x20_back(instructions: u32) -> u32 {
    let displacement = instructions.wrapping_neg() & 0x7_ffff;
    0xb500_0014 | (displacement << 5)
}

fn write_words(cpu: &mut AArch64Cpu, words: &[u32]) {
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    cpu.write_memory(ENTRY, &bytes).unwrap();
}

/// Writes data pages in one call. `write_memory` goes through the CPU's
/// byte accesses, which dominated the run time of the larger matrices.
fn write_ram(cpu: &mut AArch64Cpu, address: u64, bytes: &[u8]) {
    cpu.memory.write(address, bytes).unwrap();
}

fn read_ram(cpu: &AArch64Cpu, start: u64, end: u64) -> Vec<u8> {
    let mut bytes = vec![0; (end - start) as usize];
    cpu.memory.read(start, &mut bytes).unwrap();
    bytes
}

/// A CPU whose RAM and registers all hold distinct, reproducible values.
fn patterned_cpu(words: &[u32], jit: bool) -> (AArch64Cpu, AccessLog) {
    let device_accesses = AccessLog::default();
    let mut cpu = AArch64Cpu::new(
        AArch64Config::default(),
        Box::new(GuardedMemory {
            ram: FlatMemory::new(0, RAM_END as usize),
            device_accesses: device_accesses.clone(),
        }),
    );
    cpu.current_el = 1;
    cpu.sp_sel = true;
    cpu.sysregs.el1.vbar = 0x8000;
    cpu.set_jit_enabled(jit);
    cpu.set_jit_mem(jit);
    reset_state(&mut cpu);
    write_words(&mut cpu, words);
    device_accesses.lock().unwrap().clear();
    (cpu, device_accesses)
}

/// Restores registers and data pages, but keeps compiled code and the TLB.
fn reset_state(cpu: &mut AArch64Cpu) {
    let pattern: Vec<_> = (LOAD_PAGE..DEVICE_PAGE)
        .map(|address| (address.wrapping_mul(0x9e37_79b9) >> 11) as u8)
        .collect();
    write_ram(cpu, LOAD_PAGE, &pattern);
    for index in 0..31 {
        cpu.set_x(index, 0x0123_4567_89ab_cdef_u64.rotate_left(index.into()));
    }
    for index in 0..32 {
        let low = 0xf0e1_d2c3_b4a5_9687_u64.rotate_left(index.into());
        cpu.set_simd(index, u128::from(low) | (u128::from(!low) << 64));
    }
    cpu.set_nzcv_bits(0b1010);
    cpu.set_current_sp(STACK);
    cpu.set_pc(ENTRY);
}

fn set_bases(cpu: &mut AArch64Cpu, load: u64, store: u64) {
    for register in 1..=3 {
        cpu.set_x(register, load);
    }
    for register in 4..=6 {
        cpu.set_x(register, store);
    }
    cpu.set_x(7, 5);
    cpu.set_x(8, 3);
    cpu.set_x(20, ITERATIONS);
}

#[track_caller]
fn assert_same_state(native: &AArch64Cpu, direct: &AArch64Cpu, context: &str) {
    assert_eq!(native.get_pc(), direct.get_pc(), "{context}: PC");
    assert_eq!(native.get_sp(), direct.get_sp(), "{context}: SP");
    assert_eq!(native.nzcv_bits(), direct.nzcv_bits(), "{context}: NZCV");
    for index in 0..31 {
        assert_eq!(
            native.get_x(index),
            direct.get_x(index),
            "{context}: X{index}"
        );
    }
    for index in 0..32 {
        assert_eq!(
            native.get_simd(index),
            direct.get_simd(index),
            "{context}: V{index}"
        );
    }
    // Reading the device page would add to its access log.
    for (start, end) in [(0, DEVICE_PAGE), (DEVICE_PAGE + PAGE_BYTES, RAM_END)] {
        assert!(
            read_ram(native, start, end) == read_ram(direct, start, end),
            "{context}: memory {start:#x}..{end:#x}"
        );
    }
}

/// Runs the three-instruction loop natively and requires that every
/// instruction was lowered, not handed to the interpreter.
#[track_caller]
fn run_loop_natively(cpu: &mut AArch64Cpu, context: &str) {
    let retired = cpu.jit_try_multi_block(256);
    assert_eq!(retired, 3 * ITERATIONS, "{context}: retired natively");
    assert_eq!(cpu.get_pc(), ENTRY + 12, "{context}: exit PC");
    let region = cpu
        .jit
        .multi_cache
        .values()
        .next()
        .expect("the loop has a cached region");
    assert!(!region.has_fallbacks, "{context}: interpreter fallback");
}

fn run_loop_directly(cpu: &mut AArch64Cpu) {
    for _ in 0..3 * ITERATIONS {
        cpu.step_system().unwrap();
    }
}

#[test]
fn every_form_matches_the_interpreter_at_each_alignment_and_page_boundary() {
    // With a base in the last 32 bytes of a page, accesses of every element size
    // cross into the next page after every possible number of bytes.
    let offsets = [0x200, 0x201, 0x204, 0x208, 0x20f, 0xfc0, 0xfd8]
        .into_iter()
        .chain(0xfe0..=0x1000);
    let offsets: Vec<u64> = offsets.collect();
    for &(word, name) in FORMS {
        let words = [word, SUB_X20, cbnz_x20_back(2), UDF];
        let (mut native, _) = patterned_cpu(&words, true);
        let (mut direct, _) = patterned_cpu(&words, false);
        for &offset in &offsets {
            reset_state(&mut direct);
            set_bases(&mut direct, LOAD_PAGE + offset, STORE_PAGE + offset);
            run_loop_directly(&mut direct);
            for cold in [true, false] {
                let context = format!("{name}, page offset {offset:#x}, cold TLB {cold}");
                if cold {
                    native.invalidate_jit_fast_tlb();
                }
                reset_state(&mut native);
                set_bases(&mut native, LOAD_PAGE + offset, STORE_PAGE + offset);
                run_loop_natively(&mut native, &context);
                assert_same_state(&native, &direct, &context);
            }
        }
    }
}

#[test]
fn a_warm_tlb_serves_every_form_without_a_callback() {
    for &(word, name) in FORMS {
        let words = [word, SUB_X20, cbnz_x20_back(2), UDF];
        let (mut native, _) = patterned_cpu(&words, true);
        let (mut direct, _) = patterned_cpu(&words, false);
        for cpu in [&mut native, &mut direct] {
            set_bases(cpu, LOAD_PAGE + 0x400, STORE_PAGE + 0x400);
        }
        run_loop_directly(&mut direct);
        run_loop_natively(&mut native, name);

        // With callbacks that refuse, a TLB miss exits at the access.
        let state = native.jit.guest_regs_pool.as_mut().unwrap();
        for callback in [
            &mut state.vec_load_fn,
            &mut state.vec_store_fn,
            &mut state.pair_load_fn,
            &mut state.pair_store_fn,
            &mut state.vec_pair_load_fn,
            &mut state.vec_pair_store_fn,
        ] {
            *callback = refuse_access as *const () as u64;
        }
        reset_state(&mut native);
        set_bases(&mut native, LOAD_PAGE + 0x400, STORE_PAGE + 0x400);
        run_loop_natively(&mut native, name);
        assert_same_state(&native, &direct, name);

        native.invalidate_jit_fast_tlb();
        reset_state(&mut native);
        set_bases(&mut native, LOAD_PAGE + 0x400, STORE_PAGE + 0x400);
        assert_eq!(native.jit_try_multi_block(256), 0, "{name}: refused");
        assert_eq!(native.get_pc(), ENTRY, "{name}: exit at the access");
    }
}

/// Stands in for every pair and vector callback: they all return a status in
/// the first result register, and the C ABI lets a callee ignore arguments.
extern "C" fn refuse_access() -> u64 {
    0
}

#[test]
fn refused_accesses_leave_state_unchanged_and_replay_in_the_interpreter() {
    let code_page = ENTRY & !(PAGE_BYTES - 1);
    // Boundaries with RAM on one side and a page that native code must not
    // touch on the other. Only stores are refused in the code page.
    let boundaries = [
        (DEVICE_PAGE, false, "RAM to device"),
        (DEVICE_PAGE + PAGE_BYTES, false, "device to RAM"),
        (RAM_END, false, "RAM to unmapped"),
        (code_page, true, "RAM to code"),
        (code_page + PAGE_BYTES, true, "code to RAM"),
    ];
    for &(word, name, bytes, is_store) in PLAIN_FORMS {
        // Every path after the access overwrites the flags and X9, so only the
        // exit at the access can observe the first SUBS.
        let words = [
            0xf100_1c09, // subs x9, x0, #7
            word,
            0xf100_040a, // subs x10, x0, #1
            0xb400_006a, // cbz x10, #12
            0xd280_0029, // mov x9, #1
            UDF,
            0xd280_0049, // mov x9, #2
            UDF,
        ];
        for (boundary, stores_only, kind) in boundaries {
            if stores_only && !is_store {
                continue;
            }
            for before in 1..bytes {
                let context = format!("{name}, {before} bytes before {kind}");
                let (mut native, native_log) = patterned_cpu(&words, true);
                let (mut direct, direct_log) = patterned_cpu(&words, false);
                // Fill the TLB for the RAM page, so that only the page-crossing
                // check keeps the access out of the inline path.
                for page in [boundary - PAGE_BYTES, boundary] {
                    let refused =
                        page == DEVICE_PAGE || page == RAM_END || (is_store && page == code_page);
                    if !refused {
                        reset_state(&mut native);
                        native.set_x(1, page + 0x800);
                        native.set_x(2, page + 0x800);
                        assert_eq!(native.jit_try_multi_block(64), 5, "{context}: warm");
                    }
                }
                for cpu in [&mut native, &mut direct] {
                    reset_state(cpu);
                    let zeros = [0; PAGE_BYTES as usize];
                    write_ram(cpu, DEVICE_PAGE + PAGE_BYTES, &zeros);
                    write_ram(cpu, code_page + PAGE_BYTES, &zeros);
                    write_ram(cpu, code_page - PAGE_BYTES, &zeros);
                    cpu.set_x(1, boundary - before);
                    cpu.set_x(2, boundary - before);
                }
                native_log.lock().unwrap().clear();
                direct_log.lock().unwrap().clear();

                direct.step_system().unwrap();
                assert_eq!(native.jit_try_multi_block(64), 1, "{context}: retired");
                assert_same_state(&native, &direct, &context);
                assert!(
                    native_log.lock().unwrap().is_empty(),
                    "{context}: native code reached the device"
                );

                direct.step_system().unwrap();
                native.step_system().unwrap();
                assert_same_state(&native, &direct, &format!("{context}, replayed"));
                assert_eq!(
                    *native_log.lock().unwrap(),
                    *direct_log.lock().unwrap(),
                    "{context}: device accesses"
                );
            }
        }
    }
}

#[test]
fn a_watchpoint_keeps_register_pairs_out_of_native_code() {
    for &(word, name) in &[
        (0xad40_0420, "ldp q0, q1, [x1]"),
        (0xad00_0440, "stp q0, q1, [x2]"),
    ] {
        let words = [0x9100_0400, word, UDF]; // add x0, x0, #1
        let (mut native, _) = patterned_cpu(&words, true);
        native
            .set_watchpoint(STORE_PAGE, 8, WatchpointKind::ReadWrite)
            .unwrap();
        native.set_x(1, STORE_PAGE);
        native.set_x(2, STORE_PAGE);
        assert_eq!(native.jit_try_multi_block(64), 1, "{name}");
        assert_eq!(native.get_pc(), ENTRY + 4, "{name}");
    }
}

#[test]
fn a_vector_load_pair_with_equal_destinations_is_left_to_the_interpreter() {
    for &(word, name) in &[
        (0x2d40_0c23_u32, "ldp s3, s3, [x1]"),
        (0x6d40_0c23, "ldp d3, d3, [x1]"),
        (0xad40_0c23, "ldp q3, q3, [x1]"),
    ] {
        let words = [0x9100_0400, word, UDF]; // add x0, x0, #1
        let (mut native, _) = patterned_cpu(&words, true);
        let (mut direct, _) = patterned_cpu(&words, false);
        for cpu in [&mut native, &mut direct] {
            cpu.set_x(1, LOAD_PAGE);
        }
        direct.step_system().unwrap();
        if native.jit_try_multi_block(64) == 0 {
            native.step_system().unwrap();
        }
        assert_same_state(&native, &direct, name);
        assert_eq!(
            format!("{:?}", native.step_system()),
            format!("{:?}", direct.step_system()),
            "{name}: exit"
        );
        assert_same_state(&native, &direct, name);
    }
}

#[test]
fn misaligned_accesses_to_ram_mapped_as_device_memory_reach_the_interpreter() {
    const NEXT_LEVEL: u64 = 0b11;
    const PAGE: u64 = 1 << 10 | 0b11; // access flag, privileged read and write
    const DEVICE: u64 = 1 << 2; // MAIR attribute 1
    const CODE: u64 = 0x5_0000;
    const DATA: u64 = 0x6_0000;
    for &(word, name) in &[
        (0xf940_0025_u32, "ldr x5, [x1]"),
        (0x2940_1825, "ldp w5, w6, [x1]"),
        (0xa940_1825, "ldp x5, x6, [x1]"),
        (0xa900_1825, "stp x5, x6, [x1]"),
        (0xad40_0420, "ldp q0, q1, [x1]"),
        (0xad00_0420, "stp q0, q1, [x1]"),
    ] {
        let build = |jit: bool| {
            let mut memory = FlatMemory::new(0, 0x8_0000);
            for (address, descriptor) in [
                (0x1_0000, 0x2_0000 | NEXT_LEVEL),
                (0x2_0000, 0x3_0000 | NEXT_LEVEL),
                (0x3_0000, 0x4_0000 | NEXT_LEVEL),
                (0x4_0000, CODE | PAGE),
                (0x4_0008, DATA | PAGE | DEVICE),
            ] {
                memory.write_u64(address, descriptor).unwrap();
            }
            for (address, word) in (CODE..).step_by(4).zip([word, UDF]) {
                memory.write_u32(address, word).unwrap();
            }
            for address in DATA..DATA + 64 {
                memory.write_u8(address, address as u8).unwrap();
            }
            let mut cpu = AArch64Cpu::new(AArch64Config::default(), Box::new(memory));
            cpu.sysregs.el1.sctlr = 1;
            cpu.sysregs.el1.ttbr0 = 0x1_0000;
            cpu.sysregs.el1.tcr = 16 | (16 << 16) | (2 << 30) | (5 << 32);
            cpu.sysregs.el1.mair = 0x00ff; // 0: Normal, 1: Device-nGnRnE
            cpu.update_mmu_config();
            cpu.set_jit_enabled(jit);
            cpu.set_jit_mem(jit);
            cpu.set_x(5, 0x55);
            cpu.set_x(6, 0x66);
            cpu
        };
        let (mut native, mut direct) = (build(true), build(false));
        for address in [0x1000, 0x1004, 0x1001] {
            let context = format!("{name}, X1 = {address:#x}");
            for cpu in [&mut native, &mut direct] {
                cpu.set_pc(0);
                cpu.set_x(1, address);
            }
            let expected = format!("{:?}", direct.step());
            let actual = if native.jit_try_multi_block(64) == 1 {
                format!("{:?}", Ok::<_, ArmError>(CpuExit::Continue))
            } else {
                format!("{:?}", native.step())
            };
            assert_eq!(actual, expected, "{context}: result");
            assert_eq!(native.get_pc(), direct.get_pc(), "{context}: PC");
            for (x, v) in [(5, 0), (6, 1)] {
                assert_eq!(native.get_x(x), direct.get_x(x), "{context}: X{x}");
                assert_eq!(native.get_simd(v), direct.get_simd(v), "{context}: V{v}");
            }
            assert_eq!(
                read_ram(&native, DATA, DATA + 64),
                read_ram(&direct, DATA, DATA + 64),
                "{context}: memory"
            );
            for lookup in [
                native.jit.fast_tlb.lookup_read(native.current_el, address),
                native.jit.fast_tlb.lookup_write(native.current_el, address),
            ] {
                assert_eq!(lookup, None, "{context}: inline TLB");
            }
        }
    }
}

#[test]
fn reusing_a_region_stops_inline_stores_to_its_page() {
    let (mut cpu, _) = patterned_cpu(&[0x9100_0400, UDF], true); // add x0, x0, #1
    assert_eq!(cpu.jit_try_multi_block(64), 1);
    let first = cpu.jit.multi_cache.values().next().unwrap().clone();

    // As after `IC IALLU`: the page is no longer tracked, so a store to data in
    // it may fill the write TLB.
    cpu.jit_invalidate_all_code();
    cpu.jit_drain_smc();
    cpu.populate_jit_fast_tlb(ENTRY, true);
    let el = cpu.current_el;
    assert!(cpu.jit.fast_tlb.lookup_write(el, ENTRY).is_some());

    cpu.set_pc(ENTRY);
    assert_eq!(cpu.jit_try_multi_block(64), 1);
    let second = cpu.jit.multi_cache.values().next().unwrap();
    assert!(Arc::ptr_eq(&first.code, &second.code), "the code is reused");
    assert_eq!(cpu.jit.fast_tlb.lookup_write(el, ENTRY), None);
}

/// Host address of the RAM that holds guest `address`.
fn host_pointer(cpu: &AArch64Cpu, address: u64) -> u64 {
    let page = cpu
        .memory
        .jit_ram_page_host_ptr(address & !(PAGE_BYTES - 1), true)
        .expect("plain RAM page");
    page as u64 + (address & (PAGE_BYTES - 1))
}

/// Longest wait for two threads to observe each other in the tests below.
const OVERLAP_LIMIT: Duration = Duration::from_secs(30);

/// Stops the other thread at the end of a test, or at a panic. `RAX_JIT_VERIFY` ends
/// a test like that if the other thread stores between both runs of a region.
struct StopOther<'a>(&'a AtomicBool);

impl Drop for StopOther<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[test]
fn stores_never_expose_a_torn_aligned_element() {
    // Two stores alternate all-zero and all-one values while another thread
    // reads the elements that the architecture requires to be single-copy
    // atomic: 4 bytes for S and W registers, otherwise 8. Each native run ends
    // on all ones, so a reader that also sees zero read during a run.
    const PASSES: u64 = 20_000;
    for &(zeros, ones, offset, element, name) in &[
        (0x2d00_0440_u32, 0x2d00_0c42_u32, 4_u64, 4_u64, "stp s"),
        (0x6d00_0440, 0x6d00_0c42, 8, 8, "stp d"),
        (0xad00_0440, 0xad00_0c42, 16, 8, "stp q, 16-byte aligned"),
        (0xad00_0440, 0xad00_0c42, 8, 8, "stp q, 8-byte aligned"),
        (0x3d80_0040, 0x3d80_0042, 8, 8, "str q, 8-byte aligned"),
        (0x2900_1845, 0x2900_2047, 4, 4, "stp w"),
        (0xa900_1845, 0xa900_2047, 8, 8, "stp x"),
    ] {
        let words = [zeros, ones, SUB_X20, cbnz_x20_back(3), UDF];
        let (mut cpu, _) = patterned_cpu(&words, true);
        let target = STORE_PAGE + 0x100 + offset;
        let prepare = |cpu: &mut AArch64Cpu, passes: u64| {
            for index in [0, 1] {
                cpu.set_simd(index, 0);
                cpu.set_simd(index + 2, u128::MAX);
                cpu.set_x(index + 5, 0);
                cpu.set_x(index + 7, u64::MAX);
            }
            cpu.set_x(2, target);
            cpu.set_x(20, passes);
            cpu.set_pc(ENTRY);
        };
        prepare(&mut cpu, 1);
        assert_eq!(cpu.jit_try_multi_block(64), 4, "{name}: warm");

        let elements = if name.contains(" q") && name.starts_with("stp") {
            4
        } else {
            2
        };
        let host = host_pointer(&cpu, target);
        let done = AtomicBool::new(false);
        let overlapped = AtomicBool::new(false);
        let observed = std::thread::scope(|scope| {
            let reader = scope.spawn(|| {
                let mut torn = None;
                let (mut saw_zeros, mut saw_ones) = (false, false);
                while !done.load(Ordering::Relaxed) {
                    for index in 0..elements {
                        let address = host + index * element;
                        // SAFETY: the address is aligned to `element` and lies
                        // in the CPU's RAM, which outlives this scope. Native
                        // code is the only writer and stores whole elements.
                        let value = unsafe {
                            if element == 4 {
                                let value = AtomicU32::from_ptr(address as *mut u32);
                                value.load(Ordering::Relaxed) as i32 as i64 as u64
                            } else {
                                AtomicU64::from_ptr(address as *mut u64).load(Ordering::Relaxed)
                            }
                        };
                        match value {
                            0 => saw_zeros = true,
                            u64::MAX => saw_ones = true,
                            _ => torn = Some(value),
                        }
                    }
                    if saw_zeros && saw_ones {
                        overlapped.store(true, Ordering::Relaxed);
                    }
                }
                torn
            });
            let stop = StopOther(&done);
            let start = Instant::now();
            let mut progress = true;
            loop {
                prepare(&mut cpu, PASSES);
                while progress && cpu.get_pc() != ENTRY + 16 {
                    progress = cpu.jit_try_multi_block(4096) != 0;
                }
                if !progress
                    || overlapped.load(Ordering::Relaxed)
                    || start.elapsed() > OVERLAP_LIMIT
                {
                    break;
                }
            }
            drop(stop);
            assert!(progress, "{name}: progress");
            reader.join().unwrap()
        });
        assert_eq!(observed, None, "{name}: torn element");
        assert!(
            overlapped.into_inner(),
            "{name}: the reader never ran during a native store loop"
        );
    }
}

#[test]
fn loads_never_observe_a_torn_aligned_element() {
    const PASSES: usize = 20_000;
    for &(word, offset, element, name) in &[
        (0x2d40_0420_u32, 4_u64, 4_u64, "ldp s"),
        (0x6d40_0420, 8, 8, "ldp d"),
        (0xad40_0420, 16, 8, "ldp q, 16-byte aligned"),
        (0xad40_0420, 8, 8, "ldp q, 8-byte aligned"),
        (0x3dc0_0020, 8, 8, "ldr q, 8-byte aligned"),
    ] {
        let words = [word, 0xd503_201f, UDF]; // nop
        let (mut cpu, _) = patterned_cpu(&words, true);
        let source = STORE_PAGE + 0x100 + offset;
        cpu.write_memory(source, &[0; 32]).unwrap();
        cpu.set_x(1, source);
        assert_eq!(cpu.jit_try_multi_block(64), 2, "{name}: warm");

        let host = host_pointer(&cpu, source);
        let done = AtomicBool::new(false);
        let torn = std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut value = 0_u64;
                while !done.load(Ordering::Relaxed) {
                    value = !value;
                    for index in 0..32 / element {
                        let address = host + index * element;
                        // SAFETY: as in the store test; native code only reads.
                        unsafe {
                            if element == 4 {
                                AtomicU32::from_ptr(address as *mut u32)
                                    .store(value as u32, Ordering::Relaxed);
                            } else {
                                AtomicU64::from_ptr(address as *mut u64)
                                    .store(value, Ordering::Relaxed);
                            }
                        }
                    }
                }
            });
            let _stop = StopOther(&done);
            let mut torn = None;
            let start = Instant::now();
            let mut native = true;
            let mut passes = 0;
            // Loading both values means that the writer ran in the meantime.
            let (mut saw_zeros, mut saw_ones) = (false, false);
            while native
                && (passes < PASSES || !(saw_zeros && saw_ones))
                && start.elapsed() < OVERLAP_LIMIT
            {
                passes += 1;
                cpu.set_pc(ENTRY);
                native = cpu.jit_try_multi_block(64) == 2;
                for register in [0, 1] {
                    // `ldr q` leaves V1 at its initial pattern.
                    if register == 1 && name.starts_with("ldr") {
                        continue;
                    }
                    let value = cpu.get_simd(register);
                    let halves = if element == 4 {
                        [value as u32 as i32 as i64 as u64, 0]
                    } else {
                        [value as u64, (value >> 64) as u64]
                    };
                    if halves.iter().any(|&half| half != 0 && half != u64::MAX) {
                        torn = Some(value);
                    }
                    saw_zeros |= halves[0] == 0;
                    saw_ones |= halves[0] == u64::MAX;
                }
            }
            assert!(native, "{name}: native");
            assert!(
                saw_zeros && saw_ones,
                "{name}: the writer never ran between two native loads"
            );
            torn
        });
        assert_eq!(torn, None, "{name}: torn element");
    }
}
